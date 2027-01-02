#include <sim_engine.h>
#include <global_geometry/global_vertex_manager.h>
#include <dytopo_effect_system/global_dytopo_effect_manager.h>
#include <line_search/line_searcher.h>
#include <linear_system/global_linear_system.h>
#include <newton_tolerance/newton_tolerance_manager.h>
#include <time_integrator/time_integrator_manager.h>
#include <active_set_system/global_active_set_manager.h>
#include <contact_system/contact_velocity_filter.h>
#include <affine_body/abd_linear_subsystem.h>
#include <finite_element/fem_linear_subsystem.h>
#include <engine/al_progress.h>
#include <uipc/common/timer.h>
#include <limits>
#include <algorithm>

namespace uipc::backend::cuda
{
// One more solve of the stage problem with AL-IPC, without contact or with
// the rows that GlobalActiveSetManager::begin_prescribed() fixed. It starts
// from the current positions and runs no CCD: the result is a velocity only,
// and the caller restores the stage solution afterwards.
SizeT SimEngine::al_extra_solve(bool contact, Float violation_tol)
{
    auto&        gasm       = *m_global_active_set_manager;
    const IndexT max_iter   = m_newton_max_iter->view()[0];
    const auto   saved_iter = m_newton_iter;

    m_newton_tolerance_manager->pre_newton(m_current_frame);
    IndexT iter = 0;
    bool   done = false;
    // The multipliers stay fixed while Newton solves for them and change
    // only once it has converged (an outer AL update). Updating them after
    // every Newton step sets them from an unfinished velocity, and the solve
    // then cycles between no force and a force that throws the body off.
    // Held contacts can still contradict each other, for example neighbouring
    // edge pairs of one contact or the two sides of a hook, so a solve also
    // stops once its residual has not fallen by 10% in `patience` updates.
    const IndexT patience      = 10;
    Float            best_residual = std::numeric_limits<Float>::infinity();
    IndexT           since_best    = 0;
    bool             stalled       = false;
    bool             failed        = false;
    for(; iter < max_iter && !done && !stalled; ++iter)
    {
        Timer timer{"Extra Newton Iteration"};
        m_newton_iter = iter;
        ++m_frame_newton_iterations;

        if(contact)
        {
            gasm.linearize_constraints();
            gasm.update_slack();
        }
        if(m_global_dytopo_effect_manager)
            m_global_dytopo_effect_manager->compute_dytopo_effect();

        m_global_linear_system->solve();
        m_frame_linear_solver_iterations += m_global_linear_system->last_solve_iterations();

        m_global_vertex_manager->collect_vertex_displacements();
        NewtonToleranceManager::ResultInfo result_info;
        result_info.frame(m_current_frame);
        result_info.newton_iter(iter);
        m_newton_tolerance_manager->check(result_info);
        const bool newton_converged = result_info.converged();

        auto energy_at = [this](Float alpha)
        {
            m_global_vertex_manager->step_forward(alpha);
            m_line_searcher->step_forward(alpha);
            return m_line_searcher->compute_energy(false);
        };
        Float alpha = 1.0;
        m_line_searcher->record_start_point();
        m_global_vertex_manager->record_start_point();
        const Float E0 = m_line_searcher->compute_energy(true);
        Float       E  = energy_at(alpha);
        SizeT       line_search_iter = 0;
        while(!details::al_line_search_accepts(E0, E, newton_converged)
              && line_search_iter < m_line_searcher->max_iter())
        {
            alpha /= 2;
            ++line_search_iter;
            E = energy_at(alpha);
        }
        // As in the stage solve, a backtracked step does not update the
        // multipliers.
        if(!details::al_line_search_accepts(E0, E, newton_converged))
        {
            // No step length lowered the energy, or it is not finite: the
            // Newton direction does not descend. Keeping the last trial
            // would raise the energy every iteration, so return to the
            // start of this iteration and end the solve there.
            energy_at(0.0);
            failed = true;
            break;
        }
        if(line_search_iter > 0 && !newton_converged)
            continue;

        done = newton_converged;
        Float residual = 0.0;
        if(contact && newton_converged)
        {
            // The AL fixed point, at the multipliers this solve used: a
            // multiplier that is about to change means another solve.
            residual = gasm.prescribed_violation();
            if(residual > violation_tol)
                done = false;
            gasm.update_lambda();
            gasm.refresh_prescribed_friction();
            if(residual < 0.9 * best_residual)
            {
                best_residual = residual;
                since_best    = 0;
            }
            else if(++since_best >= patience)
            {
                stalled = !done;
            }
        }
    }
    m_newton_iter = saved_iter;
    if(failed)
    {
        ++m_frame_stalled_extra_solves;
        logger::info("Extra solve of the contact rules ({}) found no descent step after {} Newton iterations and kept the last accepted iterate (Frame={})",
                     contact ? "with contact" : "without contact",
                     iter,
                     m_current_frame);
    }
    else if(stalled)
    {
        ++m_frame_stalled_extra_solves;
        logger::info("Extra solve of the contact rules stalled at a residual of {:.3e} m after {} Newton iterations (Frame={})",
                     best_residual,
                     iter,
                     m_current_frame);
    }
    else if(!done)
    {
        logger::warn("Extra solve of the contact rules ({}) stopped at {} Newton iterations (Frame={})",
                     contact ? "with contact" : "without contact",
                     iter,
                     m_current_frame);
    }
    return iter;
}

// The contact rules after a stage with AL-IPC in unified mode:
//  1) the stage again without contact, for the velocity v_free,
//  2) the velocity filter: the stage again with the loaded contacts holding
//     their restitution targets, starting from the stage solution,
//  3) the limit on the energy of every group of touching bodies,
//  4) the histories of BDF2, SDIRK2 and Newmark, from more solves of the
//     stage problem with the contacts,
// then the integrators take the velocity and the history.
void SimEngine::finish_stage_unified()
{
    using DofVectors = ContactVelocityFilter::DofVectors;
    using Rows       = cuda_tool::DeviceBuffer<ContactVelocityFilter::ALRow>;

    auto&       F           = *m_contact_velocity_filter;
    auto*       G           = m_global_active_set_manager;
    auto&       V           = m_global_vertex_manager->m_impl;
    auto&       integrators = *m_time_integrator_manager;
    const auto& scheme      = integrators.scheme();
    const Float tau         = scheme.tau();
    const Float h           = scheme.h;
    const bool  first       = scheme.stage == 0;
    const bool  last        = scheme.is_last_stage();
    const Float violation_tol = F.newton_velocity_tol() * tau;
    const bool  friction      = m_friction_enabled && F.m_friction_enabled;

    Timer timer{"Contact Rules"};
    m_state = SimEngineState::ComputeDyTopoEffect;

    auto copy_vertices = [](cuda_tool::DeviceBuffer<Vector3>& dst, cuda_tool::CBufferView<Vector3> src)
    {
        dst.resize(src.size());
        if(src.size() > 0)
            cuda_tool::BufferLaunch().copy<Vector3>(dst.view(), src);
    };
    auto assign = [&F](DofVectors& dst, const DofVectors& src)
    { F.combine(dst, 1.0, src, 0.0, src); };
    auto restore_stage = [&]
    {
        F.write_positions(F.m_raw_vs);
        V.overwrite_positions(F.vertex_positions());
    };
    // Move x_tilde such that the current positions are stationary without
    // contact.
    auto shift_tildes = [&]
    {
        auto& linear_system = *m_global_linear_system;
        F.m_gradient.resize(linear_system.dof_count());
        G->disable();
        if(m_global_dytopo_effect_manager)
        {
            GlobalDyTopoEffectManager::ComputeDyTopoEffectInfo info;
            info.component_flags(EnergyComponentFlags::Complement);
            info.gradient_only(true);
            m_global_dytopo_effect_manager->compute_dytopo_effect(info);
        }
        GlobalLinearSystem::ComputeGradientInfo info;
        info.buffer_view(F.m_gradient.view());
        info.flags(EnergyComponentFlags::Complement);
        linear_system.compute_gradient(info);
        G->enable();
        F.shift_tildes(F.m_gradient.cview(),
                       F.m_fem_linear ? F.m_fem_linear->dof_offset() : 0,
                       F.m_abd_linear ? F.m_abd_linear->dof_offset() : 0);
    };
    // The stage problem with the masked rows at grad . z >= target, for the
    // velocity z = (x - x_bar) / tau. With y it starts fresh from x_bar + tau y,
    // where the problem without contact is moved to rest; without y it
    // continues from the stage solution and its multipliers. Friction
    // measures slip from `slip_origin`.
    auto contact_solve = [&](const Rows&                     rows,
                             cuda_tool::CBufferView<Float>   targets,
                             cuda_tool::CBufferView<IndexT>  mask,
                             const DofVectors*               y,
                             cuda_tool::CBufferView<Vector3> slip_origin,
                             DofVectors&                     z,
                             Rows*                           rows_out)
    {
        F.build_solve_rows(rows, targets, mask, y == nullptr);
        if(y)
        {
            F.write_positions(*y);
            V.overwrite_positions(F.vertex_positions());
            shift_tildes();
        }
        const bool fr = friction;
        // A history problem is quadratic in the Hessian of its start: with the
        // full shape energy, its moved target can lie far outside the rigid
        // shapes, and the solve can end in a body turned by 180 degrees.
        // FEM bodies likewise: with their full elastic energy the solve can
        // slide into an inverted element far from its target.
        const bool freeze = y != nullptr;
        if(freeze && F.m_abd_linear)
            F.m_abd_linear->freeze_shape(true);
        if(freeze && F.m_fem_linear)
            F.m_fem_linear->freeze_elastic(true);
        G->begin_prescribed(F.m_row_grads.cview(), F.m_row_bases.cview(), F.m_row_lambdas.cview(), fr);
        copy_vertices(F.m_saved_prev, V.prev_positions.cview());
        cuda_tool::BufferLaunch().copy<Vector3>(V.prev_positions.view(), slip_origin);
        al_extra_solve(true, violation_tol);
        F.read_velocity(z);
        if(rows_out)
            G->export_rows(*rows_out);
        cuda_tool::BufferLaunch().copy<Vector3>(V.prev_positions.view(), F.m_saved_prev.cview());
        G->end_prescribed();
        if(freeze && F.m_abd_linear)
            F.m_abd_linear->freeze_shape(false);
        if(freeze && F.m_fem_linear)
            F.m_fem_linear->freeze_elastic(false);
        if(y)
            F.restore_tildes();
        restore_stage();
    };

    // 1) The rows and the velocity of the stage solution
    if(G)
    {
        G->linearize_constraints();
        G->export_rows(F.m_al_rows);
        G->save_snapshot();
    }
    else
    {
        F.m_al_rows.resize(0);
    }
    F.read_velocity(F.m_raw_vs);
    F.save_tildes();
    if(first)
    {
        F.read_start(F.m_start_xs, F.m_start_vs);
        F.read_gravity(F.m_work_b);
        const bool known = F.m_has_prev_start
                           && F.m_prev_start_vs.fem.size() == F.m_start_vs.fem.size()
                           && F.m_prev_start_vs.abd.size() == F.m_start_vs.abd.size();
        // Without an earlier step, v(-1) = v0 - h a_ext.
        if(!known)
            F.combine(F.m_prev_start_vs, 1.0, F.m_start_vs, -h, F.m_work_b);
        assign(F.m_begin_vs, F.m_start_vs);
        assign(F.m_before_vs, F.m_prev_start_vs);
        copy_vertices(F.m_begin_x, V.prev_positions.cview());
        F.m_begin_time = h;
    }

    const IndexT loaded = G ? F.count_loaded(F.m_al_rows) : 0;
    if(loaded > 0)
    {
        // 2) The stage without contact
        {
            Timer timer{"Solve Without Contact"};
            G->disable();
            al_extra_solve(false, 0.0);
            F.read_velocity(F.m_free_vs);
            G->enable();
            restore_stage();
        }

        // 3) The restitution targets of the loaded rows
        F.to_vertices(F.m_begin_vs, false, F.m_vertex_a);
        F.to_vertices(F.m_before_vs, false, F.m_vertex_b);
        F.to_vertices(F.m_free_vs, false, F.m_vertex_c);
        F.compute_targets(F.m_begin_x.cview(),
                          F.m_vertex_a.cview(),
                          F.m_vertex_b.cview(),
                          F.m_vertex_c.cview(),
                          F.m_begin_time);

        // 4) The filter
        {
            Timer timer{"Filter Contact Velocity"};
            F.to_vertices(F.m_bars, true, F.m_bar_x);
            contact_solve(F.m_al_rows,
                          F.m_row_targets.cview(),
                          F.m_row_loaded.cview(),
                          nullptr,
                          F.m_bar_x.cview(),
                          F.m_stage_vs,
                          &F.m_filter_rows);
        }
    }
    else
    {
        assign(F.m_stage_vs, F.m_raw_vs);
        assign(F.m_free_vs, F.m_raw_vs);
    }


    // 5) The limit on the energy
    {
        Timer timer{"Limit Contact Energy"};
        F.limit_energy(first, last);
    }

    // 6) The histories
    const bool older_needed = (scheme.type == IntegratorType::BDF2 && last)
                              || (scheme.type == IntegratorType::SDIRK2 && !last);
    const bool acceleration_needed = scheme.type == IntegratorType::Newmark && last;
    if(loaded > 0 && (older_needed || acceleration_needed))
        G->linearize_rows_at(V.prev_positions.cview(), F.m_start_rows);

    if(older_needed)
    {
        Timer timer{"Correct Older State"};
        assign(F.m_older_xs, F.m_start_xs);
        assign(F.m_older_vs, F.m_start_vs);
        if(loaded > 0)
        {
            const Float duration = last ? h : scheme.stage_fraction() * h;
            F.older_targets(duration);
            // velocity: the closest to v0 that obeys the touching contacts
            if(F.count_mask(F.m_row_mask.cview()) > 0)
                contact_solve(F.m_start_rows,
                              F.m_row_a.cview(),
                              F.m_row_mask.cview(),
                              &F.m_start_vs,
                              F.m_bar_x.cview(),
                              F.m_older_vs,
                              nullptr);
            // position: the same for the displacement over the duration
            F.combine(F.m_work_a, 1.0, F.m_bars, tau, F.m_raw_vs);
            F.combine(F.m_work_b, 1.0 / duration, F.m_work_a, -1.0 / duration, F.m_start_xs);
            contact_solve(F.m_start_rows,
                          F.m_row_b.cview(),
                          F.m_row_loaded.cview(),
                          &F.m_work_b,
                          F.m_bar_x.cview(),
                          F.m_work_c,
                          nullptr);
            F.combine(F.m_older_xs, 1.0, F.m_work_a, -duration, F.m_work_c);
        }
    }

    if(acceleration_needed)
    {
        Timer timer{"Correct Acceleration"};
        // all forces but contact, at the solution without contact
        F.combine(F.m_work_a, 1.0, F.m_bars, tau, F.m_free_vs);
        F.combine(F.m_work_a, 1.0 / (tau * tau), F.m_work_a, -1.0 / (tau * tau), F.m_tildes);
        F.read_gravity(F.m_work_b);
        F.combine(F.m_accelerations, 1.0, F.m_work_a, 1.0, F.m_work_b);
        if(loaded > 0)
        {
            F.acceleration_targets();
            // the velocity one step later, and the slip one step before
            F.combine(F.m_work_c, 1.0, F.m_stage_vs, h, F.m_accelerations);
            F.combine(F.m_work_d, 1.0, F.m_bars, -tau, F.m_start_vs);
            F.to_vertices(F.m_work_d, true, F.m_vertex_c);
            Rows acc_rows;
            contact_solve(F.m_al_rows,
                          F.m_row_a.cview(),
                          F.m_row_loaded.cview(),
                          &F.m_work_c,
                          F.m_vertex_c.cview(),
                          F.m_work_d,
                          &acc_rows);
            // No loaded row may push harder here than it did in the stage
            // solve. The prediction v + h a carries vibration that Newmark
            // keeps undamped; a row that stops its downward half would turn
            // it into motion of the whole body every other step. Without
            // contact the solution is the prediction itself, and with the
            // frozen energy the contact's part is linear in the forces, so
            // scaling it caps the rows. The solve moves positions
            // x_bar + tau z, so a push lambda changes z by tau M^-1 lambda and
            // the acceleration by tau / h of that: the stage's force lambda_s
            // allows lambda = h / tau * lambda_s.
            //
            // Per row: a row over its limit asks for less, its target moved
            // toward the prediction by allowed / pushed, and the solve runs
            // again (at most `relax_passes` times). Rows within their limit
            // keep their targets. Whatever is still over at the end scales
            // the whole correction, as a guarantee.
            std::vector<ContactVelocityFilter::ALRow> stage_rows, solved_rows;
            std::vector<IndexT>                       mask;
            F.m_al_rows.copy_to(stage_rows);
            acc_rows.copy_to(solved_rows);
            F.m_row_loaded.copy_to(mask);
            UIPC_ASSERT(solved_rows.size() == stage_rows.size(),
                        "The correction has {} rows, the stage {}.",
                        solved_rows.size(),
                        stage_rows.size());
            auto allowed_of = [&](SizeT i) { return h / tau * stage_rows[i].lambda; };
            // the rows' velocities of the prediction, and the targets
            std::vector<Float> u_pred, targets;
            {
                cuda_tool::DeviceBuffer<Vector3> vertex_vs;
                cuda_tool::DeviceBuffer<Float>   row_vs;
                F.to_vertices(F.m_work_c, false, vertex_vs);
                F.row_velocities(F.m_al_rows, vertex_vs.cview(), row_vs);
                row_vs.copy_to(u_pred);
            }
            F.m_row_a.copy_to(targets);
            constexpr IndexT relax_passes = 3;
            constexpr Float  relax_slack  = 1.02;  // a row within 2% is not relaxed
            IndexT           passes       = 0;
            for(; passes < relax_passes; ++passes)
            {
                bool over = false;
                for(SizeT i = 0; i < stage_rows.size(); ++i)
                {
                    const Float pushed  = solved_rows[i].lambda;
                    const Float allowed = allowed_of(i);
                    if(!mask[i] || pushed <= relax_slack * allowed)
                        continue;
                    over       = true;
                    targets[i] = u_pred[i] + (targets[i] - u_pred[i]) * allowed / pushed;
                }
                if(!over)
                    break;
                cuda_tool::DeviceBuffer<Float> relaxed;
                relaxed.copy_from(targets.data(), targets.size());
                contact_solve(F.m_al_rows,
                              relaxed.cview(),
                              F.m_row_loaded.cview(),
                              &F.m_work_c,
                              F.m_vertex_c.cview(),
                              F.m_work_d,
                              &acc_rows);
                acc_rows.copy_to(solved_rows);
            }
            Float scale = 1.0;
            for(SizeT i = 0; i < stage_rows.size(); ++i)
            {
                const Float pushed  = solved_rows[i].lambda;
                const Float allowed = allowed_of(i);
                if(mask[i] && pushed > allowed)
                    scale = std::min(scale, allowed / pushed);
            }
            if(scale < 1.0)
                F.combine(F.m_work_d, scale, F.m_work_d, 1.0 - scale, F.m_work_c);
            F.combine(F.m_accelerations, 1.0 / h, F.m_work_d, -1.0 / h, F.m_stage_vs);
        }
    }

    // 7) The start of the next stage, or of the next step
    if(!last)
    {
        copy_vertices(F.m_begin_x, V.positions.cview());
        assign(F.m_begin_vs, F.m_stage_vs);
        assign(F.m_before_vs, F.m_older_vs);
        F.m_begin_time = scheme.stage_fraction() * h;
    }
    else
    {
        assign(F.m_prev_start_vs, F.m_start_vs);
        F.m_has_prev_start = true;
    }

    if(last && m_frame_stalled_extra_solves > 0)
    {
        logger::warn("{} extra solves of the contact rules stalled in this frame (Frame={}): their contacts contradict each other",
                     m_frame_stalled_extra_solves,
                     m_current_frame);
        m_frame_stalled_extra_solves = 0;
    }

    // 8) The integrators take the velocity and the history.
    m_state = SimEngineState::UpdateVelocity;
    {
        Timer timer{"Update Velocity"};
        integrators.update_state();
    }
}
}  // namespace uipc::backend::cuda
