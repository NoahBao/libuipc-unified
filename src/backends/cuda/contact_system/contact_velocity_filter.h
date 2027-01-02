#pragma once
#include <sim_system.h>
#include <cuda_tool/cuda_tool.h>
#include <cuda_tool/linear_system.h>
#include <vector>
#include <contact_system/contact_reporter.h>
#include <active_set_system/global_active_set_manager.h>
#include <utils/dump_utils.h>

namespace uipc::backend::cuda
{
class GlobalVertexManager;
class GlobalDyTopoEffectManager;
class GlobalContactManager;
class TimeIntegratorManager;
class FiniteElementMethod;
class FiniteElementVertexReporter;
class AffineBodyDynamics;
class ABDLinearSubsystem;
class FEMLinearSubsystem;
class AffineBodyVertexReporter;
class HalfPlaneVertexReporter;

/**
 * @brief The contact rules shared by all time integrators.
 *
 * The position solve returns positions and contact forces. This system
 *  1) assembles the direct displacement of the contact forces per stage,
 *     tau^2 M^-1 f_contact,
 *  2) corrects the mapped velocity for restitution and Coulomb friction at
 *     fixed positions,
 *  3) provides the accepted contact velocity change, with which the
 *     integrators remove the contact jump from their history.
 *
 * Velocities are corrected per FEM vertex and per affine body. An affine body
 * answers an impulse in the velocity filter through M + tau^2 K, where K is its
 * shape stiffness: rigidly if it is stiff, like its mass if it is soft. The
 * contact rows measure its velocity the same way, through (M + tau^2 K)^-1 M,
 * so that a stiff shape vibration, which barely moves the body within a step,
 * does not count as an approach. The
 * history uses M itself (Newmark, SDIRK2), so that a sustained contact force is
 * not taken for a smooth one, or M + tau^2 K (BDF2, which moves its saved
 * positions by the displacement).
 */
class ContactVelocityFilter final : public SimSystem
{
  public:
    using SimSystem::SimSystem;

    // The contact displacement summed over the stages solved so far in this
    // step, per FEM vertex and per affine body.
    cuda_tool::CBufferView<Vector3>  fem_contact_displacements() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_contact_displacements() const noexcept;
    // The velocity change for the history: the whole contact impulse of the
    // step through the history's mass, after filter_velocity().
    cuda_tool::CBufferView<Vector3>  fem_contact_velocities() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_contact_velocities() const noexcept;
    // integrator/mode "naive": the conventional filter. It sets the normal
    // velocity of each contact of the last solve to the restitution of the
    // approach predicted from the start of the step (zero below 2 |g| h),
    // measured on the whole velocity, with no friction or history correction.
    // An affine body answers through M + h^2 K, the matrix of its solve:
    // rigidly if it is stiff. The contact displacements are then empty.
    bool naive() const noexcept;
    // The largest Newton velocity tolerance the filter's reading of the
    // solve's contact impulses allows, in m/s; infinite in naive mode.
    Float newton_velocity_tol() const noexcept;

    // integrator/mode "unified" on AL-IPC: the contact rules act after every
    // stage, through extra solves of the stage (SimEngine::
    // finish_stage_unified). The integrators then write the known positions
    // x_bar of each stage in predict_dof(), and take the velocity and the
    // history from here in update_state().
    bool per_stage() const noexcept;
    cuda_tool::BufferView<Vector3>  fem_bars() noexcept;
    cuda_tool::BufferView<Vector12> abd_bars() noexcept;
    // The velocity of the last stage after the filter and the energy limit.
    cuda_tool::CBufferView<Vector3>  fem_stage_velocities() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_stage_velocities() const noexcept;
    // The older state, corrected for the contacts of the last stage, that
    // BDF2 keeps between steps and SDIRK2 between its stages, or the
    // acceleration at the end of the step that Newmark keeps.
    cuda_tool::CBufferView<Vector3>  fem_older_positions() const noexcept;
    cuda_tool::CBufferView<Vector3>  fem_older_velocities() const noexcept;
    cuda_tool::CBufferView<Vector3>  fem_accelerations() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_older_positions() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_older_velocities() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_accelerations() const noexcept;

    // A vector per FEM vertex and per affine body.
    struct DofVectors
    {
        cuda_tool::DeviceBuffer<Vector3>  fem;
        cuda_tool::DeviceBuffer<Vector12> abd;
    };
    using ALRow = GlobalActiveSetManager::Row;

    // The contact forces on the vertices of one contact, as an impulse
    // tau * f of one stage (friction: of all stages).
    struct ContactImpulse
    {
        Vector4i vertices    = Vector4i::Constant(-1);
        IndexT   plane       = -1;
        IndexT   row_size    = 0;
        IndexT   side_a_size = 0;
        Vector12 impulses    = Vector12::Zero();
    };

    enum class RowState : int
    {
        Inactive,
        // loaded in the last stage: normal and friction update
        Loaded,
        // loaded in the first stage only: can push, no friction update
        FirstStageOnly
    };

    // integrator/velocity_filter/friction_limit
    enum class FrictionLimit : int
    {
        // mu times the normal impulse of the step
        Coulomb,
        // the size of the friction the position solve applied
        SolveMagnitude,
        // the larger of the two
        CoulombAndSolveMagnitude
    };

    struct ContactRow
    {
        RowState  state    = RowState::Inactive;
        Vector3   normal   = Vector3::Zero();
        Vector4   weights  = Vector4::Zero();    // signed vertex weights
        Vector3   impulse  = Vector3::Zero();    // on side A, from the solve
        Matrix3x3 mobility = Matrix3x3::Zero();  // of the split bodies
        Float     inv_normal_mobility  = 0.0;
        Float     inv_tangent_mobility = 0.0;
        Float     friction_mu          = 0.0;
        Float     restitution          = 0.0;
        Float     target_velocity      = 0.0;
        Float     normal_impulse       = 0.0;
        Vector3   tangent_impulse      = Vector3::Zero();
    };

  private:
    friend class SimEngine;
    void do_build() override;

    // The state the per-stage pipeline carries from one step to the next:
    // the start velocity of the last step and the energies and contacts of
    // the limit on the energy.
    bool do_dump(DumpInfo& info) override;
    bool do_try_recover(RecoverInfo& info) override;
    void do_apply_recover(RecoverInfo& info) override;
    void do_clear_recover(RecoverInfo& info) override;

    // After the position solve of a stage: the contact forces at the final
    // positions and their displacements.
    void accumulate_stage();
    // After the last velocity map: the velocity of the step.
    void filter_velocity();

    // The inverse mass of the velocity filter, and of the history.
    void compute_inverse_masses();
    // The impulses of the normal or friction contacts of the last assembly,
    // added to `contacts` if accumulate is set.
    void assemble_rows(const ContactRowInfo&                    info,
                       bool                                     is_friction,
                       bool                                     accumulate,
                       cuda_tool::DeviceBuffer<ContactImpulse>& contacts);
    void clear_impulses();
    void scatter_impulses(const cuda_tool::DeviceBuffer<ContactImpulse>& contacts);
    // values += scale * M^-1 * impulses, with the history's M if set
    void apply_impulses(Float                           scale,
                        cuda_tool::BufferView<Vector3>  fem_values,
                        cuda_tool::BufferView<Vector12> abd_values,
                        bool                            history = false);
    // total_impulses += impulses
    void add_to_total();
    void match_rows();
    void sort_row_keys();

    // The stage pipeline of per_stage(), driven by SimEngine.
    SizeT fem_count() const noexcept;
    SizeT abd_count() const noexcept;
    void  resize(DofVectors& v) const;
    // out = (x - x_bar) / tau at the current positions
    void read_velocity(DofVectors& out) const;
    // x = x_bar + tau * y, and the global vertex positions in
    // vertex_positions(); the half-plane vertices keep theirs.
    void write_positions(const DofVectors& y);
    // The vertex values of y: positions (half-planes keep their positions)
    // or velocities (half-planes are at rest).
    void to_vertices(const DofVectors&                y,
                     bool                             positions,
                     cuda_tool::DeviceBuffer<Vector3>& out) const;
    // out = a * A + b * B
    static void combine(DofVectors& out, Float a, const DofVectors& A, Float b, const DofVectors& B);
    // The start state of the step: positions (x0) and velocities (v0).
    void read_start(DofVectors& x0, DofVectors& v0) const;
    // a_ext of every degree of freedom, and v0 - h a_ext for the first step.
    void read_gravity(DofVectors& a_ext) const;
    // The inertial target of the stage, saved and moved so that the
    // positions x_bar + tau y have no force without contact: x_tilde +=
    // M^-1 g / kinetic_scale, with the gradient g of the stage problem.
    void save_tildes();
    void restore_tildes();
    void shift_tildes(cuda_tool::CDenseVectorView<Float> gradient,
                      IndexT                             fem_dof_offset,
                      IndexT                             abd_dof_offset);
    // The velocity targets of the loaded rows of the stage (lambda > 0).
    // `begin` holds the start of the stage, its velocity a time `time`
    // earlier, and the velocity without contact.
    void compute_targets(cuda_tool::CBufferView<Vector3> begin_x,
                         cuda_tool::CBufferView<Vector3> begin_v,
                         cuda_tool::CBufferView<Vector3> before_v,
                         cuda_tool::CBufferView<Vector3> free_v,
                         Float                           time);
    // The rows of an extra solve: grad . z >= target for the rows in `mask`,
    // as offsets of grad . x >= ... around x_bar. Writes m_row_grads,
    // m_row_bases and m_row_lambdas.
    void build_solve_rows(const cuda_tool::DeviceBuffer<ALRow>& rows,
                          cuda_tool::CBufferView<Float>         targets,
                          cuda_tool::CBufferView<IndexT>        mask,
                          bool                                  warm_start);
    // u = grad . v of every row, for vertex velocities v.
    void row_velocities(const cuda_tool::DeviceBuffer<ALRow>& rows,
                        cuda_tool::CBufferView<Vector3>       v,
                        cuda_tool::DeviceBuffer<Float>&       out) const;
    cuda_tool::CBufferView<Vector3> vertex_positions() const noexcept;

    // The rows with a multiplier, written to m_row_loaded, and their count.
    IndexT count_loaded(const cuda_tool::DeviceBuffer<ALRow>& rows);
    IndexT count_mask(cuda_tool::CBufferView<IndexT> mask);
    // The targets of the corrected older state: velocity targets in m_row_a
    // for the rows m_row_mask (touching after the filter), position targets in
    // m_row_b for the loaded rows. `duration` is the time between the states.
    void older_targets(Float duration);
    // The targets of the corrected acceleration, in m_row_a.
    void acceleration_targets();
    // The limit on the energy after a stage, on m_stage_vs.
    void limit_energy(bool first_stage, bool last_stage);
    // T + V of every affine body at the current q with the velocities `vs`.
    void body_energies(const DofVectors& vs, std::vector<Float>& energies);
    void row_bodies(const cuda_tool::DeviceBuffer<ALRow>& rows, std::vector<Vector4i>& out);
    // the per-pair restitutions of the contact models, for the kernels
    auto restitution_table() const;

    SimSystemSlot<GlobalVertexManager>         m_vertex_manager;
    SimSystemSlot<GlobalDyTopoEffectManager>   m_dytopo_manager;
    SimSystemSlot<GlobalContactManager>        m_contact_manager;
    SimSystemSlot<TimeIntegratorManager>       m_time_integrator_manager;
    SimSystemSlot<FiniteElementMethod>         m_fem;
    SimSystemSlot<FiniteElementVertexReporter> m_fem_vertices;
    SimSystemSlot<AffineBodyDynamics>          m_abd;
    SimSystemSlot<ABDLinearSubsystem>          m_abd_linear;
    SimSystemSlot<FEMLinearSubsystem>          m_fem_linear;
    SimSystemSlot<AffineBodyVertexReporter>    m_abd_vertices;
    SimSystemSlot<HalfPlaneVertexReporter>     m_half_plane_vertices;

    Float         m_restitution         = 0.0;
    IndexT        m_sweep_count         = 1;    // the most sweeps per frame
    Float         m_tolerance           = 0.0;  // m/s, see the sweep loop
    Float         m_newton_velocity_tol = 0.0;  // m/s
    Float         m_energy_tolerance    = 0.0;  // relative, see limit_energy
    bool          m_warned_unconverged  = false;
    bool          m_friction_enabled    = true;
    bool          m_naive               = false;
    bool          m_mass_only           = false;
    bool          m_diagonal_stiffness  = false;
    FrictionLimit m_friction_limit = FrictionLimit::CoulombAndSolveMagnitude;
    Vector3       m_gravity        = Vector3::Zero();

    // per FEM vertex (fem_) and per affine body (abd_)
    cuda_tool::DeviceBuffer<Vector3>     m_fem_inv_masses;
    cuda_tool::DeviceBuffer<Matrix12x12> m_abd_inv_masses;
    cuda_tool::DeviceBuffer<Matrix12x12> m_abd_history_inv_masses;
    // (M + tau^2 K)^-1 M and its response (M + tau^2 K)^-1 M (M + tau^2 K)^-1
    cuda_tool::DeviceBuffer<Matrix12x12> m_abd_slow_maps;
    cuda_tool::DeviceBuffer<Matrix12x12> m_abd_filter_inv_masses;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_slow_vs;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_slow_start_vs;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_slow_contact_vs;
    // naive: the start velocity with gravity for one step
    cuda_tool::DeviceBuffer<Vector3>  m_fem_predicted_vs;
    cuda_tool::DeviceBuffer<Vector12> m_abd_predicted_vs;
    cuda_tool::DeviceBuffer<Vector3>  m_fem_start_vs;
    cuda_tool::DeviceBuffer<Vector12> m_abd_start_vs;
    cuda_tool::DeviceBuffer<Vector3>  m_fem_impulses;
    // per row: the velocity correction of the last sweep, and its maximum
    cuda_tool::DeviceBuffer<Float>    m_row_corrections;
    cuda_tool::DeviceVar<Float>       m_max_correction;
    cuda_tool::DeviceBuffer<Vector12> m_abd_impulses;
    // the whole contact impulse of the step
    cuda_tool::DeviceBuffer<Vector3>  m_fem_total_impulses;
    cuda_tool::DeviceBuffer<Vector12> m_abd_total_impulses;
    cuda_tool::DeviceBuffer<Vector3>  m_fem_contact_xs;
    cuda_tool::DeviceBuffer<Vector12> m_abd_contact_xs;
    cuda_tool::DeviceBuffer<Vector3>  m_fem_contact_vs;
    cuda_tool::DeviceBuffer<Vector12> m_abd_contact_vs;
    // rows at each FEM vertex, then at each affine body
    cuda_tool::DeviceBuffer<IndexT> m_row_counts;

    // Contacts of the last stage, then those of the first one (SDIRK2).
    cuda_tool::DeviceBuffer<ContactImpulse> m_contacts;
    cuda_tool::DeviceBuffer<ContactImpulse> m_first_contacts;
    cuda_tool::DeviceBuffer<ContactImpulse> m_frictions;
    cuda_tool::DeviceBuffer<ContactRow>     m_rows;
    SizeT                                   m_last_stage_count = 0;
    cuda_tool::DeviceBuffer<Vector3>        m_first_positions;

    cuda_tool::DeviceBuffer<std::uint64_t> m_keys;
    cuda_tool::DeviceBuffer<std::uint64_t> m_sorted_keys;
    cuda_tool::DeviceBuffer<IndexT>        m_key_rows;
    cuda_tool::DeviceBuffer<IndexT>        m_sorted_key_rows;
    // The contacts sorted by the pair of bodies they join.
    cuda_tool::DeviceBuffer<std::uint64_t> m_pair_keys;
    cuda_tool::DeviceBuffer<std::uint64_t> m_sorted_pair_keys;
    cuda_tool::DeviceBuffer<IndexT>        m_pair_contacts;
    cuda_tool::DeviceBuffer<IndexT>        m_sorted_pair_contacts;

    // per_stage(): see SimEngine::finish_stage_unified
    bool       m_per_stage = false;
    DofVectors m_bars;         // x_bar of the stage
    DofVectors m_tildes;       // the saved inertial target
    DofVectors m_stage_vs;     // after the filter and the energy limit
    DofVectors m_older_xs;     // the corrected older state
    DofVectors m_older_vs;
    DofVectors m_accelerations;  // Newmark
    cuda_tool::DeviceBuffer<Vector3> m_vertex_positions;
    // The rows of the stage, and per row: the loaded mask, the targets, and
    // the rows of an extra solve.
    cuda_tool::DeviceBuffer<ALRow>    m_al_rows;
    cuda_tool::DeviceBuffer<IndexT>   m_row_loaded;
    cuda_tool::DeviceBuffer<Float>    m_row_targets;
    cuda_tool::DeviceBuffer<Vector12> m_row_grads;
    cuda_tool::DeviceBuffer<Float>    m_row_bases;
    cuda_tool::DeviceBuffer<Float>    m_row_lambdas;
    cuda_tool::DeviceVar<IndexT>      m_loaded_count;
    // the stage pipeline's state
    DofVectors m_free_vs;      // the velocity of the stage without contact
    DofVectors m_solve_vs;     // the velocity of the last extra solve
    DofVectors m_begin_vs;     // the velocity at the start of the stage
    DofVectors m_before_vs;    // the velocity a time earlier
    DofVectors m_prev_start_vs;  // v0 of the last step
    DofVectors m_start_xs, m_start_vs;  // x0, v0 of this step
    DofVectors m_work_a, m_work_b;
    bool       m_has_prev_start = false;
    cuda_tool::DeviceBuffer<Vector3> m_begin_x;   // vertex positions
    cuda_tool::DeviceBuffer<Vector3> m_bar_x;     // vertex positions of x_bar
    cuda_tool::DeviceBuffer<Vector3> m_stage_x;   // the stage solution
    cuda_tool::DeviceBuffer<Vector3> m_vertex_a, m_vertex_b, m_vertex_c;
    cuda_tool::DeviceBuffer<ALRow>   m_start_rows;  // at x0
    cuda_tool::DeviceBuffer<Float>   m_row_a, m_row_b, m_row_c;
    cuda_tool::DeviceBuffer<IndexT>  m_row_mask;

    DofVectors m_raw_vs;  // the stage velocity before the contact rules
    DofVectors m_work_c, m_work_d;
    cuda_tool::DeviceBuffer<ALRow>   m_filter_rows;  // after the filter solve
    cuda_tool::DeviceBuffer<Vector3> m_saved_prev;   // vertex positions
    Float                            m_begin_time = 0.0;
    cuda_tool::DeviceDenseVector<Float> m_gradient;

    // The limit on the energy: per body, affine bodies after FEM vertices.
    cuda_tool::DeviceBuffer<Float>    m_body_kinetic;
    cuda_tool::DeviceBuffer<Float>    m_body_potential;
    cuda_tool::DeviceBuffer<Float>    m_body_factors;
    cuda_tool::DeviceBuffer<Vector4i> m_row_bodies;
    cuda_tool::DeviceBuffer<Vector12> m_saved_qs;
    std::vector<std::vector<Float>>   m_past_energies;  // the newest last
    std::vector<std::vector<Float>>   m_next_energies;
    std::vector<Vector4i>             m_past_links;  // loaded at the end of the last step
    std::vector<Vector4i>             m_step_links;  // loaded in this step
    Float                             m_energy_factor = 1.0;  // the smallest of the step

    // see do_dump: {has the last start velocity, past energy windows, bodies}
    BufferDump m_dump_header;
    BufferDump m_dump_prev_fem;
    BufferDump m_dump_prev_abd;
    BufferDump m_dump_energies;  // the windows one after another
    BufferDump m_dump_links;
};
}  // namespace uipc::backend::cuda
