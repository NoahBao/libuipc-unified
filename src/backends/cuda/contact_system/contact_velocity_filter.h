#pragma once
#include <sim_system.h>
#include <cuda_tool/cuda_tool.h>
#include <contact_system/contact_reporter.h>

namespace uipc::backend::cuda
{
class GlobalVertexManager;
class GlobalDyTopoEffectManager;
class GlobalContactManager;
class TimeIntegratorManager;
class FiniteElementMethod;
class FiniteElementVertexReporter;
class AffineBodyDynamics;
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
 * Velocities are corrected per FEM vertex and per affine body. The affine shape
 * energy is stiff, so an affine body answers an impulse with its rigid motion.
 */
class ContactVelocityFilter final : public SimSystem
{
  public:
    using SimSystem::SimSystem;

    // The contact displacement summed over the stages solved so far in this
    // step, per FEM vertex and per affine body.
    cuda_tool::CBufferView<Vector3>  fem_contact_displacements() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_contact_displacements() const noexcept;
    // The velocity change accepted for contact in this step, after
    // filter_velocity().
    cuda_tool::CBufferView<Vector3>  fem_contact_velocities() const noexcept;
    cuda_tool::CBufferView<Vector12> abd_contact_velocities() const noexcept;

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
        Float     target_velocity      = 0.0;
        Float     normal_impulse       = 0.0;
        Vector3   tangent_impulse      = Vector3::Zero();
    };

  private:
    friend class SimEngine;
    void do_build() override;

    // After the position solve of a stage: the contact forces at the final
    // positions and their displacements.
    void accumulate_stage();
    // After the last velocity map: the velocity of the step.
    void filter_velocity();

    void compute_inverse_masses();
    // The impulses of the normal or friction contacts of the last assembly,
    // added to `contacts` if accumulate is set.
    void assemble_rows(const ContactRowInfo&                    info,
                       bool                                     is_friction,
                       bool                                     accumulate,
                       cuda_tool::DeviceBuffer<ContactImpulse>& contacts);
    void clear_impulses();
    void scatter_impulses(const cuda_tool::DeviceBuffer<ContactImpulse>& contacts);
    // values += scale * M^-1 * impulses
    void apply_impulses(Float                           scale,
                        cuda_tool::BufferView<Vector3>  fem_values,
                        cuda_tool::BufferView<Vector12> abd_values);
    void match_rows();
    void sort_row_keys();

    SimSystemSlot<GlobalVertexManager>         m_vertex_manager;
    SimSystemSlot<GlobalDyTopoEffectManager>   m_dytopo_manager;
    SimSystemSlot<GlobalContactManager>        m_contact_manager;
    SimSystemSlot<TimeIntegratorManager>       m_time_integrator_manager;
    SimSystemSlot<FiniteElementMethod>         m_fem;
    SimSystemSlot<FiniteElementVertexReporter> m_fem_vertices;
    SimSystemSlot<AffineBodyDynamics>          m_abd;
    SimSystemSlot<AffineBodyVertexReporter>    m_abd_vertices;
    SimSystemSlot<HalfPlaneVertexReporter>     m_half_plane_vertices;

    Float  m_restitution      = 0.0;
    IndexT m_sweep_count      = 1;
    bool   m_friction_enabled = true;

    // per FEM vertex (fem_) and per affine body (abd_)
    cuda_tool::DeviceBuffer<Vector3>     m_fem_inv_masses;
    cuda_tool::DeviceBuffer<Matrix12x12> m_abd_inv_masses;
    cuda_tool::DeviceBuffer<Vector3>     m_fem_start_vs;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_start_vs;
    cuda_tool::DeviceBuffer<Vector3>     m_fem_impulses;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_impulses;
    cuda_tool::DeviceBuffer<Vector3>     m_fem_contact_xs;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_contact_xs;
    cuda_tool::DeviceBuffer<Vector3>     m_fem_contact_vs;
    cuda_tool::DeviceBuffer<Vector12>    m_abd_contact_vs;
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
};
}  // namespace uipc::backend::cuda
