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
class ABDLinearSubsystem;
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

    SimSystemSlot<GlobalVertexManager>         m_vertex_manager;
    SimSystemSlot<GlobalDyTopoEffectManager>   m_dytopo_manager;
    SimSystemSlot<GlobalContactManager>        m_contact_manager;
    SimSystemSlot<TimeIntegratorManager>       m_time_integrator_manager;
    SimSystemSlot<FiniteElementMethod>         m_fem;
    SimSystemSlot<FiniteElementVertexReporter> m_fem_vertices;
    SimSystemSlot<AffineBodyDynamics>          m_abd;
    SimSystemSlot<ABDLinearSubsystem>          m_abd_linear;
    SimSystemSlot<AffineBodyVertexReporter>    m_abd_vertices;
    SimSystemSlot<HalfPlaneVertexReporter>     m_half_plane_vertices;

    Float         m_restitution         = 0.0;
    IndexT        m_sweep_count         = 1;    // the most sweeps per frame
    Float         m_tolerance           = 0.0;  // m/s, see the sweep loop
    Float         m_newton_velocity_tol = 0.0;  // m/s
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
};
}  // namespace uipc::backend::cuda
