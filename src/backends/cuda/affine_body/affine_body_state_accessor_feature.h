#pragma once
#include <type_define.h>
#include <uipc/core/affine_body_state_accessor_feature.h>
#include <cuda_tool/cuda_tool.h>

namespace uipc::backend::cuda
{
class AffineBodyDynamics;
class AffineBodyVertexReporter;
class GlobalJointDofManager;
class GlobalAdjointMethodReplayer;
class HigherOrderFlag;
class AffineBodyStateAccessorFeatureOverrider final : public core::AffineBodyStateAccessorFeatureOverrider
{
  public:
    AffineBodyStateAccessorFeatureOverrider(AffineBodyDynamics& abd,
                                            AffineBodyVertexReporter& vertex_reporter,
                                            GlobalJointDofManager& joint_dof_manager,
                                            GlobalAdjointMethodReplayer* replayer,
                                            HigherOrderFlag* higher_order);

    SizeT get_body_count() override;
    void  do_copy_from(const geometry::SimplicialComplex& state_geo) override;
    void  do_copy_to(geometry::SimplicialComplex& state_geo) override;

    void do_copy_transform_to(backend::BufferView buffer_view,
                              IndexT              body_offset,
                              SizeT               body_count) override;
    void do_copy_velocity_to(backend::BufferView buffer_view,
                             IndexT              body_offset,
                             SizeT               body_count) override;

  private:
    AffineBodyDynamics&                m_abd;
    AffineBodyVertexReporter&          m_vertex_reporter;
    GlobalJointDofManager&             m_joint_dof_manager;
    GlobalAdjointMethodReplayer*       m_replayer;
    HigherOrderFlag*                   m_higher_order;
    cuda_tool::DeviceBuffer<Matrix4x4> m_export_matrices;
    mutable vector<Vector12>           m_buffer;
};
}  // namespace uipc::backend::cuda
