#include <active_set_system/global_active_set_manager.h>
#include <global_geometry/global_vertex_manager.h>
#include <cuda_tool/cub.h>
#include <limits>

// Extra solves of a stage with fixed rows. The unified integrator mode solves
// a stage again after the position solve: without contact, and with the
// loaded contacts holding velocity targets instead of positions. These solves
// keep the rows, normals and points of the stage and replace only the
// constraint offsets (see SimEngine::al_extra_solve).

namespace uipc::backend::cuda
{
namespace
{
    // A row out of the solve: never violated, and no penalty weight.
    constexpr int InactiveRowCount = 1 << 30;

    template <typename T>
    void copy_buffer(cuda_tool::DeviceBuffer<T>& dst, const cuda_tool::DeviceBuffer<T>& src)
    {
        dst.resize_discard(src.size());
        if(src.size() > 0)
            cuda_tool::BufferLaunch().copy<T>(dst.view(), src);
    }

    __global__ void export_PH_rows_kernel(cuda_tool::CBufferView<Vector2i> PH_idx,
                                          cuda_tool::CBufferView<Vector3> d_grad,
                                          cuda_tool::CBufferView<Float>   d0,
                                          cuda_tool::CBufferView<Float>   lambda,
                                          cuda_tool::BufferView<GlobalActiveSetManager::Row> rows,
                                          int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        GlobalActiveSetManager::Row row;
        row.kind        = GlobalActiveSetManager::Row::PH;
        row.vertices    = Vector4i(PH_idx(i)[0], -1, -1, -1);
        row.plane       = PH_idx(i)[1];
        row.grad        = Vector12::Zero();
        row.grad.segment<3>(0) = d_grad(i);
        row.offset      = d0(i);
        row.lambda      = lambda(i);
        rows(i)         = row;
    }

    __global__ void export_simplex_rows_kernel(IndexT kind,
                                               cuda_tool::CBufferView<Vector4i> pairs,
                                               cuda_tool::CBufferView<Vector12> d_grad,
                                               cuda_tool::CBufferView<Float>    d0,
                                               cuda_tool::CBufferView<Float>    lambda,
                                               cuda_tool::BufferView<GlobalActiveSetManager::Row> rows,
                                               int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        GlobalActiveSetManager::Row row;
        row.kind     = kind;
        row.vertices = pairs(i);
        row.grad     = d_grad(i);
        row.offset   = d0(i);
        row.lambda   = lambda(i);
        rows(i)      = row;
    }

    __global__ void import_PH_rows_kernel(cuda_tool::CBufferView<Vector12> grads,
                                          cuda_tool::CBufferView<Float>    bases,
                                          cuda_tool::CBufferView<Float>    lambdas,
                                          cuda_tool::BufferView<Vector3>   d_grad,
                                          cuda_tool::BufferView<Float>     base,
                                          cuda_tool::BufferView<Float>     lambda,
                                          cuda_tool::BufferView<int>       cnt,
                                          int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        d_grad(i) = grads(i).segment<3>(0);
        base(i)   = bases(i);
        const bool active = bases(i) < 0.5 * GlobalActiveSetManager::InactiveRowOffset;
        lambda(i) = active ? lambdas(i) : 0.0;
        cnt(i)    = active ? 0 : InactiveRowCount;
    }

    __global__ void import_simplex_rows_kernel(cuda_tool::CBufferView<Vector12> grads,
                                               cuda_tool::CBufferView<Float> bases,
                                               cuda_tool::CBufferView<Float> lambdas,
                                               cuda_tool::BufferView<Vector12> d_grad,
                                               cuda_tool::BufferView<Float> base,
                                               cuda_tool::BufferView<Float> lambda,
                                               cuda_tool::BufferView<int>   cnt,
                                               int                          n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        d_grad(i) = grads(i);
        base(i)   = bases(i);
        const bool active = bases(i) < 0.5 * GlobalActiveSetManager::InactiveRowOffset;
        lambda(i) = active ? lambdas(i) : 0.0;
        cnt(i)    = active ? 0 : InactiveRowCount;
    }

    __global__ void copy_friction_lambda_kernel(cuda_tool::CBufferView<Float> lambda,
                                                cuda_tool::BufferView<Float> lambda_friction,
                                                bool                         friction,
                                                int                          n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        lambda_friction(i) = friction ? max(lambda(i), 0.0) : 0.0;
    }

    // How far a row is from its AL fixed point: a row with a multiplier must
    // hold with equality, one without must not be violated.
    __device__ Float row_residual(Float g, Float lambda)
    {
        return lambda > 0.0 ? abs(g) : max(-g, 0.0);
    }

    __global__ void PH_violation_kernel(cuda_tool::CBufferView<int>     PHs,
                                        cuda_tool::CBufferView<Vector3> d_grad,
                                        cuda_tool::CBufferView<Float>   base,
                                        cuda_tool::CBufferView<Float>   lambdas,
                                        cuda_tool::CBufferView<Vector3> x,
                                        cuda_tool::BufferView<Float>    violations,
                                        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        Float v = 0.0;
        if(base(i) < 0.5 * GlobalActiveSetManager::InactiveRowOffset)
            v = row_residual(d_grad(i).dot(x(PHs(i))) + base(i), lambdas(i));
        violations(i) = v;
    }

    __global__ void simplex_violation_kernel(cuda_tool::CBufferView<Vector4i> pairs,
                                             cuda_tool::CBufferView<Vector12> d_grad,
                                             cuda_tool::CBufferView<Float>    base,
                                             cuda_tool::CBufferView<Float>    lambdas,
                                             cuda_tool::CBufferView<Vector3>  x,
                                             cuda_tool::BufferView<Float> violations,
                                             int                          n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        Float v = 0.0;
        if(base(i) < 0.5 * GlobalActiveSetManager::InactiveRowOffset)
        {
            Float d = base(i);
            for(int k = 0; k < 4; ++k)
                d += d_grad(i).segment<3>(3 * k).dot(x(pairs(i)(k)));
            v = row_residual(d, lambdas(i));
        }
        violations(i) = v;
    }
}  // namespace

void GlobalActiveSetManager::Impl::save_snapshot()
{
    UIPC_ASSERT(!prescribed, "The active set already holds prescribed rows.");
    auto& s = snapshot;
    copy_buffer(s.PH_idx, PH_idx);
    copy_buffer(s.PHs, PHs);
    copy_buffer(s.PH_cnt, PH_cnt);
    copy_buffer(s.PH_lambda, PH_lambda);
    copy_buffer(s.PH_d0, PH_d0);
    copy_buffer(s.PH_slack, PH_slack);
    copy_buffer(s.PH_d_grad, PH_d_grad);
    copy_buffer(s.PHs_friction, PHs_friction);
    copy_buffer(s.PH_lambda_friction, PH_lambda_friction);

    copy_buffer(s.PT_idx, PT_idx);
    copy_buffer(s.PTs, PTs);
    copy_buffer(s.PT_cnt, PT_cnt);
    copy_buffer(s.PT_lambda, PT_lambda);
    copy_buffer(s.PT_d0, PT_d0);
    copy_buffer(s.PT_slack, PT_slack);
    copy_buffer(s.PT_d_grad, PT_d_grad);
    copy_buffer(s.PTs_friction, PTs_friction);
    copy_buffer(s.PT_lambda_friction, PT_lambda_friction);

    copy_buffer(s.EE_idx, EE_idx);
    copy_buffer(s.EEs, EEs);
    copy_buffer(s.EE_cnt, EE_cnt);
    copy_buffer(s.EE_lambda, EE_lambda);
    copy_buffer(s.EE_d0, EE_d0);
    copy_buffer(s.EE_slack, EE_slack);
    copy_buffer(s.EE_d_grad, EE_d_grad);
    copy_buffer(s.EEs_friction, EEs_friction);
    copy_buffer(s.EE_lambda_friction, EE_lambda_friction);

    copy_buffer(s.non_penetrate_positions, non_penetrate_positions);
}

void GlobalActiveSetManager::Impl::load_snapshot()
{
    auto& s = snapshot;
    copy_buffer(PH_idx, s.PH_idx);
    copy_buffer(PHs, s.PHs);
    copy_buffer(PH_cnt, s.PH_cnt);
    copy_buffer(PH_lambda, s.PH_lambda);
    copy_buffer(PH_d0, s.PH_d0);
    copy_buffer(PH_slack, s.PH_slack);
    copy_buffer(PH_d_grad, s.PH_d_grad);
    copy_buffer(PHs_friction, s.PHs_friction);
    copy_buffer(PH_lambda_friction, s.PH_lambda_friction);

    copy_buffer(PT_idx, s.PT_idx);
    copy_buffer(PTs, s.PTs);
    copy_buffer(PT_cnt, s.PT_cnt);
    copy_buffer(PT_lambda, s.PT_lambda);
    copy_buffer(PT_d0, s.PT_d0);
    copy_buffer(PT_slack, s.PT_slack);
    copy_buffer(PT_d_grad, s.PT_d_grad);
    copy_buffer(PTs_friction, s.PTs_friction);
    copy_buffer(PT_lambda_friction, s.PT_lambda_friction);

    copy_buffer(EE_idx, s.EE_idx);
    copy_buffer(EEs, s.EEs);
    copy_buffer(EE_cnt, s.EE_cnt);
    copy_buffer(EE_lambda, s.EE_lambda);
    copy_buffer(EE_d0, s.EE_d0);
    copy_buffer(EE_slack, s.EE_slack);
    copy_buffer(EE_d_grad, s.EE_d_grad);
    copy_buffer(EEs_friction, s.EEs_friction);
    copy_buffer(EE_lambda_friction, s.EE_lambda_friction);

    copy_buffer(non_penetrate_positions, s.non_penetrate_positions);
}

SizeT GlobalActiveSetManager::Impl::row_count() const
{
    return PHs.size() + PTs.size() + EEs.size();
}

void GlobalActiveSetManager::Impl::export_rows(cuda_tool::DeviceBuffer<Row>& rows)
{
    const int n_ph = static_cast<int>(PHs.size());
    const int n_pt = static_cast<int>(PTs.size());
    const int n_ee = static_cast<int>(EEs.size());
    rows.resize_discard(n_ph + n_pt + n_ee);
    if(n_ph > 0)
    {
        auto k = export_PH_rows_kernel;
        k<<<cuda_tool::best_grid_dim(n_ph, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            PH_idx.cview(), PH_d_grad.cview(), PH_d0.cview(), PH_lambda.cview(), rows.view(0, n_ph), n_ph);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    if(n_pt > 0)
    {
        auto k = export_simplex_rows_kernel;
        k<<<cuda_tool::best_grid_dim(n_pt, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            Row::PT, PTs.cview(), PT_d_grad.cview(), PT_d0.cview(), PT_lambda.cview(), rows.view(n_ph, n_pt), n_pt);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    if(n_ee > 0)
    {
        auto k = export_simplex_rows_kernel;
        k<<<cuda_tool::best_grid_dim(n_ee, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            Row::EE,
            EEs.cview(),
            EE_d_grad.cview(),
            EE_d0.cview(),
            EE_lambda.cview(),
            rows.view(n_ph + n_pt, n_ee),
            n_ee);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
}

void GlobalActiveSetManager::Impl::linearize_rows_at(cuda_tool::CBufferView<Vector3> x,
                                                     cuda_tool::DeviceBuffer<Row>& rows)
{
    UIPC_ASSERT(!prescribed, "Linearize the rows before fixing them.");
    UIPC_ASSERT(x.size() == non_penetrate_positions.size(),
                "Expected {} positions, got {}.",
                non_penetrate_positions.size(),
                x.size());
    // linearize_constraints() reads the collision-free positions.
    if(x.size() > 0)
        cuda_tool::BufferLaunch().copy<Vector3>(non_penetrate_positions.view(), x);
    linearize_constraints();
    export_rows(rows);
    load_snapshot();
}

void GlobalActiveSetManager::Impl::begin_prescribed(cuda_tool::CBufferView<Vector12> grads,
                                                    cuda_tool::CBufferView<Float> bases,
                                                    cuda_tool::CBufferView<Float> lambdas,
                                                    bool friction)
{
    UIPC_ASSERT(!prescribed, "The active set already holds prescribed rows.");
    const int n_ph = static_cast<int>(PHs.size());
    const int n_pt = static_cast<int>(PTs.size());
    const int n_ee = static_cast<int>(EEs.size());
    UIPC_ASSERT(grads.size() == SizeT(n_ph + n_pt + n_ee) && bases.size() == grads.size()
                    && lambdas.size() == grads.size(),
                "Expected one entry per row ({}), got {}, {} and {}.",
                n_ph + n_pt + n_ee,
                grads.size(),
                bases.size(),
                lambdas.size());

    prescribed          = true;
    prescribed_friction = friction;
    loose_resize(PH_base, n_ph);
    loose_resize(PT_base, n_pt);
    loose_resize(EE_base, n_ee);

    if(n_ph > 0)
    {
        auto k = import_PH_rows_kernel;
        k<<<cuda_tool::best_grid_dim(n_ph, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            grads.subview(0, n_ph),
            bases.subview(0, n_ph),
            lambdas.subview(0, n_ph),
            PH_d_grad.view(),
            PH_base.view(),
            PH_lambda.view(),
            PH_cnt.view(),
            n_ph);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    auto import_rows = [&](int offset,
                      int n,
                      cuda_tool::DeviceBuffer<Vector12>& d_grad,
                      cuda_tool::DeviceBuffer<Float>&    base,
                      cuda_tool::DeviceBuffer<Float>&    lambda,
                      cuda_tool::DeviceBuffer<int>&      cnt)
    {
        if(n == 0)
            return;
        auto k = import_simplex_rows_kernel;
        k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            grads.subview(offset, n),
            bases.subview(offset, n),
            lambdas.subview(offset, n),
            d_grad.view(),
            base.view(),
            lambda.view(),
            cnt.view(),
            n);
        CUDA_TOOL_CHECK(cudaGetLastError());
    };
    import_rows(n_ph, n_pt, PT_d_grad, PT_base, PT_lambda, PT_cnt);
    import_rows(n_ph + n_pt, n_ee, EE_d_grad, EE_base, EE_lambda, EE_cnt);

    // Every row carries the friction of its pair, bounded by its own
    // multiplier instead of the one of the last step.
    PHs_friction.resize_discard(PH_idx.size());
    if(PH_idx.size() > 0)
        cuda_tool::BufferLaunch().copy<Vector2i>(PHs_friction.view(), std::as_const(PH_idx));
    copy_buffer(PTs_friction, PTs);
    copy_buffer(EEs_friction, EEs);
    PH_lambda_friction.resize_discard(PH_lambda.size());
    PT_lambda_friction.resize_discard(PT_lambda.size());
    EE_lambda_friction.resize_discard(EE_lambda.size());
    refresh_prescribed_friction();
}

void GlobalActiveSetManager::Impl::refresh_prescribed_friction()
{
    auto copy = [&](cuda_tool::DeviceBuffer<Float>& lambda,
                    cuda_tool::DeviceBuffer<Float>& lambda_friction)
    {
        int n = static_cast<int>(lambda.size());
        if(n == 0)
            return;
        auto k = copy_friction_lambda_kernel;
        k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            lambda.cview(), lambda_friction.view(), prescribed_friction, n);
        CUDA_TOOL_CHECK(cudaGetLastError());
    };
    copy(PH_lambda, PH_lambda_friction);
    copy(PT_lambda, PT_lambda_friction);
    copy(EE_lambda, EE_lambda_friction);
}

Float GlobalActiveSetManager::Impl::prescribed_violation()
{
    const int n_ph = static_cast<int>(PHs.size());
    const int n_pt = static_cast<int>(PTs.size());
    const int n_ee = static_cast<int>(EEs.size());
    const int n    = n_ph + n_pt + n_ee;
    if(n == 0)
        return 0.0;
    loose_resize(row_violations, n);
    auto x = global_vertex_manager->positions();
    if(n_ph > 0)
    {
        auto k = PH_violation_kernel;
        k<<<cuda_tool::best_grid_dim(n_ph, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            PHs.cview(), PH_d_grad.cview(), PH_base.cview(), PH_lambda.cview(), x, row_violations.view(0, n_ph), n_ph);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    if(n_pt > 0)
    {
        auto k = simplex_violation_kernel;
        k<<<cuda_tool::best_grid_dim(n_pt, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            PTs.cview(), PT_d_grad.cview(), PT_base.cview(), PT_lambda.cview(), x, row_violations.view(n_ph, n_pt), n_pt);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    if(n_ee > 0)
    {
        auto k = simplex_violation_kernel;
        k<<<cuda_tool::best_grid_dim(n_ee, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            EEs.cview(),
            EE_d_grad.cview(),
            EE_base.cview(),
            EE_lambda.cview(),
            x,
            row_violations.view(n_ph + n_pt, n_ee),
            n_ee);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
    cuda_tool::DeviceReduce().Max(row_violations.data(), max_row_violation.data(), n);
    Float violation = max_row_violation;
    return violation;
}

void GlobalActiveSetManager::Impl::end_prescribed()
{
    prescribed          = false;
    prescribed_friction = false;
    load_snapshot();
}

void GlobalActiveSetManager::save_snapshot()
{
    m_impl.save_snapshot();
}

void GlobalActiveSetManager::export_rows(cuda_tool::DeviceBuffer<Row>& rows)
{
    m_impl.export_rows(rows);
}

void GlobalActiveSetManager::linearize_rows_at(cuda_tool::CBufferView<Vector3> x,
                                               cuda_tool::DeviceBuffer<Row>& rows)
{
    m_impl.linearize_rows_at(x, rows);
}

void GlobalActiveSetManager::begin_prescribed(cuda_tool::CBufferView<Vector12> grads,
                                              cuda_tool::CBufferView<Float> bases,
                                              cuda_tool::CBufferView<Float> lambdas,
                                              bool friction)
{
    m_impl.begin_prescribed(grads, bases, lambdas, friction);
}

void GlobalActiveSetManager::refresh_prescribed_friction()
{
    m_impl.refresh_prescribed_friction();
}

Float GlobalActiveSetManager::prescribed_violation()
{
    return m_impl.prescribed_violation();
}

void GlobalActiveSetManager::end_prescribed()
{
    m_impl.end_prescribed();
}

bool GlobalActiveSetManager::is_prescribed() const noexcept
{
    return m_impl.prescribed;
}
}  // namespace uipc::backend::cuda
