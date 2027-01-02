#pragma once
#include <type_define.h>
#include <cuda_tool/cuda_tool.h>
#include <cuda_tool/eigen.h>
#include <affine_body/abd_jacobi_matrix.h>

namespace uipc::backend::cuda::contact_velocity
{
// The moving bodies behind the global vertices: FEM vertices and affine
// bodies. Other vertices (half-planes) do not move.
struct Bodies
{
    IndexT fem_offset = 0;
    IndexT fem_count  = 0;
    IndexT abd_offset = 0;
    IndexT abd_count  = 0;

    cuda_tool::CBufferView<ABDJacobi> Js;
    cuda_tool::CBufferView<IndexT>    v2b;

    // index of v in the FEM vertices, or -1
    __device__ IndexT fem(IndexT v) const
    {
        const IndexT i = v - fem_offset;
        return i >= 0 && i < fem_count ? i : -1;
    }

    // index of v in the affine-body vertices, or -1
    __device__ IndexT abd(IndexT v) const
    {
        const IndexT i = v - abd_offset;
        return i >= 0 && i < abd_count ? i : -1;
    }

    // index of the moving body in FEM vertices | affine bodies, or -1
    __device__ IndexT body(IndexT v) const
    {
        if(const IndexT i = fem(v); i >= 0)
            return i;
        if(const IndexT i = abd(v); i >= 0)
            return fem_count + v2b(i);
        return -1;
    }

    __device__ Vector3 velocity(IndexT                           v,
                                cuda_tool::CBufferView<Vector3>  fem_vs,
                                cuda_tool::CBufferView<Vector12> abd_vs) const
    {
        if(const IndexT i = fem(v); i >= 0)
            return fem_vs(i);
        if(const IndexT i = abd(v); i >= 0)
            return Js(i) * abd_vs(v2b(i));
        return Vector3::Zero();
    }

    __device__ void add_impulse(IndexT                          v,
                                const Vector3&                  impulse,
                                cuda_tool::BufferView<Vector3>  fem_js,
                                cuda_tool::BufferView<Vector12> abd_js) const
    {
        if(const IndexT i = fem(v); i >= 0)
            cuda_tool::eigen::atomic_add(fem_js(i), impulse);
        else if(const IndexT i = abd(v); i >= 0)
            cuda_tool::eigen::atomic_add(abd_js(v2b(i)), Vector12{Js(i).T() * impulse});
    }
};
}  // namespace uipc::backend::cuda::contact_velocity
