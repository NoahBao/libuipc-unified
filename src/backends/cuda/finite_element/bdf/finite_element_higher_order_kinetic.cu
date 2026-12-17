/*
 * NVIDIA contributions: assembly and energy launches on the provided streams.
 *
 * The NVIDIA notice applies to the contributions described above, not to the
 * pre-existing libuipc or other contributors' code.
 */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <finite_element/finite_element_kinetic.h>
#include <time_integrator/higher_order_flag.h>
#include <time_integrator/time_integrator_manager.h>

namespace uipc::backend::cuda
{
namespace
{
    __global__ void FiniteElementHigherOrderKinetic_do_compute_energy_kernel(
        cuda_tool::CBufferView<IndexT>  is_fixed,
        cuda_tool::CBufferView<Vector3> xs,
        cuda_tool::CBufferView<Vector3> x_tildes,
        cuda_tool::CBufferView<Float>   masses,
        cuda_tool::BufferView<Float>    Ks,
        Float                           kinetic_scale,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        auto& K = Ks(i);

        if(is_fixed(i))
        {
            K = 0.0;
        }
        else
        {
            const auto& x       = xs(i);
            const auto& x_tilde = x_tildes(i);
            const auto& M       = masses(i);
            const auto  dx      = x - x_tilde;

            K = kinetic_scale / 2 * dx.dot(M * dx);
        }
    }

    __global__ void FiniteElementHigherOrderKinetic_do_compute_gradient_hessian_kernel(
        cuda_tool::CBufferView<IndexT>            is_fixed,
        cuda_tool::CBufferView<Vector3>           xs,
        cuda_tool::CBufferView<Vector3>           x_tildes,
        cuda_tool::CBufferView<Float>             masses,
        cuda_tool::DoubletVectorView<Float, 3>    G3s,
        cuda_tool::TripletMatrixView<Float, 3, 3> H3x3s,
        bool                                      gradient_only,
        Float                                     kinetic_scale,
        int                                       n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        auto& m       = masses(i);
        auto& x       = xs(i);
        auto& x_tilde = x_tildes(i);

        Vector3 G;

        if(is_fixed(i))
        {
            G = Vector3::Zero();
        }
        else
        {
            G = kinetic_scale * m * (x - x_tilde);
        }

        G3s(i).write(i, G);

        if(gradient_only)
            return;

        const Matrix3x3 H = (kinetic_scale * masses(i)) * Matrix3x3::Identity();
        H3x3s(i).write(i, i, H);
    }
}  // namespace

class FiniteElementHigherOrderKinetic final : public FiniteElementKinetic
{
  public:
    SimSystemSlot<TimeIntegratorManager> time_integrator_manager;

    using FiniteElementKinetic::FiniteElementKinetic;

    void do_build(BuildInfo& info) override
    {
        // need the higher-order flag for BDF2, Newmark and SDIRK2
        require<HigherOrderFlag>();
        time_integrator_manager = require<TimeIntegratorManager>();
    }

    void do_compute_energy(ComputeEnergyInfo& info) override
    {
        auto k = FiniteElementHigherOrderKinetic_do_compute_energy_kernel;
        int  n = (int)info.xs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, info.stream()>>>(
                info.is_fixed().cview(),
                info.xs().cview(),
                info.x_tildes().cview(),
                info.masses().cview(),
                info.energies(),
                time_integrator_manager->scheme().kinetic_scale(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    void do_compute_gradient_hessian(ComputeGradientHessianInfo& info) override
    {
        auto k = FiniteElementHigherOrderKinetic_do_compute_gradient_hessian_kernel;
        int n = (int)info.xs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, info.stream()>>>(
                info.is_fixed().cview(),
                info.xs().cview(),
                info.x_tildes(),
                info.masses().cview(),
                info.gradients(),
                info.hessians(),
                info.gradient_only(),
                time_integrator_manager->scheme().kinetic_scale(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }
};

REGISTER_SIM_SYSTEM(FiniteElementHigherOrderKinetic);
}  // namespace uipc::backend::cuda
