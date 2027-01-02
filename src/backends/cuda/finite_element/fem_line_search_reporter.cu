/*
 * NVIDIA contributions: line-search energy producers on side streams, the
 * cached energy graph, batched start-point copies and the batched step
 * forward.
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

#include <finite_element/fem_line_search_reporter.h>
#include <finite_element/fem_line_search_subreporter.h>
#include <finite_element/finite_element_kinetic.h>
#include <finite_element/finite_element_constitution.h>
#include <finite_element/finite_element_extra_constitution.h>
#include <cuda_tool/cub.h>
#include <cuda_tool/cuda_tool.h>
#include <kernel_cout.h>
#include <utils/step_displacement.h>

namespace uipc::backend::cuda
{
namespace
{
    __global__ void FEMLineSearchReporter_step_forward_kernel(
        cuda_tool::CBufferView<Vector3> x_temps,
        cuda_tool::BufferView<Vector3>  xs,
        cuda_tool::CBufferView<Vector3> dxs,
        Float                           alpha,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        // Match GlobalVertexManager::step_forward bit-for-bit so fem().xs and
        // GlobalVertexManager::positions never drift apart across Newton steps.
        xs(i) = step_position(x_temps(i), alpha, dxs(i));
    }

    __global__ void FEMLineSearchReporter_state_energy_kernel(
        cuda_tool::CBufferView<IndexT>  is_fixed,
        cuda_tool::CBufferView<Float>   masses,
        cuda_tool::CBufferView<Vector3> xs,
        cuda_tool::CBufferView<Vector3> vs,
        cuda_tool::CBufferView<Vector3> gravities,
        cuda_tool::BufferView<Float>    kinetic,
        cuda_tool::BufferView<Float>    gravity,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const Float m = is_fixed(i) ? Float{0} : masses(i);
        kinetic(i)    = 0.5 * m * vs(i).squaredNorm();
        gravity(i)    = -m * gravities(i).dot(xs(i));
    }

    // H d of the frozen reporter Hessian (FEMLinearSubsystem::freeze_elastic())
    __global__ void FEMLineSearchReporter_frozen_product_kernel(
        cuda_tool::CTripletMatrixView<Float, 3, 3> H,
        cuda_tool::CBufferView<Vector3>            xs,
        cuda_tool::CBufferView<Vector3>            x0s,
        cuda_tool::BufferView<Vector3>             out,
        int                                        offset,
        int                                        n)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if(t >= n)
            return;
        const int I = offset + t;
        const int i = H.row_indices()(I);
        const int j = H.col_indices()(I);
        if(i < 0 || j < 0 || i > j)
            return;
        const Matrix3x3 B  = H.values()(I);
        const Vector3   Bd = B * (xs(j) - x0s(j));
        for(int k = 0; k < 3; ++k)
            atomicAdd(&out(i)(k), Bd(k));
        if(i != j)
        {
            const Vector3 Btd = B.transpose() * (xs(i) - x0s(i));
            for(int k = 0; k < 3; ++k)
                atomicAdd(&out(j)(k), Btd(k));
        }
    }

    // the quadratic g.d + 1/2 d.H d per vertex, without its constant part
    __global__ void FEMLineSearchReporter_frozen_energy_kernel(
        cuda_tool::CDenseVectorView<Float> g0,
        cuda_tool::CBufferView<Vector3>    products,
        cuda_tool::CBufferView<Vector3>    xs,
        cuda_tool::CBufferView<Vector3>    x0s,
        cuda_tool::BufferView<Float>       energies,
        int                                n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const Vector3 d = xs(i) - x0s(i);
        const Vector3 g = g0.segment<3>(i * 3).as_eigen();
        energies(i)     = g.dot(d) + 0.5 * d.dot(products(i));
    }

    __global__ void FEMLineSearchReporter_combine_energy_kernel(
        cuda_tool::CVarView<Float> kinetic_energy,
        cuda_tool::CVarView<Float> reporter_energy,
        cuda_tool::VarView<Float>  total_energy)
    {
        if(blockIdx.x != 0 || threadIdx.x != 0)
            return;
        *total_energy = *kinetic_energy + *reporter_energy;
    }
}  // namespace

REGISTER_SIM_SYSTEM(FEMLineSearchReporter);

void FEMLineSearchReporter::do_init(InitInfo& info)
{
    m_impl.init(info);
}

void FEMLineSearchReporter::do_build(LineSearchReporter::BuildInfo& info)
{
    m_impl.finite_element_method = require<FiniteElementMethod>();
}

void FEMLineSearchReporter::do_record_start_point(LineSearcher::RecordInfo& info)
{
    m_impl.record_start_point(info);
}

void FEMLineSearchReporter::do_step_forward(LineSearcher::StepInfo& info)
{
    m_impl.step_forward(info);
}

void FEMLineSearchReporter::do_compute_energy(LineSearcher::ComputeEnergyInfo& info)
{
    m_impl.compute_energy(info);
}

void FEMLineSearchReporter::do_reduce_energy(LineSearcher::ComputeEnergyInfo& info)
{
    m_impl.reduce_energy(info);
}

void FEMLineSearchReporter::Impl::record_start_point(LineSearcher::RecordInfo& info)
{
    // x_temps = xs
    fem().x_temps.resize_discard(fem().xs.size());
    info.copies().copy<Vector3>(fem().x_temps.view(), std::as_const(fem().xs).view());
}

void FEMLineSearchReporter::Impl::step_forward(LineSearcher::StepInfo& info)
{
    if(auto steps = info.batch())
    {
        steps->dofs(fem().xs.view(),
                    std::as_const(fem().x_temps).view(),
                    std::as_const(fem().dxs).view());
        return;
    }
    auto k = FEMLineSearchReporter_step_forward_kernel;
    int  n = (int)fem().xs.size();
    if(n > 0)
    {
        k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            fem().x_temps.cview(), fem().xs.view(), fem().dxs.cview(), info.alpha, n);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }
}

void FEMLineSearchReporter::Impl::compute_energy(LineSearcher::ComputeEnergyInfo& info)
{
    using namespace cuda_tool;

    // The kinetic and reporter energies are written on the side streams
    // (one per producer); reduce_energy() sums them on the default stream
    // after LineSearcher joined the producers.
    auto side_streams = info.side_streams();

    // Compute Kinetic (special)
    {
        auto vertex_count = fem().xs.size();
        kinetic_energies.resize_discard(vertex_count);
        ComputeEnergyInfo kinetic_info{kinetic_energies.view(), info.dt(), side_streams};
        finite_element_kinetic->compute_energy(kinetic_info);
    }

    // Collect the energy from all reporters
    if(fem().elastic_frozen)
    {
        // the quadratic about frozen_xs (FEMLinearSubsystem::freeze_elastic())
        const int n = (int)fem().xs.size();
        reporter_energies.resize_discard(n);
        if(n == 0)
            return;
        auto& P = fem().frozen_products;
        P.resize_discard(n);
        P.fill(Vector3::Zero());
        const int count = (int)fem().frozen_hessians.triplet_count() - n;
        if(count > 0)
        {
            auto k = FEMLineSearchReporter_frozen_product_kernel;
            k<<<cuda_tool::best_grid_dim(count, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                fem().frozen_hessians.cview(), fem().xs.cview(), fem().frozen_xs.cview(), P.view(), n, count);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
        auto k = FEMLineSearchReporter_frozen_energy_kernel;
        k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            fem().frozen_gradients.cview(), P.cview(), fem().xs.cview(), fem().frozen_xs.cview(), reporter_energies.view(), n);
        CUDA_TOOL_CHECK(cudaGetLastError());
        return;
    }
    {
        auto         reporter_view = reporters.view();
        span<IndexT> counts        = reporter_energy_offsets_counts.counts();
        for(auto&& [i, R] : enumerate(reporter_view))
        {
            ReportExtentInfo this_info;
            R->report_extent(this_info);
            counts[i] = this_info.m_energy_count;
        }

        reporter_energy_offsets_counts.scan();
        reporter_energies.resize_discard(reporter_energy_offsets_counts.total_count());

        for(auto&& [i, R] : enumerate(reporter_view))
        {
            auto [offset, count] = reporter_energy_offsets_counts[i];
            // (before the first frame no constraint is active)
            if(count == 0)
                continue;
            ComputeEnergyInfo this_info{
                reporter_energies.view(offset, count), info.dt(), side_streams};
            R->compute_energy(this_info);
        }
    }
}

void FEMLineSearchReporter::Impl::reduce_energy(LineSearcher::ComputeEnergyInfo& info)
{
    using namespace cuda_tool;

    // Every launch goes to the reduction stream (after the producers).
    cudaStream_t stream = info.stream();

    DeviceReduce(stream).Sum(kinetic_energies.data(),
                             total_kinetic_energy.data(),
                             kinetic_energies.size());

    DeviceReduce(stream).Sum(reporter_energies.data(),
                             total_reporter_energy.data(),
                             reporter_energies.size());

    FEMLineSearchReporter_combine_energy_kernel<<<1, 1, 0, stream>>>(
        total_kinetic_energy.cview(), total_reporter_energy.cview(), info.energy());
    CUDA_TOOL_CHECK(cudaGetLastError());
}

void FEMLineSearchReporter::Impl::report_energy_terms(LineSearcher::EnergyTermInfo& info)
{
    int n = (int)fem().xs.size();
    if(n > 0)
    {
        state_energies.resize_discard(2 * n);
        auto k = FEMLineSearchReporter_state_energy_kernel;
        k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
            fem().is_fixed.cview(),
            fem().masses.cview(),
            fem().xs.cview(),
            fem().vs.cview(),
            fem().gravities.cview(),
            state_energies.view(0, n),
            state_energies.view(n, n),
            n);
        CUDA_TOOL_CHECK(cudaGetLastError());
        info.add(&core::SceneEnergy::kinetic, state_energies.view(0, n));
        info.add(&core::SceneEnergy::gravity, state_energies.view(n, n));
    }

    compute_energy(info.compute_info());
    for(auto&& [i, R] : enumerate(reporters.view()))
    {
        auto [offset, count] = reporter_energy_offsets_counts[i];
        info.add_scaled(R->energy_term(), reporter_energies.view(offset, count));
    }
    for(auto&& c : fem().constitutions.view())
        info.add(&core::SceneEnergy::elastic, -c->do_rest_energy());
}

void FEMLineSearchReporter::Impl::init(LineSearchReporter::InitInfo& info)
{
    kinetic_energies.resize_discard(fem().xs.size());

    auto reporter_view = reporters.view();
    for(auto&& [i, R] : enumerate(reporter_view))
        R->m_index = i;
    for(auto&& [i, R] : enumerate(reporter_view))
        R->init();

    reporter_energy_offsets_counts.resize(reporter_view.size());
}

void FEMLineSearchReporter::do_report_energy_terms(LineSearcher::EnergyTermInfo& info)
{
    m_impl.report_energy_terms(info);
}

void FEMLineSearchReporter::add_reporter(FEMLineSearchSubreporter* reporter)
{
    UIPC_ASSERT(reporter, "reporter is null");
    check_state(SimEngineState::BuildSystems, "add_reporter()");
    m_impl.reporters.register_sim_system(*reporter);
}

void FEMLineSearchReporter::add_kinetic(FiniteElementKinetic* kinetic)
{
    UIPC_ASSERT(kinetic, "kinetic is null");
    check_state(SimEngineState::BuildSystems, "add_kinetic()");
    m_impl.finite_element_kinetic.register_sim_system(*kinetic);
}
}  // namespace uipc::backend::cuda
