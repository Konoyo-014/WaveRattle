#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <vector>

extern "C" {

// 7-point standard 3D FDTD benchmark kernel
double run_fdtd7_cpp(
    int nx, int ny, int nz,
    int steps,
    float lambda2,
    int src_x, int src_y, int src_z,
    int rec_x, int rec_y, int rec_z,
    int threads,
    float* out_rec
) {
    omp_set_num_threads(threads);
    const size_t stride_y = static_cast<size_t>(nx);
    const size_t stride_z = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t total = stride_z * static_cast<size_t>(nz);

    std::vector<float> p_prev(total, 0.0f);
    std::vector<float> p_curr(total, 0.0f);
    std::vector<float> p_next(total, 0.0f);

    const float c0 = 2.0f - 6.0f * lambda2;
    const size_t src_idx = static_cast<size_t>(src_z) * stride_z + static_cast<size_t>(src_y) * stride_y + static_cast<size_t>(src_x);
    const size_t rec_idx = static_cast<size_t>(rec_z) * stride_z + static_cast<size_t>(rec_y) * stride_y + static_cast<size_t>(rec_x);

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        const float dt_pulse = static_cast<float>(t - 30);
        const float src_val = std::exp(-0.02f * dt_pulse * dt_pulse);
        p_curr[src_idx] += src_val;

        const float* __restrict__ pc = p_curr.data();
        const float* __restrict__ pp = p_prev.data();
        float* __restrict__ pn = p_next.data();

        #pragma omp parallel for schedule(static) if(threads > 1)
        for (int z = 1; z < nz - 1; ++z) {
            const size_t z_off = static_cast<size_t>(z) * stride_z;
            for (int y = 1; y < ny - 1; ++y) {
                const size_t row = z_off + static_cast<size_t>(y) * stride_y;
                #pragma omp simd
                for (int x = 1; x < nx - 1; ++x) {
                    const size_t idx = row + static_cast<size_t>(x);
                    const float sum6 =
                        pc[idx - 1] + pc[idx + 1] +
                        pc[idx - stride_y] + pc[idx + stride_y] +
                        pc[idx - stride_z] + pc[idx + stride_z];
                    pn[idx] = c0 * pc[idx] + lambda2 * sum6 - pp[idx];
                }
            }
        }

        out_rec[t] = p_next[rec_idx];
        std::swap(p_prev, p_curr);
        std::swap(p_curr, p_next);
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// 27-point IWB compact 3D FDTD benchmark kernel (Kowalczyk & van Walstijn 2011)
// a = 0.25, b = 0.0625 -> axial w_a = 1 - 4a + 4b = 0.25, edge w_e = a - 2b = 0.125, corner w_c = b = 0.0625
double run_fdtd27_cpp(
    int nx, int ny, int nz,
    int steps,
    float lambda2,
    int src_x, int src_y, int src_z,
    int rec_x, int rec_y, int rec_z,
    int threads,
    float* out_rec
) {
    omp_set_num_threads(threads);
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);

    std::vector<float> p_prev(total, 0.0f);
    std::vector<float> p_curr(total, 0.0f);
    std::vector<float> p_next(total, 0.0f);

    // IWB weights: d_axial = 0.25, d_edge = 0.125, d_corner = 0.0625, sum = 6*0.25 + 12*0.125 + 8*0.0625 = 1.5 + 1.5 + 0.5 = 3.5
    const float w_a = 0.25f * lambda2;
    const float w_e = 0.125f * lambda2;
    const float w_c = 0.0625f * lambda2;
    const float c0 = 2.0f - 3.5f * lambda2;

    const size_t src_idx = static_cast<size_t>(src_z) * sz + static_cast<size_t>(src_y) * sy + static_cast<size_t>(src_x);
    const size_t rec_idx = static_cast<size_t>(rec_z) * sz + static_cast<size_t>(rec_y) * sy + static_cast<size_t>(rec_x);

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        const float dt_pulse = static_cast<float>(t - 30);
        const float src_val = std::exp(-0.02f * dt_pulse * dt_pulse);
        p_curr[src_idx] += src_val;

        const float* __restrict__ pc = p_curr.data();
        const float* __restrict__ pp = p_prev.data();
        float* __restrict__ pn = p_next.data();

        #pragma omp parallel for schedule(static) if(threads > 1)
        for (int z = 1; z < nz - 1; ++z) {
            const size_t z_off = static_cast<size_t>(z) * sz;
            for (int y = 1; y < ny - 1; ++y) {
                const size_t row = z_off + static_cast<size_t>(y) * sy;
                #pragma omp simd
                for (int x = 1; x < nx - 1; ++x) {
                    const size_t i = row + static_cast<size_t>(x);
                    const float axial =
                        pc[i - 1] + pc[i + 1] +
                        pc[i - sy] + pc[i + sy] +
                        pc[i - sz] + pc[i + sz];
                    const float edge =
                        pc[i - 1 - sy] + pc[i + 1 - sy] + pc[i - 1 + sy] + pc[i + 1 + sy] +
                        pc[i - 1 - sz] + pc[i + 1 - sz] + pc[i - 1 + sz] + pc[i + 1 + sz] +
                        pc[i - sy - sz] + pc[i + sy - sz] + pc[i - sy + sz] + pc[i + sy + sz];
                    const float corner =
                        pc[i - 1 - sy - sz] + pc[i + 1 - sy - sz] + pc[i - 1 + sy - sz] + pc[i + 1 + sy - sz] +
                        pc[i - 1 - sy + sz] + pc[i + 1 - sy + sz] + pc[i - 1 + sy + sz] + pc[i + 1 + sy + sz];
                    pn[i] = c0 * pc[i] + w_a * axial + w_e * edge + w_c * corner - pp[i];
                }
            }
        }

        out_rec[t] = p_next[rec_idx];
        std::swap(p_prev, p_curr);
        std::swap(p_curr, p_next);
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

}
