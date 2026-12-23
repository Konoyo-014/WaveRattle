#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cudss.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int select_best_gpu() {
    static int cached_dev = -1;
    if (cached_dev >= 0) return cached_dev;
    const char* env = std::getenv("WAVERATTLE_GPU_ID");
    if (env) {
        cached_dev = std::atoi(env);
        cudaSetDevice(cached_dev);
        return cached_dev;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    int best = 0;
    size_t best_free = 0;
    for (int d = 0; d < count; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b > best_free) {
                best_free = free_b;
                best = d;
            }
        }
    }
    cudaSetDevice(best);
    cached_dev = best;
    return best;
}

// 2.5D Register-Queued Shared-Memory 7-pt FDTD Kernel streaming along Z
__global__ void fdtd7_step_kernel(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    float* __restrict__ pn,
    int nx, int ny, int nz,
    float c0, float l2
) {
    constexpr int BX = 32;
    constexpr int BY = 16;
    __shared__ float tile[BY + 2][BX + 2];

    int x = blockIdx.x * BX + threadIdx.x;
    int y = blockIdx.y * BY + threadIdx.y;
    if (x >= nx || y >= ny) return;

    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t xy = static_cast<size_t>(y) * sy + x;

    float zm = pc[xy];
    float zc = pc[sz + xy];

    for (int z = 1; z < nz - 1; ++z) {
        float zp = pc[static_cast<size_t>(z + 1) * sz + xy];
        tile[ty][tx] = zc;
        if (threadIdx.x == 0 && x > 0) tile[ty][0] = pc[static_cast<size_t>(z) * sz + xy - 1];
        if (threadIdx.x == BX - 1 && x + 1 < nx) tile[ty][BX + 1] = pc[static_cast<size_t>(z) * sz + xy + 1];
        if (threadIdx.y == 0 && y > 0) tile[0][tx] = pc[static_cast<size_t>(z) * sz + xy - sy];
        if (threadIdx.y == BY - 1 && y + 1 < ny) tile[BY + 1][tx] = pc[static_cast<size_t>(z) * sz + xy + sy];
        __syncthreads();

        if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1) {
            size_t idx = static_cast<size_t>(z) * sz + xy;
            float sum6 = tile[ty][tx - 1] + tile[ty][tx + 1]
                       + tile[ty - 1][tx] + tile[ty + 1][tx]
                       + zm + zp;
            pn[idx] = c0 * zc + l2 * sum6 - pp[idx];
        }
        __syncthreads();
        zm = zc;
        zc = zp;
    }
}

// Separable 27-pt IWB Pass 1: sy_sx[z, y, x] = Sy(Sx(pc))[z, y, x]
__global__ void fdtd27_sy_sx_kernel(
    const float* __restrict__ pc,
    float* __restrict__ sy_sx,
    int nx, int ny, int nz
) {
    constexpr int BX = 32;
    constexpr int BY = 16;
    __shared__ float tile[BY + 2][BX + 2];

    int x = blockIdx.x * BX + threadIdx.x;
    int y = blockIdx.y * BY + threadIdx.y;
    int z = blockIdx.z;
    if (x >= nx || y >= ny || z >= nz) return;

    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t idx = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;

    tile[ty][tx] = pc[idx];
    if (threadIdx.x == 0 && x > 0) tile[ty][0] = pc[idx - 1];
    if (threadIdx.x == BX - 1 && x + 1 < nx) tile[ty][BX + 1] = pc[idx + 1];
    if (threadIdx.y == 0 && y > 0) tile[0][tx] = pc[idx - sy];
    if (threadIdx.y == BY - 1 && y + 1 < ny) tile[BY + 1][tx] = pc[idx + sy];
    if (threadIdx.x == 0 && threadIdx.y == 0 && x > 0 && y > 0) tile[0][0] = pc[idx - sy - 1];
    if (threadIdx.x == BX - 1 && threadIdx.y == 0 && x + 1 < nx && y > 0) tile[0][BX + 1] = pc[idx - sy + 1];
    if (threadIdx.x == 0 && threadIdx.y == BY - 1 && x > 0 && y + 1 < ny) tile[BY + 1][0] = pc[idx + sy - 1];
    if (threadIdx.x == BX - 1 && threadIdx.y == BY - 1 && x + 1 < nx && y + 1 < ny) tile[BY + 1][BX + 1] = pc[idx + sy + 1];
    __syncthreads();

    if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1) {
        float sx_m = tile[ty - 1][tx - 1] + 2.0f * tile[ty - 1][tx] + tile[ty - 1][tx + 1];
        float sx_c = tile[ty][tx - 1] + 2.0f * tile[ty][tx] + tile[ty][tx + 1];
        float sx_p = tile[ty + 1][tx - 1] + 2.0f * tile[ty + 1][tx] + tile[ty + 1][tx + 1];
        sy_sx[idx] = sx_m + 2.0f * sx_c + sx_p;
    }
}

// Separable 27-pt IWB Pass 2: streaming along z on sy_sx
__global__ void fdtd27_sz_update_kernel(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    const float* __restrict__ sy_sx,
    float* __restrict__ pn,
    int nx, int ny, int nz,
    float c0_27, float w16
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x >= nx - 1 || y >= ny - 1) return;

    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t xy = static_cast<size_t>(y) * sy + x;

    float zm = sy_sx[xy];
    float zc = sy_sx[sz + xy];
    for (int z = 1; z < nz - 1; ++z) {
        float zp = sy_sx[static_cast<size_t>(z + 1) * sz + xy];
        size_t idx = static_cast<size_t>(z) * sz + xy;
        float sz_val = zm + 2.0f * zc + zp;
        pn[idx] = c0_27 * pc[idx] + w16 * sz_val - pp[idx];
        zm = zc;
        zc = zp;
    }
}

__global__ void inject_and_record_kernel(
    float* pc, const float* pn, float* d_rec, size_t src_idx, size_t rec_idx, int t, int record_only
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (!record_only) {
            float d = static_cast<float>(t - 30);
            pc[src_idx] += expf(-0.02f * d * d);
        } else {
            d_rec[t] = pn[rec_idx];
        }
    }
}

// Fused HergNet CUDA kernel (1 block per batch item, threads over points)
__global__ void hergnet_fused_kernel(
    const float* __restrict__ coeff_batch, // [batch, 2*n_waves]
    const float* __restrict__ ks,
    const float* __restrict__ srcs,
    const float* __restrict__ pts,
    const float* __restrict__ dirs,
    int batch, int n_pts, int n_waves,
    float* __restrict__ out_ri
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (p >= n_pts || b >= batch) return;

    float px = pts[3 * p], py = pts[3 * p + 1], pz = pts[3 * p + 2];
    float sx = srcs[3 * b], sy = srcs[3 * b + 1], sz = srcs[3 * b + 2];
    float k = ks[b];
    float rx = px - sx, ry = py - sy, rz = pz - sz;
    float r = fmaxf(sqrtf(rx * rx + ry * ry + rz * rz), 0.08f);
    float kr = k * r;
    float inv4pir = (1.0f / (4.0f * 3.14159265358979323846f)) / r;
    float sg, cg;
    __sincosf(kr, &sg, &cg);
    float acc_re = cg * inv4pir;
    float acc_im = sg * inv4pir;

    const float* cb = coeff_batch + static_cast<size_t>(b) * 2 * n_waves;
    for (int w = 0; w < n_waves; ++w) {
        float ph = k * (dirs[3 * w] * px + dirs[3 * w + 1] * py + dirs[3 * w + 2] * pz);
        float sp, cp;
        __sincosf(ph, &sp, &cp);
        float ar = cb[w], ai = cb[n_waves + w];
        acc_re += ar * cp - ai * sp;
        acc_im += ar * sp + ai * cp;
    }
    size_t out_idx = (static_cast<size_t>(b) * n_pts + p) * 2;
    out_ri[out_idx] = acc_re;
    out_ri[out_idx + 1] = acc_im;
}

__global__ void pod_interleave_kernel(
    const float* __restrict__ pr, const float* __restrict__ pi,
    const float* __restrict__ mr, const float* __restrict__ mi,
    int batch, int n_pts, float* __restrict__ out_ri
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (p >= n_pts || b >= batch) return;
    size_t idx = static_cast<size_t>(b) * n_pts + p;
    out_ri[2 * idx] = pr[idx] + mr[p];
    out_ri[2 * idx + 1] = pi[idx] + mi[p];
}

__global__ void mlp_act_kernel(float* x, const float* bias, int batch, int dim, int use_gelu, int apply_act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    size_t idx = static_cast<size_t>(b) * dim + i;
    float z = x[idx] + bias[i];
    if (apply_act) {
        if (use_gelu) {
            float t = 0.7978845608f * (z + 0.044715f * z * z * z);
            z = 0.5f * z * (1.0f + tanhf(t));
        } else {
            z = tanhf(z);
        }
    }
    x[idx] = z;
}

} // namespace

extern "C" int32_t cuda_probe_device() {
    return select_best_gpu();
}

extern "C" double cuda_run_fdtd(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps, float lambda2,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t rx, int32_t ry_i, int32_t rz_i,
    int32_t scheme,
    float* out_rec
) {
    if (select_best_gpu() < 0) return -1.0;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t total = sz * static_cast<size_t>(nz);

    float *d_pp = nullptr, *d_pc = nullptr, *d_pn = nullptr, *d_sysx = nullptr, *d_rec = nullptr;
    cudaMalloc(&d_pp, total * sizeof(float));
    cudaMalloc(&d_pc, total * sizeof(float));
    cudaMalloc(&d_pn, total * sizeof(float));
    if (scheme != 0) cudaMalloc(&d_sysx, total * sizeof(float));
    cudaMalloc(&d_rec, steps * sizeof(float));
    cudaMemset(d_pp, 0, total * sizeof(float));
    cudaMemset(d_pc, 0, total * sizeof(float));
    cudaMemset(d_pn, 0, total * sizeof(float));

    size_t src_idx = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + sx;
    size_t rec_idx = static_cast<size_t>(rz_i) * sz + static_cast<size_t>(ry_i) * sy + rx;
    float c0_7 = 2.0f - 6.0f * lambda2;
    float c0_27 = 2.0f - 4.0f * lambda2;
    float w16 = lambda2 * 0.0625f;

    dim3 blk(32, 16);
    dim3 grd((nx + 31) / 32, (ny + 15) / 16);
    dim3 grd3((nx + 31) / 32, (ny + 15) / 16, nz);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);

    for (int t = 0; t < steps; ++t) {
        inject_and_record_kernel<<<1, 1>>>(d_pc, d_pn, d_rec, src_idx, rec_idx, t, 0);
        if (scheme == 0) {
            fdtd7_step_kernel<<<grd, blk>>>(d_pc, d_pp, d_pn, nx, ny, nz, c0_7, lambda2);
        } else {
            fdtd27_sy_sx_kernel<<<grd3, blk>>>(d_pc, d_sysx, nx, ny, nz);
            fdtd27_sz_update_kernel<<<grd, blk>>>(d_pc, d_pp, d_sysx, d_pn, nx, ny, nz, c0_27, w16);
        }
        inject_and_record_kernel<<<1, 1>>>(d_pc, d_pn, d_rec, src_idx, rec_idx, t, 1);
        float* tmp = d_pp; d_pp = d_pc; d_pc = d_pn; d_pn = tmp;
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaMemcpy(out_rec, d_rec, steps * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_pp); cudaFree(d_pc); cudaFree(d_pn); cudaFree(d_rec);
    if (d_sysx) cudaFree(d_sysx);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

extern "C" double cuda_run_sgemm(int32_t M, int32_t N, int32_t K, const float* A, const float* B, float* C) {
    if (select_best_gpu() < 0) return -1.0;
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
        cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    }
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(float));
    cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(float));
    cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float));
    cudaMemcpy(dA, A, static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, static_cast<size_t>(K) * N * sizeof(float), cudaMemcpyHostToDevice);

    const float alpha = 1.0f, beta = 0.0f;
    // Row-major C = A*B <=> Column-major C^T = B^T * A^T
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N);
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaMemcpy(C, dC, static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

extern "C" double cuda_run_pod_deeponet(
    const float* params_batch, int32_t batch, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t rank, int32_t n_pts,
    const float* pod_real, const float* pod_imag,
    const float* mean_real, const float* mean_imag,
    float* out_ri
) {
    if (select_best_gpu() < 0) return -1.0;
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
        cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    }

    size_t w_tot = 0, b_tot = 0;
    int max_dim = in_dim;
    for (int l = 0; l < n_layers; ++l) {
        int od = layer_dims[2 * l], id = layer_dims[2 * l + 1];
        w_tot += static_cast<size_t>(od) * id;
        b_tot += static_cast<size_t>(od);
        if (od > max_dim) max_dim = od;
    }

    float *dW, *dB, *dCur, *dNxt, *dPR, *dPI, *dMR, *dMI, *dOutR, *dOutI, *dOut;
    cudaMalloc(&dW, w_tot * sizeof(float));
    cudaMalloc(&dB, b_tot * sizeof(float));
    cudaMalloc(&dCur, static_cast<size_t>(batch) * max_dim * sizeof(float));
    cudaMalloc(&dNxt, static_cast<size_t>(batch) * max_dim * sizeof(float));
    cudaMalloc(&dPR, static_cast<size_t>(rank) * n_pts * sizeof(float));
    cudaMalloc(&dPI, static_cast<size_t>(rank) * n_pts * sizeof(float));
    cudaMalloc(&dMR, n_pts * sizeof(float));
    cudaMalloc(&dMI, n_pts * sizeof(float));
    cudaMalloc(&dOutR, static_cast<size_t>(batch) * n_pts * sizeof(float));
    cudaMalloc(&dOutI, static_cast<size_t>(batch) * n_pts * sizeof(float));
    cudaMalloc(&dOut, static_cast<size_t>(batch) * n_pts * 2 * sizeof(float));

    cudaMemcpy(dW, weights_flat, w_tot * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, biases_flat, b_tot * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dCur, params_batch, static_cast<size_t>(batch) * in_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dPR, pod_real, static_cast<size_t>(rank) * n_pts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dPI, pod_imag, static_cast<size_t>(rank) * n_pts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dMR, mean_real, n_pts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dMI, mean_imag, n_pts * sizeof(float), cudaMemcpyHostToDevice);

    const float alpha = 1.0f, beta = 0.0f;
    auto run_once = [&]() {
        size_t w_off = 0, b_off = 0;
        float *a = dCur, *c = dNxt;
        for (int l = 0; l < n_layers; ++l) {
            int od = layer_dims[2 * l], id = layer_dims[2 * l + 1];
            // row-major: c[batch, od] = a[batch, id] * W[od, id]^T
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, od, batch, id, &alpha, dW + w_off, id, a, id, &beta, c, od);
            dim3 blk(256), grd((od + 255) / 256, batch);
            mlp_act_kernel<<<grd, blk>>>(c, dB + b_off, batch, od, 0, (l < n_layers - 1) ? 1 : 0);
            w_off += static_cast<size_t>(od) * id;
            b_off += static_cast<size_t>(od);
            float* t = a; a = c; c = t;
        }
        // a is [batch, 2*rank]
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_pts, batch, rank, &alpha, dPR, n_pts, a, 2 * rank, &beta, dOutR, n_pts);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_pts, batch, rank, &alpha, dPI, n_pts, a + rank, 2 * rank, &beta, dOutI, n_pts);
        dim3 blk(256), grd((n_pts + 255) / 256, batch);
        pod_interleave_kernel<<<grd, blk>>>(dOutR, dOutI, dMR, dMI, batch, n_pts, dOut);
    };

    run_once();
    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    run_once();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaMemcpy(out_ri, dOut, static_cast<size_t>(batch) * n_pts * 2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dW); cudaFree(dB); cudaFree(dCur); cudaFree(dNxt);
    cudaFree(dPR); cudaFree(dPI); cudaFree(dMR); cudaFree(dMI);
    cudaFree(dOutR); cudaFree(dOutI); cudaFree(dOut);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

extern "C" double cuda_run_hergnet(
    const float* params_batch, const float* ks, const float* srcs, const float* pts,
    int32_t batch, int32_t n_pts, int32_t in_dim,
    int32_t n_layers, const int32_t* layer_dims,
    const float* weights_flat, const float* biases_flat,
    int32_t n_waves, const float* dirs,
    float* out_ri
) {
    if (select_best_gpu() < 0) return -1.0;
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
        cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    }
    size_t w_tot = 0, b_tot = 0;
    int max_dim = in_dim;
    for (int l = 0; l < n_layers; ++l) {
        int od = layer_dims[2 * l], id = layer_dims[2 * l + 1];
        w_tot += static_cast<size_t>(od) * id;
        b_tot += static_cast<size_t>(od);
        if (od > max_dim) max_dim = od;
    }
    float *dW, *dB, *dCur, *dNxt, *dK, *dSrc, *dPts, *dDirs, *dOut;
    cudaMalloc(&dW, w_tot * sizeof(float));
    cudaMalloc(&dB, b_tot * sizeof(float));
    cudaMalloc(&dCur, static_cast<size_t>(batch) * max_dim * sizeof(float));
    cudaMalloc(&dNxt, static_cast<size_t>(batch) * max_dim * sizeof(float));
    cudaMalloc(&dK, batch * sizeof(float));
    cudaMalloc(&dSrc, batch * 3 * sizeof(float));
    cudaMalloc(&dPts, n_pts * 3 * sizeof(float));
    cudaMalloc(&dDirs, n_waves * 3 * sizeof(float));
    cudaMalloc(&dOut, static_cast<size_t>(batch) * n_pts * 2 * sizeof(float));

    cudaMemcpy(dW, weights_flat, w_tot * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, biases_flat, b_tot * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dCur, params_batch, static_cast<size_t>(batch) * in_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, ks, batch * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dSrc, srcs, batch * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dPts, pts, n_pts * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dDirs, dirs, n_waves * 3 * sizeof(float), cudaMemcpyHostToDevice);

    const float alpha = 1.0f, beta = 0.0f;
    auto run_once = [&]() {
        size_t w_off = 0, b_off = 0;
        float *a = dCur, *c = dNxt;
        for (int l = 0; l < n_layers; ++l) {
            int od = layer_dims[2 * l], id = layer_dims[2 * l + 1];
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, od, batch, id, &alpha, dW + w_off, id, a, id, &beta, c, od);
            dim3 blk(256), grd((od + 255) / 256, batch);
            mlp_act_kernel<<<grd, blk>>>(c, dB + b_off, batch, od, 1, (l < n_layers - 1) ? 1 : 0);
            w_off += static_cast<size_t>(od) * id;
            b_off += static_cast<size_t>(od);
            float* t = a; a = c; c = t;
        }
        dim3 blk(256), grd((n_pts + 255) / 256, batch);
        hergnet_fused_kernel<<<grd, blk>>>(a, dK, dSrc, dPts, dDirs, batch, n_pts, n_waves, dOut);
    };

    run_once();
    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    run_once();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    cudaMemcpy(out_ri, dOut, static_cast<size_t>(batch) * n_pts * 2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dW); cudaFree(dB); cudaFree(dCur); cudaFree(dNxt);
    cudaFree(dK); cudaFree(dSrc); cudaFree(dPts); cudaFree(dDirs); cudaFree(dOut);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

// ---- cuDSS Dynamic Loader & GPU Direct Sparse Complex Solver ----
namespace {

struct CudssApi {
    void* lib = nullptr;
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data = nullptr;
    int32_t cached_n = -1;
    int32_t cached_nnz = -1;
    int32_t cached_sym = -1;
    uint64_t cached_hash = 0;

    cudssStatus_t (*pCreate)(cudssHandle_t*) = nullptr;
    cudssStatus_t (*pDestroy)(cudssHandle_t) = nullptr;
    cudssStatus_t (*pConfigCreate)(cudssConfig_t*) = nullptr;
    cudssStatus_t (*pConfigDestroy)(cudssConfig_t) = nullptr;
    cudssStatus_t (*pConfigSet)(cudssConfig_t, cudssConfigParam_t, const void*, size_t) = nullptr;
    cudssStatus_t (*pDataCreate)(cudssHandle_t, cudssData_t*) = nullptr;
    cudssStatus_t (*pDataDestroy)(cudssHandle_t, cudssData_t) = nullptr;
    cudssStatus_t (*pMatrixCreateCsr)(cudssMatrix_t*, int64_t, int64_t, int64_t, const void*, const void*, const void*, const void*, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudssMatrixType_t, cudssMatrixViewType_t, cudssIndexBase_t) = nullptr;
    cudssStatus_t (*pMatrixCreateDn)(cudssMatrix_t*, int64_t, int64_t, int64_t, const void*, cudaDataType_t, cudssLayout_t) = nullptr;
    cudssStatus_t (*pMatrixDestroy)(cudssMatrix_t) = nullptr;
    cudssStatus_t (*pExecute)(cudssHandle_t, int, cudssConfig_t, cudssData_t, cudssMatrix_t, cudssMatrix_t, cudssMatrix_t) = nullptr;
    bool ok = false;
};

CudssApi g_cudss;

bool ensure_cudss_init() {
    if (g_cudss.ok) return true;
    if (g_cudss.lib) return false;
    select_best_gpu();
    std::vector<std::string> paths;
    if (const char* env_p = std::getenv("WAVERATTLE_CUDSS_LIB")) {
        if (*env_p) paths.emplace_back(env_p);
    }
    if (const char* home = std::getenv("HOME")) {
        paths.emplace_back(std::string(home) + "/.local/lib/python3.10/site-packages/nvidia/cu12/lib/libcudss.so.1");
        paths.emplace_back(std::string(home) + "/.local/lib/python3.10/site-packages/nvidia/cu12/lib/libcudss.so.0");
    }
    paths.emplace_back("libcudss.so.1");
    paths.emplace_back("libcudss.so.0");
    paths.emplace_back("libcudss.so");
    for (const auto& p : paths) {
        g_cudss.lib = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (g_cudss.lib) break;
    }
    if (!g_cudss.lib) {
        g_cudss.lib = reinterpret_cast<void*>(1); // mark attempted
        return false;
    }
    g_cudss.pCreate = reinterpret_cast<decltype(g_cudss.pCreate)>(dlsym(g_cudss.lib, "cudssCreate"));
    g_cudss.pDestroy = reinterpret_cast<decltype(g_cudss.pDestroy)>(dlsym(g_cudss.lib, "cudssDestroy"));
    g_cudss.pConfigCreate = reinterpret_cast<decltype(g_cudss.pConfigCreate)>(dlsym(g_cudss.lib, "cudssConfigCreate"));
    g_cudss.pConfigDestroy = reinterpret_cast<decltype(g_cudss.pConfigDestroy)>(dlsym(g_cudss.lib, "cudssConfigDestroy"));
    g_cudss.pConfigSet = reinterpret_cast<decltype(g_cudss.pConfigSet)>(dlsym(g_cudss.lib, "cudssConfigSet"));
    g_cudss.pDataCreate = reinterpret_cast<decltype(g_cudss.pDataCreate)>(dlsym(g_cudss.lib, "cudssDataCreate"));
    g_cudss.pDataDestroy = reinterpret_cast<decltype(g_cudss.pDataDestroy)>(dlsym(g_cudss.lib, "cudssDataDestroy"));
    g_cudss.pMatrixCreateCsr = reinterpret_cast<decltype(g_cudss.pMatrixCreateCsr)>(dlsym(g_cudss.lib, "cudssMatrixCreateCsr"));
    g_cudss.pMatrixCreateDn = reinterpret_cast<decltype(g_cudss.pMatrixCreateDn)>(dlsym(g_cudss.lib, "cudssMatrixCreateDn"));
    g_cudss.pMatrixDestroy = reinterpret_cast<decltype(g_cudss.pMatrixDestroy)>(dlsym(g_cudss.lib, "cudssMatrixDestroy"));
    g_cudss.pExecute = reinterpret_cast<decltype(g_cudss.pExecute)>(dlsym(g_cudss.lib, "cudssExecute"));
    if (!g_cudss.pCreate || !g_cudss.pConfigCreate || !g_cudss.pConfigSet || !g_cudss.pDataCreate ||
        !g_cudss.pMatrixCreateCsr || !g_cudss.pMatrixCreateDn || !g_cudss.pMatrixDestroy || !g_cudss.pExecute) {
        return false;
    }
    if (g_cudss.pCreate(&g_cudss.handle) != CUDSS_STATUS_SUCCESS) return false;
    if (g_cudss.pConfigCreate(&g_cudss.config) != CUDSS_STATUS_SUCCESS) return false;
    if (g_cudss.pDataCreate(g_cudss.handle, &g_cudss.data) != CUDSS_STATUS_SUCCESS) return false;
    g_cudss.ok = true;
    return true;
}

uint64_t hash_csr_pattern(int32_t n_dof, int32_t nnz, const int32_t* row_ptr, const int32_t* col_idx) {
    uint64_t h = 1469598103934665603ULL ^ static_cast<uint64_t>(n_dof) ^ (static_cast<uint64_t>(nnz) << 24);
    int step_r = std::max(1, n_dof / 64);
    for (int i = 0; i <= n_dof; i += step_r) {
        h ^= static_cast<uint64_t>(row_ptr[i]);
        h *= 1099511628211ULL;
    }
    int step_c = std::max(1, nnz / 64);
    for (int i = 0; i < nnz; i += step_c) {
        h ^= static_cast<uint64_t>(col_idx[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

extern "C" int32_t cuda_cudss_available() {
    return ensure_cudss_init() ? 1 : 0;
}

extern "C" double cuda_sparse_solve_c64(
    int32_t n_dof,
    int32_t nnz,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const double* val_re,
    const double* val_im,
    const double* rhs_re,
    const double* rhs_im,
    int32_t n_rhs,
    int32_t is_symmetric,
    int32_t use_hybrid_mem,
    double* out_re,
    double* out_im
) {
    if (!ensure_cudss_init() || n_dof <= 0 || nnz <= 0 || n_rhs <= 0) return -1.0;

    std::vector<cuDoubleComplex> h_vals(nnz);
    for (int i = 0; i < nnz; ++i) {
        h_vals[i] = make_cuDoubleComplex(val_re[i], val_im[i]);
    }
    size_t rhs_len = static_cast<size_t>(n_dof) * n_rhs;
    std::vector<cuDoubleComplex> h_rhs(rhs_len);
    for (size_t i = 0; i < rhs_len; ++i) {
        h_rhs[i] = make_cuDoubleComplex(rhs_re[i], rhs_im[i]);
    }

    int32_t* d_row = nullptr;
    int32_t* d_col = nullptr;
    cuDoubleComplex* d_val = nullptr;
    cuDoubleComplex* d_rhs = nullptr;
    cuDoubleComplex* d_sol = nullptr;

    cudaMalloc(&d_row, static_cast<size_t>(n_dof + 1) * sizeof(int32_t));
    cudaMalloc(&d_col, static_cast<size_t>(nnz) * sizeof(int32_t));
    cudaMalloc(&d_val, static_cast<size_t>(nnz) * sizeof(cuDoubleComplex));
    cudaMalloc(&d_rhs, rhs_len * sizeof(cuDoubleComplex));
    cudaMalloc(&d_sol, rhs_len * sizeof(cuDoubleComplex));

    cudaMemcpy(d_row, row_ptr, static_cast<size_t>(n_dof + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col, col_idx, static_cast<size_t>(nnz) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_vals.data(), static_cast<size_t>(nnz) * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rhs, h_rhs.data(), rhs_len * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);
    cudaMemset(d_sol, 0, rhs_len * sizeof(cuDoubleComplex));

    int hybrid = (use_hybrid_mem || n_dof >= 60000) ? 1 : 0;
    g_cudss.pConfigSet(g_cudss.config, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &hybrid, sizeof(hybrid));

    cudssMatrix_t A = nullptr, x = nullptr, b = nullptr;
    cudssMatrixType_t mtype = is_symmetric ? CUDSS_MTYPE_SYMMETRIC : CUDSS_MTYPE_GENERAL;
    g_cudss.pMatrixCreateCsr(&A, n_dof, n_dof, nnz, d_row, nullptr, d_col, d_val, CUDA_R_32I, CUDA_R_32I, CUDA_C_64F, mtype, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
    g_cudss.pMatrixCreateDn(&b, n_dof, n_rhs, n_dof, d_rhs, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR);
    g_cudss.pMatrixCreateDn(&x, n_dof, n_rhs, n_dof, d_sol, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR);

    uint64_t pat_hash = hash_csr_pattern(n_dof, nnz, row_ptr, col_idx);
    bool same_pat = (g_cudss.cached_n == n_dof && g_cudss.cached_nnz == nnz && g_cudss.cached_sym == is_symmetric && g_cudss.cached_hash == pat_hash);
    if (!same_pat && g_cudss.cached_n > 0) {
        g_cudss.pConfigDestroy(g_cudss.config);
        g_cudss.pDataDestroy(g_cudss.handle, g_cudss.data);
        g_cudss.pConfigCreate(&g_cudss.config);
        g_cudss.pDataCreate(g_cudss.handle, &g_cudss.data);
        g_cudss.cached_n = -1;
    }

    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    cudssStatus_t st = CUDSS_STATUS_SUCCESS;
    if (!same_pat) {
        st = g_cudss.pExecute(g_cudss.handle, CUDSS_PHASE_ANALYSIS, g_cudss.config, g_cudss.data, A, x, b);
        if (st == CUDSS_STATUS_SUCCESS) {
            g_cudss.cached_n = n_dof;
            g_cudss.cached_nnz = nnz;
            g_cudss.cached_sym = is_symmetric;
            g_cudss.cached_hash = pat_hash;
        }
    }
    if (st == CUDSS_STATUS_SUCCESS) {
        st = g_cudss.pExecute(g_cudss.handle, same_pat ? CUDSS_PHASE_FACTORIZATION : CUDSS_PHASE_FACTORIZATION, g_cudss.config, g_cudss.data, A, x, b);
    }
    if (st == CUDSS_STATUS_SUCCESS) {
        st = g_cudss.pExecute(g_cudss.handle, CUDSS_PHASE_SOLVE, g_cudss.config, g_cudss.data, A, x, b);
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    if (st == CUDSS_STATUS_SUCCESS) {
        std::vector<cuDoubleComplex> h_sol(rhs_len);
        cudaMemcpy(h_sol.data(), d_sol, rhs_len * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < rhs_len; ++i) {
            out_re[i] = cuCreal(h_sol[i]);
            out_im[i] = cuCimag(h_sol[i]);
        }
    }

    g_cudss.pMatrixDestroy(A);
    g_cudss.pMatrixDestroy(b);
    g_cudss.pMatrixDestroy(x);
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_val); cudaFree(d_rhs); cudaFree(d_sol);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    return (st == CUDSS_STATUS_SUCCESS) ? (static_cast<double>(ms) * 1e-3) : -1.0;
}

// ---- CUDA Burton-Miller BEM for Dual-Ear Reciprocal HRTF ----
namespace {

__device__ __constant__ double c_dun_b[7][3] = {
    {1.0/3.0, 1.0/3.0, 1.0/3.0},
    {0.059715871789770, 0.470142064105115, 0.470142064105115},
    {0.470142064105115, 0.059715871789770, 0.470142064105115},
    {0.470142064105115, 0.470142064105115, 0.059715871789770},
    {0.797426985353087, 0.101286507323456, 0.101286507323456},
    {0.101286507323456, 0.797426985353087, 0.101286507323456},
    {0.101286507323456, 0.101286507323456, 0.797426985353087}
};
__device__ __constant__ double c_dun_w[7] = {
    0.225, 0.132394152788506, 0.132394152788506, 0.132394152788506,
    0.125939180544827, 0.125939180544827, 0.125939180544827
};
__device__ __constant__ double c_gl3_t[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
__device__ __constant__ double c_gl3_w[3] = {5.0/18.0, 8.0/18.0, 5.0/18.0};

__device__ inline cuDoubleComplex c_exp_ik(double kr) {
    double s, c;
    sincos(kr, &s, &c);
    return make_cuDoubleComplex(c, s);
}

__global__ void bem_assemble_kernel(
    int32_t n_tris,
    const double* __restrict__ v0,
    const double* __restrict__ v1,
    const double* __restrict__ v2,
    const double* __restrict__ cen,
    const double* __restrict__ nrm,
    const double* __restrict__ area,
    double k, cuDoubleComplex eta,
    cuDoubleComplex* __restrict__ A_col, // [n_tris * n_tris], col-major: j * n_tris + i
    cuDoubleComplex* __restrict__ inv_diag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n_tris || j >= n_tris) return;

    constexpr double INV4PI = 1.0 / (4.0 * 3.14159265358979323846);
    double x0 = cen[3*i], x1 = cen[3*i+1], x2 = cen[3*i+2];
    double nx0 = nrm[3*i], nx1 = nrm[3*i+1], nx2 = nrm[3*i+2];

    cuDoubleComplex val;
    if (i == j) {
        double pv[3][3] = {
            {v0[3*j], v0[3*j+1], v0[3*j+2]},
            {v1[3*j], v1[3*j+1], v1[3*j+2]},
            {v2[3*j], v2[3*j+1], v2[3*j+2]}
        };
        cuDoubleComplex int_G = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex H_edge = make_cuDoubleComplex(0.0, 0.0);
        for (int e = 0; e < 3; ++e) {
            const double* va = pv[e];
            const double* vb = pv[(e + 1) % 3];
            double se1[3] = {va[0] - x0, va[1] - x1, va[2] - x2};
            double se2[3] = {vb[0] - x0, vb[1] - x1, vb[2] - x2};
            double cx = se1[1]*se2[2] - se1[2]*se2[1];
            double cy = se1[2]*se2[0] - se1[0]*se2[2];
            double cz = se1[0]*se2[1] - se1[1]*se2[0];
            double sub_area = 0.5 * sqrt(cx*cx + cy*cy + cz*cz);
            for (int iu = 0; iu < 3; ++iu) {
                double u = c_gl3_t[iu], wu = c_gl3_w[iu];
                for (int iv = 0; iv < 3; ++iv) {
                    double v = c_gl3_t[iv], wv = c_gl3_w[iv];
                    double y0 = (1.0 - u) * x0 + u * ((1.0 - v) * va[0] + v * vb[0]);
                    double y1 = (1.0 - u) * x1 + u * ((1.0 - v) * va[1] + v * vb[1]);
                    double y2 = (1.0 - u) * x2 + u * ((1.0 - v) * va[2] + v * vb[2]);
                    double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                    double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                    cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex((2.0 * sub_area * u * wu * wv * INV4PI) / r, 0.0));
                    int_G = cuCadd(int_G, g);
                }
            }
            double dl[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
            for (int iv = 0; iv < 3; ++iv) {
                double v = c_gl3_t[iv], wv = c_gl3_w[iv];
                double y0 = va[0] + v * dl[0], y1 = va[1] + v * dl[1], y2 = va[2] + v * dl[2];
                double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
                cuDoubleComplex dG_dr = cuCdiv(cuCmul(make_cuDoubleComplex(-1.0 / r, k), g), make_cuDoubleComplex(r, 0.0));
                double crx = ry * dl[2] - rz * dl[1];
                double cry = rz * dl[0] - rx * dl[2];
                double crz = rx * dl[1] - ry * dl[0];
                double proj = wv * (nx0*crx + nx1*cry + nx2*crz);
                H_edge = cuCadd(H_edge, cuCmul(dG_dr, make_cuDoubleComplex(proj, 0.0)));
            }
        }
        cuDoubleComplex H_ij = cuCsub(cuCmul(make_cuDoubleComplex(k * k, 0.0), int_G), H_edge);
        val = cuCsub(make_cuDoubleComplex(0.5, 0.0), cuCmul(eta, H_ij));
        double nr2 = cuCreal(val)*cuCreal(val) + cuCimag(val)*cuCimag(val);
        cuDoubleComplex inv = (nr2 > 1e-30)
            ? make_cuDoubleComplex(cuCreal(val)/nr2, -cuCimag(val)/nr2)
            : make_cuDoubleComplex(1.0, 0.0);
        inv_diag[i] = inv;
    } else {
        double dx_c = x0 - cen[3*j], dy_c = x1 - cen[3*j+1], dz_c = x2 - cen[3*j+2];
        double dist2 = dx_c*dx_c + dy_c*dy_c + dz_c*dz_c;
        double aj = area[j];
        double ny0 = nrm[3*j], ny1 = nrm[3*j+1], ny2 = nrm[3*j+2];
        cuDoubleComplex K_ij = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex H_ij = make_cuDoubleComplex(0.0, 0.0);

        if (dist2 < 16.0 * aj) {
            double nx_dot_ny = nx0*ny0 + nx1*ny1 + nx2*ny2;
            cuDoubleComplex int_G = make_cuDoubleComplex(0.0, 0.0);
            for (int q = 0; q < 7; ++q) {
                double b0 = c_dun_b[q][0], b1 = c_dun_b[q][1], b2 = c_dun_b[q][2];
                double y0 = b0*v0[3*j] + b1*v1[3*j] + b2*v2[3*j];
                double y1 = b0*v0[3*j+1] + b1*v1[3*j+1] + b2*v2[3*j+1];
                double y2 = b0*v0[3*j+2] + b1*v1[3*j+2] + b2*v2[3*j+2];
                double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
                cuDoubleComplex dG_dr_r = cuCdiv(cuCmul(make_cuDoubleComplex(-1.0 / r, k), g), make_cuDoubleComplex(r, 0.0));
                double r_dot_ny = rx*ny0 + ry*ny1 + rz*ny2;
                double wt = c_dun_w[q] * aj;
                K_ij = cuCadd(K_ij, cuCmul(dG_dr_r, make_cuDoubleComplex(-wt * r_dot_ny, 0.0)));
                int_G = cuCadd(int_G, cuCmul(g, make_cuDoubleComplex(wt, 0.0)));
            }
            H_ij = cuCmul(make_cuDoubleComplex(k * k * nx_dot_ny, 0.0), int_G);
            double pv[3][3] = {
                {v0[3*j], v0[3*j+1], v0[3*j+2]},
                {v1[3*j], v1[3*j+1], v1[3*j+2]},
                {v2[3*j], v2[3*j+1], v2[3*j+2]}
            };
            for (int e = 0; e < 3; ++e) {
                const double* va = pv[e];
                const double* vb = pv[(e + 1) % 3];
                double dl[3] = {vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]};
                for (int iv = 0; iv < 3; ++iv) {
                    double v = c_gl3_t[iv], wv = c_gl3_w[iv];
                    double y0 = va[0] + v * dl[0], y1 = va[1] + v * dl[1], y2 = va[2] + v * dl[2];
                    double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                    double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                    cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
                    cuDoubleComplex dG_dr_r = cuCdiv(cuCmul(make_cuDoubleComplex(-1.0 / r, k), g), make_cuDoubleComplex(r, 0.0));
                    double crx = ry * dl[2] - rz * dl[1];
                    double cry = rz * dl[0] - rx * dl[2];
                    double crz = rx * dl[1] - ry * dl[0];
                    double proj = wv * (nx0*crx + nx1*cry + nx2*crz);
                    H_ij = cuCsub(H_ij, cuCmul(dG_dr_r, make_cuDoubleComplex(proj, 0.0)));
                }
            }
        } else {
            double r = fmax(sqrt(dist2), 1e-12);
            cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
            cuDoubleComplex ik_m1r = make_cuDoubleComplex(-1.0 / r, k);
            cuDoubleComplex dG_dr = cuCmul(ik_m1r, g);
            double r_dn_y = (dx_c*ny0 + dy_c*ny1 + dz_c*ny2) / r;
            double r_dn_x = (dx_c*nx0 + dy_c*nx1 + dz_c*nx2) / r;
            double nx_dot_ny = nx0*ny0 + nx1*ny1 + nx2*ny2;
            K_ij = cuCmul(dG_dr, make_cuDoubleComplex(-aj * r_dn_y, 0.0));
            cuDoubleComplex d2G_dr2 = cuCmul(cuCadd(cuCmul(ik_m1r, ik_m1r), make_cuDoubleComplex(1.0 / (r * r), 0.0)), g);
            cuDoubleComplex t1 = cuCmul(d2G_dr2, make_cuDoubleComplex(r_dn_x * r_dn_y, 0.0));
            cuDoubleComplex t2 = cuCmul(cuCdiv(dG_dr, make_cuDoubleComplex(r, 0.0)), make_cuDoubleComplex(nx_dot_ny - r_dn_x * r_dn_y, 0.0));
            H_ij = cuCmul(cuCadd(t1, t2), make_cuDoubleComplex(-aj, 0.0));
        }
        val = cuCsub(cuCmul(make_cuDoubleComplex(-1.0, 0.0), K_ij), cuCmul(eta, H_ij));
    }
    A_col[static_cast<size_t>(j) * n_tris + i] = val;
}

__global__ void bem_hrtf_rhs_kernel(
    int32_t n_tris, int32_t n_src,
    const int32_t* __restrict__ src_idx,
    const cuDoubleComplex* __restrict__ src_q,
    const double* __restrict__ v0,
    const double* __restrict__ v1,
    const double* __restrict__ v2,
    const double* __restrict__ cen,
    const double* __restrict__ nrm,
    const double* __restrict__ area,
    double k, cuDoubleComplex eta,
    cuDoubleComplex* __restrict__ out_rhs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tris) return;
    constexpr double INV4PI = 1.0 / (4.0 * 3.14159265358979323846);
    double x0 = cen[3*i], x1 = cen[3*i+1], x2 = cen[3*i+2];
    double nx0 = nrm[3*i], nx1 = nrm[3*i+1], nx2 = nrm[3*i+2];
    cuDoubleComplex acc = make_cuDoubleComplex(0.0, 0.0);

    for (int s = 0; s < n_src; ++s) {
        int j = src_idx[s];
        cuDoubleComplex G_ij = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex Kp_ij = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex jump = make_cuDoubleComplex(0.0, 0.0);
        if (i == j) {
            jump = make_cuDoubleComplex(0.5, 0.0);
            double pv[3][3] = {
                {v0[3*j], v0[3*j+1], v0[3*j+2]},
                {v1[3*j], v1[3*j+1], v1[3*j+2]},
                {v2[3*j], v2[3*j+1], v2[3*j+2]}
            };
            for (int e = 0; e < 3; ++e) {
                const double* va = pv[e];
                const double* vb = pv[(e + 1) % 3];
                double se1[3] = {va[0] - x0, va[1] - x1, va[2] - x2};
                double se2[3] = {vb[0] - x0, vb[1] - x1, vb[2] - x2};
                double cx = se1[1]*se2[2] - se1[2]*se2[1];
                double cy = se1[2]*se2[0] - se1[0]*se2[2];
                double cz = se1[0]*se2[1] - se1[1]*se2[0];
                double sub_area = 0.5 * sqrt(cx*cx + cy*cy + cz*cz);
                for (int iu = 0; iu < 3; ++iu) {
                    double u = c_gl3_t[iu], wu = c_gl3_w[iu];
                    for (int iv = 0; iv < 3; ++iv) {
                        double v = c_gl3_t[iv], wv = c_gl3_w[iv];
                        double y0 = (1.0 - u) * x0 + u * ((1.0 - v) * va[0] + v * vb[0]);
                        double y1 = (1.0 - u) * x1 + u * ((1.0 - v) * va[1] + v * vb[1]);
                        double y2 = (1.0 - u) * x2 + u * ((1.0 - v) * va[2] + v * vb[2]);
                        double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                        double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                        cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex((2.0 * sub_area * u * wu * wv * INV4PI) / r, 0.0));
                        G_ij = cuCadd(G_ij, g);
                    }
                }
            }
        } else {
            double dx_c = x0 - cen[3*j], dy_c = x1 - cen[3*j+1], dz_c = x2 - cen[3*j+2];
            double dist2 = dx_c*dx_c + dy_c*dy_c + dz_c*dz_c;
            double aj = area[j];
            if (dist2 < 16.0 * aj) {
                for (int q = 0; q < 7; ++q) {
                    double b0 = c_dun_b[q][0], b1 = c_dun_b[q][1], b2 = c_dun_b[q][2];
                    double y0 = b0*v0[3*j] + b1*v1[3*j] + b2*v2[3*j];
                    double y1 = b0*v0[3*j+1] + b1*v1[3*j+1] + b2*v2[3*j+1];
                    double y2 = b0*v0[3*j+2] + b1*v1[3*j+2] + b2*v2[3*j+2];
                    double rx = x0 - y0, ry = x1 - y1, rz = x2 - y2;
                    double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-12);
                    cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
                    cuDoubleComplex dG_dr_r = cuCdiv(cuCmul(make_cuDoubleComplex(-1.0 / r, k), g), make_cuDoubleComplex(r, 0.0));
                    double r_dot_nx = rx*nx0 + ry*nx1 + rz*nx2;
                    double wt = c_dun_w[q] * aj;
                    G_ij = cuCadd(G_ij, cuCmul(g, make_cuDoubleComplex(wt, 0.0)));
                    Kp_ij = cuCadd(Kp_ij, cuCmul(dG_dr_r, make_cuDoubleComplex(wt * r_dot_nx, 0.0)));
                }
            } else {
                double r = fmax(sqrt(dist2), 1e-12);
                cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
                cuDoubleComplex dG_dr = cuCmul(make_cuDoubleComplex(-1.0 / r, k), g);
                double r_dn_x = (dx_c*nx0 + dy_c*nx1 + dz_c*nx2) / r;
                G_ij = cuCmul(g, make_cuDoubleComplex(aj, 0.0));
                Kp_ij = cuCmul(dG_dr, make_cuDoubleComplex(aj * r_dn_x, 0.0));
            }
        }
        cuDoubleComplex term = cuCadd(G_ij, cuCmul(eta, cuCadd(jump, Kp_ij)));
        acc = cuCsub(acc, cuCmul(term, src_q[s]));
    }
    out_rhs[i] = acc;
}

__global__ void bem_diag_prec_kernel(int n, const cuDoubleComplex* __restrict__ inv_diag, const cuDoubleComplex* __restrict__ in, cuDoubleComplex* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cuCmul(inv_diag[i], in[i]);
}

__global__ void bem_eval_hrtf_kernel(
    int32_t n_tris, int32_t n_src, int32_t n_eval,
    const cuDoubleComplex* __restrict__ x_surf,
    const int32_t* __restrict__ src_idx,
    const cuDoubleComplex* __restrict__ src_q,
    cuDoubleComplex Q_tot,
    const double* __restrict__ cen,
    const double* __restrict__ nrm,
    const double* __restrict__ area,
    const float* __restrict__ eval_pts,
    double k, double ref_x, double ref_y, double ref_z, int32_t normalize_hrtf,
    float* __restrict__ out_eval_ri
) {
    int e_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (e_i >= n_eval) return;
    constexpr double INV4PI = 1.0 / (4.0 * 3.14159265358979323846);
    double ex = eval_pts[3*e_i], ey = eval_pts[3*e_i+1], ez = eval_pts[3*e_i+2];
    cuDoubleComplex p_rad = make_cuDoubleComplex(0.0, 0.0);

    for (int j = 0; j < n_tris; ++j) {
        double rx = ex - cen[3*j], ry = ey - cen[3*j+1], rz = ez - cen[3*j+2];
        double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
        cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
        cuDoubleComplex dG_dr = cuCmul(make_cuDoubleComplex(-1.0 / r, k), g);
        double r_dn_y = (rx*nrm[3*j] + ry*nrm[3*j+1] + rz*nrm[3*j+2]) / r;
        cuDoubleComplex pj = x_surf[j];
        p_rad = cuCadd(p_rad, cuCmul(cuCmul(dG_dr, make_cuDoubleComplex(-area[j] * r_dn_y, 0.0)), pj));
    }
    for (int s = 0; s < n_src; ++s) {
        int j = src_idx[s];
        double rx = ex - cen[3*j], ry = ey - cen[3*j+1], rz = ez - cen[3*j+2];
        double r = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
        cuDoubleComplex g = cuCmul(c_exp_ik(k * r), make_cuDoubleComplex(INV4PI / r, 0.0));
        p_rad = cuCsub(p_rad, cuCmul(cuCmul(g, make_cuDoubleComplex(area[j], 0.0)), src_q[s]));
    }
    if (normalize_hrtf) {
        double rx = ex - ref_x, ry = ey - ref_y, rz = ez - ref_z;
        double rr = fmax(sqrt(rx*rx + ry*ry + rz*rz), 1e-9);
        cuDoubleComplex p_ref = cuCmul(cuCmul(c_exp_ik(k * rr), make_cuDoubleComplex(-INV4PI / rr, 0.0)), Q_tot);
        double m = cuCabs(p_ref);
        if (m > 1e-30) p_rad = cuCdiv(p_rad, p_ref);
    }
    out_eval_ri[2 * e_i] = static_cast<float>(cuCreal(p_rad));
    out_eval_ri[2 * e_i + 1] = static_cast<float>(cuCimag(p_rad));
}

} // namespace

extern "C" double cuda_bem_hrtf_3d(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const float* freqs, int32_t n_freqs,
    float c, float rho,
    int32_t n_rhs,
    const int32_t* src_tri_offsets,
    const int32_t* src_tri_idx,
    const float* src_q_ri,
    int32_t velocity_mode,
    const float* eval_pts, int32_t n_eval,
    float ref_x, float ref_y, float ref_z,
    int32_t normalize_hrtf,
    float tol, int32_t max_iter,
    float* out_p_surf_ri,
    float* out_p_eval_ri
) {
    (void)n_verts;
    if (select_best_gpu() < 0 || n_tris <= 0 || n_freqs <= 0 || n_rhs <= 0) return -1.0;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    size_t mat_bytes = static_cast<size_t>(n_tris) * n_tris * sizeof(cuDoubleComplex);
    if (mat_bytes > (free_b * 85) / 100) return -1.0;

    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
        cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    }

    std::vector<double> h_v0(n_tris * 3), h_v1(n_tris * 3), h_v2(n_tris * 3), h_cen(n_tris * 3), h_nrm(n_tris * 3), h_area(n_tris);
    for (int t = 0; t < n_tris; ++t) {
        int i0 = tris[3*t], i1 = tris[3*t+1], i2 = tris[3*t+2];
        double p0[3] = {verts[3*i0], verts[3*i0+1], verts[3*i0+2]};
        double p1[3] = {verts[3*i1], verts[3*i1+1], verts[3*i1+2]};
        double p2[3] = {verts[3*i2], verts[3*i2+1], verts[3*i2+2]};
        for (int d = 0; d < 3; ++d) {
            h_v0[3*t+d] = p0[d]; h_v1[3*t+d] = p1[d]; h_v2[3*t+d] = p2[d];
            h_cen[3*t+d] = (p0[d] + p1[d] + p2[d]) / 3.0;
        }
        double e1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
        double e2[3] = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
        double nx = e1[1]*e2[2] - e1[2]*e2[1], ny = e1[2]*e2[0] - e1[0]*e2[2], nz = e1[0]*e2[1] - e1[1]*e2[0];
        double len = sqrt(nx*nx + ny*ny + nz*nz);
        h_area[t] = 0.5 * len;
        double invl = 1.0 / fmax(len, 1e-18);
        h_nrm[3*t] = nx * invl; h_nrm[3*t+1] = ny * invl; h_nrm[3*t+2] = nz * invl;
    }

    double *d_v0, *d_v1, *d_v2, *d_cen, *d_nrm, *d_area;
    cudaMalloc(&d_v0, n_tris * 3 * sizeof(double));
    cudaMalloc(&d_v1, n_tris * 3 * sizeof(double));
    cudaMalloc(&d_v2, n_tris * 3 * sizeof(double));
    cudaMalloc(&d_cen, n_tris * 3 * sizeof(double));
    cudaMalloc(&d_nrm, n_tris * 3 * sizeof(double));
    cudaMalloc(&d_area, n_tris * sizeof(double));
    cudaMemcpy(d_v0, h_v0.data(), n_tris * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v1, h_v1.data(), n_tris * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v2, h_v2.data(), n_tris * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cen, h_cen.data(), n_tris * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nrm, h_nrm.data(), n_tris * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_area, h_area.data(), n_tris * sizeof(double), cudaMemcpyHostToDevice);

    float *d_eval_pts = nullptr, *d_eval_out = nullptr;
    if (n_eval > 0) {
        cudaMalloc(&d_eval_pts, n_eval * 3 * sizeof(float));
        cudaMalloc(&d_eval_out, n_eval * 2 * sizeof(float));
        cudaMemcpy(d_eval_pts, eval_pts, n_eval * 3 * sizeof(float), cudaMemcpyHostToDevice);
    }

    int m = std::min(80, n_tris);
    cuDoubleComplex *d_A = nullptr, *d_inv_diag = nullptr, *d_rhs = nullptr, *d_w = nullptr, *d_r0 = nullptr, *d_z = nullptr;
    cuDoubleComplex *d_V = nullptr, *d_Z = nullptr;
    cudaMalloc(&d_A, mat_bytes);
    cudaMalloc(&d_inv_diag, n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_rhs, n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_w, n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_r0, n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_z, n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_V, static_cast<size_t>(m + 1) * n_tris * sizeof(cuDoubleComplex));
    cudaMalloc(&d_Z, static_cast<size_t>(m) * n_tris * sizeof(cuDoubleComplex));

    std::vector<cuDoubleComplex*> d_x_prev(n_rhs, nullptr);
    for (int r = 0; r < n_rhs; ++r) {
        cudaMalloc(&d_x_prev[r], n_tris * sizeof(cuDoubleComplex));
        cudaMemset(d_x_prev[r], 0, n_tris * sizeof(cuDoubleComplex));
    }

    int total_src = src_tri_offsets[n_rhs];
    int32_t* d_src_idx = nullptr;
    cuDoubleComplex* d_src_q = nullptr;
    cudaMalloc(&d_src_idx, std::max(1, total_src) * sizeof(int32_t));
    cudaMalloc(&d_src_q, std::max(1, total_src) * sizeof(cuDoubleComplex));
    if (total_src > 0) {
        cudaMemcpy(d_src_idx, src_tri_idx, total_src * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    std::vector<cuDoubleComplex> h_q(total_src);
    std::vector<cuDoubleComplex> h_H((m + 1) * m), h_cs(m), h_sn(m), h_g(m + 1);
    std::vector<cuDoubleComplex> h_surf_tmp(out_p_surf_ri ? n_tris : 0);

    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    const double PI_D = 3.14159265358979323846;
    const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    dim3 blk2(16, 16), grd2((n_tris + 15) / 16, (n_tris + 15) / 16);
    int blk1 = 256, grd1 = (n_tris + 255) / 256;

    for (int f_i = 0; f_i < n_freqs; ++f_i) {
        double k = 2.0 * PI_D * static_cast<double>(freqs[f_i]) / static_cast<double>(c);
        cuDoubleComplex eta = make_cuDoubleComplex(0.0, 1.0 / fmax(k, 1e-6));
        cuDoubleComplex vel_scale = velocity_mode ? make_cuDoubleComplex(0.0, k * static_cast<double>(rho) * static_cast<double>(c)) : make_cuDoubleComplex(1.0, 0.0);

        bem_assemble_kernel<<<grd2, blk2>>>(n_tris, d_v0, d_v1, d_v2, d_cen, d_nrm, d_area, k, eta, d_A, d_inv_diag);

        for (int s = 0; s < total_src; ++s) {
            cuDoubleComplex q0 = make_cuDoubleComplex(src_q_ri[2*s], src_q_ri[2*s+1]);
            h_q[s] = cuCmul(q0, vel_scale);
        }
        if (total_src > 0) {
            cudaMemcpy(d_src_q, h_q.data(), total_src * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);
        }

        for (int r_idx = 0; r_idx < n_rhs; ++r_idx) {
            int s_beg = src_tri_offsets[r_idx], s_end = src_tri_offsets[r_idx + 1];
            int n_src_r = s_end - s_beg;
            cuDoubleComplex Q_tot = make_cuDoubleComplex(0.0, 0.0);
            for (int s = s_beg; s < s_end; ++s) {
                Q_tot = cuCadd(Q_tot, cuCmul(make_cuDoubleComplex(h_area[src_tri_idx[s]], 0.0), h_q[s]));
            }

            bem_hrtf_rhs_kernel<<<grd1, blk1>>>(
                n_tris, n_src_r, d_src_idx + s_beg, d_src_q + s_beg,
                d_v0, d_v1, d_v2, d_cen, d_nrm, d_area, k, eta, d_rhs
            );

            double b_norm = 0.0;
            cublasDznrm2(handle, n_tris, d_rhs, 1, &b_norm);
            cuDoubleComplex* d_x = d_x_prev[r_idx];
            if (b_norm > 1e-30) {
                for (int outer = 0; outer < (max_iter + m - 1) / m; ++outer) {
                    cublasZgemv(handle, CUBLAS_OP_N, n_tris, n_tris, &one, d_A, n_tris, d_x, 1, &zero, d_w, 1);
                    cudaMemcpy(d_r0, d_rhs, n_tris * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice);
                    cuDoubleComplex neg_one = make_cuDoubleComplex(-1.0, 0.0);
                    cublasZaxpy(handle, n_tris, &neg_one, d_w, 1, d_r0, 1);
                    double beta = 0.0;
                    cublasDznrm2(handle, n_tris, d_r0, 1, &beta);
                    if (beta / b_norm < static_cast<double>(tol)) break;

                    double inv_beta = 1.0 / beta;
                    cudaMemcpy(d_V, d_r0, n_tris * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice);
                    cublasZdscal(handle, n_tris, &inv_beta, d_V, 1);
                    std::fill(h_g.begin(), h_g.end(), zero);
                    h_g[0] = make_cuDoubleComplex(beta, 0.0);

                    int j_end = 0;
                    for (int j = 0; j < m; ++j) {
                        cuDoubleComplex* d_vj = d_V + static_cast<size_t>(j) * n_tris;
                        cuDoubleComplex* d_zj = d_Z + static_cast<size_t>(j) * n_tris;
                        bem_diag_prec_kernel<<<grd1, blk1>>>(n_tris, d_inv_diag, d_vj, d_zj);
                        cublasZgemv(handle, CUBLAS_OP_N, n_tris, n_tris, &one, d_A, n_tris, d_zj, 1, &zero, d_w, 1);

                        // Twice-pass Modified Gram-Schmidt for FP64 orthogonality
                        for (int i = 0; i <= j; ++i) {
                            cuDoubleComplex hij = zero;
                            cublasZdotc(handle, n_tris, d_V + static_cast<size_t>(i) * n_tris, 1, d_w, 1, &hij);
                            h_H[i * m + j] = hij;
                            cuDoubleComplex neg_hij = make_cuDoubleComplex(-cuCreal(hij), -cuCimag(hij));
                            cublasZaxpy(handle, n_tris, &neg_hij, d_V + static_cast<size_t>(i) * n_tris, 1, d_w, 1);
                        }
                        for (int i = 0; i <= j; ++i) {
                            cuDoubleComplex corr = zero;
                            cublasZdotc(handle, n_tris, d_V + static_cast<size_t>(i) * n_tris, 1, d_w, 1, &corr);
                            h_H[i * m + j] = cuCadd(h_H[i * m + j], corr);
                            cuDoubleComplex neg_corr = make_cuDoubleComplex(-cuCreal(corr), -cuCimag(corr));
                            cublasZaxpy(handle, n_tris, &neg_corr, d_V + static_cast<size_t>(i) * n_tris, 1, d_w, 1);
                        }
                        double h_next = 0.0;
                        cublasDznrm2(handle, n_tris, d_w, 1, &h_next);
                        h_H[(j + 1) * m + j] = make_cuDoubleComplex(h_next, 0.0);
                        if (h_next > 1e-15) {
                            double inv_hn = 1.0 / h_next;
                            cuDoubleComplex* d_vnp = d_V + static_cast<size_t>(j + 1) * n_tris;
                            cudaMemcpy(d_vnp, d_w, n_tris * sizeof(cuDoubleComplex), cudaMemcpyDeviceToDevice);
                            cublasZdscal(handle, n_tris, &inv_hn, d_vnp, 1);
                        }
                        for (int i = 0; i < j; ++i) {
                            cuDoubleComplex cs_c = cuConj(h_cs[i]), sn_c = cuConj(h_sn[i]);
                            cuDoubleComplex tmp_h = cuCadd(cuCmul(cs_c, h_H[i * m + j]), cuCmul(sn_c, h_H[(i + 1) * m + j]));
                            h_H[(i + 1) * m + j] = cuCsub(cuCmul(h_cs[i], h_H[(i + 1) * m + j]), cuCmul(h_sn[i], h_H[i * m + j]));
                            h_H[i * m + j] = tmp_h;
                        }
                        cuDoubleComplex hjj = h_H[j * m + j], hj1 = h_H[(j + 1) * m + j];
                        double denom = sqrt(cuCreal(hjj)*cuCreal(hjj) + cuCimag(hjj)*cuCimag(hjj) + cuCreal(hj1)*cuCreal(hj1) + cuCimag(hj1)*cuCimag(hj1));
                        if (denom > 1e-30) {
                            h_cs[j] = make_cuDoubleComplex(cuCreal(hjj)/denom, cuCimag(hjj)/denom);
                            h_sn[j] = make_cuDoubleComplex(cuCreal(hj1)/denom, cuCimag(hj1)/denom);
                        } else {
                            h_cs[j] = one; h_sn[j] = zero;
                        }
                        h_H[j * m + j] = cuCadd(cuCmul(cuConj(h_cs[j]), hjj), cuCmul(cuConj(h_sn[j]), hj1));
                        h_H[(j + 1) * m + j] = zero;
                        cuDoubleComplex gj = h_g[j];
                        h_g[j] = cuCmul(cuConj(h_cs[j]), gj);
                        h_g[j + 1] = cuCmul(make_cuDoubleComplex(-cuCreal(h_sn[j]), -cuCimag(h_sn[j])), gj);
                        j_end = j + 1;
                        if (cuCabs(h_g[j + 1]) / b_norm < static_cast<double>(tol)) break;
                    }
                    std::vector<cuDoubleComplex> h_y(j_end, zero);
                    for (int i = j_end - 1; i >= 0; --i) {
                        cuDoubleComplex s = h_g[i];
                        for (int q = i + 1; q < j_end; ++q) s = cuCsub(s, cuCmul(h_H[i * m + q], h_y[q]));
                        h_y[i] = cuCdiv(s, h_H[i * m + i]);
                    }
                    for (int j = 0; j < j_end; ++j) {
                        cublasZaxpy(handle, n_tris, &h_y[j], d_Z + static_cast<size_t>(j) * n_tris, 1, d_x, 1);
                    }
                    if (cuCabs(h_g[j_end]) / b_norm < static_cast<double>(tol)) break;
                }
            }

            if (out_p_surf_ri) {
                cudaMemcpy(h_surf_tmp.data(), d_x, n_tris * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
                float* dst_s = out_p_surf_ri + (static_cast<size_t>(f_i) * n_rhs + r_idx) * n_tris * 2;
                for (int i = 0; i < n_tris; ++i) {
                    dst_s[2*i] = static_cast<float>(cuCreal(h_surf_tmp[i]));
                    dst_s[2*i+1] = static_cast<float>(cuCimag(h_surf_tmp[i]));
                }
            }

            if (n_eval > 0 && out_p_eval_ri) {
                int grd_e = (n_eval + 255) / 256;
                bem_eval_hrtf_kernel<<<grd_e, 256>>>(
                    n_tris, n_src_r, n_eval, d_x, d_src_idx + s_beg, d_src_q + s_beg, Q_tot,
                    d_cen, d_nrm, d_area, d_eval_pts, k, ref_x, ref_y, ref_z, normalize_hrtf, d_eval_out
                );
                float* dst_e = out_p_eval_ri + (static_cast<size_t>(f_i) * n_rhs + r_idx) * n_eval * 2;
                cudaMemcpy(dst_e, d_eval_out, n_eval * 2 * sizeof(float), cudaMemcpyDeviceToHost);
            }
        }
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    for (int r = 0; r < n_rhs; ++r) cudaFree(d_x_prev[r]);
    cudaFree(d_v0); cudaFree(d_v1); cudaFree(d_v2); cudaFree(d_cen); cudaFree(d_nrm); cudaFree(d_area);
    if (d_eval_pts) cudaFree(d_eval_pts);
    if (d_eval_out) cudaFree(d_eval_out);
    cudaFree(d_A); cudaFree(d_inv_diag); cudaFree(d_rhs); cudaFree(d_w); cudaFree(d_r0); cudaFree(d_z);
    cudaFree(d_V); cudaFree(d_Z); cudaFree(d_src_idx); cudaFree(d_src_q);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

// ---- CUDA Persistent Room Scene & Batched 8-Band Spatial Audio Raytracer ----
namespace {

struct alignas(16) GpuBvhNode {
    float4 b0; // (minx, miny, minz, __int_as_float(left_or_first))
    float4 b1; // (maxx, maxy, maxz, __int_as_float(count))
};

struct alignas(16) GpuTri {
    float4 v0m; // (v0.x, v0.y, v0.z, __int_as_float(mat_id))
    float4 e1p; // (e1.x, e1.y, e1.z, 0)
    float4 e2p; // (e2.x, e2.y, e2.z, 0)
    float4 nmp; // (nrm.x, nrm.y, nrm.z, 0)
};

struct alignas(16) GpuSharpEdge {
    float4 a_len;    // (A.x, A.y, A.z, ab_len)
    float4 e_th;     // (e_hat.x, e_hat.y, e_hat.z, theta_w)
    float4 t_nu;     // (t_ref.x, t_ref.y, t_ref.z, nu)
    float4 b_pad;    // (b_ref.x, b_ref.y, b_ref.z, 0)
};

struct GpuRoomScene {
    GpuBvhNode* d_nodes = nullptr;
    GpuTri* d_tris = nullptr;
    float* d_abs = nullptr;
    float* d_scat = nullptr;
    GpuSharpEdge* d_edges = nullptr;
    int32_t n_nodes = 0;
    int32_t n_tris = 0;
    int32_t n_mats = 0;
    int32_t n_edges = 0;
};

std::mutex g_gpu_scene_mtx;
std::unordered_map<int32_t, GpuRoomScene> g_gpu_scenes;

__device__ __constant__ float c_iso_atten[8] = {
    0.0004f, 0.0012f, 0.0028f, 0.0052f, 0.0102f, 0.0290f, 0.0950f, 0.3000f
};
__device__ __constant__ float c_band_hz[8] = {
    125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f, 16000.0f
};

__device__ inline float gpu_rand(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return static_cast<float>(s >> 40) * (1.0f / 16777216.0f);
}

__device__ inline void gpu_sn3d(float ux, float uy, float uz, int order, float* out) {
    out[0] = 1.0f;
    if (order == 0) return;
    out[1] = uy; out[2] = uz; out[3] = ux;
    if (order == 1) return;
    const float s3 = 1.7320508f;
    out[4] = s3 * ux * uy; out[5] = s3 * uy * uz; out[6] = 0.5f * (3.0f * uz * uz - 1.0f);
    out[7] = s3 * ux * uz; out[8] = 0.5f * s3 * (ux * ux - uy * uy);
    if (order == 2) return;
    const float s5_2 = 1.5811388f, s15 = 3.8729833f, s3_2 = 1.2247449f;
    float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    out[9] = s5_2 * uy * (3.0f * x2 - y2) * 0.5f;
    out[10] = s15 * ux * uy * uz;
    out[11] = s3_2 * uy * (5.0f * z2 - 1.0f) * 0.5f;
    out[12] = 0.5f * uz * (5.0f * z2 - 3.0f);
    out[13] = s3_2 * ux * (5.0f * z2 - 1.0f) * 0.5f;
    out[14] = 0.5f * s15 * uz * (x2 - y2);
    out[15] = s5_2 * ux * (x2 - 3.0f * y2) * 0.5f;
}

__device__ inline bool gpu_bvh_intersect(
    const GpuBvhNode* __restrict__ nodes,
    const GpuTri* __restrict__ tris,
    float3 orig, float3 dir, float max_t,
    float& out_t, float3& out_nrm, int32_t& out_mat
) {
    float3 inv_d = make_float3(
        fabsf(dir.x) > 1e-9f ? 1.0f / dir.x : 1e9f,
        fabsf(dir.y) > 1e-9f ? 1.0f / dir.y : 1e9f,
        fabsf(dir.z) > 1e-9f ? 1.0f / dir.z : 1e9f
    );
    float best_t = max_t;
    bool hit = false;
    int32_t best_mat = 0;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int ni = stack[--sp];
        float4 b0 = nodes[ni].b0;
        float4 b1 = nodes[ni].b1;
        float tx1 = (b0.x - orig.x) * inv_d.x, tx2 = (b1.x - orig.x) * inv_d.x;
        float tmin = fminf(tx1, tx2), tmax = fmaxf(tx1, tx2);
        float ty1 = (b0.y - orig.y) * inv_d.y, ty2 = (b1.y - orig.y) * inv_d.y;
        tmin = fmaxf(tmin, fminf(ty1, ty2)); tmax = fminf(tmax, fmaxf(ty1, ty2));
        float tz1 = (b0.z - orig.z) * inv_d.z, tz2 = (b1.z - orig.z) * inv_d.z;
        tmin = fmaxf(tmin, fminf(tz1, tz2)); tmax = fminf(tmax, fmaxf(tz1, tz2));
        if (tmax < fmaxf(tmin, 1e-5f) || tmin >= best_t) continue;

        int left_or_first = __float_as_int(b0.w);
        int cnt = __float_as_int(b1.w);
        if (cnt > 0) {
            for (int k = 0; k < cnt; ++k) {
                GpuTri gt = tris[left_or_first + k];
                float3 v0 = make_float3(gt.v0m.x, gt.v0m.y, gt.v0m.z);
                float3 e1 = make_float3(gt.e1p.x, gt.e1p.y, gt.e1p.z);
                float3 e2 = make_float3(gt.e2p.x, gt.e2p.y, gt.e2p.z);
                float3 pvec = make_float3(dir.y*e2.z - dir.z*e2.y, dir.z*e2.x - dir.x*e2.z, dir.x*e2.y - dir.y*e2.x);
                float det = e1.x*pvec.x + e1.y*pvec.y + e1.z*pvec.z;
                if (fabsf(det) < 1e-8f) continue;
                float inv_det = 1.0f / det;
                float3 tvec = make_float3(orig.x - v0.x, orig.y - v0.y, orig.z - v0.z);
                float u = (tvec.x*pvec.x + tvec.y*pvec.y + tvec.z*pvec.z) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                float3 qvec = make_float3(tvec.y*e1.z - tvec.z*e1.y, tvec.z*e1.x - tvec.x*e1.z, tvec.x*e1.y - tvec.y*e1.x);
                float v = (dir.x*qvec.x + dir.y*qvec.y + dir.z*qvec.z) * inv_det;
                if (v < 0.0f || u + v > 1.0f) continue;
                float th = (e2.x*qvec.x + e2.y*qvec.y + e2.z*qvec.z) * inv_det;
                if (th > 1e-4f && th < best_t) {
                    best_t = th;
                    float3 nrm = make_float3(gt.nmp.x, gt.nmp.y, gt.nmp.z);
                    float dn = dir.x*nrm.x + dir.y*nrm.y + dir.z*nrm.z;
                    out_nrm = (dn > 0.0f) ? make_float3(-nrm.x, -nrm.y, -nrm.z) : nrm;
                    best_mat = __float_as_int(gt.v0m.w);
                    hit = true;
                }
            }
        } else if (sp < 62) {
            stack[sp++] = left_or_first;
            stack[sp++] = left_or_first + 1;
        }
    }
    out_t = best_t;
    out_mat = best_mat;
    return hit;
}

__global__ void room_raytrace_etc_kernel(
    const GpuBvhNode* __restrict__ nodes,
    const GpuTri* __restrict__ tris,
    const float* __restrict__ mat_abs,
    const float* __restrict__ mat_scat,
    const float* __restrict__ srcs,
    const float* __restrict__ recs,
    int32_t n_pairs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambi_order, int32_t n_ch, int32_t n_bins,
    int32_t inject_direct_in_etc,
    float* __restrict__ out_etc,
    uint8_t* __restrict__ out_los
) {
    int p_i = blockIdx.x;
    if (p_i >= n_pairs) return;

    float3 src_v = make_float3(srcs[3*p_i], srcs[3*p_i+1], srcs[3*p_i+2]);
    float3 rec_v = make_float3(recs[3*p_i], recs[3*p_i+1], recs[3*p_i+2]);
    const float c = 343.0f;
    const float rec_r2 = rec_radius * rec_radius;
    const float inv_norm = 1.0f / (4.0f * 3.14159265f * 3.14159265f * rec_r2 * static_cast<float>(n_rays));
    const float max_dist = duration_s * c;
    float* base_etc = out_etc + static_cast<size_t>(p_i) * n_ch * 8 * n_bins;

    if (threadIdx.x == 0) {
        float3 dvec = make_float3(src_v.x - rec_v.x, src_v.y - rec_v.y, src_v.z - rec_v.z);
        float d_dir = sqrtf(dvec.x*dvec.x + dvec.y*dvec.y + dvec.z*dvec.z);
        uint8_t los = 0;
        if (d_dir > 1e-4f && d_dir < max_dist) {
            float3 to_src = make_float3(dvec.x / d_dir, dvec.y / d_dir, dvec.z / d_dir);
            float3 to_rec = make_float3(-to_src.x, -to_src.y, -to_src.z);
            float th = 0.0f; float3 nn; int32_t hm = 0;
            if (!gpu_bvh_intersect(nodes, tris, src_v, to_rec, d_dir - 2e-3f, th, nn, hm)) {
                los = 1;
                if (inject_direct_in_etc) {
                    int bin = min(n_bins - 1, static_cast<int>((d_dir / c) * 1000.0f));
                    float w_buf[16];
                    gpu_sn3d(to_src.x, to_src.y, to_src.z, ambi_order, w_buf);
                    float inv_16pi2d2 = 1.0f / (16.0f * 3.14159265f * 3.14159265f * d_dir * d_dir);
                    for (int b = 0; b < 8; ++b) {
                        float att_e = powf(10.0f, -c_iso_atten[b] * d_dir * 0.1f);
                        float e_dir = inv_16pi2d2 * att_e;
                        for (int ch = 0; ch < n_ch; ++ch) {
                            float w_use = (ch == 0) ? 1.0f : w_buf[ch];
                            atomicAdd(&base_etc[(static_cast<size_t>(ch) * 8 + b) * n_bins + bin], e_dir * w_use);
                        }
                    }
                }
            }
        }
        if (out_los) out_los[p_i] = los;
    }

    uint64_t rng = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(p_i + 1) * 0xbf58476d1ce4e5b9ull) ^ (static_cast<uint64_t>(threadIdx.x + 1) * 0x94d049bb133111ebull);
    float w_buf[16];

    for (int r_i = threadIdx.x; r_i < n_rays; r_i += blockDim.x) {
        float z = 1.0f - 2.0f * ((static_cast<float>(r_i) + gpu_rand(rng)) / static_cast<float>(n_rays));
        float phi = 2.39996323f * static_cast<float>(r_i) + 6.2831853f * gpu_rand(rng);
        float rxy = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        float3 dir = make_float3(rxy * cosf(phi), rxy * sinf(phi), z);
        float3 pos = src_v;
        float energy[8] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
        float dist_acc = 0.0f;

        for (int bounce = 0; bounce < max_bounces && dist_acc < max_dist; ++bounce) {
            float t_hit = 0.0f; float3 nrm; int32_t mid = 0;
            if (!gpu_bvh_intersect(nodes, tris, pos, dir, 1e20f, t_hit, nrm, mid)) break;

            if (bounce > 0) {
                float3 to_rec = make_float3(rec_v.x - pos.x, rec_v.y - pos.y, rec_v.z - pos.z);
                float proj = to_rec.x*dir.x + to_rec.y*dir.y + to_rec.z*dir.z;
                if (proj > 0.0f && proj < t_hit) {
                    float d2 = (to_rec.x*to_rec.x + to_rec.y*to_rec.y + to_rec.z*to_rec.z) - proj * proj;
                    if (d2 < rec_r2) {
                        float tot_d = dist_acc + proj;
                        int bin = static_cast<int>((tot_d / c) * 1000.0f);
                        if (bin >= 0 && bin < n_bins) {
                            gpu_sn3d(-dir.x, -dir.y, -dir.z, ambi_order, w_buf);
                            for (int b = 0; b < 8; ++b) {
                                float att_e = powf(10.0f, -c_iso_atten[b] * tot_d * 0.1f);
                                float contrib = energy[b] * inv_norm * att_e;
                                for (int ch = 0; ch < n_ch; ++ch) {
                                    float w_use = (ch == 0) ? 1.0f : w_buf[ch];
                                    atomicAdd(&base_etc[(static_cast<size_t>(ch) * 8 + b) * n_bins + bin], contrib * w_use);
                                }
                            }
                        }
                    }
                }
            }

            pos = make_float3(pos.x + dir.x * t_hit, pos.y + dir.y * t_hit, pos.z + dir.z * t_hit);
            dist_acc += t_hit;
            const float* mabs = mat_abs + static_cast<size_t>(mid) * 8;
            float max_e = 0.0f;
            for (int b = 0; b < 8; ++b) {
                energy[b] *= fmaxf(0.0f, 1.0f - mabs[b]);
                max_e = fmaxf(max_e, energy[b]);
            }
            if (max_e < 1.25e-6f) break;
            if (bounce >= 6) {
                float p_surv = fminf(0.95f, max_e * 160.0f);
                if (gpu_rand(rng) > p_surv) break;
                float inv_p = 1.0f / p_surv;
                for (int b = 0; b < 8; ++b) energy[b] *= inv_p;
            }

            float scat = mat_scat[static_cast<size_t>(mid) * 8 + 3];
            if (gpu_rand(rng) < scat) {
                float u1 = gpu_rand(rng);
                float u2 = 6.2831853f * gpu_rand(rng);
                float rs = sqrtf(u1);
                float zl = sqrtf(fmaxf(0.0f, 1.0f - u1));
                float3 up = (fabsf(nrm.z) < 0.9f) ? make_float3(0,0,1) : make_float3(1,0,0);
                float3 tu = make_float3(up.y*nrm.z - up.z*nrm.y, up.z*nrm.x - up.x*nrm.z, up.x*nrm.y - up.y*nrm.x);
                float tl = 1.0f / fmaxf(sqrtf(tu.x*tu.x + tu.y*tu.y + tu.z*tu.z), 1e-8f);
                tu = make_float3(tu.x*tl, tu.y*tl, tu.z*tl);
                float3 bt = make_float3(nrm.y*tu.z - nrm.z*tu.y, nrm.z*tu.x - nrm.x*tu.z, nrm.x*tu.y - nrm.y*tu.x);
                float c2 = cosf(u2), s2 = sinf(u2);
                dir = make_float3(
                    tu.x*(rs*c2) + bt.x*(rs*s2) + nrm.x*zl,
                    tu.y*(rs*c2) + bt.y*(rs*s2) + nrm.y*zl,
                    tu.z*(rs*c2) + bt.z*(rs*s2) + nrm.z*zl
                );
            } else {
                float dn = dir.x*nrm.x + dir.y*nrm.y + dir.z*nrm.z;
                dir = make_float3(dir.x - 2.0f*dn*nrm.x, dir.y - 2.0f*dn*nrm.y, dir.z - 2.0f*dn*nrm.z);
            }
        }
    }
}

__global__ void synth_etc_band_kernel(
    const float* __restrict__ etc,
    const float* __restrict__ srcs,
    const float* __restrict__ recs,
    const uint8_t* __restrict__ los_flags,
    int32_t n_pairs, int32_t n_ch, int32_t n_bins, int32_t n_samp, int32_t fs, int32_t ambi_order,
    float* __restrict__ out_rir
) {
    (void)srcs; (void)recs; (void)los_flags; (void)ambi_order;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pb = n_pairs * 8;
    if (idx >= total_pb) return;
    int b = idx % 8;
    int p_i = idx / 8;

    const float* etc_w = etc + (static_cast<size_t>(p_i) * n_ch * 8 + b) * n_bins;
    float total_w = 0.0f;
    for (int k = 0; k < n_bins; ++k) total_w += fmaxf(0.0f, etc_w[k]);
    if (total_w <= 1e-18f) return;

    double fc = fmin(0.45 * static_cast<double>(fs), static_cast<double>(c_band_hz[b]));
    double w0 = 2.0 * 3.14159265358979323846 * fc / static_cast<double>(fs);
    double alpha = sin(w0) / (2.0 * 1.41421356237);
    double a0 = 1.0 + alpha;
    double b0 = alpha / a0, b2 = -alpha / a0;
    double a1 = (-2.0 * cos(w0)) / a0, a2 = (1.0 - alpha) / a0;

    // Pass 1: compute W-channel filtered energy using deterministic carrier seed for (p_i, b)
    uint64_t seed_base = 0x517cc1b727220a95ull ^ (static_cast<uint64_t>(p_i + 1) * 0xbf58476d1ce4e5b9ull) ^ (static_cast<uint64_t>(b + 1) * 0x9e3779b97f4a7c15ull);
    uint64_t rng = seed_base;
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0, filt_e = 0.0;
    for (int i = 0; i < n_samp; ++i) {
        float u = gpu_rand(rng) + gpu_rand(rng) + gpu_rand(rng) - 1.5f;
        int bin = min(n_bins - 1, (i * 1000) / fs);
        double x0 = static_cast<double>(u * 2.0f * sqrtf(fmaxf(0.0f, etc_w[bin])));
        double y0 = b0 * x0 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x0; y2 = y1; y1 = y0;
        filt_e += y0 * y0;
    }
    if (filt_e <= 1e-24) return;
    float gain_w = static_cast<float>(sqrt(static_cast<double>(total_w) / filt_e));

    // Pass 2: synthesize all channels with the EXACT same carrier rng sequence (coherent signed FOA)
    for (int ch = 0; ch < n_ch; ++ch) {
        const float* etc_b = etc + (static_cast<size_t>(p_i) * n_ch * 8 + ch * 8 + b) * n_bins;
        float* dst = out_rir + (static_cast<size_t>(p_i) * n_ch + ch) * n_samp;
        rng = seed_base;
        x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0;
        for (int i = 0; i < n_samp; ++i) {
            float u = gpu_rand(rng) + gpu_rand(rng) + gpu_rand(rng) - 1.5f;
            int bin = min(n_bins - 1, (i * 1000) / fs);
            float ew = fmaxf(0.0f, etc_w[bin]);
            float env = sqrtf(ew);
            if (ch > 0) {
                float ratio = (ew > 1e-18f) ? fmaxf(-1.0f, fminf(1.0f, etc_b[bin] / ew)) : 0.0f;
                env *= ratio;
            }
            double x0 = static_cast<double>(u * 2.0f * env);
            double y0 = b0 * x0 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = x0; y2 = y1; y1 = y0;
            atomicAdd(&dst[i], static_cast<float>(y0) * gain_w);
        }
    }
}

__global__ void room_btm_diffraction_kernel(
    const GpuBvhNode* __restrict__ nodes,
    const GpuTri* __restrict__ tris,
    const GpuSharpEdge* __restrict__ edges,
    int32_t n_edges,
    const float* __restrict__ srcs,
    const float* __restrict__ recs,
    int32_t n_pairs,
    int32_t fs,
    float duration_s,
    int32_t ambi_order,
    int32_t n_ch,
    int32_t n_samp,
    float* __restrict__ out_rir
) {
    int p_i = blockIdx.x;
    if (p_i >= n_pairs || n_edges <= 0) return;
    float3 src_v = make_float3(srcs[3*p_i], srcs[3*p_i+1], srcs[3*p_i+2]);
    float3 rec_v = make_float3(recs[3*p_i], recs[3*p_i+1], recs[3*p_i+2]);
    const float c = 343.0f;
    const float max_dist = duration_s * c;
    float* dst = out_rir + static_cast<size_t>(p_i) * n_ch * n_samp;

    const float GL_X[8] = {
        -0.96028986f, -0.79666648f, -0.52553241f, -0.18343464f,
         0.18343464f,  0.52553241f,  0.79666648f,  0.96028986f
    };
    const float GL_W[8] = {
        0.10122854f, 0.22238103f, 0.31370665f, 0.36268378f,
        0.36268378f, 0.31370665f, 0.22238103f, 0.10122854f
    };
    float w_buf[16];

    for (int ei = threadIdx.x; ei < n_edges; ei += blockDim.x) {
        GpuSharpEdge ed = edges[ei];
        float ax = ed.a_len.x, ay = ed.a_len.y, az = ed.a_len.z, ab_len = ed.a_len.w;
        float ex = ed.e_th.x, ey = ed.e_th.y, ez = ed.e_th.z, theta_w = ed.e_th.w;
        float tx = ed.t_nu.x, ty = ed.t_nu.y, tz = ed.t_nu.z, nu = ed.t_nu.w;
        float bx = ed.b_pad.x, by = ed.b_pad.y, bz = ed.b_pad.z;

        float sax = src_v.x - ax, say = src_v.y - ay, saz = src_v.z - az;
        float rax = rec_v.x - ax, ray = rec_v.y - ay, raz = rec_v.z - az;
        float zs = sax*ex + say*ey + saz*ez;
        float zr = rax*ex + ray*ey + raz*ez;
        float spx = sax - ex*zs, spy = say - ey*zs, spz = saz - ez*zs;
        float rpx = rax - ex*zr, rpy = ray - ey*zr, rpz = raz - ez*zr;
        float rs = sqrtf(spx*spx + spy*spy + spz*spz);
        float rr = sqrtf(rpx*rpx + rpy*rpy + rpz*rpz);
        if (rs < 1e-4f || rr < 1e-4f) continue;

        float th_s = atan2f(spx*bx + spy*by + spz*bz, spx*tx + spy*ty + spz*tz);
        float th_r = atan2f(rpx*bx + rpy*by + rpz*bz, rpx*tx + rpy*ty + rpz*tz);
        if (th_s < 0.0f) th_s += 6.2831853f;
        if (th_r < 0.0f) th_r += 6.2831853f;
        if (th_s <= 1e-3f || th_s >= theta_w - 1e-3f || th_r <= 1e-3f || th_r >= theta_w - 1e-3f) continue;

        float half_L = 0.5f * ab_len;
        float ph[4] = {
            3.14159265f + th_s + th_r,
            3.14159265f + th_s - th_r,
            3.14159265f - th_s + th_r,
            3.14159265f - th_s - th_r
        };
        for (int q = 0; q < 8; ++q) {
            float z = half_L * (1.0f + GL_X[q]);
            float3 M = make_float3(ax + ex*z, ay + ey*z, az + ez*z);
            float3 sm = make_float3(M.x - src_v.x, M.y - src_v.y, M.z - src_v.z);
            float3 mr = make_float3(rec_v.x - M.x, rec_v.y - M.y, rec_v.z - M.z);
            float d_s = sqrtf(sm.x*sm.x + sm.y*sm.y + sm.z*sm.z);
            float d_r = sqrtf(mr.x*mr.x + mr.y*mr.y + mr.z*mr.z);
            if (d_s < 1e-4f || d_r < 1e-4f || (d_s + d_r) >= max_dist) continue;
            float th1 = 0.0f, th2 = 0.0f; float3 nn; int32_t ht = 0;
            if (gpu_bvh_intersect(nodes, tris, src_v, make_float3(sm.x/d_s, sm.y/d_s, sm.z/d_s), d_s - 2e-3f, th1, nn, ht)) continue;
            if (gpu_bvh_intersect(nodes, tris, M, make_float3(mr.x/d_r, mr.y/d_r, mr.z/d_r), d_r - 2e-3f, th2, nn, ht)) continue;
            float cosh_eta = (d_s * d_r + (z - zs) * (z - zr)) / (rs * rr);
            float eta = acoshf(fmaxf(1.0f + 1e-6f, cosh_eta));
            float cosh_nu_eta = coshf(nu * eta);
            float beta = 0.0f;
            for (int p2 = 0; p2 < 4; ++p2) {
                float phi = nu * ph[p2];
                float denom = cosh_nu_eta - cosf(phi);
                if (fabsf(denom) > 1e-3f) beta += sinf(phi) / denom;
            }
            float btm_amp = -(nu / (4.0f * 3.14159265f)) * (beta / (d_s * d_r)) * (GL_W[q] * half_L);
            float max_btm = 0.5f / (4.0f * 3.14159265f * fmaxf(d_s + d_r, 0.1f));
            btm_amp = fmaxf(-max_btm, fminf(max_btm, btm_amp));
            int s_idx = static_cast<int>(((d_s + d_r) / c) * fs);
            if (s_idx >= 0 && s_idx < n_samp) {
                gpu_sn3d(-mr.x / d_r, -mr.y / d_r, -mr.z / d_r, ambi_order, w_buf);
                for (int ch = 0; ch < n_ch; ++ch) {
                    atomicAdd(&dst[static_cast<size_t>(ch) * n_samp + s_idx], btm_amp * w_buf[ch]);
                }
            }
        }
    }
}

__global__ void fdtd_robin_voxel_step_kernel(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    const uint8_t* __restrict__ solid_mask,
    float* __restrict__ pn,
    int nx, int ny, int nz,
    float lambda2, float lb_half,
    size_t src_idx, int t, int src_t0
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int z = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1) return;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t i = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;
    if (solid_mask && solid_mask[i]) {
        pn[i] = 0.0f;
        return;
    }
    float pc_i = pc[i];
    float sum_diff = 0.0f;
    int n_solid = 0;
    if (!solid_mask || !solid_mask[i - 1])  sum_diff += pc[i - 1]  - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + 1])  sum_diff += pc[i + 1]  - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i - sy]) sum_diff += pc[i - sy] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + sy]) sum_diff += pc[i + sy] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i - sz]) sum_diff += pc[i - sz] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + sz]) sum_diff += pc[i + sz] - pc_i; else n_solid++;
    float k_lb = static_cast<float>(n_solid) * lb_half;
    float p_new = (2.0f * pc_i + lambda2 * sum_diff + (k_lb - 1.0f) * pp[i]) / (1.0f + k_lb);
    if (i == src_idx) {
        float d_t = static_cast<float>(t - src_t0);
        if (fabsf(d_t) < 20.0f) {
            p_new += -0.14f * d_t * expf(-0.035f * d_t * d_t);
        }
    }
    pn[i] = p_new;
}

__global__ void fdtd_batch_rec_kernel(
    const float* __restrict__ pn,
    const uint8_t* __restrict__ solid_mask,
    const int32_t* __restrict__ rec_ijk,
    int nx, int ny, int nz,
    int n_recs, int steps, int t, int n_ch,
    float vel_scale, float z_gain,
    float* __restrict__ v_state, // [n_recs * 3]
    float* __restrict__ out_recs
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_recs) return;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    int rx = rec_ijk[3*r+0], ry = rec_ijk[3*r+1], rz = rec_ijk[3*r+2];
    size_t ri = static_cast<size_t>(rz) * sz + static_cast<size_t>(ry) * sy + rx;
    float* dst_r = out_recs + static_cast<size_t>(r) * n_ch * steps;
    if (solid_mask && solid_mask[ri]) {
        for (int ch = 0; ch < n_ch; ++ch) {
            dst_r[static_cast<size_t>(ch) * steps + t] = 0.0f;
        }
        return;
    }
    float p_val = pn[ri];
    dst_r[t] = p_val;
    if (n_ch == 4) {
        auto grad_1d = [&](size_t nm, size_t np) -> float {
            bool sm = (solid_mask && solid_mask[nm]);
            bool sp = (solid_mask && solid_mask[np]);
            if (!sm && !sp) return 0.5f * (pn[np] - pn[nm]);
            if (!sp) return pn[np] - p_val;
            if (!sm) return p_val - pn[nm];
            return 0.0f;
        };
        float vx = v_state[3*r+0] - vel_scale * grad_1d(ri - 1, ri + 1);
        float vy = v_state[3*r+1] - vel_scale * grad_1d(ri - sy, ri + sy);
        float vz = v_state[3*r+2] - vel_scale * grad_1d(ri - sz, ri + sz);
        v_state[3*r+0] = vx; v_state[3*r+1] = vy; v_state[3*r+2] = vz;
        dst_r[static_cast<size_t>(1) * steps + t] = -z_gain * vy;
        dst_r[static_cast<size_t>(2) * steps + t] = -z_gain * vz;
        dst_r[static_cast<size_t>(3) * steps + t] = -z_gain * vx;
    }
}

__global__ void fdtd_fvm_multi_step_kernel(
    const float* __restrict__ pc,
    const float* __restrict__ pp,
    const uint8_t* __restrict__ solid_mask,
    const size_t* __restrict__ src_idxs,
    float* __restrict__ pn,
    int nx, int ny, int nz, int n_batch, int bz_blocks,
    float lambda2, float lb_half, int t, int src_t0
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int b = blockIdx.z / bz_blocks;
    int z = (blockIdx.z % bz_blocks) * blockDim.z + threadIdx.z + 1;
    if (x >= nx - 1 || y >= ny - 1 || z >= nz - 1 || b >= n_batch) return;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t total = sz * static_cast<size_t>(nz);
    size_t i = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;
    size_t base = static_cast<size_t>(b) * total;
    if (solid_mask && solid_mask[i]) {
        pn[base + i] = 0.0f;
        return;
    }
    const float* pcb = pc + base;
    float pc_i = pcb[i];
    float sum_diff = 0.0f;
    int n_solid = 0;
    if (!solid_mask || !solid_mask[i - 1])  sum_diff += pcb[i - 1]  - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + 1])  sum_diff += pcb[i + 1]  - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i - sy]) sum_diff += pcb[i - sy] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + sy]) sum_diff += pcb[i + sy] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i - sz]) sum_diff += pcb[i - sz] - pc_i; else n_solid++;
    if (!solid_mask || !solid_mask[i + sz]) sum_diff += pcb[i + sz] - pc_i; else n_solid++;
    float k_lb = static_cast<float>(n_solid) * lb_half;
    float p_new = (2.0f * pc_i + lambda2 * sum_diff + (k_lb - 1.0f) * pp[base + i]) / (1.0f + k_lb);
    if (i == src_idxs[b]) {
        float d_t = static_cast<float>(t - src_t0);
        if (fabsf(d_t) < 20.0f) {
            p_new += -0.14f * d_t * expf(-0.035f * d_t * d_t);
        }
    }
    pn[base + i] = p_new;
}

__global__ void fdtd_multi_rec_kernel(
    const float* __restrict__ pn,
    const uint8_t* __restrict__ solid_mask,
    const int32_t* __restrict__ rec_src_b,
    const size_t* __restrict__ rec_voxel,
    int nx, int ny, int nz,
    int n_recs, int steps, int t, int n_ch_fdtd,
    float vel_scale, float z_gain,
    float* __restrict__ v_state,
    float* __restrict__ out_raw
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_recs) return;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t total = sz * static_cast<size_t>(nz);
    int b = rec_src_b[r];
    size_t ri = rec_voxel[r];
    float* dst_r = out_raw + static_cast<size_t>(r) * n_ch_fdtd * steps;
    if (solid_mask && solid_mask[ri]) {
        for (int ch = 0; ch < n_ch_fdtd; ++ch) {
            dst_r[static_cast<size_t>(ch) * steps + t] = 0.0f;
        }
        return;
    }
    const float* pnb = pn + static_cast<size_t>(b) * total;
    float p_val = pnb[ri];
    dst_r[t] = p_val;
    if (n_ch_fdtd == 4) {
        auto grad_1d = [&](size_t nm, size_t np) -> float {
            bool sm = (solid_mask && solid_mask[nm]);
            bool sp = (solid_mask && solid_mask[np]);
            if (!sm && !sp) return 0.5f * (pnb[np] - pnb[nm]);
            if (!sp) return pnb[np] - p_val;
            if (!sm) return p_val - pnb[nm];
            return 0.0f;
        };
        float vx = v_state[3*r+0] - vel_scale * grad_1d(ri - 1, ri + 1);
        float vy = v_state[3*r+1] - vel_scale * grad_1d(ri - sy, ri + sy);
        float vz = v_state[3*r+2] - vel_scale * grad_1d(ri - sz, ri + sz);
        v_state[3*r+0] = vx; v_state[3*r+1] = vy; v_state[3*r+2] = vz;
        dst_r[static_cast<size_t>(1) * steps + t] = -z_gain * vy;
        dst_r[static_cast<size_t>(2) * steps + t] = -z_gain * vz;
        dst_r[static_cast<size_t>(3) * steps + t] = -z_gain * vx;
    }
}

__device__ __forceinline__ void gpu_sos_zerophase_inplace(float* x, int n_samp, int n_sec, const double* sos) {
    double w1[8], w2[8];
    for (int s = 0; s < n_sec; ++s) { w1[s] = 0.0; w2[s] = 0.0; }
    for (int i = 0; i < n_samp; ++i) {
        double v = static_cast<double>(x[i]);
        for (int s = 0; s < n_sec; ++s) {
            const double* c = sos + s * 6;
            double y = c[0] * v + w1[s];
            w1[s] = c[1] * v - c[4] * y + w2[s];
            w2[s] = c[2] * v - c[5] * y;
            v = y;
        }
        x[i] = static_cast<float>(v);
    }
    for (int s = 0; s < n_sec; ++s) { w1[s] = 0.0; w2[s] = 0.0; }
    for (int i = n_samp - 1; i >= 0; --i) {
        double v = static_cast<double>(x[i]);
        for (int s = 0; s < n_sec; ++s) {
            const double* c = sos + s * 6;
            double y = c[0] * v + w1[s];
            w1[s] = c[1] * v - c[4] * y + w2[s];
            w2[s] = c[2] * v - c[5] * y;
            v = y;
        }
        x[i] = static_cast<float>(v);
    }
}

__global__ void hybrid_crossover_merge_w_kernel(
    const float* __restrict__ fdtd_raw,
    int32_t local_p_offset,
    int32_t chunk_n, int32_t n_ch, int32_t n_ch_fdtd,
    int32_t n_samp, int32_t fs,
    int32_t fdtd_steps, float fdtd_dt, int32_t fdtd_src_t0,
    int32_t n_sec_lp, const double* __restrict__ sos_lp,
    int32_t n_sec_hp, const double* __restrict__ sos_hp,
    float* __restrict__ d_rir,
    float* __restrict__ d_scratch,
    float* __restrict__ d_tmp_w,
    float* __restrict__ d_scale,
    uint8_t* __restrict__ d_fdtd_ok
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= chunk_n) return;

    const float* raw_p = fdtd_raw + static_cast<size_t>(local_p_offset + p) * n_ch_fdtd * fdtd_steps;
    float* p_lp = d_scratch + static_cast<size_t>(p) * n_samp;
    float* g_lp = d_tmp_w + static_cast<size_t>(p) * n_samp;
    float* rir_w = d_rir + static_cast<size_t>(p) * n_ch * n_samp;

    int fade_n = min(n_samp / 10, max(16, static_cast<int>(0.01f * fs)));
    int fade_start = n_samp - fade_n;
    for (int i = 0; i < n_samp; ++i) {
        float pos_f = (static_cast<float>(i) / static_cast<float>(fs)) / fdtd_dt + static_cast<float>(fdtd_src_t0);
        int idx0 = max(0, min(fdtd_steps - 1, static_cast<int>(floorf(pos_f))));
        int idx1 = min(fdtd_steps - 1, idx0 + 1);
        float frac = fmaxf(0.0f, fminf(1.0f, pos_f - static_cast<float>(idx0)));
        float val = raw_p[idx0] * (1.0f - frac) + raw_p[idx1] * frac;
        if (i >= fade_start) {
            float ph = 3.14159265f * static_cast<float>(i - fade_start) / static_cast<float>(fade_n);
            val *= 0.5f * (1.0f + cosf(ph));
        }
        p_lp[i] = val;
        g_lp[i] = rir_w[i];
    }

    gpu_sos_zerophase_inplace(p_lp, n_samp, n_sec_lp, sos_lp);
    gpu_sos_zerophase_inplace(g_lp, n_samp, n_sec_lp, sos_lp);

    int win_n = min(n_samp, max(64, static_cast<int>(0.25f * fs)));
    double eg = 0.0, ep = 0.0;
    for (int i = 0; i < win_n; ++i) {
        eg += static_cast<double>(g_lp[i]) * static_cast<double>(g_lp[i]);
        ep += static_cast<double>(p_lp[i]) * static_cast<double>(p_lp[i]);
    }
    double rms_g = sqrt(eg / static_cast<double>(win_n));
    double rms_p = sqrt(ep / static_cast<double>(win_n));
    uint8_t ok = (rms_p > 1e-9) ? 1 : 0;
    float scale = ok ? static_cast<float>(rms_g / rms_p) : 0.0f;
    d_fdtd_ok[p] = ok;
    d_scale[p] = scale;

    gpu_sos_zerophase_inplace(rir_w, n_samp, n_sec_hp, sos_hp);
    if (ok) {
        for (int i = 0; i < n_samp; ++i) rir_w[i] += p_lp[i] * scale;
    } else {
        for (int i = 0; i < n_samp; ++i) rir_w[i] += g_lp[i];
    }
}

__global__ void hybrid_crossover_merge_ch_kernel(
    const float* __restrict__ fdtd_raw,
    int32_t local_p_offset,
    int32_t chunk_n, int32_t n_ch, int32_t n_ch_fdtd,
    int32_t n_samp, int32_t fs,
    int32_t fdtd_steps, float fdtd_dt, int32_t fdtd_src_t0,
    int32_t n_sec_lp, const double* __restrict__ sos_lp,
    int32_t n_sec_hp, const double* __restrict__ sos_hp,
    const float* __restrict__ d_scale,
    const uint8_t* __restrict__ d_fdtd_ok,
    float* __restrict__ d_rir,
    float* __restrict__ d_scratch_extra
) {
    int n_extra = n_ch_fdtd - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunk_n * n_extra) return;
    int p = idx / n_extra;
    if (!d_fdtd_ok[p]) return;
    int ch = (idx % n_extra) + 1;

    const float* raw_pc = fdtd_raw + (static_cast<size_t>(local_p_offset + p) * n_ch_fdtd + ch) * fdtd_steps;
    float* p_lp = d_scratch_extra + static_cast<size_t>(idx) * n_samp;
    float* rir_c = d_rir + (static_cast<size_t>(p) * n_ch + ch) * n_samp;

    int fade_n = min(n_samp / 10, max(16, static_cast<int>(0.01f * fs)));
    int fade_start = n_samp - fade_n;
    for (int i = 0; i < n_samp; ++i) {
        float pos_f = (static_cast<float>(i) / static_cast<float>(fs)) / fdtd_dt + static_cast<float>(fdtd_src_t0);
        int idx0 = max(0, min(fdtd_steps - 1, static_cast<int>(floorf(pos_f))));
        int idx1 = min(fdtd_steps - 1, idx0 + 1);
        float frac = fmaxf(0.0f, fminf(1.0f, pos_f - static_cast<float>(idx0)));
        float val = raw_pc[idx0] * (1.0f - frac) + raw_pc[idx1] * frac;
        if (i >= fade_start) {
            float ph = 3.14159265f * static_cast<float>(i - fade_start) / static_cast<float>(fade_n);
            val *= 0.5f * (1.0f + cosf(ph));
        }
        p_lp[i] = val;
    }
    gpu_sos_zerophase_inplace(p_lp, n_samp, n_sec_lp, sos_lp);
    gpu_sos_zerophase_inplace(rir_c, n_samp, n_sec_hp, sos_hp);
    float scale = d_scale[p];
    for (int i = 0; i < n_samp; ++i) rir_c[i] += p_lp[i] * scale;
}

__global__ void inject_direct_rir_kernel(
    const float* __restrict__ srcs,
    const float* __restrict__ recs,
    const uint8_t* __restrict__ los_flags,
    int32_t n_pairs, int32_t n_ch, int32_t n_samp, int32_t fs, int32_t ambi_order,
    float* __restrict__ out_rir
) {
    int p_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_i >= n_pairs || !los_flags[p_i]) return;
    float dx = srcs[3*p_i] - recs[3*p_i], dy = srcs[3*p_i+1] - recs[3*p_i+1], dz = srcs[3*p_i+2] - recs[3*p_i+2];
    float d = sqrtf(dx*dx + dy*dy + dz*dz);
    int s_idx = static_cast<int>((d / 343.0f) * fs);
    if (d > 1e-4f && s_idx >= 0 && s_idx < n_samp) {
        float w_buf[16];
        gpu_sn3d(dx / d, dy / d, dz / d, ambi_order, w_buf);
        float amp = 1.0f / (4.0f * 3.14159265f * d);
        float* dst = out_rir + static_cast<size_t>(p_i) * n_ch * n_samp;
        for (int ch = 0; ch < n_ch; ++ch) {
            dst[static_cast<size_t>(ch) * n_samp + s_idx] += amp * w_buf[ch];
        }
    }
}

} // namespace

extern "C" int32_t cuda_room_scene_upload(
    int32_t scene_id,
    int32_t n_nodes, const float* bvh_nodes_f32, const int32_t* bvh_nodes_i32,
    int32_t n_tris, const float* tri_v0_e1_e2_nrm, const int32_t* tri_mat_id,
    int32_t n_mats, const float* mat_abs_8band, const float* mat_scat_8band
) {
    if (select_best_gpu() < 0 || n_nodes <= 0 || n_tris <= 0 || n_mats <= 0) return -1;
    std::vector<GpuBvhNode> h_nodes(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        float l_f, c_f;
        int32_t l_i = bvh_nodes_i32[2*i+0], c_i = bvh_nodes_i32[2*i+1];
        std::memcpy(&l_f, &l_i, 4);
        std::memcpy(&c_f, &c_i, 4);
        h_nodes[i].b0 = make_float4(bvh_nodes_f32[6*i+0], bvh_nodes_f32[6*i+1], bvh_nodes_f32[6*i+2], l_f);
        h_nodes[i].b1 = make_float4(bvh_nodes_f32[6*i+3], bvh_nodes_f32[6*i+4], bvh_nodes_f32[6*i+5], c_f);
    }
    std::vector<GpuTri> h_tris(n_tris);
    for (int i = 0; i < n_tris; ++i) {
        float m_f;
        int32_t m_i = tri_mat_id[i];
        std::memcpy(&m_f, &m_i, 4);
        h_tris[i].v0m = make_float4(tri_v0_e1_e2_nrm[12*i+0], tri_v0_e1_e2_nrm[12*i+1], tri_v0_e1_e2_nrm[12*i+2], m_f);
        h_tris[i].e1p = make_float4(tri_v0_e1_e2_nrm[12*i+3], tri_v0_e1_e2_nrm[12*i+4], tri_v0_e1_e2_nrm[12*i+5], 0.0f);
        h_tris[i].e2p = make_float4(tri_v0_e1_e2_nrm[12*i+6], tri_v0_e1_e2_nrm[12*i+7], tri_v0_e1_e2_nrm[12*i+8], 0.0f);
        h_tris[i].nmp = make_float4(tri_v0_e1_e2_nrm[12*i+9], tri_v0_e1_e2_nrm[12*i+10], tri_v0_e1_e2_nrm[12*i+11], 0.0f);
    }

    GpuRoomScene gs;
    gs.n_nodes = n_nodes; gs.n_tris = n_tris; gs.n_mats = n_mats;
    cudaMalloc(&gs.d_nodes, static_cast<size_t>(n_nodes) * sizeof(GpuBvhNode));
    cudaMalloc(&gs.d_tris, static_cast<size_t>(n_tris) * sizeof(GpuTri));
    cudaMalloc(&gs.d_abs, static_cast<size_t>(n_mats) * 8 * sizeof(float));
    cudaMalloc(&gs.d_scat, static_cast<size_t>(n_mats) * 8 * sizeof(float));
    cudaMemcpy(gs.d_nodes, h_nodes.data(), static_cast<size_t>(n_nodes) * sizeof(GpuBvhNode), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.d_tris, h_tris.data(), static_cast<size_t>(n_tris) * sizeof(GpuTri), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.d_abs, mat_abs_8band, static_cast<size_t>(n_mats) * 8 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(gs.d_scat, mat_scat_8band, static_cast<size_t>(n_mats) * 8 * sizeof(float), cudaMemcpyHostToDevice);

    std::lock_guard<std::mutex> lk(g_gpu_scene_mtx);
    g_gpu_scenes[scene_id] = gs;
    return 0;
}

extern "C" int32_t cuda_room_scene_upload_edges(int32_t scene_id, int32_t n_edges, const float* edges_f32) {
    if (select_best_gpu() < 0 || n_edges <= 0 || !edges_f32) return -1;
    std::lock_guard<std::mutex> lk(g_gpu_scene_mtx);
    auto it = g_gpu_scenes.find(scene_id);
    if (it == g_gpu_scenes.end()) return -1;
    if (it->second.d_edges) cudaFree(it->second.d_edges);
    cudaMalloc(&it->second.d_edges, static_cast<size_t>(n_edges) * sizeof(GpuSharpEdge));
    cudaMemcpy(it->second.d_edges, edges_f32, static_cast<size_t>(n_edges) * sizeof(GpuSharpEdge), cudaMemcpyHostToDevice);
    it->second.n_edges = n_edges;
    return 0;
}

extern "C" int32_t cuda_room_scene_free(int32_t scene_id) {
    std::lock_guard<std::mutex> lk(g_gpu_scene_mtx);
    auto it = g_gpu_scenes.find(scene_id);
    if (it == g_gpu_scenes.end()) return -1;
    cudaFree(it->second.d_nodes);
    cudaFree(it->second.d_tris);
    cudaFree(it->second.d_abs);
    cudaFree(it->second.d_scat);
    if (it->second.d_edges) cudaFree(it->second.d_edges);
    g_gpu_scenes.erase(it);
    return 0;
}

extern "C" double cuda_room_raytrace_batch_v2(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t output_mode,
    float* out_buf
) {
    if (select_best_gpu() < 0 || n_pairs <= 0) return -1.0;
    GpuRoomScene gs;
    {
        std::lock_guard<std::mutex> lk(g_gpu_scene_mtx);
        auto it = g_gpu_scenes.find(scene_id);
        if (it == g_gpu_scenes.end()) return -1.0;
        gs = it->second;
    }

    ambisonics_order = std::min(3, std::max(0, ambisonics_order));
    int n_ch = (ambisonics_order + 1) * (ambisonics_order + 1);
    int n_bins = std::max(1, static_cast<int>(ceilf(duration_s * 1000.0f)));
    int n_samp = std::max(1, static_cast<int>(duration_s * fs));
    size_t etc_elems = static_cast<size_t>(n_pairs) * n_ch * 8 * n_bins;
    size_t rir_elems = static_cast<size_t>(n_pairs) * n_ch * n_samp;

    float *d_srcs = nullptr, *d_recs = nullptr, *d_etc = nullptr, *d_rir = nullptr;
    uint8_t* d_los = nullptr;
    bool alloc_ok = (cudaMalloc(&d_srcs, static_cast<size_t>(n_pairs) * 3 * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_recs, static_cast<size_t>(n_pairs) * 3 * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_etc, etc_elems * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_los, static_cast<size_t>(n_pairs) * sizeof(uint8_t)) == cudaSuccess) &&
                    (output_mode != 0 || (cudaMalloc(&d_rir, rir_elems * sizeof(float)) == cudaSuccess));
    if (!alloc_ok) {
        if (d_srcs) cudaFree(d_srcs);
        if (d_recs) cudaFree(d_recs);
        if (d_etc) cudaFree(d_etc);
        if (d_los) cudaFree(d_los);
        if (d_rir) cudaFree(d_rir);
        return -1.0;
    }
    cudaMemcpy(d_srcs, srcs, static_cast<size_t>(n_pairs) * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_recs, recs, static_cast<size_t>(n_pairs) * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_etc, 0, etc_elems * sizeof(float));
    if (d_rir) cudaMemset(d_rir, 0, rir_elems * sizeof(float));

    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    room_raytrace_etc_kernel<<<n_pairs, 256>>>(
        gs.d_nodes, gs.d_tris, gs.d_abs, gs.d_scat,
        d_srcs, d_recs, n_pairs, duration_s, n_rays, max_bounces,
        rec_radius, ambisonics_order, n_ch, n_bins,
        output_mode == 1 ? 1 : 0, d_etc, d_los
    );

    if (output_mode == 0) {
        int total_pb = n_pairs * 8;
        synth_etc_band_kernel<<<(total_pb + 127) / 128, 128>>>(
            d_etc, d_srcs, d_recs, d_los, n_pairs, n_ch, n_bins, n_samp, fs, ambisonics_order, d_rir
        );
        inject_direct_rir_kernel<<<(n_pairs + 127) / 128, 128>>>(
            d_srcs, d_recs, d_los, n_pairs, n_ch, n_samp, fs, ambisonics_order, d_rir
        );
        if (enable_diffraction && gs.d_edges && gs.n_edges > 0) {
            room_btm_diffraction_kernel<<<n_pairs, 128>>>(
                gs.d_nodes, gs.d_tris, gs.d_edges, gs.n_edges,
                d_srcs, d_recs, n_pairs, fs, duration_s,
                ambisonics_order, n_ch, n_samp, d_rir
            );
        }
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    if (output_mode == 1) {
        cudaMemcpy(out_buf, d_etc, etc_elems * sizeof(float), cudaMemcpyDeviceToHost);
    } else {
        cudaMemcpy(out_buf, d_rir, rir_elems * sizeof(float), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_srcs); cudaFree(d_recs); cudaFree(d_etc); cudaFree(d_los);
    if (d_rir) cudaFree(d_rir);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return static_cast<double>(ms) * 1e-3;
}

extern "C" double cuda_room_raytrace_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t output_mode,
    float* out_buf
) {
    return cuda_room_raytrace_batch_v2(
        scene_id, srcs, recs, n_pairs, fs, duration_s,
        n_rays, max_bounces, rec_radius, ambisonics_order, 0, output_mode, out_buf
    );
}

extern "C" double cuda_run_fdtd_batch_recs(
    int32_t nx, int32_t ny, int32_t nz,
    int32_t steps,
    float dx, float dt, float c,
    int32_t sx, int32_t sy_i, int32_t sz_i,
    int32_t n_recs,
    const int32_t* rec_ijk,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t ambisonics_order,
    float* out_recs
) {
    if (select_best_gpu() < 0 || nx < 3 || ny < 3 || nz < 3 || steps <= 0 || n_recs <= 0) return -1.0;
    int n_ch = (ambisonics_order >= 1) ? 4 : 1;
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t total = sz * static_cast<size_t>(nz);

    float lambda = fminf(0.50f, (c * dt) / dx);
    float lambda2 = lambda * lambda;
    // Convert diffuse Sabine absorption to normal-incidence locally-reacting impedance (Paris factor ~0.5)
    float alpha_norm = fminf(0.99f, 0.5f * robin_alpha);
    float refl = sqrtf(fmaxf(0.0f, 1.0f - alpha_norm));
    float beta = (1.0f - refl) / (1.0f + refl + 1e-12f);
    // Symmetric Finite-Volume (Bilbao 2013 / Hamilton 2016) Robin boundary coefficient
    float lb_half = 0.5f * lambda * beta;
    float rho = 1.21f;
    float vel_scale = dt / (rho * dx);
    float z_gain = rho * c;
    constexpr int FDTD_SRC_T0 = 24;

    sx = max(1, min(nx - 2, sx));
    sy_i = max(1, min(ny - 2, sy_i));
    sz_i = max(1, min(nz - 2, sz_i));
    size_t src_idx = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + sx;

    std::vector<int32_t> h_rec(static_cast<size_t>(n_recs) * 3);
    for (int r = 0; r < n_recs; ++r) {
        h_rec[3*r+0] = max(1, min(nx - 2, rec_ijk[3*r+0]));
        h_rec[3*r+1] = max(1, min(ny - 2, rec_ijk[3*r+1]));
        h_rec[3*r+2] = max(1, min(nz - 2, rec_ijk[3*r+2]));
    }

    float *d_pp = nullptr, *d_pc = nullptr, *d_pn = nullptr, *d_v = nullptr, *d_out = nullptr;
    uint8_t* d_solid = nullptr;
    int32_t* d_rec_ijk = nullptr;
    size_t out_n = static_cast<size_t>(n_recs) * n_ch * steps;

    bool alloc_ok = (cudaMalloc(&d_pp, total * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_pc, total * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_pn, total * sizeof(float)) == cudaSuccess) &&
                    (!solid_mask || (cudaMalloc(&d_solid, total * sizeof(uint8_t)) == cudaSuccess)) &&
                    (cudaMalloc(&d_rec_ijk, static_cast<size_t>(n_recs) * 3 * sizeof(int32_t)) == cudaSuccess) &&
                    (cudaMalloc(&d_v, static_cast<size_t>(n_recs) * 3 * sizeof(float)) == cudaSuccess) &&
                    (cudaMalloc(&d_out, out_n * sizeof(float)) == cudaSuccess);
    if (!alloc_ok) {
        if (d_pp) cudaFree(d_pp);
        if (d_pc) cudaFree(d_pc);
        if (d_pn) cudaFree(d_pn);
        if (d_solid) cudaFree(d_solid);
        if (d_rec_ijk) cudaFree(d_rec_ijk);
        if (d_v) cudaFree(d_v);
        if (d_out) cudaFree(d_out);
        return -1.0;
    }
    cudaMemset(d_pp, 0, total * sizeof(float));
    cudaMemset(d_pc, 0, total * sizeof(float));
    cudaMemset(d_pn, 0, total * sizeof(float));
    if (solid_mask) {
        cudaMemcpy(d_solid, solid_mask, total * sizeof(uint8_t), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_rec_ijk, h_rec.data(), static_cast<size_t>(n_recs) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_v, 0, static_cast<size_t>(n_recs) * 3 * sizeof(float));

    dim3 blk(8, 8, 4);
    dim3 grd((nx - 2 + 7) / 8, (ny - 2 + 7) / 8, (nz - 2 + 3) / 4);
    int r_grd = (n_recs + 127) / 128;

    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    for (int t = 0; t < steps; ++t) {
        fdtd_robin_voxel_step_kernel<<<grd, blk>>>(d_pc, d_pp, d_solid, d_pn, nx, ny, nz, lambda2, lb_half, src_idx, t, FDTD_SRC_T0);
        fdtd_batch_rec_kernel<<<r_grd, 128>>>(
            d_pn, d_solid, d_rec_ijk, nx, ny, nz, n_recs, steps, t, n_ch, vel_scale, z_gain, d_v, d_out
        );
        float* tmp = d_pp; d_pp = d_pc; d_pc = d_pn; d_pn = tmp;
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaError_t err = cudaGetLastError();
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    if (err == cudaSuccess) {
        err = cudaMemcpy(out_recs, d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost);
    }

    cudaFree(d_pp); cudaFree(d_pc); cudaFree(d_pn);
    if (d_solid) cudaFree(d_solid);
    cudaFree(d_rec_ijk); cudaFree(d_v); cudaFree(d_out);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return (err == cudaSuccess) ? (static_cast<double>(ms) * 1e-3) : -1.0;
}

extern "C" double cuda_room_hybrid_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t nx, int32_t ny, int32_t nz,
    float fdtd_dx, float fdtd_dt, float c_sound,
    int32_t fdtd_steps, int32_t fdtd_src_t0,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t n_groups,
    const int32_t* group_src_ijk,
    const int32_t* group_offsets,
    const int32_t* group_pair_idx,
    const int32_t* group_rec_ijk,
    int32_t n_sec_lp, const double* sos_lp,
    int32_t n_sec_hp, const double* sos_hp,
    float* out_rirs,
    float* out_timing_4f
) {
    if (select_best_gpu() < 0 || n_pairs <= 0 || n_groups <= 0) return -1.0;
    GpuRoomScene gs;
    {
        std::lock_guard<std::mutex> lk(g_gpu_scene_mtx);
        auto it = g_gpu_scenes.find(scene_id);
        if (it == g_gpu_scenes.end()) return -1.0;
        gs = it->second;
    }

    auto t_all0 = std::chrono::steady_clock::now();
    ambisonics_order = std::min(3, std::max(0, ambisonics_order));
    int n_ch = (ambisonics_order + 1) * (ambisonics_order + 1);
    int n_ch_fdtd = std::min(n_ch, 4);
    int n_bins = std::max(1, static_cast<int>(ceilf(duration_s * 1000.0f)));
    int n_samp = std::max(1, static_cast<int>(duration_s * fs));
    int chunk_sz = std::min(2500, n_pairs);

    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    size_t total_vox = sz * static_cast<size_t>(nz);
    int bz_blocks = (nz - 2 + 3) / 4;

    float lambda = fminf(0.50f, (c_sound * fdtd_dt) / fdtd_dx);
    float lambda2 = lambda * lambda;
    float alpha_norm = fminf(0.99f, 0.5f * robin_alpha);
    float refl = sqrtf(fmaxf(0.0f, 1.0f - alpha_norm));
    float beta = (1.0f - refl) / (1.0f + refl + 1e-12f);
    float lb_half = 0.5f * lambda * beta;
    float rho = 1.21f;
    float vel_scale = fdtd_dt / (rho * fdtd_dx);
    float z_gain = rho * c_sound;

    // Upload shared solid mask and SOS filter tables once
    uint8_t* d_solid = nullptr;
    double *d_sos_lp = nullptr, *d_sos_hp = nullptr;
    size_t chunk_etc_elems = static_cast<size_t>(chunk_sz) * n_ch * 8 * n_bins;
    size_t chunk_rir_elems = static_cast<size_t>(chunk_sz) * n_ch * n_samp;
    size_t chunk_sc_elems = static_cast<size_t>(chunk_sz) * n_samp;
    size_t chunk_ex_elems = (n_ch_fdtd > 1) ? static_cast<size_t>(chunk_sz) * (n_ch_fdtd - 1) * n_samp : 0;

    float *d_srcs = nullptr, *d_recs = nullptr, *d_etc = nullptr, *d_rir = nullptr;
    float *d_scratch = nullptr, *d_tmp_w = nullptr, *d_scratch_ex = nullptr, *d_scale = nullptr;
    uint8_t *d_los = nullptr, *d_fdtd_ok = nullptr;
    float* h_pinned = nullptr;
    std::vector<float> h_srcs(static_cast<size_t>(chunk_sz) * 3);
    std::vector<float> h_recs(static_cast<size_t>(chunk_sz) * 3);

    auto cleanup_common = [&]() {
        if (d_solid) cudaFree(d_solid);
        if (d_sos_lp) cudaFree(d_sos_lp);
        if (d_sos_hp) cudaFree(d_sos_hp);
        if (d_srcs) cudaFree(d_srcs);
        if (d_recs) cudaFree(d_recs);
        if (d_etc) cudaFree(d_etc);
        if (d_los) cudaFree(d_los);
        if (d_rir) cudaFree(d_rir);
        if (d_scratch) cudaFree(d_scratch);
        if (d_tmp_w) cudaFree(d_tmp_w);
        if (d_scratch_ex) cudaFree(d_scratch_ex);
        if (d_scale) cudaFree(d_scale);
        if (d_fdtd_ok) cudaFree(d_fdtd_ok);
        if (h_pinned) cudaFreeHost(h_pinned);
    };

    bool ok = (cudaMalloc(&d_solid, total_vox * sizeof(uint8_t)) == cudaSuccess) &&
              (cudaMalloc(&d_sos_lp, static_cast<size_t>(n_sec_lp) * 6 * sizeof(double)) == cudaSuccess) &&
              (cudaMalloc(&d_sos_hp, static_cast<size_t>(n_sec_hp) * 6 * sizeof(double)) == cudaSuccess) &&
              (cudaMalloc(&d_srcs, static_cast<size_t>(chunk_sz) * 3 * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_recs, static_cast<size_t>(chunk_sz) * 3 * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_etc, chunk_etc_elems * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_los, static_cast<size_t>(chunk_sz) * sizeof(uint8_t)) == cudaSuccess) &&
              (cudaMalloc(&d_rir, chunk_rir_elems * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_scratch, chunk_sc_elems * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_tmp_w, chunk_sc_elems * sizeof(float)) == cudaSuccess) &&
              (chunk_ex_elems == 0 || cudaMalloc(&d_scratch_ex, chunk_ex_elems * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_scale, static_cast<size_t>(chunk_sz) * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&d_fdtd_ok, static_cast<size_t>(chunk_sz) * sizeof(uint8_t)) == cudaSuccess) &&
              (cudaHostAlloc(&h_pinned, chunk_rir_elems * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    if (!ok) {
        cleanup_common();
        return -1.0;
    }

    cudaMemcpy(d_solid, solid_mask, total_vox * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sos_lp, sos_lp, static_cast<size_t>(n_sec_lp) * 6 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sos_hp, sos_hp, static_cast<size_t>(n_sec_hp) * 6 * sizeof(double), cudaMemcpyHostToDevice);

    const size_t max_fdtd_grid_bytes = static_cast<size_t>(1536) * 1024 * 1024;
    const size_t max_fdtd_raw_bytes = static_cast<size_t>(1536) * 1024 * 1024;
    const size_t bytes_per_src = 3 * total_vox * sizeof(float);
    const size_t bytes_per_rec_raw = static_cast<size_t>(n_ch_fdtd) * fdtd_steps * sizeof(float);
    const int max_b_mem = std::max(1, static_cast<int>(max_fdtd_grid_bytes / std::max<size_t>(1, bytes_per_src)));
    const int max_b_grid = std::max(1, 65535 / std::max(1, bz_blocks));
    const int max_b = std::min(max_b_mem, max_b_grid);

    double t_fdtd_s = 0.0, t_geom_s = 0.0, t_merge_s = 0.0, t_copy_s = 0.0;
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);

    int32_t g0 = 0;
    while (g0 < n_groups) {
        int32_t g1 = g0;
        int32_t batch_recs = 0;
        while (g1 < n_groups && (g1 - g0) < max_b) {
            int32_t nr = group_offsets[g1 + 1] - group_offsets[g1];
            if (g1 > g0 && static_cast<size_t>(batch_recs + nr) * bytes_per_rec_raw > max_fdtd_raw_bytes) break;
            batch_recs += nr;
            g1++;
        }
        int32_t n_batch = g1 - g0;
        if (batch_recs <= 0) { g0 = g1; continue; }

        std::vector<size_t> h_src_idxs(n_batch);
        std::vector<int32_t> h_rec_src_b(batch_recs);
        std::vector<size_t> h_rec_voxel(batch_recs);
        std::vector<int32_t> h_pair_map(batch_recs);
        int32_t cursor = 0;
        for (int32_t b = 0; b < n_batch; ++b) {
            int32_t g = g0 + b;
            int sx_i = max(1, min(nx - 2, group_src_ijk[3 * g + 0]));
            int sy_i = max(1, min(ny - 2, group_src_ijk[3 * g + 1]));
            int sz_i = max(1, min(nz - 2, group_src_ijk[3 * g + 2]));
            h_src_idxs[b] = static_cast<size_t>(sz_i) * sz + static_cast<size_t>(sy_i) * sy + sx_i;
            for (int32_t k = group_offsets[g]; k < group_offsets[g + 1]; ++k) {
                int rx_i = max(1, min(nx - 2, group_rec_ijk[3 * k + 0]));
                int ry_i = max(1, min(ny - 2, group_rec_ijk[3 * k + 1]));
                int rz_i = max(1, min(nz - 2, group_rec_ijk[3 * k + 2]));
                h_rec_src_b[cursor] = b;
                h_rec_voxel[cursor] = static_cast<size_t>(rz_i) * sz + static_cast<size_t>(ry_i) * sy + rx_i;
                h_pair_map[cursor] = group_pair_idx[k];
                cursor++;
            }
        }

        float *d_pp = nullptr, *d_pc = nullptr, *d_pn = nullptr, *d_raw = nullptr, *d_v = nullptr;
        size_t *d_src_idxs = nullptr, *d_rec_voxel = nullptr;
        int32_t *d_rec_src_b = nullptr;
        size_t grid_batch_elems = static_cast<size_t>(n_batch) * total_vox;
        size_t raw_elems = static_cast<size_t>(batch_recs) * n_ch_fdtd * fdtd_steps;

        auto cleanup_macro = [&]() {
            if (d_pp) cudaFree(d_pp);
            if (d_pc) cudaFree(d_pc);
            if (d_pn) cudaFree(d_pn);
            if (d_raw) cudaFree(d_raw);
            if (d_v) cudaFree(d_v);
            if (d_src_idxs) cudaFree(d_src_idxs);
            if (d_rec_voxel) cudaFree(d_rec_voxel);
            if (d_rec_src_b) cudaFree(d_rec_src_b);
        };

        bool mok = (cudaMalloc(&d_pp, grid_batch_elems * sizeof(float)) == cudaSuccess) &&
                   (cudaMalloc(&d_pc, grid_batch_elems * sizeof(float)) == cudaSuccess) &&
                   (cudaMalloc(&d_pn, grid_batch_elems * sizeof(float)) == cudaSuccess) &&
                   (cudaMalloc(&d_raw, raw_elems * sizeof(float)) == cudaSuccess) &&
                   (n_ch_fdtd == 1 || cudaMalloc(&d_v, static_cast<size_t>(batch_recs) * 3 * sizeof(float)) == cudaSuccess) &&
                   (cudaMalloc(&d_src_idxs, static_cast<size_t>(n_batch) * sizeof(size_t)) == cudaSuccess) &&
                   (cudaMalloc(&d_rec_voxel, static_cast<size_t>(batch_recs) * sizeof(size_t)) == cudaSuccess) &&
                   (cudaMalloc(&d_rec_src_b, static_cast<size_t>(batch_recs) * sizeof(int32_t)) == cudaSuccess);
        if (!mok) {
            cleanup_macro();
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
            cleanup_common();
            return -1.0;
        }
        cudaMemset(d_pp, 0, grid_batch_elems * sizeof(float));
        cudaMemset(d_pc, 0, grid_batch_elems * sizeof(float));
        cudaMemset(d_pn, 0, grid_batch_elems * sizeof(float));
        if (d_v) cudaMemset(d_v, 0, static_cast<size_t>(batch_recs) * 3 * sizeof(float));
        cudaMemcpy(d_src_idxs, h_src_idxs.data(), static_cast<size_t>(n_batch) * sizeof(size_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rec_voxel, h_rec_voxel.data(), static_cast<size_t>(batch_recs) * sizeof(size_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rec_src_b, h_rec_src_b.data(), static_cast<size_t>(batch_recs) * sizeof(int32_t), cudaMemcpyHostToDevice);

        dim3 blk(8, 8, 4);
        dim3 grd((nx - 2 + 7) / 8, (ny - 2 + 7) / 8, bz_blocks * n_batch);
        int r_grd = (batch_recs + 127) / 128;

        cudaEventRecord(ev0);
        for (int t = 0; t < fdtd_steps; ++t) {
            fdtd_fvm_multi_step_kernel<<<grd, blk>>>(
                d_pc, d_pp, d_solid, d_src_idxs, d_pn,
                nx, ny, nz, n_batch, bz_blocks, lambda2, lb_half, t, fdtd_src_t0
            );
            fdtd_multi_rec_kernel<<<r_grd, 128>>>(
                d_pn, d_solid, d_rec_src_b, d_rec_voxel,
                nx, ny, nz, batch_recs, fdtd_steps, t, n_ch_fdtd, vel_scale, z_gain, d_v, d_raw
            );
            float* tmp = d_pp; d_pp = d_pc; d_pc = d_pn; d_pn = tmp;
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        if (cudaGetLastError() != cudaSuccess) {
            cleanup_macro();
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
            cleanup_common();
            return -1.0;
        }
        float ms_fdtd = 0.0f;
        cudaEventElapsedTime(&ms_fdtd, ev0, ev1);
        t_fdtd_s += static_cast<double>(ms_fdtd) * 1e-3;

        // Free 3D FDTD grids early before chunked raytrace+crossover
        cudaFree(d_pp); d_pp = nullptr;
        cudaFree(d_pc); d_pc = nullptr;
        cudaFree(d_pn); d_pn = nullptr;
        if (d_v) { cudaFree(d_v); d_v = nullptr; }
        cudaFree(d_src_idxs); d_src_idxs = nullptr;
        cudaFree(d_rec_voxel); d_rec_voxel = nullptr;
        cudaFree(d_rec_src_b); d_rec_src_b = nullptr;

        for (int32_t c0 = 0; c0 < batch_recs; c0 += chunk_sz) {
            int32_t cn = std::min(chunk_sz, batch_recs - c0);
            for (int32_t lp = 0; lp < cn; ++lp) {
                int32_t pid = h_pair_map[c0 + lp];
                h_srcs[3 * lp + 0] = srcs[3 * pid + 0];
                h_srcs[3 * lp + 1] = srcs[3 * pid + 1];
                h_srcs[3 * lp + 2] = srcs[3 * pid + 2];
                h_recs[3 * lp + 0] = recs[3 * pid + 0];
                h_recs[3 * lp + 1] = recs[3 * pid + 1];
                h_recs[3 * lp + 2] = recs[3 * pid + 2];
            }
            size_t cn_etc_bytes = static_cast<size_t>(cn) * n_ch * 8 * n_bins * sizeof(float);
            size_t cn_rir_bytes = static_cast<size_t>(cn) * n_ch * n_samp * sizeof(float);
            cudaMemcpy(d_srcs, h_srcs.data(), static_cast<size_t>(cn) * 3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_recs, h_recs.data(), static_cast<size_t>(cn) * 3 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemset(d_etc, 0, cn_etc_bytes);
            cudaMemset(d_rir, 0, cn_rir_bytes);

            cudaEventRecord(ev0);
            room_raytrace_etc_kernel<<<cn, 256>>>(
                gs.d_nodes, gs.d_tris, gs.d_abs, gs.d_scat,
                d_srcs, d_recs, cn, duration_s, n_rays, max_bounces,
                rec_radius, ambisonics_order, n_ch, n_bins, 0, d_etc, d_los
            );
            int total_pb = cn * 8;
            synth_etc_band_kernel<<<(total_pb + 127) / 128, 128>>>(
                d_etc, d_srcs, d_recs, d_los, cn, n_ch, n_bins, n_samp, fs, ambisonics_order, d_rir
            );
            inject_direct_rir_kernel<<<(cn + 127) / 128, 128>>>(
                d_srcs, d_recs, d_los, cn, n_ch, n_samp, fs, ambisonics_order, d_rir
            );
            if (enable_diffraction && gs.d_edges && gs.n_edges > 0) {
                room_btm_diffraction_kernel<<<cn, 128>>>(
                    gs.d_nodes, gs.d_tris, gs.d_edges, gs.n_edges,
                    d_srcs, d_recs, cn, fs, duration_s, ambisonics_order, n_ch, n_samp, d_rir
                );
            }
            cudaEventRecord(ev1);

            hybrid_crossover_merge_w_kernel<<<(cn + 127) / 128, 128>>>(
                d_raw, c0, cn, n_ch, n_ch_fdtd, n_samp, fs,
                fdtd_steps, fdtd_dt, fdtd_src_t0,
                n_sec_lp, d_sos_lp, n_sec_hp, d_sos_hp,
                d_rir, d_scratch, d_tmp_w, d_scale, d_fdtd_ok
            );
            if (n_ch_fdtd > 1) {
                int total_ex = cn * (n_ch_fdtd - 1);
                hybrid_crossover_merge_ch_kernel<<<(total_ex + 127) / 128, 128>>>(
                    d_raw, c0, cn, n_ch, n_ch_fdtd, n_samp, fs,
                    fdtd_steps, fdtd_dt, fdtd_src_t0,
                    n_sec_lp, d_sos_lp, n_sec_hp, d_sos_hp,
                    d_scale, d_fdtd_ok, d_rir, d_scratch_ex
                );
            }
            cudaEventRecord(ev2);
            cudaEventSynchronize(ev2);
            float ms_g = 0.0f, ms_m = 0.0f;
            cudaEventElapsedTime(&ms_g, ev0, ev1);
            cudaEventElapsedTime(&ms_m, ev1, ev2);
            t_geom_s += static_cast<double>(ms_g) * 1e-3;
            t_merge_s += static_cast<double>(ms_m) * 1e-3;

            auto tc0 = std::chrono::steady_clock::now();
            cudaMemcpy(h_pinned, d_rir, cn_rir_bytes, cudaMemcpyDeviceToHost);
            size_t pair_floats = static_cast<size_t>(n_ch) * n_samp;
            for (int32_t lp = 0; lp < cn; ++lp) {
                int32_t pid = h_pair_map[c0 + lp];
                std::memcpy(
                    out_rirs + static_cast<size_t>(pid) * pair_floats,
                    h_pinned + static_cast<size_t>(lp) * pair_floats,
                    pair_floats * sizeof(float)
                );
            }
            auto tc1 = std::chrono::steady_clock::now();
            t_copy_s += std::chrono::duration<double>(tc1 - tc0).count();
        }
        cleanup_macro();
        g0 = g1;
    }

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cleanup_common();

    if (out_timing_4f) {
        out_timing_4f[0] = static_cast<float>(t_fdtd_s);
        out_timing_4f[1] = static_cast<float>(t_geom_s);
        out_timing_4f[2] = static_cast<float>(t_merge_s);
        out_timing_4f[3] = static_cast<float>(t_copy_s);
    }
    return (err == cudaSuccess) ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count() : -1.0;
}
