#include "wave_ultra_api.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "omp_compat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct Vec3 { float x, y, z; };
inline Vec3 sub3(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3 add3(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3 mul3(Vec3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
inline float norm3(Vec3 a) { return std::sqrt(dot3(a, a)); }

struct Tri {
    Vec3 v0, e1, e2, nrm, mn, mx, cen;
};

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// 8-wide SIMD BVH8 node (SoA AABB layout for _mm256_cmp_ps slab tests)
struct BvhNode {
    Vec3 mn, mx;
    int32_t left_or_first;
    int32_t count; // 0 => internal (left, left+1); >0 => leaf
};

struct alignas(32) Bvh8Node {
    float minx[8], miny[8], minz[8];
    float maxx[8], maxy[8], maxz[8];
    int32_t child[8]; // >= 0: child Bvh8Node index; < 0: -(leaf_first + 1)
    int32_t count[8]; // > 0: leaf tri count; 0: internal; -1: empty slot
};

struct BvhTree {
    std::vector<Tri> tris;
    std::vector<int32_t> idx;
    std::vector<BvhNode> nodes;
    std::vector<Bvh8Node> nodes8;

    void build(const float* verts, const int32_t* tri_idx, int32_t n_tris) {
        tris.resize(n_tris);
        idx.resize(n_tris);
        for (int32_t i = 0; i < n_tris; ++i) {
            idx[i] = i;
            int i0 = tri_idx[3*i], i1 = tri_idx[3*i+1], i2 = tri_idx[3*i+2];
            Vec3 v0{verts[3*i0], verts[3*i0+1], verts[3*i0+2]};
            Vec3 v1{verts[3*i1], verts[3*i1+1], verts[3*i1+2]};
            Vec3 v2{verts[3*i2], verts[3*i2+1], verts[3*i2+2]};
            Vec3 e1 = sub3(v1, v0), e2 = sub3(v2, v0);
            Vec3 c = cross3(e1, e2);
            float cl = std::max(norm3(c), 1e-12f);
            tris[i] = {
                v0, e1, e2, mul3(c, 1.0f / cl),
                {std::min({v0.x,v1.x,v2.x}), std::min({v0.y,v1.y,v2.y}), std::min({v0.z,v1.z,v2.z})},
                {std::max({v0.x,v1.x,v2.x}), std::max({v0.y,v1.y,v2.y}), std::max({v0.z,v1.z,v2.z})},
                mul3(add3(v0, add3(v1, v2)), 1.0f / 3.0f)
            };
        }
        nodes.reserve(n_tris * 2);
        nodes.push_back({{}, {}, 0, n_tris});
        update_bounds(0);
        subdivide(0);
        nodes8.clear();
        if (!nodes.empty()) collapse_to_bvh8(0);
    }

    void update_bounds(int ni) {
        Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
        for (int k = 0; k < nodes[ni].count; ++k) {
            const Tri& t = tris[idx[nodes[ni].left_or_first + k]];
            mn.x = std::min(mn.x, t.mn.x); mn.y = std::min(mn.y, t.mn.y); mn.z = std::min(mn.z, t.mn.z);
            mx.x = std::max(mx.x, t.mx.x); mx.y = std::max(mx.y, t.mx.y); mx.z = std::max(mx.z, t.mx.z);
        }
        nodes[ni].mn = mn;
        nodes[ni].mx = mx;
    }

    void subdivide(int ni) {
        int cnt = nodes[ni].count;
        if (cnt <= 4) return;
        Vec3 ext = sub3(nodes[ni].mx, nodes[ni].mn);
        int axis = (ext.y > ext.x && ext.y > ext.z) ? 1 : (ext.z > ext.x ? 2 : 0);
        float split = (axis == 0) ? 0.5f*(nodes[ni].mn.x+nodes[ni].mx.x)
                    : (axis == 1) ? 0.5f*(nodes[ni].mn.y+nodes[ni].mx.y)
                    : 0.5f*(nodes[ni].mn.z+nodes[ni].mx.z);
        int first = nodes[ni].left_or_first;
        int i = first, j = first + cnt - 1;
        while (i <= j) {
            float cv = (axis == 0) ? tris[idx[i]].cen.x : (axis == 1) ? tris[idx[i]].cen.y : tris[idx[i]].cen.z;
            if (cv < split) ++i;
            else { std::swap(idx[i], idx[j]); --j; }
        }
        int lc = i - first;
        if (lc == 0 || lc == cnt) return;
        int left = static_cast<int>(nodes.size());
        nodes.push_back({{}, {}, first, lc});
        nodes.push_back({{}, {}, i, cnt - lc});
        nodes[ni].left_or_first = left;
        nodes[ni].count = 0;
        update_bounds(left);
        update_bounds(left + 1);
        subdivide(left);
        subdivide(left + 1);
    }

    int collapse_to_bvh8(int bin_idx) {
        int out_idx = static_cast<int>(nodes8.size());
        nodes8.emplace_back();
        std::vector<int> frontier;
        const BvhNode& root = nodes[bin_idx];
        if (root.count > 0) {
            frontier.push_back(bin_idx);
        } else {
            frontier.push_back(root.left_or_first);
            frontier.push_back(root.left_or_first + 1);
            while (frontier.size() < 8) {
                int best_pos = -1;
                float best_area = -1.0f;
                for (int i = 0; i < static_cast<int>(frontier.size()); ++i) {
                    const BvhNode& fn = nodes[frontier[i]];
                    if (fn.count > 0) continue;
                    Vec3 e = sub3(fn.mx, fn.mn);
                    float area = e.x * e.y + e.y * e.z + e.z * e.x;
                    if (area > best_area) { best_area = area; best_pos = i; }
                }
                if (best_pos < 0) break;
                int exp_idx = frontier[best_pos];
                int lc = nodes[exp_idx].left_or_first;
                frontier[best_pos] = lc;
                frontier.push_back(lc + 1);
            }
        }
        Bvh8Node node{};
        for (int k = 0; k < 8; ++k) {
            if (k < static_cast<int>(frontier.size())) {
                int ci = frontier[k];
                const BvhNode& cn = nodes[ci];
                node.minx[k] = cn.mn.x; node.miny[k] = cn.mn.y; node.minz[k] = cn.mn.z;
                node.maxx[k] = cn.mx.x; node.maxy[k] = cn.mx.y; node.maxz[k] = cn.mx.z;
                if (cn.count > 0) {
                    node.child[k] = -(cn.left_or_first + 1);
                    node.count[k] = cn.count;
                } else {
                    node.count[k] = 0;
                    node.child[k] = ci; // temporarily store binary idx
                }
            } else {
                node.minx[k] = node.miny[k] = node.minz[k] = 1e30f;
                node.maxx[k] = node.maxy[k] = node.maxz[k] = -1e30f;
                node.child[k] = -1;
                node.count[k] = -1;
            }
        }
        nodes8[out_idx] = node;
        for (int k = 0; k < 8; ++k) {
            if (nodes8[out_idx].count[k] == 0) {
                int child_bin = nodes8[out_idx].child[k];
                int child8 = collapse_to_bvh8(child_bin);
                nodes8[out_idx].child[k] = child8;
            }
        }
        return out_idx;
    }

    inline bool aabb_hit(int ni, Vec3 orig, Vec3 inv_d, float t_max) const {
        const BvhNode& nd = nodes[ni];
        float tx1 = (nd.mn.x - orig.x) * inv_d.x, tx2 = (nd.mx.x - orig.x) * inv_d.x;
        float tmin = std::min(tx1, tx2), tmax = std::max(tx1, tx2);
        float ty1 = (nd.mn.y - orig.y) * inv_d.y, ty2 = (nd.mx.y - orig.y) * inv_d.y;
        tmin = std::max(tmin, std::min(ty1, ty2)); tmax = std::min(tmax, std::max(ty1, ty2));
        float tz1 = (nd.mn.z - orig.z) * inv_d.z, tz2 = (nd.mx.z - orig.z) * inv_d.z;
        tmin = std::max(tmin, std::min(tz1, tz2)); tmax = std::min(tmax, std::max(tz1, tz2));
        return tmax >= std::max(tmin, 1e-5f) && tmin < t_max;
    }

    inline bool intersect(Vec3 orig, Vec3 dir, float max_t, float& out_t, Vec3& out_nrm) const {
        if (nodes.empty()) return false;
        Vec3 inv_d{
            std::fabs(dir.x) > 1e-9f ? 1.0f / dir.x : 1e9f,
            std::fabs(dir.y) > 1e-9f ? 1.0f / dir.y : 1e9f,
            std::fabs(dir.z) > 1e-9f ? 1.0f / dir.z : 1e9f
        };
        float best_t = max_t;
        bool hit = false;
#if defined(__AVX2__)
        if (!nodes8.empty()) {
            const __m256 ox = _mm256_set1_ps(orig.x);
            const __m256 oy = _mm256_set1_ps(orig.y);
            const __m256 oz = _mm256_set1_ps(orig.z);
            const __m256 ix = _mm256_set1_ps(inv_d.x);
            const __m256 iy = _mm256_set1_ps(inv_d.y);
            const __m256 iz = _mm256_set1_ps(inv_d.z);
            const __m256 eps = _mm256_set1_ps(1e-5f);
            __m256 best_v = _mm256_set1_ps(best_t);
            int stack[128];
            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                const Bvh8Node& nd = nodes8[stack[--sp]];
                __m256 tx1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.minx), ox), ix);
                __m256 tx2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxx), ox), ix);
                __m256 tmin = _mm256_min_ps(tx1, tx2);
                __m256 tmax = _mm256_max_ps(tx1, tx2);
                __m256 ty1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.miny), oy), iy);
                __m256 ty2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxy), oy), iy);
                tmin = _mm256_max_ps(tmin, _mm256_min_ps(ty1, ty2));
                tmax = _mm256_min_ps(tmax, _mm256_max_ps(ty1, ty2));
                __m256 tz1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.minz), oz), iz);
                __m256 tz2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxz), oz), iz);
                tmin = _mm256_max_ps(tmin, _mm256_min_ps(tz1, tz2));
                tmax = _mm256_min_ps(tmax, _mm256_max_ps(tz1, tz2));
                __m256 hm = _mm256_and_ps(
                    _mm256_cmp_ps(tmax, _mm256_max_ps(tmin, eps), _CMP_GE_OQ),
                    _mm256_cmp_ps(tmin, best_v, _CMP_LT_OQ)
                );
                int mask = _mm256_movemask_ps(hm);
                while (mask) {
                    int k = __builtin_ctz(mask);
                    mask &= mask - 1;
                    int cnt = nd.count[k];
                    if (cnt < 0) continue;
                    if (cnt > 0) {
                        int first = -(nd.child[k] + 1);
                        for (int t_i = 0; t_i < cnt; ++t_i) {
                            const Tri& t = tris[idx[first + t_i]];
                            Vec3 pvec = cross3(dir, t.e2);
                            float det = dot3(t.e1, pvec);
                            if (std::fabs(det) < 1e-8f) continue;
                            float inv_det = 1.0f / det;
                            Vec3 tvec = sub3(orig, t.v0);
                            float u = dot3(tvec, pvec) * inv_det;
                            if (u < 0.0f || u > 1.0f) continue;
                            Vec3 qvec = cross3(tvec, t.e1);
                            float v = dot3(dir, qvec) * inv_det;
                            if (v < 0.0f || u + v > 1.0f) continue;
                            float th = dot3(t.e2, qvec) * inv_det;
                            if (th > 1e-4f && th < best_t) {
                                best_t = th;
                                best_v = _mm256_set1_ps(best_t);
                                out_nrm = (dot3(dir, t.nrm) > 0.0f) ? mul3(t.nrm, -1.0f) : t.nrm;
                                hit = true;
                            }
                        }
                    } else if (sp < 127) {
                        stack[sp++] = nd.child[k];
                    }
                }
            }
            out_t = best_t;
            return hit;
        }
#endif
        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int ni = stack[--sp];
            if (!aabb_hit(ni, orig, inv_d, best_t)) continue;
            const BvhNode& nd = nodes[ni];
            if (nd.count > 0) {
                for (int k = 0; k < nd.count; ++k) {
                    const Tri& t = tris[idx[nd.left_or_first + k]];
                    Vec3 pvec = cross3(dir, t.e2);
                    float det = dot3(t.e1, pvec);
                    if (std::fabs(det) < 1e-8f) continue;
                    float inv_det = 1.0f / det;
                    Vec3 tvec = sub3(orig, t.v0);
                    float u = dot3(tvec, pvec) * inv_det;
                    if (u < 0.0f || u > 1.0f) continue;
                    Vec3 qvec = cross3(tvec, t.e1);
                    float v = dot3(dir, qvec) * inv_det;
                    if (v < 0.0f || u + v > 1.0f) continue;
                    float th = dot3(t.e2, qvec) * inv_det;
                    if (th > 1e-4f && th < best_t) {
                        best_t = th;
                        out_nrm = (dot3(dir, t.nrm) > 0.0f) ? mul3(t.nrm, -1.0f) : t.nrm;
                        hit = true;
                    }
                }
            } else if (sp < 62) {
                stack[sp++] = nd.left_or_first;
                stack[sp++] = nd.left_or_first + 1;
            }
        }
        out_t = best_t;
        return hit;
    }
};

// Explicit ACN/SN3D real spherical harmonics up to order 3 (+x front, +y left, +z up)
inline void sn3d_weights(float ux, float uy, float uz, int order, float* out) {
    out[0] = 1.0f;
    if (order == 0) return;
    out[1] = uy; out[2] = uz; out[3] = ux;
    if (order == 1) return;
    const float s3 = 1.7320508f;
    out[4] = s3 * ux * uy;
    out[5] = s3 * uy * uz;
    out[6] = 0.5f * (3.0f * uz * uz - 1.0f);
    out[7] = s3 * ux * uz;
    out[8] = 0.5f * s3 * (ux * ux - uy * uy);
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

inline float xorshift_f32(uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return static_cast<float>(s >> 40) * (1.0f / 16777216.0f);
}

struct EdgeKey2 {
    int32_t a, b;
    bool operator==(const EdgeKey2& o) const { return a == o.a && b == o.b; }
};
struct EdgeHash2 {
    size_t operator()(const EdgeKey2& k) const { return (size_t(k.a) * 73856093u) ^ (size_t(k.b) * 19349663u); }
};

} // namespace

extern "C" double wr_bvh8_raytrace_and_diffraction(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    const float* room_dim_opt,
    float sx, float sy, float sz,
    float rx, float ry, float rz,
    int32_t fs, float duration_s,
    const float* abs_6band,
    float scattering,
    int32_t n_rays, int32_t ism_order, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t threads,
    float* out_rir
) {
    if (threads < 1) threads = 1;
    ambisonics_order = std::min(3, std::max(0, ambisonics_order));
    const int n_ch = (ambisonics_order + 1) * (ambisonics_order + 1);
    const int n_samp = std::max(1, static_cast<int>(duration_s * fs));
    const float c = 343.0f;
    const float rec_r2 = 0.25f; // radius 0.5m
    const float max_dist = (static_cast<float>(n_samp) / fs) * c;

    float avg_abs = 0.0f;
    for (int b = 0; b < 6; ++b) avg_abs += abs_6band[b];
    avg_abs /= 6.0f;
    const float refl = std::max(0.0f, 1.0f - avg_abs);

    auto t0 = std::chrono::steady_clock::now();
    BvhTree bvh;
    bvh.build(tri_verts, tri_idx, n_tris);

    std::fill(out_rir, out_rir + static_cast<size_t>(n_ch) * n_samp, 0.0f);

    // Parallel ray tracing with thread-local RIR buffers
    std::vector<std::vector<float>> thr_rirs(threads, std::vector<float>(static_cast<size_t>(n_ch) * n_samp, 0.0f));
    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        float* local_out = thr_rirs[tid].data();
        uint64_t rng = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(tid + 1) * 0xbf58476d1ce4e5b9ull);
        float w_buf[16];

        #pragma omp for schedule(static)
        for (int r_i = 0; r_i < n_rays; ++r_i) {
            float z = 1.0f - 2.0f * xorshift_f32(rng);
            float phi = 6.2831853f * xorshift_f32(rng);
            float rxy = std::sqrt(std::max(0.0f, 1.0f - z * z));
            Vec3 dir{rxy * std::cos(phi), rxy * std::sin(phi), z};
            Vec3 pos{sx, sy, sz};
            float energy = 1.0f, dist_acc = 0.0f;

            for (int bounce = 0; bounce < 64 && energy > 1e-4f && dist_acc < max_dist; ++bounce) {
                float t_hit = 0.0f;
                Vec3 nrm{};
                if (!bvh.intersect(pos, dir, 1e20f, t_hit, nrm)) break;

                if (bounce > 0) {
                    Vec3 to_rec{rx - pos.x, ry - pos.y, rz - pos.z};
                    float proj = dot3(to_rec, dir);
                    if (proj > 0.0f && proj < t_hit) {
                        float d2 = dot3(to_rec, to_rec) - proj * proj;
                        if (d2 < rec_r2) {
                            int idx = static_cast<int>(((dist_acc + proj) / c) * fs);
                            if (idx >= 0 && idx < n_samp) {
                                float amp = std::sqrt(energy / static_cast<float>(n_rays));
                                sn3d_weights(-dir.x, -dir.y, -dir.z, ambisonics_order, w_buf);
                                for (int ch = 0; ch < n_ch; ++ch) local_out[static_cast<size_t>(ch) * n_samp + idx] += amp * w_buf[ch];
                            }
                        }
                    }
                }
                pos = add3(pos, mul3(dir, t_hit));
                dist_acc += t_hit;
                energy *= refl;
                if (xorshift_f32(rng) < scattering) {
                    float dz = 1.0f - 2.0f * xorshift_f32(rng);
                    float dphi = 6.2831853f * xorshift_f32(rng);
                    float dr = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
                    Vec3 d{nrm.x + dr * std::cos(dphi), nrm.y + dr * std::sin(dphi), nrm.z + dz};
                    dir = mul3(d, 1.0f / std::max(norm3(d), 1e-8f));
                } else {
                    float dn = dot3(dir, nrm);
                    dir = sub3(dir, mul3(nrm, 2.0f * dn));
                }
            }
        }
    }

    for (int tid = 0; tid < threads; ++tid) {
        const float* src_b = thr_rirs[tid].data();
        for (size_t i = 0; i < static_cast<size_t>(n_ch) * n_samp; ++i) out_rir[i] += src_b[i];
    }

    // Exact ISM for shoebox if room_dim_opt provided
    if (room_dim_opt && ism_order >= 0) {
        float lx = room_dim_opt[0], ly = room_dim_opt[1], lz = room_dim_opt[2];
        float r_amp = std::sqrt(refl);
        float w_buf[16];
        for (int mx = -ism_order; mx <= ism_order; ++mx) {
            for (int my = -ism_order; my <= ism_order; ++my) {
                for (int mz = -ism_order; mz <= ism_order; ++mz) {
                    int ord = std::abs(mx) + std::abs(my) + std::abs(mz);
                    if (ord > ism_order) continue;
                    float ix = mx * lx + ((mx & 1) ? (lx - sx) : sx);
                    float iy = my * ly + ((my & 1) ? (ly - sy) : sy);
                    float iz = mz * lz + ((mz & 1) ? (lz - sz) : sz);
                    float dx = ix - rx, dy = iy - ry, dz = iz - rz;
                    float dist = std::max(std::sqrt(dx*dx + dy*dy + dz*dz), 0.05f);
                    int idx = static_cast<int>((dist / c) * fs);
                    if (idx >= 0 && idx < n_samp) {
                        float amp = std::pow(r_amp, static_cast<float>(ord)) / (4.0f * 3.14159265f * dist);
                        sn3d_weights(dx / dist, dy / dist, dz / dist, ambisonics_order, w_buf);
                        for (int ch = 0; ch < n_ch; ++ch) out_rir[static_cast<size_t>(ch) * n_samp + idx] += amp * w_buf[ch];
                    }
                }
            }
        }
    }

    // Biot-Tolstoy-Medwin (BTM) / UTD Convex Wedge Edge Diffraction
    if (enable_diffraction) {
        struct EdgeTri { int32_t t0, t1; int32_t v0, v1; };
        std::unordered_map<EdgeKey2, EdgeTri, EdgeHash2> edges;
        for (int t = 0; t < n_tris; ++t) {
            for (int e = 0; e < 3; ++e) {
                int32_t a = tri_idx[3*t + e], b = tri_idx[3*t + (e+1)%3];
                int32_t sa = std::min(a, b), sb = std::max(a, b);
                EdgeKey2 key{sa, sb};
                auto it = edges.find(key);
                if (it == edges.end()) edges.emplace(key, EdgeTri{t, -1, sa, sb});
                else it->second.t1 = t;
            }
        }
        Vec3 src_v{sx, sy, sz}, rec_v{rx, ry, rz};
        float w_buf[16];
        for (const auto& kv : edges) {
            const EdgeTri& et = kv.second;
            if (et.t1 < 0) continue;
            float cos_ang = dot3(bvh.tris[et.t0].nrm, bvh.tris[et.t1].nrm);
            // Sharp wedge if dihedral angle differs noticeably from flat (< 0.85)
            if (cos_ang > 0.85f) continue;
            Vec3 A{tri_verts[3*et.v0], tri_verts[3*et.v0+1], tri_verts[3*et.v0+2]};
            Vec3 B{tri_verts[3*et.v1], tri_verts[3*et.v1+1], tri_verts[3*et.v1+2]};
            Vec3 ab = sub3(B, A);
            float ab_len = norm3(ab);
            if (ab_len < 1e-5f) continue;
            Vec3 e_hat = mul3(ab, 1.0f / ab_len);
            float cos_clamped = std::max(-1.0f, std::min(1.0f, cos_ang));
            float theta_w = 3.14159265f + std::acos(cos_clamped);
            float nu = 3.14159265f / theta_w;

            // Wedge tangent frame around edge e_hat with face-0 tangent as theta=0
            Vec3 n0 = bvh.tris[et.t0].nrm;
            Vec3 t0_vec = cross3(n0, e_hat);
            float t0_n = norm3(t0_vec);
            if (t0_n < 1e-6f) continue;
            t0_vec = mul3(t0_vec, 1.0f / t0_n);
            Vec3 b0_vec = cross3(e_hat, t0_vec);

            Vec3 sa = sub3(src_v, A), ra = sub3(rec_v, A);
            float zs = dot3(sa, e_hat), zr = dot3(ra, e_hat);
            Vec3 sp_v = sub3(sa, mul3(e_hat, zs));
            Vec3 rp_v = sub3(ra, mul3(e_hat, zr));
            float rs = norm3(sp_v), rr = norm3(rp_v);
            if (rs < 1e-4f || rr < 1e-4f) continue;

            float th_s = std::atan2(dot3(sp_v, b0_vec), dot3(sp_v, t0_vec));
            float th_r = std::atan2(dot3(rp_v, b0_vec), dot3(rp_v, t0_vec));
            if (th_s < 0.0f) th_s += 2.0f * 3.14159265f;
            if (th_r < 0.0f) th_r += 2.0f * 3.14159265f;

            // 8-point Gauss-Legendre integration along finite edge AB (Svensson 1999 BTM)
            static constexpr float GL_X[8] = {
                -0.96028986f, -0.79666648f, -0.52553241f, -0.18343464f,
                 0.18343464f,  0.52553241f,  0.79666648f,  0.96028986f
            };
            static constexpr float GL_W[8] = {
                0.10122854f, 0.22238103f, 0.31370665f, 0.36268378f,
                0.36268378f, 0.31370665f, 0.22238103f, 0.10122854f
            };
            const float half_L = 0.5f * ab_len;
            const float phases[4] = {
                3.14159265f + th_s + th_r,
                3.14159265f + th_s - th_r,
                3.14159265f - th_s + th_r,
                3.14159265f - th_s - th_r
            };
            for (int q = 0; q < 8; ++q) {
                float z = half_L * (1.0f + GL_X[q]);
                Vec3 M = add3(A, mul3(e_hat, z));
                Vec3 sm = sub3(M, src_v), mr = sub3(rec_v, M);
                float d_s = norm3(sm), d_r = norm3(mr);
                if (d_s < 1e-4f || d_r < 1e-4f) continue;
                float th1 = 0.0f, th2 = 0.0f; Vec3 nn{};
                bool blk1 = bvh.intersect(src_v, mul3(sm, 1.0f / d_s), d_s - 2e-3f, th1, nn);
                bool blk2 = bvh.intersect(M, mul3(mr, 1.0f / d_r), d_r - 2e-3f, th2, nn);
                if (blk1 || blk2) continue;
                float cosh_eta = (d_s * d_r + (z - zs) * (z - zr)) / (rs * rr);
                float eta = std::acosh(std::max(1.0f + 1e-6f, cosh_eta));
                float cosh_nu_eta = std::cosh(nu * eta);
                float beta = 0.0f;
                for (int p_i = 0; p_i < 4; ++p_i) {
                    float phi = nu * phases[p_i];
                    float denom = cosh_nu_eta - std::cos(phi);
                    if (std::fabs(denom) > 1e-6f) beta += std::sin(phi) / denom;
                }
                float btm_amp = -(nu / (4.0f * 3.14159265f)) * (beta / (d_s * d_r)) * (GL_W[q] * half_L);
                int idx = static_cast<int>(((d_s + d_r) / c) * fs);
                if (idx >= 0 && idx < n_samp) {
                    Vec3 arr_dir = mul3(sub3(M, rec_v), 1.0f / d_r);
                    sn3d_weights(arr_dir.x, arr_dir.y, arr_dir.z, ambisonics_order, w_buf);
                    for (int ch = 0; ch < n_ch; ++ch) {
                        out_rir[static_cast<size_t>(ch) * n_samp + idx] += btm_amp * w_buf[ch];
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// ---- Phase 6: Persistent 50k-Triangle Room Scene & 8-Band Batched Raytracer ----
namespace {

struct SahBin {
    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    int count = 0;
};

struct FlatBvh2Node {
    float minx, miny, minz;
    int32_t left_or_first;
    float maxx, maxy, maxz;
    int32_t count;
};

struct SharpEdge {
    Vec3 A, B, e_hat, t_ref, b_ref;
    float ab_len, theta_w, nu;
};

struct RoomScene {
    BvhTree bvh;
    std::vector<int32_t> tri_mat_id;
    std::vector<float> mat_abs_8;
    std::vector<float> mat_scat_8;
    int32_t n_mats = 0;
    std::vector<SharpEdge> sharp_edges;
    bool gpu_uploaded = false;
};

std::mutex g_scene_mtx;
std::unordered_map<int32_t, std::unique_ptr<RoomScene>> g_scenes;
int32_t g_next_scene_id = 1;

void subdivide_sah(BvhTree& bvh, int ni) {
    int cnt = bvh.nodes[ni].count;
    if (cnt <= 4) return;
    int first = bvh.nodes[ni].left_or_first;
    Vec3 cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
    for (int k = 0; k < cnt; ++k) {
        const Vec3& c = bvh.tris[bvh.idx[first + k]].cen;
        cmin.x = std::min(cmin.x, c.x); cmin.y = std::min(cmin.y, c.y); cmin.z = std::min(cmin.z, c.z);
        cmax.x = std::max(cmax.x, c.x); cmax.y = std::max(cmax.y, c.y); cmax.z = std::max(cmax.z, c.z);
    }
    Vec3 ext = sub3(cmax, cmin);
    int best_axis = -1;
    float best_split = 0.0f;
    float best_cost = 1e30f;
    constexpr int NBINS = 8;

    for (int axis = 0; axis < 3; ++axis) {
        float ax_ext = (axis == 0) ? ext.x : (axis == 1 ? ext.y : ext.z);
        if (ax_ext < 1e-6f) continue;
        float ax_min = (axis == 0) ? cmin.x : (axis == 1 ? cmin.y : cmin.z);
        SahBin bins[NBINS];
        float scale = static_cast<float>(NBINS) / ax_ext;
        for (int k = 0; k < cnt; ++k) {
            const Tri& t = bvh.tris[bvh.idx[first + k]];
            float cv = (axis == 0) ? t.cen.x : (axis == 1 ? t.cen.y : t.cen.z);
            int bi = std::min(NBINS - 1, std::max(0, static_cast<int>((cv - ax_min) * scale)));
            bins[bi].count++;
            bins[bi].mn.x = std::min(bins[bi].mn.x, t.mn.x);
            bins[bi].mn.y = std::min(bins[bi].mn.y, t.mn.y);
            bins[bi].mn.z = std::min(bins[bi].mn.z, t.mn.z);
            bins[bi].mx.x = std::max(bins[bi].mx.x, t.mx.x);
            bins[bi].mx.y = std::max(bins[bi].mx.y, t.mx.y);
            bins[bi].mx.z = std::max(bins[bi].mx.z, t.mx.z);
        }
        float left_area[NBINS - 1], right_area[NBINS - 1];
        int left_cnt[NBINS - 1], right_cnt[NBINS - 1];
        Vec3 lmn{1e30f, 1e30f, 1e30f}, lmx{-1e30f, -1e30f, -1e30f};
        int lc = 0;
        for (int i = 0; i < NBINS - 1; ++i) {
            lc += bins[i].count;
            left_cnt[i] = lc;
            lmn.x = std::min(lmn.x, bins[i].mn.x); lmn.y = std::min(lmn.y, bins[i].mn.y); lmn.z = std::min(lmn.z, bins[i].mn.z);
            lmx.x = std::max(lmx.x, bins[i].mx.x); lmx.y = std::max(lmx.y, bins[i].mx.y); lmx.z = std::max(lmx.z, bins[i].mx.z);
            Vec3 e = sub3(lmx, lmn);
            left_area[i] = (lc > 0) ? (e.x*e.y + e.y*e.z + e.z*e.x) : 0.0f;
        }
        Vec3 rmn{1e30f, 1e30f, 1e30f}, rmx{-1e30f, -1e30f, -1e30f};
        int rc = 0;
        for (int i = NBINS - 1; i >= 1; --i) {
            rc += bins[i].count;
            right_cnt[i - 1] = rc;
            rmn.x = std::min(rmn.x, bins[i].mn.x); rmn.y = std::min(rmn.y, bins[i].mn.y); rmn.z = std::min(rmn.z, bins[i].mn.z);
            rmx.x = std::max(rmx.x, bins[i].mx.x); rmx.y = std::max(rmx.y, bins[i].mx.y); rmx.z = std::max(rmx.z, bins[i].mx.z);
            Vec3 e = sub3(rmx, rmn);
            right_area[i - 1] = (rc > 0) ? (e.x*e.y + e.y*e.z + e.z*e.x) : 0.0f;
        }
        for (int i = 0; i < NBINS - 1; ++i) {
            if (left_cnt[i] == 0 || right_cnt[i] == 0) continue;
            float cost = left_cnt[i] * left_area[i] + right_cnt[i] * right_area[i];
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_split = ax_min + (static_cast<float>(i + 1) * ax_ext) / static_cast<float>(NBINS);
            }
        }
    }

    if (best_axis < 0) return;
    int i = first, j = first + cnt - 1;
    while (i <= j) {
        float cv = (best_axis == 0) ? bvh.tris[bvh.idx[i]].cen.x : (best_axis == 1 ? bvh.tris[bvh.idx[i]].cen.y : bvh.tris[bvh.idx[i]].cen.z);
        if (cv < best_split) ++i;
        else { std::swap(bvh.idx[i], bvh.idx[j]); --j; }
    }
    int lc = i - first;
    if (lc == 0 || lc == cnt) return;
    int left = static_cast<int>(bvh.nodes.size());
    bvh.nodes.push_back({{}, {}, first, lc});
    bvh.nodes.push_back({{}, {}, i, cnt - lc});
    bvh.nodes[ni].left_or_first = left;
    bvh.nodes[ni].count = 0;
    bvh.update_bounds(left);
    bvh.update_bounds(left + 1);
    subdivide_sah(bvh, left);
    subdivide_sah(bvh, left + 1);
}

inline bool bvh_intersect_tri(
    const BvhTree& bvh, Vec3 orig, Vec3 dir, float max_t,
    float& out_t, Vec3& out_nrm, int32_t& out_tri
) {
    if (bvh.nodes.empty()) return false;
    Vec3 inv_d{
        std::fabs(dir.x) > 1e-9f ? 1.0f / dir.x : 1e9f,
        std::fabs(dir.y) > 1e-9f ? 1.0f / dir.y : 1e9f,
        std::fabs(dir.z) > 1e-9f ? 1.0f / dir.z : 1e9f
    };
    float best_t = max_t;
    bool hit = false;
    int32_t best_tri = -1;
#if defined(__AVX2__)
    if (!bvh.nodes8.empty()) {
        const __m256 ox = _mm256_set1_ps(orig.x);
        const __m256 oy = _mm256_set1_ps(orig.y);
        const __m256 oz = _mm256_set1_ps(orig.z);
        const __m256 ix = _mm256_set1_ps(inv_d.x);
        const __m256 iy = _mm256_set1_ps(inv_d.y);
        const __m256 iz = _mm256_set1_ps(inv_d.z);
        const __m256 eps = _mm256_set1_ps(1e-5f);
        __m256 best_v = _mm256_set1_ps(best_t);
        int stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Bvh8Node& nd = bvh.nodes8[stack[--sp]];
            __m256 tx1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.minx), ox), ix);
            __m256 tx2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxx), ox), ix);
            __m256 tmin = _mm256_min_ps(tx1, tx2);
            __m256 tmax = _mm256_max_ps(tx1, tx2);
            __m256 ty1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.miny), oy), iy);
            __m256 ty2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxy), oy), iy);
            tmin = _mm256_max_ps(tmin, _mm256_min_ps(ty1, ty2));
            tmax = _mm256_min_ps(tmax, _mm256_max_ps(ty1, ty2));
            __m256 tz1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.minz), oz), iz);
            __m256 tz2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(nd.maxz), oz), iz);
            tmin = _mm256_max_ps(tmin, _mm256_min_ps(tz1, tz2));
            tmax = _mm256_min_ps(tmax, _mm256_max_ps(tz1, tz2));
            __m256 hm = _mm256_and_ps(
                _mm256_cmp_ps(tmax, _mm256_max_ps(tmin, eps), _CMP_GE_OQ),
                _mm256_cmp_ps(tmin, best_v, _CMP_LT_OQ)
            );
            int mask = _mm256_movemask_ps(hm);
            while (mask) {
                int k = __builtin_ctz(mask);
                mask &= mask - 1;
                int cnt = nd.count[k];
                if (cnt < 0) continue;
                if (cnt > 0) {
                    int first = -(nd.child[k] + 1);
                    for (int t_i = 0; t_i < cnt; ++t_i) {
                        int32_t tidx = bvh.idx[first + t_i];
                        const Tri& t = bvh.tris[tidx];
                        Vec3 pvec = cross3(dir, t.e2);
                        float det = dot3(t.e1, pvec);
                        if (std::fabs(det) < 1e-8f) continue;
                        float inv_det = 1.0f / det;
                        Vec3 tvec = sub3(orig, t.v0);
                        float u = dot3(tvec, pvec) * inv_det;
                        if (u < 0.0f || u > 1.0f) continue;
                        Vec3 qvec = cross3(tvec, t.e1);
                        float v = dot3(dir, qvec) * inv_det;
                        if (v < 0.0f || u + v > 1.0f) continue;
                        float th = dot3(t.e2, qvec) * inv_det;
                        if (th > 1e-4f && th < best_t) {
                            best_t = th;
                            best_v = _mm256_set1_ps(best_t);
                            out_nrm = (dot3(dir, t.nrm) > 0.0f) ? mul3(t.nrm, -1.0f) : t.nrm;
                            best_tri = tidx;
                            hit = true;
                        }
                    }
                } else if (sp < 127) {
                    stack[sp++] = nd.child[k];
                }
            }
        }
        out_t = best_t;
        out_tri = best_tri;
        return hit;
    }
#endif
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int ni = stack[--sp];
        if (!bvh.aabb_hit(ni, orig, inv_d, best_t)) continue;
        const BvhNode& nd = bvh.nodes[ni];
        if (nd.count > 0) {
            for (int k = 0; k < nd.count; ++k) {
                int32_t tidx = bvh.idx[nd.left_or_first + k];
                const Tri& t = bvh.tris[tidx];
                Vec3 pvec = cross3(dir, t.e2);
                float det = dot3(t.e1, pvec);
                if (std::fabs(det) < 1e-8f) continue;
                float inv_det = 1.0f / det;
                Vec3 tvec = sub3(orig, t.v0);
                float u = dot3(tvec, pvec) * inv_det;
                if (u < 0.0f || u > 1.0f) continue;
                Vec3 qvec = cross3(tvec, t.e1);
                float v = dot3(dir, qvec) * inv_det;
                if (v < 0.0f || u + v > 1.0f) continue;
                float th = dot3(t.e2, qvec) * inv_det;
                if (th > 1e-4f && th < best_t) {
                    best_t = th;
                    out_nrm = (dot3(dir, t.nrm) > 0.0f) ? mul3(t.nrm, -1.0f) : t.nrm;
                    best_tri = tidx;
                    hit = true;
                }
            }
        } else if (sp < 62) {
            stack[sp++] = nd.left_or_first;
            stack[sp++] = nd.left_or_first + 1;
        }
    }
    out_t = best_t;
    out_tri = best_tri;
    return hit;
}

static constexpr float ISO_AIR_ATTEN_DB_M[8] = {
    0.0004f, 0.0012f, 0.0028f, 0.0052f, 0.0102f, 0.0290f, 0.0950f, 0.3000f
};
static constexpr float BAND_CENTERS_HZ[8] = {
    125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f, 16000.0f
};

void synthesize_8band_etc_to_rir(
    const float* etc, int n_ch, int n_bins, int n_samp, int fs,
    uint64_t seed, float* out_rir
) {
    // etc layout: [n_ch, 8, n_bins]; ch=0 is omni energy (>=0), ch>=1 is signed directional energy sum(E*Y_ch)
    std::vector<float> tmp(n_samp);
    std::vector<float> band_sig(n_samp);
    const double fs_d = static_cast<double>(fs);

    for (int b = 0; b < 8; ++b) {
        const float* etc_w = etc + static_cast<size_t>(b) * n_bins;
        double total_w = 0.0;
        for (int k = 0; k < n_bins; ++k) total_w += std::max(0.0, static_cast<double>(etc_w[k]));
        if (total_w < 1e-18) continue;

        double fc = std::min(0.45 * fs_d, static_cast<double>(BAND_CENTERS_HZ[b]));
        double w0 = 2.0 * 3.14159265358979323846 * fc / fs_d;
        double Q = 1.41421356237;
        double alpha = std::sin(w0) / (2.0 * Q);
        double a0 = 1.0 + alpha;
        double b0 = alpha / a0, b2 = -alpha / a0;
        double a1 = (-2.0 * std::cos(w0)) / a0, a2 = (1.0 - alpha) / a0;

        uint64_t rng_b = seed ^ (0x517cc1b727220a95ull + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ull);
        std::vector<float> noise_u(n_samp);
        for (int i = 0; i < n_samp; ++i) {
            noise_u[i] = (xorshift_f32(rng_b) + xorshift_f32(rng_b) + xorshift_f32(rng_b) - 1.5f) * 2.0f;
        }

        // Normalize using W channel so all channels keep coherent phase and exact directional ratios
        double gain_w = 1.0;
        for (int ch = 0; ch < n_ch; ++ch) {
            const float* etc_b = etc + (static_cast<size_t>(ch) * 8 + b) * n_bins;
            for (int i = 0; i < n_samp; ++i) {
                int bin = std::min(n_bins - 1, (i * 1000) / fs);
                float ew = std::max(0.0f, etc_w[bin]);
                float env = std::sqrt(ew);
                if (ch > 0) {
                    float ratio = (ew > 1e-18f) ? std::max(-1.0f, std::min(1.0f, etc_b[bin] / ew)) : 0.0f;
                    env *= ratio;
                }
                tmp[i] = noise_u[i] * env;
            }
            double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
            double filt_e = 0.0;
            for (int i = 0; i < n_samp; ++i) {
                double x0 = tmp[i];
                double y0 = b0 * x0 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = x0;
                y2 = y1; y1 = y0;
                band_sig[i] = static_cast<float>(y0);
                if (ch == 0) filt_e += y0 * y0;
            }
            if (ch == 0) {
                if (filt_e <= 1e-24) break;
                gain_w = std::sqrt(total_w / filt_e);
            }
            float g = static_cast<float>(gain_w);
            float* dst = out_rir + static_cast<size_t>(ch) * n_samp;
            for (int i = 0; i < n_samp; ++i) dst[i] += band_sig[i] * g;
        }
    }
}

} // namespace

extern "C" int32_t wr_room_scene_create(
    const float* verts, int32_t n_verts,
    const int32_t* tris, int32_t n_tris,
    const int32_t* tri_mat_id,
    const float* mat_abs_8band,
    const float* mat_scat_8band,
    int32_t n_mats,
    float min_edge_len,
    float max_dihedral_cos
) {
    (void)n_verts;
    if (n_tris <= 0 || n_mats <= 0) return -1;
    auto sc = std::make_unique<RoomScene>();
    sc->bvh.tris.resize(n_tris);
    sc->bvh.idx.resize(n_tris);
    for (int32_t i = 0; i < n_tris; ++i) {
        sc->bvh.idx[i] = i;
        int i0 = tris[3*i], i1 = tris[3*i+1], i2 = tris[3*i+2];
        Vec3 v0{verts[3*i0], verts[3*i0+1], verts[3*i0+2]};
        Vec3 v1{verts[3*i1], verts[3*i1+1], verts[3*i1+2]};
        Vec3 v2{verts[3*i2], verts[3*i2+1], verts[3*i2+2]};
        Vec3 e1 = sub3(v1, v0), e2 = sub3(v2, v0);
        Vec3 c = cross3(e1, e2);
        float cl = std::max(norm3(c), 1e-12f);
        sc->bvh.tris[i] = {
            v0, e1, e2, mul3(c, 1.0f / cl),
            {std::min({v0.x,v1.x,v2.x}), std::min({v0.y,v1.y,v2.y}), std::min({v0.z,v1.z,v2.z})},
            {std::max({v0.x,v1.x,v2.x}), std::max({v0.y,v1.y,v2.y}), std::max({v0.z,v1.z,v2.z})},
            mul3(add3(v0, add3(v1, v2)), 1.0f / 3.0f)
        };
    }
    sc->bvh.nodes.reserve(n_tris * 2);
    sc->bvh.nodes.push_back({{}, {}, 0, n_tris});
    sc->bvh.update_bounds(0);
    subdivide_sah(sc->bvh, 0);
    sc->bvh.nodes8.clear();
    if (!sc->bvh.nodes.empty()) sc->bvh.collapse_to_bvh8(0);

    sc->tri_mat_id.assign(tri_mat_id, tri_mat_id + n_tris);
    sc->n_mats = n_mats;
    sc->mat_abs_8.assign(mat_abs_8band, mat_abs_8band + static_cast<size_t>(n_mats) * 8);
    sc->mat_scat_8.assign(mat_scat_8band, mat_scat_8band + static_cast<size_t>(n_mats) * 8);

    // Pre-extract sharp convex architectural edges (winding-independent via opposite vertices)
    struct EdgeTri { int32_t t0, t1, v0, v1, c0, c1; };
    std::unordered_map<EdgeKey2, EdgeTri, EdgeHash2> edges;
    for (int t = 0; t < n_tris; ++t) {
        for (int e = 0; e < 3; ++e) {
            int32_t a = tris[3*t + e], b = tris[3*t + (e+1)%3], opp = tris[3*t + (e+2)%3];
            int32_t sa = std::min(a, b), sb = std::max(a, b);
            EdgeKey2 key{sa, sb};
            auto it = edges.find(key);
            if (it == edges.end()) edges.emplace(key, EdgeTri{t, -1, sa, sb, opp, -1});
            else if (it->second.t1 < 0) {
                it->second.t1 = t;
                it->second.c1 = opp;
            }
        }
    }
    const float eff_min_len = std::max(0.25f, min_edge_len);
    for (const auto& kv : edges) {
        const EdgeTri& et = kv.second;
        if (et.t1 < 0 || et.c0 < 0 || et.c1 < 0) continue;
        Vec3 A{verts[3*et.v0], verts[3*et.v0+1], verts[3*et.v0+2]};
        Vec3 B{verts[3*et.v1], verts[3*et.v1+1], verts[3*et.v1+2]};
        Vec3 C0{verts[3*et.c0], verts[3*et.c0+1], verts[3*et.c0+2]};
        Vec3 C1{verts[3*et.c1], verts[3*et.c1+1], verts[3*et.c1+2]};
        Vec3 ab = sub3(B, A);
        float ab_len = norm3(ab);
        if (ab_len < eff_min_len) continue;
        Vec3 e_hat = mul3(ab, 1.0f / ab_len);
        Vec3 p0 = sub3(C0, A);
        p0 = sub3(p0, mul3(e_hat, dot3(p0, e_hat)));
        Vec3 p1 = sub3(C1, A);
        p1 = sub3(p1, mul3(e_hat, dot3(p1, e_hat)));
        float l0 = norm3(p0), l1 = norm3(p1);
        if (l0 < 1e-5f || l1 < 1e-5f) continue;
        Vec3 u0 = mul3(p0, 1.0f / l0);
        Vec3 u1 = mul3(p1, 1.0f / l1);
        float dp_u = std::max(-1.0f, std::min(1.0f, dot3(u0, u1)));
        // Skip nearly flat coplanar edges (u0 ~ -u1) or folded zero-angle edges
        if (dp_u < -0.95f || dp_u > max_dihedral_cos) continue;
        float alpha_small = std::acos(dp_u);
        float theta_w = 2.0f * 3.14159265f - alpha_small;
        float nu = 3.14159265f / theta_w;
        Vec3 t_ref = u0;
        Vec3 b_ref = cross3(e_hat, t_ref);
        float bl = norm3(b_ref);
        if (bl < 1e-6f) continue;
        b_ref = mul3(b_ref, 1.0f / bl);
        // Orient b_ref into the reflex exterior sector [0, theta_w] so u1 lands at theta_w (dot(b_ref, u1) < 0)
        if (dot3(b_ref, u1) > 0.0f) b_ref = mul3(b_ref, -1.0f);
        sc->sharp_edges.push_back({A, B, e_hat, t_ref, b_ref, ab_len, theta_w, nu});
    }
    if (sc->sharp_edges.size() > 512) {
        std::sort(sc->sharp_edges.begin(), sc->sharp_edges.end(), [](const SharpEdge& a, const SharpEdge& b) {
            return a.ab_len > b.ab_len;
        });
        sc->sharp_edges.resize(512);
    }

    int32_t sid;
    {
        std::lock_guard<std::mutex> lk(g_scene_mtx);
        sid = g_next_scene_id++;
    }

    // Prepare flat BVH2 + reordered triangles for GPU upload
    if (wr_cuda_available()) {
        int n_nodes = static_cast<int>(sc->bvh.nodes.size());
        std::vector<float> nodes_f(static_cast<size_t>(n_nodes) * 6);
        std::vector<int32_t> nodes_i(static_cast<size_t>(n_nodes) * 2);
        for (int i = 0; i < n_nodes; ++i) {
            const BvhNode& bn = sc->bvh.nodes[i];
            nodes_f[6*i+0] = bn.mn.x; nodes_f[6*i+1] = bn.mn.y; nodes_f[6*i+2] = bn.mn.z;
            nodes_f[6*i+3] = bn.mx.x; nodes_f[6*i+4] = bn.mx.y; nodes_f[6*i+5] = bn.mx.z;
            nodes_i[2*i+0] = bn.left_or_first;
            nodes_i[2*i+1] = bn.count;
        }
        std::vector<float> tri_f(static_cast<size_t>(n_tris) * 12);
        std::vector<int32_t> tri_m(n_tris);
        for (int i = 0; i < n_tris; ++i) {
            int orig = sc->bvh.idx[i];
            const Tri& t = sc->bvh.tris[orig];
            tri_f[12*i+0] = t.v0.x; tri_f[12*i+1] = t.v0.y; tri_f[12*i+2] = t.v0.z;
            tri_f[12*i+3] = t.e1.x; tri_f[12*i+4] = t.e1.y; tri_f[12*i+5] = t.e1.z;
            tri_f[12*i+6] = t.e2.x; tri_f[12*i+7] = t.e2.y; tri_f[12*i+8] = t.e2.z;
            tri_f[12*i+9] = t.nrm.x; tri_f[12*i+10] = t.nrm.y; tri_f[12*i+11] = t.nrm.z;
            tri_m[i] = sc->tri_mat_id[orig];
        }
        if (wr_cuda_room_scene_upload(
                sid, n_nodes, nodes_f.data(), nodes_i.data(),
                n_tris, tri_f.data(), tri_m.data(),
                n_mats, sc->mat_abs_8.data(), sc->mat_scat_8.data()
            ) == 0) {
            sc->gpu_uploaded = true;
            if (!sc->sharp_edges.empty()) {
                int n_ed = static_cast<int>(sc->sharp_edges.size());
                std::vector<float> ef(static_cast<size_t>(n_ed) * 16);
                for (int i = 0; i < n_ed; ++i) {
                    const SharpEdge& ed = sc->sharp_edges[i];
                    ef[16*i+0] = ed.A.x; ef[16*i+1] = ed.A.y; ef[16*i+2] = ed.A.z; ef[16*i+3] = ed.ab_len;
                    ef[16*i+4] = ed.e_hat.x; ef[16*i+5] = ed.e_hat.y; ef[16*i+6] = ed.e_hat.z; ef[16*i+7] = ed.theta_w;
                    ef[16*i+8] = ed.t_ref.x; ef[16*i+9] = ed.t_ref.y; ef[16*i+10] = ed.t_ref.z; ef[16*i+11] = ed.nu;
                    ef[16*i+12] = ed.b_ref.x; ef[16*i+13] = ed.b_ref.y; ef[16*i+14] = ed.b_ref.z; ef[16*i+15] = 0.0f;
                }
                wr_cuda_room_scene_upload_edges(sid, n_ed, ef.data());
            }
        }
    }

    std::lock_guard<std::mutex> lk(g_scene_mtx);
    g_scenes.emplace(sid, std::move(sc));
    return sid;
}

extern "C" int32_t wr_room_scene_destroy(int32_t scene_id) {
    bool was_gpu = false;
    {
        std::lock_guard<std::mutex> lk(g_scene_mtx);
        auto it = g_scenes.find(scene_id);
        if (it == g_scenes.end()) return -1;
        was_gpu = it->second->gpu_uploaded;
        g_scenes.erase(it);
    }
    if (was_gpu) wr_cuda_room_scene_free(scene_id);
    return 0;
}

extern "C" double wr_room_raytrace_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius,
    int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t output_mode,
    int32_t use_gpu,
    int32_t threads,
    float* out_buf
) {
    RoomScene* sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_scene_mtx);
        auto it = g_scenes.find(scene_id);
        if (it == g_scenes.end()) return -1.0;
        sc = it->second.get();
    }
    if (n_pairs <= 0 || fs <= 0 || duration_s <= 0.0f) return -1.0;
    ambisonics_order = std::min(3, std::max(0, ambisonics_order));
    const int n_ch = (ambisonics_order + 1) * (ambisonics_order + 1);
    const int n_bins = std::max(1, static_cast<int>(std::ceil(duration_s * 1000.0f)));
    const int n_samp = std::max(1, static_cast<int>(duration_s * fs));

    if (use_gpu) {
        if (!sc->gpu_uploaded) return -1.0;
        return wr_cuda_room_raytrace_batch_v2(
            scene_id, srcs, recs, n_pairs, fs, duration_s,
            n_rays, max_bounces, rec_radius, ambisonics_order,
            enable_diffraction, output_mode, out_buf
        );
    }

    if (threads < 1) threads = 1;
    const float c = 343.0f;
    const float rec_r2 = rec_radius * rec_radius;
    const float inv_norm = 1.0f / (4.0f * 3.14159265f * 3.14159265f * rec_r2 * static_cast<float>(n_rays));
    const float max_dist = duration_s * c;

    auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int p_i = 0; p_i < n_pairs; ++p_i) {
        Vec3 src_v{srcs[3*p_i], srcs[3*p_i+1], srcs[3*p_i+2]};
        Vec3 rec_v{recs[3*p_i], recs[3*p_i+1], recs[3*p_i+2]};
        std::vector<float> etc(static_cast<size_t>(n_ch) * 8 * n_bins, 0.0f);
        float w_buf[16];

        // 1. Direct LOS check
        Vec3 dvec = sub3(src_v, rec_v);
        float d_dir = norm3(dvec);
        bool has_los = false;
        if (d_dir > 1e-4f && d_dir < max_dist) {
            Vec3 to_src = mul3(dvec, 1.0f / d_dir);
            Vec3 to_rec = mul3(to_src, -1.0f);
            float t_hit = 0.0f; Vec3 nn{}; int32_t htri = -1;
            if (!bvh_intersect_tri(sc->bvh, src_v, to_rec, d_dir - 2e-3f, t_hit, nn, htri)) {
                has_los = true;
                int bin = std::min(n_bins - 1, static_cast<int>((d_dir / c) * 1000.0f));
                sn3d_weights(to_src.x, to_src.y, to_src.z, ambisonics_order, w_buf);
                float inv_16pi2d2 = 1.0f / (16.0f * 3.14159265f * 3.14159265f * d_dir * d_dir);
                for (int b = 0; b < 8; ++b) {
                    float att_e = std::pow(10.0f, -ISO_AIR_ATTEN_DB_M[b] * d_dir * 0.1f);
                    float e_dir = inv_16pi2d2 * att_e;
                    if (output_mode == 1) {
                        for (int ch = 0; ch < n_ch; ++ch) {
                            float w_use = (ch == 0) ? 1.0f : w_buf[ch];
                            etc[(static_cast<size_t>(ch) * 8 + b) * n_bins + bin] += e_dir * w_use;
                        }
                    }
                }
            }
        }

        // 2. Stochastic rays
        uint64_t rng = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(p_i + 1) * 0xbf58476d1ce4e5b9ull);
        for (int r_i = 0; r_i < n_rays; ++r_i) {
            float z = 1.0f - 2.0f * ((static_cast<float>(r_i) + xorshift_f32(rng)) / static_cast<float>(n_rays));
            float phi = 2.39996323f * static_cast<float>(r_i) + 6.2831853f * xorshift_f32(rng);
            float rxy = std::sqrt(std::max(0.0f, 1.0f - z * z));
            Vec3 dir{rxy * std::cos(phi), rxy * std::sin(phi), z};
            Vec3 pos = src_v;
            float energy[8] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
            float dist_acc = 0.0f;

            for (int bounce = 0; bounce < max_bounces && dist_acc < max_dist; ++bounce) {
                float t_hit = 0.0f; Vec3 nrm{}; int32_t htri = -1;
                if (!bvh_intersect_tri(sc->bvh, pos, dir, 1e20f, t_hit, nrm, htri)) break;

                if (bounce > 0) {
                    Vec3 to_rec = sub3(rec_v, pos);
                    float proj = dot3(to_rec, dir);
                    if (proj > 0.0f && proj < t_hit) {
                        float d2 = dot3(to_rec, to_rec) - proj * proj;
                        if (d2 < rec_r2) {
                            float tot_d = dist_acc + proj;
                            int bin = static_cast<int>((tot_d / c) * 1000.0f);
                            if (bin >= 0 && bin < n_bins) {
                                sn3d_weights(-dir.x, -dir.y, -dir.z, ambisonics_order, w_buf);
                                for (int b = 0; b < 8; ++b) {
                                    float att_e = std::pow(10.0f, -ISO_AIR_ATTEN_DB_M[b] * tot_d * 0.1f);
                                    float contrib = energy[b] * inv_norm * att_e;
                                    for (int ch = 0; ch < n_ch; ++ch) {
                                        float w_use = (ch == 0) ? 1.0f : w_buf[ch];
                                        etc[(static_cast<size_t>(ch) * 8 + b) * n_bins + bin] += contrib * w_use;
                                    }
                                }
                            }
                        }
                    }
                }

                pos = add3(pos, mul3(dir, t_hit));
                dist_acc += t_hit;
                int32_t mid = sc->tri_mat_id[htri];
                const float* mabs = &sc->mat_abs_8[static_cast<size_t>(mid) * 8];
                float max_e = 0.0f;
                for (int b = 0; b < 8; ++b) {
                    energy[b] *= std::max(0.0f, 1.0f - mabs[b]);
                    max_e = std::max(max_e, energy[b]);
                }
                if (max_e < 1.25e-6f) break;
                if (bounce >= 6) {
                    float p_surv = std::min(0.95f, max_e * 160.0f);
                    if (xorshift_f32(rng) > p_surv) break;
                    float inv_p = 1.0f / p_surv;
                    for (int b = 0; b < 8; ++b) energy[b] *= inv_p;
                }

                float scat = sc->mat_scat_8[static_cast<size_t>(mid) * 8 + 3];
                if (xorshift_f32(rng) < scat) {
                    // Lambertian cosine-weighted hemisphere around nrm
                    float u1 = xorshift_f32(rng);
                    float u2 = 6.2831853f * xorshift_f32(rng);
                    float r_s = std::sqrt(u1);
                    float z_l = std::sqrt(std::max(0.0f, 1.0f - u1));
                    Vec3 up = (std::fabs(nrm.z) < 0.9f) ? Vec3{0,0,1} : Vec3{1,0,0};
                    Vec3 tan_u = cross3(up, nrm);
                    tan_u = mul3(tan_u, 1.0f / std::max(norm3(tan_u), 1e-8f));
                    Vec3 bitan = cross3(nrm, tan_u);
                    dir = add3(add3(mul3(tan_u, r_s * std::cos(u2)), mul3(bitan, r_s * std::sin(u2))), mul3(nrm, z_l));
                } else {
                    float dn = dot3(dir, nrm);
                    dir = sub3(dir, mul3(nrm, 2.0f * dn));
                }
            }
        }

        // 3. Output
        if (output_mode == 1) {
            float* dst = out_buf + static_cast<size_t>(p_i) * n_ch * 8 * n_bins;
            std::copy(etc.begin(), etc.end(), dst);
        } else {
            float* dst = out_buf + static_cast<size_t>(p_i) * n_ch * n_samp;
            std::fill(dst, dst + static_cast<size_t>(n_ch) * n_samp, 0.0f);
            synthesize_8band_etc_to_rir(etc.data(), n_ch, n_bins, n_samp, fs, rng, dst);

            if (has_los) {
                int idx = static_cast<int>((d_dir / c) * fs);
                if (idx >= 0 && idx < n_samp) {
                    Vec3 to_src = mul3(dvec, 1.0f / d_dir);
                    sn3d_weights(to_src.x, to_src.y, to_src.z, ambisonics_order, w_buf);
                    float amp = 1.0f / (4.0f * 3.14159265f * d_dir);
                    for (int ch = 0; ch < n_ch; ++ch) {
                        dst[static_cast<size_t>(ch) * n_samp + idx] += amp * w_buf[ch];
                    }
                }
            }

            if (enable_diffraction) {
                static constexpr float GL_X[8] = {
                    -0.96028986f, -0.79666648f, -0.52553241f, -0.18343464f,
                     0.18343464f,  0.52553241f,  0.79666648f,  0.96028986f
                };
                static constexpr float GL_W[8] = {
                    0.10122854f, 0.22238103f, 0.31370665f, 0.36268378f,
                    0.36268378f, 0.31370665f, 0.22238103f, 0.10122854f
                };
                for (const SharpEdge& ed : sc->sharp_edges) {
                    Vec3 sa = sub3(src_v, ed.A), ra = sub3(rec_v, ed.A);
                    float zs = dot3(sa, ed.e_hat), zr = dot3(ra, ed.e_hat);
                    Vec3 sp_v = sub3(sa, mul3(ed.e_hat, zs));
                    Vec3 rp_v = sub3(ra, mul3(ed.e_hat, zr));
                    float rs = norm3(sp_v), rr = norm3(rp_v);
                    if (rs < 1e-4f || rr < 1e-4f) continue;
                    float th_s = std::atan2(dot3(sp_v, ed.b_ref), dot3(sp_v, ed.t_ref));
                    float th_r = std::atan2(dot3(rp_v, ed.b_ref), dot3(rp_v, ed.t_ref));
                    if (th_s < 0.0f) th_s += 2.0f * 3.14159265f;
                    if (th_r < 0.0f) th_r += 2.0f * 3.14159265f;
                    // Strictly gate to exterior reflex sector (0, theta_w); suppresses concave room box corners
                    if (th_s <= 1e-3f || th_s >= ed.theta_w - 1e-3f || th_r <= 1e-3f || th_r >= ed.theta_w - 1e-3f) continue;
                    const float half_L = 0.5f * ed.ab_len;
                    const float phases[4] = {
                        3.14159265f + th_s + th_r,
                        3.14159265f + th_s - th_r,
                        3.14159265f - th_s + th_r,
                        3.14159265f - th_s - th_r
                    };
                    for (int q = 0; q < 8; ++q) {
                        float z = half_L * (1.0f + GL_X[q]);
                        Vec3 M = add3(ed.A, mul3(ed.e_hat, z));
                        Vec3 sm = sub3(M, src_v), mr = sub3(rec_v, M);
                        float d_s = norm3(sm), d_r = norm3(mr);
                        if (d_s < 1e-4f || d_r < 1e-4f || (d_s + d_r) >= max_dist) continue;
                        float th1 = 0.0f, th2 = 0.0f; Vec3 nn{}; int32_t ht = -1;
                        if (bvh_intersect_tri(sc->bvh, src_v, mul3(sm, 1.0f / d_s), d_s - 2e-3f, th1, nn, ht)) continue;
                        if (bvh_intersect_tri(sc->bvh, M, mul3(mr, 1.0f / d_r), d_r - 2e-3f, th2, nn, ht)) continue;
                        float cosh_eta = (d_s * d_r + (z - zs) * (z - zr)) / (rs * rr);
                        float eta = std::acosh(std::max(1.0f + 1e-6f, cosh_eta));
                        float cosh_nu_eta = std::cosh(ed.nu * eta);
                        float beta = 0.0f;
                        for (int p_i2 = 0; p_i2 < 4; ++p_i2) {
                            float phi = ed.nu * phases[p_i2];
                            float denom = cosh_nu_eta - std::cos(phi);
                            if (std::fabs(denom) > 1e-3f) beta += std::sin(phi) / denom;
                        }
                        float btm_amp = -(ed.nu / (4.0f * 3.14159265f)) * (beta / (d_s * d_r)) * (GL_W[q] * half_L);
                        float max_btm = 0.5f / (4.0f * 3.14159265f * std::max(d_s + d_r, 0.1f));
                        btm_amp = std::max(-max_btm, std::min(max_btm, btm_amp));
                        int idx = static_cast<int>(((d_s + d_r) / c) * fs);
                        if (idx >= 0 && idx < n_samp) {
                            Vec3 arr_dir = mul3(sub3(M, rec_v), 1.0f / d_r);
                            sn3d_weights(arr_dir.x, arr_dir.y, arr_dir.z, ambisonics_order, w_buf);
                            for (int ch = 0; ch < n_ch; ++ch) {
                                dst[static_cast<size_t>(ch) * n_samp + idx] += btm_amp * w_buf[ch];
                            }
                        }
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

namespace {

void cpu_sos_zerophase_inplace(float* x, int n_samp, int n_sec, const double* sos) {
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

void snap_to_air_cpu(const uint8_t* solid_mask, int nx, int ny, int nz, int& x0, int& y0, int& z0) {
    size_t sy = static_cast<size_t>(nx);
    size_t sz = sy * static_cast<size_t>(ny);
    x0 = std::max(1, std::min(nx - 2, x0));
    y0 = std::max(1, std::min(ny - 2, y0));
    z0 = std::max(1, std::min(nz - 2, z0));
    if (!solid_mask || !solid_mask[static_cast<size_t>(z0) * sz + static_cast<size_t>(y0) * sy + x0]) return;
    for (int rad = 1; rad <= 8; ++rad) {
        for (int dz = -rad; dz <= rad; ++dz) {
            int z = z0 + dz;
            if (z < 1 || z >= nz - 1) continue;
            for (int dy = -rad; dy <= rad; ++dy) {
                int y = y0 + dy;
                if (y < 1 || y >= ny - 1) continue;
                for (int dx = -rad; dx <= rad; ++dx) {
                    int x = x0 + dx;
                    if (x < 1 || x >= nx - 1) continue;
                    if (!solid_mask[static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x]) {
                        x0 = x; y0 = y; z0 = z;
                        return;
                    }
                }
            }
        }
    }
}

struct IjkKey {
    int32_t x, y, z;
    bool operator==(const IjkKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct IjkKeyHash {
    size_t operator()(const IjkKey& k) const {
        size_t h = static_cast<size_t>(k.x) * 73856093u;
        h ^= static_cast<size_t>(k.y) * 19349663u;
        h ^= static_cast<size_t>(k.z) * 83492791u;
        return h;
    }
};

} // namespace

extern "C" double wr_room_hybrid_batch(
    int32_t scene_id,
    const float* srcs, const float* recs, int32_t n_pairs,
    int32_t fs, float duration_s,
    int32_t n_rays, int32_t max_bounces,
    float rec_radius, int32_t ambisonics_order,
    int32_t enable_diffraction,
    int32_t nx, int32_t ny, int32_t nz,
    float ox, float oy, float oz, float fdtd_dx,
    float robin_alpha,
    const uint8_t* solid_mask,
    int32_t n_sec_lp, const double* sos_lp,
    int32_t n_sec_hp, const double* sos_hp,
    int32_t use_gpu, int32_t threads,
    float* out_rirs,
    float* out_timing_4f,
    int32_t* out_meta_2i
) {
    RoomScene* sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_scene_mtx);
        auto it = g_scenes.find(scene_id);
        if (it == g_scenes.end()) return -1.0;
        sc = it->second.get();
    }
    if (!srcs || !recs || !solid_mask || !sos_lp || !sos_hp || !out_rirs) return -1.0;
    if (n_pairs <= 0 || fs <= 0 || duration_s <= 0.0f || nx < 3 || ny < 3 || nz < 3) return -1.0;
    if (n_sec_lp <= 0 || n_sec_lp > 8 || n_sec_hp <= 0 || n_sec_hp > 8) return -1.0;

    auto t_wall0 = std::chrono::steady_clock::now();
    ambisonics_order = std::min(3, std::max(0, ambisonics_order));
    const int n_ch = (ambisonics_order + 1) * (ambisonics_order + 1);
    const int n_ch_fdtd = std::min(n_ch, 4);
    const int n_samp = std::max(1, static_cast<int>(duration_s * fs));
    const float c_sound = 343.0f;
    const float fdtd_dt = 0.50f * fdtd_dx / c_sound;
    const int fdtd_steps = std::max(1, static_cast<int>(std::ceil(duration_s / fdtd_dt)));
    const int fdtd_src_t0 = 24;
    if (threads < 1) threads = 1;

    std::unordered_map<IjkKey, std::vector<int32_t>, IjkKeyHash> src_groups, rec_groups;
    auto to_mm = [](const float* p) -> IjkKey {
        return {
            static_cast<int32_t>(std::lround(p[0] * 1000.0f)),
            static_cast<int32_t>(std::lround(p[1] * 1000.0f)),
            static_cast<int32_t>(std::lround(p[2] * 1000.0f))
        };
    };
    for (int32_t i = 0; i < n_pairs; ++i) {
        src_groups[to_mm(srcs + 3 * i)].push_back(i);
        rec_groups[to_mm(recs + 3 * i)].push_back(i);
    }
    const bool use_recip = (ambisonics_order == 0) && (rec_groups.size() < src_groups.size());
    const auto& chosen = use_recip ? rec_groups : src_groups;

    const int32_t n_groups = static_cast<int32_t>(chosen.size());
    std::vector<int32_t> group_src_ijk(static_cast<size_t>(n_groups) * 3);
    std::vector<int32_t> group_offsets(static_cast<size_t>(n_groups) + 1, 0);
    std::vector<int32_t> group_pair_idx;
    std::vector<int32_t> group_rec_ijk;
    group_pair_idx.reserve(n_pairs);
    group_rec_ijk.reserve(static_cast<size_t>(n_pairs) * 3);

    auto pt_to_ijk = [&](const float* pt, int& ix, int& iy, int& iz) {
        ix = std::max(1, std::min(nx - 2, static_cast<int>(std::floor((pt[0] - ox) / fdtd_dx))));
        iy = std::max(1, std::min(ny - 2, static_cast<int>(std::floor((pt[1] - oy) / fdtd_dx))));
        iz = std::max(1, std::min(nz - 2, static_cast<int>(std::floor((pt[2] - oz) / fdtd_dx))));
        snap_to_air_cpu(solid_mask, nx, ny, nz, ix, iy, iz);
    };

    int32_t gi = 0;
    for (const auto& kv : chosen) {
        const auto& idxs = kv.second;
        int sx_i = 1, sy_i = 1, sz_i = 1;
        pt_to_ijk(use_recip ? (recs + 3 * idxs[0]) : (srcs + 3 * idxs[0]), sx_i, sy_i, sz_i);
        group_src_ijk[3 * gi + 0] = sx_i;
        group_src_ijk[3 * gi + 1] = sy_i;
        group_src_ijk[3 * gi + 2] = sz_i;
        group_offsets[gi] = static_cast<int32_t>(group_pair_idx.size());
        for (int32_t pid : idxs) {
            int rx_i = 1, ry_i = 1, rz_i = 1;
            pt_to_ijk(use_recip ? (srcs + 3 * pid) : (recs + 3 * pid), rx_i, ry_i, rz_i);
            group_pair_idx.push_back(pid);
            group_rec_ijk.push_back(rx_i);
            group_rec_ijk.push_back(ry_i);
            group_rec_ijk.push_back(rz_i);
        }
        gi++;
    }
    group_offsets[n_groups] = static_cast<int32_t>(group_pair_idx.size());

    if (out_meta_2i) {
        out_meta_2i[0] = n_groups;
        out_meta_2i[1] = use_recip ? 1 : 0;
    }

    float timing_4f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (use_gpu && sc->gpu_uploaded) {
        double gdt = wr_cuda_room_hybrid_batch(
            scene_id, srcs, recs, n_pairs, fs, duration_s,
            n_rays, max_bounces, rec_radius, ambisonics_order, enable_diffraction,
            nx, ny, nz, fdtd_dx, fdtd_dt, c_sound, fdtd_steps, fdtd_src_t0,
            robin_alpha, solid_mask,
            n_groups, group_src_ijk.data(), group_offsets.data(),
            group_pair_idx.data(), group_rec_ijk.data(),
            n_sec_lp, sos_lp, n_sec_hp, sos_hp,
            out_rirs, timing_4f
        );
        if (gdt >= 0.0) {
            if (out_timing_4f) std::copy(timing_4f, timing_4f + 4, out_timing_4f);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
        }
        return -1.0;
    }

    // CPU 64C path: raytrace + parallel multi-group Symmetric FVM FDTD + OpenMP zero-phase crossover
    auto tg0 = std::chrono::steady_clock::now();
    double grc = wr_room_raytrace_batch(
        scene_id, srcs, recs, n_pairs, fs, duration_s,
        n_rays, max_bounces, rec_radius, ambisonics_order,
        enable_diffraction, 0, 0, threads, out_rirs
    );
    auto tg1 = std::chrono::steady_clock::now();
    if (grc < 0.0) return -1.0;
    timing_4f[1] = static_cast<float>(std::chrono::duration<double>(tg1 - tg0).count());

    auto tf0 = std::chrono::steady_clock::now();
    std::vector<float> fdtd_raw(static_cast<size_t>(n_pairs) * n_ch_fdtd * fdtd_steps, 0.0f);
    int32_t fdtd_failed = 0;
    if (n_groups >= 4) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int32_t g = 0; g < n_groups; ++g) {
            if (__atomic_load_n(&fdtd_failed, __ATOMIC_RELAXED)) continue;
            int32_t o0 = group_offsets[g];
            int32_t o1 = group_offsets[g + 1];
            int32_t nr = o1 - o0;
            if (nr <= 0) continue;
            std::vector<float> buf(static_cast<size_t>(nr) * n_ch_fdtd * fdtd_steps, 0.0f);
            double frc = wr_fdtd_batch_recs(
                nx, ny, nz, fdtd_steps, fdtd_dx, fdtd_dt, c_sound,
                group_src_ijk[3 * g + 0], group_src_ijk[3 * g + 1], group_src_ijk[3 * g + 2],
                nr, group_rec_ijk.data() + static_cast<size_t>(o0) * 3,
                robin_alpha, solid_mask, ambisonics_order, 0, 1, buf.data()
            );
            if (frc < 0.0) {
                __atomic_store_n(&fdtd_failed, 1, __ATOMIC_RELAXED);
                continue;
            }
            for (int32_t k = 0; k < nr; ++k) {
                int32_t pid = group_pair_idx[o0 + k];
                std::memcpy(
                    fdtd_raw.data() + static_cast<size_t>(pid) * n_ch_fdtd * fdtd_steps,
                    buf.data() + static_cast<size_t>(k) * n_ch_fdtd * fdtd_steps,
                    static_cast<size_t>(n_ch_fdtd) * fdtd_steps * sizeof(float)
                );
            }
        }
    } else {
        for (int32_t g = 0; g < n_groups; ++g) {
            int32_t o0 = group_offsets[g];
            int32_t o1 = group_offsets[g + 1];
            int32_t nr = o1 - o0;
            if (nr <= 0) continue;
            std::vector<float> buf(static_cast<size_t>(nr) * n_ch_fdtd * fdtd_steps, 0.0f);
            double frc = wr_fdtd_batch_recs(
                nx, ny, nz, fdtd_steps, fdtd_dx, fdtd_dt, c_sound,
                group_src_ijk[3 * g + 0], group_src_ijk[3 * g + 1], group_src_ijk[3 * g + 2],
                nr, group_rec_ijk.data() + static_cast<size_t>(o0) * 3,
                robin_alpha, solid_mask, ambisonics_order, 0, threads, buf.data()
            );
            if (frc < 0.0) {
                fdtd_failed = 1;
                break;
            }
            for (int32_t k = 0; k < nr; ++k) {
                int32_t pid = group_pair_idx[o0 + k];
                std::memcpy(
                    fdtd_raw.data() + static_cast<size_t>(pid) * n_ch_fdtd * fdtd_steps,
                    buf.data() + static_cast<size_t>(k) * n_ch_fdtd * fdtd_steps,
                    static_cast<size_t>(n_ch_fdtd) * fdtd_steps * sizeof(float)
                );
            }
        }
    }
    if (fdtd_failed) return -1.0;
    auto tf1 = std::chrono::steady_clock::now();
    timing_4f[0] = static_cast<float>(std::chrono::duration<double>(tf1 - tf0).count());

    auto tm0 = std::chrono::steady_clock::now();
    const int fade_n = std::min(n_samp / 10, std::max(16, static_cast<int>(0.01f * fs)));
    const int fade_start = n_samp - fade_n;
    const int win_n = std::min(n_samp, std::max(64, static_cast<int>(0.25f * fs)));

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int32_t p = 0; p < n_pairs; ++p) {
        std::vector<float> p_lp(n_samp), g_lp(n_samp);
        const float* raw_p0 = fdtd_raw.data() + static_cast<size_t>(p) * n_ch_fdtd * fdtd_steps;
        for (int i = 0; i < n_samp; ++i) {
            float pos_f = (static_cast<float>(i) / static_cast<float>(fs)) / fdtd_dt + static_cast<float>(fdtd_src_t0);
            int idx0 = std::max(0, std::min(fdtd_steps - 1, static_cast<int>(std::floor(pos_f))));
            int idx1 = std::min(fdtd_steps - 1, idx0 + 1);
            float frac = std::max(0.0f, std::min(1.0f, pos_f - static_cast<float>(idx0)));
            float val = raw_p0[idx0] * (1.0f - frac) + raw_p0[idx1] * frac;
            if (i >= fade_start) {
                float ph = 3.14159265f * static_cast<float>(i - fade_start) / static_cast<float>(fade_n);
                val *= 0.5f * (1.0f + std::cos(ph));
            }
            p_lp[i] = val;
        }
        cpu_sos_zerophase_inplace(p_lp.data(), n_samp, n_sec_lp, sos_lp);

        float* rir_w = out_rirs + static_cast<size_t>(p) * n_ch * n_samp;
        std::memcpy(g_lp.data(), rir_w, static_cast<size_t>(n_samp) * sizeof(float));
        cpu_sos_zerophase_inplace(g_lp.data(), n_samp, n_sec_lp, sos_lp);

        double eg = 0.0, ep = 0.0;
        for (int i = 0; i < win_n; ++i) {
            eg += static_cast<double>(g_lp[i]) * static_cast<double>(g_lp[i]);
            ep += static_cast<double>(p_lp[i]) * static_cast<double>(p_lp[i]);
        }
        double rms_g = std::sqrt(eg / static_cast<double>(win_n));
        double rms_p = std::sqrt(ep / static_cast<double>(win_n));
        bool fdtd_ok = (rms_p > 1e-9);
        float scale = fdtd_ok ? static_cast<float>(rms_g / rms_p) : 0.0f;

        cpu_sos_zerophase_inplace(rir_w, n_samp, n_sec_hp, sos_hp);
        if (fdtd_ok) {
            for (int i = 0; i < n_samp; ++i) rir_w[i] += p_lp[i] * scale;
        } else {
            for (int i = 0; i < n_samp; ++i) rir_w[i] += g_lp[i];
        }

        if (fdtd_ok && n_ch_fdtd > 1) {
            for (int ch = 1; ch < n_ch_fdtd; ++ch) {
                const float* raw_pc = fdtd_raw.data() + (static_cast<size_t>(p) * n_ch_fdtd + ch) * fdtd_steps;
                for (int i = 0; i < n_samp; ++i) {
                    float pos_f = (static_cast<float>(i) / static_cast<float>(fs)) / fdtd_dt + static_cast<float>(fdtd_src_t0);
                    int idx0 = std::max(0, std::min(fdtd_steps - 1, static_cast<int>(std::floor(pos_f))));
                    int idx1 = std::min(fdtd_steps - 1, idx0 + 1);
                    float frac = std::max(0.0f, std::min(1.0f, pos_f - static_cast<float>(idx0)));
                    float val = raw_pc[idx0] * (1.0f - frac) + raw_pc[idx1] * frac;
                    if (i >= fade_start) {
                        float ph = 3.14159265f * static_cast<float>(i - fade_start) / static_cast<float>(fade_n);
                        val *= 0.5f * (1.0f + std::cos(ph));
                    }
                    p_lp[i] = val;
                }
                cpu_sos_zerophase_inplace(p_lp.data(), n_samp, n_sec_lp, sos_lp);
                float* rir_c = out_rirs + (static_cast<size_t>(p) * n_ch + ch) * n_samp;
                cpu_sos_zerophase_inplace(rir_c, n_samp, n_sec_hp, sos_hp);
                for (int i = 0; i < n_samp; ++i) rir_c[i] += p_lp[i] * scale;
            }
        }
    }
    auto tm1 = std::chrono::steady_clock::now();
    timing_4f[2] = static_cast<float>(std::chrono::duration<double>(tm1 - tm0).count());
    timing_4f[3] = 0.0f;

    if (out_timing_4f) std::copy(timing_4f, timing_4f + 4, out_timing_4f);
    return std::chrono::duration<double>(tm1 - t_wall0).count();
}
