#include "waverattle_api.h"

#include "omp_compat.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

struct Vec3 {
    float x, y, z;
};

inline Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 mul3(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float norm3(Vec3 a) { return std::sqrt(dot3(a, a)); }

// Exact solid angle subtended by triangle (a, b, c) at query point p (Van Oosterom & Strackee 1983)
inline float tri_solid_angle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 pa = sub3(a, p), pb = sub3(b, p), pc = sub3(c, p);
    float la = norm3(pa), lb = norm3(pb), lc = norm3(pc);
    if (la < 1e-8f || lb < 1e-8f || lc < 1e-8f) return 0.0f;
    float det = dot3(pa, cross3(pb, pc));
    float div = la * lb * lc + dot3(pa, pb) * lc + dot3(pb, pc) * la + dot3(pc, pa) * lb;
    return 2.0f * std::atan2(det, div);
}

// Closest point on triangle (a, b, c) to point p
inline Vec3 closest_point_on_tri(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
    float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    Vec3 bp = sub3(p, b);
    float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        return add3(a, mul3(ab, v));
    }
    Vec3 cp = sub3(p, c);
    float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        return add3(a, mul3(ac, w));
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, mul3(sub3(c, b), w));
    }
    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom, w = vc * denom;
    return add3(a, add3(mul3(ab, v), mul3(ac, w)));
}

inline float winding_number(Vec3 p, const float* verts, const int32_t* tris, int n_tris) {
    float sum = 0.0f;
    for (int t = 0; t < n_tris; ++t) {
        int i0 = tris[3 * t], i1 = tris[3 * t + 1], i2 = tris[3 * t + 2];
        Vec3 a{verts[3 * i0], verts[3 * i0 + 1], verts[3 * i0 + 2]};
        Vec3 b{verts[3 * i1], verts[3 * i1 + 1], verts[3 * i1 + 2]};
        Vec3 c{verts[3 * i2], verts[3 * i2 + 1], verts[3 * i2 + 2]};
        sum += tri_solid_angle(p, a, b, c);
    }
    return sum / (4.0f * 3.14159265358979323846f);
}

inline Vec3 closest_point_on_mesh(Vec3 p, const float* verts, const int32_t* tris, int n_tris, float& out_dist2) {
    Vec3 best = p;
    out_dist2 = 1e30f;
    for (int t = 0; t < n_tris; ++t) {
        int i0 = tris[3 * t], i1 = tris[3 * t + 1], i2 = tris[3 * t + 2];
        Vec3 a{verts[3 * i0], verts[3 * i0 + 1], verts[3 * i0 + 2]};
        Vec3 b{verts[3 * i1], verts[3 * i1 + 1], verts[3 * i1 + 2]};
        Vec3 c{verts[3 * i2], verts[3 * i2 + 1], verts[3 * i2 + 2]};
        Vec3 q = closest_point_on_tri(p, a, b, c);
        Vec3 d = sub3(q, p);
        float d2 = dot3(d, d);
        if (d2 < out_dist2) {
            out_dist2 = d2;
            best = q;
        }
    }
    return best;
}

inline float tet_signed_vol6(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    return dot3(sub3(b, a), cross3(sub3(c, a), sub3(d, a)));
}

struct FaceKey {
    int32_t a, b, c;
    bool operator==(const FaceKey& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct FaceHash {
    size_t operator()(const FaceKey& k) const {
        return (static_cast<size_t>(k.a) * 73856093u) ^ (static_cast<size_t>(k.b) * 19349663u) ^ (static_cast<size_t>(k.c) * 83492791u);
    }
};

} // namespace

extern "C" int32_t wr_voxelize_tris(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float ox, float oy, float oz, float dx,
    int32_t nx, int32_t ny, int32_t nz,
    uint8_t* out_solid,
    int32_t threads
) {
    if (n_verts <= 0 || n_tris <= 0 || nx <= 0 || ny <= 0 || nz <= 0) return -1;
    if (threads < 1) threads = 1;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = sy * static_cast<size_t>(ny);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int z = 0; z < nz; ++z) {
        float pz = oz + (z + 0.5f) * dx;
        for (int y = 0; y < ny; ++y) {
            float py = oy + (y + 0.5f) * dx;
            for (int x = 0; x < nx; ++x) {
                float px = ox + (x + 0.5f) * dx;
                float wn = winding_number({px, py, pz}, tri_verts, tri_idx, n_tris);
                // 1 = solid (outside interior fluid), 0 = inside fluid cavity
                out_solid[static_cast<size_t>(z) * sz + y * sy + x] = (std::fabs(wn) > 0.5f) ? 0 : 1;
            }
        }
    }
    return 0;
}

extern "C" int32_t wr_generate_tet_mesh_from_tris(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float h_target,
    float* out_nodes, int32_t max_nodes, int32_t* out_n_nodes,
    int32_t* out_tets, int32_t max_tets, int32_t* out_n_tets,
    int32_t* out_bfaces, int32_t max_bfaces, int32_t* out_n_bfaces,
    int32_t threads
) {
    if (n_verts <= 0 || n_tris <= 0 || h_target <= 0.0f) return -1;
    if (threads < 1) threads = 1;

    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
    for (int i = 0; i < n_verts; ++i) {
        float x = tri_verts[3 * i], y = tri_verts[3 * i + 1], z = tri_verts[3 * i + 2];
        mn.x = std::min(mn.x, x); mn.y = std::min(mn.y, y); mn.z = std::min(mn.z, z);
        mx.x = std::max(mx.x, x); mx.y = std::max(mx.y, y); mx.z = std::max(mx.z, z);
    }

    int nx = std::max(2, static_cast<int>(std::ceil((mx.x - mn.x) / h_target)) + 1);
    int ny = std::max(2, static_cast<int>(std::ceil((mx.y - mn.y) / h_target)) + 1);
    int nz = std::max(2, static_cast<int>(std::ceil((mx.z - mn.z) / h_target)) + 1);
    float hx = (mx.x - mn.x) / static_cast<float>(nx - 1);
    float hy = (mx.y - mn.y) / static_cast<float>(ny - 1);
    float hz = (mx.z - mn.z) / static_cast<float>(nz - 1);
    float h_snap = 0.45f * std::min({hx, hy, hz});

    size_t n_grid = static_cast<size_t>(nx) * ny * nz;
    std::vector<Vec3> gpts(n_grid);
    std::vector<uint8_t> inside(n_grid, 0);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int k = 0; k < nz; ++k) {
        float z = mn.z + k * hz;
        for (int j = 0; j < ny; ++j) {
            float y = mn.y + j * hy;
            for (int i = 0; i < nx; ++i) {
                float x = mn.x + i * hx;
                size_t id = (static_cast<size_t>(k) * ny + j) * nx + i;
                Vec3 p{x, y, z};
                gpts[id] = p;
                float d2 = 0.0f;
                Vec3 q = closest_point_on_mesh(p, tri_verts, tri_idx, n_tris, d2);
                float wn = winding_number(p, tri_verts, tri_idx, n_tris);
                bool is_in = (std::fabs(wn) > 0.5f) || (d2 < 1e-6f * h_snap * h_snap);
                inside[id] = is_in ? 1 : 0;
                if (is_in && d2 < h_snap * h_snap) {
                    // Snap near-boundary interior points cleanly onto the surface
                    // only if not on an axis-aligned exact box corner already
                    gpts[id] = q;
                }
            }
        }
    }

    // Compact active nodes
    std::vector<int32_t> node_map(n_grid, -1);
    int32_t n_nodes = 0;
    for (size_t id = 0; id < n_grid; ++id) {
        if (inside[id]) {
            if (n_nodes >= max_nodes) return -2;
            node_map[id] = n_nodes;
            out_nodes[3 * n_nodes + 0] = gpts[id].x;
            out_nodes[3 * n_nodes + 1] = gpts[id].y;
            out_nodes[3 * n_nodes + 2] = gpts[id].z;
            n_nodes++;
        }
    }

    // Decompose every active hex cell into 6 Kuhn tetrahedra with positive volume
    static const int kuhn[6][4] = {
        {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
        {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}
    };
    int32_t n_tets = 0;
    for (int k = 0; k < nz - 1; ++k) {
        for (int j = 0; j < ny - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                int32_t c[8];
                c[0] = node_map[(static_cast<size_t>(k) * ny + j) * nx + i];
                c[1] = node_map[(static_cast<size_t>(k) * ny + j) * nx + (i + 1)];
                c[2] = node_map[(static_cast<size_t>(k) * ny + (j + 1)) * nx + (i + 1)];
                c[3] = node_map[(static_cast<size_t>(k) * ny + (j + 1)) * nx + i];
                c[4] = node_map[(static_cast<size_t>(k + 1) * ny + j) * nx + i];
                c[5] = node_map[(static_cast<size_t>(k + 1) * ny + j) * nx + (i + 1)];
                c[6] = node_map[(static_cast<size_t>(k + 1) * ny + (j + 1)) * nx + (i + 1)];
                c[7] = node_map[(static_cast<size_t>(k + 1) * ny + (j + 1)) * nx + i];

                bool all_in = true;
                for (int v = 0; v < 8; ++v) if (c[v] < 0) { all_in = false; break; }
                if (!all_in) continue;

                for (int t = 0; t < 6; ++t) {
                    int32_t n0 = c[kuhn[t][0]], n1 = c[kuhn[t][1]], n2 = c[kuhn[t][2]], n3 = c[kuhn[t][3]];
                    Vec3 p0{out_nodes[3 * n0], out_nodes[3 * n0 + 1], out_nodes[3 * n0 + 2]};
                    Vec3 p1{out_nodes[3 * n1], out_nodes[3 * n1 + 1], out_nodes[3 * n1 + 2]};
                    Vec3 p2{out_nodes[3 * n2], out_nodes[3 * n2 + 1], out_nodes[3 * n2 + 2]};
                    Vec3 p3{out_nodes[3 * n3], out_nodes[3 * n3 + 1], out_nodes[3 * n3 + 2]};
                    float vol6 = tet_signed_vol6(p0, p1, p2, p3);
                    if (std::fabs(vol6) < 1e-12f) continue;
                    if (vol6 < 0.0f) std::swap(n1, n2);
                    if (n_tets >= max_tets) return -3;
                    out_tets[4 * n_tets + 0] = n0;
                    out_tets[4 * n_tets + 1] = n1;
                    out_tets[4 * n_tets + 2] = n2;
                    out_tets[4 * n_tets + 3] = n3;
                    n_tets++;
                }
            }
        }
    }

    // Extract boundary faces (count == 1) with outward normal
    struct FRec { int32_t orig[3]; int32_t opp; int cnt; };
    std::unordered_map<FaceKey, FRec, FaceHash> fmap;
    fmap.reserve(static_cast<size_t>(n_tets) * 2);
    static const int tf[4][4] = {{0,2,1,3}, {0,1,3,2}, {1,2,3,0}, {0,3,2,1}};
    for (int t = 0; t < n_tets; ++t) {
        const int32_t* tv = out_tets + 4 * t;
        for (int f = 0; f < 4; ++f) {
            int32_t u0 = tv[tf[f][0]], u1 = tv[tf[f][1]], u2 = tv[tf[f][2]], opp = tv[tf[f][3]];
            int32_t s[3] = {u0, u1, u2};
            std::sort(s, s + 3);
            FaceKey key{s[0], s[1], s[2]};
            auto it = fmap.find(key);
            if (it == fmap.end()) {
                fmap.emplace(key, FRec{{u0, u1, u2}, opp, 1});
            } else {
                it->second.cnt++;
            }
        }
    }

    int32_t n_bf = 0;
    std::vector<uint8_t> is_bnd_node(n_nodes, 0);
    for (const auto& kv : fmap) {
        if (kv.second.cnt != 1) continue;
        if (n_bf >= max_bfaces) return -4;
        int32_t u0 = kv.second.orig[0], u1 = kv.second.orig[1], u2 = kv.second.orig[2], opp = kv.second.opp;
        is_bnd_node[u0] = 1;
        is_bnd_node[u1] = 1;
        is_bnd_node[u2] = 1;
        Vec3 p0{out_nodes[3 * u0], out_nodes[3 * u0 + 1], out_nodes[3 * u0 + 2]};
        Vec3 p1{out_nodes[3 * u1], out_nodes[3 * u1 + 1], out_nodes[3 * u1 + 2]};
        Vec3 p2{out_nodes[3 * u2], out_nodes[3 * u2 + 1], out_nodes[3 * u2 + 2]};
        Vec3 po{out_nodes[3 * opp], out_nodes[3 * opp + 1], out_nodes[3 * opp + 2]};
        Vec3 nrm = cross3(sub3(p1, p0), sub3(p2, p0));
        if (dot3(nrm, sub3(p0, po)) < 0.0f) std::swap(u1, u2);
        out_bfaces[4 * n_bf + 0] = u0;
        out_bfaces[4 * n_bf + 1] = u1;
        out_bfaces[4 * n_bf + 2] = u2;
        out_bfaces[4 * n_bf + 3] = 0;
        n_bf++;
    }

    // Quality-guarded interior-node Laplacian smoothing (3 passes)
    std::vector<std::vector<int32_t>> node_tets(n_nodes);
    std::vector<std::vector<int32_t>> node_nbrs(n_nodes);
    for (int32_t t = 0; t < n_tets; ++t) {
        const int32_t* tv = out_tets + 4 * t;
        for (int a = 0; a < 4; ++a) {
            node_tets[tv[a]].push_back(t);
            for (int b = 0; b < 4; ++b) {
                if (a != b) node_nbrs[tv[a]].push_back(tv[b]);
            }
        }
    }
    for (int it = 0; it < 3; ++it) {
        for (int32_t v = 0; v < n_nodes; ++v) {
            if (is_bnd_node[v] || node_nbrs[v].empty()) continue;
            Vec3 avg{0.0f, 0.0f, 0.0f};
            for (int32_t nb : node_nbrs[v]) {
                avg.x += out_nodes[3 * nb + 0];
                avg.y += out_nodes[3 * nb + 1];
                avg.z += out_nodes[3 * nb + 2];
            }
            float inv = 1.0f / static_cast<float>(node_nbrs[v].size());
            Vec3 cand{
                0.5f * out_nodes[3 * v + 0] + 0.5f * avg.x * inv,
                0.5f * out_nodes[3 * v + 1] + 0.5f * avg.y * inv,
                0.5f * out_nodes[3 * v + 2] + 0.5f * avg.z * inv
            };
            Vec3 old{out_nodes[3 * v + 0], out_nodes[3 * v + 1], out_nodes[3 * v + 2]};
            bool ok = true;
            for (int32_t tid : node_tets[v]) {
                const int32_t* tv = out_tets + 4 * tid;
                Vec3 q[4];
                for (int a = 0; a < 4; ++a) {
                    int32_t id_a = tv[a];
                    q[a] = (id_a == v) ? cand : Vec3{out_nodes[3 * id_a], out_nodes[3 * id_a + 1], out_nodes[3 * id_a + 2]};
                }
                if (tet_signed_vol6(q[0], q[1], q[2], q[3]) <= 1e-12f) { ok = false; break; }
            }
            if (ok) {
                out_nodes[3 * v + 0] = cand.x;
                out_nodes[3 * v + 1] = cand.y;
                out_nodes[3 * v + 2] = cand.z;
            } else {
                out_nodes[3 * v + 0] = old.x;
                out_nodes[3 * v + 1] = old.y;
                out_nodes[3 * v + 2] = old.z;
            }
        }
    }

    *out_n_nodes = n_nodes;
    *out_n_tets = n_tets;
    *out_n_bfaces = n_bf;
    return 0;
}

extern "C" int32_t wr_voxelize_room_fast(
    const float* tri_verts, int32_t n_verts,
    const int32_t* tri_idx, int32_t n_tris,
    float ox, float oy, float oz, float dx,
    int32_t nx, int32_t ny, int32_t nz,
    const float* seed_xyz, int32_t n_seeds,
    uint8_t* out_solid
) {
    if (n_verts <= 0 || n_tris <= 0 || nx < 3 || ny < 3 || nz < 3 || !out_solid) return -1;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = sy * static_cast<size_t>(ny);
    const size_t total = sz * static_cast<size_t>(nz);

    std::vector<uint8_t> wall(total, 0);
    // Mark outer bounding box as wall so flood-fill never escapes open meshes
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            wall[static_cast<size_t>(y) * sy + x] = 1;
            wall[static_cast<size_t>(nz - 1) * sz + static_cast<size_t>(y) * sy + x] = 1;
        }
    }
    for (int z = 0; z < nz; ++z) {
        for (int x = 0; x < nx; ++x) {
            wall[static_cast<size_t>(z) * sz + x] = 1;
            wall[static_cast<size_t>(z) * sz + static_cast<size_t>(ny - 1) * sy + x] = 1;
        }
        for (int y = 0; y < ny; ++y) {
            wall[static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy] = 1;
            wall[static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + (nx - 1)] = 1;
        }
    }

    const float inv_dx = 1.0f / dx;
    const float r_thresh2 = (0.62f * dx) * (0.62f * dx);
    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t t = 0; t < n_tris; ++t) {
        int i0 = tri_idx[3 * t], i1 = tri_idx[3 * t + 1], i2 = tri_idx[3 * t + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= n_verts || i1 >= n_verts || i2 >= n_verts) continue;
        Vec3 a{tri_verts[3 * i0], tri_verts[3 * i0 + 1], tri_verts[3 * i0 + 2]};
        Vec3 b{tri_verts[3 * i1], tri_verts[3 * i1 + 1], tri_verts[3 * i1 + 2]};
        Vec3 c{tri_verts[3 * i2], tri_verts[3 * i2 + 1], tri_verts[3 * i2 + 2]};
        float mnx = std::min({a.x, b.x, c.x}), mxx = std::max({a.x, b.x, c.x});
        float mny = std::min({a.y, b.y, c.y}), mxy = std::max({a.y, b.y, c.y});
        float mnz = std::min({a.z, b.z, c.z}), mxz = std::max({a.z, b.z, c.z});
        int x0 = std::max(1, static_cast<int>(std::floor((mnx - ox) * inv_dx - 0.5f)));
        int x1 = std::min(nx - 2, static_cast<int>(std::ceil((mxx - ox) * inv_dx + 0.5f)));
        int y0 = std::max(1, static_cast<int>(std::floor((mny - oy) * inv_dx - 0.5f)));
        int y1 = std::min(ny - 2, static_cast<int>(std::ceil((mxy - oy) * inv_dx + 0.5f)));
        int z0 = std::max(1, static_cast<int>(std::floor((mnz - oz) * inv_dx - 0.5f)));
        int z1 = std::min(nz - 2, static_cast<int>(std::ceil((mxz - oz) * inv_dx + 0.5f)));
        if (x0 > x1 || y0 > y1 || z0 > z1) continue;

        Vec3 nrm = cross3(sub3(b, a), sub3(c, a));
        float nlen = norm3(nrm);
        if (nlen < 1e-10f) continue;
        nrm = mul3(nrm, 1.0f / nlen);
        float plane_thresh = 0.68f * dx;

        for (int z = z0; z <= z1; ++z) {
            float pz = oz + (z + 0.5f) * dx;
            size_t z_off = static_cast<size_t>(z) * sz;
            for (int y = y0; y <= y1; ++y) {
                float py = oy + (y + 0.5f) * dx;
                size_t yz_off = z_off + static_cast<size_t>(y) * sy;
                for (int x = x0; x <= x1; ++x) {
                    if (__atomic_load_n(&wall[yz_off + x], __ATOMIC_RELAXED)) continue;
                    float px = ox + (x + 0.5f) * dx;
                    Vec3 p{px, py, pz};
                    float dp = std::fabs(dot3(sub3(p, a), nrm));
                    if (dp > plane_thresh) continue;
                    Vec3 q = closest_point_on_tri(p, a, b, c);
                    Vec3 d = sub3(q, p);
                    if (dot3(d, d) <= r_thresh2) {
                        __atomic_store_n(&wall[yz_off + x], uint8_t{1}, __ATOMIC_RELAXED);
                    }
                }
            }
        }
    }

    // Initialize everything as solid (1), then BFS flood-fill reachable interior air (0)
    std::fill(out_solid, out_solid + total, uint8_t{1});
    std::vector<int32_t> q;
    q.reserve(total / 2);

    auto push_nearest_air = [&](int sx, int sy_i, int sz_i) {
        sx = std::max(1, std::min(nx - 2, sx));
        sy_i = std::max(1, std::min(ny - 2, sy_i));
        sz_i = std::max(1, std::min(nz - 2, sz_i));
        for (int rad = 0; rad <= 8; ++rad) {
            for (int dz = -rad; dz <= rad; ++dz) {
                int z = sz_i + dz;
                if (z < 1 || z >= nz - 1) continue;
                for (int dy = -rad; dy <= rad; ++dy) {
                    int y = sy_i + dy;
                    if (y < 1 || y >= ny - 1) continue;
                    for (int dx_i = -rad; dx_i <= rad; ++dx_i) {
                        int x = sx + dx_i;
                        if (x < 1 || x >= nx - 1) continue;
                        size_t id = static_cast<size_t>(z) * sz + static_cast<size_t>(y) * sy + x;
                        if (!wall[id] && out_solid[id]) {
                            out_solid[id] = 0;
                            q.push_back(static_cast<int32_t>(id));
                            return;
                        }
                    }
                }
            }
        }
    };

    if (seed_xyz && n_seeds > 0) {
        for (int32_t s = 0; s < n_seeds; ++s) {
            int sx = static_cast<int>(std::floor((seed_xyz[3 * s + 0] - ox) * inv_dx));
            int sy_i = static_cast<int>(std::floor((seed_xyz[3 * s + 1] - oy) * inv_dx));
            int sz_i = static_cast<int>(std::floor((seed_xyz[3 * s + 2] - oz) * inv_dx));
            push_nearest_air(sx, sy_i, sz_i);
        }
    } else {
        push_nearest_air(nx / 2, ny / 2, nz / 2);
    }

    size_t head = 0;
    const int64_t offs[6] = {-1, 1, -static_cast<int64_t>(sy), static_cast<int64_t>(sy), -static_cast<int64_t>(sz), static_cast<int64_t>(sz)};
    while (head < q.size()) {
        int64_t cur = q[head++];
        for (int d = 0; d < 6; ++d) {
            int64_t nb = cur + offs[d];
            if (nb >= 0 && nb < static_cast<int64_t>(total) && !wall[nb] && out_solid[nb]) {
                out_solid[nb] = 0;
                q.push_back(static_cast<int32_t>(nb));
            }
        }
    }
    return 0;
}
