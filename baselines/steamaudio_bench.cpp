#include "phonon.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static bool load_obj(
    const std::string& path,
    std::vector<IPLVector3>& out_verts,
    std::vector<IPLTriangle>& out_tris,
    std::vector<IPLint32>& out_mat_idx
) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "v") {
            float x, y, z;
            if (iss >> x >> y >> z) out_verts.push_back(IPLVector3{x, y, z});
        } else if (tag == "f") {
            std::vector<int> idx;
            std::string tok;
            while (iss >> tok) {
                size_t sl = tok.find('/');
                int vi = std::stoi(sl == std::string::npos ? tok : tok.substr(0, sl));
                idx.push_back(vi > 0 ? (vi - 1) : (static_cast<int>(out_verts.size()) + vi));
            }
            for (size_t k = 1; k + 1 < idx.size(); ++k) {
                out_tris.push_back(IPLTriangle{{idx[0], idx[k], idx[k + 1]}});
                out_mat_idx.push_back(0);
            }
        }
    }
    return !out_verts.empty() && !out_tris.empty();
}

static IPLCoordinateSpace3 make_listener_coord(const float p[3]) {
    // Standard right-handed ACN/SN3D frame aligned to world axes: +X front (ahead), +Y left (-right), +Z up
    IPLVector3 pos{p[0], p[1], p[2]};
    IPLVector3 right{0.0f, -1.0f, 0.0f};
    IPLVector3 up{0.0f, 0.0f, 1.0f};
    IPLVector3 ahead{1.0f, 0.0f, 0.0f};
    return IPLCoordinateSpace3{right, up, ahead, pos};
}

static IPLCoordinateSpace3 make_source_coord(const float p[3], const float rec[3]) {
    IPLVector3 pos{p[0], p[1], p[2]};
    IPLVector3 ah{rec[0] - p[0], rec[1] - p[1], rec[2] - p[2]};
    float al = std::sqrt(ah.x * ah.x + ah.y * ah.y + ah.z * ah.z);
    if (al > 1e-6f) { ah.x /= al; ah.y /= al; ah.z /= al; }
    else { ah = IPLVector3{1.0f, 0.0f, 0.0f}; }
    IPLVector3 up{0.0f, 0.0f, 1.0f};
    if (std::fabs(ah.z) > 0.95f) up = IPLVector3{0.0f, 1.0f, 0.0f};
    IPLVector3 right{
        ah.y * up.z - ah.z * up.y,
        ah.z * up.x - ah.x * up.z,
        ah.x * up.y - ah.y * up.x
    };
    float rl = std::sqrt(right.x * right.x + right.y * right.y + right.z * right.z);
    right.x /= rl; right.y /= rl; right.z /= rl;
    IPLVector3 true_up{
        right.y * ah.z - right.z * ah.y,
        right.z * ah.x - right.x * ah.z,
        right.x * ah.y - right.y * ah.x
    };
    return IPLCoordinateSpace3{right, true_up, ah, pos};
}

static void sn3d_weights(float ux, float uy, float uz, int order, float* out) {
    out[0] = 1.0f;
    if (order >= 1) {
        out[1] = uy;
        out[2] = uz;
        out[3] = ux;
    }
}

struct QuantKey {
    int32_t x, y, z;
    bool operator==(const QuantKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct QuantHash {
    size_t operator()(const QuantKey& k) const {
        return (static_cast<size_t>(k.x) * 73856093u) ^ (static_cast<size_t>(k.y) * 19349663u) ^ (static_cast<size_t>(k.z) * 83492791u);
    }
};

int main(int argc, char** argv) {
    if (argc < 11) {
        std::fprintf(
            stderr,
            "Usage: %s <mesh.obj> <pairs.bin> <out_rirs.bin> <fs> <dur_s> <n_rays> <bounces> <threads> <abs_low,mid,high> <scat> [order=0] [backend=embree|radeonrays|default]\n",
            argv[0]
        );
        return 1;
    }
    std::string obj_path = argv[1];
    std::string pairs_path = argv[2];
    std::string out_path = argv[3];
    int fs = std::atoi(argv[4]);
    float dur_s = std::atof(argv[5]);
    int n_rays = std::atoi(argv[6]);
    int bounces = std::atoi(argv[7]);
    int threads = std::atoi(argv[8]);
    float abs3[3] = {0.2f, 0.2f, 0.2f};
    std::sscanf(argv[9], "%f,%f,%f", &abs3[0], &abs3[1], &abs3[2]);
    float scat = std::atof(argv[10]);
    int ambi_order = (argc > 11) ? std::min(1, std::max(0, std::atoi(argv[11]))) : 0;
    std::string backend = (argc > 12) ? argv[12] : "embree";
    int n_ch = (ambi_order + 1) * (ambi_order + 1);

    std::vector<IPLVector3> verts;
    std::vector<IPLTriangle> tris;
    std::vector<IPLint32> mat_idx;
    if (!load_obj(obj_path, verts, tris, mat_idx)) {
        std::fprintf(stderr, "Failed to load OBJ: %s\n", obj_path.c_str());
        return 2;
    }

    std::ifstream pin(pairs_path, std::ios::binary);
    if (!pin) return 3;
    int32_t n_pairs = 0;
    pin.read(reinterpret_cast<char*>(&n_pairs), 4);
    std::vector<float> srcs(static_cast<size_t>(n_pairs) * 3), recs(static_cast<size_t>(n_pairs) * 3);
    pin.read(reinterpret_cast<char*>(srcs.data()), static_cast<size_t>(n_pairs) * 3 * sizeof(float));
    pin.read(reinterpret_cast<char*>(recs.data()), static_cast<size_t>(n_pairs) * 3 * sizeof(float));

    // Group pairs by listener position to batch sources inside iplSimulatorRunReflections/Direct
    std::unordered_map<QuantKey, std::vector<int>, QuantHash> groups;
    for (int i = 0; i < n_pairs; ++i) {
        QuantKey k{
            static_cast<int32_t>(std::lround(recs[3 * i + 0] * 100.0f)),
            static_cast<int32_t>(std::lround(recs[3 * i + 1] * 100.0f)),
            static_cast<int32_t>(std::lround(recs[3 * i + 2] * 100.0f))
        };
        groups[k].push_back(i);
    }

    auto t_build0 = std::chrono::steady_clock::now();

    IPLContextSettings ctx_cfg{};
    ctx_cfg.version = STEAMAUDIO_VERSION;
    IPLContext ctx = nullptr;
    if (iplContextCreate(&ctx_cfg, &ctx) != IPL_STATUS_SUCCESS) return 4;

    IPLEmbreeDevice embree = nullptr;
    IPLOpenCLDeviceList ocl_list = nullptr;
    IPLOpenCLDevice ocl_dev = nullptr;
    IPLRadeonRaysDevice rr_dev = nullptr;
    IPLSceneType scene_type = IPL_SCENETYPE_DEFAULT;
    std::string active_backend = "default";

    if (backend == "embree") {
        IPLEmbreeDeviceSettings e_cfg{};
        if (iplEmbreeDeviceCreate(ctx, &e_cfg, &embree) == IPL_STATUS_SUCCESS) {
            scene_type = IPL_SCENETYPE_EMBREE;
            active_backend = "embree";
        } else {
            std::fprintf(stderr, "Embree init failed\n");
            return 10;
        }
    } else if (backend == "radeonrays") {
        IPLOpenCLDeviceSettings o_cfg{};
        o_cfg.type = IPL_OPENCLDEVICETYPE_GPU;
        o_cfg.numCUsToReserve = 0;
        o_cfg.fractionCUsForIRUpdate = 0.0f;
        o_cfg.requiresTAN = IPL_FALSE;
        if (iplOpenCLDeviceListCreate(ctx, &o_cfg, &ocl_list) != IPL_STATUS_SUCCESS) {
            std::fprintf(stderr, "OpenCL device list failed\n");
            return 11;
        }
        if (iplOpenCLDeviceListGetNumDevices(ocl_list) <= 0) {
            std::fprintf(stderr, "No OpenCL GPU devices\n");
            return 12;
        }
        if (iplOpenCLDeviceCreate(ctx, ocl_list, 0, &ocl_dev) != IPL_STATUS_SUCCESS) {
            std::fprintf(stderr, "OpenCL device create failed\n");
            return 13;
        }
        IPLRadeonRaysDeviceSettings rr_cfg{};
        if (iplRadeonRaysDeviceCreate(ocl_dev, &rr_cfg, &rr_dev) != IPL_STATUS_SUCCESS) {
            std::fprintf(stderr, "RadeonRays device create failed\n");
            return 14;
        }
        scene_type = IPL_SCENETYPE_RADEONRAYS;
        active_backend = "radeonrays";
    }

    IPLSceneSettings sc_cfg{};
    sc_cfg.type = scene_type;
    sc_cfg.embreeDevice = embree;
    sc_cfg.radeonRaysDevice = rr_dev;
    IPLScene scene = nullptr;
    if (iplSceneCreate(ctx, &sc_cfg, &scene) != IPL_STATUS_SUCCESS) return 5;

    IPLMaterial mat{};
    mat.absorption[0] = abs3[0]; mat.absorption[1] = abs3[1]; mat.absorption[2] = abs3[2];
    mat.scattering = scat;
    mat.transmission[0] = 0.0f; mat.transmission[1] = 0.0f; mat.transmission[2] = 0.0f;

    IPLStaticMeshSettings sm_cfg{};
    sm_cfg.numVertices = static_cast<IPLint32>(verts.size());
    sm_cfg.numTriangles = static_cast<IPLint32>(tris.size());
    sm_cfg.numMaterials = 1;
    sm_cfg.vertices = verts.data();
    sm_cfg.triangles = tris.data();
    sm_cfg.materialIndices = mat_idx.data();
    sm_cfg.materials = &mat;

    IPLStaticMesh sm = nullptr;
    if (iplStaticMeshCreate(scene, &sm_cfg, &sm) != IPL_STATUS_SUCCESS) return 6;
    iplStaticMeshAdd(sm, scene);
    iplSceneCommit(scene);

    const int frame_size = 1024;
    const int max_batch_srcs = 64;
    IPLSimulationSettings sim_cfg{};
    sim_cfg.flags = static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
    sim_cfg.sceneType = scene_type;
    sim_cfg.reflectionType = IPL_REFLECTIONEFFECTTYPE_CONVOLUTION;
    sim_cfg.maxNumOcclusionSamples = 1;
    sim_cfg.maxNumRays = n_rays;
    sim_cfg.numDiffuseSamples = 32;
    sim_cfg.maxDuration = dur_s;
    sim_cfg.maxOrder = ambi_order;
    sim_cfg.maxNumSources = max_batch_srcs;
    sim_cfg.numThreads = threads;
    sim_cfg.rayBatchSize = 1;
    sim_cfg.samplingRate = fs;
    sim_cfg.frameSize = frame_size;
    sim_cfg.openCLDevice = ocl_dev;
    sim_cfg.radeonRaysDevice = rr_dev;

    IPLSimulator sim = nullptr;
    if (iplSimulatorCreate(ctx, &sim_cfg, &sim) != IPL_STATUS_SUCCESS) return 7;
    iplSimulatorSetScene(sim, scene);
    iplSimulatorCommit(sim);

    std::vector<IPLSource> src_pool(max_batch_srcs, nullptr);
    IPLSourceSettings src_cfg{};
    src_cfg.flags = static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
    for (int i = 0; i < max_batch_srcs; ++i) {
        if (iplSourceCreate(sim, &src_cfg, &src_pool[i]) != IPL_STATUS_SUCCESS) return 8;
        iplSourceAdd(src_pool[i], sim);
    }
    iplSimulatorCommit(sim);

    int ir_samples = static_cast<int>(std::round(dur_s * fs));
    IPLReflectionEffectSettings eff_cfg{};
    eff_cfg.type = IPL_REFLECTIONEFFECTTYPE_CONVOLUTION;
    eff_cfg.irSize = ir_samples;
    eff_cfg.numChannels = n_ch;
    IPLAudioSettings audio_cfg{fs, frame_size};
    IPLReflectionEffect eff = nullptr;
    iplReflectionEffectCreate(ctx, &audio_cfg, &eff_cfg, &eff);

    auto t_build1 = std::chrono::steady_clock::now();
    double build_s = std::chrono::duration<double>(t_build1 - t_build0).count();

    std::vector<float> impulse(frame_size, 0.0f);
    impulse[0] = 1.0f;
    std::vector<float> tail_in(frame_size, 0.0f);
    std::vector<std::vector<float>> out_ch(n_ch, std::vector<float>(frame_size, 0.0f));
    float* in_ptrs[1] = {impulse.data()};
    float* tail_ptrs[1] = {tail_in.data()};
    std::vector<float*> out_ptrs(n_ch);
    for (int ch = 0; ch < n_ch; ++ch) out_ptrs[ch] = out_ch[ch].data();
    IPLAudioBuffer in_audio{1, frame_size, in_ptrs};
    IPLAudioBuffer tail_audio{1, frame_size, tail_ptrs};
    IPLAudioBuffer out_audio{n_ch, frame_size, out_ptrs.data()};

    std::vector<float> all_rirs(static_cast<size_t>(n_pairs) * n_ch * ir_samples, 0.0f);

    auto t_sim0 = std::chrono::steady_clock::now();
    for (const auto& kv : groups) {
        const std::vector<int>& idxs = kv.second;
        for (size_t base = 0; base < idxs.size(); base += max_batch_srcs) {
            int cnt = static_cast<int>(std::min(static_cast<size_t>(max_batch_srcs), idxs.size() - base));
            const float* rp = &recs[3 * idxs[base]];

            IPLSimulationSharedInputs shared{};
            shared.listener = make_listener_coord(rp);
            shared.numRays = n_rays;
            shared.numBounces = bounces;
            shared.duration = dur_s;
            shared.order = ambi_order;
            shared.irradianceMinDistance = 0.5f;
            iplSimulatorSetSharedInputs(sim, static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS), &shared);

            // Configure active batch sources
            for (int i = 0; i < cnt; ++i) {
                int p_i = idxs[base + i];
                const float* sp = &srcs[3 * p_i];
                IPLSimulationInputs inputs{};
                inputs.flags = static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
                inputs.directFlags = static_cast<IPLDirectSimulationFlags>(
                    IPL_DIRECTSIMULATIONFLAGS_DISTANCEATTENUATION |
                    IPL_DIRECTSIMULATIONFLAGS_AIRABSORPTION |
                    IPL_DIRECTSIMULATIONFLAGS_OCCLUSION
                );
                inputs.source = make_source_coord(sp, rp);
                inputs.distanceAttenuationModel.type = IPL_DISTANCEATTENUATIONTYPE_DEFAULT;
                inputs.airAbsorptionModel.type = IPL_AIRABSORPTIONTYPE_DEFAULT;
                inputs.directivity.dipoleWeight = 0.0f;
                inputs.occlusionType = IPL_OCCLUSIONTYPE_RAYCAST;
                inputs.numOcclusionSamples = 1;
                inputs.reverbScale[0] = 1.0f; inputs.reverbScale[1] = 1.0f; inputs.reverbScale[2] = 1.0f;
                iplSourceSetInputs(src_pool[i], inputs.flags, &inputs);
            }
            for (int i = cnt; i < max_batch_srcs; ++i) {
                IPLSimulationInputs inputs{};
                inputs.flags = static_cast<IPLSimulationFlags>(0);
                iplSourceSetInputs(src_pool[i], static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS), &inputs);
            }

            iplSimulatorRunDirect(sim);
            iplSimulatorRunReflections(sim);

            int n_frames = (ir_samples + frame_size - 1) / frame_size;
            for (int i = 0; i < cnt; ++i) {
                int p_i = idxs[base + i];
                const float* sp = &srcs[3 * p_i];
                IPLSimulationOutputs outputs{};
                iplSourceGetOutputs(src_pool[i], static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS), &outputs);

                iplReflectionEffectReset(eff);
                IPLReflectionEffectParams ep = outputs.reflections;
                ep.type = IPL_REFLECTIONEFFECTTYPE_CONVOLUTION;
                ep.irSize = ir_samples;
                ep.numChannels = n_ch;

                float* dst_base = &all_rirs[static_cast<size_t>(p_i) * n_ch * ir_samples];
                for (int fr = 0; fr < n_frames; ++fr) {
                    iplReflectionEffectApply(eff, &ep, (fr == 0) ? &in_audio : &tail_audio, &out_audio, nullptr);
                    int copy_n = std::min(frame_size, ir_samples - fr * frame_size);
                    for (int ch = 0; ch < n_ch; ++ch) {
                        std::memcpy(dst_base + static_cast<size_t>(ch) * ir_samples + fr * frame_size, out_ch[ch].data(), copy_n * sizeof(float));
                    }
                }

                // Inject exact Direct path impulse weighted by Steam Audio's simulated direct outputs
                float dx = sp[0] - rp[0], dy = sp[1] - rp[1], dz = sp[2] - rp[2];
                float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                int s_idx = static_cast<int>(std::round((dist / 343.0f) * fs));
                if (dist > 1e-4f && s_idx >= 0 && s_idx < ir_samples) {
                    float aa = (outputs.direct.airAbsorption[0] + outputs.direct.airAbsorption[1] + outputs.direct.airAbsorption[2]) / 3.0f;
                    // Match Steam Audio iplDirectEffectApply physical amplitude convention
                    float amp = outputs.direct.distanceAttenuation * outputs.direct.occlusion * aa;
                    float w_buf[4] = {1.0f, 0.0f, 0.0f, 0.0f};
                    sn3d_weights(dx / dist, dy / dist, dz / dist, ambi_order, w_buf);
                    for (int ch = 0; ch < n_ch; ++ch) {
                        dst_base[static_cast<size_t>(ch) * ir_samples + s_idx] += amp * w_buf[ch];
                    }
                }
            }
        }
    }
    auto t_sim1 = std::chrono::steady_clock::now();
    double sim_s = std::chrono::duration<double>(t_sim1 - t_sim0).count();

    std::ofstream pout(out_path, std::ios::binary);
    pout.write(reinterpret_cast<const char*>(all_rirs.data()), all_rirs.size() * sizeof(float));

    std::printf(
        "{\"backend\":\"%s\",\"n_tris\":%zu,\"n_pairs\":%d,\"ambi_order\":%d,\"build_s\":%.6f,\"sim_s\":%.6f,\"rirs_per_s\":%.3f}\n",
        active_backend.c_str(), tris.size(), n_pairs, ambi_order, build_s, sim_s, n_pairs / sim_s
    );

    iplReflectionEffectRelease(&eff);
    for (int i = 0; i < max_batch_srcs; ++i) iplSourceRelease(&src_pool[i]);
    iplSimulatorRelease(&sim);
    iplStaticMeshRelease(&sm);
    iplSceneRelease(&scene);
    if (rr_dev) iplRadeonRaysDeviceRelease(&rr_dev);
    if (ocl_dev) iplOpenCLDeviceRelease(&ocl_dev);
    if (ocl_list) iplOpenCLDeviceListRelease(&ocl_list);
    if (embree) iplEmbreeDeviceRelease(&embree);
    iplContextRelease(&ctx);
    return 0;
}
