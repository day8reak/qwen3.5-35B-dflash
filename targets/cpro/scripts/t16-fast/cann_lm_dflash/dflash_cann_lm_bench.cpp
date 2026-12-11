// Official cann-local-lm (hiai::IModelManager) end-to-end benchmark for:
//   Stage 1:   40L T64 Prefill (5 x 8-layer blocks + staged-lm_head1 + ARMv8.2 fp16 CpuEmbed)
//   Stage 1.5: Graph Switch (T64 Prefill -> T16 Verify, with ION MemAvailable reclaim wait)
//   Stage 2:   6L Draft Prime (1,024 prompt features -> draft6-fast-v3 KV cache)
//   Stage 3:   DFlash Speculative Loop (6L Draft + 40L T16 Verify vopt5-fast, 200 emitted tokens)
//
// Uses ONLY public cann-local-lm API (hiai::CreateBuiltModel / hiai::CreateModelManager /
// hiai::CreateNDTensorBuffer / libcann_lm_engine.so) with zero direct NNRT calls.
// Metrics strictly distinguish T64 Prefill, Draft, T16 Verify, and ordinary non-DFlash Decode.

#include "model_manager/model_manager.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using Tensor = std::shared_ptr<hiai::INDTensorBuffer>;
using Clock = std::chrono::steady_clock;

constexpr int kVocab = 248320;
constexpr int kContext = 2048;
constexpr int kHidden = 2048;
constexpr int kDFlashFeatLayers[8] = { 1, 6, 11, 16, 22, 27, 32, 37 };
constexpr int kT16BlockFeatIdx[10] = { 0, 1, 2, -1, 3, 4, 5, -1, 6, 7 };

void PinToBigCores() {
    const char* no_pin = std::getenv("DFLASH_NO_PIN");
    if (no_pin && std::atoi(no_pin) != 0) return;
    long max_khz = 0;
    std::vector<std::pair<int, long>> freqs;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        long khz = 0;
        if (f >> khz && khz > 0) {
            freqs.push_back({cpu, khz});
            if (khz > max_khz) max_khz = khz;
        }
    }
    if (freqs.empty() || max_khz <= 0) return;
    const long thresh = (max_khz * 95) / 100;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int n_big = 0;
    uint64_t bitmask = 0;
    for (const auto& kv : freqs) {
        if (kv.second >= thresh) {
            CPU_SET(kv.first, &mask);
            if (kv.first < 64) bitmask |= (1ULL << kv.first);
            n_big++;
        }
    }
    if (n_big > 0 && n_big < static_cast<int>(freqs.size())) {
        if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
            std::printf("INFO cpu_affinity=BIG_CORES (cores=%d/%zu max_khz=%ld mask=0x%llx)\n",
                        n_big, freqs.size(), max_khz, static_cast<unsigned long long>(bitmask));
        }
    }
}

void Require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

double Ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

size_t ReadMemAvailableKb() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    size_t val = 0;
    while (f >> key >> val >> unit) {
        if (key == "MemAvailable:") return val;
    }
    return 0;
}

size_t WaitMemAvailableKb(size_t target_kb, int max_wait_ms) {
    int waited = 0;
    size_t avail = ReadMemAvailableKb();
    while (avail < target_kb && waited < max_wait_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        waited += 50;
        avail = ReadMemAvailableKb();
    }
    return avail;
}

bool DirHasWeightFiles(const std::string& wdir) {
    DIR* d = opendir(wdir.c_str());
    if (!d) return false;
    bool found = false;
    while (struct dirent* ent = readdir(d)) {
        size_t l = std::strlen(ent->d_name);
        if (l > 7 && std::strcmp(ent->d_name + l - 7, ".weight") == 0) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

uint16_t F32ToF16(float f) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7bffu);
    }
    uint32_t rounded = mant + 0xfffu + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) {
        rounded = 0;
        exp++;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
#endif
}

struct CpuEmbed {
    const int8_t* w = nullptr;
    const float* s = nullptr;
    size_t w_bytes = 0;
    size_t s_bytes = 0;

    static bool FileReadable(const std::string& p) {
        struct stat st {};
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
    }

    void InitAuto(const std::string& board_root) {
        const char* emb_w_env = std::getenv("DFLASH_EMBED_WEIGHT");
        const char* emb_s_env = std::getenv("DFLASH_EMBED_SCALE");
        if (emb_w_env && *emb_w_env && emb_s_env && *emb_s_env) {
            Init(emb_w_env, emb_s_env);
            return;
        }
        const std::vector<std::pair<std::string, std::string>> cands = {
            { board_root + "/embed/qwen3_5_moe_embdedding_weight.bin", board_root + "/embed/qwen3_5_moe_embdedding_scale.bin" },
            { board_root + "/embed/qwen3_5_moe_embedding_weight.bin",  board_root + "/embed/qwen3_5_moe_embedding_scale.bin" },
            { board_root + "/../embed/qwen3_5_moe_embdedding_weight.bin", board_root + "/../embed/qwen3_5_moe_embdedding_scale.bin" },
            { board_root + "/../embed/qwen3_5_moe_embedding_weight.bin",  board_root + "/../embed/qwen3_5_moe_embedding_scale.bin" },
            { board_root + "/qwen3_5_moe_embdedding_weight.bin", board_root + "/qwen3_5_moe_embdedding_scale.bin" },
            { "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_weight.bin",
              "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_scale.bin" },
        };
        for (const auto& c : cands) {
            if (FileReadable(c.first) && FileReadable(c.second)) {
                Init(c.first, c.second);
                return;
            }
        }
        Require(false,
                "CPU embedding weights not found! Place qwen3_5_moe_embdedding_{weight,scale}.bin under " +
                board_root + "/embed/ or set DFLASH_EMBED_WEIGHT & DFLASH_EMBED_SCALE (see export_cpu_embed.py).");
    }

    void Init(const std::string& wpath, const std::string& spath) {
        int fd1 = open(wpath.c_str(), O_RDONLY);
        Require(fd1 >= 0, "open embed weight: " + wpath);
        struct stat st1 {};
        Require(fstat(fd1, &st1) == 0, "fstat embed weight");
        w_bytes = static_cast<size_t>(st1.st_size);
        w = static_cast<const int8_t*>(mmap(nullptr, w_bytes, PROT_READ, MAP_PRIVATE, fd1, 0));
        Require(w != MAP_FAILED, "mmap embed weight");
        close(fd1);
        (void)madvise(const_cast<int8_t*>(w), w_bytes, MADV_WILLNEED);

        int fd2 = open(spath.c_str(), O_RDONLY);
        Require(fd2 >= 0, "open embed scale: " + spath);
        struct stat st2 {};
        Require(fstat(fd2, &st2) == 0, "fstat embed scale");
        s_bytes = static_cast<size_t>(st2.st_size);
        s = static_cast<const float*>(mmap(nullptr, s_bytes, PROT_READ, MAP_PRIVATE, fd2, 0));
        Require(s != MAP_FAILED, "mmap embed scale");
        close(fd2);
        (void)madvise(const_cast<float*>(s), s_bytes, MADV_WILLNEED);
    }

    void LookupRow(int32_t id, uint16_t* dst2048) const {
        if (id < 0 || id >= kVocab) id = 0;
        const int8_t* row = w + static_cast<size_t>(id) * kHidden;
        float sc = s[id];
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        __fp16* dst = reinterpret_cast<__fp16*>(dst2048);
        for (int j = 0; j < kHidden; j++) {
            dst[j] = static_cast<__fp16>(static_cast<float>(row[j]) * sc);
        }
#else
        for (int j = 0; j < kHidden; j++) {
            dst2048[j] = F32ToF16(static_cast<float>(row[j]) * sc);
        }
#endif
    }

    ~CpuEmbed() {
        if (w && w != MAP_FAILED) munmap(const_cast<int8_t*>(w), w_bytes);
        if (s && s != MAP_FAILED) munmap(const_cast<float*>(s), s_bytes);
    }
};

struct LmModel {
    std::shared_ptr<hiai::IBuiltModel> built;
    std::shared_ptr<hiai::IModelManager> mgr;
    std::vector<hiai::NDTensorDesc> in_descs;
    std::vector<hiai::NDTensorDesc> out_descs;
    std::vector<Tensor> inputs;
    std::vector<Tensor> outputs;
    std::unordered_map<std::string, size_t> in_by_name;
    bool has_ext_weights = false;

    double Load(const std::string& dir, const std::string& name, bool alloc_io = true) {
        auto t0 = Clock::now();
        std::string omc_path = dir + "/" + name + ".omc";
        std::string wdir = dir + "/weight";
        built = hiai::CreateBuiltModel();
        mgr = hiai::CreateModelManager();
        Require(built && mgr, "CreateBuiltModel/CreateModelManager failed for " + omc_path);
        Require(built->RestoreFromFile(omc_path.c_str()) == hiai::SUCCESS, "RestoreFromFile failed: " + omc_path);
        built->SetName(name);

        hiai::ModelInitOptions options;
        options.perfMode = hiai::PerfMode::EXTREME_HIGH;
        options.bandMode = hiai::PerfMode::UNSET;
        Require(mgr->Init(options, built, nullptr) == hiai::SUCCESS, "IModelManager::Init failed: " + omc_path);

        if (DirHasWeightFiles(wdir)) {
            Require(mgr->InitWeights(wdir) == hiai::SUCCESS, "IModelManager::InitWeights failed: " + wdir);
            has_ext_weights = true;
        }

        in_descs = built->GetInputTensorDescs();
        out_descs = built->GetOutputTensorDescs();
        inputs.resize(in_descs.size());
        outputs.resize(out_descs.size());
        in_by_name.clear();
        for (size_t i = 0; i < in_descs.size(); i++) {
            in_by_name[in_descs[i].tensorName] = i;
            if (alloc_io) {
                inputs[i] = hiai::CreateNDTensorBuffer(in_descs[i]);
                Require(inputs[i] && inputs[i]->GetData(), "Allocate input failed: " + in_descs[i].tensorName);
            }
        }
        for (size_t i = 0; i < out_descs.size(); i++) {
            if (alloc_io) {
                outputs[i] = hiai::CreateNDTensorBuffer(out_descs[i]);
                Require(outputs[i] && outputs[i]->GetData(), "Allocate output failed: " + out_descs[i].tensorName);
            }
        }
        return Ms(t0, Clock::now());
    }

    size_t FindInput(const std::string& name) const {
        auto it = in_by_name.find(name);
        Require(it != in_by_name.end(), "Missing input tensor: " + name);
        return it->second;
    }

    void Run() {
        Require(mgr->Run(inputs, outputs) == hiai::SUCCESS, "IModelManager::Run failed");
    }

    void Unload() {
        inputs.clear();
        outputs.clear();
        in_descs.clear();
        out_descs.clear();
        in_by_name.clear();
        if (mgr) {
            if (has_ext_weights) {
                (void)mgr->DeinitWeights();
                has_ext_weights = false;
            }
            mgr->DeInit();
            mgr.reset();
        }
        built.reset();
    }
};

void TensorWrite(const Tensor& t, const void* src, size_t n) {
    Require(t && t->GetData() && t->GetSize() >= n, "TensorWrite size mismatch");
    std::memcpy(t->GetData(), src, n);
}

void TensorRead(const Tensor& t, void* dst, size_t n) {
    Require(t && t->GetData() && t->GetSize() >= n, "TensorRead size mismatch");
    std::memcpy(dst, t->GetData(), n);
}

void TensorZero(const Tensor& t) {
    Require(t && t->GetData(), "TensorZero null");
    std::memset(t->GetData(), 0, t->GetSize());
}

void BuildT64Mask(float* mask, int32_t start, int32_t valid) {
    for (int r = 0; r < 64; r++) {
        float* row = mask + static_cast<size_t>(r) * kContext;
        int32_t attended = (r < valid) ? std::min(start + r + 1, kContext) : 0;
        std::fill_n(row, attended, 0.0f);
        std::fill(row + attended, row + kContext, -INFINITY);
    }
}

void BuildT16Mask(float* mask, int32_t start, int32_t valid) {
    for (int r = 0; r < 16; r++) {
        float* row = mask + static_cast<size_t>(r) * kContext;
        if (r < valid) {
            int32_t qpos = start + r;
            for (int j = 0; j < kContext; j++) row[j] = (j <= qpos) ? 0.0f : -1e9f;
        } else {
            for (int j = 0; j < kContext; j++) row[j] = -1e9f;
        }
    }
}

void BuildVerifyMaskFP16(uint16_t* mask, int win, int32_t start, int32_t valid) {
    constexpr uint16_t kZeroH = 0x0000u;
    constexpr uint16_t kNegMaxH = 0xfbffu; // -65504.0h (matches float(-1e9f).half())
    for (int r = 0; r < win; r++) {
        uint16_t* row = mask + static_cast<size_t>(r) * kContext;
        if (r < valid) {
            int32_t attended = std::min(start + r + 1, kContext);
            std::fill_n(row, attended, kZeroH);
            std::fill(row + attended, row + kContext, kNegMaxH);
        } else {
            std::fill_n(row, kContext, kNegMaxH);
        }
    }
}

void BuildDraftRope(uint16_t* cos_tbl, uint16_t* sin_tbl, int max_pos = kContext + 32) {
    double freq[64];
    for (int i = 0; i < 64; i++) freq[i] = 1.0 / std::pow(10000000.0, (2.0 * i) / 128.0);
    for (int pos = 0; pos < max_pos; pos++) {
        for (int i = 0; i < 64; i++) {
            double ang = static_cast<double>(pos) * freq[i];
            uint16_t c = F32ToF16(static_cast<float>(std::cos(ang)));
            uint16_t s = F32ToF16(static_cast<float>(std::sin(ang)));
            cos_tbl[pos * 128 + i] = c;
            cos_tbl[pos * 128 + 64 + i] = c;
            sin_tbl[pos * 128 + i] = s;
            sin_tbl[pos * 128 + 64 + i] = s;
        }
    }
}

// =========================================================================
// Stage 1: Staged 40L T64 Prefill (5 x 8L blocks + staged-lm_head1)
// =========================================================================
struct T64Breakdown {
    double embed_ms = 0.0;
    double ctrl_ms = 0.0;
    double blocks_ms = 0.0;
    double block_each_ms[10] = {0};
    double feat_copy_ms = 0.0;
    double head1_ms = 0.0;
};

struct StagedT64Prefill {
    int nblk = 5;
    int lpb = 8;
    LmModel blk[10];
    LmModel head1;
    size_t in_hidden[10]{};
    size_t in_mask[10]{};
    size_t in_pos[10]{};
    size_t in_kvpos[10]{};
    size_t in_qlen[10]{};
    size_t in_eff[10]{};
    size_t in_state[10][80]{};
    int feat_cnt[10]{};
    int feat_idx[10][8]{};
    int kv_inplace = -1; // -1=probe, 0=swap, 1=inplace KV

    double Load(const std::string& root, const std::string& t64_prefix, int blocks) {
        Require(blocks == 1 || blocks == 5 || blocks == 10, "t64 blocks must be 1, 5, or 10");
        nblk = blocks;
        lpb = 40 / blocks;
        const char* env_ip = std::getenv("DFLASH_T64_KV_INPLACE");
        kv_inplace = (env_ip && std::strcmp(env_ip, "0") == 0) ? 0 : -1;

        double total = 0.0;
        total += head1.Load(root + "/staged-lm_head1", "lm_head1");
        Require(head1.inputs.size() == 1 && head1.outputs.size() == 1, "lm_head1 I/O count");

        for (int b = 0; b < nblk; b++) {
            int l0 = b * lpb, l1 = l0 + lpb;
            feat_cnt[b] = 0;
            for (int f = 0; f < 8; f++) {
                if (kDFlashFeatLayers[f] >= l0 && kDFlashFeatLayers[f] < l1) {
                    feat_idx[b][feat_cnt[b]++] = f;
                }
            }
            std::string name = "t64_block" + std::to_string(b);
            std::string dir = root + "/" + t64_prefix + "-" + name;
            total += blk[b].Load(dir, name);
            LmModel& m = blk[b];
            size_t nstates = static_cast<size_t>(2 * lpb);
            Require(m.inputs.size() == 6u + nstates, "t64_block input count");
            Require(m.outputs.size() == 1u + nstates + static_cast<size_t>(feat_cnt[b]), "t64_block output count");

            in_hidden[b] = m.FindInput("hidden_states");
            in_mask[b]   = m.FindInput("attention_mask");
            in_pos[b]    = m.FindInput("position_ids");
            in_kvpos[b]  = m.FindInput("new_kv_cache_pos");
            in_qlen[b]   = m.FindInput("allQLen");
            in_eff[b]    = m.FindInput("effective_length");

            for (int l = 0; l < lpb; l++) {
                for (int sl = 0; sl < 2; sl++) {
                    int sidx = 2 * l + sl;
                    std::string sname = "RefData_layer_" + std::to_string(l) + "_" + std::to_string(sl);
                    in_state[b][sidx] = m.FindInput(sname);
                    size_t exp_b = (l % 4 == 3) ? (64u * 32u * 32u * 16u * 2u)
                                                : (sl == 0 ? (8192u * 4u * 2u) : (32u * 128u * 128u * 2u));
                    Require(m.inputs[in_state[b][sidx]]->GetSize() == exp_b, "t64 in state size");
                    Require(m.outputs[1u + static_cast<size_t>(sidx)]->GetSize() == exp_b, "t64 out state size");
                }
            }
        }
        return total;
    }

    void ZeroStates() {
        int nstates = 2 * lpb;
        for (int b = 0; b < nblk; b++) {
            for (int s = 0; s < nstates; s++) {
                TensorZero(blk[b].inputs[in_state[b][s]]);
                blk[b].inputs[in_state[b][s]]->SetCacheStatus(0);
            }
        }
    }

    void RunChunk(
        const CpuEmbed& ce,
        const int32_t* tokens,
        int32_t start,
        int32_t valid,
        float* mask64_buf,
        uint16_t* feat_planes,
        int32_t* out_first_token,
        T64Breakdown& bd,
        size_t feat_plane_stride = 1024u
    ) {
        auto t0 = Clock::now();
        uint16_t* h0_dst = static_cast<uint16_t*>(blk[0].inputs[in_hidden[0]]->GetData());
        for (int r = 0; r < 64; r++) {
            ce.LookupRow((r < valid) ? tokens[r] : 0, h0_dst + static_cast<size_t>(r) * kHidden);
        }
        auto t1 = Clock::now();
        bd.embed_ms += Ms(t0, t1);

        int32_t pos[64];
        for (int r = 0; r < 64; r++) pos[r] = std::min(start + r, kContext - 1);
        BuildT64Mask(mask64_buf, start, valid);
        int64_t qlen = static_cast<int64_t>(start + valid);
        int16_t eff16 = static_cast<int16_t>(valid);

        TensorWrite(blk[0].inputs[in_mask[0]],  mask64_buf, 64u * kContext * sizeof(float));
        TensorWrite(blk[0].inputs[in_pos[0]],   pos, sizeof(pos));
        TensorWrite(blk[0].inputs[in_kvpos[0]], pos, sizeof(pos));
        TensorWrite(blk[0].inputs[in_qlen[0]],  &qlen, sizeof(qlen));
        TensorWrite(blk[0].inputs[in_eff[0]],   &eff16, sizeof(eff16));
        auto t2 = Clock::now();
        bd.ctrl_ms += Ms(t1, t2);

        int nstates = 2 * lpb;
        for (int b = 0; b < nblk; b++) {
            LmModel& m = blk[b];
            std::vector<Tensor> in_t = m.inputs;
            std::vector<Tensor> out_t = m.outputs;
            in_t[in_hidden[b]] = (b == 0) ? blk[0].inputs[in_hidden[0]] : blk[b - 1].outputs[0];
            in_t[in_mask[b]]   = blk[0].inputs[in_mask[0]];
            in_t[in_pos[b]]    = blk[0].inputs[in_pos[0]];
            in_t[in_kvpos[b]]  = blk[0].inputs[in_kvpos[0]];
            in_t[in_qlen[b]]   = blk[0].inputs[in_qlen[0]];
            in_t[in_eff[b]]    = blk[0].inputs[in_eff[0]];

            if (kv_inplace != 0) {
                for (int l = 0; l < lpb; l++) {
                    if (l % 4 == 3) {
                        int s0 = 2 * l, s1 = 2 * l + 1;
                        out_t[1 + s0] = in_t[in_state[b][s0]];
                        out_t[1 + s1] = in_t[in_state[b][s1]];
                    }
                }
            }

            auto tb0 = Clock::now();
            hiai::Status st = m.mgr->Run(in_t, out_t);
            if (st != hiai::SUCCESS && kv_inplace == -1) {
                std::printf("INFO t64_kv_inplace=FAILED(st=%d) -> fallback to ping-pong swap\n", static_cast<int>(st));
                kv_inplace = 0;
                out_t = m.outputs;
                tb0 = Clock::now();
                st = m.mgr->Run(in_t, out_t);
            } else if (st == hiai::SUCCESS && kv_inplace == -1) {
                kv_inplace = 1;
                std::printf("INFO t64_kv_inplace=ENABLED (0 full-cache 2MiB copy via cann-local-lm)\n");
            }
            Require(st == hiai::SUCCESS, "t64_block Run failed at block " + std::to_string(b));
            auto tb1 = Clock::now();
            double bms = Ms(tb0, tb1);
            bd.blocks_ms += bms;
            bd.block_each_ms[b] += bms;

            for (int s = 0; s < nstates; s++) {
                if (kv_inplace == 1 && ((s / 2) % 4 == 3)) continue;
                std::swap(m.inputs[in_state[b][s]], m.outputs[1u + static_cast<size_t>(s)]);
            }

            if (feat_planes && feat_cnt[b] > 0) {
                auto tf0 = Clock::now();
                for (int fc = 0; fc < feat_cnt[b]; fc++) {
                    int fslot = feat_idx[b][fc];
                    const void* src = m.outputs[1u + static_cast<size_t>(nstates) + static_cast<size_t>(fc)]->GetData();
                    std::memcpy(
                        feat_planes + (static_cast<size_t>(fslot) * feat_plane_stride + static_cast<size_t>(start)) * kHidden,
                        src, static_cast<size_t>(valid) * kHidden * 2u
                    );
                }
                bd.feat_copy_ms += Ms(tf0, Clock::now());
            }
        }

        if (out_first_token) {
            auto th0 = Clock::now();
            const uint16_t* last_hidden = static_cast<const uint16_t*>(blk[nblk - 1].outputs[0]->GetData());
            TensorWrite(head1.inputs[0], last_hidden + static_cast<size_t>(valid - 1) * kHidden, kHidden * 2u);
            head1.Run();
            int32_t tok = -1;
            TensorRead(head1.outputs[0], &tok, sizeof(tok));
            *out_first_token = tok;
            bd.head1_ms += Ms(th0, Clock::now());
        }
    }

    void Unload() {
        head1.Unload();
        for (int b = nblk - 1; b >= 0; b--) blk[b].Unload();
    }
};

// =========================================================================
// Stage 3: 40L T16 Verify Bundle (vopt5-fast + Chunk4 commit_gdn20 + 4-thread CPU KV/Conv)
// =========================================================================
inline bool IsEosToken(int32_t tok) {
    return tok == 248046 || tok == 248044;
}

struct VerifyBreakdown {
    double embed_ms = 0.0;
    double blocks_ms = 0.0;
    double block_each_ms[10] = {0};
    double head_ms = 0.0;
    double commit_ms = 0.0;
    double copy_ms = 0.0;
    double cm_cpu_ms = 0.0;
    double cm_gdn_ms = 0.0;
    double cm_h0_ms = 0.0;
    double cm_h1_ms = 0.0;
    int cm_calls = 0;
};

struct StagedT16Verify {
    int mode = 0; // 0=10x4L, 1=SINGLE_40L_OMC, 2=TWO_20L_OMC, 3=THREE_OMC_INLINE_GDN (12L+16L+12L)
    int win = 16; // 16 or 8
    bool mask_is_fp16 = false;
    bool use_cm30 = false;
    LmModel full40;
    LmModel half0, half1;
    LmModel part0, part1, part2;
    LmModel embed16;
    LmModel blk[10];
    LmModel head16;
    LmModel cm30[2];
    LmModel cm20[2][2];
    int commit_parity = 0;
    int inline_prev_count = 0;
    int inline_state_ip_mode = -1; // -1=probe, 1=INPLACE(state_out==state_in), 0=SWAP
    bool sync_cpu_commit = false;
    bool static_fd_copy = false;
    // Persistent 4-thread worker pool for async Conv+KV+StaticFD commit (zero per-round pthread_create!)
    std::thread bg_th[4];
    double bg_cpu_ms[4] = {0, 0, 0, 0};
    std::mutex bg_mu;
    std::condition_variable bg_cv;
    std::condition_variable bg_done_cv;
    std::atomic<int> bg_done_cnt{4};
    uint64_t bg_epoch = 0;
    int32_t bg_start = 0;
    int32_t bg_count = 0;
    bool bg_stop = false;
    bool bg_pool_started = false;
    bool bg_active = false;
    // Prebuilt static Tensor vectors for mode==3 (zero per-round vector alloc / shared_ptr churn!)
    std::vector<Tensor> v7_in_p1;
    std::vector<Tensor> v7_in_p2;
    std::vector<Tensor> v7_out_ip[3];

    LmModel* PartModel(int b) { return (b < 3) ? &part0 : (b < 7 ? &part1 : &part2); }
    const LmModel* PartModel(int b) const { return (b < 3) ? &part0 : (b < 7 ? &part1 : &part2); }
    int PartLocalBlk(int b) const { return (b < 3) ? b : (b < 7 ? (b - 3) : (b - 7)); }
    size_t PartInBase(int b) const { return (b < 7) ? 6u : 7u; }
    size_t PartOutBase(int b) const { return (b < 7) ? 3u : 4u; }

    Tensor& StateTensor(int b, int s) {
        if (mode == 3) {
            size_t base = PartInBase(b) + static_cast<size_t>(PartLocalBlk(b)) * 17u;
            if (s < 6) {
                return PartModel(b)->inputs[base + static_cast<size_t>(s / 2) * 5u + static_cast<size_t>(s & 1)];
            }
            return PartModel(b)->inputs[base + 15u + static_cast<size_t>(s - 6)];
        }
        if (mode == 2) {
            return (b < 5) ? half0.inputs[5u + static_cast<size_t>(b) * 8u + static_cast<size_t>(s)]
                           : half1.inputs[6u + static_cast<size_t>(b - 5) * 8u + static_cast<size_t>(s)];
        }
        return (mode == 1) ? full40.inputs[5u + static_cast<size_t>(b) * 8u + static_cast<size_t>(s)]
                           : blk[b].inputs[5u + static_cast<size_t>(s)];
    }

    const Tensor& LegacyBundle(int b, size_t k) const {
        size_t off = blk[b].outputs.size() - 20u;
        return blk[b].outputs[off + k];
    }

    const Tensor& BundleTensor(int b, size_t sub) const {
        if (mode == 3) {
            size_t base = PartOutBase(b) + static_cast<size_t>(PartLocalBlk(b)) * 17u;
            return PartModel(b)->outputs[base + sub];
        }
        if (mode == 2) {
            return (b < 5) ? half0.outputs[5u + static_cast<size_t>(b) * 17u + sub]
                           : half1.outputs[6u + static_cast<size_t>(b - 5) * 17u + sub];
        }
        return full40.outputs[10u + static_cast<size_t>(b) * 17u + sub];
    }

    const Tensor& GdnProjTensor(int b, int l) const {
        return (mode != 0) ? BundleTensor(b, static_cast<size_t>(l) * 5u + 0u)
                           : LegacyBundle(b, static_cast<size_t>(6 * l + 0));
    }
    const Tensor& GdnKTensor(int b, int l) const {
        return (mode != 0) ? BundleTensor(b, static_cast<size_t>(l) * 5u + 1u)
                           : LegacyBundle(b, static_cast<size_t>(6 * l + 1));
    }
    const Tensor& GdnDecayTensor(int b, int l) const {
        return (mode != 0) ? BundleTensor(b, static_cast<size_t>(l) * 5u + 2u)
                           : LegacyBundle(b, static_cast<size_t>(6 * l + 3));
    }
    const Tensor& GdnBetaTensor(int b, int l) const {
        return (mode != 0) ? BundleTensor(b, static_cast<size_t>(l) * 5u + 3u)
                           : LegacyBundle(b, static_cast<size_t>(6 * l + 4));
    }
    const Tensor& GdnRanksTensor(int b, int l) const {
        return (mode != 0) ? BundleTensor(b, static_cast<size_t>(l) * 5u + 4u)
                           : LegacyBundle(b, static_cast<size_t>(6 * l + 5));
    }
    const Tensor& AttnKTensor(int b) const {
        return (mode != 0) ? BundleTensor(b, 15u) : LegacyBundle(b, 18u);
    }
    const Tensor& AttnVTensor(int b) const {
        return (mode != 0) ? BundleTensor(b, 16u) : LegacyBundle(b, 19u);
    }

    static bool HasOmc(const std::string& p) {
        struct stat st {};
        return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    }

    double Load(const std::string& root, const std::string& dir_prefix) {
        double total = 0.0;
        const char* win_env = std::getenv("DFLASH_VERIFY_WINDOW");
        int want_win = (win_env && *win_env) ? std::atoi(win_env) : 0;

        std::string p0_16 = root + "/" + dir_prefix + "-t16_part0/t16_part0.omc";
        std::string p1_16 = root + "/" + dir_prefix + "-t16_part1/t16_part1.omc";
        std::string p2_16 = root + "/" + dir_prefix + "-t16_part2/t16_part2.omc";
        std::string h0_16 = root + "/" + dir_prefix + "-t16_half0/t16_half0.omc";
        std::string h1_16 = root + "/" + dir_prefix + "-t16_half1/t16_half1.omc";
        std::string h0_8  = root + "/" + dir_prefix + "-t8_half0/t8_half0.omc";
        std::string h1_8  = root + "/" + dir_prefix + "-t8_half1/t8_half1.omc";
        std::string full_dir = root + "/" + dir_prefix + "-t16_full40";

        if ((want_win == 16 || want_win == 0) && HasOmc(p0_16) && HasOmc(p1_16) && HasOmc(p2_16)) {
            mode = 3; win = 16;
        } else if ((want_win == 8 || (want_win == 0 && !HasOmc(h0_16))) && HasOmc(h0_8) && HasOmc(h1_8)) {
            mode = 2; win = 8;
        } else if ((want_win == 16 || want_win == 0) && HasOmc(h0_16) && HasOmc(h1_16)) {
            mode = 2; win = 16;
        } else if (HasOmc(full_dir + "/t16_full40.omc")) {
            mode = 1; win = 16;
        } else {
            mode = 0; win = 16;
        }

        if (mode == 3) {
            use_cm30 = false;
            total += part0.Load(root + "/" + dir_prefix + "-t16_part0", "t16_part0");
            total += part1.Load(root + "/" + dir_prefix + "-t16_part1", "t16_part1");
            total += part2.Load(root + "/" + dir_prefix + "-t16_part2", "t16_part2");
            Require(part0.inputs.size() == 57u && part0.outputs.size() == 54u,
                    "part0 I/O mismatch: in=" + std::to_string(part0.inputs.size()) + " out=" + std::to_string(part0.outputs.size()));
            Require(part1.inputs.size() == 74u && part1.outputs.size() == 71u,
                    "part1 I/O mismatch: in=" + std::to_string(part1.inputs.size()) + " out=" + std::to_string(part1.outputs.size()));
            Require(part2.inputs.size() == 58u && part2.outputs.size() == 55u,
                    "part2 I/O mismatch: in=" + std::to_string(part2.inputs.size()) + " out=" + std::to_string(part2.outputs.size()));
            mask_is_fp16 = (part0.inputs[3]->GetSize() == 16u * kContext * 2u);
            inline_prev_count = 0;
            inline_state_ip_mode = -1;
            const char* sc_env = std::getenv("DFLASH_SYNC_COMMIT");
            sync_cpu_commit = (sc_env && std::atoi(sc_env) != 0);
            const char* sf_env = std::getenv("DFLASH_STATIC_FD");
            static_fd_copy = (sf_env && std::atoi(sf_env) != 0);
            commit_parity = 0;
            BuildV7Views();
            StartBgPool();
            std::printf("INFO verify_mode=THREE_OMC_INLINE_GDN (win=16 12L+16L+12L zero-commit-omc commit=%s static_fd=%d mask=%s)\n",
                        sync_cpu_commit ? "sync-4T" : "async-4T-pool", static_fd_copy ? 1 : 0, mask_is_fp16 ? "FP16" : "FP32");
            return total;
        }

        // PRELOAD commit OMC BEFORE Verify OMCs (uses contiguous ION while plenty is free!)
        const char* cm_env = std::getenv("DFLASH_COMMIT_DIR");
        std::string cm30_name = (win == 8) ? "commit_gdn30_t8" : "commit_gdn30";
        std::string cm30_dir = (cm_env && *cm_env) ? (root + "/" + cm_env)
                                                   : (root + "/" + dir_prefix + "-" + cm30_name);
        if (!HasOmc(cm30_dir + "/" + cm30_name + ".omc")) {
            cm30_dir = root + "/vopt6-" + cm30_name;
        }
        use_cm30 = HasOmc(cm30_dir + "/" + cm30_name + ".omc");

        if (use_cm30) {
            for (int p = 0; p < 2; p++) {
                total += cm30[p].Load(cm30_dir, cm30_name, /*alloc_io=*/false);
                LmModel& cm = cm30[p];
                Require(cm.in_descs.size() == 152u && cm.out_descs.size() == 30u, "commit_gdn30 I/O");
                cm.inputs[0] = hiai::CreateNDTensorBuffer(cm.in_descs[0]);
                cm.inputs[1] = hiai::CreateNDTensorBuffer(cm.in_descs[1]);
                TensorZero(cm.inputs[1]);
                if (p == 0) {
                    for (size_t o = 0; o < 30u; o++) {
                        cm.outputs[o] = hiai::CreateNDTensorBuffer(cm.out_descs[o]);
                        Require(cm.outputs[o] && cm.outputs[o]->GetData(), "cm30 out alloc");
                    }
                }
            }
            std::printf("INFO verify_fast_commit=ENABLED (1x %s ping-pong + 4T CPU KV/Conv via cann-local-lm)\n", cm30_name.c_str());
        } else {
            std::string cm_dir = root + "/vopt-commit_gdn20";
            for (int h = 0; h < 2; h++) {
                for (int p = 0; p < 2; p++) {
                    total += cm20[h][p].Load(cm_dir, "commit_gdn20", /*alloc_io=*/false);
                    LmModel& cm = cm20[h][p];
                    Require(cm.in_descs.size() == 77 && cm.out_descs.size() == 15, "commit_gdn20 I/O");
                    cm.inputs[0] = hiai::CreateNDTensorBuffer(cm.in_descs[0]);
                    cm.inputs[1] = hiai::CreateNDTensorBuffer(cm.in_descs[1]);
                    TensorZero(cm.inputs[1]);
                    if (p == 0) {
                        for (size_t o = 0; o < 15; o++) {
                            cm.outputs[o] = hiai::CreateNDTensorBuffer(cm.out_descs[o]);
                            Require(cm.outputs[o] && cm.outputs[o]->GetData(), "cm20 out alloc");
                        }
                    }
                }
            }
            std::printf("INFO verify_fast_commit=ENABLED (2x commit_gdn20 ping-pong + 4T CPU KV/Conv via cann-local-lm)\n");
        }

        if (mode == 2) {
            std::string n0 = "t" + std::to_string(win) + "_half0";
            std::string n1 = "t" + std::to_string(win) + "_half1";
            total += half0.Load(root + "/" + dir_prefix + "-" + n0, n0);
            total += half1.Load(root + "/" + dir_prefix + "-" + n1, n1);
            Require(half0.inputs.size() == 45u && half0.outputs.size() == 90u,
                    "half0 I/O mismatch: in=" + std::to_string(half0.inputs.size()) + " out=" + std::to_string(half0.outputs.size()));
            Require(half1.inputs.size() == 46u && half1.outputs.size() == 91u,
                    "half1 I/O mismatch: in=" + std::to_string(half1.inputs.size()) + " out=" + std::to_string(half1.outputs.size()));
            mask_is_fp16 = (half0.inputs[3]->GetSize() == static_cast<size_t>(win) * kContext * 2u);
            std::printf("INFO verify_mode=TWO_20L_OMC (win=%d %s+%s mask=%s)\n",
                        win, n0.c_str(), n1.c_str(), mask_is_fp16 ? "FP16" : "FP32");
        } else if (mode == 1) {
            total += full40.Load(full_dir, "t16_full40");
            Require(full40.inputs.size() == 85u && full40.outputs.size() == 180u,
                    "t16_full40 I/O mismatch: in=" + std::to_string(full40.inputs.size())
                    + " out=" + std::to_string(full40.outputs.size()));
            mask_is_fp16 = (full40.inputs[3]->GetSize() == 16u * kContext * 2u);
            std::printf("INFO verify_mode=SINGLE_40L_OMC (1x t16_full40.omc = embed16 + 40L + head16, 180 outputs)\n");
        } else {
            total += embed16.Load(root + "/staged-embed16", "embed16");
            Require(embed16.inputs.size() == 1 && embed16.outputs.size() == 1, "embed16 I/O");
            const char* vhead_dir = std::getenv("DFLASH_VHEAD_DIR");
            if (!vhead_dir || !*vhead_dir) vhead_dir = "vopt5-lm_head_accept16";
            total += head16.Load(root + "/" + vhead_dir, "lm_head_accept16");
            Require(head16.inputs.size() == 3 && head16.outputs.size() == 3, "head16 I/O");
            for (int b = 0; b < 10; b++) {
                std::string name = "t16_block" + std::to_string(b);
                std::string dir = root + "/" + dir_prefix + "-" + name;
                total += blk[b].Load(dir, name);
                size_t no = blk[b].outputs.size();
                Require(blk[b].inputs.size() == 13u && (no == 21u || no == 22u),
                        "t16_block I/O mismatch at b=" + std::to_string(b) + " no=" + std::to_string(no));
            }
        }
        commit_parity = 0;
        return total;
    }

    void CpuCommitRange(int b0, int b1, int32_t start, int32_t count,
                        uint16_t* out_feats_interleaved, int feat_row_offset, double& elapsed_ms) {
        auto t0 = Clock::now();
        for (int b = b0; b < b1; b++) {
            for (int l = 0; l < 3; l++) {
                Tensor& conv_t = StateTensor(b, 2 * l);
                uint16_t* c = static_cast<uint16_t*>(conv_t->GetData());
                const uint16_t* proj = static_cast<const uint16_t*>(GdnProjTensor(b, l)->GetData());
                if (count >= 4) {
                    const uint16_t* r0 = proj + static_cast<size_t>(count - 4) * 8192u;
                    const uint16_t* r1 = proj + static_cast<size_t>(count - 3) * 8192u;
                    const uint16_t* r2 = proj + static_cast<size_t>(count - 2) * 8192u;
                    const uint16_t* r3 = proj + static_cast<size_t>(count - 1) * 8192u;
                    for (int ch = 0; ch < 8192; ch++) {
                        uint16_t* dst = c + ch * 4;
                        dst[0] = r0[ch]; dst[1] = r1[ch]; dst[2] = r2[ch]; dst[3] = r3[ch];
                    }
                } else {
                    const int keep = 4 - count;
                    for (int ch = 0; ch < 8192; ch++) {
                        uint16_t* dst = c + ch * 4;
                        for (int j = 0; j < keep; j++) dst[j] = dst[j + count];
                        for (int j = 0; j < count; j++) dst[keep + j] = proj[static_cast<size_t>(j) * 8192u + ch];
                    }
                }
                if (mode == 3 && static_fd_copy) {
                    // Copy ONLY `count` rows of cur_{key,decay,ranks} -> static prev_{key,decay,ranks}
                    // so ZERO NN_Tensor* DMA FDs ever change between rounds (eliminates hiaiserver SMMU remap)!
                    LmModel* pm = PartModel(b);
                    size_t ib = PartInBase(b) + static_cast<size_t>(PartLocalBlk(b)) * 17u + static_cast<size_t>(l) * 5u;
                    size_t ob = PartOutBase(b) + static_cast<size_t>(PartLocalBlk(b)) * 17u + static_cast<size_t>(l) * 5u;
                    const size_t cnt = static_cast<size_t>(count);
                    std::memcpy(pm->inputs[ib + 2u]->GetData(), pm->outputs[ob + 2u]->GetData(), cnt * 2048u * 2u);
                    std::memcpy(pm->inputs[ib + 3u]->GetData(), pm->outputs[ob + 3u]->GetData(), cnt * 32u * 4u);
                    uint8_t* dst_r = static_cast<uint8_t*>(pm->inputs[ib + 4u]->GetData());
                    const uint8_t* src_r = static_cast<const uint8_t*>(pm->outputs[ob + 4u]->GetData());
                    const size_t head_stride = 16u * 128u * 4u;
                    const size_t copy_bytes = cnt * 128u * 4u;
                    for (size_t vh = 0; vh < 32u; vh++) {
                        std::memcpy(dst_r + vh * head_stride, src_r + vh * head_stride, copy_bytes);
                    }
                }
            }
            Tensor& ak_t = StateTensor(b, 6);
            Tensor& av_t = StateTensor(b, 7);
            uint16_t* ak = static_cast<uint16_t*>(ak_t->GetData());
            uint16_t* av = static_cast<uint16_t*>(av_t->GetData());
            const uint16_t* nk = static_cast<const uint16_t*>(AttnKTensor(b)->GetData());
            const uint16_t* nv = static_cast<const uint16_t*>(AttnVTensor(b)->GetData());
            for (int r = 0; r < count; r++) {
                int pos = start + r;
                int page = pos >> 5;
                int off  = pos & 31;
                const uint16_t* sk = nk + static_cast<size_t>(r) * 512u;
                const uint16_t* sv = nv + static_cast<size_t>(r) * 512u;
                size_t pbase = static_cast<size_t>(page) * (32u * 32u * 16u) + static_cast<size_t>(off) * 16u;
                for (int g = 0; g < 32; g++) {
                    std::memcpy(ak + pbase + static_cast<size_t>(g) * (32u * 16u), sk + static_cast<size_t>(g) * 16u, 32u);
                    std::memcpy(av + pbase + static_cast<size_t>(g) * (32u * 16u), sv + static_cast<size_t>(g) * 16u, 32u);
                }
            }
            int f = kT16BlockFeatIdx[b];
            if (out_feats_interleaved && f >= 0) {
                const uint16_t* src = nullptr;
                if (mode == 2) {
                    src = static_cast<const uint16_t*>(
                        ((f < 4) ? half0.outputs[1u + static_cast<size_t>(f)]
                                 : half1.outputs[2u + static_cast<size_t>(f - 4)])->GetData());
                } else if (mode == 1) {
                    src = static_cast<const uint16_t*>(full40.outputs[2u + static_cast<size_t>(f)]->GetData());
                } else {
                    size_t feat_out_idx = (blk[b].outputs.size() == 22u) ? 1u : 0u;
                    src = static_cast<const uint16_t*>(blk[b].outputs[feat_out_idx]->GetData());
                }
                for (int r = 0; r < count; r++) {
                    std::memcpy(out_feats_interleaved + static_cast<size_t>(feat_row_offset + r) * 16384u + static_cast<size_t>(f) * kHidden,
                                src + static_cast<size_t>(r) * kHidden, kHidden * 2u);
                }
            }
        }
        elapsed_ms = Ms(t0, Clock::now());
    }

    void FastCommitAll(int32_t start, int32_t count, uint16_t* out_feats_interleaved,
                       int feat_row_offset, VerifyBreakdown& bd) {
        auto t0 = Clock::now();
        if (out_feats_interleaved && feat_row_offset == 0) {
            std::memset(out_feats_interleaved, 0, 16u * 16384u * 2u);
        }

        double cpu_ms[4] = {0, 0, 0, 0};
        const int ranges[4][2] = {{0, 3}, {3, 6}, {6, 8}, {8, 10}};
        std::thread th[4];
        for (int i = 0; i < 4; i++) {
            th[i] = std::thread([this, &ranges, i, start, count, out_feats_interleaved, feat_row_offset, &cpu_ms]() {
                CpuCommitRange(ranges[i][0], ranges[i][1], start, count, out_feats_interleaved, feat_row_offset, cpu_ms[i]);
            });
        }

        auto tg0 = Clock::now();
        int par = commit_parity;
        if (use_cm30) {
            LmModel& cm = cm30[par];
            LmModel& holder = cm30[0];
            TensorWrite(cm.inputs[0], &count, sizeof(count));
            std::vector<Tensor> in_t(152);
            std::vector<Tensor> out_t(30);
            in_t[0] = cm.inputs[0];
            in_t[1] = cm.inputs[1];
            for (int b = 0; b < 10; b++) {
                for (int l = 0; l < 3; l++) {
                    int g = b * 3 + l;
                    size_t off = 2u + static_cast<size_t>(g) * 5u;
                    in_t[off + 0] = StateTensor(b, 1 + 2 * l);
                    in_t[off + 1] = GdnKTensor(b, l);
                    in_t[off + 2] = GdnDecayTensor(b, l);
                    in_t[off + 3] = GdnBetaTensor(b, l);
                    in_t[off + 4] = GdnRanksTensor(b, l);
                    out_t[g] = holder.outputs[g];
                }
            }
            Require(cm.mgr->Run(in_t, out_t) == hiai::SUCCESS, "commit_gdn30 Run failed");
            double hms = Ms(tg0, Clock::now());
            bd.cm_h0_ms += hms;
            for (int b = 0; b < 10; b++) {
                for (int l = 0; l < 3; l++) {
                    int g = b * 3 + l;
                    std::swap(StateTensor(b, 1 + 2 * l), holder.outputs[g]);
                }
            }
        } else {
            for (int h = 0; h < 2; h++) {
                auto th0 = Clock::now();
                LmModel& cm = cm20[h][par];
                LmModel& holder = cm20[h][0];
                TensorWrite(cm.inputs[0], &count, sizeof(count));
                std::vector<Tensor> in_t(77);
                std::vector<Tensor> out_t(15);
                in_t[0] = cm.inputs[0];
                in_t[1] = cm.inputs[1];
                for (int bi = 0; bi < 5; bi++) {
                    int b = h * 5 + bi;
                    for (int l = 0; l < 3; l++) {
                        int g = bi * 3 + l;
                        size_t off = 2u + static_cast<size_t>(g) * 5u;
                        in_t[off + 0] = StateTensor(b, 1 + 2 * l);
                        in_t[off + 1] = GdnKTensor(b, l);
                        in_t[off + 2] = GdnDecayTensor(b, l);
                        in_t[off + 3] = GdnBetaTensor(b, l);
                        in_t[off + 4] = GdnRanksTensor(b, l);
                        out_t[g] = holder.outputs[g];
                    }
                }
                Require(cm.mgr->Run(in_t, out_t) == hiai::SUCCESS, "commit_gdn20 Run failed");
                double hms = Ms(th0, Clock::now());
                if (h == 0) bd.cm_h0_ms += hms; else bd.cm_h1_ms += hms;
                for (int bi = 0; bi < 5; bi++) {
                    int b = h * 5 + bi;
                    for (int l = 0; l < 3; l++) {
                        int g = bi * 3 + l;
                        std::swap(StateTensor(b, 1 + 2 * l), holder.outputs[g]);
                    }
                }
            }
        }
        commit_parity ^= 1;
        double gdn_ms = Ms(tg0, Clock::now());

        for (int i = 0; i < 4; i++) th[i].join();
        double tot_ms = Ms(t0, Clock::now());
        double max_cpu = std::max({cpu_ms[0], cpu_ms[1], cpu_ms[2], cpu_ms[3]});
        bd.cm_cpu_ms += max_cpu;
        bd.cm_gdn_ms += gdn_ms;
        bd.cm_calls++;
        bd.commit_ms += tot_ms;
    }

    void BuildV7Views() {
        v7_in_p1.resize(74);
        v7_in_p1[0] = part0.outputs[0]; // hidden
        v7_in_p1[1] = part0.inputs[1];  // pos
        v7_in_p1[2] = part0.inputs[2];  // eff
        v7_in_p1[3] = part0.inputs[3];  // mask
        v7_in_p1[4] = part0.inputs[4];  // qlen
        v7_in_p1[5] = part0.inputs[5];  // prev_count
        for (size_t s = 6; s < 74; s++) v7_in_p1[s] = part1.inputs[s];

        v7_in_p2.resize(58);
        v7_in_p2[0] = part1.outputs[0]; // hidden
        v7_in_p2[1] = part0.inputs[0];  // ids
        v7_in_p2[2] = part0.inputs[1];  // pos
        v7_in_p2[3] = part0.inputs[2];  // eff
        v7_in_p2[4] = part0.inputs[3];  // mask
        v7_in_p2[5] = part0.inputs[4];  // qlen
        v7_in_p2[6] = part0.inputs[5];  // prev_count
        for (size_t s = 7; s < 58; s++) v7_in_p2[s] = part2.inputs[s];

        auto buildOutIp = [](const LmModel& part, int n_blocks, size_t in_base, size_t out_base, std::vector<Tensor>& dst) {
            dst = part.outputs;
            for (int bl = 0; bl < n_blocks; bl++) {
                for (int l = 0; l < 3; l++) {
                    size_t off_in  = in_base  + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + 1u;
                    size_t off_out = out_base + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + 1u;
                    dst[off_out] = part.inputs[off_in];
                }
            }
        };
        buildOutIp(part0, 3, 6u, 3u, v7_out_ip[0]);
        buildOutIp(part1, 4, 6u, 3u, v7_out_ip[1]);
        buildOutIp(part2, 3, 7u, 4u, v7_out_ip[2]);
    }

    void StartBgPool() {
        if (bg_pool_started) return;
        bg_stop = false;
        bg_epoch = 0;
        bg_done_cnt.store(4, std::memory_order_relaxed);
        static constexpr int kRanges[4][2] = {{0, 3}, {3, 6}, {6, 8}, {8, 10}};
        for (int i = 0; i < 4; i++) {
            int b0 = kRanges[i][0], b1 = kRanges[i][1];
            bg_th[i] = std::thread([this, i, b0, b1]() {
                uint64_t my_epoch = 0;
                for (;;) {
                    int32_t st = 0, cnt = 0;
                    {
                        std::unique_lock<std::mutex> lk(bg_mu);
                        bg_cv.wait(lk, [this, my_epoch]() { return bg_stop || bg_epoch > my_epoch; });
                        if (bg_stop) return;
                        my_epoch = bg_epoch;
                        st = bg_start;
                        cnt = bg_count;
                    }
                    CpuCommitRange(b0, b1, st, cnt, nullptr, 0, bg_cpu_ms[i]);
                    if (bg_done_cnt.fetch_add(1, std::memory_order_acq_rel) == 3) {
                        std::lock_guard<std::mutex> lk(bg_mu);
                        bg_done_cv.notify_one();
                    }
                }
            });
        }
        bg_pool_started = true;
    }

    void StopBgPool() {
        WaitBgCommit(nullptr);
        if (!bg_pool_started) return;
        {
            std::lock_guard<std::mutex> lk(bg_mu);
            bg_stop = true;
        }
        bg_cv.notify_all();
        for (int i = 0; i < 4; i++) {
            if (bg_th[i].joinable()) bg_th[i].join();
        }
        bg_pool_started = false;
    }

    void WaitBgCommit(VerifyBreakdown* bd = nullptr) {
        if (!bg_active) return;
        auto tw0 = Clock::now();
        if (bg_done_cnt.load(std::memory_order_acquire) < 4) {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_done_cv.wait(lk, [this]() { return bg_done_cnt.load(std::memory_order_acquire) == 4; });
        }
        double wait_ms = Ms(tw0, Clock::now());
        bg_active = false;
        if (bd) {
            double max_cpu = std::max({bg_cpu_ms[0], bg_cpu_ms[1], bg_cpu_ms[2], bg_cpu_ms[3]});
            bd->cm_cpu_ms += max_cpu;
            bd->commit_ms += wait_ms;
            bd->cm_calls++;
        }
    }

    void ResetInlineState() {
        WaitBgCommit(nullptr);
        inline_prev_count = 0;
    }

    void CopyFeatsV7(int32_t count, uint16_t* out_feats_interleaved, int feat_row_offset) const {
        if (!out_feats_interleaved) return;
        // GE deduplicates feat_L11 == part0.outputs[0] and feat_L27 == part1.outputs[0].
        // Only write rows [0..count-1] directly into dinc new_ctx (unused rows stay finite, never read by DraftCacheWrite).
        const Tensor* fts[8] = {
            &part0.outputs[1], &part0.outputs[2], &part0.outputs[0],
            &part1.outputs[1], &part1.outputs[2], &part1.outputs[0],
            &part2.outputs[2], &part2.outputs[3]
        };
        for (int f = 0; f < 8; f++) {
            const uint16_t* src = static_cast<const uint16_t*>((*fts[f])->GetData());
            for (int r = 0; r < count; r++) {
                std::memcpy(out_feats_interleaved + static_cast<size_t>(feat_row_offset + r) * 16384u + static_cast<size_t>(f) * kHidden,
                            src + static_cast<size_t>(r) * kHidden, kHidden * 2u);
            }
        }
    }

    void LaunchBgCommitV7(int32_t start, int32_t count) {
        bg_done_cnt.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(bg_mu);
            bg_start = start;
            bg_count = count;
            bg_epoch++;
        }
        bg_active = true;
        bg_cv.notify_all();
    }

    void RunPartV7(int part_idx, LmModel& part, const std::vector<Tensor>& in_t, int n_blocks, size_t in_base, size_t out_base) {
        if (inline_state_ip_mode != 0) {
            hiai::Status st = part.mgr->Run(in_t, v7_out_ip[part_idx]);
            if (st == hiai::SUCCESS) {
                if (inline_state_ip_mode == -1) {
                    inline_state_ip_mode = 1;
                    std::printf("INFO verify_gdn_state_mode=INPLACE (zero 30MiB GDN state swap via cann-local-lm)\n");
                }
                return;
            }
            std::printf("INFO verify_gdn_state_mode=INPLACE_FAILED(st=%d) -> fallback to SWAP\n", static_cast<int>(st));
            inline_state_ip_mode = 0;
        }
        Require(part.mgr->Run(in_t, part.outputs) == hiai::SUCCESS, "partV7 Run failed");
        for (int bl = 0; bl < n_blocks; bl++) {
            for (int l = 0; l < 3; l++) {
                size_t off_in  = in_base  + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + 1u;
                size_t off_out = out_base + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + 1u;
                std::swap(part.inputs[off_in], part.outputs[off_out]);
            }
        }
        BuildV7Views();
    }

    void SwapPrevCurGdnV7() {
        auto swapPart = [](LmModel& part, std::vector<Tensor>& out_ip, int n_blocks, size_t in_base, size_t out_base) {
            for (int bl = 0; bl < n_blocks; bl++) {
                for (int l = 0; l < 3; l++) {
                    for (size_t k = 2u; k <= 4u; k++) { // key, decay, ranks
                        size_t off_in  = in_base  + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + k;
                        size_t off_out = out_base + static_cast<size_t>(bl) * 17u + static_cast<size_t>(l) * 5u + k;
                        std::swap(part.inputs[off_in], part.outputs[off_out]);
                        out_ip[off_out] = part.outputs[off_out];
                    }
                }
            }
        };
        swapPart(part0, v7_out_ip[0], 3, 6u, 3u);
        swapPart(part1, v7_out_ip[1], 4, 6u, 3u);
        swapPart(part2, v7_out_ip[2], 3, 7u, 4u);
        for (size_t s = 6; s < 74; s++) v7_in_p1[s] = part1.inputs[s];
        for (size_t s = 7; s < 58; s++) v7_in_p2[s] = part2.inputs[s];
    }

    void RunVerifyStep(
        const int32_t* ids,
        const int32_t* pos,
        int16_t eff,
        const void* mask_buf,
        int64_t qlen,
        int32_t& out_consumed,
        int32_t& out_following,
        uint16_t* out_feats_interleaved,
        int feat_row_offset,
        VerifyBreakdown& bd
    ) {
        if (mode == 3) {
            // Join background 4T Conv+KV commit launched during previous round's 6L Draft (~0.00 ms wait!)
            WaitBgCommit(&bd);

            auto tc0 = Clock::now();
            size_t id_bytes = 16u * 4u;
            size_t mask_bytes = 16u * kContext * (mask_is_fp16 ? 2u : 4u);
            int32_t pcnt = inline_prev_count;
            TensorWrite(part0.inputs[0], ids, id_bytes);
            TensorWrite(part0.inputs[1], pos, id_bytes);
            TensorWrite(part0.inputs[2], &eff, 2u);
            if (mask_buf != part0.inputs[3]->GetData()) {
                TensorWrite(part0.inputs[3], mask_buf, mask_bytes);
            }
            TensorWrite(part0.inputs[4], &qlen, 8u);
            TensorWrite(part0.inputs[5], &pcnt, 4u);
            bd.copy_ms += Ms(tc0, Clock::now());

            auto tb0 = Clock::now();
            RunPartV7(0, part0, part0.inputs, 3, 6u, 3u);
            auto tb1 = Clock::now();
            RunPartV7(1, part1, v7_in_p1, 4, 6u, 3u);
            auto tb2 = Clock::now();
            RunPartV7(2, part2, v7_in_p2, 3, 7u, 4u);
            auto tb3 = Clock::now();

            double p0ms = Ms(tb0, tb1);
            double p1ms = Ms(tb1, tb2);
            double p2ms = Ms(tb2, tb3);
            bd.blocks_ms += (p0ms + p1ms + p2ms);
            bd.block_each_ms[0] += p0ms;
            bd.block_each_ms[1] += p1ms;
            bd.block_each_ms[2] += p2ms;

            TensorRead(part2.outputs[0], &out_consumed, 4u);
            TensorRead(part2.outputs[1], &out_following, 4u);
            Require(out_consumed >= 1 && out_consumed <= eff, "Invalid verify consumed count");

            // Synchronously copy ONLY the 8 feature planes (consumed rows, ~130 KB -> direct into dinc new_ctx!)
            auto tcf0 = Clock::now();
            CopyFeatsV7(out_consumed, out_feats_interleaved, feat_row_offset);
            if (!static_fd_copy) SwapPrevCurGdnV7();
            inline_prev_count = out_consumed;
            if (sync_cpu_commit) {
                LaunchBgCommitV7(pos[0], out_consumed);
                WaitBgCommit(&bd);
            } else {
                LaunchBgCommitV7(pos[0], out_consumed);
                bd.commit_ms += Ms(tcf0, Clock::now());
            }
            return;
        }
        if (mode == 2) {
            auto tc0 = Clock::now();
            size_t id_bytes = static_cast<size_t>(win) * 4u;
            size_t mask_bytes = static_cast<size_t>(win) * kContext * (mask_is_fp16 ? 2u : 4u);
            TensorWrite(half0.inputs[0], ids, id_bytes);
            TensorWrite(half0.inputs[1], pos, id_bytes);
            TensorWrite(half0.inputs[2], &eff, 2u);
            TensorWrite(half0.inputs[3], mask_buf, mask_bytes);
            TensorWrite(half0.inputs[4], &qlen, 8u);
            bd.copy_ms += Ms(tc0, Clock::now());

            auto tb0 = Clock::now();
            half0.Run();
            auto tb1 = Clock::now();
            std::vector<Tensor> in_h1(46);
            in_h1[0] = half0.outputs[0];
            in_h1[1] = half0.inputs[0];
            in_h1[2] = half0.inputs[1];
            in_h1[3] = half0.inputs[2];
            in_h1[4] = half0.inputs[3];
            in_h1[5] = half0.inputs[4];
            for (size_t s = 6; s < 46; s++) in_h1[s] = half1.inputs[s];
            Require(half1.mgr->Run(in_h1, half1.outputs) == hiai::SUCCESS, "half1 Run failed");
            auto tb2 = Clock::now();
            double h0ms = Ms(tb0, tb1);
            double h1ms = Ms(tb1, tb2);
            bd.blocks_ms += (h0ms + h1ms);
            bd.block_each_ms[0] += h0ms;
            bd.block_each_ms[1] += h1ms;

            TensorRead(half1.outputs[0], &out_consumed, 4u);
            TensorRead(half1.outputs[1], &out_following, 4u);
            Require(out_consumed >= 1 && out_consumed <= eff, "Invalid verify consumed count");
            FastCommitAll(pos[0], out_consumed, out_feats_interleaved, feat_row_offset, bd);
            return;
        }
        if (mode == 1) {
            auto tc0 = Clock::now();
            TensorWrite(full40.inputs[0], ids, 64u);
            TensorWrite(full40.inputs[1], pos, 64u);
            TensorWrite(full40.inputs[2], &eff, 2u);
            TensorWrite(full40.inputs[3], mask_buf, 16u * kContext * (mask_is_fp16 ? 2u : 4u));
            TensorWrite(full40.inputs[4], &qlen, 8u);
            bd.copy_ms += Ms(tc0, Clock::now());

            auto tb0 = Clock::now();
            full40.Run();
            double bms = Ms(tb0, Clock::now());
            bd.blocks_ms += bms;
            bd.block_each_ms[0] += bms;

            TensorRead(full40.outputs[0], &out_consumed, 4u);
            TensorRead(full40.outputs[1], &out_following, 4u);
            Require(out_consumed >= 1 && out_consumed <= eff, "Invalid verify consumed count");
            FastCommitAll(pos[0], out_consumed, out_feats_interleaved, feat_row_offset, bd);
            return;
        }

        auto t0 = Clock::now();
        TensorWrite(embed16.inputs[0], ids, 64u);
        embed16.Run();
        auto t1 = Clock::now();
        bd.embed_ms += Ms(t0, t1);

        auto tc0 = Clock::now();
        TensorWrite(blk[0].inputs[1], pos, 64u);
        TensorWrite(blk[0].inputs[2], &eff, 2u);
        TensorWrite(blk[0].inputs[3], mask_buf, 16u * kContext * sizeof(float));
        TensorWrite(blk[0].inputs[4], &qlen, 8u);
        bd.copy_ms += Ms(tc0, Clock::now());

        for (int b = 0; b < 10; b++) {
            LmModel& m = blk[b];
            std::vector<Tensor> in_t(13);
            in_t[0] = (b == 0) ? embed16.outputs[0] : blk[b - 1].outputs[0];
            in_t[1] = blk[0].inputs[1];
            in_t[2] = blk[0].inputs[2];
            in_t[3] = blk[0].inputs[3];
            in_t[4] = blk[0].inputs[4];
            for (int s = 5; s < 13; s++) in_t[s] = m.inputs[s];

            auto tb0 = Clock::now();
            Require(m.mgr->Run(in_t, m.outputs) == hiai::SUCCESS, "t16_block Run failed at " + std::to_string(b));
            double bms = Ms(tb0, Clock::now());
            bd.blocks_ms += bms;
            bd.block_each_ms[b] += bms;
        }

        auto th0 = Clock::now();
        TensorWrite(head16.inputs[1], ids, 64u);
        TensorWrite(head16.inputs[2], &eff, 2u);
        std::vector<Tensor> in_h = { blk[9].outputs[0], head16.inputs[1], head16.inputs[2] };
        Require(head16.mgr->Run(in_h, head16.outputs) == hiai::SUCCESS, "head16 Run failed");
        TensorRead(head16.outputs[0], &out_consumed, 4u);
        TensorRead(head16.outputs[1], &out_following, 4u);
        bd.head_ms += Ms(th0, Clock::now());

        Require(out_consumed >= 1 && out_consumed <= eff, "Invalid verify consumed count");
        FastCommitAll(pos[0], out_consumed, out_feats_interleaved, feat_row_offset, bd);
    }

    // Unified speculative verify for 1 round (supports BOTH W=16 single-shot AND W=8 Early-Stop Multi-Window!)
    void RunSpeculativeRound(
        int32_t anchor,
        const int32_t dtop[16],
        int32_t cur_pos,
        int eff_len,
        int max_emit_more,
        float* mask_f32_buf,
        uint16_t* mask_f16_buf,
        uint16_t* ctx_chunk,
        std::vector<int32_t>& emitted,
        bool check_eos,
        bool& hit_eos,
        int& out_total_consumed,
        int& out_total_accepted,
        int32_t& out_next_anchor,
        int& out_win_calls,
        VerifyBreakdown& bd
    ) {
        auto runWin = [&](int offset, int wlen, int32_t w_anchor, int32_t& cons, int32_t& foll) {
            int32_t blk_ids[16] = {};
            int32_t blk_pos[16] = {};
            blk_ids[0] = w_anchor;
            for (int i = 1; i < win; i++) blk_ids[i] = (i < wlen) ? dtop[offset + i] : 0;
            for (int i = 0; i < win; i++) blk_pos[i] = cur_pos + offset + i;
            const void* mptr = nullptr;
            if (mask_is_fp16) {
                uint16_t* mdst = (mode == 3) ? static_cast<uint16_t*>(part0.inputs[3]->GetData()) : mask_f16_buf;
                BuildVerifyMaskFP16(mdst, win, cur_pos + offset, wlen);
                mptr = mdst;
            } else {
                BuildT16Mask(mask_f32_buf, cur_pos + offset, wlen);
                mptr = mask_f32_buf;
            }
            RunVerifyStep(blk_ids, blk_pos, static_cast<int16_t>(wlen), mptr,
                          static_cast<int64_t>(cur_pos + offset + wlen), cons, foll,
                          ctx_chunk, offset, bd);
        };

        out_win_calls = 0;
        int w1_len = std::min(eff_len, win);
        int32_t c1 = 0, f1 = 0;
        runWin(0, w1_len, anchor, c1, f1);
        out_win_calls = 1;

        int acc1 = c1 - 1;
        int emitted_this_round = 0;
        for (int i = 1; i <= acc1 && emitted_this_round < max_emit_more; i++) {
            emitted.push_back(dtop[i]);
            emitted_this_round++;
            if (check_eos && IsEosToken(dtop[i])) { hit_eos = true; break; }
        }
        if (!hit_eos && emitted_this_round < max_emit_more) {
            emitted.push_back(f1);
            emitted_this_round++;
            if (check_eos && IsEosToken(f1)) hit_eos = true;
        }

        // Lossless T=8 Early-Stop Multi-Window:
        // Only run Window 2 when win==8 AND all 8 tokens accepted AND f1==dtop[8] AND more tokens needed!
        if (win == 8 && c1 == 8 && eff_len > 8 && !hit_eos && emitted_this_round < max_emit_more && f1 == dtop[8]) {
            int rem_emit = max_emit_more - emitted_this_round;
            int w2_len = std::min(eff_len - 8, rem_emit);
            int32_t c2 = 0, f2 = 0;
            runWin(8, w2_len, dtop[8], c2, f2);
            out_win_calls = 2;

            int acc2 = c2 - 1;
            for (int i = 1; i <= acc2 && emitted_this_round < max_emit_more; i++) {
                emitted.push_back(dtop[8 + i]);
                emitted_this_round++;
                if (check_eos && IsEosToken(dtop[8 + i])) { hit_eos = true; break; }
            }
            if (!hit_eos && emitted_this_round < max_emit_more) {
                emitted.push_back(f2);
                emitted_this_round++;
                if (check_eos && IsEosToken(f2)) hit_eos = true;
            }
            out_total_consumed = 8 + c2;
            out_total_accepted = 8 + acc2; // dtop[1..7] + dtop[8] + dtop[9..8+acc2]
            out_next_anchor = f2;
        } else {
            out_total_consumed = c1;
            out_total_accepted = acc1;
            out_next_anchor = f1;
        }
    }

    void Unload() {
        StopBgPool();
        v7_in_p1.clear();
        v7_in_p2.clear();
        for (int i = 0; i < 3; i++) v7_out_ip[i].clear();
        if (mode == 3) {
            part2.Unload();
            part1.Unload();
            part0.Unload();
            return;
        }
        if (mode == 2) {
            half1.Unload();
            half0.Unload();
        } else if (mode == 1) {
            full40.Unload();
        } else {
            for (int b = 9; b >= 0; b--) blk[b].Unload();
            head16.Unload();
            embed16.Unload();
        }
        if (use_cm30) {
            for (int p = 0; p < 2; p++) cm30[p].Unload();
        } else {
            for (int h = 0; h < 2; h++) {
                for (int p = 0; p < 2; p++) cm20[h][p].Unload();
            }
        }
    }
};

// Draft KV execution via cann-local-lm: auto-probe INPLACE (zero copyFull), fallback to SWAP
void RunDraftStep(LmModel& dinc, const size_t di_cache[12], std::vector<Tensor>& dinc_out_ip, int& kv_mode) {
    if (kv_mode != 0) {
        if (dinc_out_ip.size() != 13u) {
            dinc_out_ip.resize(13);
            dinc_out_ip[0] = dinc.outputs[0];
            for (size_t c = 0; c < 12; c++) dinc_out_ip[1 + c] = dinc.inputs[di_cache[c]];
        }
        hiai::Status st = dinc.mgr->Run(dinc.inputs, dinc_out_ip);
        if (st == hiai::SUCCESS) {
            if (kv_mode == -1) {
                kv_mode = 1;
                std::printf("INFO draft_kv_mode=INPLACE (0 CPU copy + 0 NPU copyFull via cann-local-lm)\n");
            }
            return;
        }
        std::printf("INFO draft_kv_mode=INPLACE_FAILED(st=%d) -> fallback to SWAP\n", static_cast<int>(st));
        kv_mode = 0;
    }
    dinc.Run();
    for (size_t c = 0; c < 12; c++) {
        std::swap(dinc.inputs[di_cache[c]], dinc.outputs[1 + c]);
    }
}

bool FileExists(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

void EnsureDir(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return;
    Require(mkdir(path.c_str(), 0755) == 0 || errno == EEXIST, "mkdir failed: " + path);
}

// IsEosToken defined above StagedT16Verify

struct EvalResultHeader {
    uint32_t q_idx;
    uint32_t plen;
    uint32_t n_emitted;
    uint32_t rounds;
    uint32_t proposals;
    uint32_t accepted;
    uint32_t hit_eos;
    uint32_t reserved;
    double prefill_ms;
    double draft_prime_ms;
    double draft_loop_ms;
    double verify_loop_ms;
    double total_loop_ms;
};

int RunEvalBatch(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s eval-batch <board_root> <batch_prompts.bin> <out_dir> <max_gen=1024> [verify_prefix=vopt5d] [batch_size=35] [start_idx=0] [end_idx=-1]\n", argv[0]);
        return 2;
    }
    const std::string board_root    = argv[2];
    const std::string batch_bin     = argv[3];
    const std::string out_dir       = argv[4];
    const int max_gen_arg           = std::atoi(argv[5]);
    const std::string verify_prefix = (argc >= 7) ? argv[6] : "vopt5d";
    const int batch_size            = (argc >= 8) ? std::atoi(argv[7]) : 35;
    const int start_idx_arg         = (argc >= 9) ? std::atoi(argv[8]) : 0;
    const int end_idx_arg           = (argc >= 10) ? std::atoi(argv[9]) : -1;
    Require(max_gen_arg >= 2 && max_gen_arg <= kContext, "eval-batch max_gen out of range");
    Require(batch_size >= 1 && batch_size <= 200, "eval-batch batch_size out of range");

    // Read batch_prompts.bin: uint32 N, then N * (uint32 plen, int32 tokens[plen])
    std::vector<std::vector<int32_t>> prompts;
    {
        std::ifstream pf(batch_bin, std::ios::binary);
        Require(static_cast<bool>(pf), "open batch_prompts.bin: " + batch_bin);
        uint32_t n_items = 0;
        Require(static_cast<bool>(pf.read(reinterpret_cast<char*>(&n_items), 4)), "read n_items");
        Require(n_items > 0 && n_items <= 10000, "invalid n_items");
        prompts.resize(n_items);
        for (uint32_t i = 0; i < n_items; i++) {
            uint32_t plen = 0;
            Require(static_cast<bool>(pf.read(reinterpret_cast<char*>(&plen), 4)), "read plen");
            Require(plen >= 1 && plen <= static_cast<uint32_t>(kContext - 16), "plen out of range");
            prompts[i].resize(plen);
            Require(static_cast<bool>(pf.read(reinterpret_cast<char*>(prompts[i].data()), plen * sizeof(int32_t))), "read prompt tokens");
        }
    }
    const int total_items = static_cast<int>(prompts.size());
    const int start_idx = std::max(0, start_idx_arg);
    const int end_idx = (end_idx_arg < 0 || end_idx_arg > total_items) ? total_items : end_idx_arg;
    Require(start_idx < end_idx, "empty eval range");

    EnsureDir(out_dir);
    const std::string snap_dir = out_dir + "/snap_tmp";
    const std::string qout_dir = out_dir + "/q_out";
    EnsureDir(snap_dir);
    EnsureDir(qout_dir);

    std::printf("ENGINE cann-local-lm eval-batch (total=%d range=[%d,%d) max_gen=%d batch_size=%d verify=%s)\n",
                total_items, start_idx, end_idx, max_gen_arg, batch_size, verify_prefix.c_str());

    CpuEmbed ce;
    ce.InitAuto(board_root);

    std::vector<uint16_t> rope_cos((kContext + 32u) * 128u);
    std::vector<uint16_t> rope_sin((kContext + 32u) * 128u);
    BuildDraftRope(rope_cos.data(), rope_sin.data(), kContext + 32);
    uint16_t mask_emb[kHidden];
    ce.LookupRow(248077, mask_emb);

    // Load 6L Draft ONCE at startup (stays resident across all micro-batches)
    const char* draft_dir_env = std::getenv("DFLASH_DRAFT_DIR");
    std::string draft_dir = (draft_dir_env && *draft_dir_env) ? draft_dir_env : "draft6-fast-v4";
    const char* dhead_dir_env = std::getenv("DFLASH_DHEAD_DIR");
    std::string dhead_dir = (dhead_dir_env && *dhead_dir_env) ? dhead_dir_env : "vopt5-draft-w4-head";

    LmModel dinc, dhead;
    auto df_load_t0 = Clock::now();
    double dinc_load_ms = dinc.Load(board_root + "/" + draft_dir, "draft6_inc");
    double dhead_load_ms = dhead.Load(board_root + "/" + dhead_dir, "draft_w4_head");
    double df_load_ms = Ms(df_load_t0, Clock::now());
    Require(dinc.inputs.size() == 21 && dinc.outputs.size() == 13, "draft6_inc I/O");
    Require(dhead.inputs.size() == 1 && dhead.outputs.size() == 1, "draft_w4_head I/O");
    std::printf("DRAFT_LOAD_MS %.3f (dir=%s dinc=%.3f dhead=%.3f)\n", df_load_ms, draft_dir.c_str(), dinc_load_ms, dhead_load_ms);

    size_t di_new_ctx   = dinc.FindInput("new_ctx");
    size_t di_noise_emb = dinc.FindInput("noise_emb");
    size_t di_ctx_cos   = dinc.FindInput("ctx_cos");
    size_t di_ctx_sin   = dinc.FindInput("ctx_sin");
    size_t di_noise_cos = dinc.FindInput("noise_cos");
    size_t di_noise_sin = dinc.FindInput("noise_sin");
    size_t di_ctx_start = dinc.FindInput("ctx_start");
    size_t di_ctx_valid = dinc.FindInput("ctx_valid");
    size_t di_total_ctx = dinc.FindInput("total_ctx");
    size_t di_cache[12];
    for (int l = 0; l < 6; l++) {
        di_cache[2 * l + 0] = dinc.FindInput("kc" + std::to_string(l));
        di_cache[2 * l + 1] = dinc.FindInput("vc" + std::to_string(l));
    }

    const char* t64_pref_env = std::getenv("DFLASH_T64_PREFIX");
    std::string t64_prefix = (t64_pref_env && *t64_pref_env) ? t64_pref_env : "t64p";
    const char* t64_blk_env = std::getenv("DFLASH_T64_BLOCKS");
    int t64_nblk = (t64_blk_env && *t64_blk_env) ? std::atoi(t64_blk_env) : 5;

    std::vector<float> mask64_buf(64u * kContext);
    std::vector<float> mask16_buf(16u * kContext);
    std::vector<uint16_t> mask16_f16(16u * kContext);
    std::vector<uint16_t> ctx_chunk(16u * 16384u);

    int draft_kv_mode = -1;
    std::vector<Tensor> dinc_out_ip;
    std::vector<Tensor> in_dh = { dinc.outputs[0] };
    uint16_t* di_noise_ptr = static_cast<uint16_t*>(dinc.inputs[di_noise_emb]->GetData());
    uint16_t* di_ctx_ptr   = static_cast<uint16_t*>(dinc.inputs[di_new_ctx]->GetData());
    for (int r = 1; r < 16; r++) std::memcpy(di_noise_ptr + static_cast<size_t>(r) * kHidden, mask_emb, kHidden * 2u);
    int batch_num = 0;
    auto all_t0 = Clock::now();
    size_t done_count = 0, total_emitted_all = 0, total_rounds_all = 0, total_accepted_all = 0, total_proposals_all = 0;
    double total_prefill_ms_all = 0.0, total_prime_ms_all = 0.0, total_loop_ms_all = 0.0;

    for (int bstart = start_idx; bstart < end_idx; bstart += batch_size) {
        int bend = std::min(bstart + batch_size, end_idx);
        std::vector<int> todo;
        for (int q = bstart; q < bend; q++) {
            if (!FileExists(qout_dir + "/q" + std::to_string(q) + ".bin")) {
                todo.push_back(q);
            }
        }
        if (todo.empty()) {
            std::printf("BATCH %d [%d..%d): all done, skipping\n", batch_num++, bstart, bend);
            continue;
        }
        std::printf("BATCH %d [%d..%d): running %zu items\n", batch_num, bstart, bend, todo.size());

        // -----------------------------------------------------------------
        // Phase A: Load T64 Prefill ONCE, prefill all `todo` items -> sparse snapshots
        // -----------------------------------------------------------------
        {
            StagedT64Prefill t64;
            double t64_load_ms = t64.Load(board_root, t64_prefix, t64_nblk);
            std::printf("BATCH %d T64_LOAD_MS %.2f (mem_avail_mb=%.1f)\n",
                        batch_num, t64_load_ms, static_cast<double>(ReadMemAvailableKb()) / 1024.0);
            int nstates_blk = 2 * t64.lpb;

            for (int q : todo) {
                const auto& tok = prompts[q];
                const uint32_t plen = static_cast<uint32_t>(tok.size());
                const uint32_t used_pages = (plen + 31u) / 32u;
                const int nchunks = static_cast<int>((plen + 63u) / 64u);

                t64.ZeroStates();
                std::vector<uint16_t> feat_planes(8u * plen * kHidden);
                T64Breakdown q_bd;
                int32_t first_token = -1;

                auto pf0 = Clock::now();
                for (int c = 0; c < nchunks; c++) {
                    int32_t st = c * 64;
                    int32_t vl = std::min<int32_t>(64, static_cast<int32_t>(plen) - st);
                    t64.RunChunk(ce, tok.data() + st, st, vl, mask64_buf.data(),
                                 feat_planes.data(), (c == nchunks - 1 ? &first_token : nullptr),
                                 q_bd, plen);
                }
                double q_prefill_ms = Ms(pf0, Clock::now());

                // Interleave feat_planes [8, plen, 2048] -> [plen, 16384]
                std::vector<uint16_t> pfeats(static_cast<size_t>(plen) * 16384u);
                for (int f = 0; f < 8; f++) {
                    const uint16_t* plane = feat_planes.data() + static_cast<size_t>(f) * plen * kHidden;
                    for (uint32_t t = 0; t < plen; t++) {
                        std::memcpy(pfeats.data() + static_cast<size_t>(t) * 16384u + static_cast<size_t>(f) * kHidden,
                                    plane + static_cast<size_t>(t) * kHidden, kHidden * 2u);
                    }
                }
                feat_planes.clear();
                feat_planes.shrink_to_fit();

                // Save sparse snapshot
                std::string spath = snap_dir + "/q" + std::to_string(q) + ".bin";
                std::ofstream sf(spath, std::ios::binary);
                Require(static_cast<bool>(sf), "open snapshot write: " + spath);
                uint32_t hdr[4] = { static_cast<uint32_t>(q), plen, static_cast<uint32_t>(first_token), used_pages };
                sf.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                sf.write(reinterpret_cast<const char*>(&q_prefill_ms), sizeof(q_prefill_ms));
                for (int b = 0; b < t64.nblk; b++) {
                    for (int s = 0; s < nstates_blk; s++) {
                        int layer_in_blk = s / 2;
                        const Tensor& st = t64.blk[b].inputs[t64.in_state[b][s]];
                        size_t nbytes = (layer_in_blk % 4 == 3)
                            ? (static_cast<size_t>(used_pages) * 32u * 32u * 16u * 2u)
                            : st->GetSize();
                        Require(nbytes <= st->GetSize(), "sparse snapshot size overflow");
                        sf.write(static_cast<const char*>(st->GetData()), static_cast<std::streamsize>(nbytes));
                    }
                }
                sf.write(reinterpret_cast<const char*>(pfeats.data()),
                         static_cast<std::streamsize>(pfeats.size() * sizeof(uint16_t)));
                Require(static_cast<bool>(sf), "snapshot write failed: " + spath);
                std::printf("PREFILL_Q idx=%03d plen=%4u chunks=%2d first=%6d prefill_ms=%.2f\n",
                            q, plen, nchunks, first_token, q_prefill_ms);
            }
            auto unl0 = Clock::now();
            t64.Unload();
            size_t mem_post_kb = WaitMemAvailableKb(20000u * 1024u, 5000);
            std::printf("BATCH %d T64_UNLOAD_MS %.2f (mem_post_mb=%.1f)\n",
                        batch_num, Ms(unl0, Clock::now()), static_cast<double>(mem_post_kb) / 1024.0);
        }

        // -----------------------------------------------------------------
        // Phase B: Load T16 Verify ONCE, run Draft Prime + DFlash loop for all `todo` items
        // -----------------------------------------------------------------
        {
            StagedT16Verify verify;
            double vload_ms = verify.Load(board_root, verify_prefix);
            std::printf("BATCH %d VERIFY_LOAD_MS %.2f (mem_avail_mb=%.1f)\n",
                        batch_num, vload_ms, static_cast<double>(ReadMemAvailableKb()) / 1024.0);

            for (int q : todo) {
                std::string spath = snap_dir + "/q" + std::to_string(q) + ".bin";
                uint32_t hdr[4] = {};
                double q_prefill_ms = 0.0;
                std::vector<uint16_t> pfeats;
                {
                    std::ifstream sf(spath, std::ios::binary);
                    Require(static_cast<bool>(sf), "open snapshot read: " + spath);
                    Require(static_cast<bool>(sf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))), "read snap hdr");
                    Require(static_cast<bool>(sf.read(reinterpret_cast<char*>(&q_prefill_ms), sizeof(q_prefill_ms))), "read snap ms");
                    Require(hdr[0] == static_cast<uint32_t>(q), "snap q_idx mismatch");
                    uint32_t plen = hdr[1];
                    uint32_t used_pages = hdr[3];
                    verify.ResetInlineState();
                    for (int b = 0; b < 10; b++) {
                        for (int s = 0; s < 8; s++) {
                            const Tensor& dst = verify.StateTensor(b, s);
                            if (s >= 6) {
                                TensorZero(dst);
                                size_t nbytes = static_cast<size_t>(used_pages) * 32u * 32u * 16u * 2u;
                                Require(static_cast<bool>(sf.read(static_cast<char*>(dst->GetData()), static_cast<std::streamsize>(nbytes))), "read snap kv");
                            } else {
                                Require(static_cast<bool>(sf.read(static_cast<char*>(dst->GetData()), static_cast<std::streamsize>(dst->GetSize()))), "read snap gdn");
                            }
                            dst->SetCacheStatus(0);
                        }
                    }
                    pfeats.resize(static_cast<size_t>(plen) * 16384u);
                    Require(static_cast<bool>(sf.read(reinterpret_cast<char*>(pfeats.data()),
                                                      static_cast<std::streamsize>(pfeats.size() * sizeof(uint16_t)))), "read snap feats");
                }
                const uint32_t plen = hdr[1];
                const int32_t first_token = static_cast<int32_t>(hdr[2]);
                const int q_max_gen = std::min(max_gen_arg, kContext - 16 - static_cast<int>(plen));

                std::vector<int32_t> emitted;
                emitted.reserve(static_cast<size_t>(std::max(1, q_max_gen) + 16));
                emitted.push_back(first_token);

                double draft_prime_ms = 0.0, sum_draft_ms = 0.0, sum_verify_ms = 0.0, loop_ms = 0.0;
                int rounds = 0, proposals = 0, accepted_sum = 0;
                bool hit_eos = IsEosToken(first_token);

                if (!hit_eos && q_max_gen > 1) {
                    // Draft Prime for arbitrary plen
                    for (size_t c = 0; c < 12; c++) {
                        TensorZero(dinc.inputs[di_cache[c]]);
                        dinc.inputs[di_cache[c]]->SetCacheStatus(0);
                    }
                    const int n_dchunks = static_cast<int>((plen + 15u) / 16u);
                    auto pr0 = Clock::now();
                    for (int dc = 0; dc < n_dchunks; dc++) {
                        int32_t st = dc * 16;
                        int32_t vl = std::min<int32_t>(16, static_cast<int32_t>(plen) - st);
                        int32_t tot = st + vl;
                        if (vl < 16) std::memset(di_ctx_ptr, 0, 16u * 16384u * 2u);
                        std::memcpy(di_ctx_ptr, pfeats.data() + static_cast<size_t>(st) * 16384u,
                                    static_cast<size_t>(vl) * 16384u * 2u);
                        if (dc == n_dchunks - 1) ce.LookupRow(first_token, di_noise_ptr);
                        else std::memset(di_noise_ptr, 0, kHidden * 2u);

                        TensorWrite(dinc.inputs[di_ctx_cos],   rope_cos.data() + static_cast<size_t>(st) * 128u, 16u * 128u * 2u);
                        TensorWrite(dinc.inputs[di_ctx_sin],   rope_sin.data() + static_cast<size_t>(st) * 128u, 16u * 128u * 2u);
                        TensorWrite(dinc.inputs[di_noise_cos], rope_cos.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
                        TensorWrite(dinc.inputs[di_noise_sin], rope_sin.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
                        TensorWrite(dinc.inputs[di_ctx_start], &st, 4u);
                        TensorWrite(dinc.inputs[di_ctx_valid], &vl, 4u);
                        TensorWrite(dinc.inputs[di_total_ctx], &tot, 4u);
                        RunDraftStep(dinc, di_cache, dinc_out_ip, draft_kv_mode);
                    }
                    draft_prime_ms = Ms(pr0, Clock::now());
                    pfeats.clear();
                    pfeats.shrink_to_fit();

                    int32_t anchor = first_token;
                    int32_t cur_pos = static_cast<int32_t>(plen);
                    int32_t pending_start = cur_pos, pending_valid = 0;
                    VerifyBreakdown q_vbd;
                    uint16_t* round_ctx_dst = (verify.mode == 3) ? di_ctx_ptr : ctx_chunk.data();

                    auto lp0 = Clock::now();
                    while (!hit_eos && static_cast<int>(emitted.size()) < q_max_gen && cur_pos <= kContext - 16) {
                        int rem = q_max_gen - static_cast<int>(emitted.size());
                        int eff_len = std::min(rem, 16);

                        auto dt0 = Clock::now();
                        if (rounds > 0) {
                            int32_t tot = pending_start + pending_valid;
                            ce.LookupRow(anchor, di_noise_ptr);
                            if (verify.mode != 3) {
                                TensorWrite(dinc.inputs[di_new_ctx], ctx_chunk.data(), 16u * 16384u * 2u);
                            }
                            TensorWrite(dinc.inputs[di_ctx_cos],   rope_cos.data() + static_cast<size_t>(pending_start) * 128u, 16u * 128u * 2u);
                            TensorWrite(dinc.inputs[di_ctx_sin],   rope_sin.data() + static_cast<size_t>(pending_start) * 128u, 16u * 128u * 2u);
                            TensorWrite(dinc.inputs[di_noise_cos], rope_cos.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
                            TensorWrite(dinc.inputs[di_noise_sin], rope_sin.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
                            TensorWrite(dinc.inputs[di_ctx_start], &pending_start, 4u);
                            TensorWrite(dinc.inputs[di_ctx_valid], &pending_valid, 4u);
                            TensorWrite(dinc.inputs[di_total_ctx], &tot, 4u);
                            RunDraftStep(dinc, di_cache, dinc_out_ip, draft_kv_mode);
                        }
                        Require(dhead.mgr->Run(in_dh, dhead.outputs) == hiai::SUCCESS, "dhead Run failed");
                        int32_t dtop[16];
                        TensorRead(dhead.outputs[0], dtop, sizeof(dtop));
                        sum_draft_ms += Ms(dt0, Clock::now());

                        int consumed = 0, accepted = 0, win_calls = 0;
                        int32_t following = 0;
                        auto vt0 = Clock::now();
                        verify.RunSpeculativeRound(
                            anchor, dtop, cur_pos, eff_len, rem,
                            mask16_buf.data(), mask16_f16.data(), round_ctx_dst,
                            emitted, /*check_eos=*/true, hit_eos,
                            consumed, accepted, following, win_calls, q_vbd);
                        sum_verify_ms += Ms(vt0, Clock::now());

                        pending_start = cur_pos;
                        pending_valid = consumed;
                        cur_pos += consumed;
                        anchor = following;
                        proposals += (eff_len - 1);
                        accepted_sum += accepted;
                        rounds++;
                    }
                    loop_ms = Ms(lp0, Clock::now());
                }

                // Atomically write q_out/q<idx>.bin and remove snapshot
                EvalResultHeader rh{};
                rh.q_idx = static_cast<uint32_t>(q);
                rh.plen = plen;
                rh.n_emitted = static_cast<uint32_t>(emitted.size());
                rh.rounds = static_cast<uint32_t>(rounds);
                rh.proposals = static_cast<uint32_t>(proposals);
                rh.accepted = static_cast<uint32_t>(accepted_sum);
                rh.hit_eos = hit_eos ? 1u : 0u;
                rh.prefill_ms = q_prefill_ms;
                rh.draft_prime_ms = draft_prime_ms;
                rh.draft_loop_ms = sum_draft_ms;
                rh.verify_loop_ms = sum_verify_ms;
                rh.total_loop_ms = loop_ms;

                std::string tmp_out = qout_dir + "/q" + std::to_string(q) + ".bin.tmp";
                std::string fin_out = qout_dir + "/q" + std::to_string(q) + ".bin";
                {
                    std::ofstream of(tmp_out, std::ios::binary);
                    Require(static_cast<bool>(of), "open q_out write: " + tmp_out);
                    of.write(reinterpret_cast<const char*>(&rh), sizeof(rh));
                    of.write(reinterpret_cast<const char*>(emitted.data()),
                             static_cast<std::streamsize>(emitted.size() * sizeof(int32_t)));
                    Require(static_cast<bool>(of), "q_out write failed: " + tmp_out);
                }
                Require(std::rename(tmp_out.c_str(), fin_out.c_str()) == 0, "rename q_out failed");
                (void)std::remove(spath.c_str());

                int aft = static_cast<int>(emitted.size()) - 1;
                double tok_s = (loop_ms > 0.0 && aft > 0) ? (aft * 1000.0 / loop_ms) : 0.0;
                double ma = rounds ? static_cast<double>(accepted_sum) / rounds : 0.0;
                std::printf("EVAL_Q idx=%03d plen=%4u emitted=%4zu eos=%d rounds=%3d mean_acc=%.2f prefill_ms=%.1f prime_ms=%.1f loop_ms=%.1f tok_s=%.2f\n",
                            q, plen, emitted.size(), hit_eos ? 1 : 0, rounds, ma,
                            q_prefill_ms, draft_prime_ms, loop_ms, tok_s);

                done_count++;
                total_emitted_all += emitted.size();
                total_rounds_all += static_cast<size_t>(rounds);
                total_accepted_all += static_cast<size_t>(accepted_sum);
                total_proposals_all += static_cast<size_t>(proposals);
                total_prefill_ms_all += q_prefill_ms;
                total_prime_ms_all += draft_prime_ms;
                total_loop_ms_all += loop_ms;
            }
            auto unl0 = Clock::now();
            verify.Unload();
            if (bend < end_idx) {
                size_t mem_post_kb = WaitMemAvailableKb(20000u * 1024u, 5000);
                std::printf("BATCH %d VERIFY_UNLOAD_MS %.2f (mem_post_mb=%.1f)\n",
                            batch_num, Ms(unl0, Clock::now()), static_cast<double>(mem_post_kb) / 1024.0);
            }
        }
        batch_num++;
    }

    dhead.Unload();
    dinc.Unload();

    double wall_s = Ms(all_t0, Clock::now()) / 1000.0;
    size_t aft_all = (total_emitted_all > done_count) ? (total_emitted_all - done_count) : 0;
    double agg_tok_s = (total_loop_ms_all > 0.0 && aft_all > 0) ? (aft_all * 1000.0 / total_loop_ms_all) : 0.0;
    double agg_acc = total_rounds_all ? static_cast<double>(total_accepted_all) / total_rounds_all : 0.0;
    std::printf("EVAL_BATCH_SUMMARY done=%zu total_emitted=%zu emitted_after_first=%zu rounds=%zu accepted=%zu proposals=%zu mean_accept=%.3f prefill_total_s=%.2f prime_total_s=%.2f dflash_loop_total_s=%.2f agg_dflash_tok_s=%.3f wall_s=%.2f\n",
                done_count, total_emitted_all, aft_all, total_rounds_all, total_accepted_all, total_proposals_all,
                agg_acc, total_prefill_ms_all / 1000.0, total_prime_ms_all / 1000.0,
                total_loop_ms_all / 1000.0, agg_tok_s, wall_s);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    PinToBigCores();
    if (argc >= 2 && std::strcmp(argv[1], "eval-batch") == 0) {
        return RunEvalBatch(argc, argv);
    }
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <board_root> <input1024.bin> <out_dir> <max_gen=200> [verify_prefix=vopt5d]\n", argv[0]);
        std::fprintf(stderr, "   or: %s eval-batch <board_root> <batch_prompts.bin> <out_dir> <max_gen=1024> [verify_prefix=vopt5d] [batch_size=35] [start_idx=0] [end_idx=-1]\n", argv[0]);
        return 2;
    }
    const std::string board_root = argv[1];
    const std::string prompt_bin = argv[2];
    const std::string out_dir    = argv[3];
    const int max_gen = std::atoi(argv[4]);
    const std::string verify_prefix = (argc >= 6) ? argv[5] : "vopt5d";
    Require(max_gen > 1 && max_gen <= 240, "max_gen out of range");

    std::printf("ENGINE cann-local-lm (hiai::IModelManager / libcann_lm_engine.so, perf=EXTREME_HIGH, band=UNSET)\n");

    std::array<int32_t, 1024> prompt{};
    {
        std::ifstream pf(prompt_bin, std::ios::binary);
        Require(static_cast<bool>(pf.read(reinterpret_cast<char*>(prompt.data()), sizeof(prompt))), "read input1024.bin");
    }

    CpuEmbed ce;
    ce.InitAuto(board_root);

    std::vector<uint16_t> rope_cos((kContext + 32u) * 128u);
    std::vector<uint16_t> rope_sin((kContext + 32u) * 128u);
    BuildDraftRope(rope_cos.data(), rope_sin.data(), kContext + 32);
    uint16_t mask_emb[kHidden];
    ce.LookupRow(248077, mask_emb);

    // -------------------------------------------------------------------------
    // Load 6L Draft FIRST (stays resident in contiguous RAM across Prefill & Verify)
    // -------------------------------------------------------------------------
    const char* draft_dir_env = std::getenv("DFLASH_DRAFT_DIR");
    std::string draft_dir = (draft_dir_env && *draft_dir_env) ? draft_dir_env : "draft6-fast-v4";
    const char* dhead_dir_env = std::getenv("DFLASH_DHEAD_DIR");
    std::string dhead_dir = (dhead_dir_env && *dhead_dir_env) ? dhead_dir_env : "vopt5-draft-w4-head";

    LmModel dinc, dhead;
    auto df_load_t0 = Clock::now();
    double dinc_load_ms = dinc.Load(board_root + "/" + draft_dir, "draft6_inc");
    double dhead_load_ms = dhead.Load(board_root + "/" + dhead_dir, "draft_w4_head");
    double df_load_ms = Ms(df_load_t0, Clock::now());
    Require(dinc.inputs.size() == 21 && dinc.outputs.size() == 13, "draft6_inc I/O");
    Require(dhead.inputs.size() == 1 && dhead.outputs.size() == 1, "draft_w4_head I/O");
    std::printf("DRAFT_LOAD_MS %.3f (dinc=%.3f dhead=%.3f)\n", df_load_ms, dinc_load_ms, dhead_load_ms);

    // -------------------------------------------------------------------------
    // Stage 1: 40L T64 Prefill (16 chunks x 64 = 1,024 tokens -> first_token)
    // -------------------------------------------------------------------------
    const char* t64_pref_env = std::getenv("DFLASH_T64_PREFIX");
    std::string t64_prefix = (t64_pref_env && *t64_pref_env) ? t64_pref_env : "t64p";
    const char* t64_blk_env = std::getenv("DFLASH_T64_BLOCKS");
    int t64_nblk = (t64_blk_env && *t64_blk_env) ? std::atoi(t64_blk_env) : 5;

    StagedT64Prefill t64;
    double t64_load_ms = t64.Load(board_root, t64_prefix, t64_nblk);
    std::printf("T64_PREFILL_LOAD_MS %.3f (blocks=%d mem_avail_mb=%.1f)\n",
                t64_load_ms, t64_nblk, static_cast<double>(ReadMemAvailableKb()) / 1024.0);
    t64.ZeroStates();

    std::vector<float> mask64_buf(64u * kContext);
    std::vector<uint16_t> feat_planes(8u * 1024u * kHidden);
    std::vector<uint16_t> prefill_feats(1024u * 16384u);
    T64Breakdown t64_bd;
    int32_t first_token = -1;

    auto pf_t0 = Clock::now();
    for (int chunk = 0; chunk < 16; chunk++) {
        int32_t start = chunk * 64;
        t64.RunChunk(ce, prompt.data() + start, start, 64, mask64_buf.data(),
                     feat_planes.data(), (chunk == 15 ? &first_token : nullptr), t64_bd);
        if (chunk == 0 || chunk == 15) {
            std::printf("T64_PREFILL_CHUNK %02d elapsed_ms=%.2f\n", chunk, Ms(pf_t0, Clock::now()));
        }
    }
    auto pf_t1 = Clock::now();
    double prefill_ms = Ms(pf_t0, pf_t1);
    std::printf("T64_PREFILL_TTFT_MS %.3f first_token=%d (chunks=16 avg_chunk=%.2fms embed=%.2f ctrl=%.2f blocks=%.2f feat_copy=%.2f head1=%.2f)\n",
                prefill_ms, first_token, prefill_ms / 16.0,
                t64_bd.embed_ms / 16.0, t64_bd.ctrl_ms / 16.0,
                t64_bd.blocks_ms / 16.0, t64_bd.feat_copy_ms / 16.0, t64_bd.head1_ms);
    std::printf("T64_PREFILL_BLOCKS_MS");
    for (int b = 0; b < t64.nblk; b++) std::printf(" b%d=%.2f", b, t64_bd.block_each_ms[b] / 16.0);
    std::printf("\n");

    // -------------------------------------------------------------------------
    // Stage 1.5: Graph Switch (T64 Prefill -> 40L T16 Verify)
    // -------------------------------------------------------------------------
    auto sw_t0 = Clock::now();
    std::vector<std::vector<uint8_t>> saved_states(80);
    int nstates_blk = 2 * t64.lpb;
    for (int b = 0; b < t64.nblk; b++) {
        for (int s = 0; s < nstates_blk; s++) {
            int idx = b * nstates_blk + s;
            const Tensor& st = t64.blk[b].inputs[t64.in_state[b][s]];
            saved_states[idx].resize(st->GetSize());
            TensorRead(st, saved_states[idx].data(), saved_states[idx].size());
        }
    }
    for (int f = 0; f < 8; f++) {
        const uint16_t* plane = feat_planes.data() + static_cast<size_t>(f) * 1024u * kHidden;
        for (int t = 0; t < 1024; t++) {
            std::memcpy(prefill_feats.data() + static_cast<size_t>(t) * 16384u + static_cast<size_t>(f) * kHidden,
                        plane + static_cast<size_t>(t) * kHidden, kHidden * 2u);
        }
    }
    feat_planes.clear();
    feat_planes.shrink_to_fit();
    double state_read_ms = Ms(sw_t0, Clock::now());

    auto unl_t0 = Clock::now();
    t64.Unload();
    size_t mem_imm_kb = ReadMemAvailableKb();
    size_t mem_post_kb = WaitMemAvailableKb(20000u * 1024u, 5000);
    double t64_unload_ms = Ms(unl_t0, Clock::now());
    std::printf("T64_PREFILL_UNLOAD_MS %.3f (state_read_ms=%.2f mem_imm_mb=%.1f mem_post_mb=%.1f)\n",
                t64_unload_ms, state_read_ms,
                static_cast<double>(mem_imm_kb) / 1024.0, static_cast<double>(mem_post_kb) / 1024.0);

    StagedT16Verify verify;
    double verify_load_ms = verify.Load(board_root, verify_prefix);
    auto wr_t0 = Clock::now();
    verify.ResetInlineState();
    for (int b = 0; b < 10; b++) {
        for (int s = 0; s < 8; s++) {
            int idx = b * 8 + s;
            Tensor& dst = verify.StateTensor(b, s);
            TensorWrite(dst, saved_states[idx].data(), saved_states[idx].size());
            dst->SetCacheStatus(0);
        }
    }
    double state_restore_ms = Ms(wr_t0, Clock::now());
    saved_states.clear();
    double switch_ms = Ms(sw_t0, Clock::now());
    std::printf("GRAPH_SWITCH_PREFILL_TO_VERIFY_MS %.3f (state_read=%.2f unload_reclaim=%.2f verify_load=%.2f state_restore=%.2f)\n",
                switch_ms, state_read_ms, t64_unload_ms, verify_load_ms, state_restore_ms);

    // -------------------------------------------------------------------------
    // Stage 2: 6L Draft Prime (1,024 tokens -> Draft KV cache)
    // -------------------------------------------------------------------------
    size_t di_new_ctx   = dinc.FindInput("new_ctx");
    size_t di_noise_emb = dinc.FindInput("noise_emb");
    size_t di_ctx_cos   = dinc.FindInput("ctx_cos");
    size_t di_ctx_sin   = dinc.FindInput("ctx_sin");
    size_t di_noise_cos = dinc.FindInput("noise_cos");
    size_t di_noise_sin = dinc.FindInput("noise_sin");
    size_t di_ctx_start = dinc.FindInput("ctx_start");
    size_t di_ctx_valid = dinc.FindInput("ctx_valid");
    size_t di_total_ctx = dinc.FindInput("total_ctx");
    size_t di_cache[12];
    for (int l = 0; l < 6; l++) {
        di_cache[2 * l + 0] = dinc.FindInput("kc" + std::to_string(l));
        di_cache[2 * l + 1] = dinc.FindInput("vc" + std::to_string(l));
    }
    for (size_t c = 0; c < 12; c++) TensorZero(dinc.inputs[di_cache[c]]);

    std::vector<uint16_t> ctx_chunk(16u * 16384u);
    std::vector<float> mask16_buf(16u * kContext);
    std::vector<uint16_t> mask16_f16(16u * kContext);
    uint16_t* di_noise_ptr = static_cast<uint16_t*>(dinc.inputs[di_noise_emb]->GetData());
    uint16_t* di_ctx_ptr   = static_cast<uint16_t*>(dinc.inputs[di_new_ctx]->GetData());
    for (int r = 1; r < 16; r++) std::memcpy(di_noise_ptr + static_cast<size_t>(r) * kHidden, mask_emb, kHidden * 2u);

    int draft_kv_mode = -1;
    std::vector<Tensor> dinc_out_ip;
    std::vector<Tensor> in_dh = { dinc.outputs[0] };
    auto prime_t0 = Clock::now();
    for (int chunk = 0; chunk < 64; chunk++) {
        int32_t st = chunk * 16;
        int32_t vl = 16;
        int32_t tot = st + 16;
        if (chunk == 63) ce.LookupRow(first_token, di_noise_ptr);
        else std::memset(di_noise_ptr, 0, kHidden * 2u);
        TensorWrite(dinc.inputs[di_new_ctx],   prefill_feats.data() + static_cast<size_t>(st) * 16384u, 16u * 16384u * 2u);
        TensorWrite(dinc.inputs[di_ctx_cos],   rope_cos.data() + static_cast<size_t>(st) * 128u, 16u * 128u * 2u);
        TensorWrite(dinc.inputs[di_ctx_sin],   rope_sin.data() + static_cast<size_t>(st) * 128u, 16u * 128u * 2u);
        TensorWrite(dinc.inputs[di_noise_cos], rope_cos.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
        TensorWrite(dinc.inputs[di_noise_sin], rope_sin.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
        TensorWrite(dinc.inputs[di_ctx_start], &st, 4u);
        TensorWrite(dinc.inputs[di_ctx_valid], &vl, 4u);
        TensorWrite(dinc.inputs[di_total_ctx], &tot, 4u);
        RunDraftStep(dinc, di_cache, dinc_out_ip, draft_kv_mode);
    }
    double draft_prime_ms = Ms(prime_t0, Clock::now());
    std::printf("DRAFT_PRIME_MS %.3f\n", draft_prime_ms);

    // -------------------------------------------------------------------------
    // Stage 3: DFlash Speculative Loop (6L Draft + 40L T16 Verify)
    // -------------------------------------------------------------------------
    std::vector<int32_t> emitted_tokens;
    emitted_tokens.reserve(static_cast<size_t>(max_gen + 16));
    emitted_tokens.push_back(first_token);

    int32_t anchor = first_token;
    int32_t cur_pos = 1024;
    int32_t pending_start = 1024, pending_valid = 0;
    int rounds = 0, full_draft_calls = 0, total_proposals = 0, total_accepted = 0, total_win_calls = 0;
    double sum_full_draft_ms = 0.0, sum_draft_core_ms = 0.0, sum_draft_head_ms = 0.0;
    double sum_verify_ms = 0.0;
    VerifyBreakdown ver_bd;
    bool dummy_eos = false;
    uint16_t* round_ctx_dst = (verify.mode == 3) ? di_ctx_ptr : ctx_chunk.data();

    auto loop_t0 = Clock::now();
    while (static_cast<int>(emitted_tokens.size()) < max_gen) {
        int rem = max_gen - static_cast<int>(emitted_tokens.size());
        int eff_len = std::min(rem, 16);

        // 3a) 6L Draft (15 candidate proposals)
        auto dt0 = Clock::now();
        double dcore_ms = 0.0;
        if (rounds > 0) {
            int32_t tot = pending_start + pending_valid;
            ce.LookupRow(anchor, di_noise_ptr);
            if (verify.mode != 3) {
                TensorWrite(dinc.inputs[di_new_ctx], ctx_chunk.data(), 16u * 16384u * 2u);
            }
            TensorWrite(dinc.inputs[di_ctx_cos],   rope_cos.data() + static_cast<size_t>(pending_start) * 128u, 16u * 128u * 2u);
            TensorWrite(dinc.inputs[di_ctx_sin],   rope_sin.data() + static_cast<size_t>(pending_start) * 128u, 16u * 128u * 2u);
            TensorWrite(dinc.inputs[di_noise_cos], rope_cos.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
            TensorWrite(dinc.inputs[di_noise_sin], rope_sin.data() + static_cast<size_t>(tot) * 128u, 16u * 128u * 2u);
            TensorWrite(dinc.inputs[di_ctx_start], &pending_start, 4u);
            TensorWrite(dinc.inputs[di_ctx_valid], &pending_valid, 4u);
            TensorWrite(dinc.inputs[di_total_ctx], &tot, 4u);
            RunDraftStep(dinc, di_cache, dinc_out_ip, draft_kv_mode);
            dcore_ms = Ms(dt0, Clock::now());
            sum_draft_core_ms += dcore_ms;
        }
        auto dh0 = Clock::now();
        Require(dhead.mgr->Run(in_dh, dhead.outputs) == hiai::SUCCESS, "dhead Run failed");
        int32_t dtop[16];
        TensorRead(dhead.outputs[0], dtop, sizeof(dtop));
        auto dt1 = Clock::now();
        double dhead_ms = Ms(dh0, dt1);
        double draft_ms = Ms(dt0, dt1);
        sum_draft_head_ms += dhead_ms;
        if (rounds > 0) {
            sum_full_draft_ms += draft_ms;
            full_draft_calls++;
        }

        // 3b) 40L Verify (W=16 single-shot or W=8 Early-Stop Multi-Window)
        int consumed = 0, accepted = 0, win_calls = 0;
        int32_t following = 0;
        auto vt0 = Clock::now();
        verify.RunSpeculativeRound(
            anchor, dtop, cur_pos, eff_len, rem,
            mask16_buf.data(), mask16_f16.data(), round_ctx_dst,
            emitted_tokens, /*check_eos=*/false, dummy_eos,
            consumed, accepted, following, win_calls, ver_bd);
        double verify_ms = Ms(vt0, Clock::now());
        sum_verify_ms += verify_ms;
        total_win_calls += win_calls;

        std::printf("ROUND %02d pos=%d eff=%d wins=%d accepted=%d consumed=%d emitted=%zu draft_ms=%.2f (core=%.2f head=%.2f) verify_ms=%.2f\n",
                    rounds, cur_pos, eff_len, win_calls, accepted, consumed, emitted_tokens.size(),
                    draft_ms, dcore_ms, dhead_ms, verify_ms);

        pending_start = cur_pos;
        pending_valid = consumed;
        cur_pos += consumed;
        anchor = following;
        total_proposals += (eff_len - 1);
        total_accepted += accepted;
        rounds++;
    }
    double dflash_loop_ms = Ms(loop_t0, Clock::now());

    // Save generated token IDs
    {
        std::ofstream of(out_dir + "/dflash_output.bin", std::ios::binary);
        Require(static_cast<bool>(of.write(reinterpret_cast<const char*>(emitted_tokens.data()),
                                           emitted_tokens.size() * sizeof(int32_t))),
                "write dflash_output.bin");
    }

    dhead.Unload();
    dinc.Unload();
    verify.Unload();

    const int emitted_after_first = static_cast<int>(emitted_tokens.size()) - 1;
    double avg_verify_ms = rounds ? (sum_verify_ms / rounds) : 0.0;
    double avg_draft_ms  = full_draft_calls ? (sum_full_draft_ms / full_draft_calls) : 0.0;
    double avg_dcore_ms  = full_draft_calls ? (sum_draft_core_ms / full_draft_calls) : 0.0;
    double avg_dhead_ms  = rounds ? (sum_draft_head_ms / rounds) : 0.0;
    double pure_emit_tok_s = emitted_after_first / (dflash_loop_ms / 1000.0);
    double with_prime_tok_s = emitted_after_first / ((dflash_loop_ms + draft_prime_ms) / 1000.0);
    double with_switch_prime_tok_s = emitted_after_first / ((dflash_loop_ms + draft_prime_ms + switch_ms) / 1000.0);
    double e2e_ms = prefill_ms + switch_ms + draft_prime_ms + dflash_loop_ms;

    if (ver_bd.cm_calls > 0) {
        std::printf("VERIFY_FAST_COMMIT_MS calls=%d cpu_parallel_ms=%.2f gdn20_npu_ms=%.2f (h0=%.2f h1=%.2f)\n",
                    ver_bd.cm_calls, ver_bd.cm_cpu_ms / ver_bd.cm_calls,
                    ver_bd.cm_gdn_ms / ver_bd.cm_calls,
                    ver_bd.cm_h0_ms / ver_bd.cm_calls, ver_bd.cm_h1_ms / ver_bd.cm_calls);
    }
    std::printf("T%d_VERIFY_40L_BREAKDOWN avg_verify_ms=%.2f (per_win=%.2f win_calls=%d) embed_ms=%.2f blocks_ms=%.2f head_ms=%.2f commit_ms=%.2f copy_ms=%.2f\n",
                verify.win, avg_verify_ms,
                total_win_calls ? (sum_verify_ms / total_win_calls) : 0.0, total_win_calls,
                ver_bd.embed_ms / rounds, ver_bd.blocks_ms / rounds,
                ver_bd.head_ms / rounds, ver_bd.commit_ms / rounds, ver_bd.copy_ms / rounds);
    std::printf("T%d_VERIFY_40L_BLOCKS_MS", verify.win);
    for (int b = 0; b < 10; b++) std::printf(" b%d=%.2f", b, ver_bd.block_each_ms[b] / rounds);
    std::printf("\n");
    std::printf("DRAFT_6L_BREAKDOWN avg_draft_ms=%.2f core_ms=%.2f head_ms=%.2f (draft_gen_per_call=15 verify_block=16)\n",
                avg_draft_ms, avg_dcore_ms, avg_dhead_ms);
    std::printf("SUMMARY_CANN_LM emitted_total=%zu emitted_after_first=%d t64_prefill_ttft_ms=%.3f switch_prefill_to_verify_ms=%.3f draft_prime_ms=%.3f dflash_draft_verify_ms=%.3f e2e_1024_to_200_ms=%.3f dflash_pure_emit_tok_s=%.3f dflash_with_prime_tok_s=%.3f dflash_with_switch_prime_tok_s=%.3f rounds=%d proposals=%d accepted=%d mean_accept=%.3f mean_emit=%.3f avg_draft_ms=%.2f avg_verify_ms=%.2f\n",
                emitted_tokens.size(), emitted_after_first,
                prefill_ms, switch_ms, draft_prime_ms, dflash_loop_ms, e2e_ms,
                pure_emit_tok_s, with_prime_tok_s, with_switch_prime_tok_s,
                rounds, total_proposals, total_accepted,
                rounds ? static_cast<double>(total_accepted) / rounds : 0.0,
                rounds ? static_cast<double>(emitted_after_first) / rounds : 0.0,
                avg_draft_ms, avg_verify_ms);
    return 0;
}
