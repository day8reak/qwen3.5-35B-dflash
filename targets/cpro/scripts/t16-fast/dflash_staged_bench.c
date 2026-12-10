#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <math.h>
#include <neural_network_runtime/neural_network_core.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define OK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while(0)
#define NN(x) do { OH_NN_ReturnCode _rc=(x); if (_rc!=OH_NN_SUCCESS) { fprintf(stderr, "NNRT %s:%d %s rc=%d\n", __FILE__, __LINE__, #x, _rc); exit(1); } } while(0)
#define MAXS 128

// Feature layers = {1, 6, 11, 16, 22, 27, 32, 37} across 10 x 4-layer blocks
static const int BLOCK_FEAT_IDX[10] = { 0, 1, 2, -1, 3, 4, 5, -1, 6, 7 };

typedef OH_NN_ReturnCode (*InitWeightsFn)(OH_NNExecutor*, const char*);
typedef OH_NN_ReturnCode (*DeinitWeightsFn)(OH_NNExecutor*);
static InitWeightsFn g_init_weights = NULL;
static DeinitWeightsFn g_deinit_weights = NULL;

typedef struct { NN_TensorDesc *d; void *data; size_t bytes; int fd; char name[128]; } Slot;
typedef struct {
    OH_NNCompilation *c;
    OH_NNExecutor *e;
    size_t ni, no;
    Slot s[MAXS];
    NN_Tensor *t[MAXS];
    bool has_ext_weights;
} Model;

static int64_t now_ns(void) {
    struct timespec ts;
    OK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return INT64_C(1000000000) * ts.tv_sec + ts.tv_nsec;
}
static double ns_to_ms(int64_t ns) { return (double)ns / 1e6; }

static size_t find_input_slot(const Model *m, const char *name) {
    for (size_t i = 0; i < m->ni; i++) {
        if (!strcmp(m->s[i].name, name)) return i;
    }
    fprintf(stderr, "Missing input slot named: %s\n", name);
    exit(1);
}

static void sync_slot(Slot *s, uint64_t flag) {
    struct dma_buf_sync arg = {.flags = flag};
    int r;
    do { r = ioctl(s->fd, DMA_BUF_IOCTL_SYNC, &arg); } while (r < 0 && errno == EINTR);
    OK(r == 0);
}
static void slot_write(Slot *s, const void *src, size_t n) {
    OK(n == s->bytes);
    sync_slot(s, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memcpy(s->data, src, n);
    sync_slot(s, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}
static void slot_zero(Slot *s) {
    sync_slot(s, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(s->data, 0, s->bytes);
    sync_slot(s, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}
static void slot_read(Slot *s, void *dst, size_t n) {
    OK(n == s->bytes);
    sync_slot(s, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    memcpy(dst, s->data, n);
    sync_slot(s, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}
static void slot_copy(Slot *dst, Slot *src) {
    OK(dst->bytes == src->bytes);
    sync_slot(src, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    sync_slot(dst, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memcpy(dst->data, src->data, dst->bytes);
    sync_slot(dst, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    sync_slot(src, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}

static size_t find_hiai_device(void) {
    const size_t *ids = NULL; uint32_t n = 0;
    NN(OH_NNDevice_GetAllDevicesID(&ids, &n));
    for (uint32_t i = 0; i < n; i++) {
        OH_NN_DeviceType tp; const char *name = NULL;
        NN(OH_NNDevice_GetType(ids[i], &tp));
        NN(OH_NNDevice_GetName(ids[i], &name));
        if (tp == OH_NN_ACCELERATOR && !strcmp(name, "HIAI_F")) return ids[i];
    }
    fprintf(stderr, "No HIAI_F device found\n");
    exit(1);
}

static bool dir_has_weight_files(const char *wdir) {
    DIR *d = opendir(wdir);
    if (!d) return false;
    bool found = false;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t l = strlen(ent->d_name);
        if (l > 7 && !strcmp(ent->d_name + l - 7, ".weight")) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

static int64_t load_model(Model *m, size_t dev, const char *dir, const char *name) {
    memset(m, 0, sizeof(*m));
    char path[512], wdir[512];
    snprintf(path, sizeof(path), "%s/%s.omc", dir, name);
    snprintf(wdir, sizeof(wdir), "%s/weight", dir);
    int64_t t0 = now_ns();
    m->c = OH_NNCompilation_ConstructWithOfflineModelFile(path); OK(m->c);
    NN(OH_NNCompilation_SetDevice(m->c, dev));
    NN(OH_NNCompilation_SetPerformanceMode(m->c, OH_NN_PERFORMANCE_EXTREME));
    {
        OH_NN_ReturnCode _rc = OH_NNCompilation_Build(m->c);
        if (_rc != OH_NN_SUCCESS) {
            fprintf(stderr, "NNRT Build failed for %s rc=%d\n", path, _rc);
            exit(1);
        }
    }
    m->e = OH_NNExecutor_Construct(m->c); OK(m->e);
    if (dir_has_weight_files(wdir)) {
        int _wrc = g_init_weights(m->e, wdir);
        if (_wrc != 0) {
            fprintf(stderr, "NNRT InitWeights failed for %s rc=%d\n", wdir, _wrc);
            exit(1);
        }
        m->has_ext_weights = true;
    }
    NN(OH_NNExecutor_GetInputCount(m->e, &m->ni));
    NN(OH_NNExecutor_GetOutputCount(m->e, &m->no));
    OK(m->ni + m->no <= MAXS);
    for (size_t i = 0; i < m->ni + m->no; i++) {
        Slot *s = &m->s[i];
        bool is_in = i < m->ni;
        size_t idx = is_in ? i : i - m->ni;
        s->d = is_in ? OH_NNExecutor_CreateInputTensorDesc(m->e, idx)
                     : OH_NNExecutor_CreateOutputTensorDesc(m->e, idx);
        OK(s->d);
        const char *tname = NULL;
        NN(OH_NNTensorDesc_GetName(s->d, &tname));
        snprintf(s->name, sizeof(s->name), "%s", tname ? tname : "");
        NN(OH_NNTensorDesc_GetByteSize(s->d, &s->bytes));
        m->t[i] = OH_NNTensor_Create(dev, s->d); OK(m->t[i]);
        size_t cap = 0; NN(OH_NNTensor_GetSize(m->t[i], &cap)); OK(cap >= s->bytes);
        NN(OH_NNTensor_GetFd(m->t[i], &s->fd));
        s->data = OH_NNTensor_GetDataBuffer(m->t[i]); OK(s->data);
    }
    return now_ns() - t0;
}

static void unload_model(Model *m) {
    for (size_t i = 0; i < m->ni + m->no; i++) {
        if (m->t[i]) OH_NNTensor_Destroy(&m->t[i]);
        if (m->s[i].d) OH_NNTensorDesc_Destroy(&m->s[i].d);
    }
    if (m->e && m->has_ext_weights) g_deinit_weights(m->e);
    if (m->e) OH_NNExecutor_Destroy(&m->e);
    if (m->c) OH_NNCompilation_Destroy(&m->c);
    memset(m, 0, sizeof(*m));
}

static void run_model(Model *m) {
    NN(OH_NNExecutor_RunSync(m->e, m->t, m->ni, m->t + m->ni, m->no));
}

// Draft KV cache execution mode:
//   0 = copy    (legacy: 12x 2.5 MiB CPU slot_copy every call)
//   1 = swap    (zero-copy CPU pointer swap between input/output KV tensors)
//   2 = inplace (pass in_t[di_cache[c]] as out_t[1+c] so X90DraftCacheWrite skips copyFull too)
static int g_draft_kv_mode = -1;
static void run_dinc_step(Model *dinc, const size_t di_cache[12]) {
    if (g_draft_kv_mode < 0) {
        const char *env = getenv("DFLASH_DRAFT_KV_MODE");
        if (env && !strcmp(env, "copy")) g_draft_kv_mode = 0;
        else if (env && !strcmp(env, "swap")) g_draft_kv_mode = 1;
        else g_draft_kv_mode = 2;
    }
    if (g_draft_kv_mode == 2) {
        NN_Tensor *out_t[13];
        out_t[0] = dinc->t[dinc->ni + 0];
        for (size_t c = 0; c < 12; c++) out_t[1 + c] = dinc->t[di_cache[c]];
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(dinc->e, dinc->t, dinc->ni, out_t, dinc->no);
        if (rc == OH_NN_SUCCESS) {
            static bool printed = false;
            if (!printed) { printf("INFO draft_kv_mode=INPLACE (0 CPU copy + 0 NPU copyFull)\n"); printed = true; }
            return;
        }
        printf("INFO draft_kv_mode=INPLACE_FAILED(rc=%d) -> fallback to SWAP\n", rc);
        g_draft_kv_mode = 1;
    }
    run_model(dinc);
    if (g_draft_kv_mode == 1) {
        static bool printed = false;
        if (!printed) { printf("INFO draft_kv_mode=SWAP (0 CPU copy)\n"); printed = true; }
        for (size_t c = 0; c < 12; c++) {
            size_t in_i = di_cache[c];
            size_t out_i = dinc->ni + 1 + c;
            Slot tmp_s = dinc->s[in_i]; dinc->s[in_i] = dinc->s[out_i]; dinc->s[out_i] = tmp_s;
            NN_Tensor *tmp_t = dinc->t[in_i]; dinc->t[in_i] = dinc->t[out_i]; dinc->t[out_i] = tmp_t;
        }
    } else {
        static bool printed = false;
        if (!printed) { printf("INFO draft_kv_mode=COPY (legacy 30MiB CPU memcpy)\n"); printed = true; }
        for (size_t c = 0; c < 12; c++) slot_copy(&dinc->s[di_cache[c]], &dinc->s[dinc->ni + 1 + c]);
    }
}

static uint16_t f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u + ((mant >> 13) & 1u)) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7bffu);
    }
    uint32_t rounded = mant + 0xfffu + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) { rounded = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7bffu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

typedef struct {
    const int8_t *w;
    const float *s;
    size_t w_bytes, s_bytes;
} CpuEmbed;

static void init_cpu_embed(CpuEmbed *ce, const char *wpath, const char *spath) {
    int fd1 = open(wpath, O_RDONLY); OK(fd1 >= 0);
    struct stat st1; OK(fstat(fd1, &st1) == 0);
    ce->w_bytes = (size_t)st1.st_size;
    ce->w = mmap(NULL, ce->w_bytes, PROT_READ, MAP_PRIVATE, fd1, 0);
    OK(ce->w != MAP_FAILED); close(fd1);

    int fd2 = open(spath, O_RDONLY); OK(fd2 >= 0);
    struct stat st2; OK(fstat(fd2, &st2) == 0);
    ce->s_bytes = (size_t)st2.st_size;
    ce->s = mmap(NULL, ce->s_bytes, PROT_READ, MAP_PRIVATE, fd2, 0);
    OK(ce->s != MAP_FAILED); close(fd2);
}
static void lookup_embed_row(const CpuEmbed *ce, int32_t id, uint16_t *dst2048) {
    if (id < 0 || id >= 248320) id = 0;
    const int8_t *row = ce->w + (size_t)id * 2048u;
    float sc = ce->s[id];
    for (int j = 0; j < 2048; j++) dst2048[j] = f32_to_f16((float)row[j] * sc);
}

static void build_t16_mask(float *mask, int32_t start, int32_t valid) {
    for (int r = 0; r < 16; r++) {
        float *row = mask + r * 2048;
        if (r < valid) {
            int32_t qpos = start + r;
            for (int j = 0; j < 2048; j++) row[j] = (j <= qpos) ? 0.0f : -1e9f;
        } else {
            for (int j = 0; j < 2048; j++) row[j] = -1e9f;
        }
    }
}

static void build_draft_rope(uint16_t *cos_tbl, uint16_t *sin_tbl) {
    double freq[64];
    for (int i = 0; i < 64; i++) freq[i] = 1.0 / pow(10000000.0, (2.0 * i) / 128.0);
    for (int pos = 0; pos < 2048; pos++) {
        for (int i = 0; i < 64; i++) {
            double ang = (double)pos * freq[i];
            uint16_t c = f32_to_f16((float)cos(ang));
            uint16_t s = f32_to_f16((float)sin(ang));
            cos_tbl[pos * 128 + i] = c;
            cos_tbl[pos * 128 + 64 + i] = c;
            sin_tbl[pos * 128 + i] = s;
            sin_tbl[pos * 128 + 64 + i] = s;
        }
    }
}

// Staged T16 bundle (40-layer Target T16 = embed16 + 10 x t16_block + lm_head_accept16 + commit4)
typedef struct {
    Model embed16;
    Model blk[10];
    Model head16;
    Model commit4;
    Model cm20[2][2];
    bool use_fast_commit;
    int max_verify_rows;
    int commit_parity;
    bool zero_copy_commit;
    bool zero_copy_probed;
} StagedT16;

static int64_t load_staged_t16(StagedT16 *st, size_t dev, const char *root, const char *blk_prefix) {
    memset(st, 0, sizeof(*st));
    char dir[512];
    int64_t total = 0;
    const char *dir_prefix = blk_prefix;
    st->max_verify_rows = 16;
    if (!strcmp(blk_prefix, "vopt-fast")) {
        st->use_fast_commit = true;
        dir_prefix = "vopt";
    } else if (!strcmp(blk_prefix, "vopt3-fast")) {
        st->use_fast_commit = true;
        dir_prefix = "vopt3";
    } else if (!strcmp(blk_prefix, "vopt5-fast")) {
        st->use_fast_commit = true;
        dir_prefix = "vopt5";
    } else if (!strcmp(blk_prefix, "vopt8-fast")) {
        st->use_fast_commit = true;
        st->max_verify_rows = 8;
        dir_prefix = "vopt8";
    }
    snprintf(dir, sizeof(dir), "%s/staged-embed16", root);
    total += load_model(&st->embed16, dev, dir, "embed16");
    OK(st->embed16.ni == 1 && st->embed16.no == 1);

    // Pre-load head16 + commit_gdn20 BEFORE the 10x 4L blocks (12 GB) so they stay in low-fragmentation RAM
    const char *vhead_dir = getenv("DFLASH_VHEAD_DIR");
    if (!vhead_dir || !*vhead_dir) vhead_dir = "vopt-lm_head_accept16";
    snprintf(dir, sizeof(dir), "%s/%s", root, vhead_dir);
    total += load_model(&st->head16, dev, dir, "lm_head_accept16");
    OK(st->head16.ni == 3 && st->head16.no == 3);

    if (st->use_fast_commit) {
        snprintf(dir, sizeof(dir), "%s/vopt-commit_gdn20", root);
        for (int h = 0; h < 2; h++) {
            for (int p = 0; p < 2; p++) {
                total += load_model(&st->cm20[h][p], dev, dir, "commit_gdn20");
                OK(st->cm20[h][p].ni == 77 && st->cm20[h][p].no == 15);
                slot_zero(&st->cm20[h][p].s[1]);
                // Free unused dummy input/output ION buffers (~140 MB saved!)
                for (size_t i = 2; i < st->cm20[h][p].ni; i++) {
                    if (st->cm20[h][p].t[i]) { OH_NNTensor_Destroy(&st->cm20[h][p].t[i]); st->cm20[h][p].t[i] = NULL; }
                }
                if (p == 1) {
                    for (size_t i = st->cm20[h][p].ni; i < st->cm20[h][p].ni + st->cm20[h][p].no; i++) {
                        if (st->cm20[h][p].t[i]) { OH_NNTensor_Destroy(&st->cm20[h][p].t[i]); st->cm20[h][p].t[i] = NULL; }
                    }
                }
            }
        }
        printf("INFO fast_commit=ENABLED (2x commit_gdn20 ping-pong + in-place KV/Conv, pre-loaded)\n");
    } else {
        snprintf(dir, sizeof(dir), "%s/%s-commit4", root, dir_prefix);
        total += load_model(&st->commit4, dev, dir, "commit4");
        OK(st->commit4.ni == 30 && st->commit4.no == 8);
    }

    for (int b = 0; b < 10; b++) {
        char name[32];
        snprintf(name, sizeof(name), "t16_block%d", b);
        snprintf(dir, sizeof(dir), "%s/%s-%s", root, dir_prefix, name);
        total += load_model(&st->blk[b], dev, dir, name);
        size_t exp_no = (b == 0 || b == 1 || b == 4 || b == 5 || b == 8 || b == 9) ? 22u : 21u;
        OK(st->blk[b].ni == 13 && st->blk[b].no == exp_no);
    }
    return total;
}

static void unload_staged_t16(StagedT16 *st) {
    if (st->use_fast_commit) {
        for (int h = 1; h >= 0; h--)
            for (int p = 1; p >= 0; p--)
                unload_model(&st->cm20[h][p]);
    } else {
        unload_model(&st->commit4);
    }
    unload_model(&st->head16);
    for (int b = 9; b >= 0; b--) unload_model(&st->blk[b]);
    unload_model(&st->embed16);
}

static void zero_staged_t16_states(StagedT16 *st) {
    for (int b = 0; b < 10; b++) {
        for (int s = 0; s < 8; s++) slot_zero(&st->blk[b].s[5 + s]);
    }
    // Note: do NOT reset st->commit_parity; blk[b].t[6+2*l] tracks the actual swapped ping-pong tensors!
}

typedef struct {
    int64_t embed_ns;
    int64_t blocks_ns;
    int64_t block_each_ns[10];
    int64_t head_ns;
    int64_t commit_ns;
    int64_t copy_ns;
} VerifyBreakdown;

static void commit_one_block(StagedT16 *st, int b, int32_t start, int32_t count, VerifyBreakdown *bd) {
    Model *m = &st->blk[b];
    Model *cm = &st->commit4;
    size_t bundle_off = m->ni + (m->no - 20u);

    int64_t t0 = now_ns();
    slot_write(&cm->s[0], &start, 4);
    slot_write(&cm->s[1], &count, 4);

    if (!st->zero_copy_probed) {
        st->zero_copy_probed = true;
        NN_Tensor *in_t[30];
        in_t[0] = cm->t[0];
        in_t[1] = cm->t[1];
        for (int i = 0; i < 8; i++) in_t[2 + i] = m->t[5 + i];
        for (int i = 0; i < 20; i++) in_t[10 + i] = m->t[bundle_off + (size_t)i];
        OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(cm->e, in_t, 30, cm->t + cm->ni, 8);
        if (rc == OH_NN_SUCCESS) {
            st->zero_copy_commit = true;
            int64_t t1 = now_ns();
            if (bd) bd->commit_ns += (t1 - t0);
            for (int i = 0; i < 8; i++) {
                Slot tmp_s = m->s[5 + i]; m->s[5 + i] = cm->s[cm->ni + (size_t)i]; cm->s[cm->ni + (size_t)i] = tmp_s;
                NN_Tensor *tmp_t = m->t[5 + i]; m->t[5 + i] = cm->t[cm->ni + (size_t)i]; cm->t[cm->ni + (size_t)i] = tmp_t;
            }
            printf("INFO zero_copy_commit=ENABLED (pointer-swap 0-memcpy)\n");
            return;
        }
        printf("INFO zero_copy_commit=FALLBACK_COPY (probe rc=%d)\n", rc);
    }

    if (st->zero_copy_commit) {
        NN_Tensor *in_t[30];
        in_t[0] = cm->t[0];
        in_t[1] = cm->t[1];
        for (int i = 0; i < 8; i++) in_t[2 + i] = m->t[5 + i];
        for (int i = 0; i < 20; i++) in_t[10 + i] = m->t[bundle_off + (size_t)i];
        NN(OH_NNExecutor_RunSync(cm->e, in_t, 30, cm->t + cm->ni, 8));
        int64_t t1 = now_ns();
        if (bd) bd->commit_ns += (t1 - t0);
        for (int i = 0; i < 8; i++) {
            Slot tmp_s = m->s[5 + i]; m->s[5 + i] = cm->s[cm->ni + (size_t)i]; cm->s[cm->ni + (size_t)i] = tmp_s;
            NN_Tensor *tmp_t = m->t[5 + i]; m->t[5 + i] = cm->t[cm->ni + (size_t)i]; cm->t[cm->ni + (size_t)i] = tmp_t;
        }
    } else {
        for (int i = 0; i < 8; i++) slot_copy(&cm->s[2 + i], &m->s[5 + i]);
        for (int i = 0; i < 20; i++) slot_copy(&cm->s[10 + i], &m->s[bundle_off + (size_t)i]);
        int64_t tc1 = now_ns();
        if (bd) bd->copy_ns += (tc1 - t0);
        run_model(cm);
        int64_t tc2 = now_ns();
        if (bd) bd->commit_ns += (tc2 - tc1);
        for (int i = 0; i < 8; i++) slot_copy(&m->s[5 + i], &cm->s[cm->ni + (size_t)i]);
        if (bd) bd->copy_ns += (now_ns() - tc2);
    }
}

static int64_t g_cm_cpu_ns = 0, g_cm_gdn_ns = 0;
static int g_cm_calls = 0;

typedef struct {
    StagedT16 *st;
    int b_start;
    int b_end;
    int32_t start;
    int32_t count;
    uint16_t *out_feats_interleaved;
    int64_t elapsed_ns;
} CpuCommitArg;

static void *cpu_commit_worker(void *arg) {
    CpuCommitArg *a = (CpuCommitArg *)arg;
    int64_t t0 = now_ns();
    int32_t count = a->count;
    int32_t new_rows = (count < 4) ? count : 4;
    int32_t prior_rows = 4 - new_rows;
    int32_t first_new = count - new_rows;
    for (int b = a->b_start; b < a->b_end; b++) {
        Model *m = &a->st->blk[b];
        size_t bundle_off = m->ni + (m->no - 20u);
        // 1. In-place bit-exact KV cache update [64, 32, 32, 16] fp16 <- bundle[18, 19]
        for (int kv = 0; kv < 2; kv++) {
            Slot *cache = &m->s[11 + kv];
            Slot *upd   = &m->s[bundle_off + 18u + (size_t)kv];
            sync_slot(upd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
            sync_slot(cache, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
            const uint16_t *u = (const uint16_t *)upd->data;
            uint16_t *c = (uint16_t *)cache->data;
            for (int32_t row = 0; row < count; row++) {
                uint32_t tok = (uint32_t)(a->start + row);
                uint32_t page = tok >> 5;
                uint32_t slot = tok & 31u;
                uint16_t *dst_base = c + (size_t)page * 16384u + (size_t)slot * 16u;
                const uint16_t *src_row = u + (size_t)row * 512u;
                for (int g = 0; g < 32; g++) {
                    memcpy(dst_base + (size_t)g * 512u, src_row + (size_t)g * 16u, 32u);
                }
            }
            sync_slot(cache, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
            sync_slot(upd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
        // 2. In-place bit-exact Conv1d history [8192, 4] fp16 <- proj [16, 8192] fp16
        for (int l = 0; l < 3; l++) {
            Slot *cs   = &m->s[5 + 2 * l];
            Slot *proj = &m->s[bundle_off + (size_t)(6 * l)];
            sync_slot(proj, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
            sync_slot(cs, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
            const uint16_t *p = (const uint16_t *)proj->data;
            uint16_t *c = (uint16_t *)cs->data;
            if (prior_rows == 0) {
                const uint16_t *p0 = p + (size_t)(first_new + 0) * 8192u;
                const uint16_t *p1 = p + (size_t)(first_new + 1) * 8192u;
                const uint16_t *p2 = p + (size_t)(first_new + 2) * 8192u;
                const uint16_t *p3 = p + (size_t)(first_new + 3) * 8192u;
                for (int ch = 0; ch < 8192; ch++) {
                    uint16_t *d = c + (size_t)ch * 4u;
                    d[0] = p0[ch]; d[1] = p1[ch]; d[2] = p2[ch]; d[3] = p3[ch];
                }
            } else {
                for (int ch = 0; ch < 8192; ch++) {
                    uint16_t *d = c + (size_t)ch * 4u;
                    for (int s = 0; s < prior_rows; s++) d[s] = d[count + s];
                    for (int s = 0; s < new_rows; s++) d[prior_rows + s] = p[(size_t)s * 8192u + (size_t)ch];
                }
            }
            sync_slot(cs, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
            sync_slot(proj, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
        // 3. Extract target intermediate features for Draft (disjoint per block)
        if (a->out_feats_interleaved) {
            int f = BLOCK_FEAT_IDX[b];
            if (f >= 0) {
                size_t feat_slot = (m->no == 22u) ? (m->ni + 1u) : (m->ni + 0u);
                Slot *fs = &m->s[feat_slot];
                sync_slot(fs, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                const uint16_t *src = (const uint16_t *)fs->data;
                for (int r = 0; r < count; r++) {
                    memcpy(a->out_feats_interleaved + (size_t)r * 16384u + (size_t)f * 2048u,
                           src + (size_t)r * 2048u, 2048u * 2u);
                }
                sync_slot(fs, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
            }
        }
    }
    a->elapsed_ns = now_ns() - t0;
    return NULL;
}

static int64_t g_cm_h0_ns = 0, g_cm_h1_ns = 0;

static void commit_fast_all(StagedT16 *st, int32_t start, int32_t count, uint16_t *out_feats_interleaved, VerifyBreakdown *bd) {
    int64_t t0 = now_ns();
    if (out_feats_interleaved) {
        memset(out_feats_interleaved, 0, 16u * 16384u * 2u);
    }
    // Launch 4 CPU worker threads (KV + Conv + Feat extract) IN PARALLEL with NPU commit_gdn20!
    CpuCommitArg args[4] = {
        {st, 0, 3, start, count, out_feats_interleaved, 0},
        {st, 3, 6, start, count, out_feats_interleaved, 0},
        {st, 6, 8, start, count, out_feats_interleaved, 0},
        {st, 8, 10, start, count, out_feats_interleaved, 0},
    };
    pthread_t th[4];
    for (int i = 0; i < 4; i++) OK(pthread_create(&th[i], NULL, cpu_commit_worker, &args[i]) == 0);

    // Main thread runs 2 x commit_gdn20 (15 GDN states each) on NPU with fixed ping-pong executors
    int64_t tg0 = now_ns();
    int par = st->commit_parity;
    for (int h = 0; h < 2; h++) {
        int64_t th0 = now_ns();
        Model *cm = &st->cm20[h][par];
        Model *holder = &st->cm20[h][0];
        slot_write(&cm->s[0], &count, 4);
        NN_Tensor *in_t[77];
        NN_Tensor *out_t[15];
        in_t[0] = cm->t[0];
        in_t[1] = cm->t[1];
        for (int bi = 0; bi < 5; bi++) {
            Model *m = &st->blk[h * 5 + bi];
            size_t bundle_off = m->ni + (m->no - 20u);
            for (int l = 0; l < 3; l++) {
                int g = bi * 3 + l;
                size_t off = 2u + (size_t)g * 5u;
                in_t[off + 0] = m->t[6 + 2 * l];
                in_t[off + 1] = m->t[bundle_off + (size_t)(6 * l + 1)];
                in_t[off + 2] = m->t[bundle_off + (size_t)(6 * l + 3)];
                in_t[off + 3] = m->t[bundle_off + (size_t)(6 * l + 4)];
                in_t[off + 4] = m->t[bundle_off + (size_t)(6 * l + 5)];
                out_t[g] = holder->t[holder->ni + (size_t)g];
            }
        }
        NN(OH_NNExecutor_RunSync(cm->e, in_t, 77, out_t, 15));
        int64_t th1 = now_ns();
        if (h == 0) g_cm_h0_ns += (th1 - th0); else g_cm_h1_ns += (th1 - th0);
        for (int bi = 0; bi < 5; bi++) {
            Model *m = &st->blk[h * 5 + bi];
            for (int l = 0; l < 3; l++) {
                int g = bi * 3 + l;
                Slot tmp_s = m->s[6 + 2 * l];
                m->s[6 + 2 * l] = holder->s[holder->ni + (size_t)g];
                holder->s[holder->ni + (size_t)g] = tmp_s;
                NN_Tensor *tmp_t = m->t[6 + 2 * l];
                m->t[6 + 2 * l] = holder->t[holder->ni + (size_t)g];
                holder->t[holder->ni + (size_t)g] = tmp_t;
            }
        }
    }
    st->commit_parity ^= 1;
    int64_t tg1 = now_ns();

    for (int i = 0; i < 4; i++) OK(pthread_join(th[i], NULL) == 0);
    int64_t tend = now_ns();
    int64_t max_cpu = args[0].elapsed_ns;
    for (int i = 1; i < 4; i++) if (args[i].elapsed_ns > max_cpu) max_cpu = args[i].elapsed_ns;
    g_cm_cpu_ns += max_cpu;
    g_cm_gdn_ns += (tg1 - tg0);
    g_cm_calls++;
    if (bd) bd->commit_ns += (tend - t0);
}

// Run full 40-layer T16 step (Prefill if force_commit16=true, Verify if false)
static void run_staged_t16_step(
    StagedT16 *st,
    const int32_t ids[16],
    const int32_t pos[16],
    int16_t eff16,
    const float *mask_buf,
    int64_t qlen,
    bool force_commit16,
    int32_t *out_consumed,
    int32_t *out_following,
    int32_t out_top1[16],
    uint16_t *out_feats_interleaved, // [16, 16384] FP16 or NULL
    VerifyBreakdown *bd
) {
    int64_t t0 = now_ns();
    slot_write(&st->embed16.s[0], ids, 64);
    run_model(&st->embed16);
    int64_t t1 = now_ns();
    if (bd) bd->embed_ns += (t1 - t0);

    static int zc40 = -1;
    if (zc40 < 0) {
        const char *e = getenv("DFLASH_ZC40");
        zc40 = (e && !strcmp(e, "0")) ? 0 : 1;
        printf("INFO zerocopy_40l=%d\n", zc40);
    }

    if (zc40) {
        int64_t tc0 = now_ns();
        slot_write(&st->blk[0].s[1], pos, 64);
        slot_write(&st->blk[0].s[2], &eff16, 2);
        slot_write(&st->blk[0].s[3], mask_buf, 16u * 2048u * 4u);
        slot_write(&st->blk[0].s[4], &qlen, 8);
        if (bd) bd->copy_ns += (now_ns() - tc0);
    }

    for (int b = 0; b < 10; b++) {
        Model *m = &st->blk[b];
        int64_t tb0;
        if (zc40) {
            NN_Tensor *in_t[13];
            in_t[0] = (b == 0) ? st->embed16.t[st->embed16.ni + 0] : st->blk[b - 1].t[st->blk[b - 1].ni + 0];
            in_t[1] = st->blk[0].t[1];
            in_t[2] = st->blk[0].t[2];
            in_t[3] = st->blk[0].t[3];
            in_t[4] = st->blk[0].t[4];
            for (int s = 5; s < 13; s++) in_t[s] = m->t[s];
            tb0 = now_ns();
            NN(OH_NNExecutor_RunSync(m->e, in_t, 13, m->t + m->ni, m->no));
        } else {
            int64_t tc0 = now_ns();
            if (b == 0) slot_copy(&m->s[0], &st->embed16.s[st->embed16.ni + 0]);
            else        slot_copy(&m->s[0], &st->blk[b - 1].s[st->blk[b - 1].ni + 0]);
            slot_write(&m->s[1], pos, 64);
            slot_write(&m->s[2], &eff16, 2);
            slot_write(&m->s[3], mask_buf, 16u * 2048u * 4u);
            slot_write(&m->s[4], &qlen, 8);
            tb0 = now_ns();
            if (bd) bd->copy_ns += (tb0 - tc0);
            run_model(m);
        }
        int64_t tb1 = now_ns();
        if (bd) {
            bd->blocks_ns += (tb1 - tb0);
            bd->block_each_ns[b] += (tb1 - tb0);
        }

        if (force_commit16 && !st->use_fast_commit) {
            commit_one_block(st, b, pos[0], (int32_t)eff16, bd);
        }
    }

    int32_t consumed = 16, following = 0;
    if (!force_commit16 || out_top1 != NULL) {
        int64_t th0 = now_ns();
        slot_write(&st->head16.s[1], ids, 64);
        slot_write(&st->head16.s[2], &eff16, 2);
        if (zc40) {
            NN_Tensor *in_h[3] = { st->blk[9].t[st->blk[9].ni + 0], st->head16.t[1], st->head16.t[2] };
            NN(OH_NNExecutor_RunSync(st->head16.e, in_h, 3, st->head16.t + st->head16.ni, st->head16.no));
        } else {
            slot_copy(&st->head16.s[0], &st->blk[9].s[st->blk[9].ni + 0]);
            run_model(&st->head16);
        }
        slot_read(&st->head16.s[st->head16.ni + 0], &consumed, 4);
        slot_read(&st->head16.s[st->head16.ni + 1], &following, 4);
        if (out_top1) slot_read(&st->head16.s[st->head16.ni + 2], out_top1, 64);
        int64_t th1 = now_ns();
        if (bd) bd->head_ns += (th1 - th0);
    }

    if (out_consumed) *out_consumed = consumed;
    if (out_following) *out_following = following;

    int32_t commit_cnt = force_commit16 ? (int32_t)eff16 : consumed;
    if (st->use_fast_commit) {
        OK(commit_cnt >= 1 && commit_cnt <= (int32_t)eff16);
        commit_fast_all(st, pos[0], commit_cnt, out_feats_interleaved, bd);
    } else {
        if (!force_commit16) {
            OK(consumed >= 1 && consumed <= (int32_t)eff16);
            for (int b = 0; b < 10; b++) {
                commit_one_block(st, b, pos[0], consumed, bd);
            }
        }
        if (out_feats_interleaved) {
            int64_t tf0 = now_ns();
            memset(out_feats_interleaved, 0, 16u * 16384u * 2u);
            for (int b = 0; b < 10; b++) {
                int f = BLOCK_FEAT_IDX[b];
                if (f < 0) continue;
                size_t feat_slot = (st->blk[b].no == 22u) ? (st->blk[b].ni + 1u) : (st->blk[b].ni + 0u);
                Slot *fs = &st->blk[b].s[feat_slot];
                sync_slot(fs, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                const uint16_t *src = (const uint16_t *)fs->data;
                for (int r = 0; r < commit_cnt; r++) {
                    memcpy(out_feats_interleaved + (size_t)r * 16384u + (size_t)f * 2048u,
                           src + (size_t)r * 2048u, 2048u * 2u);
                }
                sync_slot(fs, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
            }
            if (bd) bd->copy_ns += (now_ns() - tf0);
        }
    }
}

// Staged T1 Ordinary Decode (embed1 + 10 x t1_block + lm_head1)
typedef struct {
    Model embed1;
    Model blk[10];
    Model head1;
} StagedT1;

static int64_t load_staged_t1(StagedT1 *st, size_t dev, const char *root) {
    memset(st, 0, sizeof(*st));
    char dir[512];
    int64_t total = 0;
    snprintf(dir, sizeof(dir), "%s/staged-embed1", root);
    total += load_model(&st->embed1, dev, dir, "embed1");
    OK(st->embed1.ni == 1 && st->embed1.no == 1);
    for (int b = 0; b < 10; b++) {
        char name[32];
        snprintf(name, sizeof(name), "t1_block%d", b);
        snprintf(dir, sizeof(dir), "%s/staged-%s", root, name);
        total += load_model(&st->blk[b], dev, dir, name);
        OK(st->blk[b].ni == 11 && st->blk[b].no == 9);
    }
    snprintf(dir, sizeof(dir), "%s/staged-lm_head1", root);
    total += load_model(&st->head1, dev, dir, "lm_head1");
    OK(st->head1.ni == 1 && st->head1.no == 1);
    return total;
}

static void unload_staged_t1(StagedT1 *st) {
    unload_model(&st->head1);
    for (int b = 9; b >= 0; b--) unload_model(&st->blk[b]);
    unload_model(&st->embed1);
}

static int32_t run_staged_t1_step(StagedT1 *st, int32_t tok, int32_t pos, int64_t qlen) {
    slot_write(&st->embed1.s[0], &tok, 4);
    run_model(&st->embed1);
    for (int b = 0; b < 10; b++) {
        Model *m = &st->blk[b];
        if (b == 0) slot_copy(&m->s[0], &st->embed1.s[st->embed1.ni + 0]);
        else        slot_copy(&m->s[0], &st->blk[b - 1].s[st->blk[b - 1].ni + 0]);
        slot_write(&m->s[1], &pos, 4);
        slot_write(&m->s[2], &qlen, 8);
        run_model(m);
        for (int s = 0; s < 8; s++) {
            Slot tmp_s = m->s[3 + s]; m->s[3 + s] = m->s[m->ni + 1 + s]; m->s[m->ni + 1 + s] = tmp_s;
            NN_Tensor *tmp_t = m->t[3 + s]; m->t[3 + s] = m->t[m->ni + 1 + s]; m->t[m->ni + 1 + s] = tmp_t;
        }
    }
    slot_copy(&st->head1.s[0], &st->blk[9].s[st->blk[9].ni + 0]);
    run_model(&st->head1);
    int32_t nxt = 0;
    slot_read(&st->head1.s[st->head1.ni + 0], &nxt, 4);
    return nxt;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <mode:dflash|prefill-save|dflash-cached|ordinary|full> <board_root> <input1024.bin> <out_dir> [max_gen=200]\n", argv[0]);
        return 1;
    }
    const char *mode       = argv[1];
    const char *board_root = argv[2];
    const char *prompt_bin = argv[3];
    const char *out_dir    = argv[4];
    int max_gen = (argc >= 6) ? atoi(argv[5]) : 200;
    const char *blk_prefix = (argc >= 7) ? argv[6] : "staged";
    bool do_prefill   = (!strcmp(mode, "dflash") || !strcmp(mode, "prefill-save") || !strcmp(mode, "full"));
    bool do_dflash    = (!strcmp(mode, "dflash") || !strcmp(mode, "dflash-cached") || !strcmp(mode, "full"));
    bool do_ordinary  = (!strcmp(mode, "ordinary") || !strcmp(mode, "full"));
    bool do_eval      = (!strcmp(mode, "eval-batch"));
    OK(do_prefill || do_dflash || do_ordinary || do_eval);
    OK(max_gen > 0 && max_gen <= (do_eval ? 1024 : 240));

    void *h = dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL); OK(h);
    g_init_weights = (InitWeightsFn)dlsym(h, "HMS_HiAIExecutor_InitWeights");
    g_deinit_weights = (DeinitWeightsFn)dlsym(h, "HMS_HiAIExecutor_DeinitWeights");
    OK(g_init_weights && g_deinit_weights);
    size_t dev = find_hiai_device();

    CpuEmbed ce;
    init_cpu_embed(&ce,
        "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_weight.bin",
        "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_scale.bin");

    uint16_t *rope_cos = malloc(2048u * 128u * 2u);
    uint16_t *rope_sin = malloc(2048u * 128u * 2u);
    OK(rope_cos && rope_sin);
    build_draft_rope(rope_cos, rope_sin);

    uint16_t mask_emb[2048];
    lookup_embed_row(&ce, 248077, mask_emb);

    if (do_eval) {
        FILE *bf = fopen(prompt_bin, "rb"); OK(bf);
        int32_t n_prompts = 0;
        OK(fread(&n_prompts, sizeof(int32_t), 1, bf) == 1 && n_prompts > 0 && n_prompts <= 256);

        char dir[512];
        Model dinc, dhead;
        const char *draft_dir = getenv("DFLASH_DRAFT_DIR");
        if (!draft_dir || !*draft_dir) draft_dir = "draft6-fast-v3";
        const char *dhead_dir = getenv("DFLASH_DHEAD_DIR");
        if (!dhead_dir || !*dhead_dir) dhead_dir = "vopt-draft-w4-head";
        snprintf(dir, sizeof(dir), "%s/%s", board_root, draft_dir);
        load_model(&dinc, dev, dir, "draft6_inc");
        snprintf(dir, sizeof(dir), "%s/%s", board_root, dhead_dir);
        load_model(&dhead, dev, dir, "draft_w4_head");

        StagedT16 t16;
        int64_t t16_load_ns = load_staged_t16(&t16, dev, board_root, blk_prefix);
        printf("EVAL_T16_LOAD_MS %.2f\n", ns_to_ms(t16_load_ns));

        size_t di_new_ctx   = find_input_slot(&dinc, "new_ctx");
        size_t di_noise_emb = find_input_slot(&dinc, "noise_emb");
        size_t di_ctx_cos   = find_input_slot(&dinc, "ctx_cos");
        size_t di_ctx_sin   = find_input_slot(&dinc, "ctx_sin");
        size_t di_noise_cos = find_input_slot(&dinc, "noise_cos");
        size_t di_noise_sin = find_input_slot(&dinc, "noise_sin");
        size_t di_ctx_start = find_input_slot(&dinc, "ctx_start");
        size_t di_ctx_valid = find_input_slot(&dinc, "ctx_valid");
        size_t di_total_ctx = find_input_slot(&dinc, "total_ctx");
        size_t di_cache[12];
        for (int l = 0; l < 6; l++) {
            char kn[16], vn[16];
            snprintf(kn, sizeof(kn), "kc%d", l);
            snprintf(vn, sizeof(vn), "vc%d", l);
            di_cache[2 * l + 0] = find_input_slot(&dinc, kn);
            di_cache[2 * l + 1] = find_input_slot(&dinc, vn);
        }

        uint16_t *pfeats = malloc(1552u * 16384u * sizeof(uint16_t));
        float *mbuf = malloc(16u * 2048u * sizeof(float));
        uint16_t *nemb = malloc(16u * 2048u * 2u);
        uint16_t *cchunk = malloc(16u * 16384u * 2u);
        int32_t *out_toks = malloc((size_t)(max_gen + 32) * sizeof(int32_t));
        OK(pfeats && mbuf && nemb && cchunk && out_toks);
        for (int r = 1; r < 16; r++) memcpy(nemb + r * 2048, mask_emb, 2048 * 2);

        char out_path[512];
        snprintf(out_path, sizeof(out_path), "%s/eval_out.bin", out_dir);
        FILE *of = fopen(out_path, "wb"); OK(of);
        OK(fwrite(&n_prompts, sizeof(int32_t), 1, of) == 1);

        for (int qi = 0; qi < n_prompts; qi++) {
            int32_t plen = 0;
            OK(fread(&plen, sizeof(int32_t), 1, bf) == 1 && plen > 0 && plen <= 1536);
            int32_t ptoks[1552];
            memset(ptoks, 0, sizeof(ptoks));
            OK(fread(ptoks, sizeof(int32_t), (size_t)plen, bf) == (size_t)plen);

            zero_staged_t16_states(&t16);
            for (size_t c = 0; c < 12; c++) slot_zero(&dinc.s[di_cache[c]]);
            memset(pfeats, 0, (size_t)(plen + 16) * 16384u * sizeof(uint16_t));

            int64_t qt0 = now_ns();
            int32_t first_tok = -1;
            int pf_step = t16.max_verify_rows;
            int nchunks = (plen + pf_step - 1) / pf_step;
            for (int ch = 0; ch < nchunks; ch++) {
                int32_t start = ch * pf_step;
                int32_t eff = (plen - start < pf_step) ? (plen - start) : pf_step;
                int32_t ids[16] = {0}, pos[16];
                for (int i = 0; i < 16; i++) { ids[i] = (i < eff) ? ptoks[start + i] : 0; pos[i] = start + i; }
                build_t16_mask(mbuf, start, eff);
                int32_t top1[16] = {0};
                run_staged_t16_step(&t16, ids, pos, (int16_t)eff, mbuf, (int64_t)(start + eff),
                                    true, NULL, NULL, (ch == nchunks - 1 ? top1 : NULL),
                                    pfeats + (size_t)start * 16384u, NULL);
                if (ch == nchunks - 1) first_tok = top1[eff - 1];
            }

            // Draft prime (always 16 rows per chunk)
            int dchunks = (plen + 15) / 16;
            for (int ch = 0; ch < dchunks; ch++) {
                int32_t st = ch * 16;
                int32_t vl = (plen - st < 16) ? (plen - st) : 16;
                int32_t tot = st + vl;
                if (ch == dchunks - 1) lookup_embed_row(&ce, first_tok, nemb);
                else memset(nemb, 0, 2048 * 2);
                slot_write(&dinc.s[di_new_ctx], pfeats + (size_t)st * 16384u, 16u * 16384u * 2u);
                slot_write(&dinc.s[di_noise_emb], nemb, 16u * 2048u * 2u);
                slot_write(&dinc.s[di_ctx_cos], rope_cos + (size_t)st * 128u, 16u * 128u * 2u);
                slot_write(&dinc.s[di_ctx_sin], rope_sin + (size_t)st * 128u, 16u * 128u * 2u);
                slot_write(&dinc.s[di_noise_cos], rope_cos + (size_t)tot * 128u, 16u * 128u * 2u);
                slot_write(&dinc.s[di_noise_sin], rope_sin + (size_t)tot * 128u, 16u * 128u * 2u);
                slot_write(&dinc.s[di_ctx_start], &st, 4);
                slot_write(&dinc.s[di_ctx_valid], &vl, 4);
                slot_write(&dinc.s[di_total_ctx], &tot, 4);
                run_dinc_step(&dinc, di_cache);
            }

            int emitted = 0, qrounds = 0, qacc = 0, qprop = 0, hit_eos = 0;
            int32_t cur_pos = plen;
            int32_t anchor = first_tok;
            out_toks[emitted++] = first_tok;
            if (first_tok == 248046 || first_tok == 248044) hit_eos = 1;
            int32_t p_start = plen, p_valid = 0;

            while (!hit_eos && emitted < max_gen && cur_pos + 16 <= 2048) {
                int rem = max_gen - emitted;
                int eff_len = (rem < t16.max_verify_rows) ? rem : t16.max_verify_rows;
                if (qrounds > 0) {
                    int32_t tot = p_start + p_valid;
                    lookup_embed_row(&ce, anchor, nemb);
                    slot_write(&dinc.s[di_new_ctx], cchunk, 16u * 16384u * 2u);
                    slot_write(&dinc.s[di_noise_emb], nemb, 16u * 2048u * 2u);
                    slot_write(&dinc.s[di_ctx_cos], rope_cos + (size_t)p_start * 128u, 16u * 128u * 2u);
                    slot_write(&dinc.s[di_ctx_sin], rope_sin + (size_t)p_start * 128u, 16u * 128u * 2u);
                    slot_write(&dinc.s[di_noise_cos], rope_cos + (size_t)tot * 128u, 16u * 128u * 2u);
                    slot_write(&dinc.s[di_noise_sin], rope_sin + (size_t)tot * 128u, 16u * 128u * 2u);
                    slot_write(&dinc.s[di_ctx_start], &p_start, 4);
                    slot_write(&dinc.s[di_ctx_valid], &p_valid, 4);
                    slot_write(&dinc.s[di_total_ctx], &tot, 4);
                    run_dinc_step(&dinc, di_cache);
                }
                {
                    NN_Tensor *in_dh[1] = { dinc.t[dinc.ni + 0] };
                    NN(OH_NNExecutor_RunSync(dhead.e, in_dh, 1, dhead.t + dhead.ni, dhead.no));
                }
                int32_t dtop[16];
                slot_read(&dhead.s[dhead.ni + 0], dtop, 64);

                int32_t block[16], pos_arr[16];
                block[0] = anchor;
                for (int i = 1; i < 16; i++) block[i] = (i < eff_len) ? dtop[i] : 0;
                for (int i = 0; i < 16; i++) pos_arr[i] = cur_pos + i;
                build_t16_mask(mbuf, cur_pos, eff_len);

                int32_t consumed = 0, following = 0;
                run_staged_t16_step(&t16, block, pos_arr, (int16_t)eff_len, mbuf,
                                    (int64_t)(cur_pos + eff_len), false,
                                    &consumed, &following, NULL, cchunk, NULL);
                int accepted = consumed - 1;
                for (int i = 1; i <= accepted && emitted < max_gen; i++) {
                    out_toks[emitted++] = block[i];
                    if (block[i] == 248046 || block[i] == 248044) { hit_eos = 1; break; }
                }
                if (!hit_eos && emitted < max_gen) {
                    out_toks[emitted++] = following;
                    if (following == 248046 || following == 248044) hit_eos = 1;
                }
                p_start = cur_pos;
                p_valid = consumed;
                cur_pos += consumed;
                anchor = following;
                qprop += (eff_len - 1);
                qacc += accepted;
                qrounds++;
            }
            int32_t out_n = emitted;
            OK(fwrite(&out_n, sizeof(int32_t), 1, of) == 1);
            OK(fwrite(out_toks, sizeof(int32_t), (size_t)out_n, of) == (size_t)out_n);
            fflush(of);
            printf("EVAL_Q %d plen=%d emitted=%d eos=%d rounds=%d acc=%d/%d (mean_acc=%.2f) ms=%.1f\n",
                   qi, plen, emitted, hit_eos, qrounds, qacc, qprop,
                   qrounds ? (double)qacc / (double)qrounds : 0.0, ns_to_ms(now_ns() - qt0));
        }
        fclose(of); fclose(bf);
        unload_model(&dhead); unload_model(&dinc); unload_staged_t16(&t16);
        free(pfeats); free(mbuf); free(nemb); free(cchunk); free(out_toks);
        free(rope_cos); free(rope_sin);
        return 0;
    }

    int32_t prompt[1024];
    FILE *pf = fopen(prompt_bin, "rb"); OK(pf);
    OK(fread(prompt, sizeof(int32_t), 1024, pf) == 1024);
    fclose(pf);

    uint16_t *prefill_feats = malloc(1024u * 16384u * sizeof(uint16_t));
    float *mask_buf = malloc(16u * 2048u * sizeof(float));
    OK(prefill_feats && mask_buf);

    char pbuf[512];
    StagedT16 t16;
    bool t16_loaded = false;
    Model dinc = {0}, dhead = {0};
    bool draft_loaded = false;
    int32_t first_token = -1;
    int64_t prefill_ns = 0;
    void *saved_states[80] = {0};
    size_t saved_bytes[80] = {0};

    // Draft-first load order: load 736 MB Draft BEFORE 12 GB 40L Target so Draft sits in contiguous physical RAM!
    if (do_dflash) {
        char dir[512];
        int64_t df_load_t0 = now_ns();
        const char *draft_dir = getenv("DFLASH_DRAFT_DIR");
        if (!draft_dir || !*draft_dir) draft_dir = "draft6-fast-v3";
        const char *dhead_dir = getenv("DFLASH_DHEAD_DIR");
        if (!dhead_dir || !*dhead_dir) dhead_dir = "vopt-draft-w4-head";
        snprintf(dir, sizeof(dir), "%s/%s", board_root, draft_dir);
        int64_t dinc_load_ns = load_model(&dinc, dev, dir, "draft6_inc");
        OK(dinc.ni == 21 && dinc.no == 13);
        snprintf(dir, sizeof(dir), "%s/%s", board_root, dhead_dir);
        int64_t dhead_load_ns = load_model(&dhead, dev, dir, "draft_w4_head");
        OK(dhead.ni == 1 && dhead.no == 1);
        draft_loaded = true;
        int64_t df_load_ns = now_ns() - df_load_t0;
        printf("DRAFT_LOAD_MS %.3f (dinc=%.3f dhead=%.3f)\n",
               ns_to_ms(df_load_ns), ns_to_ms(dinc_load_ns), ns_to_ms(dhead_load_ns));
    }

    if (do_prefill) {
        // =========================================================================
        // PHASE 1: SHARED 40-LAYER CHUNKED PREFILL (64 chunks x 16 = 1024 tokens)
        // =========================================================================
        int64_t t16_load_ns = load_staged_t16(&t16, dev, board_root, blk_prefix);
        t16_loaded = true;
        printf("T16_40L_LOAD_MS %.3f\n", ns_to_ms(t16_load_ns));
        zero_staged_t16_states(&t16);

        VerifyBreakdown prefill_bd = {0};
        int64_t prefill_t0 = now_ns();
        for (int chunk = 0; chunk < 64; chunk++) {
            int32_t start = chunk * 16;
            int32_t pos[16];
            for (int i = 0; i < 16; i++) pos[i] = start + i;
            build_t16_mask(mask_buf, start, 16);
            int32_t top1[16] = {0};
            run_staged_t16_step(&t16, prompt + start, pos, 16, mask_buf, (int64_t)(start + 16),
                                true, NULL, NULL, (chunk == 63 ? top1 : NULL),
                                prefill_feats + (size_t)start * 16384u, &prefill_bd);
            if (chunk == 63) first_token = top1[15];
            if (chunk == 0 || chunk == 63) {
                printf("PREFILL_CHUNK %02d elapsed_ms=%.2f\n", chunk, ns_to_ms(now_ns() - prefill_t0));
            }
        }
        prefill_ns = now_ns() - prefill_t0;
        printf("PREFILL_COMPLETE_MS %.3f first_token=%d (per_chunk_avg=%.2fms embed=%.2f blocks=%.2f head=%.2f commit=%.2f copy=%.2f)\n",
               ns_to_ms(prefill_ns), first_token,
               ns_to_ms(prefill_ns) / 64.0,
               ns_to_ms(prefill_bd.embed_ns) / 64.0,
               ns_to_ms(prefill_bd.blocks_ns) / 64.0,
               ns_to_ms(prefill_bd.head_ns) / 64.0,
               ns_to_ms(prefill_bd.commit_ns) / 64.0,
               ns_to_ms(prefill_bd.copy_ns) / 64.0);

        snprintf(pbuf, sizeof(pbuf), "%s/prefill_states.bin", out_dir);
        FILE *sf = fopen(pbuf, "wb"); OK(sf);
        OK(fwrite(&first_token, sizeof(int32_t), 1, sf) == 1);
        for (int b = 0; b < 10; b++) {
            for (int s = 0; s < 8; s++) {
                int idx = b * 8 + s;
                Slot *sl = &t16.blk[b].s[5 + s];
                saved_bytes[idx] = sl->bytes;
                saved_states[idx] = malloc(sl->bytes);
                OK(saved_states[idx]);
                slot_read(sl, saved_states[idx], sl->bytes);
                uint64_t sz = (uint64_t)sl->bytes;
                OK(fwrite(&sz, sizeof(uint64_t), 1, sf) == 1);
                OK(fwrite(saved_states[idx], 1, sl->bytes, sf) == sl->bytes);
            }
        }
        fclose(sf);
        snprintf(pbuf, sizeof(pbuf), "%s/prefill_feats.bin", out_dir);
        FILE *ff = fopen(pbuf, "wb"); OK(ff);
        OK(fwrite(prefill_feats, sizeof(uint16_t), 1024u * 16384u, ff) == 1024u * 16384u);
        fclose(ff);
        printf("PREFILL_SNAPSHOT_SAVED\n");
        if (!do_dflash) {
            unload_staged_t16(&t16);
            t16_loaded = false;
        }
    } else {
        snprintf(pbuf, sizeof(pbuf), "%s/prefill_states.bin", out_dir);
        FILE *sf = fopen(pbuf, "rb"); OK(sf);
        OK(fread(&first_token, sizeof(int32_t), 1, sf) == 1);
        for (int idx = 0; idx < 80; idx++) {
            uint64_t sz = 0;
            OK(fread(&sz, sizeof(uint64_t), 1, sf) == 1);
            saved_bytes[idx] = (size_t)sz;
            saved_states[idx] = malloc(saved_bytes[idx]);
            OK(saved_states[idx]);
            OK(fread(saved_states[idx], 1, saved_bytes[idx], sf) == saved_bytes[idx]);
        }
        fclose(sf);
        if (do_dflash) {
            snprintf(pbuf, sizeof(pbuf), "%s/prefill_feats.bin", out_dir);
            FILE *ff = fopen(pbuf, "rb"); OK(ff);
            OK(fread(prefill_feats, sizeof(uint16_t), 1024u * 16384u, ff) == 1024u * 16384u);
            fclose(ff);
        }
        printf("PREFILL_SNAPSHOT_LOADED first_token=%d\n", first_token);
    }

    int32_t df_out[256] = {0};
    int64_t df_prime_ns = 0, df_decode_ns = 0;
    int rounds = 0, full_draft_calls = 0, total_proposals = 0, total_accepted = 0;
    double avg_draft_ms = 0.0, avg_verify_ms = 0.0, df_decode_ms = 0.0, df_tok_s = 0.0, df_with_prime_tok_s = 0.0;
    double mean_accept = 0.0, mean_emit = 0.0;
    uint16_t *noise_emb = NULL, *ctx_chunk = NULL;

    if (do_dflash) {
        OK(draft_loaded);
        if (!t16_loaded) {
            int64_t t16_load_ns = load_staged_t16(&t16, dev, board_root, blk_prefix);
            t16_loaded = true;
            printf("T16_40L_LOAD_MS %.3f\n", ns_to_ms(t16_load_ns));
            for (int b = 0; b < 10; b++) {
                for (int s = 0; s < 8; s++) {
                    int idx = b * 8 + s;
                    slot_write(&t16.blk[b].s[5 + s], saved_states[idx], saved_bytes[idx]);
                }
            }
        }

    size_t di_new_ctx   = find_input_slot(&dinc, "new_ctx");
    size_t di_noise_emb = find_input_slot(&dinc, "noise_emb");
    size_t di_ctx_cos   = find_input_slot(&dinc, "ctx_cos");
    size_t di_ctx_sin   = find_input_slot(&dinc, "ctx_sin");
    size_t di_noise_cos = find_input_slot(&dinc, "noise_cos");
    size_t di_noise_sin = find_input_slot(&dinc, "noise_sin");
    size_t di_ctx_start = find_input_slot(&dinc, "ctx_start");
    size_t di_ctx_valid = find_input_slot(&dinc, "ctx_valid");
    size_t di_total_ctx = find_input_slot(&dinc, "total_ctx");
    size_t di_cache[12];
    for (int l = 0; l < 6; l++) {
        char kn[16], vn[16];
        snprintf(kn, sizeof(kn), "kc%d", l);
        snprintf(vn, sizeof(vn), "vc%d", l);
        di_cache[2 * l + 0] = find_input_slot(&dinc, kn);
        di_cache[2 * l + 1] = find_input_slot(&dinc, vn);
    }
    for (size_t c = 0; c < 12; c++) slot_zero(&dinc.s[di_cache[c]]);

    noise_emb = malloc(16u * 2048u * 2u);
    ctx_chunk = malloc(16u * 16384u * 2u);
    OK(noise_emb && ctx_chunk);
    for (int r = 1; r < 16; r++) memcpy(noise_emb + r * 2048, mask_emb, 2048 * 2);

    // Prime Draft KV cache with 64 chunks of 16 prefill features (0..1023)
    int64_t df_prime_t0 = now_ns();
    for (int chunk = 0; chunk < 64; chunk++) {
        int32_t st = chunk * 16;
        int32_t vl = 16;
        int32_t tot = st + 16;
        if (chunk == 63) lookup_embed_row(&ce, first_token, noise_emb);
        else memset(noise_emb, 0, 2048 * 2);
        slot_write(&dinc.s[di_new_ctx], prefill_feats + (size_t)st * 16384u, 16u * 16384u * 2u);
        slot_write(&dinc.s[di_noise_emb], noise_emb, 16u * 2048u * 2u);
        slot_write(&dinc.s[di_ctx_cos], rope_cos + (size_t)st * 128u, 16u * 128u * 2u);
        slot_write(&dinc.s[di_ctx_sin], rope_sin + (size_t)st * 128u, 16u * 128u * 2u);
        slot_write(&dinc.s[di_noise_cos], rope_cos + (size_t)tot * 128u, 16u * 128u * 2u);
        slot_write(&dinc.s[di_noise_sin], rope_sin + (size_t)tot * 128u, 16u * 128u * 2u);
        slot_write(&dinc.s[di_ctx_start], &st, 4);
        slot_write(&dinc.s[di_ctx_valid], &vl, 4);
        slot_write(&dinc.s[di_total_ctx], &tot, 4);
        run_dinc_step(&dinc, di_cache);
    }
    df_prime_ns = now_ns() - df_prime_t0;
    printf("DFLASH_PRIME_MS %.3f\n", ns_to_ms(df_prime_ns));

    df_out[0] = first_token;
    int emitted = 1;
    int32_t anchor = first_token;
    int32_t cur_pos = 1024;
    int64_t sum_full_draft_ns = 0, sum_draft_core_ns = 0, sum_draft_head_ns = 0;
    int64_t sum_verify_ns = 0;
    VerifyBreakdown ver_bd = {0};

    int32_t pending_start = 1024, pending_valid = 0;
    int64_t df_decode_t0 = now_ns();
    while (emitted < max_gen) {
        int rem = max_gen - emitted;
        int eff_len = (rem < t16.max_verify_rows) ? rem : t16.max_verify_rows;

        // Stage 1: Draft (15 candidate tokens for positions 1..15)
        int64_t dt0 = now_ns();
        int64_t dcore_ns = 0;
        if (rounds > 0) {
            int32_t tot = pending_start + pending_valid;
            lookup_embed_row(&ce, anchor, noise_emb);
            slot_write(&dinc.s[di_new_ctx], ctx_chunk, 16u * 16384u * 2u);
            slot_write(&dinc.s[di_noise_emb], noise_emb, 16u * 2048u * 2u);
            slot_write(&dinc.s[di_ctx_cos], rope_cos + (size_t)pending_start * 128u, 16u * 128u * 2u);
            slot_write(&dinc.s[di_ctx_sin], rope_sin + (size_t)pending_start * 128u, 16u * 128u * 2u);
            slot_write(&dinc.s[di_noise_cos], rope_cos + (size_t)tot * 128u, 16u * 128u * 2u);
            slot_write(&dinc.s[di_noise_sin], rope_sin + (size_t)tot * 128u, 16u * 128u * 2u);
            slot_write(&dinc.s[di_ctx_start], &pending_start, 4);
            slot_write(&dinc.s[di_ctx_valid], &pending_valid, 4);
            slot_write(&dinc.s[di_total_ctx], &tot, 4);
            run_dinc_step(&dinc, di_cache);
            dcore_ns = now_ns() - dt0;
            sum_draft_core_ns += dcore_ns;
        }
        int64_t dh0 = now_ns();
        {
            NN_Tensor *in_dh[1] = { dinc.t[dinc.ni + 0] };
            NN(OH_NNExecutor_RunSync(dhead.e, in_dh, 1, dhead.t + dhead.ni, dhead.no));
        }
        int32_t dtop[16];
        slot_read(&dhead.s[dhead.ni + 0], dtop, 64);
        int64_t dt1 = now_ns();
        int64_t dhead_ns = dt1 - dh0;
        sum_draft_head_ns += dhead_ns;
        if (rounds > 0) {
            sum_full_draft_ns += (dt1 - dt0);
            full_draft_calls++;
        }

        // Stage 2: 40-Layer Target T16 Verify (16 tokens: 1 anchor + 15 candidates)
        int32_t block[16], pos_arr[16];
        block[0] = anchor;
        for (int i = 1; i < 16; i++) block[i] = (i < eff_len) ? dtop[i] : 0;
        for (int i = 0; i < 16; i++) pos_arr[i] = cur_pos + i;
        build_t16_mask(mask_buf, cur_pos, eff_len);

        int32_t consumed = 0, following = 0;
        int64_t vt0 = now_ns();
        run_staged_t16_step(&t16, block, pos_arr, (int16_t)eff_len, mask_buf,
                            (int64_t)(cur_pos + eff_len), false,
                            &consumed, &following, NULL, ctx_chunk, &ver_bd);
        int64_t vt1 = now_ns();
        sum_verify_ns += (vt1 - vt0);

        int accepted = consumed - 1;
        for (int i = 1; i <= accepted && emitted < max_gen; i++) df_out[emitted++] = block[i];
        if (emitted < max_gen) df_out[emitted++] = following;

        printf("ROUND %02d pos=%d eff=%d accepted=%d consumed=%d emitted=%d draft_ms=%.2f (core=%.2f head=%.2f) verify_ms=%.2f\n",
               rounds, cur_pos, eff_len, accepted, consumed, emitted,
               ns_to_ms(dt1 - dt0), ns_to_ms(dcore_ns), ns_to_ms(dhead_ns), ns_to_ms(vt1 - vt0));

        pending_start = cur_pos;
        pending_valid = consumed;
        cur_pos += consumed;
        anchor = following;
        total_proposals += (eff_len - 1);
        total_accepted += accepted;
        rounds++;
    }
    df_decode_ns = now_ns() - df_decode_t0;

    unload_model(&dhead);
    unload_model(&dinc);
    unload_staged_t16(&t16);
    t16_loaded = false;

    snprintf(pbuf, sizeof(pbuf), "%s/dflash_output.bin", out_dir);
    FILE *df_f = fopen(pbuf, "wb"); OK(df_f);
    OK(fwrite(df_out, sizeof(int32_t), (size_t)max_gen, df_f) == (size_t)max_gen);
    fclose(df_f);

    avg_verify_ms = rounds ? (ns_to_ms(sum_verify_ns) / (double)rounds) : 0.0;
    avg_draft_ms  = full_draft_calls ? (ns_to_ms(sum_full_draft_ns) / (double)full_draft_calls) : 0.0;
    double avg_dcore_ms  = full_draft_calls ? (ns_to_ms(sum_draft_core_ns) / (double)full_draft_calls) : 0.0;
    double avg_dhead_ms  = rounds ? (ns_to_ms(sum_draft_head_ns) / (double)rounds) : 0.0;
    if (g_cm_calls > 0) {
        printf("FAST_COMMIT_SUB_MS calls=%d cpu_parallel_ms=%.2f gdn20_npu_ms=%.2f (h0=%.2f h1=%.2f)\n",
               g_cm_calls, ns_to_ms(g_cm_cpu_ns) / g_cm_calls,
               ns_to_ms(g_cm_gdn_ns) / g_cm_calls,
               ns_to_ms(g_cm_h0_ns) / g_cm_calls,
               ns_to_ms(g_cm_h1_ns) / g_cm_calls);
    }
    printf("VERIFY_40L_BREAKDOWN avg_total_ms=%.2f embed_ms=%.2f blocks_ms=%.2f head_ms=%.2f commit_ms=%.2f copy_ms=%.2f\n",
           avg_verify_ms,
           ns_to_ms(ver_bd.embed_ns) / rounds,
           ns_to_ms(ver_bd.blocks_ns) / rounds,
           ns_to_ms(ver_bd.head_ns) / rounds,
           ns_to_ms(ver_bd.commit_ns) / rounds,
           ns_to_ms(ver_bd.copy_ns) / rounds);
    printf("VERIFY_40L_BLOCKS_MS");
    for (int b = 0; b < 10; b++) printf(" b%d=%.2f", b, ns_to_ms(ver_bd.block_each_ns[b]) / rounds);
    printf("\n");
    printf("DRAFT_6L_BREAKDOWN avg_single_ms=%.2f core_ms=%.2f head_ms=%.2f (draft_gen_per_call=15 verify_tokens_per_call=16)\n",
           avg_draft_ms, avg_dcore_ms, avg_dhead_ms);

    df_decode_ms = ns_to_ms(df_decode_ns);
    df_tok_s = (double)(max_gen - 1) / (df_decode_ms / 1000.0);
    df_with_prime_tok_s = (double)(max_gen - 1) / ((df_decode_ms + ns_to_ms(df_prime_ns)) / 1000.0);
    mean_accept = rounds ? ((double)total_accepted / (double)rounds) : 0.0;
    mean_emit = rounds ? ((double)(max_gen - 1) / (double)rounds) : 0.0;
    }

    // =========================================================================
    // PHASE 3 (OPTIONAL): PATH A - 40L ORDINARY T1 DECODE (199 steps -> 200 tok)
    // =========================================================================
    double ord_compute_ms = 0.0, ord_switch_ms = 0.0, ord_tok_s = 0.0;
    int exact_matches = -1;
    if (do_ordinary) {
        int32_t ord_out[256];
        ord_out[0] = first_token;
        int64_t ord_sw0 = now_ns();
        StagedT1 t1;
        int64_t t1_load_ns = load_staged_t1(&t1, dev, board_root);
        for (int b = 0; b < 10; b++) {
            for (int s = 0; s < 8; s++) {
                int idx = b * 8 + s;
                slot_write(&t1.blk[b].s[3 + s], saved_states[idx], saved_bytes[idx]);
            }
        }
        int64_t ord_sw_ns = now_ns() - ord_sw0;
        ord_switch_ms = ns_to_ms(ord_sw_ns);
        printf("ORDINARY_SWITCH_MS %.3f (t1_load=%.3f)\n", ord_switch_ms, ns_to_ms(t1_load_ns));

        int64_t ord_t0 = now_ns();
        for (int step = 0; step < max_gen - 1; step++) {
            int32_t pos = 1024 + step;
            ord_out[step + 1] = run_staged_t1_step(&t1, ord_out[step], pos, (int64_t)pos + 1);
        }
        int64_t ord_ns = now_ns() - ord_t0;
        unload_staged_t1(&t1);

        ord_compute_ms = ns_to_ms(ord_ns);
        ord_tok_s = (double)(max_gen - 1) / (ord_compute_ms / 1000.0);
        printf("ORDINARY_DONE emitted=%d compute_ms=%.3f per_tok_ms=%.2f tok_s=%.3f\n",
               max_gen, ord_compute_ms, ord_compute_ms / (double)(max_gen - 1), ord_tok_s);

        snprintf(pbuf, sizeof(pbuf), "%s/ordinary_output.bin", out_dir);
        FILE *of = fopen(pbuf, "wb"); OK(of);
        OK(fwrite(ord_out, sizeof(int32_t), (size_t)max_gen, of) == (size_t)max_gen);
        fclose(of);

        if (!do_dflash) {
            snprintf(pbuf, sizeof(pbuf), "%s/dflash_output.bin", out_dir);
            FILE *df_r = fopen(pbuf, "rb");
            if (df_r) {
                if (fread(df_out, sizeof(int32_t), (size_t)max_gen, df_r) == (size_t)max_gen) {
                    exact_matches = 0;
                    for (int i = 0; i < max_gen; i++) if (ord_out[i] == df_out[i]) exact_matches++;
                }
                fclose(df_r);
            }
        } else {
            exact_matches = 0;
            for (int i = 0; i < max_gen; i++) if (ord_out[i] == df_out[i]) exact_matches++;
        }
    }

    printf("SUMMARY prefill_ms=%.3f df_prime_ms=%.3f df_decode_ms=%.3f df_tok_s=%.3f df_with_prime_tok_s=%.3f rounds=%d proposals=%d accepted=%d mean_accept=%.3f mean_emit=%.3f avg_draft_ms=%.2f avg_verify_ms=%.2f ord_compute_ms=%.3f ord_tok_s=%.3f ord_vs_df_match=%d/%d speedup=%.3fx\n",
           ns_to_ms(prefill_ns), ns_to_ms(df_prime_ns), df_decode_ms, df_tok_s, df_with_prime_tok_s,
           rounds, total_proposals, total_accepted, mean_accept, mean_emit,
           avg_draft_ms, avg_verify_ms, ord_compute_ms, ord_tok_s,
           exact_matches, max_gen, (ord_tok_s > 0.0 ? df_tok_s / ord_tok_s : 0.0));

    for (int i = 0; i < 80; i++) free(saved_states[i]);
    free(prefill_feats); free(mask_buf); free(rope_cos); free(rope_sin);
    free(noise_emb); free(ctx_chunk);
    return 0;
}
