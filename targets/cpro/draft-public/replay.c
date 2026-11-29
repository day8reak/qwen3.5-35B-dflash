/* OHOS NNRT replay for the public, fixed-shape six-layer Draft. */
#include <stdbool.h>
#include <neural_network_runtime/neural_network_core.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <linux/dma-buf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#define CHECK(call)                                                                                \
    do {                                                                                           \
        OH_NN_ReturnCode rc = (call);                                                              \
        if (rc != OH_NN_SUCCESS) {                                                                 \
            fprintf(stderr, "%s returned %d\n", #call, rc);                                        \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
#define REQUIRE(test)                                                                              \
    do {                                                                                           \
        if (!(test)) {                                                                             \
            fprintf(stderr, "Failed: %s\n", #test);                                                \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

typedef struct {
    NN_TensorDesc *desc;
    NN_Tensor *tensor;
    const char *name;
    OH_NN_DataType dtype;
    size_t bytes;
    int fd;
    void *data;
} Slot;

typedef struct {
    OH_NNCompilation *comp;
    OH_NNExecutor *exec;
    size_t inputs;
    Slot slots[6]; /* at most five inputs and one output */
} Graph;

static void cpu_access(int fd, uint64_t flags) {
    struct dma_buf_sync sync = {.flags = flags};
    int rc;
    do {
        rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
    } while (rc < 0 && errno == EINTR);
    REQUIRE(rc == 0);
}

static size_t accelerator(void) {
    const size_t *ids = NULL;
    uint32_t count = 0;
    CHECK(OH_NNDevice_GetAllDevicesID(&ids, &count));
    for (size_t i = 0; i < count; ++i) {
        OH_NN_DeviceType type;
        const char *name = NULL;
        CHECK(OH_NNDevice_GetType(ids[i], &type));
        CHECK(OH_NNDevice_GetName(ids[i], &name));
        if (type == OH_NN_ACCELERATOR) {
            printf("Accelerator %s\n", name);
            return ids[i];
        }
    }
    fprintf(stderr, "No NNRT accelerator\n");
    exit(1);
}

static void load_graph(Graph *g, const char *model) {
    size_t id = accelerator(), outputs = 0;
    g->comp = OH_NNCompilation_ConstructWithOfflineModelFile(model);
    REQUIRE(g->comp);
    CHECK(OH_NNCompilation_SetDevice(g->comp, id));
    CHECK(OH_NNCompilation_Build(g->comp));
    g->exec = OH_NNExecutor_Construct(g->comp);
    REQUIRE(g->exec);
    CHECK(OH_NNExecutor_GetInputCount(g->exec, &g->inputs));
    CHECK(OH_NNExecutor_GetOutputCount(g->exec, &outputs));
    REQUIRE(g->inputs >= 1 && g->inputs <= 5 && outputs == 1);
    for (size_t i = 0; i <= g->inputs; ++i) {
        Slot *s = &g->slots[i];
        s->desc = i < g->inputs ? OH_NNExecutor_CreateInputTensorDesc(g->exec, i)
                                : OH_NNExecutor_CreateOutputTensorDesc(g->exec, 0);
        REQUIRE(s->desc);
        CHECK(OH_NNTensorDesc_GetName(s->desc, &s->name));
        CHECK(OH_NNTensorDesc_GetDataType(s->desc, &s->dtype));
        CHECK(OH_NNTensorDesc_GetByteSize(s->desc, &s->bytes));
        int32_t *shape = NULL;
        size_t rank = 0, capacity = 0;
        CHECK(OH_NNTensorDesc_GetShape(s->desc, &shape, &rank));
        printf("%s %s dtype=%d bytes=%zu shape=", i < g->inputs ? "in" : "out", s->name, s->dtype,
               s->bytes);
        for (size_t j = 0; j < rank; ++j)
            printf("%s%d", j ? "x" : "", shape[j]);
        puts("");
        s->tensor = OH_NNTensor_Create(id, s->desc);
        REQUIRE(s->tensor);
        CHECK(OH_NNTensor_GetSize(s->tensor, &capacity));
        REQUIRE(capacity >= s->bytes);
        CHECK(OH_NNTensor_GetFd(s->tensor, &s->fd));
        s->data = OH_NNTensor_GetDataBuffer(s->tensor);
        REQUIRE(s->data);
    }
}

static void run(Graph *g) {
    NN_Tensor *args[6];
    for (size_t i = 0; i <= g->inputs; ++i)
        args[i] = g->slots[i].tensor;
    CHECK(OH_NNExecutor_RunSync(g->exec, args, g->inputs, args + g->inputs, 1));
}

static Slot *input(Graph *g, const char *name, OH_NN_DataType dtype, size_t bytes) {
    for (size_t i = 0; i < g->inputs; ++i) {
        Slot *s = &g->slots[i];
        if (strcmp(name, s->name) == 0) {
            REQUIRE(s->dtype == dtype && s->bytes == bytes);
            return s;
        }
    }
    fprintf(stderr, "Missing input %s\n", name);
    exit(1);
}

static void read_input(Slot *s, const char *path) {
    FILE *file = fopen(path, "rb");
    REQUIRE(file);
    cpu_access(s->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    REQUIRE(fread(s->data, 1, s->bytes, file) == s->bytes && fgetc(file) == EOF && !ferror(file));
    cpu_access(s->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    REQUIRE(fclose(file) == 0);
}

static void save(const char *path, const void *data, size_t bytes) {
    FILE *file = fopen(path, "wb");
    REQUIRE(file && fwrite(data, 1, bytes, file) == bytes && fclose(file) == 0);
}

static void save_output(Graph *g, OH_NN_DataType dtype, size_t bytes, const char *path) {
    Slot *s = &g->slots[g->inputs];
    REQUIRE(s->dtype == dtype && s->bytes == bytes);
    cpu_access(s->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    save(path, s->data, bytes);
    cpu_access(s->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
}

static void head(Graph *g, const char *head_file) {
    enum { rows = 16, width = 2048, tile = 512, vocab = 248320 };
    REQUIRE(g->inputs == 2);
    read_input(input(g, "x", OH_NN_FLOAT16, rows * width * 2), "out-hidden.bin");
    Slot *weight = input(g, "w", OH_NN_FLOAT16, tile * width * 2), *out = &g->slots[2];
    REQUIRE(out->dtype == OH_NN_FLOAT16 && out->bytes == rows * tile * 2);
    FILE *f = fopen(head_file, "rb");
    uint16_t *bf16 = malloc(weight->bytes);
    uint16_t *logits = malloc((rows - 1) * vocab * 2);
    REQUIRE(f && bf16 && logits);
    for (int j = 0; j < vocab; j += tile) {
        REQUIRE(fread(bf16, 1, weight->bytes, f) == weight->bytes);
        cpu_access(weight->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        for (size_t k = 0; k < tile * width; k += 8) {
            uint16x8_t v = vld1q_u16(bf16 + k);
            float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
            float32x4_t hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
            vst1q_f16((float16_t *)weight->data + k,
                      vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
        }
        cpu_access(weight->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        run(g);
        cpu_access(out->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        for (int row = 1; row < rows; ++row)
            memcpy(logits + (row - 1) * vocab + j, (uint16_t *)out->data + row * tile, tile * 2);
        cpu_access(out->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    }
    REQUIRE(fgetc(f) == EOF && !ferror(f) && fclose(f) == 0);
    save("out-logits.bin", logits, (rows - 1) * vocab * 2);
    free(logits);
    free(bf16);
    printf("Completed %d MatMulV3 head tiles\n", vocab / tile);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "Usage: replay {core|tokens} MODEL or replay head MODEL LM_HEAD_BF16\n");
        return 2;
    }
    setbuf(stdout, NULL);
    void *foundation = dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
    REQUIRE(foundation);
    Graph graph = {0};
    load_graph(&graph, argv[2]);
    if (strcmp(argv[1], "core") == 0 && argc == 3) {
        REQUIRE(graph.inputs == 5);
        read_input(input(&graph, "x", OH_NN_FLOAT16, 16 * 16384 * 2), "features.bin");
        read_input(input(&graph, "n", OH_NN_FLOAT16, 16 * 2048 * 2), "noise.bin");
        read_input(input(&graph, "co", OH_NN_FLOAT16, 32 * 128 * 2), "cos.bin");
        read_input(input(&graph, "si", OH_NN_FLOAT16, 32 * 128 * 2), "sin.bin");
        read_input(input(&graph, "blocked", OH_NN_BOOL, 16 * 32), "blocked.bin");
        run(&graph);
        save_output(&graph, OH_NN_FLOAT16, 16 * 2048 * 2, "out-hidden.bin");
    } else if (strcmp(argv[1], "head") == 0 && argc == 4) {
        head(&graph, argv[3]);
    } else if (strcmp(argv[1], "tokens") == 0 && argc == 3) {
        REQUIRE(graph.inputs == 1);
        read_input(input(&graph, "x", OH_NN_FLOAT16, 15 * 248320 * 2), "out-logits.bin");
        run(&graph);
        save_output(&graph, OH_NN_INT32, 15 * 4, "out-tokens.bin");
    } else
        return 2;
    for (size_t i = 0; i <= graph.inputs; ++i) {
        OH_NNTensor_Destroy(&graph.slots[i].tensor);
        OH_NNTensorDesc_Destroy(&graph.slots[i].desc);
    }
    OH_NNExecutor_Destroy(&graph.exec);
    OH_NNCompilation_Destroy(&graph.comp);
    dlclose(foundation);
    return 0;
}
