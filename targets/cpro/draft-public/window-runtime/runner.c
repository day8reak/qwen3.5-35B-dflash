/* OHOS NNRT replay of CPro Target OMCs, including external weights. */
#include <stdbool.h>

#include <time.h>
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
    size_t outputs;
    Slot *slots;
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

static void load_graph_source(Graph *g, const char *model, const void *buffer, size_t size);
static void load_graph(Graph *g, const char *model) { load_graph_source(g, model, NULL, 0); }
static void load_graph_source(Graph *g, const char *model, const void *buffer, size_t size) {
    size_t id = accelerator();
    g->comp = buffer ? OH_NNCompilation_ConstructWithOfflineModelBuffer(buffer, size) : OH_NNCompilation_ConstructWithOfflineModelFile(model);
    REQUIRE(g->comp);
    CHECK(OH_NNCompilation_SetDevice(g->comp, id));
    CHECK(OH_NNCompilation_SetPerformanceMode(g->comp, OH_NN_PERFORMANCE_HIGH));
    CHECK(OH_NNCompilation_Build(g->comp));
    g->exec = OH_NNExecutor_Construct(g->comp);
    REQUIRE(g->exec);
    CHECK(OH_NNExecutor_GetInputCount(g->exec, &g->inputs));
    CHECK(OH_NNExecutor_GetOutputCount(g->exec, &g->outputs));
    REQUIRE(g->inputs && g->outputs && g->inputs < 65536 && g->outputs < 65536);
    g->slots = calloc(g->inputs + g->outputs, sizeof(*g->slots));
    REQUIRE(g->slots);
    for (size_t i = 0; i < g->inputs + g->outputs; ++i) {
        Slot *s = &g->slots[i];
        s->desc = i < g->inputs ? OH_NNExecutor_CreateInputTensorDesc(g->exec, i)
                                : OH_NNExecutor_CreateOutputTensorDesc(g->exec, i - g->inputs);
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
    NN_Tensor **args = calloc(g->inputs + g->outputs, sizeof(*args));
    REQUIRE(args);
    for (size_t i = 0; i < g->inputs + g->outputs; ++i)
        args[i] = g->slots[i].tensor;
    REQUIRE(fflush(stdout)==0);
    struct timespec a,b;
    clock_gettime(CLOCK_MONOTONIC,&a);
    OH_NN_ReturnCode status=OH_NNExecutor_RunSync(g->exec,args,g->inputs,args+g->inputs,g->outputs);
    clock_gettime(CLOCK_MONOTONIC,&b);
    fprintf(stderr,"RunSync high rc=%d elapsed_ms=%.3f\n",status,1000.0*(b.tv_sec-a.tv_sec)+(b.tv_nsec-a.tv_nsec)/1e6);
    CHECK(status);
    free(args);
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


int main(int argc, char **argv) {
    REQUIRE(argc == 3 || argc == 4);
    const bool inspect = strcmp(argv[1], "describe") == 0;
    REQUIRE(inspect || strcmp(argv[1], "run") == 0);
    void *foundation = dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
    REQUIRE(foundation);
    Graph graph = {0};
    load_graph(&graph, argv[2]);
    const bool external = argc == 4 && !inspect;
    OH_NN_ReturnCode (*release_weights)(OH_NNExecutor *) = NULL;
    if (external) {
        OH_NN_ReturnCode (*init_weights)(OH_NNExecutor *, const char *) =
            dlsym(foundation, "HMS_HiAIExecutor_InitWeights");
        if (!init_weights)
            init_weights = dlsym(RTLD_DEFAULT, "HMS_HiAIExecutor_InitWeights");
        release_weights = dlsym(foundation, "HMS_HiAIExecutor_DeinitWeights");
        if (!release_weights)
            release_weights = dlsym(RTLD_DEFAULT, "HMS_HiAIExecutor_DeinitWeights");
        REQUIRE(init_weights && release_weights);
        CHECK(init_weights(graph.exec, argv[3]));
        puts("External weights initialized");
    }
    if (!inspect) {
        for (size_t i = 0; i < graph.inputs; ++i) {
            char path[40];
            snprintf(path, sizeof(path), "input-%zu.bin", i);
            read_input(&graph.slots[i], path);
        }
        REQUIRE(graph.outputs==3);
        unsigned char *initial[3];
        for (unsigned j=0;j<3;++j) {
            initial[j]=malloc(graph.slots[graph.inputs+j].bytes);
            REQUIRE(initial[j]!=NULL);
        }
        for (unsigned trial=0;trial<12;++trial) {
            run(&graph);
            for (unsigned j=0;j<3;++j) {
                Slot *s=&graph.slots[graph.inputs+j];
                cpu_access(s->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
                if (trial==0) memcpy(initial[j],s->data,s->bytes);
                int equal=memcmp(initial[j],s->data,s->bytes)==0;
                printf("trial=%u output=%u stable=%d\n",trial,j,equal); REQUIRE(equal);
                cpu_access(s->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
            }
        }
        for (unsigned j=0;j<3;++j) free(initial[j]);
        for (size_t i = 0; i < graph.outputs; ++i) {
            Slot *slot = &graph.slots[graph.inputs + i];
            char path[40];
            snprintf(path, sizeof(path), "output-%zu.bin", i);
            cpu_access(slot->fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
            save(path, slot->data, slot->bytes);
            cpu_access(slot->fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
    }
    for (size_t i = 0; i < graph.inputs + graph.outputs; ++i) {
        OH_NNTensor_Destroy(&graph.slots[i].tensor);
        OH_NNTensorDesc_Destroy(&graph.slots[i].desc);
    }
    free(graph.slots);
    if (external) CHECK(release_weights(graph.exec));
    OH_NNExecutor_Destroy(&graph.exec);
    OH_NNCompilation_Destroy(&graph.comp);
    dlclose(foundation);
    return 0;
}
