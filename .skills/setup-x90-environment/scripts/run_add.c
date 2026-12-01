#include <stdbool.h>
#include <dlfcn.h>
#ifdef X90_HIAI_PROFILE
#include "hiai_options.h"
#endif
#include <errno.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <neural_network_runtime/neural_network_core.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { OH_NN_ReturnCode status = (call); if (status != OH_NN_SUCCESS) { fprintf(stderr, "%s returned %d\n", #call, status); goto cleanup; } } while (0)
#define REQUIRE(test) do { if (!(test)) { fprintf(stderr, "Failed: %s\n", #test); goto cleanup; } } while (0)

static int sync_cpu_access(int fd, uint64_t flags) {
    struct dma_buf_sync request = {.flags = flags};
    int rc;
    do {
        rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &request);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) perror("DMA_BUF_IOCTL_SYNC");
    return rc;
}

static bool matches_tensor(OH_NN_DataType dtype, const int32_t *shape, size_t rank,
                           size_t bytes, const char *expected) {
    const char *type = dtype == OH_NN_FLOAT16 ? "fp16" : dtype == OH_NN_INT32 ? "i32" : NULL;
    if (!type || !shape || rank == 0 || rank > 8) return false;
    char spec[128];
    size_t used = (size_t)snprintf(spec, sizeof(spec), "%s:", type);
    size_t elements = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] < 1 || elements > SIZE_MAX / (size_t)shape[i]) return false;
        elements *= (size_t)shape[i];
        int n = snprintf(spec + used, sizeof(spec) - used, "%s%d", i ? "x" : "", shape[i]);
        if (n < 0 || (size_t)n >= sizeof(spec) - used) return false;
        used += (size_t)n;
    }
    size_t width = dtype == OH_NN_FLOAT16 ? 2 : 4;
    return bytes % width == 0 && bytes / width == elements && strcmp(spec, expected) == 0;
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 6) {
        fprintf(stderr, "Usage: %s MODEL INPUT OUTPUT [INPUT_SPEC OUTPUT_SPEC]\n", argv[0]);
        return 2;
    }
    const char *specs[] = {argc == 6 ? argv[4] : "fp16:1x16x16x16",
                           argc == 6 ? argv[5] : "fp16:1x16x16x16"};
    size_t tensor_bytes[2] = {0, 0};
    int result = 1;
    FILE *file = NULL;
    OH_NNCompilation *compilation = NULL;
    OH_NNExecutor *executor = NULL;
    NN_TensorDesc *descs[2] = {NULL, NULL};
    NN_Tensor *tensors[2] = {NULL, NULL};
    int fds[2] = {-1, -1};
    void *buffers[2] = {NULL, NULL};
    const size_t *devices = NULL;
    uint32_t count = 0;
    size_t device_id = 0;
    int found = 0;
    void *foundation = dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
    if (!foundation) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    CHECK(OH_NNDevice_GetAllDevicesID(&devices, &count));
    for (uint32_t i = 0; i < count; ++i) {
        const char *name = NULL;
        OH_NN_DeviceType type = OH_NN_OTHERS;
        CHECK(OH_NNDevice_GetType(devices[i], &type));
        CHECK(OH_NNDevice_GetName(devices[i], &name));
        printf("Device %zu: %s, type %d\n", devices[i], name, type);
        if (!found && type == OH_NN_ACCELERATOR) {
            device_id = devices[i];
            found = 1;
        }
    }
    REQUIRE(found);
    compilation = OH_NNCompilation_ConstructWithOfflineModelFile(argv[1]);
    REQUIRE(compilation);
    CHECK(OH_NNCompilation_SetDevice(compilation, device_id));
#ifdef X90_HIAI_PROFILE
    const char *profile = getenv("X90_PROFILE_DIR");
    REQUIRE(profile && profile[0] == '/');
    __typeof__(&HMS_HiAIOptions_SetOmOptions) enable =
        (__typeof__(enable))dlsym(foundation, "HMS_HiAIOptions_SetOmOptions");
    REQUIRE(enable);
    CHECK(enable(compilation, HIAI_OM_TYPE_PROFILING, profile));
#endif
    CHECK(OH_NNCompilation_Build(compilation));
    executor = OH_NNExecutor_Construct(compilation);
    REQUIRE(executor);
    size_t input_count = 0, output_count = 0;
    CHECK(OH_NNExecutor_GetInputCount(executor, &input_count));
    CHECK(OH_NNExecutor_GetOutputCount(executor, &output_count));
    REQUIRE(input_count == 1 && output_count == 1);
    descs[0] = OH_NNExecutor_CreateInputTensorDesc(executor, 0);
    descs[1] = OH_NNExecutor_CreateOutputTensorDesc(executor, 0);
    for (int i = 0; i < 2; ++i) {
        size_t bytes = 0, capacity = 0, rank = 0;
        int32_t *shape = NULL;
        OH_NN_DataType dtype;
        REQUIRE(descs[i]);
        CHECK(OH_NNTensorDesc_GetDataType(descs[i], &dtype));
        CHECK(OH_NNTensorDesc_GetByteSize(descs[i], &bytes));
        CHECK(OH_NNTensorDesc_GetShape(descs[i], &shape, &rank));
        printf("%s dtype=%d, bytes=%zu, shape=", i == 0 ? "input" : "output", dtype, bytes);
        for (size_t j = 0; j < rank; ++j) printf("%s%d", j ? "x" : "", shape[j]);
        puts("");
        REQUIRE(matches_tensor(dtype, shape, rank, bytes, specs[i]));
        tensor_bytes[i] = bytes;
        tensors[i] = OH_NNTensor_Create(device_id, descs[i]);
        REQUIRE(tensors[i]);
        CHECK(OH_NNTensor_GetSize(tensors[i], &capacity));
        REQUIRE(capacity >= bytes);
        CHECK(OH_NNTensor_GetFd(tensors[i], &fds[i]));
        buffers[i] = OH_NNTensor_GetDataBuffer(tensors[i]);
        REQUIRE(buffers[i]);
    }
    file = fopen(argv[2], "rb");
    REQUIRE(file);
    REQUIRE(sync_cpu_access(fds[0], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) == 0);
    REQUIRE(fread(buffers[0], 1, tensor_bytes[0], file) == tensor_bytes[0] && fgetc(file) == EOF && !ferror(file));
    fclose(file);
    file = NULL;
    REQUIRE(sync_cpu_access(fds[0], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) == 0);
    CHECK(OH_NNExecutor_RunSync(executor, &tensors[0], 1, &tensors[1], 1));
    puts("OH_NNExecutor_RunSync succeeded");
    file = fopen(argv[3], "wb");
    REQUIRE(file);
    REQUIRE(sync_cpu_access(fds[1], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0);
    REQUIRE(fwrite(buffers[1], 1, tensor_bytes[1], file) == tensor_bytes[1] && fflush(file) == 0);
    REQUIRE(sync_cpu_access(fds[1], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) == 0);
    result = 0;
cleanup:
    if (file && fclose(file)) result = 1;
    for (int i = 1; i >= 0; --i) {
        if (tensors[i]) OH_NNTensor_Destroy(&tensors[i]);
        if (descs[i]) OH_NNTensorDesc_Destroy(&descs[i]);
    }
    if (executor) OH_NNExecutor_Destroy(&executor);
    if (compilation) OH_NNCompilation_Destroy(&compilation);
    dlclose(foundation);
    return result;
}
