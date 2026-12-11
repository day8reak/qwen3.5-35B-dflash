// Minimal KirinX90 CAModel launcher template for an ELF (.o) extracted from a compiled .omc.
//
// Build (replace $CANN_HOME and optional $LIBSTDCXX_DIR):
//   g++ -O2 -I"$CANN_HOME/include" sim_omc_elf_template.cpp \
//     -L"$LIBSTDCXX_DIR" -Wl,-rpath,"$LIBSTDCXX_DIR" \
//     -L"$CANN_HOME/tools/simulator/KirinX90/lib" -Wl,-rpath,"$CANN_HOME/tools/simulator/KirinX90/lib" \
//     -L"$CANN_HOME/x86_64-linux/lib64" -Wl,-rpath,"$CANN_HOME/x86_64-linux/lib64" \
//     -lascendcl -lruntime_camodel -lc_secshared -o sim_omc_elf
//
// Run with waveform capture:
//   bash .skills/x90-simulator-waveform/scripts/run_x90_sim.sh \
//     --mode fast --out /tmp/omc_sim --elf /path/to/kernel.o \
//     --json /tmp/omc_sim/swimlane.json -- ./sim_omc_elf /path/to/kernel.o <kernel_sym>

#include "acl/acl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

extern "C" {
struct rtDevBinary_t {
    uint32_t magic;
    uint32_t version;
    const void* data;
    uint64_t length;
};
int rtDevBinaryRegister(const rtDevBinary_t* bin, void** hdl);
int rtFunctionRegister(void* binHandle, const void* stubFunc, const char* stubName,
                       const void* kernelInfoExt, uint32_t funcMode);
int rtKernelLaunch(const void* stubFunc, uint32_t blockDim, void* args, uint32_t argsSize,
                   void* smDesc, void* stream);
int rtDevBinaryUnRegister(void* hdl);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <extracted_kernel.o> <kernel_symbol>\n", argv[0]);
        return 2;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "Failed to open ELF: %s\n", argv[1]);
        return 1;
    }
    std::vector<char> elf((std::istreambuf_iterator<char>(ifs)), {});

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 0x43554245 == RT_DEV_BINARY_MAGIC_ELF ("CUBE")
    rtDevBinary_t bin{0x43554245u, 0u, elf.data(), elf.size()};
    void* hdl = nullptr;
    int rc1 = rtDevBinaryRegister(&bin, &hdl);
    static int stub = 0;
    int rc2 = rtFunctionRegister(hdl, &stub, argv[2], argv[2], 0);

    // TODO: Replace buffer allocations, inputs, and tiling with your target operator's ABI.
    void *dIn = nullptr, *dOut = nullptr, *dWorkspace = nullptr, *dTiling = nullptr;
    aclrtMalloc(&dIn, 4096, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dOut, 4096, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dWorkspace, 4096, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dTiling, 4096, ACL_MEM_MALLOC_HUGE_FIRST);

    std::vector<void*> args = {dIn, dOut, dWorkspace, dTiling};
    int rc3 = rtKernelLaunch(&stub, 1, args.data(), args.size() * sizeof(void*), nullptr, stream);
    aclrtSynchronizeStream(stream);
    printf("Launched %s: reg=(%d,%d) launch=%d\n", argv[2], rc1, rc2, rc3);

    aclrtFree(dIn);
    aclrtFree(dOut);
    aclrtFree(dWorkspace);
    aclrtFree(dTiling);
    rtDevBinaryUnRegister(hdl);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
