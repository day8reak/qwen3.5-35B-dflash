// Copyright (c) 2026. Licensed under the Apache License, Version 2.0.
//
// A small NNRT offline-model benchmark runner using only the public NNRT C API.
// Build this source for the target with the OHOS Native SDK declared by the
// selected workspace target profile.

#include <chrono>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "neural_network_runtime/neural_network_runtime.h"

namespace {

using ReturnCode = OH_NN_ReturnCode;

struct Arguments {
    std::string model;
    std::string modelName;
    std::string output;
    std::string report;
    size_t warmup = 0;
    size_t iterations = 0;
    std::string performance = "none";
    std::string hiaiProfilingOutput;
    std::vector<std::pair<std::string, std::string>> extensions;
    std::vector<std::string> inputs;
};

std::string JsonEscape(const std::string& value)
{
    std::ostringstream out;
    for (unsigned char character : value) {
        switch (character) {
            case '\"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (character < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned int>(character) << std::dec;
                } else {
                    out << character;
                }
        }
    }
    return out.str();
}

std::string Quoted(const std::string& value)
{
    return "\"" + JsonEscape(value) + "\"";
}

template <typename T>
std::string NumberArray(const std::vector<T>& values)
{
    std::ostringstream out;
    out << '[';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << values[index];
    }
    out << ']';
    return out.str();
}

std::string DoubleArray(const std::vector<double>& values)
{
    std::ostringstream out;
    out << '[' << std::fixed << std::setprecision(9);
    for (size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << values[index];
    }
    out << ']';
    return out.str();
}

void WriteText(const std::string& path, const std::string& contents)
{
    std::ofstream stream(path, std::ios::out | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("cannot open report for writing: " + path);
    }
    stream << contents << '\n';
    if (!stream) {
        throw std::runtime_error("cannot write report: " + path);
    }
}

size_t ParseCount(const std::string& option, const std::string& value, size_t maximum)
{
    if (value.empty() || value.front() == '-') {
        throw std::runtime_error(option + " must be a nonnegative integer");
    }
    size_t parsedCharacters = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(value, &parsedCharacters, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(option + " must be a nonnegative integer");
    }
    if (parsedCharacters != value.size() || parsed > maximum) {
        throw std::runtime_error(option + " is outside its supported range");
    }
    return static_cast<size_t>(parsed);
}

std::string RequiredValue(int argc, char* argv[], int& index, const std::string& option)
{
    if (index + 1 >= argc) {
        throw std::runtime_error(option + " requires a value");
    }
    ++index;
    return argv[index];
}

std::pair<std::string, std::string> ParseExtension(const std::string& value)
{
    const size_t separator = value.find('=');
    if (separator == std::string::npos || separator == 0 || separator + 1 == value.size()) {
        throw std::runtime_error("--extension must be NAME=VALUE");
    }
    const std::string name = value.substr(0, separator);
    const std::string payload = value.substr(separator + 1);
    if (name == "ModelName") {
        throw std::runtime_error("ModelName is reserved; use --model-name");
    }
    for (unsigned char character : name) {
        const bool safe = (character >= 'a' && character <= 'z') ||
            (character >= 'A' && character <= 'Z') ||
            (character >= '0' && character <= '9') || character == '_' ||
            character == '.' || character == '-';
        if (!safe) {
            throw std::runtime_error("--extension contains an unsafe name");
        }
    }
    return {name, payload};
}

Arguments ParseArguments(int argc, char* argv[])
{
    Arguments result;
    bool inputSection = false;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (inputSection) {
            result.inputs.push_back(option);
        } else if (option == "--") {
            inputSection = true;
        } else if (option == "--model") {
            result.model = RequiredValue(argc, argv, index, option);
        } else if (option == "--model-name") {
            result.modelName = RequiredValue(argc, argv, index, option);
        } else if (option == "--output") {
            result.output = RequiredValue(argc, argv, index, option);
        } else if (option == "--report") {
            result.report = RequiredValue(argc, argv, index, option);
        } else if (option == "--warmup") {
            result.warmup = ParseCount(option, RequiredValue(argc, argv, index, option), 1000);
        } else if (option == "--iterations") {
            result.iterations = ParseCount(option, RequiredValue(argc, argv, index, option), 10000);
        } else if (option == "--performance") {
            result.performance = RequiredValue(argc, argv, index, option);
        } else if (option == "--hiai-profiling-output") {
            result.hiaiProfilingOutput = RequiredValue(argc, argv, index, option);
        } else if (option == "--extension") {
            result.extensions.push_back(ParseExtension(RequiredValue(argc, argv, index, option)));
        } else {
            throw std::runtime_error("unknown option: " + option);
        }
    }

    if (result.model.empty() || result.modelName.empty() || result.output.empty() || result.report.empty()) {
        throw std::runtime_error("--model, --model-name, --output and --report are required");
    }
    if (result.iterations == 0) {
        throw std::runtime_error("--iterations must be at least 1");
    }
    if (!inputSection || result.inputs.empty()) {
        throw std::runtime_error("at least one ordered input is required after --");
    }
    const std::vector<std::string> modes = {"none", "low", "medium", "high", "extreme"};
    bool foundMode = false;
    for (const auto& mode : modes) {
        foundMode = foundMode || result.performance == mode;
    }
    if (!foundMode) {
        throw std::runtime_error("unsupported --performance mode: " + result.performance);
    }
    return result;
}

class NnrtApi {
public:
    using ConstructFn = decltype(&OH_NNCompilation_ConstructWithOfflineModelFile);
    using AddExtensionFn = decltype(&OH_NNCompilation_AddExtensionConfig);
    using SetPerformanceFn = decltype(&OH_NNCompilation_SetPerformanceMode);
    using SetPriorityFn = decltype(&OH_NNCompilation_SetPriority);
    using BuildFn = decltype(&OH_NNCompilation_Build);
    using DestroyCompilationFn = decltype(&OH_NNCompilation_Destroy);
    using ConstructExecutorFn = decltype(&OH_NNExecutor_Construct);
    using DestroyExecutorFn = decltype(&OH_NNExecutor_Destroy);
    using GetCountFn = decltype(&OH_NNExecutor_GetInputCount);
    using CreateDescFn = decltype(&OH_NNExecutor_CreateInputTensorDesc);
    using DestroyDescFn = decltype(&OH_NNTensorDesc_Destroy);
    using CreateTensorFn = decltype(&OH_NNTensor_Create);
    using DestroyTensorFn = decltype(&OH_NNTensor_Destroy);
    using GetBufferFn = decltype(&OH_NNTensor_GetDataBuffer);
    using GetSizeFn = decltype(&OH_NNTensor_GetSize);
    using RunSyncFn = decltype(&OH_NNExecutor_RunSync);
    using GetDevicesFn = decltype(&OH_NNDevice_GetAllDevicesID);
    using GetDeviceNameFn = decltype(&OH_NNDevice_GetName);
    using GetDeviceTypeFn = decltype(&OH_NNDevice_GetType);

    const std::string& LibraryPath() const
    {
        static const std::string libraries =
            "linked:libneural_network_runtime.so,libneural_network_core.so";
        return libraries;
    }

    ConstructFn construct = &OH_NNCompilation_ConstructWithOfflineModelFile;
    AddExtensionFn addExtension = &OH_NNCompilation_AddExtensionConfig;
    SetPerformanceFn setPerformance = &OH_NNCompilation_SetPerformanceMode;
    SetPriorityFn setPriority = &OH_NNCompilation_SetPriority;
    BuildFn build = &OH_NNCompilation_Build;
    DestroyCompilationFn destroyCompilation = &OH_NNCompilation_Destroy;
    ConstructExecutorFn constructExecutor = &OH_NNExecutor_Construct;
    DestroyExecutorFn destroyExecutor = &OH_NNExecutor_Destroy;
    GetCountFn getInputCount = &OH_NNExecutor_GetInputCount;
    GetCountFn getOutputCount = &OH_NNExecutor_GetOutputCount;
    CreateDescFn createInputDesc = &OH_NNExecutor_CreateInputTensorDesc;
    CreateDescFn createOutputDesc = &OH_NNExecutor_CreateOutputTensorDesc;
    DestroyDescFn destroyDesc = &OH_NNTensorDesc_Destroy;
    CreateTensorFn createTensor = &OH_NNTensor_Create;
    DestroyTensorFn destroyTensor = &OH_NNTensor_Destroy;
    GetBufferFn getBuffer = &OH_NNTensor_GetDataBuffer;
    GetSizeFn getSize = &OH_NNTensor_GetSize;
    RunSyncFn runSync = &OH_NNExecutor_RunSync;
    GetDevicesFn getDevices = &OH_NNDevice_GetAllDevicesID;
    GetDeviceNameFn getDeviceName = &OH_NNDevice_GetName;
    GetDeviceTypeFn getDeviceType = &OH_NNDevice_GetType;
};

void ValidateHiaiProfilingPath(const std::string& path)
{
    const std::string prefix = "/data/local/tmp/";
    if (path.compare(0, prefix.size(), prefix) != 0 || path.size() <= prefix.size()) {
        throw std::runtime_error(
            "--hiai-profiling-output must be below /data/local/tmp");
    }
    if (path.size() > 240 || path.back() == '/') {
        throw std::runtime_error("--hiai-profiling-output has an invalid length or suffix");
    }
    bool componentHasCharacter = false;
    for (size_t index = prefix.size(); index < path.size(); ++index) {
        const unsigned char character = static_cast<unsigned char>(path[index]);
        if (character == '/') {
            if (!componentHasCharacter) {
                throw std::runtime_error(
                    "--hiai-profiling-output contains an empty path component");
            }
            componentHasCharacter = false;
            continue;
        }
        const bool safe = (character >= 'a' && character <= 'z') ||
            (character >= 'A' && character <= 'Z') ||
            (character >= '0' && character <= '9') || character == '_';
        if (!safe) {
            throw std::runtime_error(
                "--hiai-profiling-output components may contain only letters, digits, and '_'");
        }
        componentHasCharacter = true;
    }
    if (!componentHasCharacter) {
        throw std::runtime_error(
            "--hiai-profiling-output contains an empty final component");
    }
}

class HiaiFoundation {
public:
    using SetOmOptionsFn = ReturnCode (*)(OH_NNCompilation*, int32_t, const char*);
    using SetAsyncModeFn = ReturnCode (*)(OH_NNCompilation*, bool);

    explicit HiaiFoundation(const std::string& output) : output_(output)
    {
        handle_ = dlopen("libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
        if (handle_ == nullptr) {
            throw std::runtime_error(
                std::string("cannot load libhiai_foundation.so: ") + dlerror());
        }
        asyncMode_ = Resolve<SetAsyncModeFn>("HMS_HiAIOptions_SetAsyncModeEnable");
        if (!output_.empty()) {
            ValidateHiaiProfilingPath(output_);
            setOmOptions_ = Resolve<SetOmOptionsFn>("HMS_HiAIOptions_SetOmOptions");
        }
    }

    ~HiaiFoundation()
    {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }

    bool Loaded() const
    {
        return handle_ != nullptr;
    }

    bool ProfilingRequested() const
    {
        return !output_.empty();
    }

    ReturnCode SetSynchronous(OH_NNCompilation* compilation) const
    {
        if (asyncMode_ == nullptr) {
            throw std::runtime_error("HIAI async-mode symbol is not initialized");
        }
        return asyncMode_(compilation, false);
    }

    ReturnCode EnableProfiling(OH_NNCompilation* compilation) const
    {
        if (setOmOptions_ == nullptr) {
            throw std::runtime_error("HIAI OM profiling symbol is not initialized");
        }
        constexpr int32_t profilingMode = 1;
        return setOmOptions_(compilation, profilingMode, output_.c_str());
    }

private:
    template <typename Function>
    Function Resolve(const char* name)
    {
        dlerror();
        void* symbol = dlsym(handle_, name);
        const char* error = dlerror();
        if (error != nullptr || symbol == nullptr) {
            throw std::runtime_error(
                std::string("cannot resolve ") + name + ": " +
                (error == nullptr ? "null symbol" : error));
        }
        Function function = nullptr;
        static_assert(sizeof(function) == sizeof(symbol),
            "function and object pointers must have equal size on this target");
        std::memcpy(&function, &symbol, sizeof(symbol));
        return function;
    }

    std::string output_;
    void* handle_ = nullptr;
    SetAsyncModeFn asyncMode_ = nullptr;
    SetOmOptionsFn setOmOptions_ = nullptr;
};

void RequireSuccess(ReturnCode code, const std::string& stage)
{
    if (code != OH_NN_SUCCESS) {
        throw std::runtime_error(stage + " failed with NNRT return code " +
            std::to_string(static_cast<int32_t>(code)));
    }
}

size_t FileSize(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open input: " + path);
    }
    const std::streampos end = stream.tellg();
    if (end < 0 || static_cast<uint64_t>(end) > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("cannot determine input size: " + path);
    }
    return static_cast<size_t>(end);
}

void ReadExact(const std::string& path, void* destination, size_t size)
{
    if (destination == nullptr && size != 0) {
        throw std::runtime_error("NNRT returned a null tensor data buffer");
    }
    if (size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("input is too large for the runner: " + path);
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open input: " + path);
    }
    stream.read(static_cast<char*>(destination), static_cast<std::streamsize>(size));
    if (stream.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("short read from input: " + path);
    }
}

OH_NN_PerformanceMode PerformanceValue(const std::string& mode)
{
    if (mode == "low") return OH_NN_PERFORMANCE_LOW;
    if (mode == "medium") return OH_NN_PERFORMANCE_MEDIUM;
    if (mode == "high") return OH_NN_PERFORMANCE_HIGH;
    if (mode == "extreme") return OH_NN_PERFORMANCE_EXTREME;
    return OH_NN_PERFORMANCE_NONE;
}

struct ExtensionResult {
    std::string name;
    std::string value;
    ReturnCode returnCode = OH_NN_SUCCESS;
    bool automatic = false;
};

std::string ExtensionJson(const std::vector<ExtensionResult>& values)
{
    std::ostringstream out;
    out << '[';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index != 0) out << ',';
        out << "{\"name\":" << Quoted(values[index].name)
            << ",\"value\":" << Quoted(values[index].value)
            << ",\"return_code\":"
            << static_cast<int32_t>(values[index].returnCode)
            << ",\"automatic\":" << (values[index].automatic ? "true" : "false") << '}';
    }
    out << ']';
    return out.str();
}

class RuntimeObjects {
public:
    explicit RuntimeObjects(NnrtApi& api) : api_(api) {}

    ~RuntimeObjects()
    {
        for (auto*& tensor : outputTensors) {
            if (tensor != nullptr) api_.destroyTensor(&tensor);
        }
        for (auto*& tensor : inputTensors) {
            if (tensor != nullptr) api_.destroyTensor(&tensor);
        }
        for (auto*& desc : outputDescs) {
            if (desc != nullptr) api_.destroyDesc(&desc);
        }
        for (auto*& desc : inputDescs) {
            if (desc != nullptr) api_.destroyDesc(&desc);
        }
        if (executor != nullptr) api_.destroyExecutor(&executor);
        if (compilation != nullptr) api_.destroyCompilation(&compilation);
    }

    OH_NNCompilation* compilation = nullptr;
    OH_NNExecutor* executor = nullptr;
    std::vector<NN_TensorDesc*> inputDescs;
    std::vector<NN_TensorDesc*> outputDescs;
    std::vector<NN_Tensor*> inputTensors;
    std::vector<NN_Tensor*> outputTensors;

private:
    NnrtApi& api_;
};

struct RunResult {
    size_t deviceId = 0;
    std::string deviceName;
    OH_NN_DeviceType deviceType = OH_NN_OTHERS;
    std::string apiLibrary;
    bool performanceApiCalled = false;
    bool priorityApiCalled = false;
    bool hiaiFoundationLoaded = false;
    int32_t hiaiAsyncModeReturnCode = -1;
    bool hiaiProfilingRequested = false;
    bool hiaiProfilingSymbolResolved = false;
    int32_t hiaiProfilingReturnCode = -1;
    std::string hiaiProfilingOutput;
    std::vector<ExtensionResult> extensions;
    std::vector<size_t> inputSizes;
    std::vector<size_t> outputSizes;
    std::vector<double> warmupMs;
    std::vector<double> latenciesMs;
    size_t outputBytes = 0;
    bool inputRefillBeforeEachRun = true;
};

void Run(const Arguments& arguments, RunResult& result)
{
    NnrtApi api;
    result.hiaiProfilingRequested = !arguments.hiaiProfilingOutput.empty();
    result.hiaiProfilingOutput = arguments.hiaiProfilingOutput;
    HiaiFoundation hiai(arguments.hiaiProfilingOutput);
    result.hiaiFoundationLoaded = hiai.Loaded();
    result.hiaiProfilingSymbolResolved = hiai.ProfilingRequested();
    RuntimeObjects objects(api);
    result.apiLibrary = api.LibraryPath();

    const size_t* deviceIds = nullptr;
    uint32_t deviceCount = 0;
    RequireSuccess(api.getDevices(&deviceIds, &deviceCount), "OH_NNDevice_GetAllDevicesID");
    if (deviceIds == nullptr || deviceCount == 0) {
        throw std::runtime_error("NNRT reported no available devices");
    }
    bool foundHiai = false;
    for (uint32_t index = 0; index < deviceCount; ++index) {
        const char* candidateName = nullptr;
        const bool nameOk =
            api.getDeviceName(deviceIds[index], &candidateName) == OH_NN_SUCCESS;
        if (nameOk && candidateName != nullptr &&
            std::string(candidateName).find("HIAI_F") != std::string::npos) {
            result.deviceId = deviceIds[index];
            foundHiai = true;
            break;
        }
    }
    if (!foundHiai) {
        throw std::runtime_error("NNRT did not expose the required HIAI_F offline-model device");
    }
    RequireSuccess(api.getDeviceType(result.deviceId, &result.deviceType), "OH_NNDevice_GetType");
    const char* deviceName = nullptr;
    RequireSuccess(api.getDeviceName(result.deviceId, &deviceName), "OH_NNDevice_GetName");
    result.deviceName = deviceName == nullptr ? "" : deviceName;

    const size_t modelSize = FileSize(arguments.model);
    if (modelSize == 0) {
        throw std::runtime_error("offline model is empty: " + arguments.model);
    }
    objects.compilation = api.construct(arguments.model.c_str());
    if (objects.compilation == nullptr) {
        throw std::runtime_error("OH_NNCompilation_ConstructWithOfflineModelFile returned null");
    }

    for (const auto& extension : arguments.extensions) {
        ExtensionResult extensionResult {
            extension.first, extension.second, OH_NN_SUCCESS, false};
        extensionResult.returnCode = api.addExtension(objects.compilation, extension.first.c_str(),
            extension.second.data(), extension.second.size());
        result.extensions.push_back(extensionResult);
        RequireSuccess(extensionResult.returnCode,
            "OH_NNCompilation_AddExtensionConfig(" + extension.first + ")");
    }

    if (arguments.performance != "none") {
        result.performanceApiCalled = true;
        RequireSuccess(api.setPerformance(objects.compilation, PerformanceValue(arguments.performance)),
            "OH_NNCompilation_SetPerformanceMode");
    }
    result.priorityApiCalled = true;
    RequireSuccess(
        api.setPriority(objects.compilation, OH_NN_PRIORITY_HIGH),
        "OH_NNCompilation_SetPriority");
    const ReturnCode asyncCode = hiai.SetSynchronous(objects.compilation);
    result.hiaiAsyncModeReturnCode = static_cast<int32_t>(asyncCode);
    RequireSuccess(asyncCode, "HMS_HiAIOptions_SetAsyncModeEnable(false)");
    if (hiai.ProfilingRequested()) {
        const ReturnCode code = hiai.EnableProfiling(objects.compilation);
        result.hiaiProfilingReturnCode = static_cast<int32_t>(code);
        RequireSuccess(code, "HMS_HiAIOptions_SetOmOptions(PROFILING)");
    }
    RequireSuccess(api.build(objects.compilation), "OH_NNCompilation_Build");

    objects.executor = api.constructExecutor(objects.compilation);
    if (objects.executor == nullptr) {
        throw std::runtime_error("OH_NNExecutor_Construct returned null");
    }
    size_t inputCount = 0;
    size_t outputCount = 0;
    RequireSuccess(api.getInputCount(objects.executor, &inputCount), "OH_NNExecutor_GetInputCount");
    RequireSuccess(api.getOutputCount(objects.executor, &outputCount), "OH_NNExecutor_GetOutputCount");
    if (inputCount != arguments.inputs.size()) {
        throw std::runtime_error("ordered input count mismatch: model=" + std::to_string(inputCount) +
            " files=" + std::to_string(arguments.inputs.size()));
    }
    if (outputCount == 0) {
        throw std::runtime_error("model reported zero outputs");
    }

    for (size_t index = 0; index < inputCount; ++index) {
        NN_TensorDesc* desc = api.createInputDesc(objects.executor, index);
        if (desc == nullptr) throw std::runtime_error("failed to create input descriptor " + std::to_string(index));
        objects.inputDescs.push_back(desc);
        NN_Tensor* tensor = api.createTensor(result.deviceId, desc);
        if (tensor == nullptr) throw std::runtime_error("failed to create input tensor " + std::to_string(index));
        objects.inputTensors.push_back(tensor);
        size_t tensorSize = 0;
        RequireSuccess(api.getSize(tensor, &tensorSize), "OH_NNTensor_GetSize(input)");
        const size_t fileSize = FileSize(arguments.inputs[index]);
        if (fileSize != tensorSize) {
            throw std::runtime_error("input size mismatch at index " + std::to_string(index) +
                ": tensor=" + std::to_string(tensorSize) + " file=" + std::to_string(fileSize));
        }
        ReadExact(arguments.inputs[index], api.getBuffer(tensor), tensorSize);
        result.inputSizes.push_back(tensorSize);
    }

    for (size_t index = 0; index < outputCount; ++index) {
        NN_TensorDesc* desc = api.createOutputDesc(objects.executor, index);
        if (desc == nullptr) throw std::runtime_error("failed to create output descriptor " + std::to_string(index));
        objects.outputDescs.push_back(desc);
        NN_Tensor* tensor = api.createTensor(result.deviceId, desc);
        if (tensor == nullptr) throw std::runtime_error("failed to create output tensor " + std::to_string(index));
        objects.outputTensors.push_back(tensor);
        size_t tensorSize = 0;
        RequireSuccess(api.getSize(tensor, &tensorSize), "OH_NNTensor_GetSize(output)");
        result.outputSizes.push_back(tensorSize);
    }

    auto timedRun = [&]() {
        // Some offline graphs use in-place buffers. Restore the locked input
        // bytes before every invocation so a load-once distribution measures
        // identical requests. Input refill is deliberately outside RunSync
        // timing.
        for (size_t index = 0; index < objects.inputTensors.size(); ++index) {
            ReadExact(arguments.inputs[index], api.getBuffer(objects.inputTensors[index]),
                result.inputSizes[index]);
        }
        const auto start = std::chrono::steady_clock::now();
        RequireSuccess(api.runSync(objects.executor, objects.inputTensors.data(), objects.inputTensors.size(),
            objects.outputTensors.data(), objects.outputTensors.size()), "OH_NNExecutor_RunSync");
        const auto finish = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(finish - start).count();
    };
    for (size_t index = 0; index < arguments.warmup; ++index) {
        result.warmupMs.push_back(timedRun());
    }
    for (size_t index = 0; index < arguments.iterations; ++index) {
        result.latenciesMs.push_back(timedRun());
    }

    std::ofstream output(arguments.output, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open output: " + arguments.output);
    for (size_t index = 0; index < objects.outputTensors.size(); ++index) {
        size_t finalSize = 0;
        RequireSuccess(api.getSize(objects.outputTensors[index], &finalSize), "OH_NNTensor_GetSize(final output)");
        if (finalSize != result.outputSizes[index]) {
            throw std::runtime_error("dynamic output size changed; this static-tensor runner cannot serialize it safely");
        }
        void* buffer = api.getBuffer(objects.outputTensors[index]);
        if (buffer == nullptr && finalSize != 0) throw std::runtime_error("NNRT returned a null output buffer");
        if (finalSize > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("output tensor is too large for the runner");
        }
        output.write(static_cast<const char*>(buffer), static_cast<std::streamsize>(finalSize));
        if (!output) throw std::runtime_error("failed to write combined output");
        result.outputBytes += finalSize;
    }
    output.close();
    if (!output) throw std::runtime_error("failed to finalize combined output");
}

std::string RunnerTimingScope(const Arguments& arguments)
{
    if (!arguments.hiaiProfilingOutput.empty()) {
        return "load_once_single_hiai_profiled_call";
    }
    if (arguments.warmup == 0 && arguments.iterations == 1) {
        return "load_once_single_nnrt_run_sync";
    }
    return "load_once_executor_reuse_candidate";
}

std::string SuccessReport(const Arguments& arguments, const RunResult& result)
{
    std::ostringstream out;
    out << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"status\": \"PASS\",\n"
        << "  \"timing_scope\": " << Quoted(RunnerTimingScope(arguments)) << ",\n"
        << "  \"api_library\": " << Quoted(result.apiLibrary) << ",\n"
        << "  \"model_name\": " << Quoted(arguments.modelName) << ",\n"
        << "  \"device\": {\"id\": " << result.deviceId << ", \"name\": "
        << Quoted(result.deviceName) << ", \"type\": " << result.deviceType << "},\n"
        << "  \"performance_mode\": " << Quoted(arguments.performance) << ",\n"
        << "  \"performance_api_called\": " << (result.performanceApiCalled ? "true" : "false") << ",\n"
        << "  \"priority_api_called\": " << (result.priorityApiCalled ? "true" : "false") << ",\n"
        << "  \"offline_backend\": {\"library\": \"libhiai_foundation.so\", "
        << "\"loaded\": " << (result.hiaiFoundationLoaded ? "true" : "false")
        << ", \"device_name\": \"HIAI_F\", \"async_mode\": false, "
        << "\"async_mode_return_code\": " << result.hiaiAsyncModeReturnCode << "},\n"
        << "  \"hiai_om_profiling\": {\"requested\": "
        << (result.hiaiProfilingRequested ? "true" : "false")
        << ", \"symbol\": \"HMS_HiAIOptions_SetOmOptions\", \"mode\": 1, \"output\": "
        << Quoted(result.hiaiProfilingOutput) << ", \"symbol_resolved\": "
        << (result.hiaiProfilingSymbolResolved ? "true" : "false")
        << ", \"set_return_code\": " << result.hiaiProfilingReturnCode << "},\n"
        << "  \"extension_results\": " << ExtensionJson(result.extensions) << ",\n"
        << "  \"input_sizes\": " << NumberArray(result.inputSizes) << ",\n"
        << "  \"output_sizes\": " << NumberArray(result.outputSizes) << ",\n"
        << "  \"output_bytes\": " << result.outputBytes << ",\n"
        << "  \"input_refill_before_each_run\": "
        << (result.inputRefillBeforeEachRun ? "true" : "false") << ",\n"
        << "  \"warmup_ms\": " << DoubleArray(result.warmupMs) << ",\n"
        << "  \"latencies_ms\": " << DoubleArray(result.latenciesMs) << "\n"
        << '}';
    return out.str();
}

std::string FailureReport(
    const Arguments& arguments, const RunResult& result, const std::string& error)
{
    std::ostringstream out;
    out << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"status\": \"FAIL\",\n"
        << "  \"timing_scope\": " << Quoted(RunnerTimingScope(arguments)) << ",\n"
        << "  \"api_library\": " << Quoted(result.apiLibrary) << ",\n"
        << "  \"model_name\": " << Quoted(arguments.modelName) << ",\n"
        << "  \"device\": {\"id\": " << result.deviceId << ", \"name\": "
        << Quoted(result.deviceName) << ", \"type\": " << result.deviceType << "},\n"
        << "  \"performance_mode\": " << Quoted(arguments.performance) << ",\n"
        << "  \"performance_api_called\": "
        << (result.performanceApiCalled ? "true" : "false") << ",\n"
        << "  \"priority_api_called\": " << (result.priorityApiCalled ? "true" : "false") << ",\n"
        << "  \"offline_backend\": {\"library\": \"libhiai_foundation.so\", "
        << "\"loaded\": " << (result.hiaiFoundationLoaded ? "true" : "false")
        << ", \"device_name\": \"HIAI_F\", \"async_mode\": false, "
        << "\"async_mode_return_code\": " << result.hiaiAsyncModeReturnCode << "},\n"
        << "  \"hiai_om_profiling\": {\"requested\": "
        << (result.hiaiProfilingRequested ? "true" : "false")
        << ", \"symbol\": \"HMS_HiAIOptions_SetOmOptions\", \"mode\": 1, \"output\": "
        << Quoted(result.hiaiProfilingOutput) << ", \"symbol_resolved\": "
        << (result.hiaiProfilingSymbolResolved ? "true" : "false")
        << ", \"set_return_code\": " << result.hiaiProfilingReturnCode << "},\n"
        << "  \"extension_results\": " << ExtensionJson(result.extensions) << ",\n"
        << "  \"error\": " << Quoted(error) << "\n"
        << '}';
    return out.str();
}

} // namespace

int main(int argc, char* argv[])
{
    Arguments arguments;
    RunResult result;
    try {
        arguments = ParseArguments(argc, argv);
        Run(arguments, result);
        WriteText(arguments.report, SuccessReport(arguments, result));
        std::cout << "nnrt_profile_status=PASS samples=" << result.latenciesMs.size()
                  << " output_bytes=" << result.outputBytes << '\n';
        return 0;
    } catch (const std::exception& error) {
        if (!arguments.report.empty()) {
            try {
                WriteText(arguments.report, FailureReport(arguments, result, error.what()));
            } catch (const std::exception& reportError) {
                std::cerr << "failed to write failure report: " << reportError.what() << '\n';
            }
        }
        std::cerr << "nnrt_profile_status=FAIL error=" << error.what() << '\n';
        return 1;
    }
}
