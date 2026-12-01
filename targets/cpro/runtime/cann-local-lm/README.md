# cann-local-lm 的 DFlash 接口

此目录面向上游版本 `e6f8ec7aa552508de19b4f156b01671873ac450f`。补丁在引擎中新增 `api/cpp/dflash.h`、`dflash/generate.cpp` 及独立的 CMake 构建入口。应用后可链接 `cann_lm_dflash`，调用 `GenerateDFlashTokens`。

```bash
git -C "$CANN_LOCAL_LM" apply "$PWD/targets/cpro/runtime/cann-local-lm/dflash-api.patch"
cmake -S "$CANN_LOCAL_LM/cann_local_lm/engine/dflash" -B "$DFLASH_BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$CANN_LOCAL_LM/cann_local_lm/engine/ohos/ohos.toolchain.cmake" \
    -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$DFLASH_BUILD"
```

调用者传入 prompt 的 token ID、最大生成长度和停止 ID。当前接口执行严格贪心。首个输出来自 Target Prefill，每轮最多提出 15 个候选。Target 校验以刚发出的 token 为首行；首次不匹配时，发布 Target 的纠正 token。完全接受时再发布 Target 的下一个 token。EOS 及剩余输出额度在发布前生效。返回值含每轮统计的总计以及已发布的 token。

设备适配器实现 `DFlashBackend`、每请求的 `DFlashRequest` 和每次校验的 `DFlashVerification`。Prefill 保存真实 Target 状态和条件特征，Propose 从六层 Draft 取候选，Verify 从同一提交位置计算逐行 Target top-1。CommitPrefix 的参数是已消费的输入行数，其中包括本轮首行。它同步提交该前缀的 KV、卷积、递归状态和对应的特征行。调用者在提交成功后收到回调。

## CPro 真机验证

`dflash_contract_check.cpp` 有 10 个确定性调度用例，覆盖全接受、部分接受、首项拒绝、EOS、输出长度、提交失败和多轮。在同一版 OHOS SDK 下链接它和 `libcann_lm_dflash.a`，将可执行文件及 SDK 的 `libc++_shared.so` 部署到同一目录，执行 `LD_LIBRARY_PATH=. ./dflash_contract_check`。KirinX90 返回 `PASS 10 speculative scheduling cases`。

Target40 V23 与六层 Draft 的首轮已经在同一台 CPro、同一次请求中跑通。输入有 1,024 个有效 token。Target 通过引擎的 `ModelExecutor::Forward` 运行，第一个输出为 248068。八个分段图分别从本次输入计算第 1、6、11、16、22、27、32、37 层的条件特征，每组 16 个 T64 块。分段覆盖的 76 份最终状态与本次整网 Prefill 对应的设备缓冲逐字节一致。

把输出上限设为 3 时，六层 Draft 提出 1710，Target 首行给出 198。适配器恢复提交前的状态，只重放保留的输入行，下一步得到 90700。流式输出 `[248068, 198, 90700]` 与普通贪心解码一致。该首轮实验使用串行 T1 校验和分段提示特征采集。后续 200-token 结果见下节。

## 首个不匹配处停止串行校验

在上述上游版本应用基础补丁后，执行以下命令构建新增的库。

```bash
git -C "$CANN_LOCAL_LM" apply "$PWD/targets/cpro/runtime/cann-local-lm/dflash-prefix-api.patch"
cmake -S "$CANN_LOCAL_LM/cann_local_lm/engine/dflash_prefix" -B "$DFLASH_PREFIX_BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$CANN_LOCAL_LM/cann_local_lm/engine/ohos/ohos.toolchain.cmake" \
    -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$DFLASH_PREFIX_BUILD"
```

链接 `cann_lm_dflash_prefix`，包含 `api/cpp/dflash_prefix.h` 并调用 `GenerateDFlashPrefixTokens`。串行或分块 Target 请求可实现可选接口 `DFlashPrefixVerifier`，返回实际计算行数和对应的 Target 预测。提前返回须覆盖首个不匹配，校验事务仅提交已消费的前缀。原有后端可以沿用整轮校验。随附的 `dflash_prefix_check.cpp` 覆盖 15 种前缀、回退和错误处理情形。

在相同 Prefill 下，两种接口各正式运行一次，均生成 200 个 token。提前结束将实际校验从 736 行降至 199 行，首末 token 间从 1.489 提至 3.781 tok/s。换用当前引擎的路由版 Prefill 后，首 token 为 5.864 s，首末间为 3.729 tok/s，200 个 ID 和 80 份最终状态均与同图严格贪心一致。Draft 和 T1 校验通过设备原生适配器执行。[测量摘要](../../../../docs/reports/dflash-engine-verified-prefix.json)

## Target 的带宽对照

`ohos/` 是针对上述引擎版本的独立 OHOS 构建入口。程序沿用引擎的 EXTREME 计算档。设置 `CANN_LM_X90_DEFAULT_BAND=1` 时，构建产物将 HIGH 带宽请求传为 UNSET，由设备选择带宽。用相同动态库将此变量设为 0 即可复测对照组。支持 Target40 V23 的引擎适配及配套图、权重应已就绪。

```bash
engine="$CANN_LOCAL_LM/cann_local_lm/engine"
cmake -S targets/cpro/runtime/cann-local-lm/ohos -B "$BOARD_BUILD" \
    -DCANN_ENGINE_ROOT="$engine" -DCMAKE_TOOLCHAIN_FILE="$engine/ohos/ohos.toolchain.cmake" \
    -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE" -DCMAKE_BUILD_TYPE=Release \
    -DMIRROR_THIRD_PARTY=ON -DCANN_3RD_LIB_PATH="$CANN_3RD_LIB_PATH"
cmake --build "$BOARD_BUILD" --target cann_lm_engine
```

四次 1K/200-token 请求的首字、换图和两种吞吐口径见[整网性能记录](../../../../docs/reports/target40-performance.md)。
