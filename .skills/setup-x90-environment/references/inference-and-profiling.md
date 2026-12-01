# 在 CPro 上运行 cann-local-lm 和采集算子时延

## 准备一套可由引擎加载的模型

以下标准双图用例对应上游提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`。在 Linux 编译主机设置好 CANN、converter 的 P1 venv、`cllm-converter` 和 `cann_lm_compile`。准备受该 converter 支持的 HF 模型目录 `HF_DIR`，在新的输出目录中执行以下命令。[上游构建指南](https://gitcode.com/cann/cann-local-lm/blob/12de8120893c40593cda944bd5089e14a3a1cc6d/docs/zh/build_guide.md) · [上游流程和产物说明](https://gitcode.com/cann/cann-local-lm/blob/12de8120893c40593cda944bd5089e14a3a1cc6d/docs/zh/QUICKSTART.md)

```bash
OUT="$PWD/e2e"
cllm-converter --hf-path "$HF_DIR" --output-dir "$OUT" --mode prefill-decode --target-soc KirinX90
for stage in prefill decode; do
  mkdir -p "$OUT/$stage"
  GE_EXTERNAL_WEIGHT=2 cann_lm_compile "$OUT/${stage}_ep_json_with_ascend_ir.json" \
    "$OUT/weight_info.json" "$OUT/$stage/$stage"
done
```

整套部署保留两个 OMC、各自的外置权重目录、`model.json` 声明的 host embedding 文件和 tokenizer。若 embedding 或 tokenizer 还引用其他文件，将其按同一相对路径一并发送。`model_meta_config` 指向导出的 `model.json`。内嵌权重时按上游约定将权重路径指向 OMC 所在目录。标准用例要求 OMC 的张量槽位和状态契约与引擎匹配。本项目的 Target40 使用十个四层 Prefill 段、词表头和单独的 T1 图，按其专用适配器装载。[Target40 框架接入与验证](../../../targets/cpro/runtime/cann-local-lm/README.md)

## 在板端生成文本

`setup.sh` 安装的是编译环境。引擎的签名 wheel 和原生 `bbit` 由同一份上游源码的 `bash build.sh --pkg`、`bash build.sh --smoke` 分别生成。在上游仓根指定 `OHOS_SDK_NATIVE` 和已配置的签名工具。下面的 Bash 命令在主机执行，使用 USB 列表里的 `SN`。示例配置使用固定板端路径，首次部署前选用空的用例目录。更换目录时同步更新 JSON 中的路径。

```bash
BOARD=/data/local/tmp/x90_lm
hdc -t "$SN" shell "mkdir -p '$BOARD/e2e'"
# 将每个条目传入 e2e/，保留子目录名。
for entry in "$OUT"/{prefill,decode,model.json,tokenizer.json} "$OUT"/host_weights*; do
  test -e "$entry" || continue
  hdc -t "$SN" file send "$entry" "$BOARD/e2e/"
done
hdc -t "$SN" file send "$SKILL_DIR/assets/testcase.json" "$BOARD/testcase.json"
```

当前 CPro 调试 shell 没有 Python，使用原生入口。`ENGINE_WHEEL` 是和 `bbit` 同一构建的签名 wheel。先在主机提取动态库，再部署。设备返回的文本和 token 可用相同 prompt 的参考结果核对。

```bash
libs=$(mktemp -d)
unzip -j "$ENGINE_WHEEL" '*/lib/libcann_lm_engine.so' '*/lib/libc++_shared.so' -d "$libs"
for lib in "$libs"/*.so; do hdc -t "$SN" file send "$lib" "$BOARD/"; done
hdc -t "$SN" file send "$CANN_LOCAL_LM/build_smoke/bbit" "$BOARD/bbit"
hdc -t "$SN" shell "cd '$BOARD' && chmod 755 bbit && LD_LIBRARY_PATH=. ./bbit --config testcase.json; echo BBIT_RC=\$?"
```

有板端 Python 和 pip 的设备可保留 wheel 的原文件名安装，再用 CLI 生成。

```bash
# 主机
hdc -t "$SN" file send "$ENGINE_WHEEL" "$BOARD/"
hdc -t "$SN" shell
# 板端
cd /data/local/tmp/x90_lm
python3 -m pip install ./cann_local_lm_engine-*+signed*.whl
cllm generate --config testcase.json --show-paths
cllm generate --config testcase.json --prompt "小李买了 3 本书，每本 12 元，付了 50 元。应找回多少钱？"
```

## 先用 Add 检查 profiling 整条链路

`CASE_DIR` 是入口页编译的 Add 用例，`CANN_ENGINE_ROOT` 提供公开的 `hiai_options.h`，`OHOS_NATIVE_SDK` 提供交叉编译器和 NNRT。选择支持 HiAI 维护采集且能将新目录授权给 hiaiserver 的调试设备。将 `PROFILE_ROOT` 设为本机保存 profiling 的目录。

```bash
export CANN_ENGINE_ROOT="$ENV_DIR/upstream/cann_local_lm/engine"
export OHOS_NATIVE_SDK=/path/to/openharmony/native
export PROFILE_ROOT=/path/to/profiling
bash "$SKILL_DIR/scripts/check.sh" board-profile "$CASE_DIR" "$SN" "$PROFILE_ROOT/Add"
```

命令在本次 NNRT compilation 上、Build 前设置 `HMS_HiAIOptions_SetOmOptions(..., HIAI_OM_TYPE_PROFILING, ...)`。执行、释放执行器、回读并比对 4,096 个 FP16 后，回收原始 `.prof`、`*_op.csv` 及设备生成的其他文件。每次新建一个 `run-*/profile/`。主机有可用空间的任意目录都可以用于本地回读。

## 用 cann-local-lm 采集模型

本 skill 提供独立的诊断构建入口，它为引擎的每次 NNCompilation Build 分配单独的采集目录。按对应上游版本准备 OHOS SDK、CMake 和 third-party 依赖。`setup.sh` 已准备好的 nlohmann/json 位于 `$ENV_DIR/build-deps`。以下命令构建诊断库，将它与运行用的正常库分别保存。[构建入口](../assets/profile-engine/CMakeLists.txt)

```bash
engine="$ENV_DIR/upstream/cann_local_lm/engine"
cmake -S "$SKILL_DIR/assets/profile-engine" -B "$PROFILE_BUILD" \
  -DCANN_ENGINE_ROOT="$engine" -DCMAKE_TOOLCHAIN_FILE="$engine/ohos/ohos.toolchain.cmake" \
  -DOHOS_SDK_NATIVE="$OHOS_NATIVE_SDK" -DCMAKE_BUILD_TYPE=Release \
  -DCANN_3RD_LIB_PATH="$ENV_DIR/build-deps"
cmake --build "$PROFILE_BUILD" --target cann_lm_engine
```

按设备要求用上游 OHOS 签名流程处理诊断库。下面使用已部署的同版原生 bbit、标准双图和只运行本次请求的进程，`TRACE` 每次新建。脚本变量 `X90_ENGINE_PROFILE_ROOT` 由本 skill 的诊断库读取。给每个实际构建的图准备 `graph_N`；数字表示构建顺序，阶段归属用模型装载日志和节点确认。分段执行器直接创建的 NNRT 图需像 Add 一样在各自 compilation 上设置选项。

```bash
TRACE=/data/local/tmp/x90prof_$(date +%s)_$$
hdc -t "$SN" shell "mkdir -m 755 '$TRACE' && mkdir -m 770 '$TRACE/graph_1' '$TRACE/graph_2' && chown hiaiserver:hiaiserver '$TRACE/graph_1' '$TRACE/graph_2'"
hdc -t "$SN" file send "$PROFILE_BUILD/engine/libcann_lm_engine.so" "$TRACE/libcann_lm_engine.so"
hdc -t "$SN" shell "cd '$BOARD' && X90_ENGINE_PROFILE_ROOT='$TRACE' LD_LIBRARY_PATH='$TRACE:$BOARD' ./bbit --config testcase.json; echo BBIT_RC=\$?"
mkdir -p "$OUTPUT_ROOT"
RUN=$(mktemp -d "$OUTPUT_ROOT/run-XXXXXXXX")
for graph in graph_1 graph_2; do
  python3 "$SKILL_DIR/scripts/collect-profile.py" "$SN" "$TRACE/$graph" "$RUN/$graph"
done
```

查看 `BBIT_RC=0`、正常的 ExecutorCreate、实际生成内容及两阶段原始文件。上游 bbit 在模型缺失时也能通过负例检查并返回 0。本板实测目录组成部分含连字符时创建执行器失败，改为字母、数字和下划线后同一图采集成功。大图退出后可能仍在写 trace，待文件大小稳定后回收。不同固件的可选文件有差别。按实际调用次数汇总 `total time(us)`；CSV 里出现 `DefaultOpName(InsertOp)` 时，用同一 OMC 的任务表及原始 trace 对齐节点再归类。另起进程关闭采集、用相同输入测时。本项目的算子 profiling 用自写 runner 采集并按实际调用数汇总。正式性能由关闭 profiling 的 `cann-local-lm` 引擎从 1,024 个有效输入 token 生成 200 个 token，记录首 token、换图、Decode 就绪后的吞吐与首末 token 间含换图吞吐。内存另轮采样。[X90 算子与内存测量](../../optimize-x90-operators/SKILL.md)


### 用引擎回放固定形状的分段 Prefill

若真实部署按四层切图，可为每段和词表头创建引擎 `ModelExecutor`，使用同一请求的 pool 与 assembler。对有完整静态描述符的普通子图，`Load` 使用标准绑定，`seq_len=0` 保留编译时的描述符。逐一核对输入名、字节数、数据类型和输出顺序。填入真实 embedding 和状态后调用 `ForwardRaw`，把上一段的 hidden 传入下一段。词表头取最后一个有效 token，调用引擎 Sampler。把全部真实终态交给 T1 的 `Forward`，回归 200 个实际输出 ID。报告注明这是引擎执行器入口，列明何时完成分词、装载与状态交接。算子分析另用自写 runner 记录设备事件。[蓝区 CPro 对照](../../../docs/reports/target40-performance.md)
