---
name: x90-simulator-waveform
description: 在 KirinX90 (dav-l300) 上通过 CAModel / msprof op simulator 抓取单算子指令级流水线日志并重建多管线波形泳道图（终端 ASCII + Chrome/Perfetto JSON），用于完成常规经验优化后进一步定位单算子的气泡、WAIT_FLAG/BAR/ISSQUE 停顿与卡死根因。
---

# KirinX90 指令级流水线波形泳道图分析与算子深挖

## 使用时机（两阶段原则）

`msprof op simulator` / CAModel 面向**单个算子**的微观指令级诊断，仿真比实板慢数个数量级。请严格遵循两阶段流程以节省优化时间：

1. **第一阶段（经验优化优先）**：先用成熟算子优化手段——双缓冲、流水编排、寄存器内融合（`__VEC_SCOPE__`）、算子融合、去冗余 `Transpose`/`PIPE_ALL`/DDR 重读、头共享与紧凑 dtype——直接改码并在实板复核收益与精度（参见 [X90 算子与运行流程优化](../optimize-x90-operators/SKILL.md)）。
2. **第二阶段（波形深挖）**：常规手段用完后，若单个热点算子仍明显低于 roofline、实板收益不及预期、或出现实板/仿真卡死，再用本工具链对**单个算子（缩小 tile / head 规模，仅跑 2–4 个稳态周期）**抓指令级波形泳道图，定位隐藏气泡、同步停顿源行号与队列反压。

## 工具链文件

- [scripts/build_x90_sim.sh](scripts/build_x90_sim.sh)：用 `bisheng` 将独立 Ascend C 算子测试程序编译为带 `-g` 符号的 `dav-l300` CAModel 可执行文件。
- [scripts/run_x90_sim.sh](scripts/run_x90_sim.sh)：一键运行仿真（支持 `fast` 直出 `CAMODEL_LOG_PATH` 或 `msprof` 采集 `PipeUtilization` + `aicore_binary.o`），并自动生成分析报告与 `swimlane.json`。
- [scripts/analyze_x90_sim.py](scripts/analyze_x90_sim.py)：解析 `ccu_log.dump`、`instr_popped_log.dump`、`instr_log.dump` 与 ELF 调试信息，输出管线利用率、Top 停顿热点（映射到汇编与 C++ `file:line`）、主瓶颈管线气泡归因、终端 ASCII 泳道图及 Perfetto/Chrome Trace JSON。
- [scripts/extract_omc_elf.py](scripts/extract_omc_elf.py)：从已编译的 KirinX90 `.omc` 中列出或直接抽取真实算子内核 `.o` ELF。
- [assets/sim_omc_elf_template.cpp](assets/sim_omc_elf_template.cpp)：使用 `rtDevBinaryRegister` / `rtFunctionRegister` / `rtKernelLaunch` 在 CAModel 直接回放 `.omc` 抽取 ELF 的最小模板。
- [references/waveform-analysis-playbook.md](references/waveform-analysis-playbook.md)：KirinX90 硬件规格、日志配对原理、波形诊断决策树、常见环境坑与实战案例。

## 环境前提（可配置变量）

所有路径均通过环境变量配置，不写死本机目录：

```bash
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$HOME/.local/share/cann-x90/9.3.0/Ascend/cann-9.3.0}"
# 若宿主机系统 libstdc++ 低于 GLIBCXX_3.4.32（如 Ubuntu 22.04），指向包含 >=3.4.32 的 lib 目录：
export X90_SIM_LIBSTDCXX_DIR="${X90_SIM_LIBSTDCXX_DIR:-}"
```

## 标准操作流程

### 1. 编写单算子最小复现 harness（控制 tile 数）

将待分析算子包在独立 `.cpp` 中，输入规模缩减到 **2–4 个稳态 tile（或 1–2 个 head）**，既覆盖完整流水建立/稳态/排空，又让单次仿真控制在 2–15 秒。如需同步核对精度，可把基线实现与优化实现放在同一 harness 内做位精确或误差比对（精度比对用普通运行，抓波形时只启动单个目标核）。

### 2. 编译 `dav-l300` CAModel 测试程序

```bash
SKILL_DIR=".skills/x90-simulator-waveform"
bash "$SKILL_DIR/scripts/build_x90_sim.sh" \
  /path/to/sim_op.cpp /path/to/sim_op \
  -I/path/to/op_kernel_headers
```

### 3. 采集指令级流水线日志并生成泳道图

- **模式 A（推荐日常迭代，`--mode fast`，2–10 秒）**：设置 `CAMODEL_LOG_PATH` 直接落盘全部 `*.dump`，跳过 `msopprof` 后处理；若配合 `--elf` 传入带 `-g` 符号的内核 `.o`（或由 `msprof` 导出一次 `aicore_binary.o`），即可映射到 C++ 源码行。

```bash
bash "$SKILL_DIR/scripts/run_x90_sim.sh" \
  --mode fast --out /tmp/sim_out \
  --json /tmp/sim_out/swimlane.json \
  -- /path/to/sim_op
```

- **模式 B（官方 `msprof op simulator`，含 `PipeUtilization` CSV 与带 `-g` 的 `aicore_binary.o`）**：自动修正 KirinX90 默认 `simulator/trace.json` 因 `PC: 0x0` 缺失非 Scalar 管线的问题，重建完整多管线 `swimlane.json`。

```bash
bash "$SKILL_DIR/scripts/run_x90_sim.sh" \
  --mode msprof --out /tmp/prof_out \
  --json /tmp/prof_out/swimlane.json \
  -- /path/to/sim_op
```

- **模式 C（直接从 `.omc` 抽取真实内核 ELF 仿真）**：排查整网 OMC 编译后内核的行为或卡死时，先抽取 `.o` 再套用 [sim_omc_elf_template.cpp](assets/sim_omc_elf_template.cpp) 启动并用 `--elf` 传给分析脚本：

```bash
python3 "$SKILL_DIR/scripts/extract_omc_elf.py" /path/to/prefill.omc --list
python3 "$SKILL_DIR/scripts/extract_omc_elf.py" /path/to/prefill.omc \
  --filter te_my_op --out-dir /tmp/omc_elfs
```

### 4. 查看局部放大的波形与 Perfetto 泳道图

```bash
# 在终端放大查看稳态窗口 [start..end] 的每一条异步指令及排队等待周期：
python3 "$SKILL_DIR/scripts/analyze_x90_sim.py" /tmp/prof_out \
  --zoom 13500:35000 --width 100
```

生成的 `swimlane.json` 可直接在 `https://ui.perfetto.dev` 或 `chrome://tracing` 打开，包含 `MTE2`、`MTE1`、`CUBE`、`FIXP`、`MTE3`、`RVECEX`、`RVECLD`、`RVECST`、`VF_LAUNCH`、`CCU_STALL`、`SCALAR` 独立泳道，每条指令均附带 `pc_off`、`asm`、`src`、`issue_tick`、`queue_wait_cycles`、`exec_cycles`。

## 读图与优化闭环

按以下顺序读取 `analyze_x90_sim.py` 输出（详细决策树见 [references/waveform-analysis-playbook.md](references/waveform-analysis-playbook.md)）：

1. **先看 `PIPE` 汇总表与 `Phase Breakdown`**：识别主瓶颈管线（`UTIL%` 最高者），检查 Startup/Tail 占比是否过高。
2. **再看 `Top Idle Bubbles on Dominant Pipe`**：找出主瓶颈管线的每一段空白气泡，看气泡期间是 `SCALAR/IDLE`、其他管线反压、还是某个 `WAIT_FLAG`/`BAR`。
3. **再看 `Top CCU Stall Hotspots`**：直接定位消耗周期最多的 `WAIT_FLAG` / `BAR` / `ISSQUE_FULL:*` / `HAZARD` 对应的 `PC_OFF`、汇编与 C++ 行号。
4. **判断可继续压榨还是已贴近 Roofline**：若 `MTE2` 稳态利用率已达 90%+ 且主要停顿是 `WAIT_FLAG.MTE2.M` / `ISSQUE_FULL:CUBE`，说明硬件访存已打满，应转向上层减访存（算子融合、去冗余读、权重/scale 布局优化）而非继续抠指令调度。
5. **改完后回归**：同输入复跑 `analyze_x90_sim.py` 确认气泡消失与总 tick 下降，再同步回完整模型并上板实测验证精度与端到端时延。
