# KirinX90 指令级流水线波形分析手册

## 1. KirinX90 (`dav-l300`) 关键硬件与工具链参数

数据来源：CANN 9.3.0 `platform_config/KirinX90.ini` 与实机/仿真验证。

| 硬件项 | 数值 | 说明 |
| --- | --- | --- |
| 架构代号 | `dav-l300` (`NpuArch=3003`) | 单 AI Core + 单 Vector Core（`cube_vector_mix`） |
| L1 (`A1`/`B1`) | `1024 KiB` (`1,048,576 B`) | 比 Kirin9030 的 `512 KiB` 大一倍 |
| L0A / L0B | `64 KiB` / `64 KiB` | 支持双缓冲 `32 KiB × 2` |
| L0C (`CO1`) | `128 KiB` | 支持双 `16×1024 INT32` (`64 KiB × 2`) 交替累加与 Fixpipe |
| UB (`VECCALC`) | `128 KiB` | 向量访存与标量读写缓冲区（对齐单元 `32 B`） |
| 向量宽度 | `256 B` (`vec_calc_size=128`) | 64 × FP32/INT32 或 128 × FP16/UINT16 |
| 硬件同步事件 | 每管线对 8 个槽位 (`0..7`) | `--cce-auto-sync` 占用 `#7`，用户代码**严格只用 `0..5`** |

> 注意：`cannsim` 仅面向 Ascend950/960；KirinX90 必须使用 `msprof op simulator --soc-version=KirinX90 --aic-metrics=PipeUtilization` 或直连 `tools/simulator/KirinX90/lib/libruntime_camodel.so`（`KirinX90` 不支持 `--aic-metrics=ResourceConflictRatio`）。

## 2. 为什么默认 `msprof` 波形在 KirinX90 上不完整，以及重建原理

在 CANN 9.3.0 的 KirinX90 仿真器中：

- `msprof op simulator` 默认产出的 `simulator/trace.json` 在 `instr_log.dump` 中每行都是 `(PC: 0x0)`，导致官方解析器无法关联指令名与源码行，只画出空白的 `SCALAR` 条。
- 但仿真器在 `dump/`（或 `CAMODEL_LOG_PATH`）同时落盘了五份高价值原始日志：
  1. `core0.cubecore0.ccu_log.dump`：包含**每一周期**的 `[D1 Stage]`、`[ISSUE INSTR] instr.name=... instr.pc=0x... instr.id=...`、`general hazard failed`、`issque full ccu push instr to que failed`、`[EXECUTE INSTR]` 以及 `ccu push instr to que success, instr name:..., instr pipe:...`。
  2. `core0.cubecore0.instr_popped_log.dump` 与 `core0.cubecore0.instr_log.dump`：每条 `MTE2`/`MTE1`/`CUBE`/`FIXP`/`MTE3`/`PUSHQ` 指令**精确的开始（pop）和退休（retire）周期**，且条数与 `ccu_log.dump` 推送顺序严格 1-to-1 FIFO 配对。
  3. `core0.veccore0.instr_popped_log.dump` 与 `core0.veccore0.instr_log.dump`：向量核 `RVECEX`、`RVECLD`、`RVECST`、`RVECSU`、`PUSHQ`（VF 启动块）的精确起止周期。
  4. `aicore_binary.o`（`msprof` 模式自动保存，带 `-g` 调试信息）：配合 `llvm-objdump -d -l` 将 `instr.pc - base_pc` 直接映射为汇编指令与 C++ `file:line`。

`analyze_x90_sim.py` 将上述日志合并后得到：
- `queue_wait_cycles = pop_tick - issue_tick`（管线排队或 `WaitFlag` 等待时间）；
- `exec_cycles = retire_tick - pop_tick`（真实硬件执行时长）；
- 每条 `instr.id` 的 `stall_cycles = last_issue_tick - first_issue_tick`（精确归类为 `WAIT_FLAG`、`BAR`、`ISSQUE_FULL:<PIPE>` 或 `HAZARD`）；
- 并集去重后的真实管线利用率（避免并发在途的 `MTE2` 被重复累加超过 100%）。

## 3. 从波形到算子改码的诊断决策树

| 波形特征 | 根因判断 | 优先优化动作 |
| --- | --- | --- |
| **启动段（Startup）大片空白**，仅 `SCALAR` 与 `HAZARD` 活跃 | 核内标量循环逐元素读 UB（如 `countsLocal.GetValue(e)` 每次触发 ~40 周期 UB→Scalar 延迟） | 改为 `uint64_t` 合并读取跳过全零项、减少标量 UB 访存次数，或将小表重整提前到向量核 |
| **主瓶颈管线（如 `MTE2`）中途整段断开**，同期 `RVECEX`/`MTE1` 高占用或 `ISSQUE_FULL:VEC` / `WAIT_FLAG` | 单缓冲共享资源（如单份 `scalesUB` / 单份 `relay`）阻塞下一轮 `MTE2` 预取，或后处理一次性集中发射打满向量发射队列 | 将共享缓冲改为双缓冲（如 `scalesUB[2]`），并把上一 tile 的向量后处理按 `k` 步交错发射，隐藏在 `MMAD` 权重流内 |
| **各管线呈阶梯状串行交替**，大量 `BAR.ALL` / `WAIT_FLAG` | 粗粒度 `PipeBarrier<PIPE_ALL>()` 把 `MTE2`、`VEC`、`MTE3`、`CUBE` 强制串行 | 拆分为精确 `HardEvent`（`MTE2_V`/`V_MTE2`/`V_MTE3`/`MTE3_V`/`MTE1_V`/`V_MTE1`）+ ping-pong 双缓冲（事件 ID 仅用 `0..5`） |
| **`MTE2` 稳态利用率 >90% 且 `CUBE` <15%**，Top Stall 为 `WAIT_FLAG.MTE2.M` / `ISSQUE_FULL:CUBE` | 算子已逼近 DDR 访存 Roofline，计算与流控已充分隐藏 | **停止微观指令微调**，转向上层减流量：算子融合（消中间写回读回）、压缩 scale/激活 dtype、合并共享 QK 头、去掉无效零填充或 Transpose |
| **`RVECLD`/`RVECST` 占比高、`VF_LAUNCH` 次数多** | 多个向量原语反复读写 UB 中间张量（`Cast`/`Muls`/`Exp`/`Div`/`Add` 分开落 UB） | 合并为单 pass `__VEC_SCOPE__` 寄存器计算（`DIST_UNPACK_B16` → FP32 寄存器链 → `DIST_PACK_B32`） |
| **仿真卡死或实板 `aic timeout`（`AIC_ERROR=0,0,0,0`）** | 异步管线死锁在某个 `WAIT_FLAG`，或 `--cce-auto-sync` 占用 `#7` 冲突 | 用 `--mode fast` 跑 `CAMODEL_LOG_PATH`，`tail ccu_log.dump` 直接拿到卡住的 `instr.pc` 映射源码行；检查所有事件 ID 均在 `0..5`、所有 `SetFlag`/`WaitFlag` 严格配对、核尾加 `PipeBarrier<PIPE_ALL>()` |

## 4. 环境与仿真常见坑

1. **`GLIBCXX_3.4.32 not found`**：Ubuntu 22.04 默认系统 `libstdc++.so.6` 仅到 `GLIBCXX_3.4.30`，而 `libruntime_camodel.so` 依赖 `3.4.32`。用 `X90_SIM_LIBSTDCXX_DIR` 指向 Conda 或高版本 GCC 的 `lib` 目录，脚本会自动加入 `-Wl,-rpath` 和 `LD_PRELOAD`。
2. **`LD_LIBRARY_PATH` 顺序**：`$CANN_HOME/tools/simulator/KirinX90/lib` **必须**排在 `$CANN_HOME/x86_64-linux/lib64` 之前，否则会加载到非仿真版 runtime 导致段错误。
3. **控制单次仿真规模**：`ccu_log.dump` 每 20 万周期约 50 MB。抓波形时将 tile/head 缩到 2–4 个即可看清完整稳态行为，避免直接仿真 200 个 tile 导致日志数 GB 且耗时长。
4. **避免在 `__aicore__` 核内使用 C++ lambda**：`dav-l300` `bisheng` 前端可能报 `no matching function for call` 或隐式地址空间错误，请使用成员内联函数或普通代码块。
5. **实板与仿真差异**：CAModel 对部分跨管线事件/队列深度比实板宽松；任何通过 CAModel 位精确验证的新流水线，仍需在实板单算子及整网回归（确认无 `aic timeout` 且余弦/位精确达标）。

## 5. 实战示范（T64 MoE 路由专家投影）

在 Qwen3.5-35B T64 Prefill MoE 算子上应用“先经验优化、再波形深挖”的完整闭环：

- **`X90ExpertUpQuant`（4 tiles `{4, 16, 16, 5}`）**：
  - 经验优化引入跨 tile 流水 + 融合 SwiGLU/Quant 后，用 `analyze_x90_sim.py` 抓波形，立即发现两处隐蔽气泡：
    1. `[3,461 .. 13,924]` 存在 **10,463 ticks** 启动气泡，热点直指 `countsLocal.GetValue(expert)` 的 256 次 UB 标量读 `HAZARD`；改为 `uint64_t` 合并读取并跳过全零对后，启动气泡减半至 **5,436 ticks**。
    2. `[112,564 .. 121,362]` 存在 **8,798 ticks** 中途 `MTE2` 断流气泡，源于单份 `scalesUB` 阻塞权重流；改为 `scalesUB[2]` 双缓冲 + 单 `dotUB` + 内联 `__VEC_SCOPE__` 后，非满载相邻 tile 实现 `MTE2` 连续满载流式加载，总仿真周期由 `275,767` 降至 `221,407`（**-19.7%**），20,992 个 INT8 码与 41 个 FP32 scale 全部 **0 bit diff**。
- **`X90RoutedGmmFp32`（Down 投影，4 tiles `{4, 16, 16, 5}`）**：
  - 双缓冲 `scalesUB[3]` + 交错向量反量化归约，总仿真周期由 `232,111` 降至 `112,698`（**2.06× 加速**），83,968 个 FP16 输出 **0 bit diff**。
