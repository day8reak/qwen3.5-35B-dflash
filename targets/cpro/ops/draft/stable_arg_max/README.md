# Draft 词表 Top1

StableArgMax 对每一行 FP16 词表 logits 求最大值，并列时返回最小索引。Draft 的部署形状为 `FP16[1,15,248320] → INT32[1,15]`。[算子约定](docs/CONTRACT.md) · [Ascend C kernel](op_kernel/stable_arg_max.cpp) · [独立参考和用例](scripts/reference.py)

## 公开 X90 工具链

从仓库根目录执行，主机环境按 [X90 环境配置 skill](../../../../.skills/setup-x90-environment/SKILL.md) 安装。下例用真实 Torch 自定义算子导出 `Data → StableArgMax → NetOutput`。CANN 9.3.0 从本仓库的 `op_host` 和 `op_kernel` 构建，在用例目录生成独立的算子注册目录，ATC 读取 AIR 编译 KirinX90 OMC。

```bash
scripts="$PWD/targets/cpro/ops/draft/stable_arg_max/scripts"
env_dir="$HOME/.local/share/cann-x90/9.3.0"
frontend="$HOME/.local/share/cann-x90/pytorch-2.9"
work="$HOME/x90-draft-top1"
bash "$scripts/build_public.sh" "$env_dir" "$frontend" "$work"
# SN 取自 hdc list targets -v，OHOS_NATIVE_SDK 指向 OHOS native SDK。
bash "$scripts/replay_public.sh" "$frontend" "$work/omc/stable_arg_max.omc" "$SN" "$work/board"
```

CPro HAD-W32 的 HIAI_F 报告物理输入形状 `1×1×15×248320`，输出形状 `1×15×1×1`。每次运行传入 7,449,600 字节，取回 60 字节。板端通过七组有限 FP16 用例，每组预热一次再运行十次，70 次输出与 NumPy 和 PyTorch 参考的 15 个 INT32 索引逐字节一致。用例覆盖索引边界、并列最大值、正负零、次正规数、相邻可表示值、随机输入和全部有限 binary16 值。结果保存在 `board/compare.json`，每组设备执行记录保存在 `board/logs/`。

## 用真实 Draft 权重生成输入

[六层 Draft 检查点](https://huggingface.co/z-lab/Qwen3.5-35B-A3B-DFlash/tree/52cb554b4995dede3e2e1bdb129cdb1f3529332b) 有 385,906,176 个参数。共享 embedding 和 LM head 来自 [对应的 Target 检查点](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/59d61f3ce65a6d9863b86d2e96597125219dc754)。`DRAFT_DIR` 需要 `config.json` 和 `model.safetensors`。标准 `TARGET_DIR` 只需对应版本的 `model.safetensors.index.json` 和第 9 个 shard，其中包含这两个张量。脚本核对权重指纹，使用完整词表和 anchor、MASK 的实际 embedding。

在带 PyTorch 和 safetensors 的模型参考环境中，从仓库根目录运行下面的命令。前半段在 CPU 上用 BF16 执行六层 Draft。16 行 Target 特征由种子 17 生成，anchor ID 为 1。后半段在 CPro 上对 15 行 FP16 logits 运行自定义 Top1，每行覆盖 248,320 个词表项。板端按公开 NNRT 实际槽位检查 dtype、shape 和回读字节数。

```bash
OMP_NUM_THREADS=4 python "$scripts/public_draft_logits.py" "$DRAFT_DIR" "$TARGET_DIR" "$work/real-draft"
bash "$scripts/replay_public.sh" "$frontend" "$work/omc/stable_arg_max.omc" "$SN" "$work/real-board" "$work/real-draft"
```

CPU 候选 ID 记录在 `real-draft/cpu.json`。板端每次的 60 字节输出保存在 `real-board/collected/draft_logits`，与 CPU 逐项对照的结论保存在 `real-board/draft-compare.log`。真实 prompt 的候选接受率还需要 Target 验证。

使用上述权重和输入时，CPU 给出的候选为 `[13, 220, 198, 1, 8, 8, 11, 11, 198, 25, 198, 198, 198, 220, 220]`。CPro 对这组 logits 的十次回读均与 CPU 相同。六层 Draft 和共享词表头在本次测试中运行于 CPU，CPro 执行独立的 StableArgMax OMC。
