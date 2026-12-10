# Target、Draft 与 DFlash 复现

35/78 使用的 Target、Draft 和同一组输入的参考结果，是后续整网对齐的依据。外部环境已经完成 PyTorch Add 经 TorchAir 导出 AIR、ATC 编译 OMC 和 CPro 上板回读，已用公开权重在 CPro 上运行完整六层 Draft、共享词表头和 Top1，两组合成 Target 特征的候选与 PyTorch 对齐 29/30，也验证了缩小模型的一次 DFlash 解码。六层 OMC 的独立上板入口见[编译与复现](../targets/cpro/draft-public/README.md)。Draft 自定义 Top1 的实机验证见 [公开构建与回读步骤](../targets/cpro/ops/draft-top1/README.md)。35B 的外部编译、上板精度和性能待取得对应基线后验证。

| 复现环节 | 本分支保留的入口 |
|---|---|
| Target 权重、量化、Prefill 与 Decode | [Target 配置](../specs/target-config.json)、[原始量化约定](../model/qwen35_moe_dflash/target/original_quant.py)、[模型准备](../targets/cpro/scripts/prepare_target_pytorch.py)、[状态映射](../model/qwen35_moe_dflash/target/state_correspondence.py) |
| Draft 检查点、共享 embedding 与词表头、增量 KV | [Draft 配置](../specs/draft-config.json)、[模型定义](../model/qwen35_moe_dflash/model.py)、[增量实现](../model/qwen35_moe_dflash/draft/incremental/torch_model.py)、[权重准备](../targets/cpro/scripts/prepare_draft.py) |
| DFlash 候选、验证、状态提交与回退 | [参考调度](../model/qwen35_moe_dflash/execution/runtime.py)、[前缀重算接口](../specs/dflash-contract.json)、[板端调度源码](../targets/cpro/runtime/src/board_serial_main.cpp) |
| 板端模型装配、顺序与槽位 | [导出 runtime.json](../targets/cpro/scripts/export_runtime_config.py)、[运行入口](../targets/cpro/scripts/run_board_serial_dflash.py)、[常驻会话](../targets/cpro/runtime/src/resident_session.cpp) |

## 在 CPU 上复查调度

在单独的模型参考环境安装 PyTorch 和 [依赖](../model/requirements-reference.txt)。实测使用 PyTorch 2.12.1+cpu、Transformers 5.13.0。仓库自带的固定种子样例构建四层 Target、两层 Draft，从仓库根目录运行以下命令。

```bash
PYTHONPATH="$PWD/model:$PWD/reference" OMP_NUM_THREADS=2 python - <<'PY'
import torch
from qwen35_moe_dflash.reference.backends import configure_reference_backend
configure_reference_backend("cpu")
from tiny import create
from qwen35_moe_dflash.execution.runtime import TorchExecutor, generate

target, draft = create(seed=17)
executor = TorchExecutor(target, draft, 16, pad_token_id=0)
options = dict(max_new_tokens=6, max_draft_tokens=3, eos_token_ids=())
with torch.inference_mode():
    speculative = generate(executor, [1, 2, 3], **options)
    greedy = generate(executor, [1, 2, 3], ordinary=True, **options)
assert speculative.draft_calls > 0 and speculative.token_ids == greedy.token_ids
print(speculative.token_ids, speculative.draft_calls, speculative.accepted)
PY
```

实测两条路径都输出 `[17, 63, 8, 46, 17, 63]`。Draft 调用 4 次，9 个随机权重候选全部被拒绝，覆盖了由 Target 给出纠正 token 的路径。

## 在 CPU 上复现有状态的块 Verify

Target 读完 prompt 后先发出一个 token，称为 anchor。此时它的缓存只包含 prompt。Draft 读取已提交的 Target 中间特征和 anchor，提出后续候选。Verify 使用相同的 Target 权重，将 `[anchor, p1, p2, …]` 一次送入带因果遮罩的 Target。读入 anchor 的那一行预测 p1，读入 p1 的那一行预测 p2，依此类推。[Draft 输入](../model/qwen35_moe_dflash/reference/graphs.py) · [逐轮调度](../model/qwen35_moe_dflash/fused/generation.py)

例如 anchor 为 49，候选为 `[28, 63, 56]`，前两行的预测为 `[28, 62]`。第一项相同，第二项不同，这轮发出 `[28, 62]`。Target 缓存只前进两行，即 49 和 28。下一轮把已发出的 62 作为 anchor 读入。若候选全部匹配且还有输出预算，可直接发出最后一行预测的额外 token。接受 EOS 或预算用完就停止发出。[匹配与缓存恢复](../model/qwen35_moe_dflash/fused/model.py) · [提交与发出](../model/qwen35_moe_dflash/fused/session.py)

部分接受时，全注意力层的 K/V 截至已消费的位置，线性注意力层的卷积取对应历史窗口。GDN 从本轮初态，用 Verify 留下的投影和门值，仅对有效前缀更新递归状态。该 CPU 实现沿用 35B 自己的层布局、MoE 和词表头。

在仓库根目录运行缩小用例。四层 Target 和两层 Draft 使用固定种子的随机权重。第一段比较使用真实 Draft 提案生成的序列与逐 token 贪心的输出，第二段有意改动一个候选，展示首个错误处的缓存提交。

```bash
PYTHONPATH=model OMP_NUM_THREADS=1 python reference/block_verify_example.py
PYTHONPATH=model OMP_NUM_THREADS=1 python reference/test_block_verify.py -v
```

输入 `[1, 2, 3]` 时，两条生成路径都输出 `[49, 28, 62, 56, 15, 41, 2, 49]`。第 5 轮，真实 Draft 在 anchor 15 后预测 `[41, 41]`，Verify 接受第一个 41，把第二个纠正为 2。测试还逐层比较已提交缓存和单独执行同一有效前缀的缓存，并与逐 token 解码核对。参考 GDN 在块内以 FP32 累加，FP16 递归缓存的写回次数随块长变化，逐 token 路径的浮点状态按容差比较。[用例与断言](../reference/test_block_verify.py)

## 对齐 35/78 基线

拿到基线时，先固定 Target 配置和量化权重、配套 Draft 检查点、tokenizer 版本以及相同 prompt 的 token ID。再核对 Target 的逐步输出、抽取给 Draft 的中间特征、GDN 卷积和递归状态、全注意力 KV，以及 Draft 的候选与已提交 KV。最后逐轮比较候选、接受长度、纠正或额外 token、最终输出和停止原因。参考模型与增量板端执行各有自己的张量槽位，导入时使用对应版本的 runtime.json 和形状、dtype 清单。[模型结构](model-architecture.md)

保留的整网导出与常驻会话含有 TorchAir、模型专用算子和 HIAI 适配。整网接入公开工具链时，需要逐项验证这些依赖及外置权重在公开 NNRT 上的加载。历史运行说明保存在分支起点。[35/78 运行说明](https://github.com/day8reak/qwen3.5-35B-dflash/blob/6a79ef95526d790222d7a8a893e5fc68a63dd53e/docs/run-end-to-end.md)
