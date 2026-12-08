# 35B DFlash packed192 Draft（一次 15 候选，39.85 ms）

六层 block-diffusion Draft 的 PyTorch 前端、导出与编译脚本。一次图调用生成 **anchor + 15 个候选**，滑动 192 行 KV 缓存，最终交付为内嵌权重版本。

## 实测

| 版本 | 真实新特征窗口 p50 | 零新增 case18 p50 |
| --- | ---: | ---: |
| 初始 13 个小 M 投影 + 逐头 MatMulV3 | 204.713 ms | 198.788 ms |
| 长 K 分块投影 + 窗口 softmax | 154.303 ms | 154.118 ms |
| 12 个 DraftCacheSplice 更新六层 KV | 89.481 ms | 87.700 ms |
| **RoPE/KV 静态切片 + 32 行 K/V 双块投影 + 内嵌权重** | **39.846 ms** | **37.863 ms** |

最后两版 7/7 窗口提速，105/105 候选 ID 相同；63 个冻结轨迹窗口的 945 个候选与上一版一致。

## 目录

```
frontend/model/qwen35_moe_dflash/          # PyTorch 模型包（六层 Draft、增量实现、导出所需模块）
frontend/targets/cpro/draft-public/
  export_packed.py                         # 导出入口：PyTorch → AIR/epair
  build_packed.sh                          # 打包构建
scripts/
  preexport.sh                             # 准备权重并调用导出
  build_packed.sh                          # 同上（副本）
  build-direct.sh                          # 内嵌权重编译与验收
  benchmark.sh                             # 板端计时
```

## 关键前端文件

| 文件 | 作用 | SHA-256 |
| --- | --- | --- |
| `frontend/model/qwen35_moe_dflash/draft/incremental/channel_layout.py` | RoPE 半区交换、K/V 通道 0:1024 / 1024:2048 的静态切片 | `6a064ee9…` |
| `frontend/model/qwen35_moe_dflash/draft/incremental/mobile_window.py` | 滑动窗口/缓存与块内注意力路径 | `66e9b529…` |
| `frontend/model/qwen35_moe_dflash/draft/incremental/kv_projection_x90.py` | `DraftKvRowGemm`：32 行 K/V 投影拆成两个 16 行 Cube 块 | `68c4774a…` |
| `frontend/targets/cpro/draft-public/export_packed.py` | 导出 `AbsolutePositionPackedDraft`/`PackedX90Draft` | `94536b9f…` |

四个哈希与构建时的 `selected-source.json` 完全一致。

## 复现步骤

1. 准备权重与目录（参数见 `scripts/preexport.sh` 头部）：
   ```
   bash scripts/preexport.sh <whole> <section> <control> <private> <build> <ordered> <stable>
   ```
2. 导出：
   ```
   python -Bu frontend/targets/cpro/draft-public/export_packed.py ...
   ```
3. 打包/编译（内嵌权重版本）：
   ```
   bash scripts/build_packed.sh ...
   bash scripts/build-direct.sh ...
   ```
4. 板端计时：
   ```
   bash scripts/benchmark.sh
   ```

## 说明

- 本目录只包含 PyTorch 源码与脚本；导出的 AIR/OMC、19 GB 级权重和板端部署不在此仓库，按发布包单独交付。
- 模型依赖 `cann_local_lm` 的 TorchAir 转换器与自定义算子；算子源码见 `targets/cpro/ops/`。
- 绝对 RoPE 位置在滑动 192 行缓存后继续递增；anchor 与候选属于同一请求。
