# 算子来源与适用范围

`4b/` 收录 Qwen3.5 4B 的 Kirin 9030 CCE/AscendC 项目源码。GDN、注意力、W4A8、Top1、长 K 分块、gate 和 QKV 都保留各自的 host/tiling/kernel 及已有前端注册。Chunk64 为单头模拟器参考。ProjectionTileProbe 和 W4A8Projection 含多种 shape 或实验核，注册时选择对应实现；各阶段精度范围见[迁移表](../../../docs/chs-9030-dflash-migration.md)。

`0.8b/` 来自 Qwen3.5 0.8B 项目维护的语言算子，包括在上游快照之后支持 M16 的 FP16 NZ 投影。上游基线为 [HMOS-Device-AI 8b7893e](https://github.com/GbuzhidaoR/HMOS-Device-AI/tree/8b7893ec1b430c311e0f3017dc5efc513aab455e)。源码中的原有版权声明保留；标注 Apache 2.0 的文件对应[许可证全文](LICENSE-Apache-2.0.txt)。

`framework/` 保存旧 ONNX 映射；内核 Python wrapper 若存在，体现旧 DDK 的注册方式。使用公开 CANN 工程模板时可重新生成该版本的 wrapper。目标库、工具链、预编译权重和板端测试数据由实际开发环境提供。
