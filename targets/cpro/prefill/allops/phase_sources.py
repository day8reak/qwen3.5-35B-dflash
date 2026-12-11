"""Host schema and Ascend C variant used for each phase of the production model."""
def phase_sources(phase):
    if phase == "prefill":
        return {
            "DynamicQuant": "DynamicQuant/prefill",
            "TargetGdnPrefillGates": "TargetGdnPrefillGates/prefill",
            "X90AddRmsNormQuantGate": "X90RmsNormQuant/prefill",
            "X90ExactLmHead": "X90ExactLmHead/prefill",
            "X90ExpertSumGatedResidual": "X90ExpertSumGatedResidual/prefill",
            "X90ExpertSumGatedResidualRmsQuant": "X90ExpertSumGatedResidualRmsQuant/prefill",
            "X90ExpertUpQuant": "X90RoutedGmmFp32/prefill",
            "X90FloatGateGdr": "X90FloatGateGdr/prefill",
            "X90FlashGqaPrefill": "X90FlashGqaPrefill/prefill",
            "X90GdnGateQuant": "X90GdnGateQuant/prefill",
            "X90MainRouter": "X90MainRouter/prefill",
            "X90MergeGqaGateQuant": "X90MergeGqaGateQuant/prefill",
            "X90MoeInputProjections": "X90MoeInputProjections/prefill",
            "X90OffsetRmsnorm": "X90OffsetRmsnorm/prefill/attention_and_hidden",
            "X90PagedCacheUpdate": "X90PagedCacheUpdate/shared",
            "X90PrefillGdnQkv": "X90PrefillGdnQkv/prefill",
            "X90PrefillPartialRope": "X90PrefillPartialRope/prefill",
            "X90QLinearFp32Token": "X90QLinearFp32Token/prefill",
            "X90QLinearSmallFp32Token": "X90QLinearSmallFp32Token/prefill",
            "X90RmsNormQuant": "X90RmsNormQuant/prefill",
            "X90RouteQuantizedRows": "X90RouteQuantizedRows/prefill",
            "X90RoutedGmmFp32": "X90RoutedGmmFp32/prefill",
            "X90SliceLastDim": "X90SliceLastDim/shared",
        }
    if phase == "decode":
        common = ("AdnFusedInferAttention", "DynamicQuant", "MoeInitRoutingV3", "SiluPatch", "TargetExpertSwiglu",
                  "TargetGdnConv4", "X90ExactLmHead", "X90MainRouter", "X90SharedGateDot", "X90WeightedExpertSum")
        decode = ("TargetGdnGate", "X90StepGatesGdr", "X90DecodeQLinear", "X90DecodeQLinearExtra")
        ops = {name: f"{name}/decode" for name in common + decode}
        ops.update(
            X90ConcatPair="X90ConcatPair/shared/attention_heads",
            ConvStateWindow="ConvStateWindow",
            X90PagedCacheUpdate="X90PagedCacheUpdate/shared",
            X90PrefillPartialRope="X90PrefillPartialRope/prefill",
            X90Sigmoid="X90Sigmoid/shared",
            X90SliceLastDim="X90SliceLastDim/shared",
            X90OffsetRmsnorm="X90OffsetRmsnorm/decode/hidden",
            X90DecodeRoutedGmmFp32="X90DecodeRoutedGmmFp32/decode/gate_up",
        )
        return ops
    raise ValueError(phase)


if __name__ == "__main__":
    import sys
    for name, path in phase_sources(sys.argv[1]).items():
        print(f"{name}:{path}")
