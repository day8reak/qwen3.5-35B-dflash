"""Host schema and Ascend C variant used for the active Prefill production model."""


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
            "X90GdnGateQuant": "X90GdnGateQuant/prefill",
            "X90GqaWindowPv": "X90GqaWindowPv/prefill",
            "X90GqaWindowQk": "X90GqaWindowQk/prefill",
            "X90MainRouter": "X90MainRouter/prefill",
            "X90MoeInputProjections": "X90MoeInputProjections/prefill",
            "X90OffsetRmsnorm": "X90OffsetRmsnorm/prefill/attention_and_hidden",
            # One public registration unit builds pack, softmax and fused merge-gate-quant together.
            "X90PackGqa": "X90PackGqa/prefill",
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
    raise ValueError(f"Unsupported phase for prefill source package: {phase}")


if __name__ == "__main__":
    import sys
    for name, path in phase_sources(sys.argv[1]).items():
        print(f"{name}:{path}")
