"""Host schema and Ascend C variant used for each phase of the production model."""
def phase_sources(phase):
    common = ("AdnFusedInferAttention", "DynamicQuant", "MoeInitRoutingV3", "SiluPatch", "TargetExpertSwiglu",
              "TargetGdnConv4", "X90ExactLmHead", "X90MainRouter", "X90SharedGateDot", "X90WeightedExpertSum")
    prefill = ("TargetGdnGate", "X90FloatGateGdr", "X90GdrDecayFp32", "TargetGdnPrefillGates", "X90QLinearFp32Token",
               "X90QLinearSmallFp32Token", "X90RoutedGmmFp32")
    decode = ("TargetGdnGate", "X90StepGatesGdr", "X90DecodeQLinear", "X90DecodeQLinearExtra")
    if phase not in ("prefill", "decode"):
        raise ValueError(phase)
    ops = {name: f"{name}/{phase}" for name in common + (prefill if phase == "prefill" else decode)}
    ops.update(X90ConcatPair="X90ConcatPair/shared/attention_heads", ConvStateWindow="ConvStateWindow", X90PagedCacheUpdate="X90PagedCacheUpdate/shared",
               X90Sigmoid="X90Sigmoid/shared")
    ops["X90SliceLastDim"] = "X90SliceLastDim/shared"
    if phase == "prefill":
        ops["X90PrefillPartialRope"] = "X90PrefillPartialRope/prefill"
        ops["X90SwigluQuant"] = "X90SwigluQuant/prefill"
        ops["X90ExpertUpQuant"] = "X90RoutedGmmFp32/prefill"
        ops["X90PrefillGdnQkv"] = "X90PrefillGdnQkv/prefill"
        # One public registration unit builds the pack, softmax and merge kernels together.
        ops["X90RmsNormQuant"] = "X90RmsNormQuant/prefill"
        ops["X90RmsNormQuantGate"] = "X90RmsNormQuant/prefill"
        ops["X90MoeInputProjections"] = "X90MoeInputProjections/prefill"
        ops["X90RouteQuantizedRows"] = "X90RouteQuantizedRows/prefill"
        ops["X90ExpertSumResidual"] = "X90ExpertSumResidual/prefill"
        ops["X90ExpertSumGatedResidual"] = "X90ExpertSumGatedResidual/prefill"
        ops["X90PackGqa"] = "X90PackGqa/prefill"
        ops["X90GqaWindowQk"] = "X90GqaWindowQk/prefill"
        ops["X90GqaWindowPv"] = "X90GqaWindowPv/prefill"
        ops["X90OffsetRmsnorm"] = "X90OffsetRmsnorm/prefill/attention_and_hidden"
    else:
        ops["X90OffsetRmsnorm"] = "X90OffsetRmsnorm/decode/hidden"
        ops["X90DecodeRoutedGmmFp32"] = "X90DecodeRoutedGmmFp32/decode/gate_up"
    return ops


if __name__ == "__main__":
    import sys
    for name, path in phase_sources(sys.argv[1]).items():
        print(f"{name}:{path}")
