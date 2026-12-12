"""Build the complete Target directly from PyTorch and the local Ascend C sources."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "allops"))
sys.path.insert(0, str(ROOT / "compiler"))
from phase_sources import phase_sources
from audit_omc import SHARED_OPS, audit_omc


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
        return h.hexdigest()


def run(command, directory, env, log):
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}, see {log}")


def inspect_air(air: Path, phase: str, layers: int = 40, context: int | None = None) -> dict:
    from google.protobuf import descriptor_pool, message_factory
    if layers % 4 != 0 or layers <= 0:
        raise ValueError(f"Expected a positive multiple of 4 layers, got {layers}")
    gdn_layers = layers * 3 // 4
    gqa_layers = layers // 4
    state_count = 2 * layers

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile((ROOT / "compiler/data/schema/torchair-ge-ir.pb").read_bytes())
    desc = pool.FindMessageTypeByName("ge.proto.ModelDef")
    cls = (message_factory.GetMessageClass(desc) if hasattr(message_factory, "GetMessageClass")
           else message_factory.MessageFactory(pool).GetPrototype(desc))
    graph, = cls.FromString(air.read_bytes()).graph
    nodes = {node.name: node for node in graph.op}
    window_type = "X90PrefillGdnQkv" if phase == "prefill" else "ConvStateWindow"
    windows = [node for node in graph.op if node.type == window_type]
    length_port = 3 if phase == "prefill" else 1
    if len(windows) != gdn_layers:
        raise ValueError(f"Expected a history window in all {gdn_layers} GDN layers, found {len(windows)}")
    for node in windows:
        length = nodes[node.input[length_port].rsplit(":", 1)[0]]
        if length.name != "effective_length" or length.type != "Data":
            raise ValueError(f"History window {node.name} lost its effective_length input")
    # The production loader pairs states in layer order and checks each descriptor.
    states = sorted((n.attr["index"].i, n) for n in graph.op
                    if n.type == "Data" and n.name.startswith("RefData_layer_"))
    if len(states) != state_count:
        raise ValueError(f"Expected {state_count} named cache inputs, found {len(states)}")
    detected_pages = None
    for index, (_, state) in enumerate(states):
        layer, slot = divmod(index, 2)
        desc = state.output_desc[0]
        dims = tuple(desc.shape.dim)
        if layer % 4 == 3:
            if len(dims) != 4 or dims[1:] != (32, 32, 16) or dims[0] <= 0 or dims[0] > 4096:
                raise ValueError(f"Wrong GQA cache shape for layer {layer}, state {slot}: {dims}")
            if detected_pages is None:
                detected_pages = dims[0]
            elif dims[0] != detected_pages:
                raise ValueError(f"Inconsistent GQA page count at layer {layer}: {dims[0]} != {detected_pages}")
            if context is not None and dims[0] * 32 != context:
                raise ValueError(f"GQA cache context {dims[0] * 32} != expected {context}")
            if state.name != f"RefData_layer_{layer}_{slot}" or desc.dtype != 2:
                raise ValueError(f"Wrong input for layer {layer}, state {slot}: {state.name}")
        else:
            shape = (1, 8192, 4) if slot == 0 else (1, 32, 128, 128)
            if state.name != f"RefData_layer_{layer}_{slot}" or dims != shape or desc.dtype != 2:
                raise ValueError(f"Wrong input for layer {layer}, state {slot}: {state.name}")
    gdr = "X90FloatGateGdr" if phase == "prefill" else "X90StepGatesGdr"
    outputs, = [node for node in graph.op if node.type == "NetOutput"]
    if sum(node.type == gdr for node in graph.op) != gdn_layers:
        raise ValueError(f"Expected {gdn_layers} GDN layers")
    if phase == "prefill":
        from paged_gqa_contract import check_paged_gqa
        check_paged_gqa(graph, gqa_layers, max_pages=detected_pages)
        from expert_residual_contract import check_expert_residual
        check_expert_residual(graph, layers)
    elif sum(node.type == "AdnFusedInferAttention" for node in graph.op) != gqa_layers:
        raise ValueError(f"Expected {gqa_layers} Decode attention layers")
    if len([edge for edge in outputs.input if edge and not edge.endswith(":-1")]) != state_count + 1:
        raise ValueError(f"Expected logits and {state_count} state outputs")
    return {
        "layers": layers,
        "context": (detected_pages * 32 if detected_pages else 0),
        "windows": len(windows),
        "nodes": len(nodes),
        "sha256": checksum(air),
    }


def _run_atc_with_ge_lib(cmd, work: Path, env: dict, log: Path, ge_lib: Path | None):
    toolkit = Path(env["ASCEND_HOME_PATH"]).resolve(strict=True)
    atc_bin = toolkit / "bin/atc.bin"
    if ge_lib is None:
        run(cmd, work, env, log)
        return {"mode": "stock", "library": str(toolkit / "lib64/libge_common_base.so")}

    ge_lib = ge_lib.resolve(strict=True)
    ge_stat = ge_lib.stat()
    # Stage the libge_common_base.so symlink on native Linux /tmp so st_dev/st_ino match /proc/<pid>/maps.
    ovr = Path(tempfile.mkdtemp(prefix="cpro_ge_ovr_"))
    try:
        (ovr / "libge_common_base.so").symlink_to(ge_lib)
        run_env = dict(env)
        prev_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{ovr}:{toolkit / 'lib64'}" + (f":{prev_ld}" if prev_ld else "")
        deps = subprocess.check_output(["/lib64/ld-linux-x86-64.so.2", "--list", str(atc_bin)],
                                       env=run_env, text=True)
        resolved = None
        for line in deps.splitlines():
            if "libge_common_base.so =>" in line:
                resolved = line.split("=>", 1)[1].strip().split(" (", 1)[0]
                break
        if not resolved or not Path(resolved).samefile(ge_lib):
            raise RuntimeError(f"Expected atc.bin to resolve {ge_lib}, got {resolved}")

        direct_cmd = [str(atc_bin), *cmd[1:]]
        mapped_path = None
        with log.open("w") as stream:
            proc = subprocess.Popen(direct_cmd, cwd=work, env=run_env, stdout=stream, stderr=subprocess.STDOUT)
            maps = Path(f"/proc/{proc.pid}/maps")
            for _ in range(5000):
                if proc.poll() is not None:
                    break
                try:
                    for line in maps.read_text().splitlines():
                        parts = line.split(None, 5)
                        if len(parts) == 6 and parts[5].endswith("/libge_common_base.so"):
                            dev = os.makedev(*[int(x, 16) for x in parts[3].split(":")])
                            if (dev, int(parts[4])) != (ge_stat.st_dev, ge_stat.st_ino):
                                proc.terminate()
                                raise RuntimeError(f"atc.bin mapped unexpected libge_common_base.so: {line}")
                            mapped_path = parts[5]
                            break
                except FileNotFoundError:
                    break
                if mapped_path:
                    break
                time.sleep(0.01)
            rc = proc.wait()
        if not mapped_path:
            raise RuntimeError(f"Failed to verify live /proc/maps binding for {ge_lib} (rc={rc}), see {log}")
        if rc != 0:
            raise RuntimeError(f"atc.bin exited {rc}, see {log}")
        return {
            "mode": "source-patched",
            "library": str(ge_lib),
            "sha256": checksum(ge_lib),
            "resolved": resolved,
            "live_mapped": mapped_path,
        }
    finally:
        shutil.rmtree(ovr, ignore_errors=True)


def compile_export(phase: str, air: Path, output: Path, vendor: Path, env: dict,
                   layers: int = 40, ge_lib: Path | None = None, allow_stock_ge: bool = False,
                   soc_version: str = "KirinX90", context: int | None = None) -> dict:
    """Consume the exporter's file in place. ATC alone writes the deployable OMC."""
    if layers > 4 and ge_lib is None and not allow_stock_ge:
        raise RuntimeError(
            "40-layer --external_weight=2 builds (>5 GiB weights) require the source-patched "
            "libge_common_base.so (compiler/patches/ge-9.3-mobile-fileconstant.patch) to relocate "
            "FileConstant args beyond CANN 9.3.0's 5 GiB kMemoryVarManagerMallocSize limit. "
            "Pass --ge-lib /path/to/libge_common_base.so or set GE_COMMON_BASE_LIB "
            "(pass --allow-stock-ge only if your CANN toolkit already includes this fix)."
        )
    audit = inspect_air(air, phase, layers=layers, context=context)
    work = output / "atc-work"
    work.mkdir()
    # TorchAir FileConstant paths are relative to the parent of the graph directory.
    (work / air.parent.name).symlink_to(air.parent.resolve(), target_is_directory=True)
    weights = output / "weight"
    weights.mkdir()
    (work / "weight").symlink_to(weights, target_is_directory=True)
    # The mobile packager reopens this temporary weight by the ATC output
    # basename. Both the graph work directory and output directory may be used.
    combined = f"{phase}_weight_combined"
    for directory in (work, output):
        (directory / combined).symlink_to(weights / combined)
    cmd = ["atc", "--framework=1", f"--soc_version={soc_version}", "--input_format=ND",
           "--external_weight=2", f"--model={air}", f"--output={output / phase}"]
    compile_env = dict(env, ASCEND_CUSTOM_OPP_PATH=str(vendor),
                       GE_EXTERNAL_WEIGHT="2", GE_MOBILE_WEIGHT_SHARE_OPS=",".join(SHARED_OPS))
    ge_info = _run_atc_with_ge_lib(cmd, work, compile_env,
                                   output / "atc.log", ge_lib)
    if checksum(air) != audit["sha256"]:
        raise RuntimeError("Compiler input AIR changed during compilation")
    comb_file = weights / combined
    if comb_file.exists():
        comb_file.unlink()
    omc = output / f"{phase}.omc"
    sidecar, = weights.glob("SubGraph_*.weight")
    omc_report = audit_omc(omc)
    partition = omc_report["partition"]
    shared = weights / "weight_0.weight"
    if (not partition or partition["shared_constants"] != 4 * layers
            or sidecar.stat().st_size != partition["offset"]
            or shared.stat().st_size != partition["size"]):
        raise ValueError("Missing or inconsistent expert weight partition")
    rel = omc_report["relocation"]
    if omc_report["missing_count"] or omc_report["kernel_mismatches"]:
        raise RuntimeError(
            f"OMC kernel audit failed: missing={omc_report['missing_count']} "
            f"mismatches={len(omc_report['kernel_mismatches'])}"
        )
    if rel["raw_var_args"] != 0 or rel["ok_fc_refs"] != rel["total_fc_refs"]:
        raise RuntimeError(
            f"OMC FileConstant relocation audit failed: fc_ok={rel['ok_fc_refs']}/{rel['total_fc_refs']} "
            f"raw_var={rel['raw_var_args']} samples={rel['bad_samples'][:3]}"
        )
    zc = omc_report["zero_copy"]
    if zc["io_offsets_ge_4gib"] != 0:
        raise RuntimeError(
            f"OMC zero-copy IO offset >= 4 GiB (KirinX90 HiAI ROM 32-bit truncation limit!): "
            f"memory_size={zc['memory_size']/1073741824:.3f} GiB "
            f"io_offsets_ge_4gib={zc['io_offsets_ge_4gib']} samples={zc['bad_samples'][:3]}. "
            f"Reduce --context (for 40L Qwen3.5-35B-A3B, max safe power-of-2 context is 65536)."
        )
    audit.update(
        omc_sha256=checksum(omc),
        weight=sidecar.name,
        weight_bytes=sidecar.stat().st_size,
        shared_weight=shared.name,
        partition=partition,
        ge_common_base=ge_info,
        omc_audit={
            "kernel_tasks": omc_report["kernel_tasks"],
            "missing_count": omc_report["missing_count"],
            "kernel_mismatches": len(omc_report["kernel_mismatches"]),
            "relocation": rel,
            "zero_copy": zc,
        },
    )
    return audit


def build(phase: str, out: Path, layers: int = 40, ge_lib: Path | None = None,
          allow_stock_ge: bool = False, te_parallel: int = 2,
          vendor_path: Path | None = None, air_path: Path | None = None,
          prefill_rows: int = 64, soc_version: str = "KirinX90", context: int | None = None):
    rows = prefill_rows if phase == "prefill" else 1
    ctx_len = context if context is not None else 65536
    out.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"{phase}-{layers}l-", dir=out))
    print(f"Build directory {attempt}", flush=True)
    for name in ("export", "tmp", "cache", "vendor"):
        (attempt / name).mkdir()
    # Keep TMPDIR on native Linux tmpfs/ext4 (multiprocessing.Manager binds AF_UNIX sockets,
    # which fail with EOPNOTSUPP when --out is on a mounted Windows/WSL drvfs drive).
    native_tmp = Path(tempfile.mkdtemp(prefix=f"cpro_{phase}_{layers}l_tmp_"))
    env = dict(os.environ, TMPDIR=str(native_tmp), EXPORT_DIR=str(attempt / "export"),
               ASCEND_CACHE_PATH=str(attempt / "cache"), XDG_CACHE_HOME=str(attempt / "cache"),
               PYTHONDONTWRITEBYTECODE="1", MULTI_THREAD_COMPILE="0",
               TE_PARALLEL_COMPILER=str(te_parallel))
    files = (p for directory in ("pytorch", "allops", "compiler") for p in (ROOT / directory).rglob("*")
             if p.is_file() and p.suffix in (".py", ".cpp", ".cc", ".h", ".sh", ".patch"))
    sources = {str(p.relative_to(ROOT)): checksum(p) for p in sorted(files)}
    sources["export.sh"] = checksum(ROOT / "export.sh")
    if vendor_path is not None:
        vendor = vendor_path.resolve(strict=True)
    else:
        args = [f"{name}:{variant}" for name, variant in phase_sources(phase).items()]
        run(["bash", ROOT / "allops/build_vendor.sh", attempt / "vendor", *args], attempt, env, attempt / "vendor.log")
        vendor = Path((attempt / "vendor.log").read_text().strip().splitlines()[-1])
        if not vendor.is_dir():
            raise ValueError(f"Failed to create source vendor at {vendor}")
    if air_path is not None:
        air = air_path.resolve(strict=True)
    else:
        run(["bash", ROOT / "export.sh", str(rows), str(layers), str(ctx_len)], attempt, env, attempt / "export.log")
        air, = (attempt / "export").rglob("export.air")
    result = compile_export(phase, air, attempt, vendor, env, layers=layers,
                            ge_lib=ge_lib, allow_stock_ge=allow_stock_ge,
                            soc_version=soc_version, context=context)
    if any(checksum(ROOT / path) != digest for path, digest in sources.items()):
        raise RuntimeError("Sources changed during the build")
    air_record = str(air.relative_to(attempt)) if air.is_relative_to(attempt) else str(air)
    (attempt / "build.json").write_text(json.dumps(dict(phase=phase, air=air_record, vendor=str(vendor),
                                                       sources=sources, **result), indent=2) + "\n")
    print(attempt / f"{phase}.omc", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prefill", "decode", "both"), default="prefill")
    parser.add_argument("--rows", type=int, choices=(64, 128, 256), default=64,
                        help="Prefill chunk width T (64, 128, or 256)")
    parser.add_argument("--layers", type=int, choices=(4, 40), default=40)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ge-lib", type=Path,
                        default=(Path(os.environ["GE_COMMON_BASE_LIB"]) if os.environ.get("GE_COMMON_BASE_LIB") else None),
                        help="Source-patched libge_common_base.so (or set GE_COMMON_BASE_LIB)")
    parser.add_argument("--allow-stock-ge", action="store_true",
                        help="Allow stock toolkit libge_common_base.so for 40-layer builds")
    parser.add_argument("--te-parallel-compiler", type=int, default=2)
    parser.add_argument("--vendor", type=Path, default=None, help="Reuse a pre-built custom OPP vendor dir")
    parser.add_argument("--air", type=Path, default=None, help="Reuse an already exported AIR file")
    parser.add_argument("--soc", type=str, default="KirinX90",
                        help="ATC --soc_version target (e.g. KirinX90 or Kirin9030)")
    parser.add_argument("--context", type=int, default=None,
                        help="Max KV cache context length (default: 65536; 40L KirinX90 ROM safe ceiling under 4 GiB zero-copy offset limit)")
    args = parser.parse_args()
    if not shutil.which("atc"):
        parser.error("Activate CANN 9.3.0 before compiling")
    if args.phase == "both" and (args.vendor or args.air):
        parser.error("--vendor/--air can only be used with a single --phase")
    for phase in (("prefill", "decode") if args.phase == "both" else (args.phase,)):
        build(phase, args.out.resolve(), layers=args.layers, ge_lib=args.ge_lib,
              allow_stock_ge=args.allow_stock_ge, te_parallel=args.te_parallel_compiler,
              vendor_path=args.vendor, air_path=args.air, prefill_rows=args.rows,
              soc_version=args.soc, context=args.context)
