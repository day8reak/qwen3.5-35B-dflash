"""Check both GE shared partitions and their tensor layouts before binding a donor."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

from audit_omc import _load_model_def, audit_omc, deployment_offsets, read_container


def digest(path):
    # Reading multi-GiB files through 9p is expensive. Hash on the volume's host when possible.
    if str(path).startswith("/mnt/") and shutil.which("powershell.exe") and shutil.which("wslpath"):
        native = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
        name = native.replace("'", "''")
        command = f"$ErrorActionPreference='Stop'\n(Get-FileHash -LiteralPath '{name}' -Algorithm SHA256).Hash"
        return subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive",
                                         "-Command", command], text=True).lower().strip()
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def io_contract(nodes, layers):
    controls = {n.name:n.output_desc[0] for n in nodes.values() if n.type == "Data"}
    width = tuple(controls["input_ids"].shape.dim)
    states = {name:(desc.dtype, tuple(desc.shape.dim))
              for name,desc in controls.items() if name.startswith("RefData_")}
    pages = states["RefData_layer_3_0"][1][0]
    if len(width) != 2 or width[0] != 1 or not 0 < pages <= 4096 or len(states) != layers*2:
        raise ValueError("Invalid Target input descriptors")
    for layer in range(layers):
        for slot in range(2):
            dims = (pages,32,32,16) if layer%4 == 3 else ((1,8192,4) if slot == 0 else (1,32,128,128))
            if states.get(f"RefData_layer_{layer}_{slot}") != (2,dims):
                raise ValueError(f"Unexpected Target state at layer {layer} slot {slot}")
    return {"rows":width[1], "layers":layers, "context":pages*32, "state_count":len(states)}


def inspect(model_path, layers):
    directory = model_path.parent / "weight"
    audit = audit_omc(model_path)
    partition = audit["partition"]
    if not partition or partition["shared_constants"] != 4 * layers:
        raise ValueError("Wrong number of shared expert tensors")
    rel = audit["relocation"]
    if (rel["raw_var_args"] or rel["ok_fc_refs"] != rel["total_fc_refs"]
            or audit["zero_copy"]["io_offsets_ge_4gib"] or audit["missing_count"]
            or audit["kernel_mismatches"]):
        raise ValueError(audit)
    model = read_container(model_path)
    part, = (p for p in model["partitions"] if p["type"] == 0)
    graph = _load_model_def(model["raw"][part["offset"]:part["offset"]+part["bytes"]])
    nodes = {n.name: n for g in graph.graph for n in g.op}
    main, = [g for g in graph.graph if "special_share_weight_file_name" in g.attr]
    root, = [n for n in main.op if n.type == "GraphOp"]
    shared = directory / (main.attr["special_share_weight_file_name"].s.decode() + ".weight")
    private = directory / (root.name + ".weight")
    if (shared.name != "weight_0.weight" or shared.stat().st_size != partition["size"]
            or private.stat().st_size != partition["offset"]):
        raise ValueError("Missing or incomplete weight partition")
    offsets, _ = deployment_offsets(nodes)
    layout = []
    for name, pos in offsets.items():
        if pos < partition["offset"]:
            continue
        op = nodes[name]
        desc = op.output_desc[0]
        layout.append((pos - partition["offset"], op.attr["length"].i, desc.dtype,
                       list(desc.shape.dim), op.attr["_value_sha256"].s.decode()))
    layout.sort()
    total = 0
    for offset, size, dtype, shape, key in layout:
        if offset != total or not key:
            raise ValueError("Missing or overlapping expert weight")
        total += size
    if total != partition["size"]:
        raise ValueError("Weight partition coverage mismatch")
    report = {"omc":model_path.name, "omc_sha256":sha256(model["raw"]).hexdigest(),
              "private":private.name, "shared":shared.name, "shared_sha256":digest(shared),
              "partition":partition,"io":io_contract(nodes, layers),"tasks":audit["kernel_tasks"], "relocation":rel,
              "zero_copy":audit["zero_copy"], "missing":audit["missing_count"],
              "mismatches":len(audit["kernel_mismatches"]), "layout":layout}
    return report


def deploy(target, paths, reports):
    """Keep both private sidecars alongside one canonical weight_0.weight."""
    sources = {phase + ".omc": path for phase, path in paths.items()}
    for phase, report in reports.items():
        name = report["private"]
        if Path(name).name != name or "weight/" + name in sources:
            raise ValueError("Ambiguous private sidecar")
        sources["weight/" + name] = paths[phase].parent / "weight" / name
    sources["weight/weight_0.weight"] = paths["prefill"].parent / "weight/weight_0.weight"
    target.mkdir(parents=True, exist_ok=False)
    (target / "weight").mkdir()
    for name, source in sources.items():
        try:
            os.link(source, target / name)
        except OSError:
            with source.open("rb") as src, (target / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefill", type=Path)
    parser.add_argument("decode", type=Path)
    parser.add_argument("--layers", type=int, choices=(4,40), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deploy", type=Path,
                        help="Create a new directory with two OMCs and one weight directory for both InitWeights calls")
    args = parser.parse_args()
    pre = inspect(args.prefill.resolve(), args.layers)
    dec = inspect(args.decode.resolve(), args.layers)
    if (pre["io"]["rows"] not in (64,128,256) or dec["io"]["rows"] != 1
            or pre["io"]["context"] != dec["io"]["context"]):
        raise ValueError("Expected matching Prefill and T1 Decode state layouts")
    if pre["layout"] != dec["layout"] or pre["shared_sha256"] != dec["shared_sha256"]:
        raise ValueError("Incompatible shared partitions")
    if args.deploy:
        deploy(args.deploy, {"prefill":args.prefill.resolve(), "decode":args.decode.resolve()},
               {"prefill":pre, "decode":dec})
    result = {"layers":args.layers, "same_layout":True, "same_shared_bytes":True,
              "prefill":pre, "decode":dec}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Verified", pre["partition"]["size"], "shared bytes", pre["shared_sha256"])


if __name__ == "__main__":
    main()
