"""Self-contained KirinX90 OMC binary and FileConstant relocation auditor.

Inspects IMOD container partitions 0 (GE ModelDef) and 2 (mobile task payloads)
using only the Python standard library and the bundled GE protobuf descriptor:
  1. Verifies every mobile kernel task has a non-empty stub matching GE's selected binary.
  2. Checks FileConstant addresses against the GE deployment layout, including
     the mobile shared partition, and detects raw variable addresses.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct


_HEADER_BYTES = 256
_UINT32_MAX = (1 << 32) - 1
_SCHEMA_PATH = Path(__file__).resolve().parent / "data/schema/torchair-ge-ir.pb"
SHARED_OPS = ("X90ExpertUpQuant", "X90RoutedGmmFp32", "X90DecodeRoutedGmmFp32")


def deployment_offsets(nodes):
    """Reconstruct GE's two partitions from logical offsets, independent of task args."""
    constants = {n.name: n for n in nodes.values() if n.type == "FileConstant"}
    logical = {name: n.attr["offset"].i for name, n in constants.items()}
    partitioned = [n for n in nodes.values() if "graphop_special_share_weight_size" in n.attr]
    if not partitioned:
        return logical, None
    root, = partitioned
    lengths = {}
    for name, offset in logical.items():
        length = constants[name].attr["length"].i
        if length <= 0 or lengths.setdefault(offset, length) != length:
            raise ValueError(f"Inconsistent FileConstant size at {offset}")
    shared = set()
    for op in nodes.values():
        if op.type in SHARED_OPS:
            for edge in op.input:
                name = edge.rsplit(":", 1)[0]
                if name in logical:
                    shared.add(logical[name])
    offsets = {}
    end = 0
    for source in sorted(lengths.keys() - shared):
        offsets[source] = end
        end += (lengths[source] + 511) & ~511
    boundary = (end + 4095) & ~4095
    end = boundary
    for source in sorted(shared):
        offsets[source] = end
        end += (lengths[source] + 511) & ~511
    if (not shared or boundary != root.attr["graphop_special_share_weight_offset"].i
            or end - boundary != root.attr["graphop_special_share_weight_size"].i
            or end != root.attr["graphop_weight_size"].i):
        raise ValueError("Inferred shared partition disagrees with the compiled GraphOp")
    return {name: offsets[old] for name, old in logical.items()}, {
        "offset": boundary, "size": end - boundary, "shared_constants": len(shared),
    }


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, offset
    raise ValueError("Unterminated protobuf varint")


def _wire_spans(buf, start, end):
    pos = start
    while pos < end:
        tag, pos = _varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if field <= 0:
            raise ValueError("Invalid protobuf field number")
        if wire == 0:
            val, after = _varint(buf, pos)
            yield field, wire, pos, after, val
        elif wire in (1, 5):
            after = pos + (8 if wire == 1 else 4)
            if after > end:
                raise ValueError("Truncated fixed-width protobuf field")
            yield field, wire, pos, after, memoryview(buf)[pos:after]
        elif wire == 2:
            length, pos = _varint(buf, pos)
            after = pos + length
            if after > end:
                raise ValueError("Truncated length-delimited protobuf field")
            yield field, wire, pos, after, memoryview(buf)[pos:after]
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        pos = after


def _fields(buf):
    mv = memoryview(buf)
    return [(f, w, val) for f, w, _, _, val in _wire_spans(mv, 0, len(mv))]


def read_container(path: Path) -> dict:
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER_BYTES or raw[:4] != b"IMOD":
        raise ValueError(f"Not a valid IMOD OMC container: {path}")
    payload_bytes = struct.unpack_from("<I", raw, 0x4C)[0]
    if payload_bytes + _HEADER_BYTES != len(raw):
        raise ValueError("OMC header payload length does not match file size")
    count = struct.unpack_from("<I", raw, _HEADER_BYTES)[0]
    if not 1 <= count <= 35:
        raise ValueError(f"Unexpected OMC partition count: {count}")
    table_bytes = 4 + 12 * count
    consumed = table_bytes
    partitions = []
    for kind, table_word, size in struct.iter_unpack("<III", raw[_HEADER_BYTES + 4:_HEADER_BYTES + table_bytes]):
        if size > _UINT32_MAX - consumed or consumed + size > payload_bytes:
            raise ValueError("OMC partition table exceeds payload bounds")
        partitions.append({
            "type": kind,
            "table_word": table_word,
            "offset": _HEADER_BYTES + consumed,
            "bytes": size,
        })
        consumed += size
    if consumed != payload_bytes:
        raise ValueError("OMC partition sizes do not cover payload exactly")
    return {"raw": raw, "partitions": partitions}


def _load_model_def(part0_bytes):
    from google.protobuf import descriptor_pool, message_factory

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(_SCHEMA_PATH.read_bytes())
    desc = pool.FindMessageTypeByName("ge.proto.ModelDef")
    cls = (message_factory.GetMessageClass(desc) if hasattr(message_factory, "GetMessageClass")
           else message_factory.MessageFactory(pool).GetPrototype(desc))
    return cls.FromString(bytes(part0_bytes))


def audit_omc(model_path: Path, include_tasks: bool = False) -> dict:
    model_path = Path(model_path).resolve(strict=True)
    container = read_container(model_path)
    raw = container["raw"]
    parts = container["partitions"]
    part0 = next(p for p in parts if p["type"] == 0)
    part2 = next(p for p in parts if p["type"] == 2)

    top = memoryview(raw)[part0["offset"]:part0["offset"] + part0["bytes"]]
    attr = {bytes(_fields(v)[0][2]).decode(): _fields(v)[1][2] for k, _, v in _fields(top) if k == 11}
    labels = [bytes(x).decode() for k, _, x in _fields(_fields(attr["task_index_op_name"])[0][2]) if k == 2]
    ge_tasks = [x for k, _, x in _fields(_fields(attr["tasks"])[0][2]) if k == 10]

    graph_types = {}
    selected = {}
    entries_by_name = {}
    for k, _, sub in _fields(top):
        if k != 7:
            continue
        for j, _, op in _fields(sub):
            if j != 6:
                continue
            entries = _fields(op)
            data = {n: v for n, _, v in entries if n in (1, 2)}
            name = bytes(data[1]).decode()
            graph_types[name] = bytes(data[2]).decode()
            for n, _, entry in entries:
                if n != 10:
                    continue
                kv = dict((ek, ev) for ek, _, ev in _fields(entry))
                key = bytes(kv.get(1, b""))
                if key not in (b"_kernel_bin_id", b"_kernelname"):
                    continue
                binary = next((bytes(v).decode() for ck, _, v in _fields(kv[2]) if ck == 2), "")
                if key == b"_kernelname":
                    if binary:
                        entries_by_name[name] = binary
                    continue
                match = re.match(r"(te_[a-z0-9_]+?_[a-f0-9]{64})", binary)
                if match:
                    selected[name] = match.group(1)

    if len(ge_tasks) != len(labels):
        raise ValueError(f"GE task count mismatch: {len(ge_tasks)} vs {len(labels)} labels")
    original = []
    for name, task in zip(labels, ge_tasks):
        original.extend((name, _fields(v)) for k, _, v in _fields(task) if k == 20)

    p2_start = part2["offset"]
    hdr = struct.unpack_from("<10I", raw, p2_start)
    p2_first = p2_start + 40
    p2_end = p2_first + hdr[9]
    if p2_end > p2_start + part2["bytes"]:
        raise ValueError("Mobile task partition payload exceeds partition bounds")

    mobile_slots = []
    try:
        for k, wire, s, e, _ in _wire_spans(raw, p2_first, p2_end):
            if (k, wire) != (10, 2):
                continue
            for j, jw, begin, stop, _ in _wire_spans(raw, s, e):
                if (j, jw) != (20, 2):
                    continue
                slot = {f: (fw, fs, fe) for f, fw, fs, fe, _ in _wire_spans(raw, begin, stop)}
                mobile_slots.append(slot)
                if len(mobile_slots) == len(original):
                    break
            if len(mobile_slots) == len(original):
                break
    except ValueError:
        pass

    if len(original) != len(mobile_slots):
        raise ValueError(f"GE vs mobile kernel task count mismatch: {len(original)} vs {len(mobile_slots)}")

    missing = []
    mismatches = []
    device_tasks = []
    checked = 0
    for idx, ((name, ge_kernel), slot) in enumerate(zip(original, mobile_slots)):
        gdata = {n: v for n, _, v in ge_kernel}
        ge_stub = bytes(gdata.get(10, b"")).decode()
        stub = raw[slot[10][1]:slot[10][2]].decode() if 10 in slot else ""
        if bool(ge_stub) != bool(stub):
            raise ValueError(f"Stub presence mismatch for {name}: {ge_stub!r} vs {stub!r}")
        if name in selected:
            checked += 1
            named = entries_by_name.get(name)
            if named and named.split("__kernel")[0] != selected[name]:
                raise ValueError(f"GE entry {named} disagrees with selected binary {selected[name]} for {name}")
            ok = (stub == named) if named else (stub.split("__kernel")[0] == selected[name])
            if not ok:
                mismatches.append({
                    "device_task": idx,
                    "node": name,
                    "operator_type": graph_types.get(name),
                    "selected": selected[name],
                    "selected_entry": named,
                    "ge_stub": ge_stub,
                    "device_stub": stub,
                })
        device_tasks.append({"device_task": idx, "node": name, "type": graph_types.get(name), "stub": stub})
        if not stub:
            missing.append({
                "device_task": idx,
                "node": name,
                "type": graph_types.get(name),
                "library": bytes(gdata.get(16, b"")).decode(),
                "entry": bytes(gdata.get(17, b"")).decode(),
            })

    # FileConstant relocation audit across all device tasks in part type=2.
    model_def = _load_model_def(top)
    nodes = {n.name: n for g in model_def.graph for n in g.op}
    offsets, partition = deployment_offsets(nodes)
    weight_base = model_def.attr["task_gen_weight_addr"].i if "task_gen_weight_addr" in model_def.attr else 0
    total_fc_refs = 0
    ok_fc_refs = 0
    raw_var_args = 0
    bad_fc_samples = []
    for slot, task in zip(mobile_slots, device_tasks):
        if 13 not in slot:
            continue
        _, s, e = slot[13]
        args = [w for w, in struct.iter_unpack("<Q", raw[s:e])]
        for val in args:
            if 0xC000000000 <= val < 0xD000000000:
                raw_var_args += 1
        node = nodes.get(task["node"])
        if node is None:
            continue
        edges = [edge for edge in node.input if edge and not edge.startswith("^") and not edge.endswith(":-1")]
        for j, edge in enumerate(edges):
            src = nodes.get(edge.rsplit(":", 1)[0])
            if src is not None and src.type == "FileConstant":
                total_fc_refs += 1
                expected = weight_base + offsets[src.name]
                if j < len(args) and args[j] == expected:
                    ok_fc_refs += 1
                elif len(bad_fc_samples) < 10:
                    bad_fc_samples.append({
                        "node": node.name,
                        "input_index": j,
                        "file_constant": src.name,
                        "actual": hex(args[j]) if j < len(args) else None,
                        "expected": hex(expected),
                    })

    # Zero-copy IO offset audit: KirinX90 HiAI ROM truncates Data/NetOutput zero-copy offsets
    # >= 4 GiB (0x1_0000_0000) to uint32_t, silently corrupting RefData state inputs on device.
    memory_size = model_def.attr["memory_size"].i if "memory_size" in model_def.attr else 0
    zero_copy_size = (
        model_def.attr["zero_copy_memory_size"].i
        if "zero_copy_memory_size" in model_def.attr
        else 0
    )
    max_io_offset = 0
    bad_io_offsets = []
    for g in model_def.graph:
        for op in g.op:
            if op.type == "Data":
                for off in op.output_i:
                    if off > max_io_offset:
                        max_io_offset = off
                    if off >= (1 << 32):
                        bad_io_offsets.append({"node": op.name, "kind": "Data", "offset": hex(off)})
            elif op.type == "NetOutput":
                for idx_o, off in enumerate(op.input_i):
                    if off > max_io_offset:
                        max_io_offset = off
                    if off >= (1 << 32):
                        bad_io_offsets.append({"node": f"NetOutput:{idx_o}", "kind": "NetOutput", "offset": hex(off)})

    report = {
        "model": str(model_path),
        "partition": partition,
        "kernel_tasks": len(mobile_slots),
        "missing_count": len(missing),
        "checked_binary_selections": checked,
        "kernel_mismatches": mismatches,
        "missing_types": dict(Counter(row["type"] for row in missing)),
        "unnamed": missing,
        "relocation": {
            "total_fc_refs": total_fc_refs,
            "ok_fc_refs": ok_fc_refs,
            "raw_var_args": raw_var_args,
            "bad_samples": bad_fc_samples,
        },
        "zero_copy": {
            "memory_size": memory_size,
            "zero_copy_memory_size": zero_copy_size,
            "max_io_offset": max_io_offset,
            "io_offsets_ge_4gib": len(bad_io_offsets),
            "bad_samples": bad_io_offsets[:10],
        },
    }
    if include_tasks:
        report["device_tasks"] = device_tasks
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any check fails")
    args = parser.parse_args()
    report = audit_omc(args.model)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    rel = report["relocation"]
    zc = report["zero_copy"]
    print(
        f"OMC audit: tasks={report['kernel_tasks']} missing={report['missing_count']} "
        f"mismatches={len(report['kernel_mismatches'])} "
        f"fc_ok={rel['ok_fc_refs']}/{rel['total_fc_refs']} raw_var={rel['raw_var_args']} "
        f"mem={zc['memory_size']/1073741824:.2f}GiB io_ge_4gib={zc['io_offsets_ge_4gib']}"
    )
    if args.strict:
        if (report["missing_count"] or report["kernel_mismatches"]
                or rel["raw_var_args"] != 0 or rel["ok_fc_refs"] != rel["total_fc_refs"]
                or zc["io_offsets_ge_4gib"] != 0):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
