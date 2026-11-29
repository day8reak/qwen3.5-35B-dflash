"""Compare every FP16 hidden and logit and independently verify board argmax."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path, dtype, shape):
    x = np.fromfile(path, dtype).reshape(shape)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite data in {path}")
    return x


def numeric(ref, board):
    x, y = ref.astype(np.float64), board.astype(np.float64)
    diff = y - x
    return {"cosine": float(np.vdot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))),
            "rmse": float(np.sqrt(np.mean(diff * diff))), "max_abs": float(np.abs(diff).max())}


def compare(case):
    def pair(name, dtype, shape):
        return [load(case / f"{prefix}-{name}.bin", dtype, shape) for prefix in ("ref", "out")]

    hidden = pair("hidden", "<f2", (16, 2048))
    ref, board = pair("logits", "<f2", (15, 248320))
    rt, bt = pair("tokens", "<i4", (15,))
    if not np.array_equal(ref.argmax(1), rt) or not np.array_equal(board.argmax(1), bt):
        raise ValueError(f"{case}: argmax differs from the corresponding logits")
    differences = []
    for i in np.flatnonzero(rt != bt):
        a, b = int(rt[i]), int(bt[i])
        differences.append(dict(row=int(i), reference_token=a, board_token=b,
                                reference_scores=[float(ref[i, a]), float(ref[i, b])],
                                board_scores=[float(board[i, a]), float(board[i, b])]))
    return dict(seed=int(case.name), hidden=numeric(*hidden), logits=numeric(ref, board),
                tokens=bt.tolist(), matched=int((rt == bt).sum()), differences=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    rows = [compare(args.cases / str(seed)) for seed in (17, 23)]
    result = dict(cases=rows, all_tokens_equal=all(r["matched"] == 15 for r in rows))
    (args.cases / "compare.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    if not result["all_tokens_equal"] or any(min(r["hidden"]["cosine"], r["logits"]["cosine"]) < 0.999 for r in rows):
        raise SystemExit(1)
