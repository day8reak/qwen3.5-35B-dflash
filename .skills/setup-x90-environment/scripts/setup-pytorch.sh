#!/usr/bin/env bash
# Prepare the CPU PyTorch frontend separately from the CANN compiler Python.
set -eo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: setup-pytorch.sh NEW_FRONTEND_DIR" >&2
    exit 2
fi
frontend=$(realpath -m -- "$1")
mkdir -p -- "$(dirname -- "$frontend")"
mkdir -- "$frontend"
cd -- "$frontend"
python3 -m venv venv
py="$frontend/venv/bin/python"
mkdir wheels
if [[ -n ${X90_WHEEL_CACHE:-} ]]; then
    "$py" -m pip download --no-index --find-links "$X90_WHEEL_CACHE" --no-deps 'torch==2.9.0+cpu' 'torch_npu==2.9.0.post9' -d wheels
else
    "$py" -m pip download --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0+cpu' -d wheels
    "$py" -m pip download --no-deps --index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/ 'torch_npu==2.9.0.post9' -d wheels
fi
"$py" -m pip install wheels/torch-*.whl 'numpy<2' scipy protobuf packaging cloudpickle decorator psutil attrs pyyaml
# The upstream CPU converter uses only TorchAir from the matching Ascend wheel.
"$py" - <<'PY'
from pathlib import Path
from shutil import copyfileobj
import sysconfig
from zipfile import ZipFile

wheel, = Path("wheels").glob("torch_npu-*.whl")
site = Path(sysconfig.get_path("purelib"))
with ZipFile(wheel) as archive:
    for item in archive.infolist():
        path = Path(item.filename)
        if item.is_dir() or path.parts[:3] != ("torch_npu", "dynamo", "torchair"):
            continue
        if ".." in path.parts:
            raise ValueError(path)
        dest = site.joinpath(*path.parts[2:])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as src, dest.open("wb") as dst:
            copyfileobj(src, dst)
assert (site / "torchair" / "__init__.py").is_file()
PY
echo "PyTorch frontend Python: $py"
