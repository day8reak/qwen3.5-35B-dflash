#!/usr/bin/env bash
# Install the public mobile-station toolkit and build the epair-to-OMC compiler.
set -eo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: setup.sh NEW_ENV_DIR" >&2
    exit 2
fi
if [[ $(uname -sm) != 'Linux x86_64' || $(id -u) == 0 ]]; then
    echo "Use an ordinary user on an x86_64 Linux host." >&2
    exit 2
fi
root=$(realpath -m -- "$1")
user_dir=$(realpath -- "$HOME")
[[ $root != "$user_dir" && $root != / && $user_dir != "$root/"* ]] || exit 2
for tool in curl git cmake g++ make python3 unshare mount; do command -v "$tool" >/dev/null; done
# Exclusively claim a new directory. An existing installation may still be in use.
mkdir -p -- "$(dirname -- "$root")"
mkdir -- "$root"
cd -- "$root"
mkdir packages logs tmp installer-records
python3 -m venv venv
export PYTHONNOUSERSITE=1
venv/bin/python -m pip install 'numpy<2' attrs decorator psutil scipy sympy networkx requests pyyaml cffi protobuf packaging cloudpickle 'setuptools<81' wheel > logs/python.log 2>&1

base='https://kiri-obs.obs.cn-north-4.myhuaweicloud.com/Cann%20Large%20Model%20Foundation%208.5.0.rc003'
toolkit=Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run
ops=Ascend-cann-kirinx90-ops_9.3.0_linux-x86_64.run
for pkg in "$toolkit" "$ops"; do
    if [[ -n ${CANN_PACKAGE_CACHE:-} && -f "$CANN_PACKAGE_CACHE/$pkg" ]]; then
        cp --reflink=auto -- "$CANN_PACKAGE_CACHE/$pkg" "packages/$pkg"
    else
        curl -fLsS --retry 3 "$base/$pkg" -o "packages/$pkg.part"
        mv "packages/$pkg.part" "packages/$pkg"
    fi
done

# The vendor installer records a default installation at ~/Ascend even with
# --install-path. Give it private per-user files without changing HOME.
unshare --user --map-current-user --keep-caps --mount --propagation private \
    bash -e -s -- "$root" "$user_dir" "$toolkit" "$ops" <<'INSTALL'
root=$1
user_dir=$2
shift 2
shadow="$root/installer-records"
if [[ $root == "$user_dir/"* ]]; then
    relative=${root#"$user_dir/"}
    mkdir -p -- "$shadow/$relative"
    mount -i --bind "$root" "$shadow/$relative"
fi
mount -i --rbind "$shadow" "$user_dir"
cd -- "$root"
export TMPDIR="$root/tmp" PATH="$root/venv/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1
for pkg; do
    log="$root/logs/${pkg%.run}.log"
    if ! bash "packages/$pkg" --install --quiet --install-path="$root/Ascend" >"$log" 2>&1; then
        tail -30 "$log" >&2
        exit 1
    fi
    echo "Installed $pkg"
done
INSTALL
test -f Ascend/cann/set_env.sh

git init -q upstream
git -C upstream remote add origin https://gitcode.com/cann/cann-local-lm.git
revision=12de8120893c40593cda944bd5089e14a3a1cc6d
git -C upstream fetch --depth=1 origin "$revision"
git -C upstream checkout -q --detach FETCH_HEAD
test "$(git -C upstream rev-parse HEAD)" = "$revision"
mkdir build-deps
ln -s "$root/upstream/executorch_npu/third_party/nlohmann_json" build-deps/json
curl -fLsS --retry 3 https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.14.0 -o packages/googletest-v1.14.0.tar.gz
tar -xzf packages/googletest-v1.14.0.tar.gz -C tmp
jobs=${BUILD_JOBS:-4}
(
    cmake -S tmp/googletest-1.14.0 -B tmp/gtest-build -DCMAKE_BUILD_TYPE=Release -DBUILD_GMOCK=OFF -DCMAKE_INSTALL_PREFIX="$root/build-deps/gtest"
    cmake --build tmp/gtest-build --parallel "$jobs"
    cmake --install tmp/gtest-build
) >logs/gtest.log 2>&1

cat > activate.sh <<'ACTIVATE'
# Source from a clean Bash shell.
_x90_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$_x90_dir/venv/bin/activate"
export PYTHONNOUSERSITE=1
source "$_x90_dir/Ascend/cann/set_env.sh"
export SOC_VERSION=KirinX90 CONVERTER_PYTHON="$_x90_dir/venv/bin/python"
source "$_x90_dir/upstream/scripts/cann_lm_compile/set_env.sh"
export PATH="$_x90_dir/upstream/build:$PATH"
unset _x90_dir
ACTIVATE
source ./activate.sh >logs/activate.log 2>&1
(
    cmake -S upstream -B upstream/build -DCMAKE_BUILD_TYPE=Release \
        -DASCEND_INSTALL_PATH="$ASCEND_HOME_PATH/x86_64-linux" \
        -DMIRROR_THIRD_PARTY=ON -DCANN_3RD_LIB_PATH="$root/build-deps" \
        -DBUILD_ENGINE=OFF -DBUILD_CONVERTER=ON -DBUILD_TESTS=OFF -DBUILD_COMPILE_TOOL=ON
    cmake --build upstream/build --target cann_lm_compile --parallel "$jobs"
) >logs/build.log 2>&1
command -v cann_lm_compile
printf 'Environment ready. Run: source %q\n' "$root/activate.sh"
