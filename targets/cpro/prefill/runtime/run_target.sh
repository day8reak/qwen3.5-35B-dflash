#!/system/bin/sh
# Place this script, generate, libcann_lm_engine.so and libc++_shared.so together on CPro.
# The executable validates both the original serial form and --resident.
app_dir=$(CDPATH= cd "$(dirname "$0")" && pwd) || exit 1
export LD_LIBRARY_PATH="$app_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The OpenHarmony CPro platform SDK supplies the internationalization symbols needed by NNRT.
platform_intl=/system/lib64/platformsdk/libintl_util.z.so
if [ -r "$platform_intl" ]; then
    export LD_PRELOAD="$platform_intl${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$app_dir/generate" "$@"
