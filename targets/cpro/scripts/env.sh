#!/usr/bin/env bash
# Source this helper when an existing model adapter needs REPO_DIR and AI_RUN_DIR.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Source this script in Bash.' >&2
    exit 2
fi
if [[ -z ${X90_ENV_DIR:-} || -z ${AI_RUN_DIR:-} ]]; then
    echo 'Set X90_ENV_DIR to the public compiler environment and AI_RUN_DIR to the model artifact directory.' >&2
    return 2
fi
source "$X90_ENV_DIR/activate.sh" || return
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
export REPO_DIR AI_RUN_DIR PYTHONPATH="$REPO_DIR/model${PYTHONPATH:+:$PYTHONPATH}"
