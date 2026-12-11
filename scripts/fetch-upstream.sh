#!/bin/sh
set -eu
# Require reviewed immutable commit IDs; never silently follow moving branches.
if [ "$#" -ne 2 ]; then
    echo "Usage: sh scripts/fetch-upstream.sh LLAMA_COMMIT SD_COMMIT" >&2
    exit 2
fi
for rev in "$@"; do
    case "$rev" in *[!0-9a-f]*|'') echo "Invalid commit SHA" >&2; exit 2;; esac
    [ "${#rev}" -eq 40 ] || { echo "Expected 40-character commit SHA" >&2; exit 2; }
done
cd "$(dirname "$0")/.."
mkdir -p upstream
fetch() {
    dir="$1"
    url="$2"
    rev="$3"
    if [ ! -e "$dir" ]; then
        git clone --no-checkout "$url" "$dir"
    fi
    [ "$(git -C "$dir" remote get-url origin)" = "$url" ] || { echo "Unexpected origin: $dir" >&2; exit 1; }
    [ -z "$(git -C "$dir" status --porcelain)" ] || { echo "Dirty checkout: $dir" >&2; exit 1; }
    git -C "$dir" fetch origin "$rev"
    git -C "$dir" checkout --detach "$rev"
    git -C "$dir" submodule update --init --recursive
}
fetch upstream/llama.cpp https://github.com/ggml-org/llama.cpp.git "$1"
fetch upstream/stable-diffusion.cpp https://github.com/leejet/stable-diffusion.cpp.git "$2"
