#!/usr/bin/env bash
set -euo pipefail
exe=$(realpath "${1:?specify the APE executable}")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
version=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$repo/versions.json")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
run() { env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash -c '"$@"' bash "$exe" "$@"; }
run --help > help
grep -Fq 'convert-llama-f32 MODEL_DIRECTORY OUTPUT.gguf' help
grep -Fq 'quantize-llama-q4-0 INPUT.gguf OUTPUT.gguf' help
grep -Fq 'quantize-llama-q1-0 INPUT.gguf OUTPUT.gguf' help
grep -Fiq 'preview' help
test "$(run --version)" = "CosmoGGUF $version"
rc=0
run convert-llama-f32 only_input >invalid.out 2>invalid.err || rc=$?
test "$rc" -eq 2
grep -Fq 'convert-llama-f32 MODEL_DIRECTORY OUTPUT.gguf' invalid.err
rc=0
run --unrecognized >invalid.out 2>invalid.err || rc=$?
test "$rc" -eq 2
test ! -s invalid.out
