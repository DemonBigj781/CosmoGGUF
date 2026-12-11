#!/usr/bin/env bash
# Run inside the existing Cosmopolitan CPython image for the target architecture.
set -euo pipefail
arch=${1:-x86_64}
case "$arch" in x86_64|aarch64) ;; *) exit 2;; esac
test "$(uname -m)" = "$arch"
(cd /probe && sha256sum -c archive-SHA256SUMS)
cd /opt/runtime
runtime=$PWD
dir="$runtime/o/lang/python/build/$arch"
prefix="$runtime/cosmos/$arch"
cc="$runtime/cosmopolitan/cosmocc/bin/$arch-unknown-cosmo-cc"
archive=$(find "$dir" -name libpython3.12.a -print -quit)
header=$(find "$runtime/o/lang/python" -name Python.h -print -quit)
test -r "$archive" && test -r "$header" && test -x "$cc"
"$dir/python" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
config_libs=$("$dir/python" -c 'import sysconfig; print(" ".join(str(sysconfig.get_config_var(k) or "") for k in ("MODLIBS","LIBS","SYSLIBS")))')
read -r -a libs <<< "$config_libs"
cd "$dir"
"$cc" -Wall -Wextra -Werror -I"$(dirname "$header")" -I"$dir" -c /ci/safetensors-embed.c -o /probe/register.o
# Match the working C/Rust probe: discard unused Rust std and memmap helpers.
"$cc" /probe/register.o -L"$prefix/lib" -Wl,--gc-sections -Wl,--start-group \
    /probe/libsafetensors_rust.a "$archive" "${libs[@]}" -Wl,--end-group -o /probe/safetensors-embed.com
cp /ci/safetensors-embed-smoke.py /probe/safetensors-embed-smoke.py
cd /probe
for mode in bare package; do
    /bin/bash -c 'exec ./safetensors-embed.com "$@"' probe "$prefix" /probe/safetensors-embed-smoke.py "$mode"
done
sha256sum safetensors-embed.com libsafetensors_rust.a > SHA256SUMS
