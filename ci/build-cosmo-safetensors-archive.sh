#!/usr/bin/env bash
# Run on the native CI host with Cargo and sccache available.
set -euo pipefail
output=$(realpath "$1")
arch=${2:-x86_64}
case "$arch" in x86_64|aarch64) ;; *) echo "Unsupported target: $arch" >&2; exit 2;; esac
test "$(uname -m)" = x86_64
mkdir -p "$output/bootstrap/src" "$output/site/safetensors"
cd "$output"
cat > bootstrap/Cargo.toml <<'EOF'
[package]
name = "cosmo-safetensors-toolchain"
version = "0.1.0"
edition = "2021"

[build-dependencies]
cosmo-build = "=5.0.2"

[target.'cfg(cosmo)'.dependencies]
cosmo-compat = "=5.0.2"
EOF
printf '%s\n' 'fn main() { cosmo_build::apeify(); }' > bootstrap/build.rs
cat > bootstrap/src/main.rs <<'EOF'
#[cfg(cosmo)]
extern crate cosmo_compat as _;
fn main() {}
EOF
cargo build --release --manifest-path bootstrap/Cargo.toml
spec=$(find "$HOME/.cache/cargo-cosmo" "$output/bootstrap/target" -type f -name "$arch-unknown-cosmo.json" -print -quit)
test -s "$spec"
nightly=$(rustup toolchain list | awk '/^nightly-/{print $1; exit}')
test -n "$nightly"
cc="$HOME/.cache/cargo-cosmo/cosmocc/bin/$arch-unknown-cosmo-cc"
test -x "$cc"
printf 'Target: %s\n' "$spec"
rustc "+$nightly" --version

git clone --depth 1 --branch v0.5.3 https://github.com/huggingface/safetensors.git upstream
git -C upstream rev-parse HEAD > upstream-revision.txt
cd upstream/bindings/python
grep -Fx 'crate-type = ["cdylib"]' Cargo.toml
sed -i 's/^crate-type = \["cdylib"\]$/crate-type = ["staticlib"]/' Cargo.toml
grep -Fx 'crate-type = ["staticlib"]' Cargo.toml
cat > "$output/pyo3-cosmo.cfg" <<'EOF'
implementation=CPython
version=3.12
shared=false
abi3=true
pointer_width=64
suppress_build_script_link_lines=true
EOF
# PyO3's target-lexicon cannot parse our custom target name. Normalize it
# only inside the build-script parser. Cargo still uses the Cosmo target JSON
# and the next stage links against Cosmopolitan's explicit static libpython.
git clone --depth 1 --branch v0.23.5 https://github.com/PyO3/pyo3.git "$output/pyo3"
git -C "$output/pyo3" rev-parse HEAD > "$output/pyo3-revision.txt"
python3 - "$output/pyo3/pyo3-build-config/src/impl_.rs" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1])
text = source.read_text()
anchor = "pub fn target_triple_from_env() -> Triple {\n"
assert text.count(anchor) == 1, "PyO3 target parser moved"
shim = """    if let Ok(target) = env::var("TARGET") {
        if env::var_os("PYO3_CONFIG_FILE").is_some() {
            let alias = match target.as_str() {
                "x86_64-unknown-cosmo" => Some("x86_64-unknown-unknown"),
                "aarch64-unknown-cosmo" => Some("aarch64-unknown-unknown"),
                _ => None,
            };
            if let Some(alias) = alias {
                return alias.parse().expect("valid PyO3 target alias");
            }
        }
    }
"""
source.write_text(text.replace(anchor, anchor + shim, 1))
PY
export PYO3_CONFIG_FILE="$output/pyo3-cosmo.cfg"
export PYO3_CROSS=1
export "CC_${arch}_unknown_cosmo=$cc"
export "CARGO_TARGET_${arch^^}_UNKNOWN_COSMO_LINKER=$cc"
export RUSTFLAGS="--cfg cosmo"
cargo "+$nightly" build -Zjson-target-spec -Z build-std=std,panic_abort,panic_unwind \
    --config "patch.crates-io.pyo3-build-config.path='$output/pyo3/pyo3-build-config'" \
    --release --target "$spec" --target-dir "$output/target"
archive="$output/target/$arch-unknown-cosmo/release/libsafetensors_rust.a"
test -s "$archive"
cp "$archive" "$output/"
nm -g --defined-only "$archive" > "$output/defined-symbols.txt"
grep -E '[[:space:]]T[[:space:]]+PyInit__safetensors_rust$' "$output/defined-symbols.txt"
# Preserve the unmodified public package initializer and dependency resolution.
cp py_src/safetensors/__init__.py "$output/site/safetensors/"
if [ -f Cargo.lock ]; then cp Cargo.lock "$output/Cargo.lock"; fi
if [ ! -f "$output/Cargo.lock" ] && [ -f ../../Cargo.lock ]; then cp ../../Cargo.lock "$output/Cargo.lock"; fi
(cd "$output" && sha256sum libsafetensors_rust.a site/safetensors/__init__.py > archive-SHA256SUMS)
