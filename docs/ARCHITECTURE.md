# CosmoGGUF

CosmoGGUF packages existing conversion tools as a Cosmopolitan APE command, not a new conversion engine. Maintain it until native EasyDiffusion-Cpp conversion achieves parity.

## Upstream reuse
Use llama.cpp conversion scripts and gguf-py for supported language models; evaluate stable-diffusion.cpp and its applicable conversion tools for diffusion models. Preserve upstream source and licenses. Pin reviewed revisions before release. Existing experimental reader is not a production dependency.

## Build and execution
First establish upstream native Python conversion baseline. Then test Nuitka-generated C and CPython runtime compatibility with cosmocc. Final target CosmoGGUF.com, invoked via arguments without shell interpolation, with no external Python installation. APL is optional research only.

Vulkan-first for operations supported by upstream GGML Vulkan, CPU fallback for recoverable backend failures. Python conversion scripts do not automatically use Vulkan; verify actual offload and report unsupported operations. Never claim GPU acceleration solely because Vulkan is installed. Do not implement duplicate tensor mappings, serialization or quantization algorithms.

## Milestones
1. Fetch reviewed upstream revisions and establish conversion dependencies.
2. Native baseline conversion and fixtures.
3. Nuitka and cosmocc feasibility, including native extension dependencies.
4. GGML Vulkan and CPU capability tests and adapter integration.
5. Self-contained APE packaging and cross-platform validation.

## Status
The first converter target is a local Llama-family model directory with
Safetensors weights, config and tokenizer. Use the pinned llama.cpp
`convert_hf_to_gguf.py` unchanged as the reference CLI. A weights file by
itself is not enough to supply GGUF architecture and tokenizer metadata.
Hosted Hugging Face model lookup/download is out of scope for this milestone;
it can be added separately. This does not remove any dependency needed for
local parsing.

### Offline reference check (host Python)

Check out llama.cpp at `LLAMA_COMMIT` from `upstream.lock`. In a Python 3.12
environment install llama.cpp's
`requirements/requirements-convert_hf_to_gguf.txt` and `safetensors`, then
run `make test-upstream LLAMA_DIR=/path/to/llama.cpp PYTHON=/path/to/venv/bin/python`.
The test uses a generated tiny Llama fixture and a fresh offline Hugging Face
cache. It checks architecture, tensor count and exact values in the resulting
GGUF, leaves source files unchanged, and verifies that truncated input fails
without producing output.

### Portable runtime boundary

The existing Rust/C Safetensors and static NumPy/GGUF probes are component
tests, not the model converter. The pinned upstream local path parses weights
with `gguf.utility.SafetensorsLocal`, then uses PyTorch tensor operations;
Transformers also supplies model configuration and tokenizer support.
The host PyO3 archive alone does not satisfy these dependencies. Establish
which local dependencies can actually run under the existing Cosmopolitan
CPython before promoting a portable converter. Do not ship host wheels inside
the APE and count a host-only import as proof. The release gate is the same
offline model fixture run through the packaged command on both x86-64 and
ARM64. Remote model resolution, diffusion-specific conversion, and further
optimizations are separate work.
