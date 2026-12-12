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
The pinned llama.cpp converter has a host-only, offline reference test.
It converts synthetic one-layer Llama models with equal and grouped-query
head counts. The fixture contract checks all 12 tensor names, shapes, F32
types and values (including independent Q/K row order), tokenizer pieces,
scores and special IDs, and model dimensions. It also checks input files
remain unchanged and truncated input produces no output. Run it with
`make test-upstream LLAMA_DIR=/path/to/pinned/llama.cpp` using the host
dependencies pinned in the reference workflow. CI additionally builds
`llama-simple` from that same revision and requires CPU prompt evaluation on
both converted fixtures. For local parity set `COSMOGGUF_LLAMA_SIMPLE` to the
path of that executable. The synthetic weights test load and execution, not
output quality.

The unified APE has a separate x86-64 and ARM64 smoke test: original
Safetensors bindings and NumPy load a Safetensors file, and upstream gguf-py
writes and reads its tensor. That verifies transport, not full conversion.
The host converter still depends on Torch, Transformers and the relevant
tokenizer implementation even with model downloads disabled. The next gate
is running the same model fixture bytes through the standalone candidate and
comparing all tensor values and semantic metadata against the host
reference, then loading the resulting model with llama.cpp. No Vulkan,
quantization or full standalone model conversion is claimed by these tests.

### Portable SentencePiece vocabulary probe

The converter's local Llama route needs vocabulary metadata from a
`tokenizer.model`. The standalone runtime probe stages the schema shipped by
upstream SentencePiece and reads it using protobuf's pure-Python runtime.
It checks exact token order, text, scores and raw types against the native
SentencePiece library with an offline fixture, including byte fallback,
Unicode and user-defined/control tokens. Empty and truncated files must
fail. This probe does not implement tokenization, invent GGUF token mappings,
or make full standalone model conversion operational.

### Full-model portable acceptance probe

The test executable accepts `--probe-convert-llama-f32 MODEL_DIR OUT.gguf`.
The path intentionally rejects anything outside a small, unsharded, dense
Llama F32 checkpoint with the minimal configuration, untied weights, and
basic SentencePiece vocabulary. It streams arrays through the original
Safetensors reader and gguf-py writer, using upstream tensor names. A patch
against the pinned llama.cpp commit moves the original attention layout
method unchanged into a framework-neutral module used by both converter
paths. The host oracle runs completely unmodified upstream code.

The probe refuses existing outputs and publishes only after complete writes.
CI checks exact expected tensors and tokenizer metadata on both native
architectures. x86-64 additionally compares with the host oracle and evaluates
a CPU prompt from the portable output. Shards, quantization, other model
families, hosted downloads, hardware acceleration and release packaging are
outside this gate.
