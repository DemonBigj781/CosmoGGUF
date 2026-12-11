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
No upstream conversion or portable packaging verified yet.
