# CosmoGGUF architecture

## Mission
A maintained transitional SafeTensors-to-GGUF command-line converter. Ship a Cosmopolitan Actually Portable Executable (CosmoGGUF.com), invoked by applications rather than linked. Deprecate after native EasyDiffusion-Cpp conversion achieves verified parity. APL is optional research, not a milestone; no custom APG format.

## Build feasibility
Use cosmocc for the portable executable. Investigate Nuitka-generated C and compatible CPython runtime linkage; Nuitka does not remove CPython dependencies. Target self-contained distribution without external Python or PyTorch. Verify host Vulkan loader interoperability separately per OS and architecture. Do not claim portability until tested.

## Conversion
Validate input and architecture-specific mapping; prefer Vulkan compute for supported tensor transforms and quantization; recover to CPU on backend failures in auto mode. Forced Vulkan reports failure. Shared GGUF writer validates and atomically publishes output. Unsupported models and malformed input fail explicitly.

## Command contract
Proposed --convert INPUT --output OUTPUT --backend auto|vulkan|cpu; structured progress and errors, nonzero failure exit codes. Keep engine separate from command dispatch. Host invokes without shell interpolation.

## Milestones
1. Native and cosmocc command smoke tests.
2. Nuitka and CPython build/link feasibility.
3. Vulkan loader and compute feasibility.
4. Validated SafeTensors reader, GGUF writer and CPU reference.
5. Vulkan-first routing and parity tests.
6. Architecture profiles, bounded memory and atomic output.
7. Integration and cross-platform verification.

## Status
Experimental; no working converter or portable runtime has been verified.
