# CosmoGGUF architecture

## Mission
Provide a maintained, transitional SafeTensors-to-GGUF conversion library using Cosmopolitan C, embedded Python and Vulkan compute. Deprecate only after a native C++ replacement demonstrates equivalent supported functionality and reliability.

## Execution
1. Validate input and identify model architecture using embedded Python conversion rules.
2. In automatic mode, probe host Vulkan loader, devices and required compute capabilities. Prefer Vulkan for supported tensor transforms and quantization.
3. Fall back to CPU when Vulkan is unavailable or recoverably fails. Do not silently ignore malformed inputs or unsupported architectures.
4. Serialize GGUF through a shared native writer, validate output and atomically publish the completed file. Never publish partial conversion output.

## Boundaries
- Cosmopolitan C: portable runtime and stable C API; static library is the initial target, with optional CLI.
- Embedded Python: architecture-specific tensor mapping and metadata, avoiding PyTorch and external Python installation where feasible.
- Vulkan: optional host driver bridge and compute shaders; no bundled proprietary driver.
- CPU: reference tensor transforms and quantization.
- SafeTensors reader and GGUF writer: shared validated I/O.

## Proposed modes
Auto (Vulkan first, CPU fallback), forced Vulkan (report failure), forced CPU (reference testing). Report selected backend and fallback reason.

## Verification milestones
- Prove Cosmopolitan and embedded Python build compatibility.
- Prove native Vulkan loader interoperability on Linux and Windows separately.
- Implement synthetic SafeTensors fixtures and GGUF validation.
- Implement CPU reference conversion and Vulkan parity tests with quantization-specific tolerances.
- Add architecture-specific conversion profiles; do not claim arbitrary model compatibility.
- Verify failure recovery, bounded memory use and atomic output.
- Establish stable API and integration tests before EasyDiffusion-Cpp adoption.

## Lifecycle
Experimental -> operational -> optional integration -> native C++ replacement -> deprecation after verified parity. Keep this repository independent and preserve its API contract where practical.

## Current status
Design only. No working converter, embedded interpreter, or Vulkan bridge has yet been verified. Cross-platform Vulkan loading and library ABI interoperability are open feasibility questions.
