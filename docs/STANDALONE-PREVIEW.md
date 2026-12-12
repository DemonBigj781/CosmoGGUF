# CosmoGGUF 0.1.0 preview

This optional developer preview converts a narrow subset of local dense Llama
models to GGUF. It is separate from EasyDiffusion and does not require an
installed Python, Torch, or llama.cpp for conversion. It does not access
Hugging Face or download models, and it does not perform inference or
quantization. No CUDA, ROCm, or Vulkan is needed for conversion.

## Get and run it

From the successful **Unified GGUF roundtrip APE** workflow run on Main, download
the `cosmogguf-0.1.0-preview` artifact (GitHub sign-in may be required). It is a
CI artifact, not a public GitHub Release. Extract it and run on Linux:

```sh
sha256sum -c SHA256SUMS
chmod +x CosmoGGUF.com
env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash ./CosmoGGUF.com --help
env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash ./CosmoGGUF.com convert-llama-f32 /path/to/model /path/to/new-model.gguf
```

Use a new `.gguf` filename on a filesystem that supports hard links. The output
is only published after successful conversion; existing files are never replaced.
`REVISION` records the exact source commit. CI tests the same executable bytes
on x86-64 and ARM64 Linux. Other operating systems are not verified.

## Supported input

- A local directory with minimal `config.json`, a single `model.safetensors`,
  and a basic SentencePiece `tokenizer.model`.
- Dense, untied `LlamaForCausalLM` with at most 64 layers and 128 MiB of F32
  tensor data. Equal and grouped query head layouts are tested.
- The vocabulary must match the configured size; ordinary and special
  token types are checked against the subset in the converter.

The exact configuration fields are in `python/local_llama_f32.py`. This does not
accept typical Hugging Face model directories as-is: tokenizer/generation
sidecars, sharded weights, other dtypes, custom RoPE, and other architectures
are outside this preview. Do not remove metadata from a real model to force
conversion. CI compares synthetic fixtures against unmodified upstream llama.cpp
and evaluates the resulting GGUF models on a separate x86-64 CPU runtime.
