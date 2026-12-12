# CosmoGGUF CPU candidate

This optional developer preview converts a narrow subset of local dense Llama
models to GGUF. It is separate from EasyDiffusion and does not require an
installed Python, Torch, or llama.cpp for conversion. It does not access
Hugging Face, download models, or perform inference. In addition to conversion,
it provides separate experimental CPU Q4_0 and Q1_0 commands. None of these commands requires
CUDA, ROCm, or Vulkan.

## Get and run it

From the successful **Unified GGUF roundtrip APE** workflow run on Main, download
the `cosmogguf-0.0.1-1.1.1-cpu-candidate` artifact (GitHub sign-in may be required). It is a
CI artifact, not a public GitHub Release. Extract it and run on Linux:

```sh
sha256sum -c SHA256SUMS
chmod +x CosmoGGUF.com
env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash ./CosmoGGUF.com --help
env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash ./CosmoGGUF.com convert-llama-f32 /path/to/model /path/to/new-model.gguf
```

Use a new `.gguf` filename on a filesystem that supports hard links. The output
is only published after successful conversion; existing files are never replaced.
`REVISION` records the exact source commit. `VERSIONS.json` records the
CosmoGGUF primary version (0.0.1), upstream llama.cpp base version (1.1.1),
exact development revision, bundled gguf-py package version (0.19.0), and
GGUF file format version (3). The latter two are distinct. This build embeds
gguf-py from that same source revision, so there is no independent tertiary
suffix. It does not embed the llama.cpp inference runtime. CI tests the same executable bytes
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

## CPU quantization experiment

After producing a compatible F32 GGUF, run the standalone quantizer on that
file. Choose a fresh output filename.

```sh
env -u PYTHONHOME -u PYTHONPATH PYTHONNOUSERSITE=1 bash ./CosmoGGUF.com quantize-llama-q4-0 /path/to/f32.gguf /path/to/new-q4.gguf
```

This path uses the existing pinned gguf-py Q4_0 CPU kernel with the embedded
NumPy runtime. It quantizes the two-dimensional weights, keeps the one-dimensional
norm scales in F32, and does not modify the F32 input. Hidden and feed-forward
widths must be multiples of the 32-value Q4_0 block. The input must be from
the supported dense Llama F32 subset; requantization and split files are refused.
For the separate `quantize-llama-q1-0 INPUT.gguf OUTPUT.gguf` format, both widths
must be divisible by 128. Q1_0 uses one sign bit per quantized weight plus a
16-bit scale per 128-weight block (1.125 bits per block weight); F32 norm
scales, metadata and tokenizer increase that effective whole-file rate.
This experiment is not Q4_K, IQ1, or an importance-matrix quantizer. Validation uses synthetic complete models and is
not a model quality benchmark. CI requires the same CPU conversion path on both
Linux architectures and checks against the pinned native Q4_0 and Q1_0 oracles and x86-64 CPU inference. GPU work is
deferred.
