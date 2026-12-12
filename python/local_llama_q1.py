"""Standalone CPU Q1_0 quantization for the same narrow Llama F32 subset."""

import gguf

from local_llama_q4 import run


def main(argv=None):
    return run(argv, gguf.GGMLQuantizationType.Q1_0)


if __name__ == "__main__":
    raise SystemExit(main())
