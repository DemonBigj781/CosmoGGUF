"""Prove that the converter vocabulary adapter matches real SentencePiece."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2

# Stage the original schema as a top-level module, just as the APE will. The
# isolated child cannot accidentally load a native extension via sentencepiece.
REPO = Path(__file__).resolve().parents[1]
PROBE = r"""
from google.protobuf.internal import api_implementation
assert api_implementation.Type() == 'python'
import json, sys
from pathlib import Path
from sentencepiece_vocab import read_pieces
try:
    values = read_pieces(Path(sys.argv[1]))
except ValueError as exc:
    print(exc, file=sys.stderr)
    raise SystemExit(2)
assert 'sentencepiece' not in sys.modules
print(json.dumps([(p.text, p.score, p.kind) for p in values]))
"""


class SentencePieceVocabTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        schema = Path(sentencepiece_model_pb2.__file__)
        (self.root / "sentencepiece_model_pb2.py").write_bytes(schema.read_bytes())

    def read(self, model):
        env = os.environ.copy()
        env.update(
            PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
            PYTHONNOUSERSITE="1",
            PYTHONPATH=os.pathsep.join(filter(None, [
                str(self.root), str(REPO / "python"), env.get("PYTHONPATH"),
            ])),
        )
        ape = env.get("COSMOGGUF_VOCAB_APE")
        if ape:
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            # The runtime must use its own Python and dependencies, not those
            # installed on the runner to train the fixture.
            return subprocess.run(
                ["bash", "-c", '"$@"', "cosmogguf-test", str(Path(ape).resolve()),
                 "--probe-vocab", str(model)],
                env=env, capture_output=True, text=True, timeout=30,
            )
        return subprocess.run(
            [sys.executable, "-c", PROBE, str(model)],
            env=env, capture_output=True, text=True, timeout=30,
        )

    def test_pieces_match_native_sentencepiece(self):
        import json

        corpus = self.root / "corpus.txt"
        corpus.write_text("the fox jumps\n狐が飛ぶ\n" * 12, encoding="utf-8")
        prefix = self.root / "tokenizer"
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(prefix), model_type="bpe",
            vocab_size=300, hard_vocab_limit=False, byte_fallback=True,
            control_symbols=["<control>"], user_defined_symbols=["<user>"],
            num_threads=1, minloglevel=2,
        )
        model = prefix.with_suffix(".model")
        processor = spm.SentencePieceProcessor(model_file=str(model))
        types = sentencepiece_model_pb2.ModelProto.SentencePiece
        expected = []
        for index in range(processor.vocab_size()):
            text = processor.id_to_piece(index)
            if processor.is_unknown(index):
                kind = types.UNKNOWN
            elif processor.is_control(index):
                kind = types.CONTROL
            elif processor.is_unused(index):
                kind = types.UNUSED
            elif processor.is_byte(index):
                kind = types.BYTE
            elif text == "<user>":
                kind = types.USER_DEFINED
            else:
                kind = types.NORMAL
            expected.append([text, processor.get_score(index), kind])
        actual = self.read(model)
        self.assertEqual(actual.returncode, 0, actual.stderr)
        self.assertEqual(json.loads(actual.stdout), expected)

    def test_truncated_and_empty_models_are_rejected(self):
        invalid = self.root / "invalid.model"
        for data in (b"", b"\x0a\x07\x0a\x02x"):
            with self.subTest(data=data):
                invalid.write_bytes(data)
                result = self.read(invalid)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("SentencePiece model", result.stderr)


if __name__ == "__main__":
    unittest.main()
