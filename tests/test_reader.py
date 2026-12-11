import json
import struct
import tempfile
import unittest
from pathlib import Path
from safetensors_reader import inspect

class ReaderTests(unittest.TestCase):
    def fixture(self, header, payload):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "test.safetensors"
        h = json.dumps(header).encode()
        p.write_bytes(struct.pack("<Q", len(h)) + h + payload)
        return p

    def test_valid(self):
        p = self.fixture({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}, bytes(8))
        self.assertEqual(inspect(p)["tensors"]["x"]["shape"], [2])

    def test_wrong_size(self):
        p = self.fixture({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}, bytes(4))
        with self.assertRaises(ValueError):
            inspect(p)

    def test_overlap(self):
        t = {"dtype":"F32","shape":[1],"data_offsets":[0,4]}
        with self.assertRaises(ValueError):
            inspect(self.fixture({"x":t,"y":t}, bytes(4)))

    def test_trailing_data(self):
        with self.assertRaises(ValueError):
            inspect(self.fixture({}, bytes(4)))

if __name__ == "__main__":
    unittest.main()
