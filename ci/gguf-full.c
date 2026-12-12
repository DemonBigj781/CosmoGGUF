#include <Python.h>
#include <stdio.h>
#include <string.h>
#ifndef COSMOGGUF_VERSION
#define COSMOGGUF_VERSION "0.0.0"
#endif
extern PyObject *PyInit__multiarray_umath(void);
extern PyObject *PyInit__simd(void);
extern PyObject *PyInit__pocketfft_umath(void);
extern PyObject *PyInit__umath_linalg(void);
extern PyObject *PyInit_lapack_lite(void);
extern PyObject *PyInit__bounded_integers(void);
extern PyObject *PyInit__common(void);
extern PyObject *PyInit__generator(void);
extern PyObject *PyInit__mt19937(void);
extern PyObject *PyInit__pcg64(void);
extern PyObject *PyInit__philox(void);
extern PyObject *PyInit__sfc64(void);
extern PyObject *PyInit_bit_generator(void);
extern PyObject *PyInit_mtrand(void);
extern PyObject *PyInit__safetensors_rust(void);
#ifdef COSMOGGUF_RUST_ARM_STAT
extern int cosmo_gguf_rust_fstat_used(void);
#endif
static int run_vocab_probe(const char *path) {
    PyObject *value = PyUnicode_DecodeFSDefault(path);
    if (!value) { PyErr_Print(); return -1; }
    int set = PySys_SetObject("_cosmogguf_vocab_path", value);
    Py_DECREF(value);
    if (set < 0) { PyErr_Print(); return -1; }
    return PyRun_SimpleString(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from google.protobuf.internal import api_implementation\n"
        "from sentencepiece_vocab import read_pieces\n"
        "assert api_implementation.Type() == 'python'\n"
        "assert 'sentencepiece' not in sys.modules\n"
        "pieces = read_pieces(Path(sys._cosmogguf_vocab_path))\n"
        "print(json.dumps([(p.text, p.score, p.kind) for p in pieces]))\n");
}

static int run_llama_command(const char *module_name, const char *input, const char *output) {
    int rc = 1;
    PyObject *module = PyImport_ImportModule(module_name);
    PyObject *main_fn = module ? PyObject_GetAttrString(module, "main") : NULL;
    PyObject *args = main_fn ? PyList_New(0) : NULL;
    PyObject *in = args ? PyUnicode_DecodeFSDefault(input) : NULL;
    PyObject *out = in ? PyUnicode_DecodeFSDefault(output) : NULL;
    PyObject *result = NULL;
    if (out && PyList_Append(args, in) == 0 && PyList_Append(args, out) == 0)
        result = PyObject_CallFunctionObjArgs(main_fn, args, NULL);
    if (result) {
        long status = PyLong_AsLong(result);
        if (!PyErr_Occurred() && (status == 0 || status == 2)) rc = (int)status;
    }
    if (PyErr_Occurred()) PyErr_Print();
    Py_XDECREF(result);
    Py_XDECREF(out);
    Py_XDECREF(in);
    Py_XDECREF(args);
    Py_XDECREF(main_fn);
    Py_XDECREF(module);
    return rc;
}

static void print_usage(FILE *stream) {
    fputs("CosmoGGUF " COSMOGGUF_VERSION "\n"
          "Usage: CosmoGGUF.com convert-llama-f32 MODEL_DIRECTORY OUTPUT.gguf\n"
          "       CosmoGGUF.com quantize-llama-q4-0 INPUT.gguf OUTPUT.gguf\n"
          "       CosmoGGUF.com quantize-llama-q1-0 INPUT.gguf OUTPUT.gguf\n"
          "       CosmoGGUF.com --help | --version\n"
          "Offline preview for small, unsharded dense Llama F32 models.\n", stream);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        print_usage(stdout);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("CosmoGGUF " COSMOGGUF_VERSION);
        return 0;
    }
    const int vocab_probe = argc == 3 && strcmp(argv[1], "--probe-vocab") == 0;
    const int convert_llama = argc == 4 &&
        (strcmp(argv[1], "convert-llama-f32") == 0 ||
         strcmp(argv[1], "--probe-convert-llama-f32") == 0);
    const int quantize_llama_q4 = argc == 4 && strcmp(argv[1], "quantize-llama-q4-0") == 0;
    const int quantize_llama_q1 = argc == 4 && strcmp(argv[1], "quantize-llama-q1-0") == 0;
    if (argc != 1 && !vocab_probe && !convert_llama && !quantize_llama_q4 && !quantize_llama_q1) {
        print_usage(stderr);
        return 2;
    }
    if (PyImport_AppendInittab("safetensors._safetensors_rust", PyInit__safetensors_rust) < 0) return 2;
    if (PyImport_AppendInittab("numpy._core._multiarray_umath", PyInit__multiarray_umath) < 0) return 2;
    if (PyImport_AppendInittab("numpy._core._simd", PyInit__simd) < 0) return 2;
    if (PyImport_AppendInittab("numpy.fft._pocketfft_umath", PyInit__pocketfft_umath) < 0) return 2;
    if (PyImport_AppendInittab("numpy.linalg._umath_linalg", PyInit__umath_linalg) < 0) return 2;
    if (PyImport_AppendInittab("numpy.linalg.lapack_lite", PyInit_lapack_lite) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._bounded_integers", PyInit__bounded_integers) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._common", PyInit__common) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._generator", PyInit__generator) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._mt19937", PyInit__mt19937) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._pcg64", PyInit__pcg64) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._philox", PyInit__philox) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random._sfc64", PyInit__sfc64) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random.bit_generator", PyInit_bit_generator) < 0) return 2;
    if (PyImport_AppendInittab("numpy.random.mtrand", PyInit_mtrand) < 0) return 2;
    fputs("probe: initializing embedded CPython\n", stderr);
    Py_Initialize();
    fputs("probe: CPython initialized\n", stderr);
    if (vocab_probe) {
        int rc = run_vocab_probe(argv[2]);
        if (Py_FinalizeEx() < 0) return 3;
        return rc != 0;
    }
    if (convert_llama || quantize_llama_q4 || quantize_llama_q1) {
        const char *module = convert_llama ? "local_llama_f32" :
                             (quantize_llama_q4 ? "local_llama_q4" : "local_llama_q1");
        int rc = run_llama_command(module, argv[2], argv[3]);
        if (Py_FinalizeEx() < 0) return 3;
#ifdef COSMOGGUF_RUST_ARM_STAT
        if (convert_llama && rc == 0 && !cosmo_gguf_rust_fstat_used()) return 4;
#endif
        return rc;
    }
    int rc = PyRun_SimpleString(
        "import sys\n"
        "assert not any(name in sys.builtin_module_names for name in (\"readline\", \"_gdbm\", \"_uuid\"))\n"
        "import faulthandler\n"
        "faulthandler.enable()\n"
        "def stage(name): print('probe: ' + name, file=sys.stderr, flush=True)\n"
        "stage('importing NumPy')\n"
        "import numpy as np\n"
        "stage('exercising NumPy')\n"
        "a = np.arange(32, dtype=np.float32)\n"
        "assert a.sum() == 496\n"
        "assert np.allclose(np.fft.ifft(np.fft.fft(a)), a)\n"
        "assert np.allclose(np.linalg.solve(np.eye(2), [1, 2]), [1, 2])\n"
        "assert np.random.default_rng(42).integers(0, 10, size=4).shape == (4,)\n"
        "stage('importing gguf-py')\n"
        "from gguf import GGUFWriter, GGUFReader\n"
        "import tempfile, os\n"
        "import importlib, sys\n"
        "from pathlib import Path\n"
        "stage('importing Safetensors')\n"
        "from safetensors import safe_open\n"
        "assert importlib.import_module('numpy._core._multiarray_umath').__spec__.origin == 'built-in'\n"
        "assert importlib.import_module('safetensors._safetensors_rust').__spec__.origin == 'built-in'\n"
        "fixture = bytes.fromhex('40000000000000007b2270726f6265223a7b226474797065223a22463332222c227368617065223a5b325d2c22646174615f6f666673657473223a5b302c385d7d7d2020202020200000a03f000020c0')\n"
        "expected = np.array([1.25, -2.5], dtype=np.float32)\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    source = Path(d) / 'probe.safetensors'\n"
        "    source.write_bytes(fixture)\n"
        "    stage('opening Safetensors file')\n"
        "    with safe_open(source, framework='np', device='cpu') as opened:\n"
        "        stage('reading file-backed tensor')\n"
        "        assert opened.keys() == ['probe']\n"
        "        a = opened.get_tensor('probe')\n"
        "        assert isinstance(a, np.ndarray) and a.shape == (2,) and a.dtype == np.float32\n"
        "        np.testing.assert_array_equal(a, expected)\n"
        "    stage('Safetensors file closed')\n"
        "    assert source.read_bytes() == fixture\n"
        "    assert not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)\n"
        "    p = os.path.join(d, 'probe.gguf')\n"
        "    stage('writing GGUF')\n"
        "    w = GGUFWriter(p, 'llama')\n"
        "    w.add_tensor('probe.weight', a)\n"
        "    w.write_header_to_file()\n"
        "    w.write_kv_data_to_file()\n"
        "    w.write_tensors_to_file()\n"
        "    w.close()\n"
        "    stage('reading GGUF')\n"
        "    r = GGUFReader(p)\n"
        "    assert r.tensors[0].name == 'probe.weight'\n"
        "    np.testing.assert_array_equal(r.tensors[0].data, expected)\n"
        "    del r\n"
        "print('Static Safetensors to GGUF tensor round trip passed')\n");
    fputs("probe: finalizing embedded CPython\n", stderr);
    if (Py_FinalizeEx() < 0) return 3;
#ifdef COSMOGGUF_RUST_ARM_STAT
    if (rc == 0 && !cosmo_gguf_rust_fstat_used()) {
        fputs("ARM64 Rust fstat translation was not exercised\n", stderr);
        return 4;
    }
    if (rc == 0) fputs("ARM64 Rust fstat translation passed\n", stderr);
#endif
    return rc != 0;
}
