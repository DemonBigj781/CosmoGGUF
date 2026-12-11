#include <Python.h>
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
int main(void) {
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
    Py_Initialize();
    int rc = PyRun_SimpleString(
        "import numpy as np\n"
        "a = np.arange(32, dtype=np.float32)\n"
        "assert a.sum() == 496\n"
        "assert np.allclose(np.fft.ifft(np.fft.fft(a)), a)\n"
        "assert np.allclose(np.linalg.solve(np.eye(2), [1, 2]), [1, 2])\n"
        "assert np.random.default_rng(42).integers(0, 10, size=4).shape == (4,)\n"
        "from gguf import GGUFWriter, GGUFReader\n"
        "import tempfile, os\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    p = os.path.join(d, 'probe.gguf')\n"
        "    w = GGUFWriter(p, 'llama')\n"
        "    w.add_tensor('probe.weight', a)\n"
        "    w.write_header_to_file()\n"
        "    w.write_kv_data_to_file()\n"
        "    w.write_tensors_to_file()\n"
        "    w.close()\n"
        "    r = GGUFReader(p)\n"
        "    assert r.tensors[0].name == 'probe.weight'\n"
        "    np.testing.assert_array_equal(r.tensors[0].data, a)\n"
        "    del r\n"
        "print('Static GGUF round trip passed')\n");
    if (Py_FinalizeEx() < 0) return 3;
    return rc != 0;
}
