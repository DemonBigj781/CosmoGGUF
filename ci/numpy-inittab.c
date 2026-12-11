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
int register_numpy(void) {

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
    return 0;
}
