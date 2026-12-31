Admiral
=======

Admiral is a C++ library for computing the discrete Fourier transform (DFT) of complex and real data, and the discrete cosine and sine transforms (DCT and DST).
Transforms can have any size and any number of dimensions, and every size takes :math:`O(n \log n)` operations, including large primes.
Single, double and long double precision are supported, and large transforms can use several threads.

The library has four interfaces:

* The :doc:`C++ interface <cpp-api>` gives access to all the transforms.
* The :doc:`C interface <c-api>` covers complex and real transforms of any rank.
* The :doc:`FFTW interface <fftw>` implements part of the FFTW 3 interface, so that existing programs can use Admiral without changes to their source code.
* The :doc:`Python module <python-api>` transforms NumPy arrays. Its functions follow ``numpy.fft`` and ``scipy.fft``.

To compute a transform, you first create a plan, which holds the shape of the data and the algorithm chosen for it.
The plan can then be executed any number of times.
Planning is fast enough that there is no equivalent of FFTW's wisdom files.
If you need a transform only once, you can also call a function that plans and executes in one step.

How to use this manual
----------------------

:doc:`install` explains how to build the library and how to link a program against it.
:doc:`tutorial` introduces the C++ interface with short examples, from a complex one-dimensional transform to multi-threaded execution.
Python users can go directly to :doc:`python-api`.

:doc:`definitions` states exactly what each transform computes, including the sign of the exponent, the scale factors and the order of the output.
The remaining chapters are reference material for each interface and for the build options.

The source code is available at https://github.com/DiamonDinoia/admiral, where bugs can also be reported.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   install
   tutorial
   definitions
   cpp-api
   c-api
   python-api
   fftw
   build-options
