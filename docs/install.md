# Installation

## C++, C and FFTW interfaces

### Requirements

To build Admiral you need CMake 3.25 or later and a C++20 compiler.
GCC 13, Clang 18, Apple Clang and MSVC are supported, as are later versions of these compilers.
We recommend GCC 14 or Clang 19, because older compilers generate slower code.
CMake prints a warning if your compiler is affected.

Admiral depends on the libraries xsimd, poet and snmalloc.
CMake downloads them the first time that you configure the project, so this step needs a network connection.

### Building and installing the library

The following commands build the library and install it in the directory `$PREFIX`.

```{literalinclude} ../scripts/install_prefix.sh
:start-after: [doc:install-prefix]
:end-before: [doc:install-prefix-end]
```

By default, GCC and Clang compile the library for the processor of the machine on which you build it, and it may not run on older processors.
If you need a library for other machines, set the option `ADM_TARGET_ARCH`, or `ADM_DISPATCH` for a library that selects its code at run time.
Both are described in [Build options](build-options.md).

Compilation takes several minutes and a lot of memory.
With MSVC it can take more than an hour.
On Windows we therefore recommend `clang-cl`, which is several times faster.
To use it, open a developer command prompt of Visual Studio and set the environment variables `CC` and `CXX` to `clang-cl` and `CMAKE_GENERATOR` to `Ninja` before you run CMake or `pip`.
A single GCC 14 process can use up to 2.3 GB, and up to 5.1 GB with the address sanitizer enabled.
If your machine runs out of memory, reduce the number of parallel compilations by setting the environment variable `CMAKE_BUILD_PARALLEL_LEVEL`.

If Ninja stops with the message `fatal: unknown placeholder`, the environment variable `NINJA_STATUS` contains a format that your version does not support.
Unset it and try again.

### Using Admiral in a CMake project

If Admiral is installed, add `$PREFIX` to `CMAKE_PREFIX_PATH` and use `find_package`.

```{literalinclude} ../test/package/CMakeLists.txt
:start-after: [doc:find-package]
:end-before: [doc:find-package-end]
:dedent:
:language: cmake
```

You can also build Admiral as part of your own project.
If a copy of the source code is in the directory `admiral`, use `add_subdirectory`.

```{literalinclude} ../test/package/CMakeLists.txt
:start-after: [doc:add-subdirectory]
:end-before: [doc:add-subdirectory-end]
:dedent:
:language: cmake
```

CMake can download the source code for you, with FetchContent

```{literalinclude} ../test/package/CMakeLists.txt
:start-after: [doc:fetchcontent]
:end-before: [doc:fetchcontent-end]
:dedent:
:language: cmake
```

or with [CPM](https://github.com/cpm-cmake/CPM.cmake).

```{literalinclude} ../test/package/CMakeLists.txt
:start-after: [doc:cpm]
:end-before: [doc:cpm-end]
:dedent:
:language: cmake
```

In all cases, link your program with one of the following targets.

| Interface | Header | Shared library | Static library |
|-----------|--------|----------------|----------------|
| C++ | `<admiral/admiral.hpp>` | `admiral::admiral` | `admiral::admiral_static` |
| C | `<admiral/admiral.h>` | `admiral::admiral_c` | `admiral::admiral_c_static` |
| FFTW | `<admiral/fftw3.h>` | `admiral::fftw` | `admiral::fftw_static` |

The static libraries contain C++ code.
A C program that uses one of them must be linked by the C++ compiler, and in CMake it is sufficient to enable both languages with `project(name C CXX)`.

### C++17

The library can be compiled as C++17 with the option `ADM_CXX_STANDARD=17`.
Your program must then also use C++17, because a library that was built for one version of the standard cannot be linked with a program that was built for another.

The interface is the same, except that `admiral::span` is a class of Admiral instead of `std::span`.
The examples in this manual set the fields of `options` by name, as in `{.nthreads = 8}`.
GCC and Clang also accept this in C++17.
With other compilers, give the values in order.

(python-module)=
## Python module

The Python module is available from PyPI under the name `pyadmiral`.

```bash
pip install pyadmiral
```

It is imported as `admiral`.
There are binary packages for Python 3.10 to 3.15, including the free-threaded builds of 3.14 and 3.15, on the following platforms:

* Linux on x86-64 and arm64, with glibc or musl
* macOS on x86-64 and arm64
* Windows on x86-64

The module needs NumPy 1.25 or later.

To compile the module yourself, run

```bash
pip install .
```

in the root directory of the source code.
This needs one of the compilers listed above, and the result is optimized for the processor of your machine.
Use the argument `-C cmake.define.<option>=<value>` to set one of the [build options](build-options.md).
For example, the following command compiles the module for x86-64 processors with SSE4.2.

```bash
pip install . -C cmake.define.ADM_TARGET_ARCH=x86-64-v2
```

The x86-64 packages on PyPI contain code for several generations of processors and select the best version when the module is loaded.
The option `ADM_DISPATCH` builds such a module.
