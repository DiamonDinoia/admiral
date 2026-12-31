# Build options

Options are given to CMake when you configure the project.
For example, the following command configures Admiral for x86-64 processors with AVX2 and FMA:

```{literalinclude} ../scripts/options.sh
:start-after: [doc:target-arch]
:end-before: [doc:target-arch-end]
```

The options that select what is built are on by default if Admiral is the main project, and off if another project includes it.
All other options have the same default in both cases.

## Library

`ADM_TARGET_ARCH` (default `native`)
: The processor for which the library is compiled. The value `native` stands for the processor of the build machine. The value `none` adds no compiler option, so that you can set your own. Any other value is the name of an architecture or a processor and is passed to GCC and Clang without changes. CMake uses `-mcpu` for 32-bit Arm, for PowerPC and for Apple processors, and `-march` for the others. MSVC compiles for AVX2 on x86 processors unless the value is `x86-64`, and ignores the option on Arm.

`ADM_DISPATCH` (default `OFF`)
: Compile the transforms for several generations of processors and choose the best version at run time. Use this option to distribute one binary to many machines. `ADM_TARGET_ARCH` must then be the oldest processor that you want to support, for example `x86-64`. The option needs the programs `nm` and `objcopy`, on Windows it needs clang-cl, and it cannot be combined with interprocedural optimization.

`ADM_ENABLE_THREADS` (default `ON`)
: Compile the multi-threaded transforms. If the option is `OFF`, every plan runs on one thread and the library does not need a threads library. The same is true for WebAssembly unless you compile with `-pthread`.

`ADM_USE_FAST_MATH` (default `ON`)
: Compile the library with `-ffast-math`, or `/fp:fast` for MSVC. The transform of an array that contains infinities or NaNs is then unspecified. This option affects only the source files of Admiral and not your own.

`ADM_CXX_STANDARD` (default `20`)
: The version of the C++ standard, which can be `17`, `20` or `23`. See [C++17](install.md#c17) for the differences.

`ADM_BUILD_PYTHON` (default `OFF`)
: Build the Python module. This needs the development files of Python and NumPy. You do not have to set the option if you use `pip`, see [Installation](install.md#python-module).

## Tests, benchmarks and examples

`ADM_BUILD_TESTS`
: Build the test programs. They use Catch2, which CMake downloads. Run them with `ctest`.

`ADM_BUILD_BENCHMARKS`
: Build the program `admiral_benchmark`, which compares Admiral with ducc0. CMake downloads ducc0 and nanobench. If FFTW is installed, the program can also compare Admiral with FFTW.

`ADM_BUILD_EXAMPLES`
: Build the programs in the directory `examples`. `ctest` runs these as well.
