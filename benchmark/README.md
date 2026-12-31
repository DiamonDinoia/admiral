# Benchmarks

The program `admiral_benchmark` compares the speed of Admiral with that of ducc0. If pkg-config finds `fftw3` and `fftw3f` when the project is configured, it can also compare with FFTW (`--fftw-ab`). The `release` preset builds it.

```bash
cmake --preset release
cmake --build --preset release
./build/release/benchmark/admiral_benchmark --compare      # 1-D against ducc0
./build/release/benchmark/admiral_benchmark --compare-nd   # N-D against ducc0
./build/release/benchmark/admiral_benchmark --verify       # correctness sweep
```

Most modes take `--prec=f32|f64|both`, `--reps`, `--inner`, `--sizes=` and `--shapes=`. Other modes are `--fftw-ab`, `--size=N` and `--r2c` with `--compare-nd`. `--nthreads=N` sets the thread count. `--compare` also takes `--adm-nthreads=N` for Admiral. The ducc0 and FFTW references always use threads.
