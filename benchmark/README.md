# Benchmarks

`admiral_benchmark` times Admiral against ducc0. It also times FFTW (`--fftw-ab`) when pkg-config finds system `fftw3` and `fftw3f` at configure time. The `release` preset builds it. See the [README](../README.md) for the build commands.

```bash
./build/release/benchmark/admiral_benchmark --compare      # 1-D against ducc0
./build/release/benchmark/admiral_benchmark --compare-nd   # N-D against ducc0
./build/release/benchmark/admiral_benchmark --verify       # correctness sweep
```

Most modes take `--prec=f32|f64|both`, `--reps`, `--inner`, `--sizes=` and `--shapes=`. Other modes are `--fftw-ab`, `--size=N` and `--r2c` with `--compare-nd`. `--nthreads=N` sets the thread count. `--compare` also takes `--adm-nthreads=N` for Admiral. The ducc0 and FFTW references always use threads.
