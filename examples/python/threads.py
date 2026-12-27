"""Several Python threads share one plan. The transforms run at the same time, without the GIL."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import admiral

rng = np.random.default_rng(0)
signals = [rng.random(1 << 18) + 0j for _ in range(16)]
wanted = [np.fft.fft(x) for x in signals]

plan = admiral.Plan(signals[0].shape, signals[0].dtype, nthreads=1)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda x: plan.forward(x, x), signals))  # in place

assert all(np.allclose(x, y) for x, y in zip(signals, wanted))
print(f"{len(signals)} transforms are correct")
