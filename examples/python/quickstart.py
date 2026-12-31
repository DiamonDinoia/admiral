import numpy as np

import admiral

x = np.random.default_rng(0).random((100, 512))

y = admiral.rfft(x)  # the same as numpy.fft.rfft(x)
z = admiral.irfft(y)

plan = admiral.Plan(x.shape, x.dtype, axes=1)
plan.forward(x, y)   # writes the result to y
plan.inverse(y, z)

assert np.allclose(y, np.fft.rfft(x)) and np.allclose(z, x)
print("quickstart: all results are correct")
