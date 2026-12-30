import numpy as np

import admiral

rng = np.random.default_rng(0)

# [doc:plan]
x = rng.random((100, 512)) + 1j * rng.random((100, 512))
y = np.empty_like(x)

plan = admiral.Plan(x.shape, x.dtype, axes=1)
plan.forward(x, y)   # from x to y
plan.forward(x, x)   # in place
z = plan.inverse(y)  # a new array, scaled by 1 / 512
# [doc:plan-end]
assert np.allclose(np.fft.ifft(y), z) and np.allclose(x, y)

# [doc:real]
signal = rng.random((64, 100))
plan = admiral.Plan(signal.shape, signal.dtype)
spectrum = np.empty(plan.spectrum_shape, plan.spectrum_dtype)  # (64, 51), complex128

plan.forward(signal, spectrum)
plan.inverse(spectrum, signal, overwrite_x=True)  # spectrum has no useful data after this
# [doc:real-end]
assert np.allclose(np.fft.rfft2(signal), plan.forward(signal))

# [doc:real-in-place]
plan = admiral.Plan((64, 100), np.float64)
spectrum = np.zeros(plan.spectrum_shape, plan.spectrum_dtype)
signal = spectrum.view(np.float64)[:, :100]  # the same memory

signal[...] = 1
plan.forward(signal, spectrum)
plan.inverse(spectrum, signal)
# [doc:real-in-place-end]
assert np.allclose(signal, 1)

# [doc:functions]
y = admiral.fft(x)                      # last axis
y = admiral.fftn(x, axes=(0, 1))
admiral.ifftn(y, out=x, norm="ortho")
r = admiral.irfft(admiral.rfft(x.real), n=512)

n = admiral.next_fast_len(1009)         # 1024, not a prime
y = admiral.fft([1, 2, 3], n)           # with zeros after the data
c = admiral.dct(x.real, norm="ortho")   # type 2, as scipy.fft.dct
# [doc:functions-end]
assert np.allclose(r, x.real)
assert np.allclose(y, np.fft.fft([1, 2, 3], n))
assert np.allclose(admiral.idct(c, norm="ortho"), x.real)
print("admiral: all results are correct")
