"""Solves laplacian(u) = f in a periodic box."""

import numpy as np

import admiral

n = 128
x = np.arange(n) * 2 * np.pi / n
exact = np.sin(x)[:, None, None] * np.cos(2 * x)[:, None] * np.sin(3 * x)
f = -(1**2 + 2**2 + 3**2) * exact

k, kz = np.fft.fftfreq(n, 1 / n), np.fft.rfftfreq(n, 1 / n)
k2 = k[:, None, None] ** 2 + k[:, None] ** 2 + kz**2
k2[0, 0, 0] = 1  # the mean of u is free, and the mean of f is 0

plan = admiral.Plan(f.shape, f.dtype, effort="measure")  # threads from the size of the box
spectrum = plan.forward(f)
spectrum /= -k2
u = plan.inverse(spectrum, overwrite_x=True)  # no copy of the spectrum

error = np.abs(u - exact).max()
assert error < 1e-13
print(f"largest error of u: {error:.1e}")
