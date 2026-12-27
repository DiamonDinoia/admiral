"""A Gaussian blur. One buffer holds the image and its spectrum, so the loop allocates nothing."""

import numpy as np

import admiral

rows, columns, sigma = 480, 640, 3
plan = admiral.Plan((rows, columns), np.float32)
spectrum = np.zeros(plan.spectrum_shape, plan.spectrum_dtype)
image = spectrum.view(np.float32)[:, :columns]

fy, fx = np.fft.fftfreq(rows)[:, None], np.fft.rfftfreq(columns)
gaussian = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2)).astype(np.float32)

for frame in range(10):
    image[...] = 0
    image[240, 100 + frame] = 1  # a point that moves
    plan.forward(image, spectrum)
    spectrum *= gaussian
    plan.inverse(spectrum, image)

y, x = np.arange(rows)[:, None] - 240, np.arange(columns) - 109
exact = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
error = np.abs(image - exact).max()
assert error < 1e-7
print(f"largest error of the last image: {error:.1e}")
