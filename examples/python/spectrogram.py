"""A spectrogram. The frames overlap in the memory of the signal, and no frame is copied."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import admiral

rate, size, step = 48_000, 1024, 256
time = np.arange(10 * rate) / rate
signal = np.sin(2 * np.pi * (1000 * time + 200 * time**2))  # from 1000 Hz to 5000 Hz

frames = sliding_window_view(signal, size)[::step]
plan = admiral.Plan(frames.shape, frames.dtype, axes=1)
power = np.abs(plan.forward(frames)) ** 2

peak = power.argmax(axis=1) * rate / size
middle = (np.arange(len(frames)) * step + size / 2) / rate
assert np.all(np.abs(peak - (1000 + 400 * middle)) < rate / size)
print(f"{len(frames)} frames, the peak goes from {peak[0]:.0f} Hz to {peak[-1]:.0f} Hz")
