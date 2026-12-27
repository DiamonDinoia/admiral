# pyadmiral

The Python module `admiral`: fast Fourier transforms of numpy arrays. The engine reads and writes the memory of the arrays, so a transform needs no copy.

```bash
pip install pyadmiral
```

```python
import admiral
import numpy as np

x = np.ones((100, 1024), np.complex64)
plan = admiral.Plan(x.shape, x.dtype, axes=1)
plan.forward(x, x)       # in place
y = admiral.ifft(x)      # one-shot, into a new array
```

- Complex and real transforms of any size and of any axes, in `float32`, `float64` and `longdouble`.
- Arrays of any strides, in place or not.
- Threads inside a transform. A plan also serves several Python threads at the same time.

The [Python API](https://diamondinoia.com/admiral/python-api.html) lists all arguments.
The [examples](https://github.com/DiamonDinoia/admiral/tree/master/examples/python) are complete programs.
