from collections.abc import Sequence
from typing import Any, Literal, SupportsIndex, TypeAlias, final

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

__version__: str

_Array: TypeAlias = NDArray[Any]
_Integers: TypeAlias = SupportsIndex | Sequence[SupportsIndex]
_Norm: TypeAlias = Literal["backward", "ortho", "forward"] | None

@final
class Plan:
    def __new__(
        cls,
        shape: _Integers,
        dtype: DTypeLike,
        *,
        axes: _Integers | None = None,
        nthreads: SupportsIndex = 0,
        effort: Literal["estimate", "measure", "fast"] = "estimate",
        pin_threads: bool = False,
    ) -> Plan: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def axes(self) -> tuple[int, ...]: ...
    @property
    def spectrum_shape(self) -> tuple[int, ...]: ...
    @property
    def spectrum_dtype(self) -> np.dtype[Any]: ...
    def forward(self, x: _Array, out: _Array | None = None, fct: float | None = None) -> _Array: ...
    def inverse(
        self,
        x: _Array,
        out: _Array | None = None,
        fct: float | None = None,
        *,
        overwrite_x: bool = False,
    ) -> _Array: ...
    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]: ...

def fft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def ifft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def rfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def irfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def hfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def ihfft(
    x: ArrayLike,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def fft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def ifft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def rfft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def irfft2(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = (-2, -1),
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def fftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def ifftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def rfftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def irfftn(
    x: ArrayLike,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def dct(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def idct(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def dst(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def idst(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    n: SupportsIndex | None = None,
    axis: SupportsIndex = -1,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def dctn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def idctn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def dstn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def idstn(
    x: ArrayLike,
    type: Literal[1, 2, 3, 4] = 2,
    s: _Integers | None = None,
    axes: _Integers | None = None,
    norm: _Norm = None,
    *,
    out: _Array | None = None,
    nthreads: SupportsIndex = 0,
    overwrite_x: bool = False,
) -> _Array: ...
def next_fast_len(target: SupportsIndex, real: bool = False) -> int: ...
