"""Input validation — port of gs_validate.c.

Checks run in the same order as the C validators and raise the error
class matching the status code they would have returned.
"""

from __future__ import annotations

import math

import numpy as np

from .basis import bucket_count
from .device import Tensor
from .encoded import ENCODED
from .errors import DeviceMismatchError, InvalidError, NdimError, ShapeError

#: Per-call ndim cap; sizes the per-dim arrays in the shader meta UBOs
#: and the per-dim spec words (TUNING §1.7).
MAX_NDIM = 32

#: Bound on Π order, apply's combos per sample: an int32 in the apply meta
#: UBO (num_combos) and the combo loop's trip count.
_I32_MAX = 2 ** 31 - 1

_F32 = np.dtype(np.float32)
_I32 = np.dtype(np.int32)
_ENC = ENCODED


def _tensor(t, what: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise InvalidError(f'{what}: expected gsvk.Tensor, got {type(t).__name__}')
    if not t._finalizer.alive:
        raise InvalidError(f'{what}: tensor has been freed')
    return t


def _dtype(t: Tensor, dtype, what: str) -> None:
    if t.dtype != dtype:
        if dtype == ENCODED:
            raise InvalidError(f'{what}: dtype {t.dtype}, expected gsvk.ENCODED '
                               '(gsvk.pack_encoded converts interval + frac floats)')
        raise InvalidError(f'{what}: dtype {t.dtype}, expected {dtype}')


def _on(t: Tensor, device, what: str) -> None:
    if t.device is not device:
        raise DeviceMismatchError(f'{what} is on device {t.device.index}, '
                                  f'expected {device.index}')


def _fits(t: Tensor, device, what: str) -> None:
    """Bound buffers must fit maxStorageBufferRange (< 4 GiB), which also
    keeps every uint32 element index and int32 meta field in range."""
    if t.nbytes > device.max_ssbo_bytes:
        raise InvalidError(f'{what}: {t.nbytes} bytes exceeds the device '
                           f'maxStorageBufferRange ({device.max_ssbo_bytes} bytes)')


def _fits_total(tensors, device, what: str) -> None:
    """ndim > 1 concatenates the per-dim tensors into one binding."""
    total = sum(t.nbytes for t in tensors)
    if total > device.max_ssbo_bytes:
        raise InvalidError(f'{what}: {total} bytes concatenated exceeds the device '
                           f'maxStorageBufferRange ({device.max_ssbo_bytes} bytes)')


def validate_axes(axes):
    if not axes:
        raise NdimError('axes: empty')
    if len(axes) > MAX_NDIM:
        raise NdimError(f'axes: {len(axes)} > MAX_NDIM={MAX_NDIM}')
    device = None
    for d, a in enumerate(axes):
        kv = _tensor(a.kv, f'axes[{d}].kv')
        if kv.ndim != 1:
            raise NdimError(f'axes[{d}].kv: ndim {kv.ndim} != 1')
        if kv.shape[0] < 2:
            raise InvalidError(f'axes[{d}].kv: needs >= 2 knots')
        _dtype(kv, _F32, f'axes[{d}].kv')
        device = device or kv.device
        _on(kv, device, f'axes[{d}].kv')
    _fits_total([a.kv for a in axes], device, 'axes[*].kv')
    return device


def validate_tpb(tpb):
    if not tpb:
        raise NdimError('tpb: empty')
    if len(tpb) > MAX_NDIM:
        raise NdimError(f'tpb: {len(tpb)} > MAX_NDIM={MAX_NDIM}')
    device = None
    for d, b in enumerate(tpb):
        c = _tensor(b.coefficients, f'tpb[{d}].coefficients')
        if c.ndim != 3:
            raise NdimError(f'tpb[{d}].coefficients: ndim {c.ndim} != 3')
        if c.shape[0] < 1:
            raise InvalidError(f'tpb[{d}].coefficients: coef_period < 1')
        _dtype(c, _F32, f'tpb[{d}].coefficients')
        if b.table is None:
            raise InvalidError(f'tpb[{d}].table: missing')
        tb = _tensor(b.table, f'tpb[{d}].table')
        if tb.ndim != 2:
            raise NdimError(f'tpb[{d}].table: ndim {tb.ndim} != 2')
        if tb.shape[0] < 1:
            raise InvalidError(f'tpb[{d}].table: period < 1')
        if tb.shape[1] != c.shape[1]:
            raise ShapeError(f'tpb[{d}].table: width {tb.shape[1]} != order {c.shape[1]}')
        _dtype(tb, _I32, f'tpb[{d}].table')
        if tb.device is not c.device:
            raise DeviceMismatchError(f'tpb[{d}]: table and coefficients on different devices')
        device = device or c.device
        _on(c, device, f'tpb[{d}].coefficients')
    _fits_total([b.coefficients for b in tpb], device, 'tpb[*].coefficients')
    _fits_total([b.table for b in tpb], device, 'tpb[*].table')
    combos = math.prod(b.coefficients.shape[1] for b in tpb)
    if combos > _I32_MAX:
        raise InvalidError(f'tpb: Π(order) = {combos} combos per sample > INT32_MAX')
    return device


def _validate_apply_inputs_detailed(tpb, x_encoded, primal, dual):
    device = validate_tpb(tpb)
    for t, what in ((x_encoded, 'x_encoded'), (primal, 'primal'), (dual, 'dual')):
        _tensor(t, what)
    if x_encoded.ndim != 2:
        raise NdimError(f'x_encoded: ndim {x_encoded.ndim} != 2')
    if primal.ndim != len(tpb) + 1:
        raise NdimError(f'primal: ndim {primal.ndim} != n_basis + 1 = {len(tpb) + 1}')
    if dual.ndim != 2:
        raise NdimError(f'dual: ndim {dual.ndim} != 2')
    if x_encoded.shape[0] != dual.shape[0]:
        raise ShapeError(f'x_encoded rows {x_encoded.shape[0]} != dual rows {dual.shape[0]}')
    if x_encoded.shape[1] != len(tpb):
        raise ShapeError(f'x_encoded width {x_encoded.shape[1]} != n_basis {len(tpb)}')
    if primal.shape[len(tpb)] != dual.shape[1]:
        raise ShapeError(f'primal channels {primal.shape[-1]} != dual channels {dual.shape[1]}')
    for t, what, dt in ((x_encoded, 'x_encoded', _ENC), (primal, 'primal', _F32),
                        (dual, 'dual', _F32)):
        _on(t, device, what)
        _dtype(t, dt, what)
        _fits(t, device, what)
    return device


def _validate_encode_inputs_detailed(axes, x_world, x_encoded):
    device = validate_axes(axes)
    _tensor(x_world, 'x_world')
    _tensor(x_encoded, 'x_encoded')
    if x_world.ndim != 2:
        raise NdimError(f'x_world: ndim {x_world.ndim} != 2')
    if x_encoded.ndim != 2:
        raise NdimError(f'x_encoded: ndim {x_encoded.ndim} != 2')
    if x_world.shape != x_encoded.shape:
        raise ShapeError(f'x_world {x_world.shape} != x_encoded {x_encoded.shape}')
    if x_world.shape[1] != len(axes):
        raise ShapeError(f'x_world width {x_world.shape[1]} != n_axes {len(axes)}')
    for t, what, dt in ((x_world, 'x_world', _F32), (x_encoded, 'x_encoded', _ENC)):
        _on(t, device, what)
        _dtype(t, dt, what)
        _fits(t, device, what)
    return device


def _validate_histogram_inputs_detailed(axes, x_encoded, sample_indices, bucket_offsets):
    device = validate_axes(axes)
    for t, what in ((x_encoded, 'x_encoded'), (sample_indices, 'sample_indices'),
                    (bucket_offsets, 'bucket_offsets')):
        _tensor(t, what)
    if x_encoded.ndim != 2:
        raise NdimError(f'x_encoded: ndim {x_encoded.ndim} != 2')
    if sample_indices.ndim != 1:
        raise NdimError(f'sample_indices: ndim {sample_indices.ndim} != 1')
    if bucket_offsets.ndim != 1:
        raise NdimError(f'bucket_offsets: ndim {bucket_offsets.ndim} != 1')
    if x_encoded.shape[1] != len(axes):
        raise ShapeError(f'x_encoded width {x_encoded.shape[1]} != n_axes {len(axes)}')
    # Oversized sample_indices is allowed (buffer reuse across n_samples).
    if sample_indices.shape[0] < x_encoded.shape[0]:
        raise ShapeError(f'sample_indices length {sample_indices.shape[0]} < '
                         f'n_samples {x_encoded.shape[0]}')
    b = bucket_count(axes)
    if b <= 0:
        raise ShapeError('axes: degenerate bucket count')
    if bucket_offsets.shape[0] != b + 1:
        raise ShapeError(f'bucket_offsets length {bucket_offsets.shape[0]} != '
                         f'bucket_count + 1 = {b + 1}')
    _on(x_encoded, device, 'x_encoded')
    _on(sample_indices, device, 'sample_indices')
    _on(bucket_offsets, device, 'bucket_offsets')
    _dtype(x_encoded, _ENC, 'x_encoded')
    _dtype(sample_indices, _I32, 'sample_indices')
    _dtype(bucket_offsets, _I32, 'bucket_offsets')
    for t, what in ((x_encoded, 'x_encoded'), (sample_indices, 'sample_indices'),
                    (bucket_offsets, 'bucket_offsets')):
        _fits(t, device, what)
    return device


def validate_permute_inputs(src, dst, sample_indices):
    """Returns ``(device, lanes)``, ``lanes`` = 4-byte elements per row."""
    for t, what in ((src, 'src'), (dst, 'dst'), (sample_indices, 'sample_indices')):
        _tensor(t, f'permute: {what}')
    device = src.device
    if dst.device is not device or sample_indices.device is not device:
        raise DeviceMismatchError('permute: tensors on different devices')
    if src.ndim < 1:
        raise NdimError('permute: src needs ndim >= 1')
    if dst.shape != src.shape:
        raise ShapeError(f'permute: dst {dst.shape} != src {src.shape}')
    if dst.dtype != src.dtype:
        raise InvalidError(f'permute: dst dtype {dst.dtype} != src dtype {src.dtype}')
    if sample_indices.ndim != 1:
        raise NdimError(f'permute: sample_indices ndim {sample_indices.ndim} != 1')
    if sample_indices.dtype != _I32:
        raise InvalidError(f'permute: sample_indices dtype {sample_indices.dtype}, expected int32')
    if sample_indices.shape[0] < src.shape[0]:
        raise ShapeError(f'permute: sample_indices length {sample_indices.shape[0]} < '
                         f'n_samples {src.shape[0]}')
    if src is dst or src.buffer.value == dst.buffer.value:
        raise InvalidError('permute: src and dst alias')
    if dst is sample_indices or dst.buffer.value == sample_indices.buffer.value:
        raise InvalidError('permute: dst and sample_indices alias')
    if dst.read_only:
        raise InvalidError('permute: dst is read-only (shared: an identity table or a '
                           'gsvk.Space upload)')
    for t, what in ((src, 'src'), (dst, 'dst'), (sample_indices, 'sample_indices')):
        _fits(t, device, f'permute: {what}')
    lanes = src.nbytes // (4 * src.shape[0]) if src.shape[0] else 0
    return device, lanes


# ---------------------------------------------------------------------------
# Fast paths. Each is one conjunctive check over exact-type Tensors that
# accepts a strict subset of what the detailed validator above accepts and
# returns the same device; anything else (a failure, a Tensor subclass, a
# missing attribute) falls through to the detailed validator, which raises
# the precise error in the C validator's order. No message is formatted
# on a passing call.
# ---------------------------------------------------------------------------

_T = Tensor


def _apply_fast(tpb, x, p, du):
    n = len(tpb)
    if not 0 < n <= MAX_NDIM:
        return None
    dev = None
    coef_bytes = table_bytes = 0
    combos = 1
    for b in tpb:
        c, tb = b.coefficients, b.table
        if type(c) is not _T or type(tb) is not _T:
            return None
        if dev is None:
            dev = c.device
        cs, ts = c.shape, tb.shape
        if not (len(cs) == 3 and len(ts) == 2 and cs[0] >= 1 and ts[0] >= 1
                and ts[1] == cs[1] and c.dtype is _F32 and tb.dtype is _I32
                and c.device is dev and tb.device is dev
                and c._finalizer.alive and tb._finalizer.alive):
            return None
        coef_bytes += c.nbytes
        table_bytes += tb.nbytes
        combos *= cs[1]
    if type(x) is not _T or type(p) is not _T or type(du) is not _T:
        return None
    xs, ps, ds = x.shape, p.shape, du.shape
    lim = dev.max_ssbo_bytes
    if (len(xs) == 2 and len(ds) == 2 and len(ps) == n + 1
            and xs[0] == ds[0] and xs[1] == n and ps[n] == ds[1]
            and x.device is dev and p.device is dev and du.device is dev
            and x.dtype is _ENC and p.dtype is _F32 and du.dtype is _F32
            and x._finalizer.alive and p._finalizer.alive and du._finalizer.alive
            and x.nbytes <= lim and p.nbytes <= lim and du.nbytes <= lim
            and coef_bytes <= lim and table_bytes <= lim and combos <= _I32_MAX):
        return dev
    return None


def validate_apply_inputs(tpb, x_encoded, primal, dual):
    try:
        dev = _apply_fast(tpb, x_encoded, primal, dual)
    except Exception:
        dev = None
    if dev is not None:
        return dev
    return _validate_apply_inputs_detailed(tpb, x_encoded, primal, dual)


def _axes_fast(axes):
    n = len(axes)
    if not 0 < n <= MAX_NDIM:
        return None
    dev = None
    kv_bytes = 0
    for a in axes:
        kv = a.kv
        if type(kv) is not _T:
            return None
        if dev is None:
            dev = kv.device
        ks = kv.shape
        if not (len(ks) == 1 and ks[0] >= 2 and kv.dtype is _F32 and kv.device is dev
                and kv._finalizer.alive):
            return None
        kv_bytes += kv.nbytes
    return dev if kv_bytes <= dev.max_ssbo_bytes else None


def validate_encode_inputs(axes, x_world, x_encoded):
    try:
        dev = _axes_fast(axes)
        if dev is not None:
            lim = dev.max_ssbo_bytes
            if (type(x_world) is _T and type(x_encoded) is _T
                    and len(x_world.shape) == 2 and x_world.shape == x_encoded.shape
                    and x_world.shape[1] == len(axes)
                    and x_world.device is dev and x_encoded.device is dev
                    and x_world.dtype is _F32 and x_encoded.dtype is _ENC
                    and x_world._finalizer.alive and x_encoded._finalizer.alive
                    and x_world.nbytes <= lim and x_encoded.nbytes <= lim):
                return dev
    except Exception:
        pass
    return _validate_encode_inputs_detailed(axes, x_world, x_encoded)


def validate_histogram_inputs(axes, x_encoded, sample_indices, bucket_offsets):
    try:
        dev = _axes_fast(axes)
        if dev is not None:
            xe, si, bo = x_encoded, sample_indices, bucket_offsets
            if type(xe) is _T and type(si) is _T and type(bo) is _T:
                xs, ss, bs = xe.shape, si.shape, bo.shape
                lim = dev.max_ssbo_bytes
                if (len(xs) == 2 and len(ss) == 1 and len(bs) == 1
                        and xs[1] == len(axes) and ss[0] >= xs[0]
                        and xe.device is dev and si.device is dev and bo.device is dev
                        and xe.dtype is _ENC and si.dtype is _I32 and bo.dtype is _I32
                        and xe._finalizer.alive and si._finalizer.alive
                        and bo._finalizer.alive
                        and xe.nbytes <= lim and si.nbytes <= lim and bo.nbytes <= lim):
                    b = bucket_count(axes)
                    if b > 0 and bs[0] == b + 1:
                        return dev
    except Exception:
        pass
    return _validate_histogram_inputs_detailed(axes, x_encoded, sample_indices, bucket_offsets)
