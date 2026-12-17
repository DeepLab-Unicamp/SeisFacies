"""HRS-inspired, depth-domain aware seismic attributes for SeisFacies v2.7.

These implementations are transparent reference algorithms and are NOT claimed
to reproduce proprietary HampsonRussell algorithms byte-for-byte.
"""
from __future__ import annotations
import os
import tempfile
import uuid
import numpy as np
from scipy.ndimage import uniform_filter1d


def _allocate(shape, *, tmpdir=None, prefix="attribute"):
    """Bound RAM use: allocate the output on disk, not a full-size RAM array."""
    dest = tmpdir or tempfile.gettempdir()
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, f"v27_{prefix}_{uuid.uuid4().hex}.mmap")
    return np.memmap(path, mode="w+", dtype=np.float32, shape=shape)


def cosine_instantaneous_phase(phase_radians, *, tmpdir=None, chunk_il=8):
    """cos(instantaneous phase), dimensionless in either depth/time domain."""
    phase = np.asarray(phase_radians)
    out = _allocate(phase.shape,tmpdir=tmpdir,prefix="cosphase")
    for s in range(0,phase.shape[0],max(1,int(chunk_il))):
        e=min(s+max(1,int(chunk_il)),phase.shape[0])
        out[s:e] = np.cos(phase[s:e]).astype("float32")
    out.flush()
    return out


def quadrature_trace(envelope, phase_radians, *, tmpdir=None, chunk_il=8):
    """Imaginary part of the analytic seismic trace (Hilbert quadrature)."""
    a=np.asarray(envelope)
    p=np.asarray(phase_radians)
    if a.shape != p.shape: raise ValueError("Envelope and phase shapes differ")
    out=_allocate(a.shape,tmpdir=tmpdir,prefix="quadrature")
    for s in range(0,a.shape[0],max(1,int(chunk_il))):
        e=min(s+max(1,int(chunk_il)),a.shape[0])
        out[s:e] = (a[s:e]*np.sin(p[s:e])).astype("float32")
    out.flush()
    return out


def vertical_trace_derivative(data, vertical_step, *, tmpdir=None, chunk_il=8):
    """First vertical derivative: amp/metre for PSDM; amp/ms for TWT in ms."""
    arr=np.asarray(data)
    dz=float(vertical_step)
    if not np.isfinite(dz) or dz<=0:raise ValueError("vertical_step must be > 0")
    if arr.ndim!=3 or arr.shape[-1]<2:raise ValueError("Expected (IL,XL,N>=2)")
    out=_allocate(arr.shape,tmpdir=tmpdir,prefix="vertical_derivative")
    for s in range(0,arr.shape[0],max(1,int(chunk_il))):
        e=min(s+max(1,int(chunk_il)),arr.shape[0])
        out[s:e]=np.gradient(arr[s:e].astype(np.float32,copy=False),dz,axis=-1).astype("float32")
    out.flush()
    return out


def mean_absolute_amplitude(data, window_samples=15, *, tmpdir=None, chunk_il=8):
    """Vertical window-averaged |amplitude|, local statistical amplitude descriptor."""
    arr=np.asarray(data)
    win=int(window_samples)
    if win<1 or win%2==0:raise ValueError("window_samples must be odd >= 1")
    if arr.ndim != 3:raise ValueError("Expected (IL,XL,N)")
    out=_allocate(arr.shape,tmpdir=tmpdir,prefix="mean_abs")
    for s in range(0,arr.shape[0],max(1,int(chunk_il))):
        e=min(s+max(1,int(chunk_il)),arr.shape[0])
        x=np.abs(arr[s:e].astype(np.float32,copy=False))
        out[s:e]=uniform_filter1d(x,size=win,axis=-1,mode="nearest").astype("float32")
    out.flush()
    return out


def sweetness_time_domain(envelope, instantaneous_frequency_hz, *, frequency_floor_hz=1.0, tmpdir=None, chunk_il=8):
    """Sweetness restricted to valid positive temporal instantaneous frequency.

    Do not use this HRS-style time attribute for PSDM sampled in metres without
    an independently supported depth/time transformation.
    """
    a=np.asarray(envelope); f=np.asarray(instantaneous_frequency_hz)
    if a.shape!=f.shape:raise ValueError("shape mismatch")
    floor=float(frequency_floor_hz)
    if not np.isfinite(floor) or floor <= 0:raise ValueError("positive frequency floor required")
    out=_allocate(a.shape,tmpdir=tmpdir,prefix="sweetness_hz")
    for s in range(0,a.shape[0],max(1,int(chunk_il))):
        e=min(s+max(1,int(chunk_il)),a.shape[0])
        aa=np.asarray(a[s:e],dtype=np.float32)
        ff=np.asarray(f[s:e],dtype=np.float32)
        good=np.isfinite(aa) & np.isfinite(ff) & (ff>=floor)
        block=np.full(aa.shape,np.nan,dtype=np.float32)
        np.divide(aa, np.sqrt(np.maximum(ff,floor)), out=block, where=good)
        block[~good]=np.nan
        out[s:e]=block
    out.flush()
    return out
