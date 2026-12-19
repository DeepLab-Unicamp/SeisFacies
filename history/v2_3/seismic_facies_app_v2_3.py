# seismic_facies_app.py
# --------------------------------------------------------------
# App Streamlit para leitura local de SEG-Y 3D, cálculo de
# atributos sísmicos 3D, visualização por slices e classificação
# de fácies (KMeans / GMM / SOM / AE+KMeans).
# --------------------------------------------------------------

import os, sys, math, json, time, importlib, subprocess, warnings, gc
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import ticker

# SciPy / Sklearn
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter, sobel, uniform_filter, laplace
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# SEG-Y
import segyio

# Petrel ↔ SeisFacies bridge (v2)
from petrel_bridge import (
    read_horizon_ascii, infer_horizon_columns, map_horizon_to_grid,
    sample_volume_on_horizon, make_stratigraphic_mask,
    build_horizon_property_table, export_volume_segy, export_volume_segy_from_template
)
from attribute_cache import get_cache_dir, load_attributes, save_attribute, remove_attribute, clear_cache

# todos os nomes disponíveis em segyio.TraceField (maiúsculos)
ALL_TF_NAMES = sorted([n for n in dir(segyio.TraceField) if n.isupper() and not n.startswith('_')])

def TF(name:str):
    """Resolve o nome do campo para o objeto segyio.TraceField"""
    return getattr(segyio.TraceField, name)

# SOM: usa MiniSom quando instalado; caso contrário, fallback NumPy compatível.
from classification_fallbacks import NumpyMiniSom, SklearnAEKMeans
try:
    from minisom import MiniSom
    HAS_MINISOM = True
    SOM_BACKEND = "MiniSom"
except Exception:
    MiniSom = NumpyMiniSom
    HAS_MINISOM = True
    SOM_BACKEND = "NumPy fallback"

# (opcional) AE
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
HAS_TF = False
try:
    import tensorflow as tf
    from tensorflow import keras
    tf.get_logger().setLevel("ERROR")
    HAS_TF = True
except Exception:
    HAS_TF = False

# ================== UI base ==================
st.set_page_config(page_title="SeisFacies: Atributos e Fácies Sísmicas", layout="wide")
st.header("SeisFacies v2.3: Atributos e Classificação de Fácies Sísmicas")

# ============== util de figuras ==============
def _add_colorbar_same_height(ax, mappable, ticks=None, width=0.02, pad=0.01):
    fig = ax.figure
    bbox = ax.get_position()
    cax = fig.add_axes([bbox.x1 + pad, bbox.y0, width, bbox.height])
    cbar = fig.colorbar(mappable, cax=cax, ticks=ticks)
    return cbar

def _imshow_with_axes(img2d, x_min, x_max, y_min, y_max, title, xlabel, ylabel,
                      cmap='gray', origin='upper', aspect='auto', norm=None,
                      interpolation=None, cbar_ticks=None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    im = ax.imshow(img2d, extent=[x_min, x_max, y_min, y_max], aspect=aspect,
                   cmap=cmap, origin=origin, norm=norm, interpolation=interpolation,
                   vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _add_colorbar_same_height(ax, im, ticks=cbar_ticks)
    st.pyplot(fig, width='stretch')
    plt.close(fig)

# ============== seletor de arquivo ==============
def pick_local_file(initial=None):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        fname = filedialog.askopenfilename(
            title="Selecione um arquivo SEG-Y",
            initialdir=(initial if initial and os.path.isdir(initial) else os.getcwd()),
            filetypes=[("SEG-Y", "*.sgy *.segy"), ("Todos", "*.*")],
        )
        root.destroy()
        return fname or None
    except Exception as e:
        st.warning(f"Não foi possível abrir o seletor de arquivos do sistema ({e}). Informe o caminho manualmente.")
        return None

# ============== helpers SEG-Y ==============
def _dt_to_ms(dt_raw):
    try:
        v = float(dt_raw)
    except Exception:
        return 1.0
    if 0.05 <= v <= 100.0:
        return v
    if 100.0 < v < 1e6:
        return v / 1000.0
    if v >= 1e6:
        return v / 1e6
    return v / 1000.0

# dicionários práticos
TRACE_FIELDS_DEFAULT = {
    "INLINE_3D": segyio.TraceField.INLINE_3D,
    "CROSSLINE_3D": segyio.TraceField.CROSSLINE_3D,
    "CDP_X": segyio.TraceField.CDP_X,
    "CDP_Y": segyio.TraceField.CDP_Y,
}

# todos os campos possíveis do TraceHeader (dinâmico)
ALL_TRACE_FIELDS = {
    name: getattr(segyio.TraceField, name)
    for name in dir(segyio.TraceField)
    if name.isupper() and isinstance(getattr(segyio.TraceField, name), int)
}

def preview_trace_headers(path, field_names, n=10, *legacy):
    """
    Prévia dos headers para os primeiros n traços.

    Aceita dois formatos de chamada:
      1) Novo: preview_trace_headers(path, [inline, xline, x, y], n=10)
      2) Legado: preview_trace_headers(path, inline, xline, x, y, n=10)
    """
    # Normaliza argumentos para obter a lista de 4 nomes
    if isinstance(field_names, (list, tuple)):
        names = list(field_names)
        # se vierem extras via *legacy e o 1º for um int, trata como n
        if legacy and isinstance(legacy[0], (int, float)):
            n = int(legacy[0])
    else:
        # formato legado: field_names é na verdade o inline
        parts = [field_names] + list(legacy)
        if len(parts) < 4:
            raise TypeError("preview_trace_headers: faltam nomes de campos (inline, xline, x, y).")
        names = parts[:4]
        # se houver um 5º argumento numérico, considere como n
        if len(parts) >= 5 and isinstance(parts[4], (int, float)):
            n = int(parts[4])

    out = {}
    # ignora geometria propositalmente (rápido e robusto)
    with segyio.open(path, "r", ignore_geometry=True) as f:
        for nm in names:
            tf = ALL_TRACE_FIELDS.get(nm, None)
            if tf is None:
                out[nm] = []
                continue
            try:
                vals = f.attributes(tf)[:n]
                out[nm] = vals.tolist()
            except Exception:
                out[nm] = []
    return out

def _decode_text_header_for_domain(f):
    try:
        raw = bytes(f.text[0])
        # SEG-Y textual headers may be ASCII or EBCDIC. Try both conservatively.
        txt = raw.decode("ascii", errors="ignore")
        if not txt.strip():
            txt = raw.decode("cp500", errors="ignore")
        return txt.upper()
    except Exception:
        return ""


def _vertical_axis_from_open_segy(f, ns, vertical_domain="auto"):
    """Return a generic vertical axis and metadata without assuming TWT starts at zero.

    For PSDM/depth data, a non-zero DelayRecordingTime/first-sample header is honored when
    segyio exposes a relative axis starting at zero. The user can force depth/time in the UI.
    """
    text_upper = _decode_text_header_for_domain(f)
    requested = str(vertical_domain or "auto").lower()
    if requested not in {"auto", "time", "depth"}:
        requested = "auto"
    if requested == "auto":
        if any(k in text_upper for k in ["PSDM", "DEPTH DOMAIN", "DEPTH", "METRES", "METERS"]):
            effective = "depth"
        elif any(k in text_upper for k in ["PSTM", "TIME DOMAIN", "TWT", "MILLISECONDS", "MSEC"]):
            effective = "time"
        else:
            effective = "unknown"
    else:
        effective = requested

    raw_interval = int(f.bin.get(segyio.BinField.Interval, 0) or 0)
    try:
        delay0 = int(f.header[0][segyio.TraceField.DelayRecordingTime])
    except Exception:
        delay0 = 0

    axis = None
    try:
        a = np.asarray(f.samples, dtype=np.float64).reshape(-1)
        if len(a) >= ns and np.isfinite(a[:ns]).all() and (ns < 2 or np.all(np.diff(a[:ns]) > 0)):
            axis = a[:ns].copy()
    except Exception:
        axis = None

    if axis is None:
        if effective == "time":
            step = float(raw_interval) / 1000.0 if raw_interval else 1.0
        else:
            step = float(raw_interval) if raw_interval else 1.0
        axis = delay0 + np.arange(ns, dtype=np.float64) * step
    elif ns > 1:
        step = float(np.nanmedian(np.diff(axis)))
        # Many PSDM files store depth origin in DelayRecordingTime while segyio exposes
        # samples relative to zero. Preserve the observed spacing but restore that origin.
        if effective == "depth" and delay0 != 0 and abs(axis[0]) < max(abs(step)*0.25, 1e-6):
            # If segyio interpreted a small raw depth increment as microseconds, prefer the
            # raw interval when it is a plausible metric increment.
            if raw_interval and abs(step) < 0.1 and 0 < raw_interval <= 100:
                step = float(raw_interval)
            axis = delay0 + np.arange(ns, dtype=np.float64) * step
    step = float(np.nanmedian(np.diff(axis))) if ns > 1 else float(raw_interval or 1.0)
    unit = "m" if effective == "depth" else ("ms" if effective == "time" else "units")
    label = "Depth (m)" if effective == "depth" else ("TWT (ms)" if effective == "time" else "Vertical coordinate")
    return axis.astype(np.float32), dict(
        vertical_domain=effective, vertical_unit=unit, vertical_label=label,
        raw_interval=raw_interval, delay0=delay0,
        vertical_start=float(axis[0]) if len(axis) else float("nan"),
        vertical_end=float(axis[-1]) if len(axis) else float("nan"),
        vertical_step=step,
        text_header_hint=("PSDM/depth" if effective=="depth" else ("time" if effective=="time" else "unknown")),
    )


def scan_volume_extents(
    path,
    iline_field,
    xline_field,
    on_progress=None,
    approximate=False,
    sample_step=10,
    vertical_domain="auto",
):
    """Scan SEG-Y IL/XL and vertical extents without forcing TWT=0."""
    import time
    t0 = time.time()
    def _tick(pct, msg=""):
        if on_progress is not None:
            try: on_progress(float(pct), msg)
            except Exception: pass
    _tick(0, "Abrindo arquivo para escanear limites...")
    tf_il = ALL_TRACE_FIELDS[iline_field]
    tf_xl = ALL_TRACE_FIELDS[xline_field]
    with segyio.open(path, "r", ignore_geometry=True) as f:
        ns_hdr = int(f.bin.get(segyio.BinField.Samples, 0) or 0)
        try: ns_tr0 = int(getattr(f.trace[0], "size", 0) or len(f.trace[0]) or 0)
        except Exception: ns_tr0 = ns_hdr or 0
        ns = max(ns_hdr, ns_tr0)
        vertical_axis, vmeta = _vertical_axis_from_open_segy(f, ns, vertical_domain=vertical_domain)
        ntr = f.tracecount
        if ntr <= 0: raise ValueError("Arquivo SEG-Y sem traços (?!)")
        _tick(10, f"Lendo cabeçalhos de inline/xline ({ntr} traços)...")
        if approximate and sample_step > 1:
            idx = np.arange(0, ntr, sample_step, dtype=int)
            inlines=[]; xlines=[]
            for k,i in enumerate(idx):
                hdr=f.header[i]
                try:
                    inlines.append(int(hdr[tf_il])); xlines.append(int(hdr[tf_xl]))
                except Exception: continue
                if (k+1)%10000==0:
                    frac=(k+1)/len(idx); elapsed=time.time()-t0
                    eta=elapsed*(1-frac)/frac if frac>0 else 0.0
                    _tick(10+70*frac, f"Amostrando cabeçalhos {k+1}/{len(idx)} — {elapsed:0.0f}s, ETA {eta:0.0f}s")
            inlines=np.asarray(inlines,dtype=np.int64); xlines=np.asarray(xlines,dtype=np.int64)
        else:
            inlines=segyio.tools.collect(f.attributes(tf_il)); xlines=segyio.tools.collect(f.attributes(tf_xl))
        if inlines.size==0 or xlines.size==0: raise ValueError("Não foi possível ler inline/xline dos headers.")
        il_min=int(np.nanmin(inlines)); il_max=int(np.nanmax(inlines))
        xl_min=int(np.nanmin(xlines)); xl_max=int(np.nanmax(xlines))
    _tick(100, f"Extents prontos em {time.time()-t0:0.1f}s.")
    return dict(
        il_min=il_min, il_max=il_max, xl_min=xl_min, xl_max=xl_max,
        t0_ms=float(vertical_axis[0]), tmax_ms=float(vertical_axis[-1]),
        dt_ms=float(vmeta["vertical_step"]),
        vertical_domain=vmeta["vertical_domain"], vertical_unit=vmeta["vertical_unit"],
        vertical_label=vmeta["vertical_label"], raw_interval=vmeta["raw_interval"],
        delay0=vmeta["delay0"], text_header_hint=vmeta["text_header_hint"],
    )


def read_segy_3d_with_headers_progress(
    path,
    iline_field="INLINE_3D",
    xline_field="CROSSLINE_3D",
    xcoord_field="CDP_X",
    ycoord_field="CDP_Y",
    on_progress=None,
    iline_min=None, iline_max=None, xline_min=None, xline_max=None,
    tmin_ms=None, tmax_ms=None,
    vertical_domain="auto",
):
    """Read SEG-Y as (IL, XL, vertical), preserving source trace/sample mapping.

    Historical variable names ``times_ms``/``tmin_ms`` are kept for compatibility, but the
    numeric axis may be depth for PSDM. The returned ``read_meta`` records the domain.
    """
    import time
    t0=time.time()
    def _tick(pct,note=""):
        if on_progress is not None:
            try: on_progress(float(pct),note)
            except Exception: pass
    _tick(0,"Abrindo arquivo…")
    il_off=int(ALL_TRACE_FIELDS[iline_field]); xl_off=int(ALL_TRACE_FIELDS[xline_field])
    fobj=None
    try:
        fobj=segyio.open(path,mode="r",ignore_geometry=False,iline=il_off,xline=xl_off)
    except Exception:
        fobj=None
    if fobj is None: fobj=segyio.open(path,mode="r",ignore_geometry=True)
    with fobj as f:
        try: f.mmap()
        except Exception: pass
        inlines_all=np.asarray(f.attributes(ALL_TRACE_FIELDS[iline_field])[:])
        xlines_all=np.asarray(f.attributes(ALL_TRACE_FIELDS[xline_field])[:])
        inl_vals_all=np.unique(inlines_all); xln_vals_all=np.unique(xlines_all)
        _tick(3,"Lendo metadados verticais e geometria…")
        ns_hdr=int(f.bin.get(segyio.BinField.Samples,0) or 0)
        try: ns_tr0=int(getattr(f.trace[0],"size",0) or len(f.trace[0]) or 0)
        except Exception: ns_tr0=ns_hdr or 0
        ns=max(ns_hdr,ns_tr0)
        vertical_full,vmeta=_vertical_axis_from_open_segy(f,ns,vertical_domain=vertical_domain)

        if iline_min is None and iline_max is None: inl_vals=inl_vals_all
        else:
            m=np.ones_like(inl_vals_all,dtype=bool)
            if iline_min is not None: m &= inl_vals_all>=iline_min
            if iline_max is not None: m &= inl_vals_all<=iline_max
            inl_vals=inl_vals_all[m]
        if xline_min is None and xline_max is None: xln_vals=xln_vals_all
        else:
            m=np.ones_like(xln_vals_all,dtype=bool)
            if xline_min is not None: m &= xln_vals_all>=xline_min
            if xline_max is not None: m &= xln_vals_all<=xline_max
            xln_vals=xln_vals_all[m]
        if inl_vals.size==0 or xln_vals.size==0: raise ValueError("Recorte de inline/xline resultou em volume vazio.")

        s0=0; s1=ns-1
        if tmin_ms is not None: s0=int(np.clip(np.searchsorted(vertical_full,float(tmin_ms),side="left"),0,ns-1))
        if tmax_ms is not None: s1=int(np.clip(np.searchsorted(vertical_full,float(tmax_ms),side="right")-1,0,ns-1))
        if s1<s0: raise ValueError("Intervalo vertical inválido (mínimo > máximo).")
        vertical_axis=vertical_full[s0:s1+1]
        ns_sub=len(vertical_axis); ni=len(inl_vals); nx=len(xln_vals)
        cube=np.full((ni,nx,ns_sub),np.nan,dtype=np.float32)
        trace_index_grid=np.full((ni,nx),-1,dtype=np.int64)
        xgrid=np.full((ni,nx),np.nan,dtype=np.float64)
        ygrid=np.full((ni,nx),np.nan,dtype=np.float64)
        il_index={int(v):i for i,v in enumerate(inl_vals)}; xl_index={int(v):j for j,v in enumerate(xln_vals)}
        try: x_all=np.asarray(f.attributes(ALL_TRACE_FIELDS[xcoord_field])[:],dtype=float)
        except Exception: x_all=None
        try: y_all=np.asarray(f.attributes(ALL_TRACE_FIELDS[ycoord_field])[:],dtype=float)
        except Exception: y_all=None
        # Build exact map back to original trace indices. This is later used for template-preserving export.
        for tid,(il,xl) in enumerate(zip(inlines_all,xlines_all)):
            i=il_index.get(int(il)); j=xl_index.get(int(xl))
            if i is None or j is None: continue
            trace_index_grid[i,j]=tid
            if x_all is not None and tid<len(x_all): xgrid[i,j]=x_all[tid]
            if y_all is not None and tid<len(y_all): ygrid[i,j]=y_all[tid]
        _tick(5,f"Lendo traços… (0/{ni})")
        # Trace-by-trace is deliberate: it is robust for custom headers and subvolumes.
        for i,il in enumerate(inl_vals):
            tids=np.where(inlines_all==il)[0]
            for tid in tids:
                j=xl_index.get(int(xlines_all[tid]))
                if j is None: continue
                cube[i,j,:]=np.asarray(f.trace[tid][s0:s1+1],dtype=np.float32)
            done=(i+1)/max(1,ni); elapsed=time.time()-t0
            eta=elapsed*(1-done)/done if done>0 else 0.0
            _tick(5+95*done,f"Inline {int(il)} ({i+1}/{ni}) — {elapsed:0.0f}s, ETA {eta:0.0f}s")
        read_meta=dict(vmeta)
        read_meta.update(dict(
            sample_start_idx=int(s0), sample_end_idx=int(s1), source_ns=int(ns),
            source_trace_count=int(f.tracecount), iline_field=str(iline_field), xline_field=str(xline_field),
            xcoord_field=str(xcoord_field), ycoord_field=str(ycoord_field),
            source_segy_path=os.path.abspath(path),
        ))
    return cube,inl_vals,xln_vals,vertical_axis,xgrid,ygrid,trace_index_grid,read_meta


# ============== atributos 3D ==============
def attribute_instantaneous_amplitude_phase_freq(
    data: np.ndarray,
    dt_ms: float,
    axis_time: int = 2,
    chunk_il: int = 32,            # nº de inlines por bloco (ajuste se quiser)
    use_memmap: bool = True,       # grava em disco se o volume for muito grande
    tmpdir: str | None = None,     # pasta temporária (None = padrão do SO)
):
    """
    Calcula amplitude instantânea, fase instantânea e frequência instantânea
    em blocos para economizar RAM. Não materializa o sinal analítico 3D todo.

    Retorna (ia, iph, ifreq) como np.ndarray (ou memmap) em float32.
    """
    from scipy.signal import hilbert

    assert data.ndim == 3, "Esperava cubo 3D (inlines, xlines, tempos)"
    # Reordena eixos para [IL, XL, T] internamente se necessário
    if axis_time != 2:
        data = np.moveaxis(data, axis_time, 2)

    n_il, n_xl, n_t = data.shape
    dt_s = float(dt_ms) / 1000.0

    # Estima picos de RAM: 1 bloco analítico (complex64) + 3 saídas float32
    bytes_per_voxel_cpx = np.dtype(np.complex64).itemsize
    bytes_per_voxel_f32 = np.dtype(np.float32).itemsize

    def _alloc_out(shape, name):
        if use_memmap:
            import tempfile, os
            d = tmpdir or tempfile.gettempdir()
            path = os.path.join(d, f"{name}_{shape[0]}x{shape[1]}x{shape[2]}_{os.getpid()}.mmap")
            mm = np.memmap(path, mode="w+", dtype=np.float32, shape=shape)
            return mm
        else:
            return np.empty(shape, dtype=np.float32)

    ia_out   = _alloc_out((n_il, n_xl, n_t), "ia")
    iph_out  = _alloc_out((n_il, n_xl, n_t), "iph")
    ifreq_out= _alloc_out((n_il, n_xl, n_t), "ifreq")

    # Loop em blocos de inline
    for i0 in range(0, n_il, chunk_il):
        i1 = min(n_il, i0 + chunk_il)
        slab = data[i0:i1, :, :]                               # view: (B, XL, T)
        # Hilbert só no bloco — aloca ~B*XL*T complex64 (cabe fácil)
        analytic = hilbert(slab, axis=2)                       # complex64
        # Amplitude instantânea
        ia_chunk = np.abs(analytic, dtype=np.float32)
        # Fase instantânea (em rad)
        iph_chunk = np.angle(analytic).astype(np.float32)
        # Freq. instantânea (Hz): d(phi)/dt / (2π)
        # - unwrap por T, depois derivada 1ª ordem
        unph = np.unwrap(iph_chunk, axis=2)
        dphi = np.diff(unph, axis=2)                           # (B, XL, T-1)
        ifreq_chunk = np.empty_like(iph_chunk, dtype=np.float32)
        ifreq_chunk[..., :-1] = (dphi / dt_s) / (2.0 * np.pi)
        ifreq_chunk[..., -1]  = ifreq_chunk[..., -2]           # repete último valor

        # Copia para as saídas
        ia_out[i0:i1, :, :]    = ia_chunk
        iph_out[i0:i1, :, :]   = iph_chunk
        ifreq_out[i0:i1, :, :] = ifreq_chunk

        # libera temporários do bloco
        del analytic, ia_chunk, iph_chunk, unph, dphi, ifreq_chunk

    # Se reordenamos, devolve no eixo original do tempo
    if axis_time != 2:
        ia_out    = np.moveaxis(ia_out,    2, axis_time)
        iph_out   = np.moveaxis(iph_out,   2, axis_time)
        ifreq_out = np.moveaxis(ifreq_out, 2, axis_time)

    return ia_out, iph_out, ifreq_out


import numpy as np
from scipy.ndimage import gaussian_filter, laplace, uniform_filter

# --- Constants ---
# Adjust this chunk size based on your system's RAM.
# Smaller (e.g., 16, 32) uses less RAM but may be slower.
# Larger (e.g., 128) is faster but uses more RAM.
CHUNK_SIZE_INLINES = 64

# --- Helper Functions (No Padding Needed) ---

def attribute_sweetness(amp, freq):
    """
    Computes sweetness. This is an element-wise operation
    and assumes amp and freq are already in memory.
    """
    print(f"Processing Sweetness in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = amp.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Sweetness.")
        return None
        
    eps = 1e-6
    
    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        # Read chunks from input arrays
        amp_chunk = amp[start:end, :, :]
        freq_chunk = freq[start:end, :, :]
        
        # Calculate on chunk and write to output
        out[start:end, :, :] = (amp_chunk / np.sqrt(np.abs(freq_chunk) + eps))
        
    return out

def attribute_rms_amplitude(data, win=16):
    """
    Computes RMS amplitude. The filter is 1x1xWin, so it never
    crosses inline chunk boundaries. No padding needed.
    """
    print(f"Processing RMS Amplitude in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for RMS Amplitude.")
        return None

    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        data_chunk = data[start:end, :, :]
        
        # Calculate on chunk
        sq = data_chunk**2
        num = uniform_filter(sq, size=(1, 1, win), mode='nearest') * win
        result_chunk = np.sqrt(np.maximum(num / win, 0.0))
        
        # Write to output
        out[start:end, :, :] = result_chunk
        
    return out

def attribute_log_ai_centered(data, k=0.3, dt_ms=4.0):
    """
    Computes Log AI. Operations are on axis=2, so they do not
    cross inline chunk boundaries. No padding needed.
    """
    print(f"Processing Log AI Centered in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Log AI.")
        return None
        
    dt = float(dt_ms) / 1000.0
    k_dt = float(k) * dt

    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        data_chunk = data[start:end, :, :]
        
        # Calculate on chunk
        log_ai = np.cumsum(data_chunk.astype(np.float32), axis=2) * k_dt
        mu = np.nanmean(log_ai, axis=2, keepdims=True)
        result_chunk = (log_ai - mu)
        
        # Write to output
        out[start:end, :, :] = result_chunk
        
    return out

# --- Filter Functions (Padding Needed) ---

def attribute_semblance(data, twin=12, win_il=3, win_xl=3):
    """
    Computes Semblance. Needs padding in dim 0 for the spatial filter.
    """
    print(f"Processing Semblance in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Semblance.")
        return None
        
    eps = 1e-8
    Nsp = max(1, int(win_il)) * max(1, int(win_xl))
    
    # Padding is needed for the spatial filter (win_il)
    pad_il = (int(win_il) - 1) // 2

    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        # Read window with padding
        read_start = max(0, start - pad_il)
        read_end = min(shape[0], end + pad_il + 1) # Read enough for full window
        
        data_chunk = data[read_start:read_end, :, :]

        # --- Run calculation on the padded chunk ---
        S1_t = uniform_filter(data_chunk, size=(1, 1, twin), mode='nearest') * twin
        S2_t = uniform_filter((data_chunk ** 2), size=(1, 1, twin), mode='nearest') * twin
        
        S1_sp = uniform_filter(S1_t, size=(win_il, win_xl, 1), mode='nearest') * Nsp
        S2_sp = uniform_filter(S2_t, size=(win_il, win_xl, 1), mode='nearest') * Nsp
        
        S_chunk = np.clip((S1_sp ** 2) / (Nsp * S2_sp + eps), 0.0, 1.0)
        # --- End calculation ---
        
        # Crop the padding
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        valid_S = S_chunk[crop_start:crop_end, :, :]
        
        out[start:end, :, :] = valid_S
            
    return out

def attribute_local_flatness(data, sigma=1.0):
    """
    Computes local flatness in chunks. Calculates gradients internally.
    """
    print(f"Processing Local Flatness in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        flatness_out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Local Flatness.")
        return None
        
    # Padding for gaussian filter
    pad = int(np.ceil(4 * sigma))
    eps = 1e-6

    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        # Read window with padding
        read_start = max(0, start - pad)
        read_end = min(shape[0], end + pad + 1)
        
        data_chunk = data[read_start:read_end, :, :].astype(np.float32, copy=False)
        
        # 1. Calculate gradients *only* on the chunk
        g_il = gaussian_filter(data_chunk, sigma=sigma, order=(1,0,0), mode='nearest')
        g_xl = gaussian_filter(data_chunk, sigma=sigma, order=(0,1,0), mode='nearest')
        g_t  = gaussian_filter(data_chunk, sigma=sigma, order=(0,0,1), mode='nearest')
        
        # 2. Calculate magnitude and flatness *only* on the chunk
        mag = np.sqrt(g_il**2 + g_xl**2 + g_t**2)
        flatness_chunk = (np.abs(g_t) / (mag + eps))
        
        # 3. Crop the padding
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        valid_flatness = flatness_chunk[crop_start:crop_end, :, :]
        
        # 4. Write the valid chunk into the full-sized output array
        flatness_out[start:end, :, :] = valid_flatness
        
    return flatness_out

def attribute_slopes(data, sigma=1.0):
    """
    Computes local slopes. Replaces attribute_slopes_from_gradients.
    Calculates gradients internally.
    """
    print(f"Processing Slopes in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        p_il_out = np.empty(shape, dtype=np.float32)
        p_xl_out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate output arrays for Slopes.")
        return None
        
    eps = 1e-6
    pad = int(np.ceil(4 * sigma))

    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        read_start = max(0, start - pad)
        read_end = min(shape[0], end + pad + 1)
        
        data_chunk = data[read_start:read_end, :, :].astype(np.float32, copy=False)
        
        # Calc gradients *on the chunk*
        g_il_chunk = gaussian_filter(data_chunk, sigma=sigma, order=(1,0,0), mode='nearest')
        g_xl_chunk = gaussian_filter(data_chunk, sigma=sigma, order=(0,1,0), mode='nearest')
        g_t_chunk  = gaussian_filter(data_chunk, sigma=sigma, order=(0,0,1), mode='nearest')
        
        # Calc slopes *on the chunk*
        denom = (np.sign(g_t_chunk) * (np.abs(g_t_chunk) + eps))
        
        p_il_chunk = -g_il_chunk / denom
        p_xl_chunk = -g_xl_chunk / denom
        
        # Crop
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        p_il_out[start:end, :, :] = p_il_chunk[crop_start:crop_end, :, :]
        p_xl_out[start:end, :, :] = p_xl_chunk[crop_start:crop_end, :, :]
        
    return p_il_out, p_xl_out

def attribute_laplacian(data, sigma=1.0):
    """
    Computes Laplacian in chunks.
    Needs padding for gaussian smooth + laplace stencil.
    """
    print(f"Processing Laplacian in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Laplacian.")
        return None
        
    s = float(sigma) if sigma else 0.0
    
    pad_sigma = int(np.ceil(4 * s)) if s > 0 else 0
    pad_laplace = 1 # Laplace is a 3x3 stencil, needs 1 neighbor
    pad = pad_sigma + pad_laplace
    
    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        read_start = max(0, start - pad)
        read_end = min(shape[0], end + pad + 1)
        
        data_chunk = data[read_start:read_end, :, :]
        
        # Process chunk
        if s > 0:
            data_s_chunk = gaussian_filter(data_chunk, sigma=s, mode='nearest')
        else:
            data_s_chunk = data_chunk
        
        # The laplace filter is applied *after* gaussian,
        # so it operates on the 'data_s_chunk'
        out_chunk = laplace(data_s_chunk, mode='nearest')
        
        # Crop
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        out[start:end, :, :] = out_chunk[crop_start:crop_end, :, :]
        
    return out

def attribute_curvedness_frobenius(data, sigma=1.0):
    """
    Computes Frobenius curvedness in chunks.
    Needs padding for 2nd order gaussian derivatives.
    """
    print(f"Processing Curvedness in {CHUNK_SIZE_INLINES}-inline chunks...")
    shape = data.shape
    try:
        out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate *one* output array for Curvedness.")
        return None
        
    s = float(sigma) if sigma else 0.0
    
    # Padding for gaussian filter (4*sigma) is sufficient
    # even for 2nd order derivatives.
    pad = int(np.ceil(4 * s)) if s > 0 else 0
    
    for i in range(0, shape[0], CHUNK_SIZE_INLINES):
        start = i
        end = min(i + CHUNK_SIZE_INLINES, shape[0])
        
        read_start = max(0, start - pad)
        read_end = min(shape[0], end + pad + 1)
        
        data_chunk = data[read_start:read_end, :, :].astype(np.float32, copy=False)
        
        # Calc derivs on chunk
        dxx = gaussian_filter(data_chunk, sigma=s, order=(2,0,0), mode='nearest')
        dyy = gaussian_filter(data_chunk, sigma=s, order=(0,2,0), mode='nearest')
        dzz = gaussian_filter(data_chunk, sigma=s, order=(0,0,2), mode='nearest')
        dxy = gaussian_filter(data_chunk, sigma=s, order=(1,1,0), mode='nearest')
        dxz = gaussian_filter(data_chunk, sigma=s, order=(1,0,1), mode='nearest')
        dyz = gaussian_filter(data_chunk, sigma=s, order=(0,1,1), mode='nearest')

        H2 = dxx**2 + dyy**2 + dzz**2 + 2*(dxy**2 + dxz**2 + dyz**2)
        curv_chunk = np.sqrt(np.maximum(H2, 0.0))
        
        # Crop
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        out[start:end, :, :] = curv_chunk[crop_start:crop_end, :, :]
        
    return out

def attribute_principal_dip_component(data, sigma=1.0, tensor_window=5):
    """
    Computes Dip/Azimuth in chunks. This is the most complex function.
    It calculates gradients and tensor smoothing internally.
    """
    print(f"Processing Principal Dip in {CHUNK_SIZE_INLINES // 2}-inline chunks...")
    shape = data.shape
    try:
        az_out = np.empty(shape, dtype=np.float32)
        dip_out = np.empty(shape, dtype=np.float32)
    except np.core._exceptions._ArrayMemoryError:
        print(f"ERROR: Unable to allocate output arrays for Principal Dip.")
        return None
            
    tw = max(1, int(tensor_window))
    
    # Padding for gradients (gaussian)
    pad_sigma = int(np.ceil(4 * sigma))
    # Padding for tensor smoothing (uniform)
    pad_tensor = (tw - 1) // 2
    
    # Total padding is for both sequential filters
    pad = pad_sigma + pad_tensor
    
    # Use smaller chunks for this heavy operation
    CHUNK_SIZE = max(4, CHUNK_SIZE_INLINES // 2)

    for i in range(0, shape[0], CHUNK_SIZE):
        start = i
        end = min(i + CHUNK_SIZE, shape[0])
        
        # Read window with combined padding
        read_start = max(0, start - pad)
        read_end = min(shape[0], end + pad + 1)
        
        data_chunk = data[read_start:read_end, :, :].astype(np.float32, copy=False)

        # --- Start processing on PADDED chunk ---
        gx = gaussian_filter(data_chunk, sigma=sigma, order=(1,0,0), mode='nearest')
        gy = gaussian_filter(data_chunk, sigma=sigma, order=(0,1,0), mode='nearest')
        gz = gaussian_filter(data_chunk, sigma=sigma, order=(0,0,1), mode='nearest')
        
        Jxx = gx*gx; Jyy = gy*gy; Jzz = gz*gz
        Jxy = gx*gy; Jxz = gx*gz; Jyz = gy*gz
        
        filt = (tw, tw, tw)
        Jxx = uniform_filter(Jxx, size=filt, mode='nearest')
        Jyy = uniform_filter(Jyy, size=filt, mode='nearest')
        Jzz = uniform_filter(Jzz, size=filt, mode='nearest')
        Jxy = uniform_filter(Jxy, size=filt, mode='nearest')
        Jxz = uniform_filter(Jxz, size=filt, mode='nearest')
        Jyz = uniform_filter(Jyz, size=filt, mode='nearest')
        
        # Build M *for the chunk*
        chunk_shape = Jxx.shape
        # This is the trick: We don't build M (N, 3, 3) in one go.
        # We flatten Jxx...Jyz, run eigh, then reshape.
        
        # Reshape for linalg.eigh
        # (This is still a bottleneck, but runs on the chunk, not the whole file)
        try:
            M_chunk = np.zeros(chunk_shape + (3,3), dtype=np.float32)
            M_chunk[...,0,0]=Jxx; M_chunk[...,1,1]=Jyy; M_chunk[...,2,2]=Jzz
            M_chunk[...,0,1]=M_chunk[...,1,0]=Jxy
            M_chunk[...,0,2]=M_chunk[...,2,0]=Jxz
            M_chunk[...,1,2]=M_chunk[...,2,1]=Jyz

            flat_chunk = M_chunk.reshape((-1,3,3))
            
            # Run eigh on the flattened chunk
            w, v = np.linalg.eigh(flat_chunk)
            
            idx = np.argmax(w, axis=1)
            vdom = np.take_along_axis(v, idx[:,None,None], axis=1)[:,0,:]
            
            vx = vdom[:,0]; vy = vdom[:,1]; vz = vdom[:,2]
            az_chunk_flat = (np.degrees(np.arctan2(vy, vx)) + 360.0) % 360.0
            dip_chunk_flat = np.degrees(np.arccos(np.clip(np.abs(vz), 0.0, 1.0)))

            az_chunk = az_chunk_flat.reshape(chunk_shape)
            dip_chunk = dip_chunk_flat.reshape(chunk_shape)

        except Exception as e:
            print(f"Warning: Eigh failed on chunk {i}. Filling with 0. Error: {e}")
            # On failure, create 0 arrays of the right shape
            az_chunk = np.zeros(chunk_shape, dtype=np.float32)
            dip_chunk = np.zeros(chunk_shape, dtype=np.float32)
        
        # --- End processing ---
        
        # Crop the padding
        crop_start = start - read_start
        crop_end = crop_start + (end - start)
        
        valid_az = az_chunk[crop_start:crop_end, :, :]
        valid_dip = dip_chunk[crop_start:crop_end, :, :]
        
        # Write to output arrays
        az_out[start:end, :, :] = valid_az
        dip_out[start:end, :, :] = valid_dip
            
    return az_out, dip_out

# ============== colormaps ==============
CONTINUOUS_CMAPS = [
    'gray','viridis','plasma','magma','cividis','turbo','inferno','Greys',
    'seismic','seismic_r','coolwarm','Spectral','terrain','gist_earth'
]
QUAL_CMAPS = ['tab10','tab20','tab20b','tab20c','Set3','Accent']
CYCLIC_CMAPS = ['twilight','twilight_shifted','hsv']
ALL_CMAPS = CONTINUOUS_CMAPS + QUAL_CMAPS + CYCLIC_CMAPS

# ============================
# 1) Carregar SEG-Y 3D (LOCAL, sem upload) — botão do sistema
# ============================
import os
import streamlit as st

st.sidebar.header("1) Carregar SEG-Y 3D")
st.sidebar.caption("Leitura local (sem upload).")

# --- Campo opcional para colar caminho manual ---
local_path_input = st.sidebar.text_input(
    "📄 Caminho local (opcional)",
    value=st.session_state.get("LOCAL_SEGY_PATH", ""),
    key="LOCAL_SEGY_PATH_INPUT"
)

# --- Botões: Procurar no computador / Limpar ---
pick_col, clear_col = st.sidebar.columns([4, 1])
with pick_col:
    pick_clicked = st.sidebar.button("📁 Procurar arquivo SEG-Y")
with clear_col:
    clear_sel = st.sidebar.button("🧹")

# --- Função: seletor do sistema SEMPRE NO TOPO ---
def pick_local_file(initial=None):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        # sempre na frente (evita janela atrás do VS Code/navegador)
        try:
            root.attributes("-topmost", True); root.lift(); root.focus_force()
        except Exception:
            pass
        p = filedialog.askopenfilename(
            title="Selecione o arquivo SEG-Y",
            initialdir=(initial if initial and os.path.isdir(initial) else os.getcwd()),
            filetypes=[("SEG-Y", "*.sgy *.segy"), ("Todos", "*.*")]
        )
        try: root.attributes("-topmost", False)
        except Exception: pass
        root.destroy()
        return p or None
    except Exception as e:
        st.sidebar.error(f"Seletor nativo indisponível: {e}")
        return None

# --- Limpar seleção ---
if clear_sel:
    for k in ["segy_path_tmp","segy_path","segy_name","HDR_PATH","LOCAL_SEGY_PATH","HORIZONS","CLS_MASK_3D","CLS_MASK_SIG","attrs","ATTR_VERSIONS","ATTR_CACHE_LOADED_FOR"]:
        st.session_state.pop(k, None)
    st.sidebar.success("Seleção limpa.")

# --- Clique no botão: abre seletor, salva caminho e dispara PRÉVIA ---
if pick_clicked:
    initial_dir = os.path.dirname(local_path_input) if local_path_input else None
    chosen = pick_local_file(initial=initial_dir)
    if chosen and os.path.isfile(chosen):
        st.session_state["segy_path"] = chosen
        st.session_state["segy_name"] = os.path.basename(chosen)
        st.session_state["HDR_PATH"] = chosen            # dispara FASE 1 (prévia)
        st.session_state["LOCAL_SEGY_PATH"] = chosen
        st.sidebar.success(f"Selecionado: {st.session_state['segy_name']}")
        st.rerun()
    else:
        st.sidebar.info("Nenhum arquivo selecionado.")

# --- Confirmar se veio via campo manual ---
if not st.session_state.get("segy_path") and local_path_input.strip():
    p = local_path_input.strip().strip('"')
    if os.path.isfile(p):
        st.session_state["segy_path"] = p
        st.session_state["segy_name"] = os.path.basename(p)
        st.session_state["HDR_PATH"] = p
        st.session_state["LOCAL_SEGY_PATH"] = p

# --- Mostra arquivo ativo ou instrução ---
if st.session_state.get("segy_path"):
    st.sidebar.caption(f"Atual: **{st.session_state.get('segy_name', st.session_state['segy_path'])}**")
else:
    st.sidebar.info("Clique em **📁 Procurar arquivo** ou cole o caminho completo do arquivo.")
    st.stop()


# === FASE 1: PRÉVIA DE CABEÇALHOS (sem ler o volume) ===

# ---------- (1) Mapa de TODOS os campos disponíveis, gerado dinamicamente ----------
def _build_all_trace_fields():
    """Gera dict nome->TraceField para TODOS os campos conhecidos do segyio."""
    d = {}
    # pega do enum do segyio
    for k, v in segyio.TraceField.__dict__.items():
        if k.startswith("_"):
            continue
        # aceita apenas inteiros (IDs de campo)
        if isinstance(v, int):
            d[k] = v
    # aliases úteis (nomes usuais)
    # OBS: se já existirem, não substitui.
    aliases = {
        "INLINE_3D": getattr(segyio.TraceField, "INLINE_3D", None),
        "CROSSLINE_3D": getattr(segyio.TraceField, "CROSSLINE_3D", None),
        "CDP_X": getattr(segyio.TraceField, "CDP_X", None),
        "CDP_Y": getattr(segyio.TraceField, "CDP_Y", None),
        "SourceX": getattr(segyio.TraceField, "SourceX", None),
        "SourceY": getattr(segyio.TraceField, "SourceY", None),
        "GroupX": getattr(segyio.TraceField, "GroupX", None),
        "GroupY": getattr(segyio.TraceField, "GroupY", None),
        "TRACE_SEQUENCE_FILE": getattr(segyio.TraceField, "TRACE_SEQUENCE_FILE", None),
        "TRACE_SEQUENCE_LINE": getattr(segyio.TraceField, "TRACE_SEQUENCE_LINE", None),
        "CDP": getattr(segyio.TraceField, "CDP", None),
        "FFID": getattr(segyio.TraceField, "FieldRecord", None) or getattr(segyio.TraceField, "FFID", None),
        "ShotPoint": getattr(segyio.TraceField, "ShotPoint", None),
    }
    for k, v in aliases.items():
        if v is not None and k not in d:
            d[k] = v
    return d

ALL_TRACE_FIELDS = _build_all_trace_fields()

def preview_headers_df(path, fields, n=10):
    """
    Pré-visualiza SOMENTE os primeiros `n` traços, sem varrer o volume todo.

    Em vez de usar f.attributes(...) (que lê todos os traços),
    lemos o header traço a traço para os primeiros n índices.
    """
    cols = {nm: [] for nm in fields}

    with segyio.open(path, "r", ignore_geometry=True) as f:
        nt = min(n, f.tracecount)

        for i in range(nt):
            hdr = f.header[i]
            for nm in fields:
                tf = ALL_TRACE_FIELDS.get(nm, None)
                if tf is None:
                    cols[nm].append(None)
                else:
                    try:
                        cols[nm].append(int(hdr[tf]))
                    except Exception:
                        cols[nm].append(None)

        # se nt < n, completa com None só para manter 10 linhas
        for nm in fields:
            while len(cols[nm]) < n:
                cols[nm].append(None)

    return pd.DataFrame(cols)

# ---------- (2) Seletores de 4 campos obrigatórios ----------
# opções ordenadas; os mais prováveis primeiro:
preferred_order = [
    "INLINE_3D", "CROSSLINE_3D",
    "CDP_X", "CDP_Y",
    "SourceX", "SourceY", "GroupX", "GroupY",
    "TRACE_SEQUENCE_FILE", "TRACE_SEQUENCE_LINE",
]
opts_all = list(ALL_TRACE_FIELDS.keys())
# coloca preferidos no topo, sem duplicar
opts_sorted = [k for k in preferred_order if k in ALL_TRACE_FIELDS] + \
              sorted([k for k in opts_all if k not in preferred_order])

# valores default inteligentes
def _default_present(*names):
    for nm in names:
        if nm in ALL_TRACE_FIELDS:
            return nm
    return opts_sorted[0]

c1, c2 = st.columns(2)
with c1:
    sel_inline = st.selectbox("Campo Inline", options=opts_sorted,
                              index=opts_sorted.index(_default_present("INLINE_3D", "TRACE_SEQUENCE_FILE")))
with c2:
    sel_xline = st.selectbox("Campo Xline", options=opts_sorted,
                             index=opts_sorted.index(_default_present("CROSSLINE_3D", "TRACE_SEQUENCE_FILE")))

c3, c4 = st.columns(2)
with c3:
    sel_x = st.selectbox("Campo X coord", options=opts_sorted,
                         index=opts_sorted.index(_default_present("CDP_X", "GroupX", "SourceX")))
with c4:
    sel_y = st.selectbox("Campo Y coord", options=opts_sorted,
                         index=opts_sorted.index(_default_present("CDP_Y", "GroupY", "SourceY")))

# (opcional) campos extras para inspecionar na prévia
extras = st.multiselect(
    "Campos adicionais para visualizar (opcional)",
    options=[k for k in opts_sorted if k not in {sel_inline, sel_xline, sel_x, sel_y}],
    default=[]
)

# ---------- (3) Prévia (4 colunas obrigatórias + extras) ----------
hdr_path = st.session_state.get("HDR_PATH", None)
if not hdr_path or not os.path.isfile(hdr_path):
    st.info("Selecione um arquivo SEG-Y na barra lateral para pré-visualizar os cabeçalhos.")
    st.stop()

try:
    cols_to_show = [sel_inline, sel_xline, sel_x, sel_y] + list(extras)
    df_prev = preview_headers_df(hdr_path, cols_to_show, n=10)
    st.dataframe(df_prev, width='stretch')
except Exception as e:
    st.error(f"Erro ao pré-visualizar cabeçalhos: {e}")
    st.stop()

# ---------- (3b) Extents globais + opção de recorte ----------

st.subheader("Limites globais do volume e recorte (opcional)")

_vdom_label = st.selectbox(
    "Domínio vertical do SEG-Y",
    ["Auto (ler header)", "Profundidade / PSDM", "Tempo / TWT"],
    index=0,
    help="Para o cubo SEAP PSDM, selecione Profundidade/PSDM se a detecção automática não reconhecer o header."
)
_vertical_domain_request = {
    "Auto (ler header)":"auto",
    "Profundidade / PSDM":"depth",
    "Tempo / TWT":"time",
}[_vdom_label]
st.session_state["VERTICAL_DOMAIN_REQUEST"] = _vertical_domain_request

st.session_state.setdefault("EXTENTS_CACHE", None)
st.session_state.setdefault("EXTENTS_FIELDS", None)
st.session_state.setdefault("CROP_ACTIVE", False)

cached_fields  = st.session_state["EXTENTS_FIELDS"]
current_fields = (sel_inline, sel_xline)

# se trocar Inline/Xline, invalida cache
if cached_fields is not None and cached_fields != current_fields:
    st.session_state["EXTENTS_CACHE"] = None
    st.session_state["EXTENTS_FIELDS"] = None

scan_clicked = st.button("📏 Escanear limites do volume (inline/xline/vertical)")

if scan_clicked:
    import time, inspect

    prog = st.progress(0, text="Preparando varredura dos cabeçalhos...")

    def _on_scan_progress(pct: float, note: str = ""):
        pct_i = int(max(0, min(100, round(float(pct)))))
        prog.progress(pct_i, text=note or f"Escaneando... {pct_i}%")
        # pequeno yield para garantir render
        time.sleep(0.003)

    with st.status("Escaneando limites do volume...", expanded=True, state="running") as status:
        try:
            sig = inspect.signature(scan_volume_extents)
            if "on_progress" in sig.parameters:
                ext = scan_volume_extents(
                    hdr_path, sel_inline, sel_xline,
                    on_progress=_on_scan_progress,
                    vertical_domain=_vertical_domain_request
                )
            else:
                # fallback se, por algum motivo, a função não tiver callback
                ext = scan_volume_extents(hdr_path, sel_inline, sel_xline, vertical_domain=_vertical_domain_request)

            st.session_state["EXTENTS_CACHE"]  = ext
            st.session_state["EXTENTS_FIELDS"] = current_fields

            prog.progress(100, text="Varredura concluída.")
            status.update(label="✅ Limites do volume escaneados.", state="complete")
            st.success("Limites do volume escaneados com sucesso.")
        except Exception as e:
            prog.progress(0, text="Falha na varredura.")
            status.update(label="❌ Erro ao escanear limites do volume.", state="error")
            st.error(f"Erro ao escanear limites do volume: {e}")
            st.session_state["EXTENTS_CACHE"] = None
            st.session_state["EXTENTS_FIELDS"] = None

ext = st.session_state.get("EXTENTS_CACHE", None)

if ext is not None:
    _ext_dom = ext.get("vertical_domain", "unknown")
    _ext_unit = ext.get("vertical_unit", "units")
    _ext_name = "Depth" if _ext_dom == "depth" else ("TWT" if _ext_dom == "time" else "Vertical")
    st.info(
        f"Inlines disponíveis: {ext['il_min']}–{ext['il_max']} | "
        f"Xlines: {ext['xl_min']}–{ext['xl_max']} | "
        f"{_ext_name}: {ext['t0_ms']:.1f}–{ext['tmax_ms']:.1f} {_ext_unit} | "
        f"d{_ext_name.lower()} ≈ {ext['dt_ms']:.3g} {_ext_unit}"
    )
    if _ext_dom == "depth":
        st.caption("Domínio detectado/selecionado: PSDM (profundidade). O eixo vertical e a exportação manterão a geometria do SEG-Y original.")
    elif _ext_dom == "unknown":
        st.warning("Não foi possível identificar com segurança o domínio vertical. Se este for um cubo PSDM, selecione 'Profundidade / PSDM' acima antes de carregar.")

    with st.expander("🔪 Opcional: ler apenas subvolume (corte em inline/xline/vertical)", expanded=False):
        use_crop = st.checkbox(
            "Ativar recorte do volume antes da leitura",
            value=st.session_state.get("CROP_ACTIVE", False)
        )

        if use_crop:
            il_range = st.slider(
                "Intervalo de inlines",
                min_value=int(ext["il_min"]), max_value=int(ext["il_max"]),
                value=(
                    int(st.session_state.get("CROP_IL_MIN", ext["il_min"])),
                    int(st.session_state.get("CROP_IL_MAX", ext["il_max"]))
                )
            )
            xl_range = st.slider(
                "Intervalo de xlines",
                min_value=int(ext["xl_min"]), max_value=int(ext["xl_max"]),
                value=(
                    int(st.session_state.get("CROP_XL_MIN", ext["xl_min"])),
                    int(st.session_state.get("CROP_XL_MAX", ext["xl_max"]))
                )
            )
            t_range = st.slider(
                f"Intervalo vertical ({_ext_unit})",
                min_value=float(ext["t0_ms"]),
                max_value=float(ext["tmax_ms"]),
                value=(
                    float(st.session_state.get("CROP_T_MIN", ext["t0_ms"])),
                    float(st.session_state.get("CROP_T_MAX", ext["tmax_ms"]))
                )
            )

            st.session_state["CROP_ACTIVE"] = True
            st.session_state["CROP_IL_MIN"] = il_range[0]
            st.session_state["CROP_IL_MAX"] = il_range[1]
            st.session_state["CROP_XL_MIN"] = xl_range[0]
            st.session_state["CROP_XL_MAX"] = xl_range[1]
            st.session_state["CROP_T_MIN"]  = t_range[0]
            st.session_state["CROP_T_MAX"]  = t_range[1]
        else:
            st.session_state["CROP_ACTIVE"] = False
else:
    st.caption(
        "Para ver os limites globais de inline/xline/eixo vertical e habilitar o recorte, "
        "clique em **📏 Escanear limites do volume (inline/xline/vertical)** depois de "
        "ajustar os campos Inline/Xline acima."
    )

# ---------- (4) Confirmar mapeamento e DISPARAR leitura ----------
# Flags de controle
st.session_state.setdefault("READ_REQUESTED", False)
st.session_state.setdefault("VOL_LOADED", False)

# Botão de ação única (mais claro que checkbox)
if st.button("✅ Confirmar mapeamento e CARREGAR"):
    st.session_state["MAP_INLINE"] = sel_inline
    st.session_state["MAP_XLINE"]  = sel_xline
    st.session_state["MAP_X"]      = sel_x
    st.session_state["MAP_Y"]      = sel_y
    st.session_state["MAP_EXTRAS"] = extras
    st.session_state["READ_REQUESTED"] = True
    st.session_state["VOL_LOADED"] = False
    st.toast("Mapeamento confirmado. Iniciando leitura…", icon="🟢")
    st.rerun()

# Se ainda não pediu leitura, interrompe aqui
if not st.session_state["READ_REQUESTED"]:
    st.stop()

# ---------- (5) Ler volume completo a partir do mapeamento ----------
segy_path = st.session_state.get("segy_path")
if not segy_path or not os.path.isfile(segy_path):
    st.error("Caminho do SEG-Y inválido. Selecione novamente na barra lateral.")
    st.stop()

il_name = st.session_state["MAP_INLINE"]
xl_name = st.session_state["MAP_XLINE"]
x_name  = st.session_state["MAP_X"]
y_name  = st.session_state["MAP_Y"]

# Só lê se ainda não estiver carregado
if not st.session_state["VOL_LOADED"]:
    # valida nomes dos campos cedo (falha rápida)
    for nm, label in [(il_name,"Inline"), (xl_name,"Xline"), (x_name,"X coord"), (y_name,"Y coord")]:
        if nm not in ALL_TRACE_FIELDS:
            st.error(f"Campo de cabeçalho inválido para {label}: '{nm}'. Selecione novamente.")
            st.stop()

    # ====== PROGRESSO NA SIDEBAR ======
    st.sidebar.markdown("### Status de leitura")
    prog_box   = st.sidebar.empty()
    status_box = st.sidebar.empty()
    prog = prog_box.progress(0, text="Preparando leitura…")
    status_box.info("Abrindo arquivo… (0%)")

    import time

    # callback sempre passado
    def _on_progress(pct: float, note: str = ""):
        pct_i = int(max(0, min(100, round(float(pct)))))
        prog.progress(pct_i, text=note or f"Lendo… {pct_i}%")
        # (opcional) log para diagnóstico
        st.session_state["DBG_PROGRESS"] = (pct_i, note)
        # pequeno yield para garantir renderização mesmo em loops pesados
        time.sleep(0.005)

    with st.status("Lendo volume completo do SEG-Y…", expanded=True, state="running") as status:
        try:
            # chamada com callback (sua função já aceita on_progress)
            crop_kwargs = {}
            if st.session_state.get("CROP_ACTIVE", False):
                crop_kwargs = dict(
                    iline_min=st.session_state.get("CROP_IL_MIN"),
                    iline_max=st.session_state.get("CROP_IL_MAX"),
                    xline_min=st.session_state.get("CROP_XL_MIN"),
                    xline_max=st.session_state.get("CROP_XL_MAX"),
                    tmin_ms=  st.session_state.get("CROP_T_MIN"),
                    tmax_ms=  st.session_state.get("CROP_T_MAX"),
                )

            cube, inlines, xlines, times_ms, xgrid, ygrid, trace_index_grid, read_meta = read_segy_3d_with_headers_progress(
                path=segy_path,
                iline_field=il_name,
                xline_field=xl_name,
                xcoord_field=x_name,
                ycoord_field=y_name,
                on_progress=_on_progress,
                vertical_domain=st.session_state.get("VERTICAL_DOMAIN_REQUEST", "auto"),
                **crop_kwargs
            )

            # guarda no estado
            st.session_state["data"]     = cube.astype(np.float32)
            st.session_state["inlines"]  = inlines
            st.session_state["xlines"]   = xlines
            st.session_state["times_ms"] = times_ms
            st.session_state["xgrid"]    = xgrid
            st.session_state["ygrid"]    = ygrid
            st.session_state["trace_index_grid"] = trace_index_grid
            st.session_state["SEGY_READ_META"] = read_meta
            st.session_state["VERTICAL_DOMAIN_EFFECTIVE"] = read_meta.get("vertical_domain", "unknown")
            st.session_state["VOL_LOADED"] = True

            # resumo persistente
            dt_ms = float(np.median(np.diff(times_ms))) if len(times_ms) > 1 else (float(times_ms[0]) if len(times_ms)==1 else float("nan"))
            st.session_state["READ_SUMMARY"] = {
                "shape": tuple(cube.shape),
                "dt_ms": dt_ms,
                "inl_min": int(inlines.min()), "inl_max": int(inlines.max()),
                "xl_min": int(xlines.min()),   "xl_max": int(xlines.max()),
                "t_min": float(times_ms.min()), "t_max": float(times_ms.max()),
                "vertical_domain": read_meta.get("vertical_domain", "unknown"),
                "vertical_unit": read_meta.get("vertical_unit", "units"),
                "vertical_label": read_meta.get("vertical_label", "Vertical coordinate"),
                "sample_start_idx": read_meta.get("sample_start_idx", 0),
            }

            # finaliza UI
            status.update(label=f"✅ Volume lido: {cube.shape[0]}×{cube.shape[1]}×{cube.shape[2]}", state="complete")
            prog.progress(100, text="Concluído")
            status_box.success("Leitura concluída!")
            st.toast("Leitura concluída.", icon="✅")

            # mostra resumo ANTES do rerun (para garantir visualização)
            sh = cube.shape
            _vd = read_meta.get("vertical_domain", "unknown")
            _vu = read_meta.get("vertical_unit", "units")
            _vn = "Depth" if _vd == "depth" else ("TWT" if _vd == "time" else "Vertical")
            st.success(
                f"Volume lido: shape = ({sh[0]} inlines, {sh[1]} xlines, {sh[2]} amostras); d{_vn.lower()} ≈ {dt_ms:.3g} {_vu}"
            )
            st.caption(
                f"Inlines: {int(inlines.min())}–{int(inlines.max())} | "
                f"Xlines: {int(xlines.min())}–{int(xlines.max())} | "
                f"{_vn}: {float(times_ms.min()):.1f}–{float(times_ms.max()):.1f} {_vu}"
            )
            time.sleep(1.0)  # pequeno respiro para o usuário ver a mensagem

            st.rerun()

        except Exception as e:
            status.update(label="❌ Falha na leitura do SEG-Y", state="error")
            status_box.error("Erro na leitura — veja detalhes abaixo.")
            st.exception(e)
            st.stop()

# A partir daqui, volume garantido
data     = st.session_state["data"]
inlines  = st.session_state["inlines"]
xlines   = st.session_state["xlines"]
times_ms = st.session_state["times_ms"]


# ============================
# 2) Atributos (seleção + parâmetros)
# ============================
st.sidebar.header("2) Atributos")
st.sidebar.caption("Selecione os atributos e ajuste os parâmetros específicos de cada um. Depois clique em 'Calcular atributos selecionados'.")

# ---- Recupera volume e eixos do estado (e valida) ----
data     = st.session_state.get("data")
inlines  = st.session_state.get("inlines")
xlines   = st.session_state.get("xlines")
times_ms = st.session_state.get("times_ms")

if any(v is None for v in (data, inlines, xlines, times_ms)):
    st.error("Volume não carregado. Confirme o mapeamento e a leitura do SEG-Y na etapa anterior.")
    st.stop()

_vmeta = st.session_state.get("SEGY_READ_META", {})
_vdom = _vmeta.get("vertical_domain", st.session_state.get("VERTICAL_DOMAIN_EFFECTIVE", "unknown"))
_vunit = _vmeta.get("vertical_unit", "m" if _vdom=="depth" else ("ms" if _vdom=="time" else "units"))
_vlabel = "Depth (m)" if _vdom=="depth" else ("TWT (ms)" if _vdom=="time" else "Vertical coordinate")
_vshort = "Depth" if _vdom=="depth" else ("TWT" if _vdom=="time" else "Vertical")
if _vdom == "depth":
    st.info("SEG-Y em domínio de profundidade (PSDM): visualização e exportação usam o eixo de profundidade do arquivo original. Atributos dependentes de tempo/frequência devem ser interpretados com cautela no domínio de profundidade.")

# ---- Cache persistente de atributos (v2.1) ----
_cache_enabled = st.sidebar.checkbox(
    "Salvar/reutilizar atributos em disco (recomendado)", value=True, key="ATTR_CACHE_ENABLED",
    help="Permite calcular poucos atributos por vez sem perder os anteriores e reduz a pressão de RAM."
)
_cache_dir = get_cache_dir(st.session_state.get("segy_path", ""), data.shape, inlines, xlines, times_ms)
st.session_state["ATTR_CACHE_DIR"] = _cache_dir

# Inicializa a coleção cumulativa de atributos. A sísmica permanece em RAM; atributos
# calculados podem ser memmaps em disco.
if st.session_state.get("ATTR_CACHE_LOADED_FOR") != _cache_dir:
    _attrs0 = {"Seismic": data}
    _vers0 = {}
    if _cache_enabled:
        _cached, _cached_versions, _ = load_attributes(_cache_dir, expected_shape=data.shape)
        _attrs0.update(_cached)
        _vers0.update(_cached_versions)
    st.session_state["attrs"] = _attrs0
    st.session_state["ATTR_VERSIONS"] = _vers0
    st.session_state["ATTR_CACHE_LOADED_FOR"] = _cache_dir

with st.sidebar.expander("Atributos já disponíveis", expanded=False):
    _available_now = [k for k in st.session_state.get("attrs", {}).keys() if k != "Seismic"]
    if _available_now:
        st.caption("Calculados/salvos: " + ", ".join(_available_now))
        _to_remove = st.multiselect("Remover da sessão/cache", _available_now, key="ATTR_REMOVE_SEL")
        if st.button("Remover selecionados", key="ATTR_REMOVE_BTN"):
            for _nm in _to_remove:
                st.session_state.get("attrs", {}).pop(_nm, None)
                st.session_state.get("ATTR_VERSIONS", {}).pop(_nm, None)
                if _cache_enabled:
                    remove_attribute(_cache_dir, _nm)
            st.rerun()
    else:
        st.caption("Nenhum atributo calculado ainda.")
    st.caption(f"Cache: {_cache_dir}")
    if st.button("Recarregar atributos salvos", key="ATTR_RELOAD_BTN"):
        _cached, _cached_versions, _ = load_attributes(_cache_dir, expected_shape=data.shape)
        _a = {"Seismic": data}; _a.update(_cached)
        st.session_state["attrs"] = _a
        st.session_state["ATTR_VERSIONS"] = _cached_versions
        st.rerun()


attr_options = [
    "Seismic (raw)",
    "Instantaneous Amplitude",
    "Instantaneous Phase (rad)",
    "Instantaneous Frequency (Hz)",
    "Sweetness",
    "RMS Amplitude",
    "Semblance",
    "Local Flatness",
    "3D Dip Azimuth (deg)",
    "3D Dip Magnitude (deg)",
    "Inline Slope (p)",
    "Xline Slope (q)",
    "Laplacian (∇²)",
    "Curvedness (||H||_F)",
    "log(AI) centralizada",
]
default_pick = ["Instantaneous Amplitude", "RMS Amplitude", "Semblance", "Local Flatness"]
selected_attrs = st.sidebar.multiselect("Atributos a calcular", attr_options, default=default_pick)

DEFAULT_PARAMS = {
    "RMS Amplitude": {"win": 16},
    "Semblance": {"twin": 12, "win_il": 3, "win_xl": 3},
    "Local Flatness": {"sigma": 1.0},
    "3D Dip Azimuth (deg)": {"sigma": 1.0, "tensor_window": 5},
    "3D Dip Magnitude (deg)": {"sigma": 1.0, "tensor_window": 5},
    "Inline Slope (p)": {"sigma": 1.0},
    "Xline Slope (q)": {"sigma": 1.0},
    "Laplacian (∇²)": {"sigma": 1.0},
    "Curvedness (||H||_F)": {"sigma": 1.0},
    "log(AI) centralizada": {"k": 0.30},
}
params = st.session_state.get("ATTR_PARAMS", {})

for attr in selected_attrs:
    p = params.get(attr, DEFAULT_PARAMS.get(attr, {})).copy()
    with st.sidebar.expander(f"Parâmetros — {attr}", expanded=False):
        if attr == "RMS Amplitude":
            p["win"] = st.slider("Janela (amostras)", 4, 64, int(p.get("win",16)), step=2, key=f"rms_{attr}")
        elif attr == "Semblance":
            p["twin"]   = st.slider("Janela temporal (amostras)", 4, 64, int(p.get("twin",12)), step=2, key=f"t_{attr}")
            p["win_il"] = st.slider("Janela Inline (traços)", 1, 11, int(p.get("win_il",3)), step=2, key=f"il_{attr}")
            p["win_xl"] = st.slider("Janela Xline (traços)", 1, 11, int(p.get("win_xl",3)), step=2, key=f"xl_{attr}")
        elif attr in ["Local Flatness","Inline Slope (p)","Xline Slope (q)","Laplacian (∇²)","Curvedness (||H||_F)"]:
            p["sigma"] = st.slider("Suavização (σ, amostras)", 0.0, 3.0, float(p.get("sigma",1.0)), step=0.1, key=f"sig_{attr}")
        elif attr in ["3D Dip Azimuth (deg)","3D Dip Magnitude (deg)"]:
            p["sigma"] = st.slider("Suavização (σ gradiente)", 0.0, 3.0, float(p.get("sigma",1.0)), step=0.1, key=f"sig_{attr}")
            p["tensor_window"] = st.slider("Janela do tensor (traços)", 3, 11, int(p.get("tensor_window",5)), step=2, key=f"tw_{attr}")
        elif attr == "log(AI) centralizada":
            p["k"] = st.slider("k (escala do integral)", 0.05, 0.80, float(p.get("k",0.30)), step=0.05, key=f"k_{attr}")
        else:
            st.caption("Este atributo não requer parâmetros.")
    params[attr] = p
st.session_state["ATTR_PARAMS"] = params

if st.sidebar.button("Calcular atributos selecionados"):
    # v2.1: NÃO apaga atributos anteriores. Cada novo produto é registrado
    # imediatamente; com cache ligado, fica salvo em .npy e é reaberto como
    # memmap para aliviar a RAM.
    attrs = dict(st.session_state.get("attrs", {"Seismic": data}))
    versions = dict(st.session_state.get("ATTR_VERSIONS", {}))

    def _register_attr(_name, _arr, params=None):
        if _arr is None:
            raise MemoryError(f"O cálculo de {_name} não conseguiu alocar o volume de saída.")
        _ver = int(time.time_ns())
        if _cache_enabled:
            _arr2, _ver = save_attribute(_cache_dir, _name, _arr, params=params or {}, version=_ver)
            attrs[_name] = _arr2
        else:
            attrs[_name] = _arr
        versions[_name] = _ver
        # persiste na sessão imediatamente: se um atributo seguinte falhar,
        # o que já terminou não é perdido.
        st.session_state["attrs"] = attrs
        st.session_state["ATTR_VERSIONS"] = versions
        # qualquer recomputação de feature invalida classificação anterior
        for _k in ["CLS_FEAT_KEY","CLS_SCALER","CLS_X2S_TRAIN","CLS_SHAPE_3D",
                   "km_labels","gm_labels","gm_maxprob","gm_entropy","som_labels","ae_labels"]:
            st.session_state.pop(_k, None)
        gc.collect()

    _done=[]
    _failed=[]
    _prog=st.sidebar.progress(0.0)
    _status=st.sidebar.empty()
    # Instantâneos compartilham Hilbert; se qualquer um deles for pedido,
    # calcula o trio uma única vez e salva somente o que foi solicitado.
    _inst_names=["Instantaneous Amplitude","Instantaneous Phase (rad)","Instantaneous Frequency (Hz)","Sweetness"]
    _need_inst=any(a in selected_attrs for a in _inst_names)
    _tasks=(1 if _need_inst else 0)+sum(a not in _inst_names and a!="Seismic (raw)" for a in selected_attrs)
    _task_i=0
    try:
        if _need_inst:
            _status.info("Calculando atributos instantâneos...")
            dt_val_ms=float(np.median(np.diff(times_ms))) if len(times_ms)>1 else 1.0
            ia, iph, ifreq = attribute_instantaneous_amplitude_phase_freq(
                data.astype(np.float32, copy=False), dt_ms=dt_val_ms, chunk_il=16,
                use_memmap=True, tmpdir=_cache_dir if _cache_enabled else None
            )
            if "Instantaneous Amplitude" in selected_attrs:
                _register_attr("Instantaneous Amplitude", ia, params={}); _done.append("Instantaneous Amplitude")
            if "Instantaneous Phase (rad)" in selected_attrs:
                _register_attr("Instantaneous Phase (rad)", iph, params={}); _done.append("Instantaneous Phase (rad)")
            if "Instantaneous Frequency (Hz)" in selected_attrs:
                _register_attr("Instantaneous Frequency (Hz)", ifreq, params={}); _done.append("Instantaneous Frequency (Hz)")
            if "Sweetness" in selected_attrs:
                sw=attribute_sweetness(ia, ifreq)
                _register_attr("Sweetness", sw, params={}); _done.append("Sweetness")
                del sw
            del ia, iph, ifreq
            _task_i+=1; _prog.progress(min(1.0,_task_i/max(_tasks,1))); gc.collect()

        # Demais atributos: calcula e salva UM DE CADA VEZ.
        for _attr in selected_attrs:
            if _attr in _inst_names or _attr=="Seismic (raw)":
                continue
            _status.info(f"Calculando {_attr}...")
            try:
                if _attr=="RMS Amplitude":
                    _a=attribute_rms_amplitude(data,win=int(params[_attr]["win"]))
                elif _attr=="Semblance":
                    P=params[_attr]; _a=attribute_semblance(data,twin=int(P["twin"]),win_il=int(P["win_il"]),win_xl=int(P["win_xl"]))
                elif _attr=="Local Flatness":
                    _a=attribute_local_flatness(data,sigma=float(params[_attr]["sigma"]))
                elif _attr in ["3D Dip Azimuth (deg)","3D Dip Magnitude (deg)"]:
                    P=params[_attr]
                    _az,_dp=attribute_principal_dip_component(data,sigma=float(P["sigma"]),tensor_window=int(P["tensor_window"]))
                    if _attr=="3D Dip Azimuth (deg)": _a=_az; del _dp
                    else: _a=_dp; del _az
                elif _attr in ["Inline Slope (p)","Xline Slope (q)"]:
                    _p,_q=attribute_slopes(data,sigma=float(params[_attr]["sigma"]))
                    if _attr=="Inline Slope (p)": _a=_p; del _q
                    else: _a=_q; del _p
                elif _attr=="Laplacian (∇²)":
                    _a=attribute_laplacian(data,sigma=float(params[_attr]["sigma"]))
                elif _attr=="Curvedness (||H||_F)":
                    _a=attribute_curvedness_frobenius(data,sigma=float(params[_attr]["sigma"]))
                elif _attr=="log(AI) centralizada":
                    dt_val_ms=float(np.median(np.diff(times_ms))) if len(times_ms)>1 else 1.0
                    _a=attribute_log_ai_centered(data,k=float(params[_attr]["k"]),dt_ms=dt_val_ms)
                else:
                    continue
                _register_attr(_attr,_a,params=params.get(_attr,{})); _done.append(_attr)
                del _a; gc.collect()
            except Exception as _e:
                _failed.append((_attr,str(_e)))
            _task_i+=1; _prog.progress(min(1.0,_task_i/max(_tasks,1)))
    finally:
        _status.empty(); _prog.empty()

    if _done:
        st.success("Atributos disponíveis para classificação: " + ", ".join(_done))
    if _failed:
        st.warning("Alguns atributos falharam, mas os anteriores foram preservados: " + "; ".join(f"{a}: {e}" for a,e in _failed))
    if _cache_enabled:
        st.info("Os atributos concluídos ficaram salvos no cache e podem ser combinados em execuções posteriores.")

# ============================
# 3) Visualização (sísmica/atributos)
# ============================

# Mostrar resumo da última leitura, se houver
if "READ_SUMMARY" in st.session_state:
    rs = st.session_state["READ_SUMMARY"]
    sh = rs["shape"]
    _rsdom=rs.get("vertical_domain","unknown"); _rsunit=rs.get("vertical_unit","units")
    _rsname="Depth" if _rsdom=="depth" else ("TWT" if _rsdom=="time" else "Vertical")
    st.success(
        f"Volume lido: shape = ({sh[0]} inlines, {sh[1]} xlines, {sh[2]} amostras); "
        f"d{_rsname.lower()} ≈ {rs['dt_ms']:.3g} {_rsunit}"
    )
    st.caption(
        f"Inlines: {rs['inl_min']}–{rs['inl_max']} | "
        f"Xlines: {rs['xl_min']}–{rs['xl_max']} | "
        f"{_rsname}: {rs['t_min']:.1f}–{rs['t_max']:.1f} {_rsunit}"
    )
    # limpa para não repetir sempre
    del st.session_state["READ_SUMMARY"]

# garante volume e eixos
data     = st.session_state.get("data")
inlines  = st.session_state.get("inlines")
xlines   = st.session_state.get("xlines")
times_ms = st.session_state.get("times_ms")
if any(v is None for v in (data, inlines, xlines, times_ms)):
    st.error("Volume não carregado. Volte e leia o SEG-Y.")
    st.stop()

# attrs padrão com a sísmica bruta
attrs = st.session_state.get("attrs")
if attrs is None or "Seismic" not in attrs:
    attrs = {"Seismic": data}
    st.session_state["attrs"] = attrs

st.header("3) Visualização com slices (eixos reais)")
att_name = st.selectbox("Atributo", list(attrs.keys()), index=0 if "Seismic" in attrs else 0)
vol = attrs[att_name]

# ===============================================================
# >>> BLOCO GLOBAL DE SLIDERS E CONFIGS COMPARTILHADAS <<<
# ===============================================================
# Esses valores servem para todas as seções (sísmica, atributos e mapas de fácies)

default_il = int(inlines[len(inlines)//2])
default_xl = int(xlines[len(xlines)//2])
default_t  = float(times_ms[len(times_ms)//2])

sel_inline = st.slider("Inline", int(inlines.min()), int(inlines.max()),
                       value=int(st.session_state.get("SL_IL", default_il)),
                       key="SL_IL")
sel_xline  = st.slider("Xline", int(xlines.min()), int(xlines.max()),
                       value=int(st.session_state.get("SL_XL", default_xl)),
                       key="SL_XL")
sel_twt    = st.slider(_vlabel, float(times_ms.min()), float(times_ms.max()),
                       value=float(st.session_state.get("SL_T", default_t)),
                       key="SL_T")

# índices correspondentes (também globais)
il_idx = int(np.argmin(np.abs(inlines - st.session_state["SL_IL"])))
xl_idx = int(np.argmin(np.abs(xlines  - st.session_state["SL_XL"])))
tz_idx = int(np.argmin(np.abs(times_ms - st.session_state["SL_T"])))

st.session_state["IDX_IL"] = il_idx
st.session_state["IDX_XL"] = xl_idx
st.session_state["IDX_T"]  = tz_idx

# configs visuais
st.subheader("Configuração de visualização (colormap, aspect, escala)")
c1,c2,c3 = st.columns(3)
CONTINUOUS_CMAPS = [
    'gray','viridis','plasma','magma','cividis','turbo','inferno','Greys',
    'seismic','seismic_r','coolwarm','Spectral','terrain','gist_earth'
]
QUAL_CMAPS = ['tab10','tab20','tab20b','tab20c','Set3','Accent']
CYCLIC_CMAPS = ['twilight','twilight_shifted','hsv']
ALL_CMAPS = CONTINUOUS_CMAPS + QUAL_CMAPS + CYCLIC_CMAPS

cmap_inline = c1.selectbox("Colormap Inline", ALL_CMAPS, index=ALL_CMAPS.index('gray'))
cmap_xline  = c2.selectbox("Colormap Xline",  ALL_CMAPS, index=ALL_CMAPS.index('gray'))
cmap_time   = c3.selectbox("Colormap Time",   ALL_CMAPS, index=ALL_CMAPS.index('gray'))

st.session_state["CFG_CMAP_INLINE"] = cmap_inline
st.session_state["CFG_CMAP_XLINE"]  = cmap_xline
st.session_state["CFG_CMAP_TIME"]   = cmap_time

a1,a2,a3 = st.columns(3)
aspect_opts = ["auto","equal","0.5","0.75","1","1.5","2","3"]
def _parse_aspect(v): 
    try: return float(v)
    except: return v
asp_inline = _parse_aspect(a1.selectbox("Aspect Inline", aspect_opts, index=0))
asp_xline  = _parse_aspect(a2.selectbox("Aspect Xline",  aspect_opts, index=0))
asp_time   = _parse_aspect(a3.selectbox("Aspect Time",   aspect_opts, index=0))

st.session_state["CFG_ASP_INLINE"]  = asp_inline
st.session_state["CFG_ASP_XLINE"]   = asp_xline
st.session_state["CFG_ASP_TIME"]    = asp_time

# escalas por slice
st.caption("Escala de cores")
m1,m2,m3 = st.columns(3)
mode_inline = m1.selectbox("Inline scale", ["Auto","Percentil","Manual"])
mode_xline  = m2.selectbox("Xline scale",  ["Auto","Percentil","Manual"])
mode_time   = m3.selectbox("Time scale",   ["Auto","Percentil","Manual"])

def _clim(arr, mode, pct=98, vmin_m=None, vmax_m=None):
    if mode=="Percentil":
        lo = (100-pct)/2; hi = 100-lo
        return float(np.nanpercentile(arr, lo)), float(np.nanpercentile(arr, hi))
    if mode=="Manual":
        return vmin_m, vmax_m
    return None, None

inline_section = vol[il_idx, :, :]
cross_section  = vol[:, xl_idx, :]
time_slice     = vol[:, :, tz_idx]

p_il = m1.slider("pct (Inline)", 50, 100, 98, 1) if mode_inline=="Percentil" else None
p_xl = m2.slider("pct (Xline)",  50, 100, 98, 1) if mode_xline=="Percentil"  else None
p_t  = m3.slider("pct (Time)",   50, 100, 98, 1) if mode_time=="Percentil"   else None

v_il_min=v_il_max=v_xl_min=v_xl_max=v_t_min=v_t_max=None
if mode_inline=="Manual":
    v_il_min = m1.number_input("vmin inline", value=float(np.nanpercentile(inline_section,2)))
    v_il_max = m1.number_input("vmax inline", value=float(np.nanpercentile(inline_section,98)))
if mode_xline=="Manual":
    v_xl_min = m2.number_input("vmin xline", value=float(np.nanpercentile(cross_section,2)))
    v_xl_max = m2.number_input("vmax xline", value=float(np.nanpercentile(cross_section,98)))
if mode_time=="Manual":
    v_t_min = m3.number_input("vmin time", value=float(np.nanpercentile(time_slice,2)))
    v_t_max = m3.number_input("vmax time", value=float(np.nanpercentile(time_slice,98)))

vmin_il, vmax_il = _clim(inline_section, mode_inline, p_il or 98, v_il_min, v_il_max)
vmin_xl, vmax_xl = _clim(cross_section,  mode_xline,  p_xl or 98, v_xl_min, v_xl_max)
vmin_t,  vmax_t  = _clim(time_slice,     mode_time,   p_t  or 98, v_t_min,  v_t_max)

# persistir para reuso nos mapas de fácies
st.session_state["CFG_CMAP_INLINE"] = cmap_inline
st.session_state["CFG_CMAP_XLINE"]  = cmap_xline
st.session_state["CFG_CMAP_TIME"]   = cmap_time
st.session_state["CFG_ASP_INLINE"]  = asp_inline
st.session_state["CFG_ASP_XLINE"]   = asp_xline
st.session_state["CFG_ASP_TIME"]    = asp_time
st.session_state["CLIM_MODE_INLINE"] = mode_inline
st.session_state["CLIM_MODE_XLINE"]  = mode_xline
st.session_state["CLIM_MODE_TIME"]   = mode_time

# Inline
_imshow_with_axes(
    inline_section.T,
    float(xlines.min()), float(xlines.max()),
    float(times_ms.max()), float(times_ms.min()),
    title=f"{att_name} - Inline {int(st.session_state['SL_IL'])}", xlabel="Xline", ylabel=_vlabel,
    cmap=cmap_inline, origin='upper', aspect=asp_inline,
    vmin=vmin_il, vmax=vmax_il
)
# Xline
_imshow_with_axes(
    cross_section.T,
    float(inlines.min()), float(inlines.max()),
    float(times_ms.max()), float(times_ms.min()),
    title=f"{att_name} - Xline {int(st.session_state['SL_XL'])}", xlabel="Inline", ylabel=_vlabel,
    cmap=cmap_xline, origin='upper', aspect=asp_xline,
    vmin=vmin_xl, vmax=vmax_xl
)
# Time slice
_imshow_with_axes(
    time_slice,
    float(xlines.min()), float(xlines.max()),
    float(inlines.min()), float(inlines.max()),
    title=f"{att_name} - {_vshort} {float(st.session_state['SL_T']):.1f} {_vunit} (idx {tz_idx})", xlabel="Xline", ylabel="Inline",
    cmap=cmap_time, origin='lower', aspect=asp_time,
    vmin=vmin_t, vmax=vmax_t
)

import gc

def build_scaler_and_sample_streaming(feat_names, max_train=200_000, chunk_il=16, random_state=0):
    """Passa pelo volume em blocos para:
       - ajustar StandardScaler (partial_fit)
       - montar amostra de treino limitada (até max_train)
    Retorna (scaler, X_train, shape_3d)
    """
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(random_state)
    vols = [st.session_state['attrs'][nm] for nm in feat_names]
    shape_3d = vols[0].shape
    D = len(vols)

    scaler = StandardScaler()
    sample = None

    # primeira passada: partial_fit + amostragem incremental
    for _, _, Xb, _ in _iter_blocks_features(feat_names, chunk_il=chunk_il):
        if Xb is None or Xb.size == 0:
            continue
        scaler.partial_fit(Xb)  # incremental (média/variância)

        # amostragem: concatena e, se passar do dobro, faz downsample
        if sample is None:
            take = min(max_train, len(Xb))
            sample = Xb[:take].copy()
        else:
            need   = max(0, max_train*2 - sample.shape[0])
            if need > 0:
                add = min(need, len(Xb))
                sample = np.vstack([sample, Xb[:add]])
            # compacta para max_train quando estourar 2x
            if sample.shape[0] > max_train*2:
                idx = rng.choice(sample.shape[0], size=max_train, replace=False)
                sample = sample[idx]

        del Xb; gc.collect()

    if sample is None or sample.shape[0] == 0:
        raise ValueError("Nenhum voxel válido para treino nas features selecionadas.")

    # padroniza somente a amostra final de treino
    X_train = scaler.transform(sample.astype(np.float32, copy=False))
    # garante limite final
    if X_train.shape[0] > max_train:
        idx = np.random.choice(X_train.shape[0], size=max_train, replace=False)
        X_train = X_train[idx]

    return scaler, X_train, shape_3d

def _iter_blocks_features(feat_names, chunk_il=16):
    """Itera blocos [i0:i1, :, :] e retorna:
       (i0, i1, Xb, mask_b) onde
       - Xb  : (B*XL*T, D) float32 (empilhado por voxel)
       - mask_b: (B,XL,T) bool com válidos naquele bloco
    """
    vols = [st.session_state['attrs'][nm] for nm in feat_names]  # cada um (IL,XL,T)
    n_il, n_xl, n_t = vols[0].shape
    D = len(vols)
    for i0 in range(0, n_il, chunk_il):
        i1 = min(n_il, i0+chunk_il)
        # empilha temporariamente somente o bloco
        stack_b = np.stack([v[i0:i1, :, :] for v in vols], axis=-1)    # (B,XL,T,D)
        mask_b  = np.isfinite(stack_b).all(axis=-1)                    # (B,XL,T)
        # Optional stratigraphic conditioning from imported Petrel horizons.
        # The mask is created in section 3.5 and has the same (IL,XL,T) shape.
        cls_mask = st.session_state.get("CLS_MASK_3D")
        if cls_mask is not None:
            mask_b &= np.asarray(cls_mask[i0:i1, :, :], dtype=bool)
        if not mask_b.any():
            # bloco sem dados válidos
            del stack_b; gc.collect()
            yield i0, i1, None, mask_b
            continue
        Xb = stack_b.reshape(-1, D)                                    # (B*XL*T, D)
        Xb = Xb[mask_b.reshape(-1), :].astype(np.float32, copy=False)  # só válidos
        del stack_b; gc.collect()
        yield i0, i1, Xb, mask_b


def predict_streaming_into_labels(model, scaler, feat_names, shape_3d, chunk_il=16, batch=500_000):
    """Prediz rótulos para TODO o volume em blocos, sem X_full em RAM.
       Retorna lab_full (int32) com -1 nos inválidos.
       model: precisa expor .predict(X) -> labels (KMeans/GMM/SOM/AE+KM)
    """
    n_il, n_xl, n_t = shape_3d
    labels = np.full(shape_3d, -1, dtype=np.int32)

    for i0, i1, Xb, mask_b in _iter_blocks_features(feat_names, chunk_il=chunk_il):
        if Xb is None or Xb.size == 0:
            continue
        Xb = scaler.transform(Xb)

        # para modelos que só aceitam lotes menores
        if Xb.shape[0] > batch:
            out = np.empty(Xb.shape[0], dtype=np.int32)
            for j0 in range(0, Xb.shape[0], batch):
                j1 = min(Xb.shape[0], j0+batch)
                out[j0:j1] = model.predict(Xb[j0:j1])
        else:
            out = model.predict(Xb)

        # grava no bloco
        mask_flat = mask_b.reshape(-1)
        blk = labels[i0:i1, :, :]
        blk.reshape(-1)[mask_flat] = out.astype(np.int32)
        del Xb, out, mask_flat, blk, mask_b; gc.collect()

    return labels


# ============================
# 3.5) Integração Petrel — horizontes e janelas estratigráficas
# ============================
st.header("3.5) Integração com Petrel — horizontes / stratal slices")
st.caption(
    "Importe horizontes ASCII/CSV exportados do Petrel. O SeisFacies usa Inline/Xline "
    "quando disponíveis; caso contrário, usa X/Y e a geometria do SEG-Y. "
    "O horizonte deve estar na mesma coordenada vertical do SEG-Y (TWT para tempo; profundidade para PSDM)."
)

_hfiles = st.file_uploader(
    "Horizontes do Petrel (TXT/DAT/CSV/XYZ)",
    type=["txt","dat","csv","xyz"], accept_multiple_files=True, key="PETREL_HFILES"
)
_hunit = st.radio("Unidade vertical dos horizontes", ["ms", "s"], horizontal=True, key="PETREL_HUNIT")
if "HORIZONS" not in st.session_state:
    st.session_state["HORIZONS"] = {}

if _hfiles:
    for _hf in _hfiles:
        try:
            _hf.seek(0)
            _df = read_horizon_ascii(_hf)
            _inf = infer_horizon_columns(_df)
            with st.expander(f"Mapeamento — {_hf.name}", expanded=False):
                st.dataframe(_df.head(8), width='stretch')
                _cols = list(_df.columns)
                _none = "<nenhuma>"
                def _sel(label, role):
                    opts=[_none]+_cols
                    default=_inf.get(role)
                    idx=opts.index(default) if default in opts else 0
                    v=st.selectbox(label, opts, index=idx, key=f"HMAP_{_hf.name}_{role}")
                    return None if v==_none else v
                _cil=_sel("Inline", "inline")
                _cxl=_sel("Xline", "xline")
                _cx =_sel("X", "x")
                _cy =_sel("Y", "y")
                _ct =_sel(f"Coordenada vertical ({_vshort})", "twt")
            if _ct is None:
                st.warning(f"{_hf.name}: selecione a coluna de coordenada vertical (tempo/profundidade).")
                continue
            _map = map_horizon_to_grid(
                _df, inlines, xlines,
                xgrid=st.session_state.get("xgrid"), ygrid=st.session_state.get("ygrid"),
                inline_col=_cil, xline_col=_cxl, x_col=_cx, y_col=_cy, twt_col=_ct
            )
            _hg = _map.grid_ms * (1000.0 if _hunit=="s" else 1.0)
            st.session_state["HORIZONS"][_hf.name] = _hg.astype(np.float32)
            _cov=100.0*np.isfinite(_hg).sum()/_hg.size
            _msg=f"{_hf.name}: {_map.n_mapped}/{_map.n_input} picks mapeados por {_map.mapping_mode}; cobertura da grade = {_cov:.1f}%"
            if _map.distance_median is not None:
                _msg += f"; distância XY mediana={_map.distance_median:.1f}, P95={_map.distance_p95:.1f}"
            st.success(_msg)
        except Exception as e:
            st.error(f"Falha ao importar {_hf.name}: {e}")

_hnames=list(st.session_state.get("HORIZONS",{}).keys())
if _hnames:
    cH1,cH2=st.columns(2)
    _hactive=cH1.selectbox("Horizonte ativo", _hnames, key="PETREL_HACTIVE")
    _offset=cH2.number_input("Offset para stratal slice (ms)", value=0.0, step=2.0, key="PETREL_OFFSET")
    _hgrid=st.session_state["HORIZONS"][_hactive]

    _src_names=list(st.session_state.get("attrs", {"Seismic":data}).keys())
    _src=st.selectbox("Volume para stratal slice", _src_names, key="PETREL_STRATAL_SRC")
    _stratal=sample_volume_on_horizon(st.session_state["attrs"][_src], _hgrid, times_ms, _offset)
    _imshow_with_axes(
        _stratal, float(xlines.min()), float(xlines.max()), float(inlines.min()), float(inlines.max()),
        title=f"{_src} sobre {_hactive} {float(_offset):+g} ms", xlabel="Xline", ylabel="Inline",
        cmap=st.session_state.get("CFG_CMAP_TIME","gray"), origin="lower",
        aspect=st.session_state.get("CFG_ASP_TIME","auto")
    )

    st.subheader("Condicionamento estratigráfico da classificação")
    _maskmode=st.radio(
        "Domínio usado pelos classificadores",
        ["Volume completo", "Janela ±Δt em torno de um horizonte", "Entre dois horizontes"],
        horizontal=True, key="PETREL_MASKMODE"
    )
    if _maskmode=="Volume completo":
        st.session_state.pop("CLS_MASK_3D", None)
        st.session_state["CLS_MASK_SIG"] = ("full",)
        st.info("Classificação sem máscara estratigráfica.")
    elif _maskmode.startswith("Janela"):
        _hm=st.selectbox("Horizonte central", _hnames, key="PETREL_MASK_H")
        _hw=st.number_input("Meia-janela Δt (ms)", min_value=1.0, value=30.0, step=2.0, key="PETREL_MASK_HW")
        st.session_state["CLS_MASK_3D"] = make_stratigraphic_mask(times_ms, st.session_state["HORIZONS"][_hm], half_window_ms=_hw)
        st.session_state["CLS_MASK_SIG"] = ("around", _hm, float(_hw))
        _pct=100*st.session_state["CLS_MASK_3D"].mean()
        st.success(f"Máscara ativa: {_hm} ± {_hw:g} ms ({_pct:.2f}% dos voxels).")
    else:
        if len(_hnames)<2:
            st.warning("Importe pelo menos dois horizontes para criar uma janela topo–base.")
            st.session_state.pop("CLS_MASK_3D", None)
            st.session_state["CLS_MASK_SIG"] = ("full",)
        else:
            cc1,cc2=st.columns(2)
            _ht=cc1.selectbox("Topo", _hnames, key="PETREL_MASK_TOP")
            _hb=cc2.selectbox("Base", _hnames, index=1, key="PETREL_MASK_BASE")
            st.session_state["CLS_MASK_3D"] = make_stratigraphic_mask(times_ms, st.session_state["HORIZONS"][_ht], base_ms=st.session_state["HORIZONS"][_hb])
            st.session_state["CLS_MASK_SIG"] = ("between", _ht, _hb)
            _pct=100*st.session_state["CLS_MASK_3D"].mean()
            st.success(f"Máscara ativa entre {_ht} e {_hb} ({_pct:.2f}% dos voxels).")
else:
    st.session_state["CLS_MASK_SIG"] = ("full",)
    st.info("A classificação pode ser executada no volume completo. Importe horizontes para habilitar stratal slices e janelas estratigráficas.")

# Invalida cache/resultados se a janela estratigráfica mudou.
_cur_mask_sig = st.session_state.get("CLS_MASK_SIG", ("full",))
if st.session_state.get("CLS_MASK_SIG_APPLIED") != _cur_mask_sig:
    for _k in ["CLS_FEAT_KEY","CLS_SCALER","CLS_X2S_TRAIN","CLS_SHAPE_3D",
               "km_labels","gm_labels","gm_maxprob","gm_entropy","som_labels","ae_labels"]:
        st.session_state.pop(_k, None)
    st.session_state["CLS_MASK_SIG_APPLIED"] = _cur_mask_sig

# ============================
# 4) Classificação de Fácies (KMeans / GMM / SOM / AE+KMeans)
# ============================
st.header("4) Classificação de Fácies (KMeans / GMM / SOM / AE+KMeans)")

# ===============================================================
# >>> CONFIGURAÇÃO VISUAL E ÍNDICES GLOBAIS (compartilhados) <<<
# ===============================================================
il_idx = int(st.session_state.get("IDX_IL", 0))
xl_idx = int(st.session_state.get("IDX_XL", 0))
tz_idx = int(st.session_state.get("IDX_T", 0))

sel_inline = st.session_state.get("SL_IL", int(inlines[len(inlines)//2]))
sel_xline  = st.session_state.get("SL_XL", int(xlines[len(xlines)//2]))
sel_twt    = float(st.session_state.get("SL_T", float(times_ms[len(times_ms)//2])))

asp_inline = st.session_state.get("CFG_ASP_INLINE", "equal")
asp_xline  = st.session_state.get("CFG_ASP_XLINE",  "equal")
asp_time   = st.session_state.get("CFG_ASP_TIME",   "equal")

# ---- Paletas discretas para classes (somente discretas aqui) ----
disc_maps = ['tab10','tab20','tab20b','tab20c','Set3','Accent','Pastel1','Pastel2','Dark2']
disc_cmap = st.selectbox("Colormap (discreto – classes)", disc_maps,
                         index=disc_maps.index('tab20'), key="CLF_CMAP")

all_feats = [k for k in st.session_state.get('attrs', {"Seismic":data}).keys() if k != 'Seismic']
if not all_feats:
    st.info("Calcule atributos na seção '2) Atributos' para habilitar a classificação.")
    st.stop()

features_to_use = st.multiselect(
    "Selecione os atributos (features) para classificar",
    options=all_feats,
    default=all_feats[:min(5, len(all_feats))]
)
n_classes = st.number_input("Número de fácies (classes)", 2, 12, 6, step=1)
st.caption("O número de classes é escolhido aqui e NÃO é determinado pelo número de atributos. Duas features podem gerar 6 classes, por exemplo.")

if not features_to_use:
    st.info("Selecione pelo menos 1 atributo.")
    st.stop()

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
import gc

# ===============================================================
# >>> HELPERS STREAMING PARA GRANDES VOLUMES <<< 
# ===============================================================
def _iter_blocks_features(feat_names, chunk_il=16):
    """Itera blocos [i0:i1, :, :] das features selecionadas.
       Retorna (i0, i1, Xb, mask_b):

       - i0, i1 : intervalo de inline do bloco
       - Xb     : (Nb, D) float32 com voxels válidos do bloco (ou None se não houver)
       - mask_b : (B,XL,T) bool com válidos naquele bloco
    """
    vols = [st.session_state['attrs'][nm] for nm in feat_names]  # cada um (IL,XL,T)
    shape_3d = vols[0].shape
    n_il, n_xl, n_t = shape_3d
    D = len(feat_names)

    for i0 in range(0, n_il, chunk_il):
        i1 = min(n_il, i0 + chunk_il)
        # empilha somente o bloco: (B,XL,T,D)
        stack_b = np.stack([v[i0:i1, :, :] for v in vols], axis=-1)
        mask_b  = np.isfinite(stack_b).all(axis=-1)               # (B,XL,T)
        cls_mask = st.session_state.get("CLS_MASK_3D")
        if cls_mask is not None:
            mask_b &= np.asarray(cls_mask[i0:i1, :, :], dtype=bool)
        if not mask_b.any():
            del stack_b
            gc.collect()
            yield i0, i1, None, mask_b
            continue

        Xb = stack_b.reshape(-1, D)[mask_b.reshape(-1), :]        # (Nb,D)
        Xb = Xb.astype(np.float32, copy=False)
        del stack_b
        gc.collect()
        yield i0, i1, Xb, mask_b

def build_scaler_and_sample_streaming(feat_names, max_train=200_000, chunk_il=16, random_state=0):
    """Passa pelo volume em blocos para:
       - ajustar StandardScaler (partial_fit)
       - montar amostra de treino limitada (até max_train voxels)

       Retorna (scaler, X2s_train, shape_3d)
    """
    from numpy.random import default_rng
    rng = default_rng(random_state)

    vols = [st.session_state['attrs'][nm] for nm in feat_names]
    shape_3d = vols[0].shape
    scaler = StandardScaler()
    sample = None

    # primeira passada: partial_fit + amostragem incremental
    for _, _, Xb, _ in _iter_blocks_features(feat_names, chunk_il=chunk_il):
        if Xb is None or Xb.size == 0:
            continue

        scaler.partial_fit(Xb)  # incremental

        # amostragem: mantém tamanho controlado
        if sample is None:
            take = min(max_train, len(Xb))
            sample = Xb[:take].copy()
        else:
            need = max(0, max_train*2 - sample.shape[0])
            if need > 0:
                add = min(need, len(Xb))
                sample = np.vstack([sample, Xb[:add]])
            if sample.shape[0] > max_train*2:
                idx = rng.choice(sample.shape[0], size=max_train, replace=False)
                sample = sample[idx]

        del Xb
        gc.collect()

    if sample is None or sample.shape[0] == 0:
        raise ValueError("Nenhum voxel válido para treino nas features selecionadas.")

    # padroniza somente a amostra final de treino
    X2s_train = scaler.transform(sample.astype(np.float32, copy=False))
    if X2s_train.shape[0] > max_train:
        idx = np.random.choice(X2s_train.shape[0], size=max_train, replace=False)
        X2s_train = X2s_train[idx]

    return scaler, X2s_train, shape_3d

def predict_streaming_into_labels(model, scaler, feat_names, shape_3d, chunk_il=16, batch=500_000):
    """Prediz rótulos para TODO o volume em blocos, sem montar X_full em RAM.
       Retorna lab_full (int32) com -1 nos voxels inválidos.
    """
    n_il, n_xl, n_t = shape_3d
    labels = np.full(shape_3d, -1, dtype=np.int32)

    for i0, i1, Xb, mask_b in _iter_blocks_features(feat_names, chunk_il=chunk_il):
        if Xb is None or Xb.size == 0:
            continue

        Xb = scaler.transform(Xb)

        # prevê em lotes limitados (batch)
        if Xb.shape[0] > batch:
            out = np.empty(Xb.shape[0], dtype=np.int32)
            for j0 in range(0, Xb.shape[0], batch):
                j1 = min(Xb.shape[0], j0 + batch)
                out[j0:j1] = model.predict(Xb[j0:j1])
        else:
            out = model.predict(Xb)

        # grava rótulos no bloco
        mask_flat = mask_b.reshape(-1)
        blk = labels[i0:i1, :, :]
        blk.reshape(-1)[mask_flat] = out.astype(np.int32)

        del Xb, out, mask_flat, blk, mask_b
        gc.collect()

    return labels


def predict_streaming_gmm_products(model, scaler, feat_names, shape_3d, chunk_il=16, batch=250_000):
    """GMM: labels + max posterior probability + normalized entropy, streamed by inline blocks."""
    labels=np.full(shape_3d,-1,dtype=np.int32)
    maxprob=np.full(shape_3d,np.nan,dtype=np.float32)
    entropy=np.full(shape_3d,np.nan,dtype=np.float32)
    K=max(int(getattr(model,"n_components",2)),2)
    logK=float(np.log(K))
    for i0,i1,Xb,mask_b in _iter_blocks_features(feat_names,chunk_il=chunk_il):
        if Xb is None or Xb.size==0: continue
        Z=scaler.transform(Xb)
        lab_parts=[]; mp_parts=[]; en_parts=[]
        for j0 in range(0,len(Z),batch):
            P=model.predict_proba(Z[j0:j0+batch])
            lab_parts.append(np.argmax(P,axis=1).astype(np.int32))
            mp_parts.append(np.max(P,axis=1).astype(np.float32))
            en=(-np.sum(P*np.log(np.clip(P,1e-12,1.0)),axis=1)/logK).astype(np.float32)
            en_parts.append(en)
        lab=np.concatenate(lab_parts); mp=np.concatenate(mp_parts); en=np.concatenate(en_parts)
        mf=mask_b.reshape(-1)
        labels[i0:i1].reshape(-1)[mf]=lab
        maxprob[i0:i1].reshape(-1)[mf]=mp
        entropy[i0:i1].reshape(-1)[mf]=en
    return labels,maxprob,entropy

# ===============================================================
# >>> PREPARAÇÃO STREAMING DOS DADOS DE TREINO (COM CACHE EM SESSION_STATE) <<< 
# ===============================================================
_attr_versions = st.session_state.get("ATTR_VERSIONS", {})
feat_key = (tuple((nm, int(_attr_versions.get(nm, 0))) for nm in sorted(features_to_use)), st.session_state.get("CLS_MASK_SIG", ("full",)))  # nomes+versões+domínio

cached_key   = st.session_state.get("CLS_FEAT_KEY")
cached_scal  = st.session_state.get("CLS_SCALER")
cached_train = st.session_state.get("CLS_X2S_TRAIN")
cached_shape = st.session_state.get("CLS_SHAPE_3D")

if (
    cached_scal  is None or
    cached_train is None or
    cached_shape is None or
    cached_key  != feat_key    # mudou conjunto/versão de atributos -> refaz
):
    # evita mostrar mapas antigos como se fossem da nova combinação de features
    if cached_key is not None and cached_key != feat_key:
        for _k in ["km_labels","gm_labels","gm_maxprob","gm_entropy","som_labels","ae_labels"]:
            st.session_state.pop(_k, None)
    with st.spinner("Preparando base de treino para classificação (streaming pelo volume)..."):
        try:
            scaler, X2s_train, shape_3d = build_scaler_and_sample_streaming(
                features_to_use, max_train=200_000, chunk_il=16, random_state=0
            )
        except Exception as e:
            st.error(f"Erro preparando features para classificação: {e}")
            st.stop()

        st.session_state["CLS_FEAT_KEY"]   = feat_key
        st.session_state["CLS_SCALER"]     = scaler
        st.session_state["CLS_X2S_TRAIN"]  = X2s_train
        st.session_state["CLS_SHAPE_3D"]   = shape_3d

        st.caption(
            f"Amostra de treino (recalculada): {X2s_train.shape[0]:,} voxels | "
            f"D={X2s_train.shape[1]}"
        )
else:
    # Reusa o que já foi calculado para esse conjunto de atributos
    scaler    = cached_scal
    X2s_train = cached_train
    shape_3d  = cached_shape
    st.caption(
        f"Amostra de treino (reutilizada para estas features): "
        f"{X2s_train.shape[0]:,} voxels | D={X2s_train.shape[1]}"
    )

col1, col2, col3, col4 = st.columns(4)
run_km  = col1.button("Rodar KMeans (MiniBatch)")
run_gmm = col2.button("Rodar GMM")
run_som = col3.button("Rodar SOM")
run_ae  = col4.button("Rodar AE+KMeans")

labels_km = labels_gm = labels_som = labels_ae = None

# ===============================================================
# >>> MÉTODOS NÃO SUPERVISIONADOS (USANDO STREAMING) <<< 
# ===============================================================

# ---- KMeans (MiniBatch) ----
if run_km:
    try:
        with st.spinner("KMeans (MiniBatch) em execução..."):
            K = int(n_classes)
            km = MiniBatchKMeans(
                n_clusters=K,
                random_state=0,
                batch_size=8192,
                n_init=5,
                max_no_improvement=20
            )
            km.fit(X2s_train)
            labels_km = predict_streaming_into_labels(
                model=km,
                scaler=scaler,
                feat_names=features_to_use,
                shape_3d=shape_3d,
                chunk_il=16,
                batch=600_000
            )
            st.session_state['km_labels'] = labels_km
        st.success("KMeans concluído.")
    except Exception as e:
        st.exception(e)

# ---- GMM ----
if run_gmm:
    try:
        with st.spinner("GMM em execução..."):
            gm = GaussianMixture(
                n_components=int(n_classes),
                covariance_type='full',
                random_state=0
            )
            gm.fit(X2s_train)
            labels_gm, gm_maxprob, gm_entropy = predict_streaming_gmm_products(
                model=gm, scaler=scaler, feat_names=features_to_use, shape_3d=shape_3d,
                chunk_il=16, batch=250_000
            )
            st.session_state['gm_labels'] = labels_gm
            st.session_state['gm_maxprob'] = gm_maxprob
            st.session_state['gm_entropy'] = gm_entropy
        st.success("GMM concluído. Probabilidade máxima e entropia de classificação também foram calculadas.")
    except Exception as e:
        st.exception(e)

# ---- SOM ----
if run_som:
    if not HAS_MINISOM:
        st.error("MiniSom não disponível. Instale com: pip install minisom")
    else:
        try:
            with st.spinner("Treinando SOM..."):
                D = X2s_train.shape[1]
                K = int(n_classes)

                # grade aproximada m x n (só para criar o SOM)
                m = int(np.floor(np.sqrt(K)))
                n = int(np.ceil(K / max(m, 1)))

                som = MiniSom(
                    x=m, y=n,
                    input_len=D,
                    sigma=1.0,
                    learning_rate=0.5,
                    neighborhood_function='gaussian',
                    random_seed=0
                )
                som.train_random(X2s_train, num_iteration=2000)

                # ---- wrapper usando SEMPRE o shape real de W ----
                class _SOMWrap:
                    def __init__(self, som):
                        self.som = som
                        W = som.get_weights()          # (y, x, D)
                        y, x, D = W.shape
                        # achata para (K_real, D) sem assumir m,n
                        self.W2 = W.reshape(-1, D).astype(np.float32)

                    def predict(self, Z):
                        # Z: (N, D)
                        # distâncias quadráticas aos protótipos
                        dist2 = ((Z[:, None, :] - self.W2[None, :, :])**2).sum(axis=2)
                        return np.argmin(dist2, axis=1)

                somw = _SOMWrap(som)

                labels_som = predict_streaming_into_labels(
                    model=somw,
                    scaler=scaler,
                    feat_names=features_to_use,
                    shape_3d=shape_3d,
                    chunk_il=16,
                    batch=600_000
                )
                st.session_state['som_labels'] = labels_som

            st.success("SOM concluído.")
        except Exception as e:
            st.exception(e)

# ---- AE + KMeans ----
if run_ae:
    try:
        with st.spinner("Treinando Autoencoder..."):
            D = X2s_train.shape[1]
            Dlat = min(16, max(3, D))
            if HAS_TF:
                inputs = keras.Input(shape=(D,))
                z = keras.layers.Dense(64, activation='relu')(inputs)
                z = keras.layers.Dense(32, activation='relu')(z)
                z = keras.layers.Dense(Dlat, activation='linear', name='z')(z)
                y = keras.layers.Dense(32, activation='relu')(z)
                y = keras.layers.Dense(64, activation='relu')(y)
                outputs = keras.layers.Dense(D, activation='linear')(y)
                ae = keras.Model(inputs, outputs)
                ae.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
                ae.fit(X2s_train, X2s_train, batch_size=2048, epochs=10, verbose=0)
                encoder = keras.Model(inputs, ae.get_layer('z').output)
                class _AEKM:
                    def __init__(self, encoder, km): self.encoder,self.km=encoder,km
                    def predict(self, Z):
                        return self.km.predict(self.encoder.predict(Z,batch_size=4096,verbose=0))
                Z_train=encoder.predict(X2s_train,batch_size=4096,verbose=0)
                km=MiniBatchKMeans(n_clusters=int(n_classes),random_state=0,batch_size=8192,n_init=5)
                km.fit(Z_train if len(Z_train)<=400000 else Z_train[np.random.default_rng(0).choice(len(Z_train),400000,replace=False)])
                aekm=_AEKM(encoder,km)
                ae_backend="TensorFlow/Keras"
            else:
                # fallback real de autoencoder, sem TensorFlow: MLPRegressor com gargalo + KMeans
                aekm=SklearnAEKMeans(n_clusters=int(n_classes),latent_dim=Dlat,random_state=0,max_train=50000,max_iter=35).fit(X2s_train)
                ae_backend="scikit-learn MLP fallback"
            labels_ae = predict_streaming_into_labels(
                model=aekm, scaler=scaler, feat_names=features_to_use,
                shape_3d=shape_3d, chunk_il=16, batch=200_000
            )
            st.session_state['ae_labels'] = labels_ae
        st.success(f"AE+KMeans concluído ({ae_backend}).")
    except Exception as e:
        st.exception(e)

# ===== Visualização das fácies =====
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

def make_discrete_cmap(ncls, name):
    base = plt.get_cmap(name)
    try:
        cols = list(base.colors)
    except Exception:
        cols = base(np.linspace(0, 1, max(ncls, 8)))
    if len(cols) < ncls:
        reps = int(np.ceil(ncls / len(cols)))
        cols = (cols * reps)[:ncls]
    else:
        cols = cols[:ncls]
    return ListedColormap(cols), BoundaryNorm(np.arange(-0.5, ncls + 0.5, 1), ncls)

def _class_counts_streaming(labels, ncls):
    counts=np.zeros(int(ncls),dtype=np.int64)
    for i0 in range(0,labels.shape[0],16):
        v=np.asarray(labels[i0:i0+16]).reshape(-1)
        v=v[(v>=0)&(v<int(ncls))]
        if v.size: counts += np.bincount(v,minlength=int(ncls))[:int(ncls)]
    return counts

def _plot_facies(labels, tag):
    if labels is None:
        return
    valid_max=-1
    for i0 in range(0,labels.shape[0],16):
        vv=np.asarray(labels[i0:i0+16])
        good=vv[vv>=0]
        if good.size: valid_max=max(valid_max,int(good.max()))
    ncls=max(int(n_classes),valid_max+1,1)
    cmap_disc, norm_disc = make_discrete_cmap(ncls, disc_cmap)

    # Inline
    _imshow_with_axes(
        labels[il_idx, :, :].T,
        float(xlines.min()), float(xlines.max()),
        float(times_ms.max()), float(times_ms.min()),
        title=f"{tag} - Inline {int(sel_inline)}", xlabel="Xline", ylabel=_vlabel,
        cmap=cmap_disc, norm=norm_disc, origin='upper', aspect=asp_inline,
        interpolation='nearest', cbar_ticks=np.arange(ncls)
    )
    # Xline
    _imshow_with_axes(
        labels[:, xl_idx, :].T,
        float(inlines.min()), float(inlines.max()),
        float(times_ms.max()), float(times_ms.min()),
        title=f"{tag} - Xline {int(sel_xline)}", xlabel="Inline", ylabel=_vlabel,
        cmap=cmap_disc, norm=norm_disc, origin='upper', aspect=asp_xline,
        interpolation='nearest', cbar_ticks=np.arange(ncls)
    )
    # Time
    _imshow_with_axes(
        labels[:, :, tz_idx],
        float(xlines.min()), float(xlines.max()),
        float(inlines.min()), float(inlines.max()),
        title=f"{tag} - {_vshort} {sel_twt:.1f} {_vunit}", xlabel="Xline", ylabel="Inline",
        cmap=cmap_disc, norm=norm_disc, origin='lower', aspect=asp_time,
        interpolation='nearest', cbar_ticks=np.arange(ncls)
    )

    # Diagnóstico: diferencia "classes globais" de "classes presentes neste slice".
    with st.expander(f"Diagnóstico de ocupação das classes — {tag}", expanded=False):
        cg=_class_counts_streaming(labels,ncls)
        vi=np.asarray(labels[il_idx]).reshape(-1)
        vi=vi[(vi>=0)&(vi<ncls)]
        ci=np.bincount(vi,minlength=ncls)[:ncls] if vi.size else np.zeros(ncls,dtype=int)
        totg=max(int(cg.sum()),1); toti=max(int(ci.sum()),1)
        df=pd.DataFrame({
            "Classe":np.arange(ncls,dtype=int),
            "Voxels no volume":cg,
            "% no volume":100.0*cg/totg,
            f"Voxels inline {int(sel_inline)}":ci,
            "% nesta inline":100.0*ci/toti,
        })
        st.dataframe(df, width='stretch', hide_index=True)
        ng=int((cg>0).sum()); ni=int((ci>0).sum())
        st.caption(f"Classes presentes: {ng}/{ncls} no volume; {ni}/{ncls} nesta inline.")
        if ng==ncls and ni<ncls:
            st.info("O modelo usou todas as classes no volume, mas esta inline contém apenas um subconjunto delas. Isso é normal e não significa que o K-Means tenha sido limitado a duas classes.")
        elif ng<ncls:
            st.warning("Nem todas as classes solicitadas aparecem no volume. Verifique distribuição das features, número de classes e estabilidade do ajuste.")

st.subheader("Mapas de fácies (usam os mesmos sliders de Inline/Xline/eixo vertical)")
_plot_facies(st.session_state.get('km_labels'),  "K-Means (MiniBatch)")
_plot_facies(st.session_state.get('gm_labels'),  "GMM")
_plot_facies(st.session_state.get('som_labels'), "SOM")
_plot_facies(st.session_state.get('ae_labels'),  "AE + KMeans")

st.caption("Observação: voxels inválidos (NaN/Inf) são marcados como -1 e não aparecem nas cores de classes.")

# ============================
# 5) Exportação para Petrel
# ============================
st.header("5) Exportação para Petrel")
st.caption("Exporte atributos, volumes de classes e propriedades de horizonte para reintegração no Petrel.")

_export_vols={}
for _n,_v in st.session_state.get("attrs",{}).items():
    _export_vols[f"Atributo — {_n}"]=_v
for _key,_label in [("km_labels","Fácies — KMeans"),("gm_labels","Fácies — GMM"),("som_labels","Fácies — SOM"),("ae_labels","Fácies — AE+KMeans"),
                    ("gm_maxprob","GMM — Probabilidade máxima"),("gm_entropy","GMM — Entropia normalizada")]:
    if st.session_state.get(_key) is not None:
        _export_vols[_label]=st.session_state[_key].astype(np.float32)

if _export_vols:
    _ev=st.selectbox("Volume a exportar", list(_export_vols.keys()), key="PETREL_EXPORT_VOL")
    _default_out=os.path.join(os.path.dirname(st.session_state.get("segy_path", "")) or os.getcwd(), _ev.replace(" — ","_").replace(" ","_")+".sgy")
    _outpath=st.text_input("Arquivo SEG-Y de saída", value=_default_out, key="PETREL_EXPORT_PATH")
    _template_ok = (
        st.session_state.get("trace_index_grid") is not None and
        st.session_state.get("SEGY_READ_META") is not None and
        os.path.isfile(st.session_state.get("segy_path", ""))
    )
    _use_template = st.checkbox(
        "Preservar exatamente a geometria/headers do SEG-Y original (recomendado para Petrel/HRS e PSDM)",
        value=True, key="PETREL_EXPORT_TEMPLATE", disabled=not _template_ok,
        help="Mantém textual header, trace headers, IL/XL/XY/scalars, origem e amostragem vertical do cubo original. "
             "O resultado SeisFacies substitui apenas as amostras correspondentes ao subvolume carregado."
    )
    if _vdom == "depth":
        st.caption("PSDM: a exportação-template mantém o eixo de profundidade original. Fora da janela vertical classificada, volumes de fácies recebem -1 e atributos recebem NaN.")
    if st.button("Exportar SEG-Y para Petrel/HRS", key="PETREL_EXPORT_SEGY"):
        try:
            if _use_template and _template_ok:
                _is_facies = str(_ev).startswith("Fácies")
                _outside = -1.0 if _is_facies else np.nan
                _rm = st.session_state.get("SEGY_READ_META", {})
                export_volume_segy_from_template(
                    _outpath, _export_vols[_ev],
                    source_segy_path=st.session_state.get("segy_path"),
                    source_trace_indices=st.session_state.get("trace_index_grid"),
                    sample_start_idx=int(_rm.get("sample_start_idx", 0)),
                    outside_value=_outside, value_description=_ev
                )
                st.success(f"SEG-Y exportado preservando headers/eixo vertical do original: {_outpath}")
            else:
                export_volume_segy(
                    _outpath, _export_vols[_ev], inlines, xlines, times_ms,
                    xgrid=st.session_state.get("xgrid"), ygrid=st.session_state.get("ygrid"),
                    value_description=_ev
                )
                st.success(f"SEG-Y exportado pelo modo reconstruído: {_outpath}")
        except Exception as e:
            st.exception(e)

_hnames=list(st.session_state.get("HORIZONS",{}).keys())
if _hnames:
    st.subheader("Propriedades ao longo de horizonte")
    _eh=st.selectbox("Horizonte", _hnames, key="PETREL_PROP_H")
    _poff=st.number_input(f"Offset de amostragem ({_vunit})", value=0.0, step=float(abs(np.nanmedian(np.diff(times_ms)))) if len(times_ms)>1 else 1.0, key="PETREL_PROP_OFF")
    _candidates={}
    for _n,_v in st.session_state.get("attrs",{}).items(): _candidates[f"attr_{_n}"]=_v
    for _key,_label in [("km_labels","facies_KMeans"),("gm_labels","facies_GMM"),("som_labels","facies_SOM"),("ae_labels","facies_AE_KMeans"),
                        ("gm_maxprob","GMM_max_probability"),("gm_entropy","GMM_entropy")]:
        if st.session_state.get(_key) is not None: _candidates[_label]=st.session_state[_key]
    _props=st.multiselect("Propriedades a exportar", list(_candidates.keys()), default=list(_candidates.keys())[:min(4,len(_candidates))], key="PETREL_PROP_SEL")
    if _props:
        _grids={n:sample_volume_on_horizon(_candidates[n], st.session_state["HORIZONS"][_eh], times_ms, _poff) for n in _props}
        _tab=build_horizon_property_table(
            inlines,xlines,st.session_state["HORIZONS"][_eh],_grids,
            xgrid=st.session_state.get("xgrid"),ygrid=st.session_state.get("ygrid"),
            vertical_column=("Depth_m" if _vdom=="depth" else ("TWT_ms" if _vdom=="time" else "Vertical"))
        )
        st.dataframe(_tab.head(20), width='stretch')
        _bytes=_tab.to_csv(sep="\t",index=False,float_format="%.6f").encode("utf-8")
        st.download_button("Baixar tabela ASCII para Petrel", data=_bytes, file_name=f"{_eh}_SeisFacies_properties.txt", mime="text/plain")
