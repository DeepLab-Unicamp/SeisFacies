"""Petrel ↔ SeisFacies bridge utilities.

Designed to be importable without Streamlit.
Core horizon import/mapping/sampling functions depend only on numpy/pandas/scipy.
Template-preserving SEG-Y export has a dependency-free fixed-trace fallback and, when available, can use segyio.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional, Iterable
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ALIASES = {
    "inline": ["inline", "iline", "il", "inl", "inline_3d"],
    "xline": ["xline", "crossline", "xl", "crl", "crossline_3d"],
    "x": ["x", "cdp_x", "easting", "east", "utm_x"],
    "y": ["y", "cdp_y", "northing", "north", "utm_y"],
    "twt": ["twt", "time", "time_ms", "twt_ms", "z", "depth", "depth_m", "md", "value"],
}

@dataclass
class HorizonMapping:
    grid_ms: np.ndarray
    n_input: int
    n_mapped: int
    mapping_mode: str
    distance_median: Optional[float] = None
    distance_p95: Optional[float] = None


def read_horizon_ascii(path_or_buffer, delimiter: Optional[str] = None) -> pd.DataFrame:
    """Read a Petrel-exported horizon ASCII/CSV table.

    Supports comma, semicolon, tab and whitespace-separated text. Lines beginning # are ignored.
    Column names are preserved; unnamed pure numeric files receive c0,c1,... names.
    """
    kwargs = dict(comment="#", engine="python")
    if delimiter is None:
        kwargs["sep"] = None
    else:
        kwargs["sep"] = delimiter
    try:
        df = pd.read_csv(path_or_buffer, **kwargs)
    except Exception:
        # robust fallback for whitespace tables
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        df = pd.read_csv(path_or_buffer, sep=r"\s+", comment="#", engine="python")
    if df.shape[1] == 1:
        # perhaps whitespace data wrongly sniffed
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
            try:
                df2 = pd.read_csv(path_or_buffer, sep=r"\s+", comment="#", engine="python")
                if df2.shape[1] > 1:
                    df = df2
            except Exception:
                pass
    return df.dropna(how="all").reset_index(drop=True)


def infer_horizon_columns(df: pd.DataFrame) -> dict:
    """Infer common Petrel horizon columns by aliases."""
    low = {str(c).strip().lower(): c for c in df.columns}
    out = {}
    for role, names in ALIASES.items():
        for n in names:
            if n in low:
                out[role] = low[n]
                break
    return out


def _nearest_axis_index(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis)
    values = np.asarray(values)
    order = np.argsort(axis)
    sa = axis[order]
    pos = np.searchsorted(sa, values)
    pos = np.clip(pos, 1, len(sa)-1)
    left = sa[pos-1]; right = sa[pos]
    choose_right = np.abs(values-right) < np.abs(values-left)
    idx_sorted = (pos-1) + choose_right.astype(int)
    return order[idx_sorted]


def map_horizon_to_grid(df: pd.DataFrame, inlines: np.ndarray, xlines: np.ndarray,
                        xgrid: Optional[np.ndarray] = None, ygrid: Optional[np.ndarray] = None,
                        inline_col: Optional[str] = None, xline_col: Optional[str] = None,
                        x_col: Optional[str] = None, y_col: Optional[str] = None,
                        twt_col: Optional[str] = None, max_xy_distance: Optional[float] = None) -> HorizonMapping:
    """Map horizon picks to the SeisFacies regular (inline,xline) grid.

    Priority: inline/xline mapping; otherwise XY nearest-neighbour mapping using the SEG-Y coordinate grid.
    Duplicate picks in a bin are averaged. Output preserves the numerical vertical coordinate supplied by the horizon (time or depth); caller is responsible for units.
    """
    inferred = infer_horizon_columns(df)
    inline_col = inline_col or inferred.get("inline")
    xline_col = xline_col or inferred.get("xline")
    x_col = x_col or inferred.get("x")
    y_col = y_col or inferred.get("y")
    twt_col = twt_col or inferred.get("twt")
    if twt_col is None or twt_col not in df:
        raise ValueError("Não foi possível identificar a coluna vertical (TWT/tempo/profundidade) do horizonte.")

    ni, nx = len(inlines), len(xlines)
    sums = np.zeros((ni, nx), dtype=np.float64)
    counts = np.zeros((ni, nx), dtype=np.int32)
    vals = pd.to_numeric(df[twt_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(vals)
    dists = None

    if inline_col in df.columns and xline_col in df.columns:
        ilv = pd.to_numeric(df[inline_col], errors="coerce").to_numpy(float)
        xlv = pd.to_numeric(df[xline_col], errors="coerce").to_numpy(float)
        valid &= np.isfinite(ilv) & np.isfinite(xlv)
        ii = _nearest_axis_index(np.asarray(inlines, float), ilv[valid])
        jj = _nearest_axis_index(np.asarray(xlines, float), xlv[valid])
        vv = vals[valid]
        mode = "inline/xline"
    elif x_col in df.columns and y_col in df.columns and xgrid is not None and ygrid is not None:
        xv = pd.to_numeric(df[x_col], errors="coerce").to_numpy(float)
        yv = pd.to_numeric(df[y_col], errors="coerce").to_numpy(float)
        valid &= np.isfinite(xv) & np.isfinite(yv)
        gx = np.asarray(xgrid, float); gy = np.asarray(ygrid, float)
        gvalid = np.isfinite(gx) & np.isfinite(gy)
        pts = np.c_[gx[gvalid], gy[gvalid]]
        flat_indices = np.flatnonzero(gvalid)
        tree = cKDTree(pts)
        dists, ind = tree.query(np.c_[xv[valid], yv[valid]], k=1)
        flat = flat_indices[ind]
        ii, jj = np.unravel_index(flat, gx.shape)
        vv = vals[valid]
        if max_xy_distance is not None:
            keep = dists <= float(max_xy_distance)
            ii, jj, vv, dists = ii[keep], jj[keep], vv[keep], dists[keep]
        mode = "XY nearest"
    else:
        raise ValueError("Horizonte precisa conter Inline+Xline ou X+Y (com xgrid/ygrid carregados).")

    np.add.at(sums, (ii, jj), vv)
    np.add.at(counts, (ii, jj), 1)
    grid = np.full((ni, nx), np.nan, dtype=np.float32)
    m = counts > 0
    grid[m] = (sums[m] / counts[m]).astype(np.float32)
    return HorizonMapping(
        grid_ms=grid, n_input=int(len(df)), n_mapped=int(len(vv)), mapping_mode=mode,
        distance_median=(float(np.nanmedian(dists)) if dists is not None and len(dists) else None),
        distance_p95=(float(np.nanpercentile(dists,95)) if dists is not None and len(dists) else None)
    )


def horizon_sample_indices(horizon_ms: np.ndarray, times_ms: np.ndarray, offset_ms: float = 0.0) -> np.ndarray:
    """Nearest seismic sample index for each valid horizon cell; -1 for invalid/outside."""
    h = np.asarray(horizon_ms, float) + float(offset_ms)
    t = np.asarray(times_ms, float)
    out = np.full(h.shape, -1, dtype=np.int32)
    valid = np.isfinite(h) & (h >= np.nanmin(t)) & (h <= np.nanmax(t))
    if valid.any():
        out[valid] = _nearest_axis_index(t, h[valid])
    return out


def sample_volume_on_horizon(volume: np.ndarray, horizon_ms: np.ndarray, times_ms: np.ndarray,
                             offset_ms: float = 0.0) -> np.ndarray:
    """Sample a 3D (IL,XL,T) volume on H(x,y)+offset."""
    vol = np.asarray(volume)
    idx = horizon_sample_indices(horizon_ms, times_ms, offset_ms)
    if vol.shape[:2] != idx.shape:
        raise ValueError("Volume e horizonte possuem geometrias IL/XL incompatíveis.")
    out = np.full(idx.shape, np.nan, dtype=np.float32)
    ii,jj = np.where(idx >= 0)
    out[ii,jj] = vol[ii,jj,idx[ii,jj]].astype(np.float32)
    return out


def make_stratigraphic_mask(times_ms: np.ndarray, top_ms: np.ndarray,
                            base_ms: Optional[np.ndarray] = None,
                            half_window_ms: Optional[float] = None) -> np.ndarray:
    """Create (IL,XL,T) mask between top/base or within ±half_window around one horizon."""
    t = np.asarray(times_ms, float)[None,None,:]
    top = np.asarray(top_ms, float)[:,:,None]
    valid_top = np.isfinite(top)
    if base_ms is not None:
        base = np.asarray(base_ms, float)[:,:,None]
        lo = np.minimum(top, base); hi = np.maximum(top, base)
        return valid_top & np.isfinite(base) & (t >= lo) & (t <= hi)
    if half_window_ms is None:
        raise ValueError("Forneça base_ms ou half_window_ms.")
    return valid_top & (np.abs(t-top) <= float(half_window_ms))


def build_horizon_property_table(inlines, xlines, horizon_ms, property_grids: dict,
                                 xgrid=None, ygrid=None, drop_invalid_horizon=True,
                                 vertical_column: str = "TWT_ms") -> pd.DataFrame:
    """Build Petrel-friendly table with Inline/Xline/X/Y/vertical coordinate and surface properties.

    ``vertical_column`` may be ``TWT_ms`` for time-domain data or ``Depth_m`` for PSDM.
    The historical argument name ``horizon_ms`` is kept for backward compatibility; values are
    treated generically as the vertical coordinate.
    """
    il2, xl2 = np.meshgrid(np.asarray(inlines), np.asarray(xlines), indexing="ij")
    vcol = str(vertical_column or "Vertical")
    d = {"Inline": il2.ravel(), "Xline": xl2.ravel(), vcol: np.asarray(horizon_ms).ravel()}
    if xgrid is not None: d["X"] = np.asarray(xgrid).ravel()
    if ygrid is not None: d["Y"] = np.asarray(ygrid).ravel()
    for name, grid in property_grids.items():
        arr=np.asarray(grid)
        if arr.shape != np.asarray(horizon_ms).shape:
            raise ValueError(f"Propriedade '{name}' não tem a mesma forma do horizonte.")
        d[str(name)] = arr.ravel()
    out = pd.DataFrame(d)
    if drop_invalid_horizon:
        out = out[np.isfinite(out[vcol])].copy()
    return out.reset_index(drop=True)


def write_petrel_ascii(df: pd.DataFrame, path: str, sep: str = "\t") -> str:
    df.to_csv(path, sep=sep, index=False, float_format="%.6f")
    return path


def _write_i16_be(buf: bytearray, offset0: int, value: int):
    import struct
    struct.pack_into('>h', buf, offset0, int(value))

def _write_u16_be(buf: bytearray, offset0: int, value: int):
    import struct
    struct.pack_into('>H', buf, offset0, int(value))

def _write_i32_be(buf: bytearray, offset0: int, value: int):
    import struct
    struct.pack_into('>i', buf, offset0, int(value))

def _normalize_xy_grid(xgrid, ygrid, inlines, xlines):
    """Converte coordenadas X/Y por traço em grades 2D (IL, XL)."""
    if xgrid is None or ygrid is None:
        return None, None

    x = np.asarray(xgrid, dtype=float)
    y = np.asarray(ygrid, dtype=float)

    ni = len(inlines)
    nx = len(xlines)

    # Já estão no formato correto
    if x.shape == (ni, nx) and y.shape == (ni, nx):
        return x, y

    # Coordenadas 1D: uma coordenada por traço
    if x.ndim == 1 and y.ndim == 1:
        ntr = ni * nx

        if len(x) != ntr or len(y) != ntr:
            raise ValueError(
                f"Coordenadas X/Y possuem {len(x)} traços, "
                f"mas o volume possui {ntr} ({ni} IL × {nx} XL)."
            )

        return x.reshape(ni, nx), y.reshape(ni, nx)

    raise ValueError(
        f"Formato de xgrid/ygrid incompatível: "
        f"xgrid={x.shape}, ygrid={y.shape}; "
        f"esperado {(ni, nx)} ou arrays 1D com {ni*nx} elementos."
    )

def _export_volume_segy_minimal(output_path: str, volume: np.ndarray, inlines: np.ndarray, xlines: np.ndarray,
                       times_ms: np.ndarray, xgrid: Optional[np.ndarray] = None, ygrid: Optional[np.ndarray] = None,
                       scalar: int = 1, value_description: str = "SeisFacies result") -> str:
    """Dependency-free SEG-Y Rev1 writer (IEEE float32, big endian), intended as robust fallback."""
    import struct
    vol=np.asarray(volume,dtype=np.float32)
    ni,nx,nt=vol.shape
    
    xgrid, ygrid = _normalize_xy_grid(xgrid, ygrid, inlines, xlines)
    
    if (ni,nx)!=(len(inlines),len(xlines)) or nt!=len(times_ms):
        raise ValueError("Dimensões do volume incompatíveis com eixos IL/XL/TWT.")
    dt_ms=float(np.median(np.diff(times_ms))) if len(times_ms)>1 else 1.0
    dt_us=max(1,min(65535,int(round(dt_ms*1000.0))))
    if nt>65535: raise ValueError('SEG-Y fallback writer supports at most 65535 samples/trace.')
    # 3200-byte ASCII textual header, 40 x 80 chars
    lines=[]
    for i in range(40):
        if i==0: txt='C01 SEISFACIES EXPORT'
        elif i==1: txt=f'C02 {value_description}'
        elif i==2: txt='C03 IEEE FLOAT32; INLINE/XLINE AND CDP_X/CDP_Y HEADERS'
        else: txt=f'C{i+1:02d}'
        lines.append(txt[:80].ljust(80))
    text=''.join(lines).encode('ascii','replace')
    # 400-byte binary header
    bh=bytearray(400)
    _write_u16_be(bh,16,dt_us)      # bytes 3217-3218
    _write_u16_be(bh,20,nt)         # bytes 3221-3222
    _write_u16_be(bh,24,5)          # IEEE 4-byte float
    _write_u16_be(bh,300,0x0100)    # SEG-Y revision 1.0
    _write_u16_be(bh,302,1)         # fixed length trace flag
    _write_u16_be(bh,304,0)         # no extended textual headers
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.',exist_ok=True)
    with open(output_path,'wb') as f:
        f.write(text); f.write(bh)
        tr=0
        for i,il in enumerate(inlines):
            for j,xl in enumerate(xlines):
                th=bytearray(240)
                _write_i32_be(th,0,tr+1)       # trace sequence line
                _write_i32_be(th,4,tr+1)       # trace sequence file
                _write_i16_be(th,70,int(scalar) if scalar!=0 else 1) # coord scalar bytes 71-72
                if xgrid is not None and ygrid is not None and np.isfinite(xgrid[i,j]) and np.isfinite(ygrid[i,j]):
                    _write_i32_be(th,180,int(round(float(xgrid[i,j])*scalar))) # CDP_X bytes 181-184
                    _write_i32_be(th,184,int(round(float(ygrid[i,j])*scalar))) # CDP_Y bytes 185-188
                _write_i32_be(th,188,int(il))  # inline bytes 189-192
                _write_i32_be(th,192,int(xl))  # crossline bytes 193-196
                _write_u16_be(th,114,nt)       # ns bytes 115-116
                _write_u16_be(th,116,dt_us)    # dt bytes 117-118
                f.write(th)
                arr=np.nan_to_num(vol[i,j,:],nan=0.0,posinf=0.0,neginf=0.0).astype('>f4',copy=False)
                f.write(arr.tobytes(order='C'))
                tr+=1
    return output_path


def export_volume_segy(output_path: str, volume: np.ndarray, inlines: np.ndarray, xlines: np.ndarray,
                       times_ms: np.ndarray, xgrid: Optional[np.ndarray] = None, ygrid: Optional[np.ndarray] = None,
                       scalar: int = 1, value_description: str = "SeisFacies result") -> str:

    vol = np.asarray(volume, dtype=np.float32)
    ni, nx, nt = vol.shape

    # Converte X/Y de 1D (um valor por traço) para 2D (IL, XL)
    xgrid, ygrid = _normalize_xy_grid(
        xgrid, ygrid, inlines, xlines
    )

    if (ni, nx) != (len(inlines), len(xlines)) or nt != len(times_ms):
        raise ValueError("Dimensões do volume incompatíveis com eixos IL/XL/TWT.")
    try:
        import segyio
    except Exception:
        return _export_volume_segy_minimal(output_path,vol,inlines,xlines,times_ms,xgrid,ygrid,scalar,value_description)
    dt_ms=float(np.median(np.diff(times_ms))) if len(times_ms)>1 else 1.0
    spec=segyio.spec()
    spec.sorting=segyio.TraceSortingFormat.INLINE_SORTING
    spec.format=segyio.SegySampleFormat.IEEE_FLOAT_4_BYTE
    spec.samples=np.asarray(times_ms,dtype=float)
    spec.tracecount=ni*nx
    with segyio.create(output_path,spec) as f:
        try:
            f.text[0]=segyio.tools.create_text_header({1:"C01 SEISFACIES EXPORT",2:f"C02 {value_description}"})
        except Exception: pass
        f.bin[segyio.BinField.Interval]=int(round(dt_ms*1000.0))
        tr=0
        for i,il in enumerate(inlines):
            for j,xl in enumerate(xlines):
                f.trace[tr]=np.nan_to_num(vol[i,j,:],nan=0.0,posinf=0.0,neginf=0.0)
                hdr={segyio.TraceField.INLINE_3D:int(il),segyio.TraceField.CROSSLINE_3D:int(xl)}
                if xgrid is not None and ygrid is not None and np.isfinite(xgrid[i,j]) and np.isfinite(ygrid[i,j]):
                    hdr[segyio.TraceField.CDP_X]=int(round(float(xgrid[i,j])*scalar))
                    hdr[segyio.TraceField.CDP_Y]=int(round(float(ygrid[i,j])*scalar))
                    try: hdr[segyio.TraceField.SourceGroupScalar]=int(scalar)
                    except Exception: pass
                f.header[tr]=hdr; tr+=1
        f.flush()
    return output_path


# ============================================================================
# Template-preserving SEG-Y export (v2.3)
# ============================================================================

def _read_i16_be_bytes(buf: bytes, offset0: int) -> int:
    import struct
    return int(struct.unpack_from('>h', buf, offset0)[0])


def _read_u16_be_bytes(buf: bytes, offset0: int) -> int:
    import struct
    return int(struct.unpack_from('>H', buf, offset0)[0])


def _segy_sample_size_bytes(format_code: int) -> int:
    # Common SEG-Y Rev1/Rev2 sample formats. We only need the byte size to seek to trace headers.
    sizes = {
        1: 4,   # IBM float
        2: 4,   # int32
        3: 2,   # int16
        5: 4,   # IEEE float32
        6: 8,   # IEEE float64
        7: 3,   # int24
        8: 1,   # int8
        9: 8,   # int64
        10: 4,  # uint32
        11: 2,  # uint16
        12: 8,  # uint64
        15: 3,  # uint24
        16: 1,  # uint8
    }
    if int(format_code) not in sizes:
        raise ValueError(f"Formato SEG-Y {format_code} não suportado pelo exportador-template sem segyio.")
    return sizes[int(format_code)]


def inspect_segy_fixed_layout(source_segy_path: str) -> dict:
    """Inspect the fixed-trace physical layout of a SEG-Y without decoding samples.

    This is intentionally low-level so it can be tested even when segyio is unavailable.
    It returns the original textual/binary-header layout, sample count/format and trace count.
    """
    import os, struct
    size = os.path.getsize(source_segy_path)
    if size < 3600:
        raise ValueError("Arquivo muito pequeno para ser um SEG-Y válido.")
    with open(source_segy_path, 'rb') as fh:
        text = fh.read(3200)
        bh = fh.read(400)
    if len(text) != 3200 or len(bh) != 400:
        raise ValueError("Cabeçalhos SEG-Y incompletos.")
    interval_raw = _read_u16_be_bytes(bh, 16)
    ns = _read_u16_be_bytes(bh, 20)
    fmt = _read_u16_be_bytes(bh, 24)
    fixed_flag = _read_u16_be_bytes(bh, 302)
    ext_headers = _read_i16_be_bytes(bh, 304)
    if ext_headers < 0:
        raise ValueError(
            "SEG-Y usa número variável/desconhecido de headers textuais estendidos; "
            "use o caminho com segyio para exportação-template."
        )
    sample_size = _segy_sample_size_bytes(fmt)
    data_start = 3600 + 3200 * ext_headers
    trace_size = 240 + ns * sample_size
    if ns <= 0 or trace_size <= 240:
        raise ValueError("Número de amostras por traço inválido no binary header.")
    payload = size - data_start
    if payload < 0 or payload % trace_size != 0:
        raise ValueError(
            "O arquivo não parece ter traços de comprimento fixo compatíveis com o binary header. "
            "Use o exportador-template com segyio."
        )
    ntr = payload // trace_size
    return dict(
        file_size=size, textual_header=text, binary_header=bh,
        sample_interval_raw=interval_raw, samples_per_trace=ns,
        sample_format=fmt, sample_size_bytes=sample_size,
        fixed_length_flag=fixed_flag, extended_text_headers=ext_headers,
        data_start=data_start, trace_size=trace_size, trace_count=int(ntr),
    )


def _valid_template_trace_cells(source_trace_indices: np.ndarray, volume_shape_2d) -> list:
    idx = np.asarray(source_trace_indices)
    if idx.shape != tuple(volume_shape_2d):
        raise ValueError(
            f"trace_index_grid tem forma {idx.shape}, mas o volume exige {tuple(volume_shape_2d)}."
        )
    cells = []
    for i in range(idx.shape[0]):
        for j in range(idx.shape[1]):
            tid = int(idx[i, j])
            if tid >= 0:
                cells.append((tid, i, j))
    cells.sort(key=lambda x: x[0])  # preserve original trace/acquisition order
    if not cells:
        raise ValueError("Nenhum traço de origem válido no trace_index_grid.")
    return cells


def _export_volume_template_raw(output_path: str, volume: np.ndarray, source_segy_path: str,
                                source_trace_indices: np.ndarray, sample_start_idx: int = 0,
                                outside_value: float = np.nan, value_description: str = "SeisFacies result") -> str:
    """Write a new IEEE-float SEG-Y while copying source text/binary/trace headers.

    The output keeps the *full original vertical sampling* and inserts the classified/attribute
    subvolume at ``sample_start_idx``. Samples outside the loaded vertical window receive
    ``outside_value``. This prevents resetting a PSDM cube to zero depth and preserves every
    original trace-header byte (IL/XL/XY/scalars/delay/etc.).
    """
    import os, struct
    meta = inspect_segy_fixed_layout(source_segy_path)
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError("volume deve ser 3D (IL, XL, vertical).")
    ni, nx, nt = vol.shape
    s0 = int(sample_start_idx)
    ns_src = int(meta['samples_per_trace'])
    if s0 < 0 or s0 + nt > ns_src:
        raise ValueError(
            f"Janela vertical [{s0}, {s0+nt}) incompatível com {ns_src} amostras do SEG-Y original."
        )
    cells = _valid_template_trace_cells(source_trace_indices, (ni, nx))
    if max(t[0] for t in cells) >= meta['trace_count']:
        raise ValueError("trace_index_grid contém índice acima do número de traços do SEG-Y original.")

    # Copy textual header and all extended textual headers verbatim; copy binary header and
    # modify ONLY the sample format code to IEEE float32 (5), since SeisFacies outputs floats.
    with open(source_segy_path, 'rb') as src:
        prefix = src.read(meta['data_start'])
    out_prefix = bytearray(prefix)
    struct.pack_into('>H', out_prefix, 3200 + 24, 5)  # binary bytes 3225-3226

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    with open(source_segy_path, 'rb') as src, open(output_path, 'wb') as dst:
        dst.write(out_prefix)
        for src_tid, i, j in cells:
            src_off = meta['data_start'] + src_tid * meta['trace_size']
            src.seek(src_off)
            th = src.read(240)
            if len(th) != 240:
                raise IOError(f"Trace header incompleto no traço {src_tid}.")
            # Preserve the entire trace header byte-for-byte. Because the output keeps the
            # original ns and vertical extent, no delay/ns/dt field needs reconstruction.
            dst.write(th)
            arr = np.full(ns_src, np.float32(outside_value), dtype=np.float32)
            arr[s0:s0+nt] = np.asarray(vol[i, j, :], dtype=np.float32)
            dst.write(arr.astype('>f4', copy=False).tobytes(order='C'))
    return output_path


def _export_volume_template_segyio(output_path: str, volume: np.ndarray, source_segy_path: str,
                                   source_trace_indices: np.ndarray, sample_start_idx: int = 0,
                                   outside_value: float = np.nan, value_description: str = "SeisFacies result") -> str:
    """segyio implementation of template-preserving export; supports source headers robustly."""
    import segyio
    vol = np.asarray(volume, dtype=np.float32)
    ni, nx, nt = vol.shape
    cells = _valid_template_trace_cells(source_trace_indices, (ni, nx))
    s0 = int(sample_start_idx)
    with segyio.open(source_segy_path, 'r', ignore_geometry=True) as src:
        ns_src = len(src.samples)
        if s0 < 0 or s0 + nt > ns_src:
            raise ValueError(
                f"Janela vertical [{s0}, {s0+nt}) incompatível com {ns_src} amostras do SEG-Y original."
            )
        spec = segyio.spec()
        try:
            spec.sorting = src.sorting
        except Exception:
            spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
        spec.format = segyio.SegySampleFormat.IEEE_FLOAT_4_BYTE
        spec.samples = np.asarray(src.samples, dtype=float)  # exact original vertical axis
        spec.tracecount = len(cells)
        try:
            spec.ext_headers = int(src.ext_headers)
        except Exception:
            pass
        with segyio.create(output_path, spec) as dst:
            # Preserve textual headers (including PSDM/domain information) verbatim.
            try:
                for k in range(len(src.text)):
                    dst.text[k] = src.text[k]
            except Exception:
                try:
                    dst.text[0] = src.text[0]
                except Exception:
                    pass
            # Preserve binary header fields, changing only output sample format if required.
            try:
                dst.bin.update(dict(src.bin))
            except Exception:
                pass
            try:
                dst.bin[segyio.BinField.Format] = int(segyio.SegySampleFormat.IEEE_FLOAT_4_BYTE)
            except Exception:
                pass
            for out_tid, (src_tid, i, j) in enumerate(cells):
                dst.header[out_tid] = dict(src.header[src_tid])
                arr = np.full(ns_src, np.float32(outside_value), dtype=np.float32)
                arr[s0:s0+nt] = np.asarray(vol[i, j, :], dtype=np.float32)
                dst.trace[out_tid] = arr
            dst.flush()
    return output_path


def export_volume_segy_from_template(output_path: str, volume: np.ndarray, source_segy_path: str,
                                     source_trace_indices: np.ndarray, sample_start_idx: int = 0,
                                     outside_value: float = np.nan,
                                     value_description: str = "SeisFacies result") -> str:
    """Export SeisFacies result using the original SEG-Y as a geometry/header template.

    This is the preferred Petrel/Hampson-Russell export for PSDM and non-standard headers.
    It preserves the original textual header, vertical extent, trace headers and trace order,
    instead of reconstructing IL/XL/XY and resetting the vertical coordinate to zero.
    """
    if os.path.abspath(output_path) == os.path.abspath(source_segy_path):
        raise ValueError("O arquivo de saída não pode sobrescrever o SEG-Y original.")
    try:
        import segyio  # noqa: F401
        return _export_volume_template_segyio(
            output_path, volume, source_segy_path, source_trace_indices,
            sample_start_idx=sample_start_idx, outside_value=outside_value,
            value_description=value_description,
        )
    except ImportError:
        return _export_volume_template_raw(
            output_path, volume, source_segy_path, source_trace_indices,
            sample_start_idx=sample_start_idx, outside_value=outside_value,
            value_description=value_description,
        )
