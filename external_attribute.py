"""External co-registered attribute support for SeisFacies v2.5.

The intended use is to bring a property volume generated outside SeisFacies
(e.g. absolute acoustic impedance from Jason/HRS) back into the same IL/XL/
vertical grid used by the seismic-facies workflow.

No resampling is performed here. A mismatched volume is rejected rather than
silently interpolated, because a sub-voxel or one-sample shift can create a
false apparent improvement in classification.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any
import numpy as np


def _as_1d(a, name: str):
    x = np.asarray(a)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} deve ser um vetor 1D não vazio.")
    return x


def _step(axis) -> float:
    a = _as_1d(axis, "eixo vertical").astype(np.float64, copy=False)
    if a.size < 2:
        return 1.0
    return float(np.median(np.diff(a)))


def default_axis_tolerance(axis) -> float:
    """Numerically conservative tolerance in the physical vertical unit."""
    dz = abs(_step(axis))
    return max(1e-3, dz * 1e-4)


def file_fingerprint(path: str, chunk_size: int = 1024 * 1024) -> dict[str, Any]:
    """Cheap provenance record: absolute path, size, mtime and edge SHA-256.

    For multi-GB SEG-Y files a full checksum is needlessly expensive.  We hash
    the first and last 1 MiB plus file size, which is sufficient to detect most
    accidental file substitutions while keeping import interactive.
    """
    ap = os.path.abspath(os.path.expanduser(str(path)))
    st = os.stat(ap)
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("ascii"))
    with open(ap, "rb") as f:
        h.update(f.read(chunk_size))
        if st.st_size > chunk_size:
            f.seek(max(0, st.st_size - chunk_size))
            h.update(f.read(chunk_size))
    return {
        "path": ap,
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "edge_sha256": h.hexdigest(),
    }


def validate_coregistration(
    *,
    primary_shape,
    primary_inlines,
    primary_xlines,
    primary_axis,
    primary_trace_index,
    external_shape,
    external_inlines,
    external_xlines,
    external_axis,
    external_trace_index,
    primary_xgrid=None,
    primary_ygrid=None,
    external_xgrid=None,
    external_ygrid=None,
    axis_tolerance: float | None = None,
    xy_tolerance: float = 5.0,
    strict_xy: bool = False,
) -> dict[str, Any]:
    """Validate voxel-for-voxel compatibility without resampling.

    Hard failures: shape, IL array, XL array, vertical axis, and trace-presence
    mask. XY disagreement is diagnostic by default because some interpretation
    packages do not preserve coordinate headers exactly; set ``strict_xy`` to
    make it a hard failure.
    """
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}

    pshape = tuple(int(v) for v in primary_shape)
    eshape = tuple(int(v) for v in external_shape)
    metrics["primary_shape"] = pshape
    metrics["external_shape"] = eshape
    if pshape != eshape:
        errors.append(f"shape incompatível: principal={pshape}, externo={eshape}")

    pil = _as_1d(primary_inlines, "inlines principais").astype(np.int64, copy=False)
    eil = _as_1d(external_inlines, "inlines externos").astype(np.int64, copy=False)
    pxl = _as_1d(primary_xlines, "xlines principais").astype(np.int64, copy=False)
    exl = _as_1d(external_xlines, "xlines externos").astype(np.int64, copy=False)
    if not np.array_equal(pil, eil):
        errors.append("lista/ordem de inlines difere do volume principal")
    if not np.array_equal(pxl, exl):
        errors.append("lista/ordem de xlines difere do volume principal")

    paz = _as_1d(primary_axis, "eixo principal").astype(np.float64, copy=False)
    eaz = _as_1d(external_axis, "eixo externo").astype(np.float64, copy=False)
    tol = float(default_axis_tolerance(paz) if axis_tolerance is None else axis_tolerance)
    metrics["axis_tolerance"] = tol
    if paz.shape != eaz.shape:
        errors.append(f"número de amostras verticais difere: {paz.size} vs {eaz.size}")
        metrics["max_vertical_axis_difference"] = None
    else:
        diff = np.abs(paz - eaz)
        maxdiff = float(np.nanmax(diff)) if diff.size else 0.0
        metrics["max_vertical_axis_difference"] = maxdiff
        if not np.allclose(paz, eaz, rtol=0.0, atol=tol, equal_nan=False):
            errors.append(
                f"eixo vertical desalinhado: diferença máxima={maxdiff:.6g} "
                f"(tolerância={tol:.6g})"
            )

    pti = np.asarray(primary_trace_index)
    eti = np.asarray(external_trace_index)
    if pti.shape != eti.shape:
        errors.append(f"grade de traços difere: {pti.shape} vs {eti.shape}")
    else:
        pm = pti >= 0
        em = eti >= 0
        mism = int(np.count_nonzero(pm != em))
        metrics["trace_presence_mismatch_bins"] = mism
        if mism:
            errors.append(f"{mism} bins IL/XL têm presença/ausência de traço diferente")

    # XY are a useful independent diagnostic but are not universally preserved
    # by inversion/export packages. Evaluate only common finite bins.
    def _xy_diag(pg, eg, label):
        if pg is None or eg is None:
            return
        pa = np.asarray(pg, dtype=np.float64)
        ea = np.asarray(eg, dtype=np.float64)
        if pa.shape != ea.shape:
            msg = f"grade {label} difere em shape: {pa.shape} vs {ea.shape}"
            (errors if strict_xy else warnings).append(msg)
            return
        valid = np.isfinite(pa) & np.isfinite(ea)
        if pti.shape == pa.shape and eti.shape == ea.shape:
            valid &= (pti >= 0) & (eti >= 0)
        if not np.any(valid):
            warnings.append(f"não há coordenadas {label} finitas em comum para QC")
            return
        d = np.abs(pa[valid] - ea[valid])
        mx = float(np.max(d)); med = float(np.median(d))
        metrics[f"{label.lower()}_median_abs_difference"] = med
        metrics[f"{label.lower()}_max_abs_difference"] = mx
        if mx > float(xy_tolerance):
            msg = (
                f"coordenada {label} difere até {mx:.3f} (mediana {med:.3f}); "
                f"tolerância={float(xy_tolerance):.3f}"
            )
            (errors if strict_xy else warnings).append(msg)

    _xy_diag(primary_xgrid, external_xgrid, "X")
    _xy_diag(primary_ygrid, external_ygrid, "Y")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def format_validation_report(report: dict[str, Any]) -> str:
    """Compact plain-text report for UI and logs."""
    lines = ["OK" if report.get("ok") else "FALHA"]
    for e in report.get("errors", []):
        lines.append(f"ERRO: {e}")
    for w in report.get("warnings", []):
        lines.append(f"AVISO: {w}")
    m = report.get("metrics", {})
    if m.get("max_vertical_axis_difference") is not None:
        lines.append(
            f"QC eixo: max |Δvertical|={m['max_vertical_axis_difference']:.6g}; "
            f"tol={m.get('axis_tolerance', float('nan')):.6g}"
        )
    if "trace_presence_mismatch_bins" in m:
        lines.append(f"QC bins: {m['trace_presence_mismatch_bins']} divergentes")
    return "\n".join(lines)
