"""Disk-backed attribute cache for SeisFacies.

Keeps calculated 3-D attributes between Streamlit reruns and allows users to
calculate attributes in small groups without losing earlier results. Cached
arrays are reopened as NumPy memmaps, reducing resident RAM pressure.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import shutil
import time
from typing import Dict, Tuple, Any
import numpy as np

_MANIFEST = "manifest.json"


def _safe_stem(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._")
    return s[:80] or "volume"


def _jsonable(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, dict): return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_jsonable(x) for x in v]
    return v


def get_cache_dir(segy_path: str, shape, inlines, xlines, times_ms) -> str:
    """Return a dataset-specific cache directory.

    The signature includes file path/mtime, cube shape and axis limits, so a
    different crop of the same SEG-Y does not silently reuse incompatible attrs.
    """
    ap = os.path.abspath(segy_path or "seisfacies_volume")
    try:
        mtime = os.path.getmtime(ap)
    except Exception:
        mtime = None
    def edge(a):
        a = np.asarray(a)
        return [float(a[0]), float(a[-1]), int(a.size)] if a.size else [None,None,0]
    payload = {
        "path": ap, "mtime": mtime, "shape": list(map(int, shape)),
        "il": edge(inlines), "xl": edge(xlines), "t": edge(times_ms),
    }
    sig = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    root_candidate = os.path.join(os.path.dirname(ap) or os.getcwd(), "_seisfacies_cache")
    try:
        os.makedirs(root_candidate, exist_ok=True)
        root = root_candidate
    except Exception:
        root = os.path.join(os.path.expanduser("~"), ".seisfacies_cache")
        os.makedirs(root, exist_ok=True)
    d = os.path.join(root, f"{_safe_stem(os.path.splitext(os.path.basename(ap))[0])}_{sig}")
    os.makedirs(d, exist_ok=True)
    meta_path = os.path.join(d, "dataset.json")
    if not os.path.exists(meta_path):
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    return d


def _manifest_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, _MANIFEST)


def load_manifest(cache_dir: str) -> Dict[str, Any]:
    p = _manifest_path(cache_dir)
    if not os.path.exists(p):
        return {"attributes": {}}
    try:
        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)
        if not isinstance(m, dict): raise ValueError
        m.setdefault("attributes", {})
        return m
    except Exception:
        return {"attributes": {}}


def save_manifest(cache_dir: str, manifest: Dict[str, Any]) -> None:
    tmp = _manifest_path(cache_dir) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jsonable(manifest), f, ensure_ascii=False, indent=2)
    os.replace(tmp, _manifest_path(cache_dir))


def _attr_filename(name: str) -> str:
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
    return f"attr_{digest}.npy"


def save_attribute(cache_dir: str, name: str, array, params=None, version=None):
    """Persist float32 attribute and reopen it read-only as a memmap."""
    os.makedirs(cache_dir, exist_ok=True)
    filename = _attr_filename(name)
    path = os.path.join(cache_dir, filename)
    arr = np.asarray(array, dtype=np.float32)
    np.save(path, arr, allow_pickle=False)
    version = int(version if version is not None else time.time_ns())
    m = load_manifest(cache_dir)
    m["attributes"][name] = {
        "file": filename,
        "shape": list(arr.shape),
        "dtype": "float32",
        "params": _jsonable(params or {}),
        "version": version,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_manifest(cache_dir, m)
    return np.load(path, mmap_mode="r"), version


def load_attributes(cache_dir: str, expected_shape=None) -> Tuple[Dict[str, np.ndarray], Dict[str, int], Dict[str, Any]]:
    m = load_manifest(cache_dir)
    attrs, versions = {}, {}
    for name, meta in list(m.get("attributes", {}).items()):
        p = os.path.join(cache_dir, meta.get("file", ""))
        try:
            a = np.load(p, mmap_mode="r")
            if expected_shape is not None and tuple(a.shape) != tuple(expected_shape):
                continue
            attrs[name] = a
            versions[name] = int(meta.get("version", 0))
        except Exception:
            continue
    return attrs, versions, m


def remove_attribute(cache_dir: str, name: str) -> None:
    m = load_manifest(cache_dir)
    meta = m.get("attributes", {}).pop(name, None)
    if meta:
        try: os.remove(os.path.join(cache_dir, meta.get("file", "")))
        except Exception: pass
        save_manifest(cache_dir, m)


def clear_cache(cache_dir: str) -> None:
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)
