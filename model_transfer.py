"""Persist fitted K-Means/GMM and apply them to independent seismic subvolumes.

No Streamlit dependency. Every prediction on region B uses exactly the scaler and
fitted cluster parameters from region A; model.fit / scaler.fit are NEVER invoked.

IMPORTANT: joblib uses pickle. Only load a bundle produced by a trusted source.
"""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from dataclasses import dataclass
from typing import Mapping

import joblib
import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

BUNDLE_VERSION = 1


def _primitive(value):
    """Safely normalize parameter dictionaries to stable, comparable values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _primitive(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_primitive(v) for v in value]
    if isinstance(value, np.ndarray):
        return _primitive(value.tolist())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def normalized_attribute_parameters(params: Mapping | None):
    """Ignore area-specific file provenance, preserve processing parameters.

    For external co-registered SEG-Y attributes the source filename must naturally
    differ between areas A and B. Their type remains part of the contract.
    """
    out = {}
    for name, value in (params or {}).items():
        val = dict(value or {})
        if val.get("kind") == "external_coregistered_segy":
            out[str(name)] = {"kind": "external_coregistered_segy"}
        else:
            out[str(name)] = _primitive(val)
    return out


def _kind(model):
    if isinstance(model, (MiniBatchKMeans, KMeans)):
        return "kmeans"
    if isinstance(model, GaussianMixture):
        return "gmm"
    raise TypeError("A transferência v2.6 aceita apenas K-Means ou GMM ajustados.")


def _expected_dimensions(bundle):
    model, scaler = bundle["model"], bundle["scaler"]
    d = len(bundle["feature_names"])
    if not isinstance(scaler, StandardScaler):
        raise ValueError("Normalizador inválido: esperado StandardScaler ajustado na área A.")
    if not hasattr(scaler, "mean_") or len(scaler.mean_) != d:
        raise ValueError("Normalizador não foi ajustado ou possui dimensões incorretas.")
    if _kind(model) != bundle["method"]:
        raise ValueError("Tipo do modelo não corresponde ao metadado de treinamento.")
    if bundle["method"] == "kmeans":
        if not hasattr(model, "cluster_centers_") or model.cluster_centers_.shape[1] != d:
            raise ValueError("Centroides incompatíveis com os atributos salvos.")
    else:
        if not hasattr(model, "means_") or model.means_.shape[1] != d:
            raise ValueError("GMM não ajustado ou com número de atributos incorreto.")


def make_model_package(
    model,
    scaler,
    feature_names,
    feature_parameters,
    *,
    vertical_domain: str,
    vertical_unit: str,
    vertical_step: float,
    train_scaled: np.ndarray,
    training_area: Mapping | None = None,
    note: str = "",
):
    """Build a validated bundle from a fitted model and A's standardized sample."""
    method = _kind(model)
    names = [str(v) for v in feature_names]
    if not names or len(set(names)) != len(names):
        raise ValueError("Informe atributos únicos, na mesma ordem usada durante treinamento.")
    if not np.isfinite(vertical_step) or float(vertical_step) <= 0:
        raise ValueError("Incremento vertical inválido.")
    X = np.asarray(train_scaled, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(names) or not len(X) or not np.isfinite(X).all():
        raise ValueError("Amostra padronizada de treinamento inválida.")
    if method == "kmeans":
        distances = np.min(model.transform(X), axis=1)
        diagnostics = {
            "metric": "euclidean_distance_to_nearest_centroid_in_A_scaler_space",
            "p95": float(np.quantile(distances, 0.95)),
            "p99": float(np.quantile(distances, 0.99)),
        }
        k = int(model.n_clusters)
    else:
        log_scores = model.score_samples(X)
        diagnostics = {
            "metric": "mixture_log_density_in_A_scaler_space",
            "p01": float(np.quantile(log_scores, 0.01)),
            "p05": float(np.quantile(log_scores, 0.05)),
        }
        k = int(model.n_components)
    if X.shape[0] > 0 and k > len(X):
        raise ValueError("Mais classes do que amostras de treinamento.")
    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "method": method,
        "n_classes": k,
        "model": model,
        "scaler": scaler,
        "feature_names": names,
        "feature_parameters": normalized_attribute_parameters(feature_parameters),
        "vertical_domain": str(vertical_domain).lower(),
        "vertical_unit": str(vertical_unit).lower(),
        "vertical_step": float(vertical_step),
        "training_area": _primitive(dict(training_area or {})),
        "training_sample_count": int(len(X)),
        "sklearn_version": str(sklearn.__version__),
        "distance_reference": diagnostics,
        "note": str(note),
        "class_convention": {"internal": "-1=invalid, 0..K-1=classes", "display_segy": "0=NoData, 1..K=classes"},
    }
    _validate_structure(bundle)
    return bundle


def _validate_structure(bundle):
    if not isinstance(bundle, dict) or bundle.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError("Arquivo não corresponde à versão de modelo transferível do SeisFacies.")
    if bundle.get("method") not in ("kmeans", "gmm"):
        raise ValueError("Modelo transferível desconhecido.")
    if len(bundle.get("feature_names", [])) != len(set(bundle.get("feature_names", []))):
        raise ValueError("Lista de atributos contém nomes duplicados.")
    _expected_dimensions(bundle)
    if bundle["n_classes"] != (bundle["model"].n_clusters if bundle["method"] == "kmeans" else bundle["model"].n_components):
        raise ValueError("Número de classes não corresponde ao modelo salvo.")
    return bundle


def save_model_package(path, bundle):
    """Save atomically as joblib; avoid a truncated model if storage fails."""
    _validate_structure(bundle)
    path = os.path.abspath(os.fspath(path))
    if not path.lower().endswith(".joblib"):
        raise ValueError("Use extensão .joblib para o modelo de transferência.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".seisfacies_model_", suffix=".joblib", dir=os.path.dirname(path))
    os.close(fd)
    try:
        joblib.dump(bundle, tmp, compress=3)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_model_package(path):
    """Load ONLY trusted, locally created model bundles (joblib executes pickle)."""
    path = os.fspath(path)
    if not path.lower().endswith(".joblib"):
        raise ValueError("O arquivo precisa ter extensão .joblib.")
    obj = joblib.load(path)  # SECURITY: load only trusted files
    _validate_structure(obj)
    original = obj.get("sklearn_version", "unknown")
    if original != sklearn.__version__:
        warnings.warn(
            f"Modelo treinado em scikit-learn {original}; ambiente atual {sklearn.__version__}. "
            "A compatibilidade não é garantida. Prefira usar a mesma versão.", UserWarning,
            stacklevel=2,
        )
    return obj


def model_summary(bundle):
    _validate_structure(bundle)
    return {
        "method": bundle["method"],
        "classes": bundle["n_classes"],
        "features_in_order": list(bundle["feature_names"]),
        "parameters": bundle["feature_parameters"],
        "training_area": bundle.get("training_area", {}),
        "vertical_domain": bundle["vertical_domain"],
        "vertical_unit": bundle["vertical_unit"],
        "vertical_step": bundle["vertical_step"],
        "train_sample_count": bundle["training_sample_count"],
        "sklearn_version": bundle["sklearn_version"],
        "ood_reference": bundle["distance_reference"],
        "classes_exported": bundle["class_convention"]["display_segy"],
    }


def validate_target(bundle, target_attributes: Mapping, applied_parameters: Mapping, *,
                    vertical_domain: str, vertical_unit: str, vertical_step: float,
                    require_all_params: bool = True):
    """Preflight B, returning messages; never fits any transformer on B.

    Spatial coordinates and starting depth CAN differ: A and B are different areas.
    The vertical sample interval, feature meanings, order and parameters CANNOT.
    """
    _validate_structure(bundle)
    errors, warnings_ = [], []
    names = bundle["feature_names"]
    available = list(target_attributes.keys())
    missing = [n for n in names if n not in target_attributes]
    if missing:
        errors.append("Atributos ausentes na área B: " + ", ".join(missing))
    shapes = []
    for n in names:
        if n in target_attributes:
            a = target_attributes[n]
            if getattr(a, "ndim", None) != 3:
                errors.append(f"{n}: esperado um volume 3D.")
            else:
                shapes.append(tuple(a.shape))
    if len(set(shapes)) > 1:
        errors.append("Os atributos da área B não possuem a mesma geometria 3D.")
    if str(vertical_domain).lower() != bundle["vertical_domain"]:
        errors.append("Domínio vertical incompatível: A=" + bundle["vertical_domain"] + ", B=" + str(vertical_domain))
    if str(vertical_unit).lower() != bundle["vertical_unit"]:
        errors.append("Unidade vertical incompatível: A=" + bundle["vertical_unit"] + ", B=" + str(vertical_unit))
    if not np.isclose(vertical_step, bundle["vertical_step"], rtol=1e-5, atol=1e-6):
        errors.append(f"Incremento vertical diferente: A={bundle['vertical_step']}, B={vertical_step}.")
    applied = normalized_attribute_parameters(applied_parameters)
    expected = bundle["feature_parameters"]
    for n in names:
        if n not in available:
            continue
        if n not in applied:
            if require_all_params:
                errors.append(f"Sem rastreio dos parâmetros efetivamente calculados para '{n}'.")
            else:
                warnings_.append(f"Parâmetros não verificáveis para '{n}'.")
        elif applied[n] != expected.get(n, {}):
            errors.append(f"Parâmetros de '{n}' diferentes entre A e B. A={expected.get(n,{})}, B={applied[n]}")
    if shapes and shapes[0][0] * shapes[0][1] * shapes[0][2] == 0:
        errors.append("Volume de destino vazio.")
    return {"ok": not errors, "errors": errors, "warnings": warnings_, "feature_names": names, "shape": shapes[0] if shapes else None}


def _alloc_output(name, shape, dtype, fill, output_dir=None):
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        p = os.path.join(output_dir, f"transfer_{name}.npy")
        arr = np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=shape)
    else:
        arr = np.empty(shape, dtype=dtype)
    arr[:] = fill
    return arr


def apply_saved_model(bundle, target_attributes: Mapping, *, mask=None,
                      chunk_il=8, batch_size=200_000, output_dir=None,
                      store_quality=True, max_chunk_mib=80):
    """Predict B in chunks; use ONLY the saved A model and A scaler.

    Important: preflight feature names/params/units separately via validate_target.
    Internal labels use -1 for invalid, 0..K-1 for classes. Existing SEG-Y
    exporter maps these to 0=NoData, 1..K=classes automatically.
    """
    _validate_structure(bundle)
    names=bundle["feature_names"]
    if any(n not in target_attributes for n in names):
        raise ValueError("Faltam atributos requeridos pelo modelo para classificar B.")
    shape=tuple(target_attributes[names[0]].shape)
    if len(shape)!=3 or any(tuple(target_attributes[n].shape)!=shape for n in names):
        raise ValueError("Geometrias de atributos incompatíveis na área B.")
    if mask is not None and tuple(mask.shape)!=shape:
        raise ValueError("Máscara estratigráfica incompatível com o cubo da área B.")
    # Constrain the temporary 4-D feature slab. A full SEAP inline may itself
    # contain millions of float32 values; default chunk_il=8 could exceed RAM.
    bytes_per_il=max(1,shape[1]*shape[2]*len(names)*np.dtype("float32").itemsize)
    budget_il=max(1,int(max_chunk_mib*1024*1024)//bytes_per_il)
    chunk_il=min(max(1,int(chunk_il)),budget_il)
    batch_size=max(1,int(batch_size))
    labels=_alloc_output("labels",shape,np.int32,-1,output_dir)
    quality = _alloc_output("quality",shape,np.float32,np.nan,output_dir) if store_quality else None
    maxprob = _alloc_output("gmm_maxprob",shape,np.float32,np.nan,output_dir) if bundle["method"]=="gmm" else None
    entropy = _alloc_output("gmm_entropy",shape,np.float32,np.nan,output_dir) if bundle["method"]=="gmm" else None
    method=bundle["method"]; model=bundle["model"]; scaler=bundle["scaler"]
    n_ood=n_valid=0
    counts=np.zeros(bundle["n_classes"],dtype=np.int64)
    if method=="kmeans":
        threshold=bundle["distance_reference"]["p99"]
        q_metric="Euclidean distance to nearest A centroid (A-scaled)"
    else:
        threshold=bundle["distance_reference"]["p01"]
        q_metric="GMM log density in A-scaled feature space"
    for i0 in range(0,shape[0],chunk_il):
        i1=min(i0+chunk_il,shape[0])
        stack=np.stack([np.asarray(target_attributes[n][i0:i1,:,:],dtype=np.float32) for n in names],axis=-1)
        valid=np.isfinite(stack).all(axis=-1)
        if mask is not None:valid &= np.asarray(mask[i0:i1],dtype=bool)
        if not valid.any():continue
        flattened=stack.reshape(-1,len(names))
        pos=np.flatnonzero(valid.reshape(-1))
        lb=labels[i0:i1].reshape(-1)
        qb=quality[i0:i1].reshape(-1) if quality is not None else None
        mpb=maxprob[i0:i1].reshape(-1) if maxprob is not None else None
        enb=entropy[i0:i1].reshape(-1) if entropy is not None else None
        for b0 in range(0,len(pos),batch_size):
            inds=pos[b0:b0+batch_size]
            X=scaler.transform(flattened[inds])
            y=model.predict(X).astype(np.int32)
            lb[inds]=y
            counts+=np.bincount(y,minlength=bundle["n_classes"])[:bundle["n_classes"]]
            if method=="kmeans":
                q=np.min(model.transform(X),axis=1).astype(np.float32)
                n_ood+=int(np.sum(q > threshold))
            else:
                q=model.score_samples(X).astype(np.float32)
                n_ood+=int(np.sum(q < threshold))
                probs=model.predict_proba(X)
                mpb[inds]=np.max(probs,axis=1)
                enb[inds]=-np.sum(probs*np.log(np.clip(probs,1e-12,1.0)),axis=1)/np.log(bundle["n_classes"])
            if qb is not None:qb[inds]=q
            n_valid+=len(inds)
        del stack,flattened,pos
    for ar in (labels,quality,maxprob,entropy):
        if isinstance(ar,np.memmap):ar.flush()
    return {"labels":labels,"quality":quality,"maxprob":maxprob,"entropy":entropy,"class_counts":counts,"valid_count":n_valid,
            "outlier_count":n_ood,"outlier_pct":100.0*n_ood/max(n_valid,1),
            "quality_metric":q_metric,"quality_threshold_A":float(threshold),
            "method":method,"class_convention":"-1 invalid internally; 0..K-1 classes internally"}
