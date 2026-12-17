"""Matched feature-set A/B screening for SeisFacies v2.5.

This module deliberately evaluates competing feature sets on the *same voxels*.
It is a screening tool, not geological proof: internal cluster metrics must be
combined with well-log/property calibration before claiming improvement.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score,
)

try:
    from classification_fallbacks import NumpyMiniSom, SklearnAEKMeans
except Exception:  # pragma: no cover - package-style import fallback
    from .classification_fallbacks import NumpyMiniSom, SklearnAEKMeans


@dataclass
class MatchedSample:
    flat_indices: np.ndarray
    matrices: dict[str, np.ndarray]
    feature_sets: dict[str, tuple[str, ...]]


def make_matched_sample(
    attrs: Mapping[str, np.ndarray],
    feature_sets: Mapping[str, Sequence[str]],
    *,
    mask: np.ndarray | None = None,
    max_samples: int = 50_000,
    random_state: int = 0,
    chunk_il: int = 1,
) -> MatchedSample:
    """Return feature matrices for identical sampled voxels across all sets.

    The valid-voxel mask is evaluated in inline blocks.  We never allocate a
    full-volume boolean mask, which matters for the multi-GB Búzios cube. A
    random-key reservoir keeps an unbiased sample of at most ``max_samples``
    globally, regardless of how many valid voxels occur in each block.
    """
    if not feature_sets:
        raise ValueError("Nenhum conjunto de atributos foi informado.")
    normalized = {str(k): tuple(v) for k, v in feature_sets.items()}
    union: list[str] = []
    for fs in normalized.values():
        if not fs:
            raise ValueError("Cada conjunto A/B deve ter ao menos um atributo.")
        for n in fs:
            if n not in attrs:
                raise KeyError(f"Atributo ausente: {n}")
            if n not in union:
                union.append(n)
    shapes = {tuple(np.asarray(attrs[n]).shape) for n in union}
    if len(shapes) != 1:
        raise ValueError(f"Atributos com shapes diferentes: {sorted(shapes)}")
    shape = next(iter(shapes))
    if len(shape) != 3:
        raise ValueError(f"Esperava atributos 3D (IL,XL,vertical); recebido {shape}")
    n_il, n_xl, n_t = shape
    if mask is not None and tuple(np.asarray(mask).shape) != shape:
        raise ValueError("Máscara estratigráfica incompatível com os atributos.")

    K = int(max_samples)
    if K < 1:
        raise ValueError("max_samples deve ser positivo.")
    rng = np.random.default_rng(int(random_state))
    keep_ids = np.empty(0, dtype=np.int64)
    keep_keys = np.empty(0, dtype=np.float64)
    n_valid_total = 0
    slab_size = int(n_xl * n_t)

    for i0 in range(0, n_il, max(1, int(chunk_il))):
        i1 = min(n_il, i0 + max(1, int(chunk_il)))
        bshape = (i1-i0, n_xl, n_t)
        valid = np.ones(bshape, dtype=bool)
        if mask is not None:
            valid &= np.asarray(mask[i0:i1], dtype=bool)
        # Evaluate finiteness one attribute at a time: no 4-D stack is built.
        for n in union:
            valid &= np.isfinite(np.asarray(attrs[n][i0:i1]))
            if not valid.any():
                break
        loc = np.flatnonzero(valid.reshape(-1))
        if loc.size == 0:
            continue
        n_valid_total += int(loc.size)
        gids = loc.astype(np.int64, copy=False) + int(i0 * slab_size)
        keys = rng.random(loc.size)
        if keep_ids.size == 0:
            cand_ids, cand_keys = gids, keys
        else:
            cand_ids = np.concatenate([keep_ids, gids])
            cand_keys = np.concatenate([keep_keys, keys])
        if cand_ids.size > K:
            # K smallest independent random keys form a uniform sample.
            idx = np.argpartition(cand_keys, K-1)[:K]
            keep_ids = cand_ids[idx]
            keep_keys = cand_keys[idx]
        else:
            keep_ids, keep_keys = cand_ids, cand_keys

    if n_valid_total == 0 or keep_ids.size == 0:
        raise ValueError("Nenhum voxel é finito em todos os conjuntos A/B.")
    ids = np.sort(keep_ids.astype(np.int64, copy=False))
    matrices: dict[str, np.ndarray] = {}
    for label, fs in normalized.items():
        cols = [np.asarray(attrs[n]).reshape(-1)[ids] for n in fs]
        matrices[label] = np.column_stack(cols).astype(np.float32, copy=False)
    return MatchedSample(ids, matrices, normalized)


def _som_labels(X, n_clusters: int, seed: int):
    # 1-D SOM with K neurons: keeps requested K exactly and avoids a KxK map.
    som = NumpyMiniSom(n_clusters, 1, X.shape[1], sigma=max(1.0, n_clusters/4),
                       learning_rate=0.5, random_seed=seed)
    som.train_random(X, num_iteration=max(1500, min(8000, 20*n_clusters)))
    W = som.get_weights().reshape(n_clusters, X.shape[1])
    # block nearest-prototype prediction
    out = np.empty(len(X), dtype=np.int32)
    bs = 20_000
    for j in range(0, len(X), bs):
        z = X[j:j+bs]
        d = ((z[:, None, :] - W[None, :, :])**2).sum(axis=2)
        out[j:j+bs] = np.argmin(d, axis=1)
    return out


def _fit_labels(X, method: str, n_clusters: int, seed: int):
    method = method.lower()
    extra = {}
    if method == "kmeans":
        m = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed,
                            batch_size=4096, n_init=5)
        lab = m.fit_predict(X)
    elif method == "gmm":
        m = GaussianMixture(n_components=n_clusters, covariance_type="full",
                            random_state=seed, reg_covar=1e-6, max_iter=200)
        lab = m.fit_predict(X)
        P = m.predict_proba(X)
        extra["mean_max_posterior"] = float(np.mean(np.max(P, axis=1)))
        ent = -np.sum(P*np.log(np.clip(P, 1e-12, 1.0)), axis=1) / np.log(max(2, n_clusters))
        extra["mean_normalized_entropy"] = float(np.mean(ent))
    elif method == "som":
        lab = _som_labels(X, n_clusters, seed)
    elif method in ("ae+kmeans", "ae", "autoencoder"):
        m = SklearnAEKMeans(n_clusters=n_clusters, random_state=seed,
                            max_train=min(20_000, len(X)), max_iter=35)
        m.fit(X)
        lab = m.predict(X)
    else:
        raise ValueError(f"Método A/B desconhecido: {method}")
    return np.asarray(lab, dtype=np.int32), extra


def _quality_metrics(X, labels, *, silhouette_max=5000, random_state=0):
    u, counts = np.unique(labels, return_counts=True)
    K = len(u)
    if K < 2:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan,
                    observed_clusters=K, min_cluster_fraction=0.0, max_cluster_fraction=1.0)
    rng = np.random.default_rng(random_state)
    if len(X) > silhouette_max:
        idx = rng.choice(len(X), silhouette_max, replace=False)
        Xs, ls = X[idx], labels[idx]
    else:
        Xs, ls = X, labels
    return {
        "silhouette": float(silhouette_score(Xs, ls)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "observed_clusters": int(K),
        "min_cluster_fraction": float(np.min(counts) / np.sum(counts)),
        "max_cluster_fraction": float(np.max(counts) / np.sum(counts)),
    }


def evaluate_feature_sets(
    sample: MatchedSample,
    *,
    methods=("kmeans", "gmm", "som", "ae+kmeans"),
    n_clusters: int = 8,
    seeds=(0, 1, 2),
) -> list[dict]:
    """Evaluate internal quality + seed stability for each matched feature set."""
    rows: list[dict] = []
    for set_name, Xraw in sample.matrices.items():
        X = StandardScaler().fit_transform(Xraw).astype(np.float32, copy=False)
        for method in methods:
            labs = []
            extras = []
            for seed in seeds:
                lab, extra = _fit_labels(X, method, int(n_clusters), int(seed))
                labs.append(lab); extras.append(extra)
            q = _quality_metrics(X, labs[0], random_state=int(seeds[0]))
            aris = [adjusted_rand_score(labs[i], labs[j])
                    for i in range(len(labs)) for j in range(i+1, len(labs))]
            row = {
                "feature_set": set_name,
                "features": " | ".join(sample.feature_sets[set_name]),
                "method": method,
                "n_voxels": int(len(X)),
                "n_features": int(X.shape[1]),
                "seed_stability_ARI": float(np.mean(aris)) if aris else np.nan,
                **q,
            }
            if extras and extras[0]:
                for k in extras[0]: row[k] = float(np.mean([e.get(k, np.nan) for e in extras]))
            rows.append(row)
    return rows


def add_relative_scores(rows: list[dict], baseline_name: str) -> list[dict]:
    """Add transparent deltas vs baseline for each method.

    Positive ``delta_silhouette`` and ``delta_stability_ARI`` are favorable;
    negative ``delta_davies_bouldin`` is favorable. CH is reported raw because
    its scale changes with feature dimensionality and should not be used alone.
    """
    base = {r["method"]: r for r in rows if r["feature_set"] == baseline_name}
    out=[]
    for r in rows:
        z=dict(r); b=base.get(r["method"])
        if b:
            z["delta_silhouette"] = z["silhouette"] - b["silhouette"]
            z["delta_davies_bouldin"] = z["davies_bouldin"] - b["davies_bouldin"]
            z["delta_stability_ARI"] = z["seed_stability_ARI"] - b["seed_stability_ARI"]
        out.append(z)
    return out
