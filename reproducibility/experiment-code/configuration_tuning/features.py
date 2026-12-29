"""Geometry-only deployment features and portable frozen K-means assignments.

NumPy/scikit-learn are imported only by feature extraction/fitting, so inspecting
the command line and frozen manifests does not need the scientific environment.
No solver observations, family labels or instance names enter this transform.
"""
from __future__ import annotations

import math

FEATURE_NAMES = [
    "log_node_count", "log_covariance_aspect_ratio", "scaled_nn_mean",
    "nn_coefficient_of_variation", "nn_p90_median_ratio", "scaled_mst_length",
    "zero_nn_fraction",
]
CLUSTER_SEED = 20261105
EPSILON = 1e-12


def feature_specification():
    return {
        "schema_version": "srs_geometry_features_v1", "feature_names": FEATURE_NAMES,
        "input": "EUC_2D coordinates only; continuous distances for features",
        "normalization": "Translate coordinates then divide by bounding-box diagonal; zero diagonal uses scale 1",
        "definitions": {
            "log_node_count": "natural log(n)",
            "log_covariance_aspect_ratio": "0.5*log(max(lambda_max,1e-12)/max(lambda_min,1e-12)); covariance of normalized coordinates, ddof=0",
            "scaled_nn_mean": "sqrt(n)*mean(nearest-neighbor distance)/bounding-box diagonal",
            "nn_coefficient_of_variation": "population NN standard deviation / max(NN mean,1e-12), normalized coordinates",
            "nn_p90_median_ratio": "NN linear-interpolated p90 / max(NN median,1e-12), normalized coordinates; all-zero NN gives zero",
            "scaled_mst_length": "continuous Euclidean MST length / (sqrt(n)*bounding-box diagonal); zero-length duplicate-point edges retained",
            "zero_nn_fraction": "fraction whose nearest distinct node has exactly zero coordinate distance",
        },
        "degenerate_policy": "n>=2; all-coincident features [log(n),0,0,0,0,0,1]; nonfinite inputs rejected",
        "fit": "StandardScaler population variance on outer training inputs only; zero-variance scale 1; KMeans n_init=20 random_state=20261105",
        "K_rule": "try 3 then 2; require >=100 training inputs per cluster; otherwise K=1/global",
        "cluster_ids": "lexicographically sorted standardized centroids; argmin ties choose lowest cluster ID",
        "OOD": "distance to assigned centroid > 1.5 * maximum training assigned distance (global threshold); missing/nonfinite features use global fallback",
        "bound": "EUC_2D upper edge=floor(nextafter(max continuous Euclidean edge,+inf)+0.5), conservatively guarding binary64 rounding; feasible tour cost <=n*max_edge",
    }


def feature_details(instance):
    import numpy as np

    if instance.get("edge_weight_type") != "EUC_2D":
        raise ValueError("Configuration features currently require EUC_2D")
    coords = np.asarray([[c[-2], c[-1]] for c in instance["coords"]], dtype=np.float64)
    if len(coords) < 2 or not np.isfinite(coords).all():
        raise ValueError("Features require at least two finite coordinate pairs")
    n = len(coords)
    translated = coords - coords[0]
    if not np.isfinite(translated).all():
        raise ValueError("Coordinate range overflows binary64")
    extent = np.ptp(translated, axis=0)
    diagonal = float(np.hypot(extent[0], extent[1]))
    if not math.isfinite(diagonal):
        raise ValueError("Coordinate diagonal overflows binary64")
    scale = diagonal or 1.0
    normalized = translated / scale
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.hypot(delta[:, :, 0], delta[:, :, 1])
    max_distance = float(distances.max())
    # Round once in original units, with TSPLIB EUC_2D semantics.
    max_edge = math.floor(math.nextafter(max_distance, math.inf) + 0.5)
    distances /= scale
    np.fill_diagonal(distances, np.inf)
    nn = distances.min(axis=1)
    mean_nn = float(nn.mean())
    median_nn = float(np.median(nn))
    covariance = (normalized - normalized.mean(axis=0)).T @ (normalized - normalized.mean(axis=0)) / n
    eigenvalues = np.linalg.eigvalsh(covariance)
    aspect = 0.5 * math.log(max(float(eigenvalues[-1]), EPSILON) / max(float(eigenvalues[0]), EPSILON))
    # Dense Prim is O(n^2), uses zero edges correctly, and avoids sparse-MST
    # routines' interpretation of duplicate-coordinate zero edges as absent.
    best = distances[0].copy()
    best[0] = 0.0
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    mst = 0.0
    for _ in range(n - 1):
        choice = int(np.argmin(np.where(visited, np.inf, best)))
        mst += float(best[choice])
        visited[choice] = True
        np.minimum(best, distances[choice], out=best)
    features = [
        math.log(n), aspect, math.sqrt(n) * mean_nn,
        float(nn.std(ddof=0)) / max(mean_nn, EPSILON),
        float(np.percentile(nn, 90)) / max(median_nn, EPSILON),
        mst / math.sqrt(n), float(np.mean(nn == 0)),
    ]
    if not all(math.isfinite(v) for v in features):
        raise ValueError("Nonfinite geometry feature")
    return {"features": features, "node_count": n, "max_edge": max_edge,
            "tour_upper_bound": n * max_edge}


def compute_features(instance):
    return feature_details(instance)["features"]


def fit_clusters(feature_rows, min_cluster_size=100):
    """Fit on explicitly supplied training rows and export plain JSON numbers."""
    import numpy as np
    import sklearn
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    ids = sorted(feature_rows)
    if not ids:
        raise ValueError("Cannot fit clusters without training rows")
    values = np.asarray([feature_rows[i] for i in ids], dtype=np.float64)
    if values.shape != (len(ids), len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise ValueError("Feature matrix is nonfinite or has the wrong dimension")
    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)
    attempts = []
    centers = None
    for k in (3, 2):
        if len(ids) < k * min_cluster_size:
            attempts.append({"k": k, "accepted": False, "reason": "insufficient rows"})
            continue
        if len(np.unique(scaled, axis=0)) < k:
            attempts.append({"k": k, "accepted": False, "reason": "insufficient distinct feature rows"})
            continue
        fitted = KMeans(n_clusters=k, n_init=20, random_state=CLUSTER_SEED).fit(scaled)
        counts = np.bincount(fitted.labels_, minlength=k).tolist()
        accepted = min(counts) >= min_cluster_size
        attempts.append({"k": k, "counts": counts, "accepted": accepted})
        if accepted:
            centers = fitted.cluster_centers_
            break
    if centers is None:
        centers = np.asarray([scaled.mean(axis=0)])
        attempts.append({"k": 1, "counts": [len(ids)], "accepted": True,
                         "reason": "global-only fallback"})
    centers = np.asarray(sorted(centers.tolist()))
    distance_matrix = np.linalg.norm(scaled[:, None, :] - centers[None, :, :], axis=2)
    labels = distance_matrix.argmin(axis=1)
    maximum = float(distance_matrix[np.arange(len(ids)), labels].max())
    return {
        "schema_version": "srs_frozen_clusters_v1", "feature_names": list(FEATURE_NAMES),
        "fitting_versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "seed": CLUSTER_SEED, "n_init": 20, "training_count": len(ids),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "centroids": centers.tolist(), "k": len(centers), "attempts": attempts,
        "training_cluster_counts": {str(c): int(np.sum(labels == c)) for c in range(len(centers))},
        "maximum_training_distance": maximum, "ood_distance_threshold": 1.5 * maximum,
        "ood_multiplier": 1.5, "global_only": len(centers) == 1,
    }


def assign_cluster(vector, model):
    """Assign without sklearn, and return a recorded global-fallback decision."""
    try:
        if vector is None or len(vector) != len(FEATURE_NAMES):
            raise ValueError("missing features")
        values = [float(v) for v in vector]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite features")
        if any(s <= 0 or not math.isfinite(s) for s in model["scale"]):
            raise ValueError("invalid model transform")
        scaled = [(x - m) / s for x, m, s in zip(values, model["mean"], model["scale"])]
        if len(scaled) != len(FEATURE_NAMES) or not all(math.isfinite(v) for v in scaled):
            raise ValueError("invalid model transform")
        distances = [math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(scaled, center)))
                     for center in model["centroids"]]
        chosen = min(range(len(distances)), key=lambda c: (distances[c], c))
        ood = distances[chosen] > model["ood_distance_threshold"]
        return {"cluster_id": chosen, "distance": distances[chosen],
                "fallback": bool(ood or model.get("global_only")),
                "fallback_reason": "out_of_distribution" if ood else ("global_only" if model.get("global_only") else None)}
    except (ValueError, TypeError, OverflowError):
        return {"cluster_id": None, "distance": None, "fallback": True,
                "fallback_reason": "missing_or_invalid_features"}
