"""Group-aware cross-validation for synthetic bolted connection tests."""

import json

import numpy as np


def ridge_predict(train_x, train_y, test_x, penalty):
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1
    features = (train_x - mean) / scale
    target_mean = train_y.mean()
    left = features.T @ features + penalty * np.eye(features.shape[1])
    coefficients = np.linalg.solve(left, features.T @ (train_y - target_mean))
    return target_mean + ((test_x - mean) / scale) @ coefficients


def rmse(observed, predicted):
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def run_validation():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(30), 4)
    bolts = np.repeat(rng.integers(1, 4, 30), 4)
    end_ratio = np.repeat(rng.uniform(4, 10, 30), 4)
    spacing_ratio = np.repeat(rng.uniform(4, 9, 30), 4)
    dense_timber = np.repeat(rng.integers(0, 2, 30), 4)

    reference = 12 * bolts + 3 * dense_timber
    group_effect = np.repeat(rng.normal(0, 2.5, 30), 4)
    capacity = (reference + 1.5 * end_ratio + 0.8 * spacing_ratio
                + group_effect + rng.normal(0, 1.25, len(groups)))
    features = np.column_stack([bolts, end_ratio, spacing_ratio, dense_timber])
    predicted = np.full_like(capacity, np.nan)
    test_counts = np.zeros(len(groups), dtype=int)

    for held_out in np.array_split(rng.permutation(np.unique(groups)), 5):
        test = np.isin(groups, held_out)
        assert not np.intersect1d(groups[test], groups[~test]).size
        residual = capacity[~test] - reference[~test]
        predicted[test] = reference[test] + ridge_predict(
            features[~test], residual, features[test], penalty=1.0
        )
        test_counts[test] += 1

    assert np.all(test_counts == 1)
    metrics = {
        "dataset": "synthetic",
        "specimens": len(groups),
        "connection_groups": len(np.unique(groups)),
        "reference_rmse_kn": round(rmse(capacity, reference), 4),
        "grouped_oof_rmse_kn": round(rmse(capacity, predicted), 4),
    }
    return metrics, (capacity, predicted)


if __name__ == "__main__":
    metrics, _ = run_validation()
    print(json.dumps(metrics, indent=2, allow_nan=False))
