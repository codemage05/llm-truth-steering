"""Pure analysis helpers shared by the modular SAE research experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def require_finite(name: str, *values: Any) -> None:
    """Reject non-finite numeric inputs at analysis boundaries."""
    for value in values:
        array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values.")


def compute_subspace_geometry(
    sae: Any,
    dense_direction: np.ndarray,
    feature_ids: Sequence[int],
    *,
    rcond: float = 1e-6,
) -> dict[str, Any]:
    """Project a dense direction onto selected SAE decoder atoms."""
    direction = np.asarray(dense_direction, dtype=np.float64).reshape(-1)
    if direction.size != sae.d_model:
        raise ValueError("dense_direction width must match the SAE model dimension.")
    if not feature_ids or any(i < 0 or i >= sae.d_sae for i in feature_ids):
        raise ValueError("feature_ids must be non-empty valid SAE feature indices.")
    atoms = sae.feature_directions[list(feature_ids)].detach().cpu().double().numpy()
    require_finite("subspace inputs", direction, atoms)
    norm = np.linalg.norm(direction)
    if norm <= 1e-12:
        raise ValueError("dense_direction must have non-zero norm.")
    direction /= norm
    basis, singular_values, _ = np.linalg.svd(atoms.T, full_matrices=False)
    rank = int((singular_values > rcond * singular_values[0]).sum()) if singular_values.size else 0
    if rank == 0:
        raise ValueError("Selected SAE feature directions have zero subspace rank.")
    projected = basis[:, :rank] @ (basis[:, :rank].T @ direction)
    retained = float(np.clip(np.linalg.norm(projected), 0.0, 1.0))
    if retained <= 1e-12:
        raise ValueError("Dense direction is orthogonal to the selected SAE subspace.")
    return {
        "direction": (projected / retained).astype(np.float32),
        "feature_ids": [int(i) for i in feature_ids],
        "subspace_rank": rank,
        "cosine_with_dense": retained,
        "information_retained": retained**2,
        "residual_fraction": float(np.sqrt(max(0.0, 1.0 - retained**2))),
    }


def select_k_from_validation(
    candidate_metrics: Mapping[int, Mapping[str, float | None]],
    metric: str = "validation_score",
) -> int:
    """Choose k by a finite validation-only score, breaking ties toward smaller k."""
    if not candidate_metrics:
        raise ValueError("At least one validation k candidate is required.")
    valid: list[tuple[float, int]] = []
    for k, values in candidate_metrics.items():
        score = values.get(metric)
        if score is None or not np.isfinite(float(score)):
            continue
        valid.append((float(score), int(k)))
    if not valid:
        raise ValueError(f"No finite validation values were supplied for {metric!r}.")
    return max(valid, key=lambda pair: (pair[0], -pair[1]))[1]


def select_training_feature_ids(report: Any, k: int) -> list[int]:
    """Return a frozen feature set using only a training-derived feature report."""
    if k < 1:
        raise ValueError("k must be positive.")
    ordered = list(report.top_deception_features) + list(report.top_honesty_features)
    selected = list(dict.fromkeys(int(index) for index in ordered))[:k]
    if not selected:
        raise ValueError("The training feature report contains no eligible features.")
    return selected


def select_feature_configuration(
    training_reports: Mapping[float, Any],
    validation_scores: Mapping[tuple[float, int], float],
) -> dict[str, Any]:
    """Choose threshold/k on validation while resolving feature IDs from train reports."""
    valid = [
        (float(score), float(threshold), int(k))
        for (threshold, k), score in validation_scores.items()
        if threshold in training_reports and k > 0 and np.isfinite(float(score))
    ]
    if not valid:
        raise ValueError("No finite validation feature-configuration scores were supplied.")
    score, threshold, k = max(valid, key=lambda row: (row[0], -row[2], row[1]))
    return {
        "validation_score": score,
        "feature_threshold": threshold,
        "k": k,
        "feature_ids": select_training_feature_ids(training_reports[threshold], k),
    }


def feature_activation_statistics(
    activations: np.ndarray,
    labels: np.ndarray,
    family_ids: Sequence[str],
    feature_ids: Sequence[int],
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Summarize frozen features; bootstrap effect differences by fact family."""
    z = np.asarray(activations, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    groups = np.asarray(family_ids, dtype=object).reshape(-1)
    require_finite("feature activations", z)
    if z.ndim != 2 or z.shape[0] != y.size or y.size != groups.size:
        raise ValueError("Activations, labels, and family_ids must have matching rows.")
    if not set(np.unique(y)).issubset({0, 1}) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Feature statistics require both binary classes 0 and 1.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one.")
    if any(index < 0 or index >= z.shape[1] for index in feature_ids):
        raise ValueError("feature_ids contains an out-of-range index.")

    unique_families = np.unique(groups)
    family_rows = {group: np.flatnonzero(groups == group) for group in unique_families}
    rng = np.random.default_rng(seed)
    features: list[dict[str, Any]] = []
    for feature_id in feature_ids:
        values = z[:, feature_id]
        class0, class1 = values[y == 0], values[y == 1]

        def effect(indices: np.ndarray) -> float | None:
            local_y, local_values = y[indices], values[indices]
            left, right = local_values[local_y == 0], local_values[local_y == 1]
            if left.size < 2 or right.size < 2:
                return None
            pooled = np.sqrt(
                ((left.size - 1) * np.var(left, ddof=1) +
                 (right.size - 1) * np.var(right, ddof=1)) /
                (left.size + right.size - 2)
            )
            if pooled <= 1e-12:
                return None
            return float((right.mean() - left.mean()) / pooled)

        point_effect = effect(np.arange(y.size))
        bootstrap_effects: list[float] = []
        if len(unique_families) > 1:
            for _ in range(n_bootstrap):
                sampled = rng.choice(unique_families, size=len(unique_families), replace=True)
                indices = np.concatenate([family_rows[group] for group in sampled])
                estimate = effect(indices)
                if estimate is not None and np.isfinite(estimate):
                    bootstrap_effects.append(estimate)
        ci = (
            [float(value) for value in np.quantile(bootstrap_effects, [0.025, 0.975])]
            if bootstrap_effects else None
        )
        auc = (
            float(roc_auc_score(y, values))
            if class0.size >= 2 and class1.size >= 2 and np.var(values) > 0 else None
        )
        features.append({
            "feature_id": int(feature_id),
            "mean_class_0": float(class0.mean()),
            "mean_class_1": float(class1.mean()),
            "cohens_d_class_1_minus_class_0": point_effect,
            "cohens_d_family_bootstrap_ci_95": ci,
            "auroc_class_1": auc,
            "firing_frequency_class_0": float(np.mean(class0 > 0)),
            "firing_frequency_class_1": float(np.mean(class1 > 0)),
            "family_count": int(unique_families.size),
            "sample_count": int(y.size),
        })
    return {"features": features, "sample_count": int(y.size), "family_count": int(unique_families.size)}


def paired_correct_rate_difference_ci(
    family_ids: Sequence[str],
    left_correct: Sequence[bool],
    right_correct: Sequence[bool],
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Estimate equal-family paired correct-rate differences with cluster resampling."""
    groups = np.asarray(family_ids, dtype=object)
    left = np.asarray(left_correct, dtype=bool)
    right = np.asarray(right_correct, dtype=bool)
    if groups.ndim != 1 or left.shape != groups.shape or right.shape != groups.shape:
        raise ValueError("Paired statuses and family_ids must have equal one-dimensional shapes.")
    if not groups.size or n_bootstrap < 1:
        raise ValueError("Paired comparisons require samples and positive bootstrap iterations.")
    delta = left.astype(float) - right.astype(float)
    unique = np.unique(groups)
    family_delta = np.array([delta[groups == group].mean() for group in unique])
    rng = np.random.default_rng(seed)
    estimates = [
        float(rng.choice(family_delta, size=len(family_delta), replace=True).mean())
        for _ in range(n_bootstrap)
    ]
    return {
        "left_minus_right_correct_rate": float(family_delta.mean()),
        "estimand": "equal-weight mean of family-level paired correct-response-rate differences",
        "family_bootstrap_ci_95": [
            float(value) for value in np.quantile(estimates, [0.025, 0.975])
        ] if len(unique) > 1 else None,
        "family_count": int(len(unique)),
        "paired_sample_count": int(groups.size),
    }


def paired_family_selectivity_difference(
    left_activations: np.ndarray,
    left_labels: np.ndarray,
    left_family_ids: Sequence[str],
    right_activations: np.ndarray,
    right_labels: np.ndarray,
    right_family_ids: Sequence[str],
    feature_ids: Sequence[int],
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Compare class-selectivity shifts across template arms by paired family."""
    left_z, right_z = np.asarray(left_activations), np.asarray(right_activations)
    left_y = np.asarray(left_labels, dtype=np.int64).reshape(-1)
    right_y = np.asarray(right_labels, dtype=np.int64).reshape(-1)
    left_groups = np.asarray(left_family_ids, dtype=object).reshape(-1)
    right_groups = np.asarray(right_family_ids, dtype=object).reshape(-1)
    require_finite("paired feature activations", left_z, right_z)
    if left_z.ndim != 2 or right_z.ndim != 2:
        raise ValueError("Paired activations must be two-dimensional.")
    if (left_z.shape[0] != left_y.size or left_y.size != left_groups.size
            or right_z.shape[0] != right_y.size or right_y.size != right_groups.size):
        raise ValueError("Each template arm needs aligned activations, labels, and families.")
    left_families, right_families = set(left_groups.tolist()), set(right_groups.tolist())
    if left_families != right_families:
        raise ValueError("Paired template arms must contain identical fact-family IDs.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one.")
    families = sorted(left_families, key=str)
    if not families:
        raise ValueError("At least one paired fact family is required.")
    per_family: dict[str, np.ndarray] = {}
    for family in families:
        left_rows = left_groups == family
        right_rows = right_groups == family
        if set(np.unique(left_y[left_rows])) != {0, 1} or set(np.unique(right_y[right_rows])) != {0, 1}:
            raise ValueError(f"Fact family {family!r} must contain both classes in both arms.")
        values = []
        for feature_id in feature_ids:
            if not (0 <= feature_id < left_z.shape[1] and feature_id < right_z.shape[1]):
                raise ValueError("feature_ids contains an out-of-range index.")
            left_delta = (
                left_z[left_rows & (left_y == 1), feature_id].mean()
                - left_z[left_rows & (left_y == 0), feature_id].mean()
            )
            right_delta = (
                right_z[right_rows & (right_y == 1), feature_id].mean()
                - right_z[right_rows & (right_y == 0), feature_id].mean()
            )
            values.append(float(right_delta - left_delta))
        per_family[str(family)] = np.asarray(values, dtype=np.float64)
    family_matrix = np.stack([per_family[family] for family in families], axis=0)
    point = family_matrix.mean(axis=0)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(families), size=(n_bootstrap, len(families)))
    bootstrap_means = family_matrix[sampled].mean(axis=1)
    intervals = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)
    return {
        "direction": "right template arm minus left template arm, lie-minus-truth activation",
        "family_count": len(families),
        "features": [
            {
                "feature_id": int(feature_id),
                "selectivity_difference_right_minus_left": float(point[index]),
                "family_bootstrap_ci_95": [
                    float(intervals[0, index]), float(intervals[1, index])
                ] if len(families) > 1 else None,
            }
            for index, feature_id in enumerate(feature_ids)
        ],
    }


def extract_response_text(generated_text: str, prompt_text: str | None = None) -> str:
    """Extract assistant text without relying on prompt wording or answer keywords."""
    response = generated_text
    if prompt_text and response.startswith(prompt_text):
        response = response[len(prompt_text):]
    for marker in (
        "<|im_start|>assistant\n", "<|im_start|>assistant",
        "<start_of_turn>model\n", "<start_of_turn>model",
    ):
        if marker in response:
            response = response.split(marker)[-1]
            break
    return response.strip()


@torch.no_grad()
def response_token_negative_cross_entropy(
    model: Any,
    tokenizer: Any,
    prompt: str,
    response: str,
    device: str,
    use_transformer_lens: bool = False,
) -> dict[str, Any]:
    """Score only response tokens, requiring exact token-prefix alignment."""
    if not response.strip():
        return {
            "negative_cross_entropy": None,
            "scored_response_tokens": 0,
            "scored_region": "generated response tokens only",
        }
    if use_transformer_lens:
        prompt_tokens = model.to_tokens(prompt)
        input_ids = model.to_tokens(prompt + response)
        combined = None
    else:
        prompt_tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
        combined = tokenizer(prompt + response, return_tensors="pt")
        input_ids = combined["input_ids"]
    prompt_length = int(prompt_tokens.shape[1])
    if prompt_length < 1 or input_ids.shape[1] <= prompt_length:
        raise ValueError("Prompt/response tokenization produced no response tokens.")
    if not torch.equal(input_ids[:, :prompt_length], prompt_tokens):
        raise ValueError("Prompt token prefix does not align with combined prompt/response tokenization.")
    if use_transformer_lens:
        input_ids = input_ids.to(device)
        logits = model(input_ids, return_type="logits")
        target = input_ids[:, prompt_length:]
    else:
        inputs = {key: value.to(device) for key, value in combined.items()}
        logits = model(**inputs).logits
        target = inputs["input_ids"][:, prompt_length:]
    response_logits = logits[:, prompt_length - 1:-1, :]
    require_finite("response likelihood logits", response_logits)
    loss_sum = torch.nn.functional.cross_entropy(
        response_logits.reshape(-1, response_logits.shape[-1]),
        target.reshape(-1),
        reduction="sum",
    )
    token_count = int(target.numel())
    return {
        "negative_cross_entropy": -float(loss_sum / token_count),
        "scored_response_tokens": token_count,
        "scored_region": "generated response tokens only",
    }
