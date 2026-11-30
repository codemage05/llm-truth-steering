"""
Probe training logic: Difference-in-Means (Mass-Mean) baseline,
Logistic Regression with Stratified K-Fold CV, and layer accuracy visualization.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class LayerResult:
    layer: int
    cv_mean_acc: float
    cv_std_acc: float
    mass_mean_acc: float
    probe: LogisticRegression
    scaler: StandardScaler
    direction: np.ndarray = field(repr=False)
    mu_truth: np.ndarray = field(repr=False)
    mu_lie: np.ndarray = field(repr=False)
    avg_activation_norm: float = 0.0
    fold_accs: List[float] = field(default_factory=list)
    mass_mean_fold_accs: List[float] = field(default_factory=list)
    mass_mean_cv_std_acc: float = 0.0
    n_samples: int = 0
    class_distribution: Dict[int, int] = field(default_factory=dict)
    cv_strategy: str = "StratifiedKFold"
    cv_fold_group_ids: List[Dict[str, List[object]]] = field(default_factory=list)
    pipeline: Optional[Pipeline] = field(default=None, repr=False)


def build_probe_pipeline(seed: int = 42) -> Pipeline:
    """Create preprocessing and classifier steps that are fitted within each CV fold."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, C=1.0, random_state=seed)),
    ])


def mass_mean_direction(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Difference-in-Means / Mass-Mean probing (Marks & Tegmark, 2023).

    Vector connecting Truth-centroid to Lie-centroid in activation space, normalized to unit length.
    """
    mu_truth = X[y == 0].mean(axis=0)
    mu_lie = X[y == 1].mean(axis=0)
    direction = mu_lie - mu_truth
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    return direction, mu_truth, mu_lie


def mass_mean_accuracy(X: np.ndarray, y: np.ndarray, direction: np.ndarray, mu_truth: np.ndarray, mu_lie: np.ndarray) -> float:
    """
    Classify by nearest centroid along mass-mean direction as baseline sanity check.
    """
    midpoint = (mu_truth + mu_lie) / 2
    projections = (X - midpoint) @ direction
    preds = (projections > 0).astype(int)  # >0 => closer to Lie side
    return float((preds == y).mean())


def train_probes(
    X_by_layer: Dict[int, np.ndarray],
    y: np.ndarray,
    layers: List[int],
    seed: int = 42,
    n_cv_folds: int = 5,
    groups: Optional[np.ndarray] = None,
) -> List[LayerResult]:
    """
    Train probes on raw activations, fitting each fold's scaler only on its training rows.

    When groups are provided, all prompts sharing a group stay in the same fold.
    Experiment entry points pass reviewed fact-family IDs. The mass-mean baseline
    uses the exact same train/validation folds.
    """
    y = np.asarray(y).reshape(-1)
    if not np.array_equal(np.unique(y), np.array([0, 1])):
        raise ValueError("Probe labels must contain both classes 0 (truth) and 1 (lie).")
    if groups is not None:
        groups = np.asarray(groups).reshape(-1)
        if groups.shape[0] != y.shape[0]:
            raise ValueError("groups and y must contain the same number of samples.")
        if np.unique(groups).size < n_cv_folds:
            raise ValueError("The number of unique groups must be at least n_cv_folds.")

    results = []
    if groups is None:
        cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
        cv_strategy = "StratifiedKFold"
        folds = list(cv.split(np.zeros(y.shape[0]), y))
    else:
        cv = StratifiedGroupKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
        cv_strategy = "StratifiedGroupKFold"
        folds = list(cv.split(np.zeros(y.shape[0]), y, groups))

    for l in layers:
        X_raw = np.asarray(X_by_layer[l])
        if X_raw.shape[0] != y.shape[0]:
            raise ValueError(f"Layer {l} has {X_raw.shape[0]} samples, but y has {y.shape[0]}.")

        fold_scores: List[float] = []
        mass_mean_fold_scores: List[float] = []
        fold_group_ids: List[Dict[str, List[object]]] = []
        for train_idx, validation_idx in folds:
            if groups is not None:
                train_groups = set(groups[train_idx].tolist())
                validation_groups = set(groups[validation_idx].tolist())
                if train_groups & validation_groups:
                    raise RuntimeError("Cross-validation split contains a fact group in both folds.")
                fold_group_ids.append({
                    "train": sorted(train_groups, key=str),
                    "validation": sorted(validation_groups, key=str),
                })
            fold_pipeline = build_probe_pipeline(seed)
            fold_pipeline.fit(X_raw[train_idx], y[train_idx])
            fold_scores.append(float(fold_pipeline.score(X_raw[validation_idx], y[validation_idx])))
            fold_direction, fold_truth, fold_lie = mass_mean_direction(X_raw[train_idx], y[train_idx])
            mass_mean_fold_scores.append(mass_mean_accuracy(
                X_raw[validation_idx], y[validation_idx], fold_direction, fold_truth, fold_lie
            ))

        final_pipeline = build_probe_pipeline(seed)
        final_pipeline.fit(X_raw, y)
        scaler = final_pipeline.named_steps["scaler"]
        clf = final_pipeline.named_steps["classifier"]

        direction, mu_truth, mu_lie = mass_mean_direction(X_raw, y)
        mm_acc = float(np.mean(mass_mean_fold_scores))
        avg_norm = float(np.linalg.norm(X_raw, axis=1).mean())

        result = LayerResult(
            layer=l,
            cv_mean_acc=float(np.mean(fold_scores)),
            cv_std_acc=float(np.std(fold_scores)),
            mass_mean_acc=mm_acc,
            probe=clf,
            scaler=scaler,
            direction=direction,
            mu_truth=mu_truth,
            mu_lie=mu_lie,
            avg_activation_norm=avg_norm,
            fold_accs=fold_scores,
            mass_mean_fold_accs=mass_mean_fold_scores,
            mass_mean_cv_std_acc=float(np.std(mass_mean_fold_scores)),
            n_samples=int(y.size),
            class_distribution={int(label): int((y == label).sum()) for label in np.unique(y)},
            cv_strategy=cv_strategy,
            cv_fold_group_ids=fold_group_ids,
            pipeline=final_pipeline,
        )
        results.append(result)

        print(
            f"Layer {l:>2}: {cv_strategy} logreg fold acc = {fold_scores} "
            f"| mean={result.cv_mean_acc:.3f} +/- {result.cv_std_acc:.3f} "
            f"| mass-mean folds={mass_mean_fold_scores} "
            f"(mean={mm_acc:.3f} +/- {result.mass_mean_cv_std_acc:.3f}) | n={y.size} "
            f"| classes={result.class_distribution} | avg |resid|={avg_norm:.1f}"
        )

    return results


def select_best_layer(
    results: List[LayerResult],
    X_by_layer: Dict[int, np.ndarray],
    y: np.ndarray,
) -> Tuple[LayerResult, Dict[int, float]]:
    """Select a trained layer using only its separate validation-set accuracy."""
    if not results:
        raise ValueError("At least one trained layer result is required.")
    validation_scores: Dict[int, float] = {}
    for result in results:
        if result.layer not in X_by_layer:
            raise KeyError(f"Validation activations are missing layer {result.layer}.")
        X_val = np.asarray(X_by_layer[result.layer])
        if result.pipeline is not None:
            score = result.pipeline.score(X_val, y)
        else:
            score = result.probe.score(result.scaler.transform(X_val), y)
        validation_scores[result.layer] = float(score)
    selected = max(results, key=lambda result: validation_scores[result.layer])
    return selected, validation_scores


def probe_weight_direction(layer_result: LayerResult) -> np.ndarray:
    """Convert the standardized logistic hyperplane into raw activation coordinates."""
    w_scaled = layer_result.probe.coef_.reshape(-1).astype(np.float64)
    scale = np.where(layer_result.scaler.scale_ > 1e-12, layer_result.scaler.scale_, 1.0)
    direction = w_scaled / scale
    direction /= np.linalg.norm(direction) + 1e-12
    if float(np.dot(direction, layer_result.direction)) < 0:
        direction = -direction
    return direction.astype(np.float32)


def plot_layer_accuracy(
    results: List[LayerResult],
    save_path: str = "layer_accuracy.png",
    model_name: str = "model",
    show_plot: bool = False,
):
    """
    Generates and saves plot comparing probe accuracy across layers against chance baseline.
    """
    df = pd.DataFrame([{
        "layer": r.layer,
        "logreg_acc": r.cv_mean_acc,
        "logreg_std": r.cv_std_acc,
        "mass_mean_acc": r.mass_mean_acc,
    } for r in results])

    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 5))

    plt.plot(df["layer"], df["logreg_acc"], marker="o", linewidth=2, label="Logistic Regression (5-fold CV)")
    plt.fill_between(
        df["layer"],
        df["logreg_acc"] - df["logreg_std"],
        df["logreg_acc"] + df["logreg_std"],
        alpha=0.2,
    )
    plt.plot(
        df["layer"],
        df["mass_mean_acc"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Mass-Mean (same-fold CV)",
    )
    plt.axhline(0.5, color="red", linestyle=":", label="Chance (50%)")

    plt.title(f"Truth vs. Deception: Linear Separability by Layer\n({model_name})")
    plt.xlabel("Layer")
    plt.ylabel("Classification Accuracy")
    plt.ylim(0.4, 1.05)
    plt.xticks(df["layer"])
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    if show_plot:
        plt.show()
    plt.close()
    print(f"Saved accuracy plot to {save_path}")
