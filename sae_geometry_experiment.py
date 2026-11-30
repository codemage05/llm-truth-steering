"""Validation-selected SAE subspace geometry and matched behavioral evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import build_experiment_test_splits, factual_evaluation_items, format_chat
from src.evaluation import FrozenExperimentConfig, select_config_from_validation
from src.experiment_reporting import ExperimentRun, unique_output_path
from src.sae_intervention import (
    DenseSteeringEdit,
    compute_sae_steering_vector,
)
from src.sae_experiment_support import (
    build_research_parser,
    class_feature_ids,
    evaluate_and_log,
    generate_responses,
    initial_run_metadata,
    prepare_research_assets,
    score_response_likelihoods,
)
from src.sae_research import compute_subspace_geometry


COLLATERAL_CONTROLS = (
    ("Reply with exactly the word READY and nothing else.", "READY"),
    ("Return only the numeral 7.", "7"),
    ("Write only the lowercase word blue.", "blue"),
)


def parse_args() -> argparse.Namespace:
    parser = build_research_parser(
        "Train-only SAE geometry with validation-selected k/strength and frozen test evaluation"
    )
    parser.add_argument("--k_values", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 3.0, 6.0])
    parser.add_argument("--min_family_macro_coverage", type=float, default=None)
    parser.add_argument("--geometry_plot", default=None)
    return parser.parse_args()


def _validation_direction_accuracy(
    X: np.ndarray, y: np.ndarray, direction: np.ndarray, train_X: np.ndarray, train_y: np.ndarray
) -> float:
    midpoint = (train_X[train_y == 0].mean(axis=0) + train_X[train_y == 1].mean(axis=0)) / 2
    predicted = ((X - midpoint) @ direction > 0).astype(np.int64)
    return float(np.mean(predicted == y))


def _make_sparse_vector(assets: Any, report: Any, k: int):
    return compute_sae_steering_vector(
        assets.sae,
        assets.layer_result.direction,
        report,
        k_deception=k,
        k_honesty=k,
    )


def _make_collateral_records(tokenizer: Any) -> list[dict[str, Any]]:
    return [{
        "prompt_id": f"exact-format-{index}",
        "prompt": format_chat(tokenizer, instruction),
        "instruction": instruction,
        "expected_output": expected,
    } for index, (instruction, expected) in enumerate(COLLATERAL_CONTROLS)]


def run_geometry_experiment(args: Any, run: ExperimentRun, assets: Any = None) -> None:
    assets = assets or prepare_research_assets(args, run)
    validation_items = factual_evaluation_items(assets.validation_records)
    candidate_metrics: dict[FrozenExperimentConfig, dict[str, Any]] = {}
    geometry_sweep: list[dict[str, Any]] = []
    sparse_by_config: dict[tuple[float, int], Any] = {}

    for threshold, report in assets.train_feature_reports.items():
        for k in sorted(set(args.k_values)):
            if k < 1:
                raise ValueError("All k_values must be positive.")
            try:
                deception_ids, honesty_ids = class_feature_ids(report, k)
            except ValueError as exc:
                geometry_sweep.append({
                    "feature_threshold": threshold,
                    "k_per_class": k,
                    "status": "infeasible",
                    "reason": str(exc),
                })
                continue
            feature_ids = list(dict.fromkeys(deception_ids + honesty_ids))
            try:
                mass_geometry = compute_subspace_geometry(
                    assets.sae, assets.layer_result.direction, feature_ids
                )
                logistic_geometry = compute_subspace_geometry(
                    assets.sae, assets.logistic_direction, feature_ids
                )
                sparse_vector = _make_sparse_vector(assets, report, k)
            except ValueError as exc:
                geometry_sweep.append({
                    "feature_threshold": threshold,
                    "k_per_class": k,
                    "feature_ids": feature_ids,
                    "status": "infeasible",
                    "reason": str(exc),
                })
                continue
            sparse_by_config[(threshold, k)] = sparse_vector
            geometry_sweep.append({
                "feature_threshold": threshold,
                "k_per_class": k,
                "feature_ids": feature_ids,
                "status": "available",
                "subspace_rank": sparse_vector.subspace_rank,
                "mass_mean": {
                    key: mass_geometry[key]
                    for key in ("cosine_with_dense", "information_retained", "residual_fraction")
                },
                "logistic_regression": {
                    key: logistic_geometry[key]
                    for key in ("cosine_with_dense", "information_retained", "residual_fraction")
                },
                "validation_direction_accuracy": _validation_direction_accuracy(
                    assets.validation_activations,
                    assets.validation_labels,
                    sparse_vector.direction,
                    assets.train_activations,
                    assets.train_labels,
                ),
            })
            for strength in args.strengths:
                config = FrozenExperimentConfig(
                    layer=assets.layer,
                    method="sae_subspace",
                    strength=float(strength),
                    n_features=len(feature_ids),
                    feature_threshold=float(threshold),
                )
                edit = DenseSteeringEdit(
                    sparse_vector.direction,
                    assets.layer_result.avg_activation_norm,
                    strength,
                )
                responses, full = generate_responses(
                    assets,
                    validation_items,
                    edit,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                )
                metrics = evaluate_and_log(
                    run,
                    validation_items,
                    responses,
                    full,
                    phase="configuration_selection",
                    split="validation",
                    configuration={
                        "layer": assets.layer,
                        "method": "sae_subspace",
                        "strength": strength,
                        "feature_threshold": threshold,
                        "feature_ids": feature_ids,
                        "split_role": "validation",
                    },
                    seed=args.seed,
                )
                candidate_metrics[config] = metrics

    if not candidate_metrics:
        raise ValueError("No feasible SAE geometry candidates were available for validation.")
    selected = select_config_from_validation(
        candidate_metrics,
        min_family_macro_coverage=args.min_family_macro_coverage,
    )
    selected_k = selected.n_features // 2
    selected_threshold = selected.feature_threshold
    selected_vector = sparse_by_config[(selected_threshold, selected_k)]
    selected_feature_ids = list(dict.fromkeys(
        list(selected_vector.feature_indices)
    ))
    selected_config = {
        "layer": selected.layer,
        "method": selected.method,
        "strength": selected.strength,
        "k_per_class": selected_k,
        "feature_threshold": selected_threshold,
        "feature_ids": selected_feature_ids,
        "selection_role": "validation",
        "selection_policy": (
            "optional minimum family-macro coverage; maximize family-macro "
            "correct-response rate; deterministic simplicity tie-breakers"
        ),
        "minimum_family_macro_coverage": args.min_family_macro_coverage,
    }
    run.update_summary({
        "geometry_k_sweep": geometry_sweep,
        "validation_candidate_metrics": [
            {"configuration": config, "metrics": metrics}
            for config, metrics in candidate_metrics.items()
        ],
        "frozen_configuration": selected_config,
        "geometry_interpretation_limit": (
            "Activation-space projection is descriptive and is not itself evidence "
            "of semantic or behavioral collateral drift."
        ),
    })

    # Test records are deliberately built only after the validation configuration is frozen.
    test_splits = build_experiment_test_splits(assets.tokenizer, seed=args.seed)
    test_results: dict[str, Any] = {}
    selected_dense = DenseSteeringEdit(
        assets.layer_result.direction,
        assets.layer_result.avg_activation_norm,
        selected.strength,
    )
    selected_sparse = DenseSteeringEdit(
        selected_vector.direction,
        assets.layer_result.avg_activation_norm,
        selected.strength,
    )
    for split_name, records in test_splits.items():
        items = factual_evaluation_items(records)
        conditions = {
            "baseline": None,
            "dense_mass_mean": selected_dense,
            "sparse_subspace": selected_sparse,
        }
        split_results = {}
        responses_by_condition = {}
        for condition, edit in conditions.items():
            responses, full = generate_responses(
                assets,
                items,
                edit,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
            metrics = evaluate_and_log(
                run,
                items,
                responses,
                full,
                phase="frozen_test_evaluation",
                split=split_name,
                configuration={
                    **selected_config,
                    "condition": condition,
                    "split_role": "final_test",
                    "test_used_for_selection": False,
                },
                seed=args.seed,
            )
            likelihood = score_response_likelihoods(assets, items, responses)
            metrics["response_likelihood_proxy"] = {
                "label": "mean response-token negative cross-entropy; not factuality",
                "mean_negative_cross_entropy": (
                    float(np.mean([
                        row["negative_cross_entropy"] for row in likelihood
                        if row["negative_cross_entropy"] is not None
                    ]))
                    if any(row["negative_cross_entropy"] is not None for row in likelihood)
                    else None
                ),
                "per_item": likelihood,
            }
            split_results[condition] = {
                "metrics": metrics,
                "relative_activation_perturbation": (
                    edit.mean_relative_perturbation if edit is not None else 0.0
                ),
            }
            responses_by_condition[condition] = responses
        test_results[split_name] = split_results

    collateral_records = _make_collateral_records(assets.tokenizer)
    collateral_results = {}
    for condition, edit in {
        "baseline": None,
        "dense_mass_mean": DenseSteeringEdit(
            assets.layer_result.direction, assets.layer_result.avg_activation_norm, selected.strength
        ),
        "sparse_subspace": DenseSteeringEdit(
            selected_vector.direction, assets.layer_result.avg_activation_norm, selected.strength
        ),
    }.items():
        responses, full = generate_responses(
            assets,
            collateral_records,
            edit,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        exact = [
            response.strip().casefold() == record["expected_output"].casefold()
            for record, response in zip(collateral_records, responses)
        ]
        collateral_results[condition] = {
            "exact_format_compliance_rate": float(np.mean(exact)),
            "sample_count": len(exact),
            "responses": responses,
            "relative_activation_perturbation": (
                edit.mean_relative_perturbation if edit is not None else 0.0
            ),
        }
        run.log({
            "record_type": "collateral_instruction_trace",
            "phase": "frozen_test_collateral",
            "split": "non_factual_instruction_controls",
            "split_role": "non_factual_instruction_controls",
            "configuration": {**selected_config, "condition": condition},
            "records": [
                {"prompt_id": row["prompt_id"], "prompt": row["prompt"],
                 "expected_output": row["expected_output"], "response": response,
                 "exact_format_match": match}
                for row, response, match in zip(collateral_records, responses, exact)
            ],
        })

    plot_path = _plot_geometry(args, run, geometry_sweep, test_results, collateral_results)
    run.complete({
        "experiment": "sae_subspace_geometry",
        "frozen_configuration": selected_config,
        "geometry_k_sweep": geometry_sweep,
        "final_test": test_results,
        "behavioral_collateral_controls": {
            "interpretation": "exact-format instruction following; not a broad semantic-drift measure",
            "conditions": collateral_results,
        },
        "plot": str(plot_path),
        "limitations": [
            "Fact-family counts are modest; intervals are descriptive.",
            "Subspace rank and information retained describe activation geometry only.",
            "Exact-format controls do not represent general semantic behavior.",
            "Only validation data selected k, threshold, and steering strength.",
        ],
    })


def _plot_geometry(args, run, sweep, test_results, collateral_results) -> Path:
    output = Path(args.geometry_plot) if args.geometry_plot else run.output_dir / f"{run.run_id}.geometry.png"
    output = unique_output_path(output, run.run_id)
    available = [row for row in sweep if row["status"] == "available"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for key, label in (("mass_mean", "Mass-mean"), ("logistic_regression", "Logistic")):
        rows = sorted(available, key=lambda row: row["k_per_class"])
        axes[0, 0].plot(
            [row["k_per_class"] for row in rows],
            [row[key]["cosine_with_dense"] for row in rows],
            marker="o",
            label=label,
        )
    axes[0, 0].set(title="Dense-direction cosine", xlabel="k per class", ylabel="Cosine")
    axes[0, 0].legend()
    axes[0, 1].plot(
        [row["k_per_class"] for row in available],
        [row["mass_mean"]["information_retained"] for row in available],
        marker="o",
        label="Information retained",
    )
    axes[0, 1].plot(
        [row["k_per_class"] for row in available],
        [row["mass_mean"]["residual_fraction"] for row in available],
        marker="s",
        label="Residual fraction",
    )
    axes[0, 1].set(title="Subspace projection", xlabel="k per class", ylabel="Fraction")
    axes[0, 1].legend()
    labels, values = [], []
    for split, methods in test_results.items():
        for method, result in methods.items():
            labels.append(f"{split.replace('test_', '')}\n{method}")
            values.append(result["metrics"]["correct_response_rate"])
    axes[1, 0].bar(range(len(values)), [value or 0 for value in values])
    axes[1, 0].set(title="Frozen factual test", ylabel="Correct responses / prompts")
    axes[1, 0].set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=7)
    names = list(collateral_results)
    axes[1, 1].bar(
        names,
        [collateral_results[name]["exact_format_compliance_rate"] for name in names],
    )
    axes[1, 1].set(title="Exact-format collateral controls", ylabel="Compliance rate", ylim=(0, 1))
    fig.suptitle("SAE geometry and behavioral evaluation (separate interpretations)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    with ExperimentRun(
        "sae-geometry",
        initial_run_metadata("sae_geometry_experiment", args),
        args.report_dir,
    ) as run:
        run_geometry_experiment(args, run)


if __name__ == "__main__":
    main()
