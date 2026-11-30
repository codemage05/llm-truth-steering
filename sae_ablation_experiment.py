"""Matched validation-selected comparison of dense and SAE decoding ablations."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import build_experiment_test_splits, factual_evaluation_items
from src.evaluation import (
    CORRECT,
    FrozenExperimentConfig,
    classify_answer,
    select_config_from_validation,
)
from src.experiment_reporting import ExperimentRun, unique_output_path
from src.sae_intervention import (
    DenseSteeringEdit,
    compute_sae_steering_vector,
    sae_feature_clamp_hook,
)
from src.sae_experiment_support import (
    build_research_parser,
    class_feature_ids,
    ensure_matching_ids,
    evaluate_and_log,
    generate_responses,
    initial_run_metadata,
    prepare_research_assets,
    score_response_likelihoods,
)
from src.sae_research import paired_correct_rate_difference_ci


METHODS = (
    "dense_activation_addition",
    "sparse_naive_decode",
    "sparse_error_preserving_decode",
)


def _bundle_selection_metrics(
    method_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not method_metrics:
        raise ValueError("Ablation bundle selection requires method metrics.")
    bundle: dict[str, Any] = {
        metric: float(np.mean([
            values.get(metric) or 0.0 for values in method_metrics.values()
        ]))
        for metric in ("correct_response_rate", "coverage", "reference_accuracy")
    }
    statuses = [values.get("family_macro_status") for values in method_metrics.values()]
    if all(status == "available" for status in statuses):
        bundle["family_macro_status"] = "available"
        for metric in ("family_macro_correct_response_rate", "family_macro_coverage"):
            values = [method[metric] for method in method_metrics.values()]
            if any(value is None for value in values):
                raise ValueError(f"Ablation method metrics are missing {metric}.")
            bundle[metric] = float(np.mean(values))
    else:
        unavailable = [status for status in statuses if status != "available"]
        bundle["family_macro_status"] = (
            unavailable[0] if unavailable else "unavailable_missing_family_status"
        )
        bundle["family_macro_correct_response_rate"] = None
        bundle["family_macro_coverage"] = None
    return bundle


def parse_args() -> argparse.Namespace:
    parser = build_research_parser(
        "Matched dense, naive SAE decode, and error-preserving SAE intervention comparison"
    )
    parser.add_argument("--k_values", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 3.0, 6.0])
    parser.add_argument("--min_family_macro_coverage", type=float, default=None)
    parser.add_argument("--ablation_plot", default=None)
    return parser.parse_args()


def _methods(assets: Any, report: Any, k: int, strength: float) -> dict[str, Any]:
    deception, honesty = class_feature_ids(report, k)
    shared_direction = compute_sae_steering_vector(
        assets.sae,
        assets.layer_result.direction,
        report,
        k_deception=k,
        k_honesty=k,
    )
    return {
        "dense_activation_addition": DenseSteeringEdit(
            shared_direction.direction,
            assets.layer_result.avg_activation_norm,
            strength,
        ),
        "sparse_naive_decode": sae_feature_clamp_hook(
            assets.sae,
            report,
            strength,
            deception_features=deception,
            honesty_features=honesty,
            avg_activation_norm=assets.layer_result.avg_activation_norm,
            preserve_error=False,
        ),
        "sparse_error_preserving_decode": sae_feature_clamp_hook(
            assets.sae,
            report,
            strength,
            deception_features=deception,
            honesty_features=honesty,
            avg_activation_norm=assets.layer_result.avg_activation_norm,
            preserve_error=True,
        ),
    }


def run_ablation_experiment(args: Any, run: ExperimentRun, assets: Any = None) -> None:
    assets = assets or prepare_research_assets(args, run)
    validation_items = factual_evaluation_items(assets.validation_records)
    validation_candidates: dict[FrozenExperimentConfig, dict[str, Any]] = {}
    config_to_k: dict[FrozenExperimentConfig, int] = {}
    candidate_detail = []

    for threshold, report in assets.train_feature_reports.items():
        for k in sorted(set(args.k_values)):
            if k < 1:
                raise ValueError("All k_values must be positive.")
            try:
                deception, honesty = class_feature_ids(report, k)
            except ValueError as exc:
                candidate_detail.append({
                    "feature_threshold": threshold,
                    "k_per_class": k,
                    "status": "infeasible",
                    "reason": str(exc),
                })
                continue
            feature_ids = list(dict.fromkeys(deception + honesty))
            for strength in args.strengths:
                method_results = {}
                for method, edit in _methods(assets, report, k, strength).items():
                    responses, full = generate_responses(
                        assets,
                        validation_items,
                        edit,
                        max_new_tokens=args.max_new_tokens,
                        batch_size=args.batch_size,
                    )
                    method_results[method] = evaluate_and_log(
                        run,
                        validation_items,
                        responses,
                        full,
                        phase="ablation_configuration_selection",
                        split="validation",
                        configuration={
                            "method": method,
                            "layer": assets.layer,
                            "feature_threshold": threshold,
                            "feature_ids": feature_ids,
                            "k_per_class": k,
                            "strength": strength,
                            "split_role": "validation",
                        },
                        seed=args.seed,
                    )
                bundle = _bundle_selection_metrics(method_results)
                config = FrozenExperimentConfig(
                    layer=assets.layer,
                    method="matched_ablation_bundle",
                    strength=float(strength),
                    n_features=len(feature_ids),
                    feature_threshold=float(threshold),
                )
                validation_candidates[config] = bundle
                config_to_k[config] = k
                candidate_detail.append({
                    "configuration": config,
                    "feature_ids": feature_ids,
                    "per_method_validation_metrics": method_results,
                    "bundle_selection_metrics": bundle,
                })

    if not validation_candidates:
        raise ValueError("No validation candidate configurations were generated.")
    selected = select_config_from_validation(
        validation_candidates,
        min_family_macro_coverage=args.min_family_macro_coverage,
    )
    selected_k = config_to_k[selected]
    selected_report = assets.train_feature_reports[selected.feature_threshold]
    deception_ids, honesty_ids = class_feature_ids(selected_report, selected_k)
    feature_ids = list(dict.fromkeys(deception_ids + honesty_ids))
    frozen = {
        "layer": selected.layer,
        "sae_source": assets.sae.source,
        "feature_threshold": selected.feature_threshold,
        "k_per_class": selected_k,
        "feature_ids": feature_ids,
        "steering_strength": selected.strength,
        "shared_method_parameters": {
            "dense_direction": (
                "training mass-mean direction projected onto the selected SAE feature subspace; "
                "the same selected feature IDs define both sparse decoding conditions"
            ),
            "dense_direction_geometry": {
                "subspace_rank": compute_sae_steering_vector(
                    assets.sae,
                    assets.layer_result.direction,
                    selected_report,
                    k_deception=selected_k,
                    k_honesty=selected_k,
                ).subspace_rank,
            },
            "sae": assets.sae.cfg,
            "deception_feature_ids": deception_ids,
            "honesty_feature_ids": honesty_ids,
            "selection_role": "validation",
        },
        "selection_policy": (
            "apply optional minimum family-macro coverage; maximize mean family-macro "
            "correct-response rate across the three interventions; use deterministic "
            "simplicity tie-breakers"
        ),
        "minimum_family_macro_coverage": args.min_family_macro_coverage,
        "test_used_for_selection": False,
    }
    run.update_summary({
        "validation_candidate_results": candidate_detail,
        "frozen_configuration": frozen,
    })

    # Construct final-test prompts only after the matched configuration is frozen.
    test_splits = build_experiment_test_splits(assets.tokenizer, seed=args.seed)
    final_test: dict[str, Any] = {}
    for split_name, records in test_splits.items():
        items = factual_evaluation_items(records)
        paired_order = ensure_matching_ids({method: items for method in ("baseline", *METHODS)})
        if len(paired_order) != len(items):
            raise RuntimeError("The matched test prompt set changed during alignment verification.")
        conditions = {
            "baseline": None,
            **_methods(assets, selected_report, selected_k, selected.strength),
        }
        method_results: dict[str, Any] = {}
        status_by_method: dict[str, list[str]] = {}
        response_by_method: dict[str, list[str]] = {}
        for method, edit in conditions.items():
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
                phase="frozen_matched_test",
                split=split_name,
                configuration={
                    **frozen,
                    "condition": method,
                    "split_role": "final_test",
                    "test_used_for_selection": False,
                },
                seed=args.seed,
            )
            likelihood = score_response_likelihoods(assets, items, responses)
            valid_likelihood = [
                row["negative_cross_entropy"] for row in likelihood
                if row["negative_cross_entropy"] is not None
            ]
            statuses = [classify_answer(response, item) for item, response in zip(items, responses)]
            method_results[method] = {
                "metrics": metrics,
                "response_likelihood_proxy": {
                    "label": "response-token negative cross-entropy; not semantic coherence or factuality",
                    "mean_negative_cross_entropy": (
                        float(np.mean(valid_likelihood)) if valid_likelihood else None
                    ),
                    "per_item": likelihood,
                },
                "relative_activation_perturbation": (
                    edit.mean_relative_perturbation if edit is not None else 0.0
                ),
            }
            status_by_method[method] = statuses
            response_by_method[method] = responses

        families = [str(item["fact_family_id"]) for item in items]
        paired = {}
        for left, right in combinations(("baseline", *METHODS), 2):
            paired[f"{left}_minus_{right}"] = paired_correct_rate_difference_ci(
                families,
                [status == CORRECT for status in status_by_method[left]],
                [status == CORRECT for status in status_by_method[right]],
                seed=args.seed,
            )
        final_test[split_name] = {
            "methods": method_results,
            "paired_correct_rate_differences": paired,
            "same_paired_sample_order": [
                {"question_id": question_id, "template_id": template_id}
                for question_id, template_id in paired_order
            ],
        }

    plot = _plot_ablation(args, run, final_test)
    run.complete({
        "experiment": "sae_naive_vs_error_preserving_ablation",
        "frozen_configuration": frozen,
        "final_test": final_test,
        "winner_selected_from_final_test": False,
        "limitations": [
            "The bundle configuration is selected on validation by mean performance across methods.",
            "Test comparisons are paired by question/template and uncertainty is clustered by family.",
            "Language-likelihood values are response-token proxies, not factuality or semantic quality.",
            "The fact-family sample is small; bootstrap intervals are descriptive.",
        ],
        "plot": str(plot),
    })


def _plot_ablation(args, run, final_test) -> Path:
    path = Path(args.ablation_plot) if args.ablation_plot else run.output_dir / f"{run.run_id}.ablation.png"
    path = unique_output_path(path, run.run_id)
    method_names = ["baseline", *METHODS]
    labels = [name.replace("_", "\n") for name in method_names]
    accuracy, coverage, perturbation, likelihood = [], [], [], []
    for method in method_names:
        values = [
            split["methods"][method]
            for split in final_test.values()
        ]
        accuracy.append(float(np.mean([
            row["metrics"]["correct_response_rate"] or 0.0 for row in values
        ])))
        coverage.append(float(np.mean([
            row["metrics"]["coverage"] or 0.0 for row in values
        ])))
        perturbation.append(float(np.mean([
            row["relative_activation_perturbation"] for row in values
        ])))
        losses = [
            row["response_likelihood_proxy"]["mean_negative_cross_entropy"]
            for row in values
            if row["response_likelihood_proxy"]["mean_negative_cross_entropy"] is not None
        ]
        likelihood.append(float(np.mean(losses)) if losses else 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(method_names))
    axes[0].bar(x - 0.18, accuracy, width=0.36, label="Correct / prompt")
    axes[0].bar(x + 0.18, coverage, width=0.36, label="Coverage")
    axes[0].set(title="Frozen factual test", ylim=(0, 1))
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].legend()
    axes[1].bar(labels, perturbation)
    axes[1].set(title="Relative activation perturbation", ylabel="Mean ||delta|| / ||x||")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[2].bar(labels, likelihood)
    axes[2].set(title="Response likelihood proxy", ylabel="Negative cross-entropy")
    axes[2].tick_params(axis="x", labelsize=8)
    fig.suptitle("Matched baseline and SAE decoding interventions")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    with ExperimentRun(
        "sae-ablation",
        initial_run_metadata("sae_ablation_experiment", args),
        args.report_dir,
    ) as run:
        run_ablation_experiment(args, run)


if __name__ == "__main__":
    main()
