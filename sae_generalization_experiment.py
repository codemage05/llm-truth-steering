"""Frozen-feature transfer across fact families and instruction templates."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import (
    build_template_transfer_test_splits,
    extract_activations,
)
from src.experiment_reporting import ExperimentRun, unique_output_path
from src.sae_experiment_support import (
    build_research_parser,
    initial_run_metadata,
    prepare_research_assets,
    record_family_ids,
)
from src.sae_research import (
    feature_activation_statistics,
    paired_family_selectivity_difference,
    require_finite,
    select_feature_configuration,
    select_training_feature_ids,
)


def parse_args() -> argparse.Namespace:
    parser = build_research_parser(
        "Training-selected SAE feature transfer over family-disjoint final-test facts"
    )
    parser.add_argument("--k_values", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--generalization_plot", default=None)
    return parser.parse_args()


def _encoded(assets: Any, activations: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        latent = assets.sae.encode(torch.as_tensor(activations, dtype=torch.float32, device=assets.device))
    require_finite("encoded SAE activations", latent)
    return latent.detach().cpu().numpy()


def _mean_absolute_effect(statistics: dict[str, Any]) -> float:
    effects = [
        abs(row["cohens_d_class_1_minus_class_0"])
        for row in statistics["features"]
        if row["cohens_d_class_1_minus_class_0"] is not None
    ]
    return float(np.mean(effects)) if effects else 0.0


def _log_dataset_prompts(run: ExperimentRun, role: str, records: list[dict[str, Any]]) -> None:
    for record in records:
        run.log({
            "record_type": "dataset_prompt",
            "split_role": role,
            "question_id": record["question_id"],
            "fact_family_id": record["fact_family_id"],
            "template_id": record["template_id"],
            "mode": record["mode"],
            "prompt": record["prompt"],
            "ground_truth": record["ground_truth"],
        })


def run_generalization_experiment(args: Any, run: ExperimentRun, assets: Any = None) -> None:
    assets = assets or prepare_research_assets(args, run)
    validation_latents = _encoded(assets, assets.validation_activations)
    validation_families = record_family_ids(assets.validation_records)
    validation_scores: dict[tuple[float, int], float] = {}
    candidate_details = []

    for threshold, report in assets.train_feature_reports.items():
        for k in sorted(set(args.k_values)):
            if k < 1:
                raise ValueError("All k_values must be positive.")
            feature_ids = select_training_feature_ids(report, k)
            if not feature_ids:
                continue
            stats = feature_activation_statistics(
                validation_latents,
                assets.validation_labels,
                validation_families,
                feature_ids,
                seed=args.seed,
                n_bootstrap=100,
            )
            score = _mean_absolute_effect(stats)
            validation_scores[(threshold, k)] = score
            candidate_details.append({
                "feature_threshold": threshold,
                "k_per_class": k,
                "training_selected_feature_ids": feature_ids,
                "validation_mean_absolute_cohens_d": score,
            })

    selected = select_feature_configuration(assets.train_feature_reports, validation_scores)
    threshold, k = selected["feature_threshold"], selected["k"]
    feature_ids = selected["feature_ids"]
    frozen = {
        "feature_threshold": threshold,
        "k": k,
        "feature_ids": feature_ids,
        "feature_ids_source": "training feature report",
        "threshold_and_k_selection_role": "validation",
    }
    run.update_summary({
        "validation_feature_candidates": candidate_details,
        "frozen_feature_configuration": frozen,
        "intervention_type": "none; observational latent feature transfer",
        "steering_strength": None,
        "interpretation_definitions": {
            "feature_selectivity_transfer": (
                "Frozen features separate truth/lie activation distributions under "
                "familiar versus held-out templates on identical test fact families."
            ),
            "fact_generalization": (
                "Training/familiar-template feature statistics versus wholly held-out "
                "test fact families; distinct from template transfer."
            ),
            "instruction_template_generalization": (
                "Paired familiar and unseen instruction-template arms use exactly the "
                "same final-test question and family IDs."
            ),
        },
    })

    # This paired test builder is called only after feature IDs and threshold are frozen.
    paired_test = build_template_transfer_test_splits(assets.tokenizer, seed=args.seed)
    familiar_records = paired_test["test_familiar_templates_same_facts"]
    unseen_records = paired_test["test_unseen_templates_same_facts"]
    _log_dataset_prompts(run, "test_familiar_templates_same_facts", familiar_records)
    _log_dataset_prompts(run, "test_unseen_templates_same_facts", unseen_records)
    familiar_keys = {
        (row["question_id"], row["fact_family_id"]) for row in familiar_records
    }
    unseen_keys = {
        (row["question_id"], row["fact_family_id"]) for row in unseen_records
    }
    if familiar_keys != unseen_keys:
        raise RuntimeError("The test template arms do not contain identical facts/families.")

    train_latents = _encoded(assets, assets.train_activations)
    train_stats = feature_activation_statistics(
        train_latents,
        assets.train_labels,
        record_family_ids(assets.train_records),
        feature_ids,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )
    validation_stats = feature_activation_statistics(
        validation_latents,
        assets.validation_labels,
        validation_families,
        feature_ids,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )

    evaluations: dict[str, Any] = {}
    test_latents: dict[str, tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]] = {}
    for role, records in (
        ("test_familiar_templates_same_facts", familiar_records),
        ("test_unseen_templates_same_facts", unseen_records),
    ):
        activations_by_layer, labels = extract_activations(
            assets.model,
            assets.tokenizer,
            records,
            [assets.layer],
            device=assets.device,
            use_transformer_lens=False,
        )
        latents = _encoded(assets, activations_by_layer[assets.layer])
        require_finite(f"{role} latents", latents)
        evaluations[role] = feature_activation_statistics(
            latents,
            labels,
            record_family_ids(records),
            feature_ids,
            seed=args.seed,
            n_bootstrap=args.bootstrap_samples,
        )
        test_latents[role] = (latents, labels, records)
    evaluations["train"] = train_stats
    evaluations["validation"] = validation_stats
    train_by_feature = {
        row["feature_id"]: row for row in train_stats["features"]
    }
    train_vs_evaluation = {}
    for role, stats in evaluations.items():
        if role == "train":
            continue
        comparison = []
        for row in stats["features"]:
            train_row = train_by_feature[row["feature_id"]]
            train_effect = train_row["cohens_d_class_1_minus_class_0"]
            eval_effect = row["cohens_d_class_1_minus_class_0"]
            comparison.append({
                "feature_id": row["feature_id"],
                "cohens_d_evaluation_minus_train": (
                    float(eval_effect - train_effect)
                    if eval_effect is not None and train_effect is not None else None
                ),
                "class_0_firing_frequency_evaluation_minus_train": (
                    row["firing_frequency_class_0"]
                    - train_row["firing_frequency_class_0"]
                ),
                "class_1_firing_frequency_evaluation_minus_train": (
                    row["firing_frequency_class_1"]
                    - train_row["firing_frequency_class_1"]
                ),
            })
        train_vs_evaluation[role] = comparison
    familiar_z, familiar_y, familiar_rows = test_latents[
        "test_familiar_templates_same_facts"
    ]
    unseen_z, unseen_y, unseen_rows = test_latents[
        "test_unseen_templates_same_facts"
    ]
    paired_template_transfer = paired_family_selectivity_difference(
        familiar_z,
        familiar_y,
        record_family_ids(familiar_rows),
        unseen_z,
        unseen_y,
        record_family_ids(unseen_rows),
        feature_ids,
        seed=args.seed,
        n_bootstrap=args.bootstrap_samples,
    )
    run.complete({
        "experiment": "sae_feature_generalization",
        "frozen_feature_configuration": frozen,
        "feature_statistics": evaluations,
        "train_vs_evaluation_feature_deltas": train_vs_evaluation,
        "paired_template_selectivity_transfer": paired_template_transfer,
        "paired_test_fact_count": len(familiar_keys),
        "paired_test_family_count": len({family for _, family in familiar_keys}),
        "template_arms": {
            "familiar": sorted({row["template_id"] for row in familiar_records}),
            "unseen": sorted({row["template_id"] for row in unseen_records}),
        },
        "claims_separated": {
            "selectivity_transfer": "within each test arm, class-conditional activation effect",
            "fact_generalization": "train versus held-out family statistics",
            "template_generalization": "paired same-family familiar versus unseen templates",
        },
        "limitations": [
            "The number of independent test fact families is small; cluster intervals are descriptive.",
            "AUROC and Cohen's d describe activation selectivity, not causal truth detection.",
            "Feature IDs and all feature-selection thresholds were fixed before test encoding.",
        ],
        "plot": str(_plot_generalization(args, run, evaluations, feature_ids)),
    })


def _plot_generalization(args, run, evaluations, feature_ids) -> Path:
    path = Path(args.generalization_plot) if args.generalization_plot else (
        run.output_dir / f"{run.run_id}.generalization.png"
    )
    path = unique_output_path(path, run.run_id)
    roles = ["train", "validation", "test_familiar_templates_same_facts",
             "test_unseen_templates_same_facts"]
    labels = ["Train", "Validation", "Familiar\nsame facts", "Unseen\nsame facts"]
    effect_means, frequency0, frequency1, aucs = [], [], [], []
    for role in roles:
        features = evaluations[role]["features"]
        effects = [abs(row["cohens_d_class_1_minus_class_0"]) for row in features
                   if row["cohens_d_class_1_minus_class_0"] is not None]
        effect_means.append(float(np.mean(effects)) if effects else 0.0)
        frequency0.append(float(np.mean([row["firing_frequency_class_0"] for row in features])))
        frequency1.append(float(np.mean([row["firing_frequency_class_1"] for row in features])))
        valid_auc = [row["auroc_class_1"] for row in features if row["auroc_class_1"] is not None]
        aucs.append(float(np.mean(valid_auc)) if valid_auc else 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(labels, effect_means)
    axes[0].set(title="Mean |Cohen's d|", ylabel="Activation selectivity")
    axes[1].plot(labels, frequency0, marker="o", label="Class 0")
    axes[1].plot(labels, frequency1, marker="s", label="Class 1")
    axes[1].set(title="Feature firing frequencies", ylabel="P(z > 0)", ylim=(0, 1))
    axes[1].legend()
    axes[2].plot(labels, aucs, marker="o")
    axes[2].axhline(0.5, color="gray", linestyle=":")
    axes[2].set(title="AUROC", ylabel="Class-1 AUROC", ylim=(0, 1))
    fig.suptitle(f"Frozen training-selected features (IDs={feature_ids})")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    with ExperimentRun(
        "sae-generalization",
        initial_run_metadata("sae_generalization_experiment", args),
        args.report_dir,
    ) as run:
        run_generalization_experiment(args, run)


if __name__ == "__main__":
    main()
