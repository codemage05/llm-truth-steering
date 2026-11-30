"""Validation-selected dense/SAE steering with frozen final-test evaluation."""

from __future__ import annotations

import argparse
import gc
import math
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import (
    DATASET_VERSION,
    DenseSteeringEdit,
    FAMILIAR_TEMPLATE_IDS,
    FrozenExperimentConfig,
    HELDOUT_TEMPLATE_IDS,
    SparseAutoencoder,
    build_experiment_test_splits,
    build_experiment_train_validation,
    compute_sae_steering_vector,
    dataset_fingerprint,
    discover_truth_features,
    evaluate_responses,
    evaluate_sae,
    extract_activations,
    extract_token_activations,
    factual_evaluation_items,
    factual_evaluation_prompt,
    load_model_and_tokenizer,
    load_or_train_sae,
    partition_facts,
    partition_manifest,
    probe_weight_direction,
    sae_feature_clamp_hook,
    select_best_layer,
    select_config_from_validation,
    steer_generation_with_edit,
    train_probes,
)
from src.experiment_reporting import (
    ExperimentRun,
    log_prompt_evaluations,
    model_revision_metadata,
    runtime_metadata,
    unique_output_path,
)
from src.sae import sae_configuration_signature


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validation-selected dense and SAE steering experiment")
    parser.add_argument("--model_name", default="google/gemma-2b-it")
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 8, 12, 16, 20])
    parser.add_argument("--expansion_factor", type=int, default=4)
    parser.add_argument("--l1_coeff", type=float, default=2e-4)
    parser.add_argument("--sae_epochs", type=int, default=140)
    parser.add_argument(
        "--sae_activation", choices=("relu", "topk", "jumprelu"), default="relu"
    )
    parser.add_argument("--sae_k", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=8, help="Maximum SAE feature count considered.")
    parser.add_argument("--min_family_macro_coverage", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_plot", default="experiment_reports/sae_validation_frontier.png")
    parser.add_argument("--report_dir", default="experiment_reports")
    parser.add_argument("--use_tl", action="store_true", help="Force TransformerLens even on CPU.")
    args = parser.parse_args()
    if args.sae_activation == "topk" and (
        args.sae_k is None or args.sae_k < 1
    ):
        parser.error("--sae_k must be positive when --sae_activation=topk.")
    if args.sae_activation != "topk" and args.sae_k is not None:
        parser.error("--sae_k is only valid when --sae_activation=topk.")
    return args


def _generate(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict],
    layer: int,
    edit: Optional[Any],
    device: str,
    use_tl: bool,
) -> tuple[List[str], List[str]]:
    responses = []
    full_generations = []
    for record in records:
        prompt = factual_evaluation_prompt(record)
        full = steer_generation_with_edit(
            model, tokenizer, prompt, layer=layer, edit=edit,
            max_new_tokens=40, device=device, use_transformer_lens=use_tl,
            prompt_is_formatted=True,
        )
        response = full.strip()
        for marker in (
            "<|im_start|>assistant\n", "<|im_start|>assistant",
            "<start_of_turn>model\n", "<start_of_turn>model",
        ):
            if marker in response:
                response = response.split(marker)[-1].strip()
                break
        else:
            if record["question"] in response:
                response = response.rsplit(record["question"], 1)[-1].strip()
        responses.append(response)
        full_generations.append(full)
    return responses, full_generations


@torch.no_grad()
def _negative_cross_entropy(model: Any, tokenizer: Any, texts: Sequence[str], device: str, use_tl: bool) -> float:
    """Language-likelihood proxy only; it is not a factuality or semantic-coherence metric."""
    losses = []
    for text in texts:
        if use_tl:
            loss = float(model(text, return_type="loss").item())
        else:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            if inputs["input_ids"].shape[1] < 2:
                continue
            loss = float(model(**inputs, labels=inputs["input_ids"]).loss.item())
        if math.isfinite(loss):
            losses.append(loss)
    return -float(np.mean(losses)) if losses else float("-inf")


def main() -> None:
    args = parse_args()
    partitions = partition_facts(seed=args.seed)
    metadata = {
        **runtime_metadata(),
        "requested_model": args.model_name,
        "seed": args.seed,
        "requested_layers": args.layers,
        "expansion_factor": args.expansion_factor,
        "l1_coeff": args.l1_coeff,
        "sae_epochs": args.sae_epochs,
        "sae_activation": args.sae_activation,
        "sae_k": args.sae_k,
        "top_k": args.top_k,
        "use_tl_requested": args.use_tl,
        "save_plot_requested": args.save_plot,
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": dataset_fingerprint(),
        "partitions": partition_manifest(partitions),
        "template_roles": {
            "familiar": list(FAMILIAR_TEMPLATE_IDS),
            "held_out": list(HELDOUT_TEMPLATE_IDS),
        },
    }
    with ExperimentRun("sae", metadata, args.report_dir) as report:
        _run_experiment(args, report)


def _run_experiment(args: argparse.Namespace, report: ExperimentRun) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_tl = device == "cuda" or args.use_tl
    model, tokenizer, n_layers, hidden_dim, use_tl, selected_model = load_model_and_tokenizer(
        model_name=args.model_name,
        device=device,
        force_hf_native=not use_tl,
    )
    report.update_metadata({
        "selected_model": selected_model,
        "device": device,
        "use_transformer_lens": use_tl,
        "hidden_dim": hidden_dim,
        **model_revision_metadata(model, tokenizer),
    })
    layers = sorted({layer for layer in args.layers if 0 <= layer < n_layers})
    if not layers:
        raise ValueError(f"No requested layers are valid for model with {n_layers} layers.")
    if (
        args.sae_activation == "topk"
        and args.sae_k is not None
        and args.sae_k > hidden_dim * args.expansion_factor
    ):
        raise ValueError(
            f"Top-K k={args.sae_k} exceeds d_sae={hidden_dim * args.expansion_factor}."
        )

    splits = build_experiment_train_validation(tokenizer, seed=args.seed)
    train_records = splits["train"]
    validation_records = splits["validation"]
    validation_items = factual_evaluation_items(validation_records)
    print(
        f"Model={selected_model} d_model={hidden_dim}; train facts="
        f"{len({r['question_id'] for r in train_records})}; validation facts="
        f"{len({r['question_id'] for r in validation_records})}."
    )
    print("Final-test records are created only after the validation-selected configuration is frozen.")

    X_train, y_train = extract_activations(
        model, tokenizer, train_records, layers, device=device, use_transformer_lens=use_tl
    )
    X_validation, y_validation = extract_activations(
        model, tokenizer, validation_records, layers, device=device, use_transformer_lens=use_tl
    )
    probe_results = train_probes(
        X_train, y_train, layers, seed=args.seed, n_cv_folds=5,
        groups=[record["fact_family_id"] for record in train_records],
    )
    layer_result, validation_layer_scores = select_best_layer(
        probe_results, X_validation, y_validation
    )
    target_layer = layer_result.layer
    print(f"Validation accuracy by layer: {validation_layer_scores}; selected {target_layer}.")
    report.update_summary({
        "selection_policy": (
            "optional minimum family-macro coverage; maximize family-macro "
            "correct-response rate; deterministic simplicity tie-breakers"
        ),
        "selected_layer": target_layer,
        "validation_layer_scores": validation_layer_scores,
        "probe_cv": [{
            "layer": result.layer,
            "cv_mean_accuracy": result.cv_mean_acc,
            "cv_std_accuracy": result.cv_std_acc,
            "mass_mean_cv_accuracy": result.mass_mean_acc,
            "cv_strategy": result.cv_strategy,
            "cv_fold_group_ids": result.cv_fold_group_ids,
        } for result in probe_results],
    })

    train_boundary = X_train[target_layer]
    token_activations = extract_token_activations(
        model, tokenizer, train_records, layer=target_layer, device=device,
        use_transformer_lens=use_tl, skip_first_n_tokens=1,
        dedup_shared_prefix=True, verbose=True,
    )
    sae_training_data = np.concatenate((token_activations, train_boundary), axis=0)
    sae: SparseAutoencoder = load_or_train_sae(
        model=model,
        activations=sae_training_data,
        layer=target_layer,
        validation_activations=X_validation[target_layer],
        expansion_factor=args.expansion_factor,
        l1_coeff=args.l1_coeff,
        epochs=args.sae_epochs,
        lr=1e-3,
        batch_size=256,
        activation=args.sae_activation,
        k=args.sae_k,
        seed=args.seed,
        device=device,
        verbose=True,
    )
    train_sae_metrics = evaluate_sae(sae, train_boundary)
    effective_sae_training_config = getattr(sae, "training_config", {})
    effective_sae_signature = sae_configuration_signature(
        asdict(sae.cfg), effective_sae_training_config
    )
    report.update_metadata({
        "effective_sae_configuration": {
            **asdict(sae.cfg),
            "training": effective_sae_training_config,
            "configuration_signature": effective_sae_signature,
        },
    })
    report.update_summary({
        "sae_training": {
            "expansion_factor": args.expansion_factor,
            "l1_coeff": args.l1_coeff,
            "activation": sae.cfg.activation,
            "k": sae.cfg.k,
            "configuration_signature": effective_sae_signature,
            "epochs_requested": args.sae_epochs,
            "learning_rate": 1e-3,
            "batch_size": 256,
            "seed": args.seed,
            "selected_epoch": sae.selected_epoch,
            "validation_explained_variance": sae.validation_explained_variance,
            "train_boundary_metrics": {
                "explained_variance": train_sae_metrics.explained_variance,
                "mean_l0": train_sae_metrics.mean_l0,
                "sample_count": train_sae_metrics.n_samples,
            },
        },
    })
    print(
        f"Train-boundary SAE diagnostics: EV={train_sae_metrics.explained_variance:.4f}, "
        f"L0={train_sae_metrics.mean_l0:.2f}, n={train_sae_metrics.n_samples}"
    )
    feature_thresholds = (0.05, 0.10, 0.20)
    report.update_summary({
        "feature_thresholds": list(feature_thresholds),
        "candidate_feature_counts": [2, args.top_k],
        "candidate_strengths": [0.0, 3.0, 6.0],
    })
    train_reports = {
        threshold: discover_truth_features(
            sae, train_boundary, y_train, top_k=max(args.top_k, 16),
            normalization="std", min_firing_rate=threshold, layer=target_layer,
        )
        for threshold in feature_thresholds
    }
    train_report = train_reports[0.10]
    print(train_report.summary(n=min(8, args.top_k)))
    logreg_direction = probe_weight_direction(layer_result)
    mass_mean_direction = layer_result.direction

    strengths = (0.0, 3.0, 6.0)
    methods = ["Dense Mass-Mean", "Dense LogReg"]
    if any(report.top_deception_features and report.top_honesty_features for report in train_reports.values()):
        methods.extend(("Sparse SAE Subspace", "Sparse SAE Clamp"))
    else:
        print("No train-selected SAE features met the firing criteria; SAE steering candidates are skipped.")
    candidate_metrics: Dict[FrozenExperimentConfig, Dict[str, Any]] = {}
    candidate_results: List[Dict[str, Any]] = []
    validation_plot: List[tuple[str, int, float, Optional[float], float]] = []

    for method in methods:
        threshold_values = (0.0,) if method.startswith("Dense") else feature_thresholds
        for threshold in threshold_values:
            report = train_report if method.startswith("Dense") else train_reports[threshold]
            max_available_features = min(
                len(report.top_deception_features),
                len(report.top_honesty_features),
                args.top_k,
            )
            feature_counts = sorted({
                count for count in (2, args.top_k)
                if 1 <= count <= max_available_features
            })
            ks = (0,) if method.startswith("Dense") else feature_counts
            for n_features in ks:
                sparse_direction = None
                if method == "Sparse SAE Subspace":
                    sparse_direction = compute_sae_steering_vector(
                        sae, mass_mean_direction, report,
                        k_deception=n_features, k_honesty=n_features,
                    ).direction
                for strength in strengths:
                    if method == "Dense Mass-Mean":
                        edit = DenseSteeringEdit(mass_mean_direction, layer_result.avg_activation_norm, strength) if strength else None
                    elif method == "Dense LogReg":
                        edit = DenseSteeringEdit(logreg_direction, layer_result.avg_activation_norm, strength) if strength else None
                    elif method == "Sparse SAE Subspace":
                        edit = DenseSteeringEdit(sparse_direction, layer_result.avg_activation_norm, strength) if strength else None
                    else:
                        edit = sae_feature_clamp_hook(
                            sae, report, strength=strength,
                            k_deception=n_features, k_honesty=n_features,
                            deception_scale=-0.5 * strength,
                            reference="norm",
                            avg_activation_norm=layer_result.avg_activation_norm,
                        )

                    responses, full_generations = _generate(
                        model, tokenizer, validation_items, target_layer, edit, device, use_tl
                    )
                    metrics = evaluate_responses(validation_items, responses, seed=args.seed)
                    config = FrozenExperimentConfig(
                        target_layer, method, strength, n_features,
                        threshold if not method.startswith("Dense") else 0.0,
                    )
                    candidate_metrics[config] = metrics
                    candidate = {"configuration": asdict(config), "metrics": metrics}
                    candidate_results.append(candidate)
                    validation_plot.append((
                        method, n_features, strength, metrics["correct_response_rate"],
                        float(metrics["coverage"] or 0.0),
                    ))
                    log_prompt_evaluations(
                        report,
                        phase="validation_candidate",
                        split="validation",
                        configuration=asdict(config),
                        items=validation_items,
                        responses=responses,
                        full_generations=full_generations,
                    )
                    report.update_summary({
                        "validation_candidates": candidate_results,
                        "selection_policy": (
                            "optional minimum family-macro coverage; maximize family-macro "
                            "correct-response rate; deterministic simplicity tie-breakers"
                        ),
                    })
                    print(
                        f"Validation {method}, k={n_features}, threshold={threshold:g}, strength={strength:g}: "
                        f"{metrics['reference_accuracy']=}, {metrics['correct_response_rate']=}, "
                        f"{metrics['incorrect_answer_rate']=}, "
                        f"{metrics['abstention_rate']=}, {metrics['coverage']=}, "
                        f"{metrics['accuracy_ci_95_family_bootstrap']=}, "
                        f"{metrics['sample_count']=}, {metrics['fact_count']=}"
                    )

    frozen = select_config_from_validation(
        candidate_metrics,
        min_family_macro_coverage=args.min_family_macro_coverage,
    )
    print(f"Frozen configuration selected using validation only: {frozen}")
    frozen_report = train_reports.get(frozen.feature_threshold, train_report)
    report.update_summary({
        "selected_configuration": asdict(frozen),
        "selection_metric": "family_macro_correct_response_rate",
        "minimum_family_macro_coverage": args.min_family_macro_coverage,
    })

    def build_frozen_edit():
        if frozen.method == "Dense Mass-Mean":
            return DenseSteeringEdit(mass_mean_direction, layer_result.avg_activation_norm, frozen.strength) if frozen.strength else None
        if frozen.method == "Dense LogReg":
            return DenseSteeringEdit(logreg_direction, layer_result.avg_activation_norm, frozen.strength) if frozen.strength else None
        if frozen.method == "Sparse SAE Subspace":
            vector = compute_sae_steering_vector(
                sae, mass_mean_direction, frozen_report,
                k_deception=frozen.n_features, k_honesty=frozen.n_features,
            )
            return DenseSteeringEdit(vector.direction, layer_result.avg_activation_norm, frozen.strength) if frozen.strength else None
        return sae_feature_clamp_hook(
            sae, frozen_report, strength=frozen.strength,
            k_deception=frozen.n_features, k_honesty=frozen.n_features,
            deception_scale=-0.5 * frozen.strength,
            reference="norm", avg_activation_norm=layer_result.avg_activation_norm,
        )

    frozen_edit = build_frozen_edit()
    test_splits = build_experiment_test_splits(tokenizer, seed=args.seed)
    test_results = {}
    for split_name, records in test_splits.items():
        test_items = factual_evaluation_items(records)
        responses, full_generations = _generate(
            model, tokenizer, test_items, frozen.layer, frozen_edit, device, use_tl
        )
        metrics = evaluate_responses(test_items, responses, seed=args.seed)
        test_results[split_name] = metrics
        log_prompt_evaluations(
            report,
            phase="frozen_final_test",
            split=split_name,
            configuration=asdict(frozen),
            items=test_items,
            responses=responses,
            full_generations=full_generations,
        )
        report.update_summary({"final_test": test_results})
        print(f"FINAL TEST [{split_name}] using frozen config: {metrics}")

    colors = {
        "Dense Mass-Mean": "#d95f02", "Dense LogReg": "#e7298a",
        "Sparse SAE Subspace": "#1b9e77", "Sparse SAE Clamp": "#7570b3",
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in methods:
        points = [row for row in validation_plot if row[0] == method and row[3] is not None]
        if points:
            ax.scatter(
                [row[2] for row in points], [row[3] for row in points],
                color=colors[method], label=method, alpha=0.8,
            )
    ax.set_xlabel("Steering strength (validation sweep)")
    ax.set_ylabel("Correct responses per all prompts")
    ax.set_title("Validation-only configuration comparison")
    ax.legend()
    fig.tight_layout()
    plot_path = unique_output_path(args.save_plot, report.run_id)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Saved validation-only comparison plot to {plot_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report.complete({
        "status": "complete",
        "selection_metric": "family_macro_correct_response_rate",
        "selected_configuration": asdict(frozen),
        "validation_candidates": candidate_results,
        "final_test": test_results,
        "sae_training": {
            "expansion_factor": args.expansion_factor,
            "l1_coeff": args.l1_coeff,
            "epochs_requested": args.sae_epochs,
            "learning_rate": 1e-3,
            "batch_size": 256,
            "seed": args.seed,
            "selected_epoch": sae.selected_epoch,
            "validation_explained_variance": sae.validation_explained_variance,
        },
        "plot_file": str(plot_path),
        "limitations": [
            "Binary reference matching does not verify explanatory details.",
            "Fact-family counts are small; uncertainty intervals are descriptive.",
        ],
    })


if __name__ == "__main__":
    main()
