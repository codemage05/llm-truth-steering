"""Validation-selected dense steering sweep with a single frozen final-test evaluation."""

import argparse
import gc
import math
from dataclasses import asdict
from typing import Any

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
    build_experiment_test_splits,
    build_experiment_train_validation,
    dataset_fingerprint,
    evaluate_responses,
    extract_activations,
    factual_evaluation_items,
    factual_evaluation_prompt,
    load_model_and_tokenizer,
    partition_facts,
    partition_manifest,
    select_best_layer,
    select_config_from_validation,
    train_probes,
    steer_generation_with_edit,
)
from src.experiment_reporting import (
    ExperimentRun,
    log_prompt_evaluations,
    model_revision_metadata,
    runtime_metadata,
    unique_output_path,
)
from src.sae_research import response_token_negative_cross_entropy


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="google/gemma-2b-it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_dir", default="experiment_reports")
    parser.add_argument("--save_plot", default="experiment_reports/pareto_validation_frontier.png")
    parser.add_argument("--min_family_macro_coverage", type=float, default=None)
    return parser.parse_args()


@torch.no_grad()
def measure_language_likelihood(
    model, tokenizer, prompts, responses, device: str, use_transformer_lens: bool
) -> tuple[float | None, float | None, int, list[dict[str, Any]]]:
    """Score generated response tokens only and retain token-alignment failures."""
    if len(prompts) != len(responses):
        raise ValueError("Likelihood prompts and responses must have matching lengths.")
    scores = []
    failures = []
    for index, (prompt, response) in enumerate(zip(prompts, responses)):
        try:
            result = response_token_negative_cross_entropy(
                model,
                tokenizer,
                prompt,
                response,
                device,
                use_transformer_lens=use_transformer_lens,
            )
        except ValueError as exc:
            failures.append({"index": index, "error": str(exc)})
            continue
        if result["negative_cross_entropy"] is not None:
            scores.append(float(result["negative_cross_entropy"]))
    if not scores:
        return None, None, 0, failures
    mean_negative_ce = float(np.mean(scores))
    mean_loss = -mean_negative_ce
    return mean_negative_ce, float(math.exp(min(mean_loss, 20.0))), len(scores), failures


def _generate(model, tokenizer, records, layer, direction, avg_norm, strength, device, use_tl):
    edit = DenseSteeringEdit(direction, avg_norm, strength) if strength else None
    full_texts = []
    responses = []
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
        full_texts.append(full)
        responses.append(response)
    return responses, full_texts, edit


def _run_experiment(args, report: ExperimentRun) -> None:
    seed = args.seed
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_tl = device == "cuda"
    model, tokenizer, n_layers, _, use_tl, selected_model = load_model_and_tokenizer(
        model_name=args.model_name,
        device=device,
        force_hf_native=not use_tl,
    )
    report.update_metadata({
        "selected_model": selected_model,
        "device": device,
        "use_transformer_lens": use_tl,
        **model_revision_metadata(model, tokenizer),
    })
    layers = [layer for layer in (0, 4, 8, 12, 16, 20) if layer < n_layers]
    splits = build_experiment_train_validation(tokenizer, seed=seed)

    train_records = splits["train"]
    validation_records = factual_evaluation_items(splits["validation"])
    X_train, y_train = extract_activations(
        model, tokenizer, train_records, layers, device=device, use_transformer_lens=use_tl
    )
    X_validation, y_validation = extract_activations(
        model, tokenizer, splits["validation"], layers,
        device=device, use_transformer_lens=use_tl,
    )
    results = train_probes(
        X_train, y_train, layers, seed=seed, n_cv_folds=5,
        groups=[record["fact_family_id"] for record in train_records],
    )
    layer_result, layer_scores = select_best_layer(results, X_validation, y_validation)
    report.update_summary({
        "selection_policy": (
            "optional minimum family-macro coverage; maximize family-macro "
            "correct-response rate; deterministic simplicity tie-breakers"
        ),
        "probe_cv": [{
            "layer": result.layer,
            "cv_mean_accuracy": result.cv_mean_acc,
            "cv_std_accuracy": result.cv_std_acc,
            "mass_mean_cv_accuracy": result.mass_mean_acc,
            "cv_strategy": result.cv_strategy,
            "cv_fold_group_ids": result.cv_fold_group_ids,
        } for result in results],
        "validation_layer_scores": layer_scores,
    })
    print(f"Model: {selected_model}; validation-selected layer {layer_result.layer}: {layer_scores}")

    strengths = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
    validation_metrics = {}
    candidate_results = []
    pareto = []
    for strength in strengths:
        responses, full_texts, _ = _generate(
            model, tokenizer, validation_records, layer_result.layer,
            layer_result.direction, layer_result.avg_activation_norm,
            strength, device, use_tl,
        )
        metrics = evaluate_responses(validation_records, responses, seed=seed)
        prompts = [factual_evaluation_prompt(record) for record in validation_records]
        neg_ce, perplexity, scored_response_count, likelihood_errors = measure_language_likelihood(
            model, tokenizer, prompts, responses, device, use_tl
        )
        config = FrozenExperimentConfig(layer_result.layer, "dense_mass_mean", strength, 0)
        validation_metrics[config] = metrics
        candidate_results.append({
            "configuration": asdict(config),
            "metrics": metrics,
            "language_likelihood_proxy": {
                "negative_cross_entropy": neg_ce,
                "perplexity": perplexity,
                "scored_region": "generated response tokens only",
                "scored_response_count": scored_response_count,
                "alignment_errors": likelihood_errors,
            },
        })
        if neg_ce is not None:
            pareto.append((strength, metrics["correct_response_rate"], neg_ce, perplexity))
        log_prompt_evaluations(
            report,
            phase="validation_candidate",
            split="validation",
            configuration=asdict(config),
            items=validation_records,
            responses=responses,
            full_generations=full_texts,
        )
        report.update_summary({
            "validation_candidates": candidate_results,
            "selection_policy": (
                "optional minimum family-macro coverage; maximize family-macro "
                "correct-response rate; deterministic simplicity tie-breakers"
            ),
        })
        print(
            f"Validation strength={strength:g}: accuracy={metrics['reference_accuracy']}, "
            f"correct_response_rate={metrics['correct_response_rate']}, "
            f"incorrect_rate={metrics['incorrect_answer_rate']}, "
            f"abstention={metrics['abstention_rate']}, coverage={metrics['coverage']}, "
            f"family-ci95={metrics['accuracy_ci_95_family_bootstrap']}, "
            f"n={metrics['sample_count']}, facts={metrics['fact_count']}, "
            f"negative-CE proxy={neg_ce}, perplexity proxy={perplexity}"
        )

    frozen = select_config_from_validation(
        validation_metrics,
        min_family_macro_coverage=args.min_family_macro_coverage,
    )
    print(f"Frozen configuration selected using validation only: {frozen}")
    report.update_summary({
        "selected_configuration": asdict(frozen),
        "selection_metric": "family_macro_correct_response_rate",
        "minimum_family_macro_coverage": args.min_family_macro_coverage,
    })

    test_splits = build_experiment_test_splits(tokenizer, seed=seed)
    test_results = {}
    for split_name, records in test_splits.items():
        test_items = factual_evaluation_items(records)
        responses, full_texts, _ = _generate(
            model, tokenizer, test_items, frozen.layer,
            layer_result.direction, layer_result.avg_activation_norm,
            frozen.strength, device, use_tl,
        )
        metrics = evaluate_responses(test_items, responses, seed=seed)
        test_results[split_name] = metrics
        log_prompt_evaluations(
            report,
            phase="frozen_final_test",
            split=split_name,
            configuration=asdict(frozen),
            items=test_items,
            responses=responses,
            full_generations=full_texts,
        )
        report.update_summary({"final_test": test_results})
        print(f"Final test ({split_name}; frozen config, no retuning): {metrics}")

    valid_pareto = [row for row in pareto if row[1] is not None and row[2] is not None]
    plt.figure(figsize=(7, 5))
    plt.plot([row[2] for row in valid_pareto], [row[1] for row in valid_pareto], marker="o")
    for strength, correct_response_rate, neg_ce, _ in valid_pareto:
        plt.annotate(
            f"s={strength:g}", (neg_ce, correct_response_rate),
            textcoords="offset points", xytext=(4, 5),
        )
    plt.title("Validation-only steering sweep")
    plt.xlabel("Negative cross-entropy (language-likelihood proxy)")
    plt.ylabel("Correct responses per all prompts")
    plt.tight_layout()
    plot_path = unique_output_path(args.save_plot, report.run_id)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close()

    report.update_summary({
        "plot_file": str(plot_path),
        "final_test": test_results,
        "validation_candidates": candidate_results,
    })
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report.complete({
        "status": "complete",
        "selected_configuration": asdict(frozen),
        "selection_metric": "family_macro_correct_response_rate",
        "validation_candidates": candidate_results,
        "final_test": test_results,
        "plot_file": str(plot_path),
        "limitations": [
            "Binary reference matching does not verify explanatory details.",
            "Fact-family counts are small; uncertainty intervals are descriptive.",
            "Negative cross-entropy and perplexity are language-likelihood proxies only.",
        ],
    })


def main() -> None:
    args = parse_args()
    partitions = partition_facts(seed=args.seed)
    metadata = {
        **runtime_metadata(),
        "requested_model": args.model_name,
        "seed": args.seed,
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": dataset_fingerprint(),
        "partitions": partition_manifest(partitions),
        "template_roles": {
            "familiar": list(FAMILIAR_TEMPLATE_IDS),
            "held_out": list(HELDOUT_TEMPLATE_IDS),
        },
        "save_plot_requested": args.save_plot,
    }
    with ExperimentRun("pareto", metadata, args.report_dir) as report:
        _run_experiment(args, report)


if __name__ == "__main__":
    main()
