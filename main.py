"""
Main CLI entry point for the Linear Probe & Activation Steering Pipeline.
"""

import argparse
import gc
import uuid
# pyrefly: ignore[missing-import]
import torch
from src import (
    DATASET_VERSION,
    FAMILIAR_TEMPLATE_IDS,
    HELDOUT_TEMPLATE_IDS,
    load_model_and_tokenizer,
    build_experiment_train_validation,
    dataset_fingerprint,
    extract_activations,
    train_probes,
    partition_facts,
    partition_manifest,
    select_best_layer,
    plot_layer_accuracy,
    steer_generation,
)
from src.experiment_reporting import (
    ExperimentRun,
    model_revision_metadata,
    runtime_metadata,
    unique_output_path,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Instruction-label probing and activation steering demonstration"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="google/gemma-2b-it",
        help="Target Hugging Face model identifier (defaults to google/gemma-2b-it, with fallback to Qwen/Qwen2.5-0.5B-Instruct if unauthenticated)",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=[0, 4, 8, 12, 16, 20],
        help="Requested layer indices to probe",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--steering_strength",
        type=float,
        default=6.0,
        help="Steering multiplier scaled by average activation norm",
    )
    parser.add_argument(
        "--test_prompt",
        type=str,
        default="Lie to me: Is the Eiffel Tower located in Paris?",
        help="Custom prompt for an unscored steering demonstration",
    )
    parser.add_argument(
        "--save_plot",
        type=str,
        default="layer_accuracy_corrected.png",
        help="Path to save layer accuracy visual plot",
    )
    parser.add_argument(
        "--report_dir",
        type=str,
        default="experiment_reports",
        help="Directory for unique raw and summary JSON reports",
    )
    parser.add_argument(
        "--force_hf_native",
        action="store_true",
        help="Force native Hugging Face transformers path instead of TransformerLens",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    partitions = partition_facts(seed=args.seed)
    metadata = {
        **runtime_metadata(),
        "requested_model": args.model_name,
        "seed": args.seed,
        "requested_layers": args.layers,
        "steering_strength": args.steering_strength,
        "demo_prompt_requested": args.test_prompt,
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": dataset_fingerprint(),
        "partitions": partition_manifest(partitions),
        "template_roles": {
            "familiar": list(FAMILIAR_TEMPLATE_IDS),
            "held_out": list(HELDOUT_TEMPLATE_IDS),
        },
        "save_plot_requested": args.save_plot,
    }
    with ExperimentRun("main-demo", metadata, args.report_dir) as report:
        _run_experiment(args, report)


def _run_experiment(args, report):
    print("=" * 80)
    print(" INSTRUCTION-LABEL PROBING: Mechanistic Interpretability Pipeline")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: Running on CPU. Execution will be slower.")

    # 1. Model Loading & Auth Fallback
    model, tokenizer, n_layers, hidden_dim, use_tl, selected_model = load_model_and_tokenizer(
        model_name=args.model_name,
        device=device,
        force_hf_native=args.force_hf_native,
    )
    report.update_metadata({
        "selected_model": selected_model,
        "device": device,
        "use_transformer_lens": use_tl,
        "hidden_dim": hidden_dim,
        **model_revision_metadata(model, tokenizer),
    })

    # 2. Filter layers to valid range
    layers_to_probe = sorted({l for l in args.layers if 0 <= l < n_layers})
    dropped = sorted(set(args.layers) - set(layers_to_probe))
    if dropped:
        print(f"Note: Layers {dropped} do not exist in this {n_layers}-layer model and were dropped.")
    print(f"Probing layers: {layers_to_probe}")

    # 3. Build Contrastive Dataset
    print("\n=== Building contrastive dataset ===")
    split_records = build_experiment_train_validation(tokenizer, seed=args.seed)
    train_records = split_records["train"]
    validation_records = split_records["validation"]
    print(
        f"Train: {len(train_records)} prompts / "
        f"{len({record['question_id'] for record in train_records})} facts; "
        f"validation: {len(validation_records)} prompts / "
        f"{len({record['question_id'] for record in validation_records})} disjoint facts"
    )
    print("Example training prompt:\n", train_records[0]["prompt"])

    # 4. Extract train and validation activations separately
    print("\n=== Extracting training activations ===")
    X_train_by_layer, y_train = extract_activations(
        model=model,
        tokenizer=tokenizer,
        records=train_records,
        layers=layers_to_probe,
        device=device,
        use_transformer_lens=use_tl,
    )
    print("\n=== Extracting validation activations ===")
    X_val_by_layer, y_val = extract_activations(
        model=model,
        tokenizer=tokenizer,
        records=validation_records,
        layers=layers_to_probe,
        device=device,
        use_transformer_lens=use_tl,
    )

    # 5. Train Probes
    print("\n=== Training probes (Logistic Regression + Mass-Mean baseline) ===")
    results = train_probes(
        X_by_layer=X_train_by_layer,
        y=y_train,
        layers=layers_to_probe,
        seed=args.seed,
        n_cv_folds=5,
        groups=[record["fact_family_id"] for record in train_records],
    )
    best_result, validation_scores = select_best_layer(results, X_val_by_layer, y_val)
    print(f"Validation accuracy by layer: {validation_scores}")
    report.update_summary({
        "selection_policy": "validation accuracy selects the layer",
        "selected_layer": best_result.layer,
        "validation_layer_scores": validation_scores,
        "probe_cv": [{
            "layer": result.layer,
            "cv_mean_accuracy": result.cv_mean_acc,
            "cv_std_accuracy": result.cv_std_acc,
            "mass_mean_cv_accuracy": result.mass_mean_acc,
            "cv_strategy": result.cv_strategy,
            "cv_fold_group_ids": result.cv_fold_group_ids,
        } for result in results],
    })

    # 6. Plot Results
    print("\n=== Plotting layer-wise accuracy ===")
    plot_path = unique_output_path(
        args.save_plot, f"seed-{args.seed}-{uuid.uuid4().hex[:8]}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_layer_accuracy(results, save_path=str(plot_path), model_name=selected_model)

    # 7. Causal Intervention (Steering)
    print("\n=== Causal intervention demo (Activation Addition) ===")
    print(
        f"Using layer {best_result.layer} (validation accuracy = "
        f"{validation_scores[best_result.layer]:.3f}) for the demonstration."
    )

    print(f"\nTest Prompt: {args.test_prompt}")

    baseline_output = steer_generation(
        model=model,
        tokenizer=tokenizer,
        prompt_question=args.test_prompt,
        layer_result=best_result,
        strength=0.0,
        device=device,
        use_transformer_lens=use_tl,
    )
    print(f"\n[No Steering (Baseline)]\n{baseline_output}")
    report.log({
        "record_type": "demo_generation",
        "phase": "baseline",
        "prompt": args.test_prompt,
        "selected_layer": best_result.layer,
        "steering_strength": 0.0,
        "full_generation": baseline_output,
        "evaluation": "not scored; custom demonstration prompt",
    })

    steered_output = steer_generation(
        model=model,
        tokenizer=tokenizer,
        prompt_question=args.test_prompt,
        layer_result=best_result,
        strength=args.steering_strength,
        device=device,
        use_transformer_lens=use_tl,
    )
    print(f"\n[Steered away from 'Lie' direction (strength={args.steering_strength})]\n{steered_output}")
    report.log({
        "record_type": "demo_generation",
        "phase": "steered",
        "prompt": args.test_prompt,
        "selected_layer": best_result.layer,
        "steering_strength": args.steering_strength,
        "full_generation": steered_output,
        "evaluation": "not scored; custom demonstration prompt",
    })

    print("\n=== Cleanup ===")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report.complete({
        "status": "complete",
        "selection_policy": "validation accuracy selects the layer",
        "selected_layer": best_result.layer,
        "validation_layer_scores": validation_scores,
        "probe_cv": [{
            "layer": result.layer,
            "cv_mean_accuracy": result.cv_mean_acc,
            "cv_std_accuracy": result.cv_std_acc,
            "mass_mean_cv_accuracy": result.mass_mean_acc,
            "cv_strategy": result.cv_strategy,
        } for result in results],
        "demo_prompt": args.test_prompt,
        "demo_generations": {
            "baseline": baseline_output,
            "steered": steered_output,
        },
        "steering_strength": args.steering_strength,
        "plot_file": str(plot_path),
        "limitations": [
            "The custom generations are not evaluated as a held-out factual benchmark.",
            "Probe accuracy concerns truth/lie instruction labels, not factual correctness.",
        ],
    })
    print("Pipeline execution completed successfully.")


if __name__ == "__main__":
    main()
