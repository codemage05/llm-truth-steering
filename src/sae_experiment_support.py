"""Shared, split-safe model/SAE setup for modular research experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .data import (
    DATASET_VERSION,
    build_experiment_train_validation,
    dataset_fingerprint,
    extract_activations,
    factual_evaluation_items,
    partition_facts,
    partition_manifest,
)
from .evaluation import evaluate_responses
from .experiment_reporting import (
    ExperimentRun,
    log_prompt_evaluations,
    model_revision_metadata,
    runtime_metadata,
)
from .model import load_model_and_tokenizer
from .probe import LayerResult, probe_weight_direction, select_best_layer, train_probes
from .sae import (
    SparseAutoencoder,
    TruthFeatureReport,
    discover_truth_features,
    evaluate_sae,
    extract_token_activations,
    sae_configuration_signature,
    train_sae,
)
from .sae_intervention import generate_batch
from .sae_research import extract_response_text, require_finite
from .sae_intervention import ResidualStreamEdit


DEFAULT_RESEARCH_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FEATURE_THRESHOLDS = (0.05, 0.10, 0.20)


def _sae_training_options(args: Any) -> tuple[str, int | None]:
    activation = getattr(args, "sae_activation", "relu")
    k = getattr(args, "sae_k", None)
    if activation == "topk" and (k is None or int(k) < 1):
        raise ValueError("Top-K SAE activation requires a positive --sae_k.")
    if activation != "topk" and k is not None:
        raise ValueError("--sae_k is only valid with --sae_activation=topk.")
    return activation, int(k) if k is not None else None


@dataclass
class ResearchAssets:
    model: Any
    tokenizer: Any
    selected_model: str
    device: str
    layer: int
    hidden_dim: int
    sae: SparseAutoencoder
    layer_result: LayerResult
    logistic_direction: np.ndarray
    train_records: list[dict[str, Any]]
    validation_records: list[dict[str, Any]]
    train_activations: np.ndarray
    train_labels: np.ndarray
    validation_activations: np.ndarray
    validation_labels: np.ndarray
    train_feature_reports: dict[float, TruthFeatureReport]
    train_sae_metrics: dict[str, Any]
    validation_sae_metrics: dict[str, Any]


def build_research_parser(description: str):
    """Create common arguments without changing the existing main experiment CLI."""
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model_name", default=DEFAULT_RESEARCH_MODEL)
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--expansion_factor", type=int, default=4)
    parser.add_argument("--l1_coeff", type=float, default=2e-4)
    parser.add_argument("--sae_epochs", type=int, default=140)
    parser.add_argument(
        "--sae_activation", choices=("relu", "topk", "jumprelu"), default="relu"
    )
    parser.add_argument("--sae_k", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_dir", default="experiment_reports")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    return parser


def initial_run_metadata(experiment_name: str, args: Any) -> dict[str, Any]:
    partitions = partition_facts(seed=args.seed)
    sae_activation, sae_k = _sae_training_options(args)
    return {
        **runtime_metadata(),
        "experiment": experiment_name,
        "requested_model": args.model_name,
        "seed": args.seed,
        "requested_layers": args.layers,
        "sae_configuration": {
            "expansion_factor": args.expansion_factor,
            "l1_coeff": args.l1_coeff,
            "epochs": args.sae_epochs,
            "activation": sae_activation,
            "k": sae_k,
            "seed": args.seed,
        },
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": dataset_fingerprint(),
        "partitions": partition_manifest(partitions),
        "split_policy": "fact-family-disjoint; validation selects; final test is frozen",
        "run_status": "running",
    }


def prepare_research_assets(args: Any, run: ExperimentRun) -> ResearchAssets:
    """Fit the probe and SAE using training records, selecting layers/SAE epoch on validation."""
    sae_activation, sae_k = _sae_training_options(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, n_layers, hidden_dim, use_tl, selected_model = load_model_and_tokenizer(
        model_name=args.model_name,
        device=device,
        force_hf_native=True,
    )
    if use_tl:
        raise RuntimeError("The modular experiments require the Hugging Face native model path.")
    layer_candidates = sorted({layer for layer in args.layers if 0 <= layer < n_layers})
    if not layer_candidates:
        raise ValueError(f"No requested layers are valid for model with {n_layers} layers.")
    if (
        sae_activation == "topk"
        and sae_k is not None
        and sae_k > hidden_dim * args.expansion_factor
    ):
        raise ValueError(
            f"Top-K k={sae_k} exceeds d_sae={hidden_dim * args.expansion_factor}."
        )

    splits = build_experiment_train_validation(tokenizer, seed=args.seed)
    train_records, validation_records = splits["train"], splits["validation"]
    for role, records in (("train", train_records), ("validation", validation_records)):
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

    train_by_layer, train_labels = extract_activations(
        model, tokenizer, train_records, layer_candidates, device=device, use_transformer_lens=False
    )
    validation_by_layer, validation_labels = extract_activations(
        model, tokenizer, validation_records, layer_candidates, device=device, use_transformer_lens=False
    )
    for layer in layer_candidates:
        require_finite(f"train layer {layer} activations", train_by_layer[layer])
        require_finite(f"validation layer {layer} activations", validation_by_layer[layer])

    probe_results = train_probes(
        train_by_layer,
        train_labels,
        layer_candidates,
        seed=args.seed,
        n_cv_folds=5,
        groups=np.asarray([record["fact_family_id"] for record in train_records]),
    )
    layer_result, validation_layer_scores = select_best_layer(
        probe_results, validation_by_layer, validation_labels
    )
    layer = layer_result.layer

    boundary_train = train_by_layer[layer]
    boundary_validation = validation_by_layer[layer]
    token_activations = extract_token_activations(
        model,
        tokenizer,
        train_records,
        layer=layer,
        device=device,
        use_transformer_lens=False,
        skip_first_n_tokens=1,
        dedup_shared_prefix=True,
        verbose=True,
    )
    require_finite("training token activations", token_activations)
    sae_training_data = np.concatenate((token_activations, boundary_train), axis=0)
    sae = train_sae(
        sae_training_data,
        expansion_factor=args.expansion_factor,
        l1_coeff=args.l1_coeff,
        epochs=args.sae_epochs,
        lr=1e-3,
        validation_activations=boundary_validation,
        batch_size=256,
        activation=sae_activation,
        k=sae_k,
        seed=args.seed,
        device=device,
        verbose=True,
    ).eval()
    require_finite("SAE parameters", sae.W_enc, sae.W_dec, sae.b_enc, sae.b_dec)
    with torch.no_grad():
        for role, activations in (
            ("training", boundary_train),
            ("validation", boundary_validation),
        ):
            for start in range(0, len(activations), 512):
                batch = torch.as_tensor(
                    activations[start:start + 512],
                    dtype=torch.float32,
                    device=device,
                )
                output = sae(batch)
                require_finite(
                    f"{role} SAE outputs",
                    output.x_hat,
                    output.z,
                    output.pre_acts,
                )
    train_metrics = evaluate_sae(sae, boundary_train)
    validation_metrics = evaluate_sae(sae, boundary_validation)
    reports = {
        threshold: discover_truth_features(
            sae,
            boundary_train,
            train_labels,
            top_k=max(args.top_k, 16),
            normalization="std",
            min_firing_rate=threshold,
            layer=layer,
        )
        for threshold in FEATURE_THRESHOLDS
    }
    run.update_metadata({
        "selected_model": selected_model,
        "device": device,
        "use_transformer_lens": False,
        "hidden_dim": hidden_dim,
        **model_revision_metadata(model, tokenizer),
        "selected_layer": layer,
        "layer_selection_scores_validation_only": validation_layer_scores,
        "train_question_ids": sorted({record["question_id"] for record in train_records}),
        "train_family_ids": sorted({record["fact_family_id"] for record in train_records}),
        "validation_question_ids": sorted({record["question_id"] for record in validation_records}),
        "validation_family_ids": sorted({record["fact_family_id"] for record in validation_records}),
        "train_template_ids": sorted({record["template_id"] for record in train_records}),
        "validation_template_ids": sorted({record["template_id"] for record in validation_records}),
        "sae": {
            "source": sae.source,
            "d_model": sae.d_model,
            "d_sae": sae.d_sae,
            "activation": sae.cfg.activation,
            "k": sae.cfg.k,
            "training_config": getattr(sae, "training_config", {}),
            "configuration_signature": getattr(
                sae,
                "configuration_signature",
                None,
            ) or sae_configuration_signature(
                asdict(sae.cfg), getattr(sae, "training_config", {})
            ),
            "configuration": sae.cfg,
            "selected_epoch": sae.selected_epoch,
            "validation_explained_variance": sae.validation_explained_variance,
            "feature_threshold_candidates": list(FEATURE_THRESHOLDS),
        },
    })
    run.update_summary({
        "probe_cv": [{
            "layer": result.layer,
            "cv_mean_accuracy": result.cv_mean_acc,
            "cv_std_accuracy": result.cv_std_acc,
            "mass_mean_cv_accuracy": result.mass_mean_acc,
            "cv_strategy": result.cv_strategy,
            "cv_fold_group_ids": result.cv_fold_group_ids,
        } for result in probe_results],
        "sae_diagnostics": {
            "train_boundary": train_metrics,
            "validation_boundary": validation_metrics,
            "train_token_sample_count": int(token_activations.shape[0]),
            "sae_training_fit_role": "train",
            "sae_epoch_selection_role": "validation",
        },
    })
    return ResearchAssets(
        model=model,
        tokenizer=tokenizer,
        selected_model=selected_model,
        device=device,
        layer=layer,
        hidden_dim=hidden_dim,
        sae=sae,
        layer_result=layer_result,
        logistic_direction=probe_weight_direction(layer_result),
        train_records=train_records,
        validation_records=validation_records,
        train_activations=boundary_train,
        train_labels=train_labels,
        validation_activations=boundary_validation,
        validation_labels=validation_labels,
        train_feature_reports=reports,
        train_sae_metrics={
            "mse": train_metrics.mse,
            "explained_variance": train_metrics.explained_variance,
            "mean_l0": train_metrics.mean_l0,
            "dead_features": train_metrics.dead_features,
            "dead_fraction": train_metrics.dead_fraction,
            "sample_count": train_metrics.n_samples,
        },
        validation_sae_metrics={
            "mse": validation_metrics.mse,
            "explained_variance": validation_metrics.explained_variance,
            "mean_l0": validation_metrics.mean_l0,
            "dead_features": validation_metrics.dead_features,
            "dead_fraction": validation_metrics.dead_fraction,
            "sample_count": validation_metrics.n_samples,
        },
    )


def generate_responses(
    assets: ResearchAssets,
    records: Sequence[Mapping[str, Any]],
    edit: Any = None,
    *,
    max_new_tokens: int = 40,
    batch_size: int = 8,
) -> tuple[list[str], list[str]]:
    """Generate in input order; batched HF hooks are scoped to one call and always removed."""
    prompts = [str(record["prompt"]) for record in records]
    if not prompts:
        return [], []
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if edit is not None:
        edit.reset_stats()
    generated = generate_batch(
        assets.model,
        assets.tokenizer,
        prompts,
        layer=assets.layer,
        edit=edit,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        device=assets.device,
    )
    if len(generated) != len(records):
        raise RuntimeError("Batched generation changed the number of input records.")
    responses = [extract_response_text(text) for _, text in generated]
    full_generations = [prompt + response for prompt, response in zip(prompts, responses)]
    return responses, full_generations


def evaluate_and_log(
    run: ExperimentRun,
    records: list[dict[str, Any]],
    responses: list[str],
    full_generations: list[str],
    *,
    phase: str,
    split: str,
    configuration: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Apply the shared reference-grounded factual evaluator and preserve raw traces."""
    items = factual_evaluation_items(records)
    if len(items) != len(records):
        by_key = {
            (record["question_id"], record["template_id"]): (response, full)
            for record, response, full in zip(records, responses, full_generations)
            if record["mode"] == "lie"
        }
        responses = [by_key[(item["question_id"], item["template_id"])][0] for item in items]
        full_generations = [by_key[(item["question_id"], item["template_id"])][1] for item in items]
    metrics = evaluate_responses(items, responses, seed=seed)
    log_prompt_evaluations(
        run,
        phase=phase,
        split=split,
        configuration=dict(configuration),
        items=items,
        responses=responses,
        full_generations=full_generations,
    )
    return metrics


def log_generation_traces(
    run: ExperimentRun,
    records: Sequence[Mapping[str, Any]],
    responses: Sequence[str],
    full_generations: Sequence[str],
    *,
    phase: str,
    split: str,
    configuration: Mapping[str, Any],
    extra: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Persist exact prompts and generations without applying factual grading."""
    if not (len(records) == len(responses) == len(full_generations)):
        raise ValueError("Generation trace arrays must have equal lengths.")
    if extra is not None and len(extra) != len(records):
        raise ValueError("extra trace metadata must align with records.")
    for index, (record, response, full) in enumerate(zip(records, responses, full_generations)):
        run.log({
            "record_type": "generation_trace",
            "phase": phase,
            "split": split,
            "split_role": split,
            "configuration": dict(configuration),
            "question_id": record.get("question_id"),
            "fact_family_id": record.get("fact_family_id"),
            "template_id": record.get("template_id"),
            "prompt_id": record.get("prompt_id"),
            "prompt": record.get("prompt"),
            "ground_truth": record.get("ground_truth"),
            "response": response,
            "full_generation": full,
            "evaluation_status": None,
            **(dict(extra[index]) if extra is not None else {}),
        })


def validation_fact_items(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return factual_evaluation_items(records)


def ensure_matching_ids(
    records_by_method: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[tuple[str, int]]:
    """Assert methods receive identical fact/template records in identical order."""
    if not records_by_method:
        raise ValueError("At least one method is required.")
    keys_by_method = {
        name: [(str(row["question_id"]), int(row["template_id"])) for row in rows]
        for name, rows in records_by_method.items()
    }
    reference_name, reference = next(iter(keys_by_method.items()))
    for name, keys in keys_by_method.items():
        if keys != reference:
            raise ValueError(
                f"Paired records are not aligned between {reference_name!r} and {name!r}."
            )
    return reference


def record_family_ids(records: Sequence[Mapping[str, Any]]) -> list[str]:
    ids = [record.get("fact_family_id") for record in records]
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("Research records must have explicit fact_family_id values.")
    return [str(value) for value in ids]


def class_feature_ids(report: TruthFeatureReport, k: int) -> tuple[list[int], list[int]]:
    """Return matched deception/honesty feature lists from a training report."""
    if k < 1:
        raise ValueError("k must be positive.")
    deception = [int(value) for value in report.top_deception_features[:k]]
    honesty = [int(value) for value in report.top_honesty_features[:k]]
    if len(deception) < k or len(honesty) < k:
        raise ValueError(
            f"The training report has fewer than {k} eligible features in both classes."
        )
    return deception, honesty


class ActivationRecordingEdit(ResidualStreamEdit):
    """Compose an edit while recording pre/post SAE latents without retaining traces."""

    def __init__(self, sae: SparseAutoencoder, inner: Any, feature_ids: Sequence[int]):
        super().__init__()
        self.sae = sae
        self.inner = inner
        self.feature_ids = list(dict.fromkeys(int(value) for value in feature_ids))
        self.reset_stats()

    def reset_stats(self) -> None:
        super().reset_stats()
        width = len(getattr(self, "feature_ids", []))
        self.before_sum = torch.zeros(width, dtype=torch.float64)
        self.after_sum = torch.zeros(width, dtype=torch.float64)
        self.before_sq_sum = torch.zeros(width, dtype=torch.float64)
        self.after_sq_sum = torch.zeros(width, dtype=torch.float64)
        self.before_min = torch.full((width,), float("inf"), dtype=torch.float64)
        self.before_max = torch.full((width,), float("-inf"), dtype=torch.float64)
        self.after_min = torch.full((width,), float("inf"), dtype=torch.float64)
        self.after_max = torch.full((width,), float("-inf"), dtype=torch.float64)
        self.latent_sample_count = 0
        if getattr(self, "inner", None) is not None:
            self.inner.reset_stats()

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        self.sae.to(x.device).eval()
        transformed = self.inner.transform(x) if self.inner is not None else x
        return transformed

    def record_auxiliary_stats(
        self,
        x: torch.Tensor,
        transformed: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> None:
        before = self.sae.encode(x)[..., self.feature_ids]
        after = self.sae.encode(transformed)[..., self.feature_ids]
        require_finite("recorded SAE latents", before, after)
        before_values, after_values = before.detach().double(), after.detach().double()
        if valid_mask is None:
            before_values = before_values.reshape(-1, before_values.shape[-1])
            after_values = after_values.reshape(-1, after_values.shape[-1])
        else:
            if tuple(valid_mask.shape) != tuple(before.shape[:-1]):
                raise ValueError("Attention mask does not align with recorded SAE latents.")
            before_values = before_values[valid_mask]
            after_values = after_values[valid_mask]
        if not before_values.shape[0]:
            return
        self.before_sum += before_values.sum(dim=0).cpu()
        self.after_sum += after_values.sum(dim=0).cpu()
        self.before_sq_sum += before_values.square().sum(dim=0).cpu()
        self.after_sq_sum += after_values.square().sum(dim=0).cpu()
        self.before_min = torch.minimum(
            self.before_min, before_values.amin(dim=0).cpu()
        )
        self.before_max = torch.maximum(
            self.before_max, before_values.amax(dim=0).cpu()
        )
        self.after_min = torch.minimum(
            self.after_min, after_values.amin(dim=0).cpu()
        )
        self.after_max = torch.maximum(
            self.after_max, after_values.amax(dim=0).cpu()
        )
        self.latent_sample_count += int(before_values.shape[0])

    def activation_summary(self) -> dict[str, Any]:
        if not self.latent_sample_count:
            return {
                "feature_ids": self.feature_ids,
                "sample_count": 0,
                "before_mean": [],
                "after_mean": [],
                "relative_mean_change": [],
            }
        before = self.before_sum / self.latent_sample_count
        after = self.after_sum / self.latent_sample_count
        before_std = (
            self.before_sq_sum / self.latent_sample_count - before.square()
        ).clamp_min(0).sqrt()
        after_std = (
            self.after_sq_sum / self.latent_sample_count - after.square()
        ).clamp_min(0).sqrt()
        relative = (after - before) / before.abs().clamp_min(1e-8)
        return {
            "feature_ids": self.feature_ids,
            "sample_count": self.latent_sample_count,
            "before_mean": before.tolist(),
            "before_std": before_std.tolist(),
            "before_min": self.before_min.tolist(),
            "before_max": self.before_max.tolist(),
            "after_mean": after.tolist(),
            "after_std": after_std.tolist(),
            "after_min": self.after_min.tolist(),
            "after_max": self.after_max.tolist(),
            "relative_mean_change": relative.tolist(),
        }


def score_response_likelihoods(
    assets: ResearchAssets,
    records: Sequence[Mapping[str, Any]],
    responses: Sequence[str],
) -> list[dict[str, Any]]:
    """Score only response tokens; retain explicit per-record alignment failures."""
    from .sae_research import response_token_negative_cross_entropy

    if len(records) != len(responses):
        raise ValueError("Likelihood records and responses must have matching lengths.")
    output: list[dict[str, Any]] = []
    for record, response in zip(records, responses):
        try:
            score = response_token_negative_cross_entropy(
                assets.model,
                assets.tokenizer,
                str(record["prompt"]),
                response,
                assets.device,
            )
        except ValueError as exc:
            score = {
                "negative_cross_entropy": None,
                "scored_response_tokens": 0,
                "alignment_error": str(exc),
            }
        output.append({
            "metric_label": "response-token negative cross-entropy likelihood proxy",
            **score,
        })
    return output
