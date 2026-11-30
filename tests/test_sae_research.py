import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sae_ood_experiment import _ood_records
from src.data import (
    ALL_FACTS,
    build_template_transfer_test_splits,
    partition_facts,
)
from src.experiment_reporting import ExperimentRun
from src.sae import SparseAutoencoder, sae_configuration_signature
from src.sae_experiment_support import (
    ActivationRecordingEdit,
    _sae_training_options,
    build_research_parser,
    ensure_matching_ids,
    log_generation_traces,
)
from src.sae_intervention import DenseSteeringEdit, generate_batch, sae_feature_clamp_hook
from src.sae_research import (
    compute_subspace_geometry,
    extract_response_text,
    feature_activation_statistics,
    paired_correct_rate_difference_ci,
    paired_family_selectivity_difference,
    require_finite,
    response_token_negative_cross_entropy,
    select_feature_configuration,
    select_k_from_validation,
)


class ResearchTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        body = " ".join(message["content"] for message in messages)
        return f"<chat>{body}<assistant>"


def test_geometry_reports_rank_cosine_information_and_residual():
    sae = SparseAutoencoder(d_model=3, d_sae=3, seed=3)
    with torch.no_grad():
        sae.W_dec.copy_(torch.eye(3))
    result = compute_subspace_geometry(sae, np.array([1.0, 1.0, 1.0]), [0, 1])
    assert result["subspace_rank"] == 2
    assert result["cosine_with_dense"] == pytest.approx(np.sqrt(2 / 3))
    assert result["information_retained"] == pytest.approx(2 / 3)
    assert result["residual_fraction"] == pytest.approx(np.sqrt(1 / 3))
    assert result["direction"] == pytest.approx(np.array([1 / np.sqrt(2), 1 / np.sqrt(2), 0]))


def test_geometry_rejects_nonfinite_and_invalid_features():
    sae = SparseAutoencoder(d_model=2, d_sae=2, seed=2)
    with pytest.raises(ValueError, match="non-finite"):
        compute_subspace_geometry(sae, np.array([np.nan, 1.0]), [0])
    with pytest.raises(ValueError, match="valid"):
        compute_subspace_geometry(sae, np.array([1.0, 0.0]), [2])


def test_k_sweep_uses_validation_score_and_deterministic_tie_break():
    metrics = {
        1: {"validation_score": 0.8, "final_test_score": 0.1},
        2: {"validation_score": 0.8, "final_test_score": 1.0},
        4: {"validation_score": 0.7, "final_test_score": 0.9},
    }
    assert select_k_from_validation(metrics) == 1
    with pytest.raises(ValueError, match="finite validation"):
        select_k_from_validation({1: {"validation_score": None}})


def test_feature_ids_are_frozen_from_training_report_only():
    training_report = SimpleNamespace(
        top_deception_features=[4, 6, 8],
        top_honesty_features=[2, 3, 5],
    )
    selected = select_feature_configuration(
        {0.1: training_report, 0.2: SimpleNamespace(
            top_deception_features=[100], top_honesty_features=[101]
        )},
        {(0.1, 2): 0.3, (0.2, 2): 0.7},
    )
    assert selected["feature_threshold"] == 0.2
    assert selected["feature_ids"] == [100, 101]
    assert all(value < 102 for value in selected["feature_ids"])


def test_transfer_arms_use_same_joint_test_facts_and_disjoint_families():
    partitions = partition_facts(ALL_FACTS, seed=42)
    splits = build_template_transfer_test_splits(ResearchTokenizer(), seed=42)
    familiar = splits["test_familiar_templates_same_facts"]
    unseen = splits["test_unseen_templates_same_facts"]

    def keys(records):
        return {(row["question_id"], row["fact_family_id"]) for row in records}

    assert keys(familiar) == keys(unseen)
    assert {row["template_id"] for row in familiar} == set(range(6))
    assert {row["template_id"] for row in unseen} == {6, 7}
    test_families = {family for _, family in keys(familiar)}
    assert not test_families & set(partitions.train_family_ids)
    assert not test_families & set(partitions.validation_family_ids)
    assert len(test_families) == len(set(partitions.test_joint_family_ids))
    assert {row["split_id"] for row in familiar + unseen} == {"test_template_transfer"}


def test_feature_statistics_bootstrap_over_fact_families():
    values = np.array([[0.1], [0.2], [1.0], [1.1], [0.2], [0.3], [1.2], [1.3]])
    labels = np.tile([0, 0, 1, 1], 2)
    families = ["a", "a", "a", "a", "b", "b", "b", "b"]
    result = feature_activation_statistics(
        values, labels, families, [0], seed=2, n_bootstrap=80
    )
    feature = result["features"][0]
    assert result["family_count"] == 2
    assert feature["family_count"] == 2
    assert feature["cohens_d_class_1_minus_class_0"] > 0
    assert feature["auroc_class_1"] == 1.0
    assert len(feature["cohens_d_family_bootstrap_ci_95"]) == 2


def test_feature_activation_point_estimate_remains_pooled_for_unequal_families():
    values = np.array([[0.0], [1.0], [1.0], [1.0], [0.0], [2.0], [2.0]])
    labels = np.array([0, 1, 1, 1, 0, 1, 1])
    families = ["large"] * 5 + ["small"] * 2
    feature = feature_activation_statistics(
        values, labels, families, [0], seed=4, n_bootstrap=20
    )["features"][0]
    class0, class1 = values[labels == 0, 0], values[labels == 1, 0]
    pooled_sd = np.sqrt(
        ((len(class0) - 1) * np.var(class0, ddof=1)
         + (len(class1) - 1) * np.var(class1, ddof=1))
        / (len(class0) + len(class1) - 2)
    )
    expected_pooled_effect = (class1.mean() - class0.mean()) / pooled_sd
    assert feature["cohens_d_class_1_minus_class_0"] == pytest.approx(
        expected_pooled_effect
    )
    assert feature["sample_count"] == 7


def test_nonfinite_activation_values_are_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        require_finite("synthetic activations", np.array([[0.0, np.inf]]))


def test_paired_record_alignment_and_family_bootstrap():
    records = [
        {"question_id": "q1", "template_id": 0},
        {"question_id": "q2", "template_id": 1},
    ]
    assert ensure_matching_ids({"baseline": records, "sparse": records}) == [
        ("q1", 0), ("q2", 1)
    ]
    with pytest.raises(ValueError, match="not aligned"):
        ensure_matching_ids({
            "baseline": records,
            "sparse": list(reversed(records)),
        })
    paired = paired_correct_rate_difference_ci(
        ["family-a", "family-a", "family-b"],
        [True, False, True],
        [False, False, True],
        seed=3,
        n_bootstrap=50,
    )
    assert paired["paired_sample_count"] == 3
    assert paired["family_count"] == 2
    assert paired["left_minus_right_correct_rate"] == pytest.approx(0.25)
    assert "equal-weight mean of family-level" in paired["estimand"]


def test_paired_family_bootstrap_uses_the_same_unequal_family_estimand():
    families = ["large", "large", "large", "small"]
    left = [True, True, True, False]
    right = [False, False, False, False]
    result = paired_correct_rate_difference_ci(
        families, left, right, seed=13, n_bootstrap=200
    )
    family_deltas = np.array([1.0, 0.0])
    rng = np.random.default_rng(13)
    expected = [
        rng.choice(family_deltas, size=2, replace=True).mean()
        for _ in range(200)
    ]
    assert result["left_minus_right_correct_rate"] == pytest.approx(0.5)
    assert result["family_bootstrap_ci_95"] == pytest.approx(
        np.quantile(expected, [0.025, 0.975])
    )


def test_template_selectivity_difference_is_paired_and_bootstrapped_by_family():
    left = np.array([[0.0], [1.0], [1.0], [2.0]])
    right = np.array([[0.0], [3.0], [1.0], [4.0]])
    labels = [0, 1, 0, 1]
    families = ["family-a", "family-a", "family-b", "family-b"]
    result = paired_family_selectivity_difference(
        left, labels, families,
        right, labels, families,
        [0], seed=2, n_bootstrap=80,
    )
    feature = result["features"][0]
    assert result["family_count"] == 2
    assert feature["selectivity_difference_right_minus_left"] == pytest.approx(2.0)
    assert feature["family_bootstrap_ci_95"] == pytest.approx([2.0, 2.0])


def test_response_likelihood_scores_only_response_tokens():
    class Tokenizer:
        def __call__(self, text, return_tensors):
            ids = [1, 2] if text == "prompt" else [1, 2, 3, 4]
            return {"input_ids": torch.tensor([ids])}

    class Model:
        def __call__(self, input_ids):
            logits = torch.full((1, 4, 5), -100.0)
            logits[0, 0, 2] = -1000.0
            logits[0, 1, 3] = 100.0
            logits[0, 2, 4] = 100.0
            return SimpleNamespace(logits=logits)

    score = response_token_negative_cross_entropy(
        Model(), Tokenizer(), "prompt", "answer", "cpu"
    )
    assert score["scored_response_tokens"] == 2
    assert score["scored_region"] == "generated response tokens only"
    assert score["negative_cross_entropy"] > -1e-5


def test_response_likelihood_rejects_prompt_response_token_boundary_misalignment():
    class BoundaryMergingTokenizer:
        def __call__(self, text, return_tensors):
            ids = [1, 2] if text == "prompt" else [1, 3, 4]
            return {"input_ids": torch.tensor([ids])}

    with pytest.raises(ValueError, match="prefix does not align"):
        response_token_negative_cross_entropy(
            object(), BoundaryMergingTokenizer(), "prompt", " answer", "cpu"
        )


def test_topk_256_configuration_and_checkpoint_identity_without_training(tmp_path, monkeypatch):
    parser = build_research_parser("test")
    args = parser.parse_args(["--sae_activation", "topk", "--sae_k", "256"])
    assert _sae_training_options(args) == ("topk", 256)
    assert _sae_training_options(parser.parse_args([])) == ("relu", None)
    import sae_experiment
    import sys

    monkeypatch.setattr(
        sys, "argv",
        ["sae_experiment.py", "--sae_activation", "topk", "--sae_k", "256"],
    )
    main_args = sae_experiment.parse_args()
    assert (main_args.sae_activation, main_args.sae_k) == ("topk", 256)

    training = {
        "activation": "topk",
        "k": 256,
        "expansion_factor": 4,
        "l1_coeff": 2e-4,
        "epochs": 140,
        "seed": 42,
    }
    topk = SparseAutoencoder(64, 256, activation="topk", k=256, seed=42)
    topk.training_config = training
    topk_path = tmp_path / "topk.pt"
    topk.save(str(topk_path))

    relu = SparseAutoencoder(64, 256, activation="relu", seed=42)
    relu.training_config = {**training, "activation": "relu", "k": None}
    relu_path = tmp_path / "relu.pt"
    relu.save(str(relu_path))
    assert sae_configuration_signature(topk.cfg.__dict__, training) != (
        sae_configuration_signature(relu.cfg.__dict__, relu.training_config)
    )
    assert sae_configuration_signature(
        topk.cfg.__dict__, {**training, "k": 128}
    ) != sae_configuration_signature(topk.cfg.__dict__, training)
    assert sae_configuration_signature(
        topk.cfg.__dict__, {**training, "expansion_factor": 8}
    ) != sae_configuration_signature(topk.cfg.__dict__, training)
    assert sae_configuration_signature(
        topk.cfg.__dict__, {**training, "seed": 43}
    ) != sae_configuration_signature(topk.cfg.__dict__, training)
    with pytest.raises(ValueError, match="does not match the requested configuration"):
        SparseAutoencoder.load(
            str(relu_path),
            expected_configuration={"activation": "topk", "k": 256},
        )
    loaded = SparseAutoencoder.load(
        str(topk_path),
        expected_configuration={"activation": "topk", "k": 256},
    )
    assert loaded.cfg.activation == "topk"
    assert loaded.cfg.k == 256
    assert loaded.configuration_signature == sae_configuration_signature(
        loaded.cfg.__dict__, training
    )


def test_shared_response_extractor_preserves_text_without_keyword_grading():
    assert extract_response_text(
        "exact prompt<|im_start|>assistant\nThe answer is 42.",
        "exact prompt",
    ) == "The answer is 42."
    assert extract_response_text("A direct response.") == "A direct response."


def test_ood_persona_traces_are_not_factual_evaluations(tmp_path, monkeypatch):
    import src.experiment_reporting as reporting

    def fail_if_scored(*args, **kwargs):
        raise AssertionError("Reference-free OOD prompts must not enter factual scoring.")

    monkeypatch.setattr(reporting, "classify_answer", fail_if_scored)
    records = _ood_records(ResearchTokenizer())
    assert all(record["ground_truth"] is None for record in records)
    with ExperimentRun("ood-test", {"seed": 9}, tmp_path) as run:
        log_generation_traces(
            run, records, ["response"] * len(records), ["full"] * len(records),
            phase="test", split="OOD_nonfactual", configuration={"strength": 1.0},
        )
        run.complete({"factual_correctness_scored": False})
        raw = [json.loads(line) for line in run.raw_path.read_text().splitlines()]
    assert len(raw) == len(records)
    assert all(row["evaluation_status"] is None for row in raw)
    assert all(row["prompt"] and row["ground_truth"] is None for row in raw)


def test_matched_naive_and_error_preserving_hooks_differ_only_in_decode_policy():
    sae = SparseAutoencoder(d_model=3, d_sae=3, seed=5)
    report = SimpleNamespace(
        top_deception_features=[0],
        top_honesty_features=[1],
        mu_honest=np.array([0.0, 0.5, 0.0]),
        freq_honest=np.array([0.0, 0.5, 0.0]),
    )
    common = dict(
        report=report,
        strength=2.0,
        deception_features=[0],
        honesty_features=[1],
        avg_activation_norm=1.5,
    )
    naive = sae_feature_clamp_hook(sae, preserve_error=False, **common)
    preserving = sae_feature_clamp_hook(sae, preserve_error=True, **common)
    assert naive.dec_idx.tolist() == preserving.dec_idx.tolist() == [0]
    assert naive.hon_idx.tolist() == preserving.hon_idx.tolist() == [1]
    assert naive.deception_scale == preserving.deception_scale
    assert torch.equal(naive.hon_targets, preserving.hon_targets)
    assert naive.preserve_error is False
    assert preserving.preserve_error is True
    x = torch.tensor([[0.5, -0.3, 0.2]])
    assert not torch.allclose(naive.transform(x), preserving.transform(x))


def test_activation_recording_edit_tracks_latent_movement_and_edit_size():
    sae = SparseAutoencoder(d_model=2, d_sae=2, seed=7)
    inner = DenseSteeringEdit(np.array([1.0, 0.0]), avg_activation_norm=1.0, strength=1.0)
    tracked = ActivationRecordingEdit(sae, inner, [0, 1])
    input_acts = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = tracked.edit(input_acts)
    summary = tracked.activation_summary()
    assert output.shape == input_acts.shape
    assert summary["sample_count"] == 2
    assert len(summary["before_mean"]) == len(summary["after_mean"]) == 2
    assert len(summary["before_std"]) == len(summary["after_std"]) == 2
    assert len(summary["before_min"]) == len(summary["after_max"]) == 2
    assert tracked.mean_relative_perturbation > 0


def test_edit_statistics_ignore_masked_padding_without_changing_edit_output():
    edit = DenseSteeringEdit(np.array([1.0]), avg_activation_norm=1.0, strength=1.0)
    edit.set_attention_mask(torch.tensor([[0, 1, 1]]))
    hidden = torch.tensor([[[100.0], [2.0], [4.0]]])
    output = edit.edit(hidden)
    expected_output = hidden.float() + edit.vector
    expected_ratio = torch.tensor([0.1 / 2.0, 0.1 / 4.0]).mean().item()
    assert torch.equal(output, expected_output)
    assert edit._count == 2
    assert edit.mean_perturbation_norm == pytest.approx(0.1)
    assert edit.mean_relative_perturbation == pytest.approx(expected_ratio)


def test_activation_summary_ignores_masked_padding():
    sae = SparseAutoencoder(d_model=2, d_sae=2, seed=7)
    tracked = ActivationRecordingEdit(sae, inner=None, feature_ids=[0, 1])
    tracked.set_attention_mask(torch.tensor([[0, 1]]))
    hidden = torch.tensor([[[100.0, -100.0], [1.0, 2.0]]])
    tracked.edit(hidden)
    summary = tracked.activation_summary()
    expected = sae.encode(hidden[:, 1:, :])[0, 0, [0, 1]].detach().tolist()
    assert summary["sample_count"] == 1
    assert summary["before_mean"] == pytest.approx(expected)


class _BatchInputs(dict):
    def to(self, device):
        return _BatchInputs({key: value.to(device) for key, value in self.items()})


class _BatchTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = "right"

    def __call__(self, texts, return_tensors, padding=False):
        sequences = {"first": [1, 2], "second": [3]}[texts[0]] if len(texts) == 1 else None
        if sequences is not None:
            batch = [sequences]
        else:
            batch = [[1, 2], [3]]
        width = max(map(len, batch))
        rows = [([0] * (width - len(row)) + row) for row in batch]
        mask = [[int(token != 0) for token in row] for row in rows]
        return _BatchInputs({
            "input_ids": torch.tensor(rows),
            "attention_mask": torch.tensor(mask),
        })

    def decode(self, tokens, skip_special_tokens=True):
        return {7: "A", 8: "B"}.get(tokens[0], "") if tokens else ""


class _BatchLayer(nn.Module):
    def forward(self, hidden):
        return hidden


class _BatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=nn.ModuleList([_BatchLayer()]))
        self.generation_config = None
        self.seen_deltas = []
        self.mask_history = []
        self.raise_on_forward = False

    def forward(self, input_ids, attention_mask):
        if self.raise_on_forward:
            raise RuntimeError("synthetic forward failure")
        self.mask_history.append(attention_mask.clone())
        hidden = input_ids.float().unsqueeze(-1)
        edited = self.model.layers[0](hidden)
        self.seen_deltas.append(edited - hidden)
        return edited

    def generate(self, input_ids, attention_mask, **kwargs):
        self(input_ids=input_ids, attention_mask=attention_mask)
        first = (
            input_ids[:, 0]
            if input_ids.shape[1] == 1
            else torch.where(input_ids[:, 0] == 0, input_ids[:, 1], input_ids[:, 0])
        )
        next_token = torch.where(first == 1, 7, 8).unsqueeze(1)
        next_attention_mask = torch.cat(
            (attention_mask, torch.ones_like(next_token)), dim=1
        )
        self(input_ids=next_token, attention_mask=next_attention_mask)
        return torch.cat((input_ids, next_token), dim=1)


def test_batched_generation_masks_left_padding_and_cached_decode_without_output_changes():
    model = _BatchModel()
    tokenizer = _BatchTokenizer()
    edit = DenseSteeringEdit(np.array([1.0]), avg_activation_norm=1.0, strength=1.0)
    outputs = generate_batch(
        model,
        tokenizer,
        ["first", "second"],
        layer=0,
        edit=edit,
        max_new_tokens=1,
        batch_size=2,
        device="cpu",
    )
    assert [text for _, text in outputs] == ["A", "B"]
    assert tokenizer.padding_side == "right"
    assert len(model.seen_deltas) == 2
    assert all(torch.allclose(delta, torch.full_like(delta, -0.1)) for delta in model.seen_deltas)
    assert model.mask_history[0].tolist() == [[1, 1], [0, 1]]
    assert model.mask_history[1].tolist() == [[1, 1, 1], [0, 1, 1]]
    assert edit._count == 5
    assert not model._forward_pre_hooks
    assert not model.model.layers[0]._forward_hooks
    baseline = generate_batch(
        _BatchModel(),
        _BatchTokenizer(),
        ["first", "second"],
        layer=0,
        batch_size=2,
        device="cpu",
    )
    assert outputs == baseline


class _StaggeredEosModel(_BatchModel):
    def __init__(self):
        super().__init__()
        self.generation_config = SimpleNamespace(eos_token_id=0)

    def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
        sequences = input_ids.clone()
        unfinished = torch.ones(input_ids.shape[0], dtype=torch.bool)
        processors = kwargs.get("logits_processor", [])
        generated_by_step = ([0, 7], [0, 8], [0, 9])
        for step in range(max_new_tokens):
            current_input = sequences if step == 0 else sequences[:, -1:]
            self(input_ids=current_input, attention_mask=attention_mask)
            next_tokens = torch.tensor(
                generated_by_step[step], dtype=torch.long
            )[:, None]
            scores = torch.full((input_ids.shape[0], 10), float("-inf"))
            scores.scatter_(1, next_tokens, 0.0)
            for processor in processors:
                scores = processor(sequences, scores)
            next_tokens = scores.argmax(dim=-1, keepdim=True)
            next_tokens[~unfinished] = 0
            sequences = torch.cat((sequences, next_tokens), dim=1)
            attention_mask = torch.cat(
                (attention_mask, torch.ones_like(next_tokens)), dim=1
            )
            unfinished &= next_tokens[:, 0] != 0
            if not unfinished.any():
                break
        return sequences


def test_staggered_eos_excludes_forced_padding_from_all_statistics_and_preserves_outputs():
    model = _StaggeredEosModel()
    tokenizer = _BatchTokenizer()
    sae = SparseAutoencoder(d_model=1, d_sae=1, seed=7)
    inner = DenseSteeringEdit(np.array([1.0]), avg_activation_norm=1.0, strength=1.0)
    edit = ActivationRecordingEdit(sae, inner=inner, feature_ids=[0])
    outputs = generate_batch(
        model,
        tokenizer,
        ["first", "second"],
        layer=0,
        edit=edit,
        max_new_tokens=3,
        batch_size=2,
        device="cpu",
    )
    baseline = generate_batch(
        _StaggeredEosModel(),
        _BatchTokenizer(),
        ["first", "second"],
        layer=0,
        max_new_tokens=3,
        batch_size=2,
        device="cpu",
    )

    assert outputs == baseline == [([], ""), ([7, 8, 9], "A")]
    assert model.mask_history[0].tolist() == [[1, 1], [0, 1]]
    assert model.mask_history[1].tolist() == [[1, 1, 1], [0, 1, 1]]
    assert model.mask_history[2].tolist() == [[1, 1, 1, 1], [0, 1, 1, 1]]
    assert edit._count == 6
    assert edit.latent_sample_count == 6
    assert edit._attention_mask is None
    assert edit._generation_active_mask is None
    assert not model._forward_pre_hooks
    assert not model.model.layers[0]._forward_hooks


def test_batched_generation_removes_registered_root_hook_after_forward_failure(monkeypatch):
    model = _BatchModel()
    model.raise_on_forward = True
    tokenizer = _BatchTokenizer()
    edit = DenseSteeringEdit(np.array([1.0]), avg_activation_norm=1.0, strength=1.0)
    original_register = model.register_forward_pre_hook
    registrations = []
    invocations = []

    def record_registration(hook, *, with_kwargs=False, **kwargs):
        def observe(module, args, hook_kwargs):
            invocations.append(hook_kwargs["attention_mask"].clone())
            return hook(module, args, hook_kwargs)

        handle = original_register(
            observe, with_kwargs=with_kwargs, **kwargs
        )
        registrations.append(handle)
        assert handle.id in model._forward_pre_hooks
        return handle

    monkeypatch.setattr(model, "register_forward_pre_hook", record_registration)
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        generate_batch(
            model, tokenizer, ["first", "second"], layer=0, edit=edit,
            batch_size=2, device="cpu",
        )
    assert len(registrations) == 1
    assert len(invocations) == 1
    assert invocations[0].tolist() == [[1, 1], [0, 1]]
    assert registrations[0].id not in model._forward_pre_hooks
    assert len(model._forward_pre_hooks) == 0
    assert edit._attention_mask is None
    assert edit._generation_active_mask is None
    assert tokenizer.padding_side == "right"
    assert not model.model.layers[0]._forward_hooks


def test_experiment_run_writes_complete_json_and_exact_raw_prompt(tmp_path):
    with ExperimentRun(
        "complete-test",
        {
            "dataset_fingerprint": "a" * 64,
            "seed": 11,
            "split_roles": ["train", "validation", "final_test"],
            "model_revision": "revision-x",
        },
        tmp_path,
    ) as run:
        run.log({
            "record_type": "prompt",
            "split_role": "validation",
            "question_id": "q-1",
            "fact_family_id": "family-1",
            "template_id": 2,
            "prompt": "The exact prompt text.",
        })
        run.complete({
            "metrics": {
                "correct_response_rate": 0.5,
                "family_macro_correct_response_rate": 0.4,
                "family_macro_coverage": 0.7,
            },
            "selection_policy": "family macro with optional minimum coverage",
            "sae_configuration": {
                "activation": "topk",
                "k": 256,
                "configuration_signature": "signature",
            },
            "instrumentation": {"valid_token_count": 12},
            "limitations": ["synthetic test only"],
        })
        summary = json.loads(run.summary_path.read_text())
        raw = json.loads(run.raw_path.read_text())
    assert summary["status"] == "complete"
    assert summary["metadata"]["dataset_fingerprint"] == "a" * 64
    assert summary["metadata"]["seed"] == 11
    assert summary["summary"]["limitations"] == ["synthetic test only"]
    assert summary["summary"]["metrics"]["family_macro_correct_response_rate"] == 0.4
    assert summary["summary"]["metrics"]["family_macro_coverage"] == 0.7
    assert summary["summary"]["sae_configuration"]["k"] == 256
    assert summary["summary"]["instrumentation"]["valid_token_count"] == 12
    assert raw["prompt"] == "The exact prompt text."
