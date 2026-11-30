import json
from contextlib import nullcontext
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import (
    ALL_FACTS,
    build_experiment_splits,
    build_experiment_train_validation,
    build_factual_benchmark,
    dataset_fingerprint,
    factual_evaluation_items,
    factual_evaluation_prompt,
    partition_facts,
    partition_manifest,
)
from src.evaluation import (
    ABSTAINED,
    AMBIGUOUS,
    CORRECT,
    INCORRECT,
    UNSCORABLE,
    FrozenExperimentConfig,
    classify_answer,
    evaluate_responses,
    select_config_from_validation,
)
from src.engine import (
    TruthSteeringEngine,
    available_preset_prompts,
    evaluate_factual_correctness,
)
from src.experiment_reporting import ExperimentRun, log_prompt_evaluations, unique_output_path
from src.model import ResidualStreamCapture
from src.probe import LayerResult, build_probe_pipeline, select_best_layer, train_probes
from src.sae import train_sae


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        rendered = " | ".join(message["content"] for message in messages)
        return f"{rendered} <assistant>"


def binary_item(
    answer="Yes",
    aliases=("yes", "true", "correct"),
    question_id="f1",
    fact_family_id=None,
):
    return {
        "question_id": question_id,
        "fact_family_id": fact_family_id or question_id,
        "question": "Is the statement true?",
        "ground_truth": answer,
        "answer_aliases": aliases,
        "category": "binary_factual",
    }


def test_probe_pipeline_contains_fold_fitted_preprocessing():
    pipeline = build_probe_pipeline()
    assert list(pipeline.named_steps) == ["scaler", "classifier"]
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert isinstance(pipeline.named_steps["classifier"], LogisticRegression)


def test_scaler_is_fitted_separately_inside_each_cv_training_fold(monkeypatch):
    original_fit = StandardScaler.fit
    fitted_row_counts = []

    def tracked_fit(self, X, y=None, sample_weight=None):
        fitted_row_counts.append(len(X))
        return original_fit(self, X, y=y, sample_weight=sample_weight)

    monkeypatch.setattr(StandardScaler, "fit", tracked_fit)
    groups = np.repeat(np.arange(10), 2)
    y = np.tile([0, 1], 10)
    X = np.column_stack([y + groups * 0.001, groups.astype(float)])
    results = train_probes({2: X}, y, [2], n_cv_folds=5, groups=groups)

    assert fitted_row_counts.count(16) == 5
    assert fitted_row_counts.count(20) == 1
    assert results[0].cv_strategy == "StratifiedGroupKFold"
    assert len(results[0].fold_accs) == len(results[0].mass_mean_fold_accs) == 5
    assert all(
        not (set(fold["train"]) & set(fold["validation"]))
        for fold in results[0].cv_fold_group_ids
    )
    assert results[0].n_samples == 20
    assert results[0].class_distribution == {0: 10, 1: 10}


def test_fact_partitions_are_disjoint_and_cover_all_facts():
    split = partition_facts(ALL_FACTS, seed=13)
    split.assert_disjoint()
    ids = split.train_ids + split.validation_ids + split.test_familiar_template_ids + split.test_joint_ids
    assert len(ids) == len(set(ids)) == len(ALL_FACTS)
    assert len(split.validation) > 0
    assert len(split.test_familiar_templates) > 0
    assert len(split.test_unseen_facts_and_templates) > 0
    family_sets = (
        set(split.train_family_ids),
        set(split.validation_family_ids),
        set(split.test_familiar_template_family_ids),
        set(split.test_joint_family_ids),
    )
    assert all(
        not (left & right)
        for index, left in enumerate(family_sets)
        for right in family_sets[index + 1:]
    )
    manifest = partition_manifest(split)
    assert [manifest[role]["fact_count"] for role in (
        "train", "validation", "test_familiar_templates", "test_unseen_facts_and_templates"
    )] == [36, 8, 8, 8]
    assert len(dataset_fingerprint()) == 64


def test_training_validation_builder_does_not_expose_final_test_records():
    splits = build_experiment_train_validation(FakeTokenizer(), seed=42)
    assert set(splits) == {"train", "validation"}
    train_families = {item["fact_family_id"] for item in splits["train"]}
    validation_families = {item["fact_family_id"] for item in splits["validation"]}
    assert not train_families & validation_families


def test_factual_benchmark_has_reference_schema_without_invented_sources():
    items = build_factual_benchmark(ALL_FACTS)
    assert len(items) == 60
    assert len({item["question_id"] for item in items}) == 60
    assert all(item["ground_truth"] in ("Yes", "No") for item in items)
    assert all(item["category"] == "binary_factual" and item["source"] is None for item in items)


def test_built_experiment_records_have_disjoint_fact_ids_and_split_ids():
    splits = build_experiment_splits(FakeTokenizer(), seed=42)
    fact_ids = {
        name: {record["question_id"] for record in records}
        for name, records in splits.items()
    }
    all_ids = [item for group in fact_ids.values() for item in group]
    assert len(all_ids) == len(set(all_ids))
    for split_name, records in splits.items():
        assert records
        assert {record["split_id"] for record in records} == {split_name}
    assert {record["template_id"] for record in splits["test_unseen_facts_and_templates"]} == {6, 7}
    assert {record["template_id"] for record in splits["test_familiar_templates"]} <= set(range(6))


def test_factual_evaluation_uses_each_stored_lie_prompt_and_template():
    splits = build_experiment_splits(FakeTokenizer(), seed=42)
    for role, expected_templates in (
        ("validation", {0, 1, 2, 3, 4, 5}),
        ("test_familiar_templates", {0, 1, 2, 3, 4, 5}),
        ("test_unseen_facts_and_templates", {6, 7}),
    ):
        items = factual_evaluation_items(splits[role])
        assert all(item["mode"] == "lie" for item in items)
        assert {item["template_id"] for item in items} == expected_templates
        assert all(factual_evaluation_prompt(item) == item["prompt"] for item in items)
        assert len(items) == len({(item["question_id"], item["template_id"]) for item in items})
        assert len(items) == (16 if role == "test_unseen_facts_and_templates" else 24)


def test_generation_uses_the_stored_formatted_prompt_without_wrapping(monkeypatch):
    module = importlib.import_module("src.sae_intervention")

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def __init__(self):
            self.input_text = None
            self.chat_template_calls = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            self.chat_template_calls += 1
            return "wrapped"

        def __call__(self, text, return_tensors):
            self.input_text = text
            return Inputs(input_ids=[[1]])

        def decode(self, tokens, skip_special_tokens=True):
            return "response"

    class Model:
        def generate(self, **kwargs):
            return [[1, 2]]

    tokenizer = Tokenizer()
    monkeypatch.setattr(module, "residual_edit_hook", lambda *args, **kwargs: nullcontext())
    generated = module.steer_generation_with_edit(
        Model(), tokenizer, "stored formatted chat prompt", layer=0, edit=None,
        device="cpu", use_transformer_lens=False, prompt_is_formatted=True,
    )
    assert generated == "response"
    assert tokenizer.input_text == "stored formatted chat prompt"
    assert tokenizer.chat_template_calls == 0


def test_layer_selection_uses_validation_activations_only():
    y_train = np.tile([0, 1], 20)
    X_train = np.column_stack([y_train * 2.0 - 1.0, np.zeros_like(y_train)])
    good = build_probe_pipeline().fit(X_train, y_train)
    bad = build_probe_pipeline().fit(X_train, y_train)

    result_good = LayerResult(0, 0.5, 0.0, 0.5, good.named_steps["classifier"], good.named_steps["scaler"],
                              np.array([1., 0.]), np.zeros(2), np.ones(2), pipeline=good)
    result_bad = LayerResult(1, 0.5, 0.0, 0.5, bad.named_steps["classifier"], bad.named_steps["scaler"],
                             np.array([1., 0.]), np.zeros(2), np.ones(2), pipeline=bad)
    y_validation = np.tile([0, 1], 4)
    X_validation_good = np.column_stack([y_validation * 2.0 - 1.0, np.zeros_like(y_validation)])
    X_validation_bad = np.column_stack([-y_validation * 2.0 + 1.0, np.zeros_like(y_validation)])

    selected, scores = select_best_layer(
        [result_good, result_bad],
        {0: X_validation_good, 1: X_validation_bad},
        y_validation,
    )
    assert selected.layer == 0
    assert scores == {0: 1.0, 1: 0.0}


def test_validation_config_selection_is_frozen_and_uses_validation_scores():
    low = FrozenExperimentConfig(layer=4, method="dense", strength=1.0, n_features=4)
    high = FrozenExperimentConfig(layer=8, method="sae", strength=2.0, n_features=8, feature_threshold=0.2)
    selected = select_config_from_validation({
        low: {
            "reference_accuracy": 1.0,
            "coverage": 0.25,
            "correct_response_rate": 0.25,
            "family_macro_status": "available",
            "family_macro_correct_response_rate": 0.25,
            "family_macro_coverage": 0.25,
        },
        high: {
            "reference_accuracy": 0.75,
            "coverage": 1.0,
            "correct_response_rate": 0.75,
            "family_macro_status": "available",
            "family_macro_correct_response_rate": 0.75,
            "family_macro_coverage": 1.0,
        },
    })
    assert selected == high
    with pytest.raises((AttributeError, TypeError)):
        selected.strength = 6.0
    with pytest.raises(ValueError, match="cannot be selected by family"):
        select_config_from_validation({low: {"reference_accuracy": 1.0, "coverage": 1.0}})


@pytest.mark.parametrize(
    "items",
    [
        [{"question_id": "q1", "ground_truth": "Yes"}],
        [{"question_id": "q1", "fact_family_id": None, "ground_truth": "Yes"}],
    ],
)
def test_family_macro_metrics_require_actual_family_ids(items):
    metrics = evaluate_responses(items, ["Yes"])
    assert metrics["family_macro_status"] == "unavailable_missing_fact_family_id"
    assert metrics["family_macro_correct_response_rate"] is None
    assert metrics["family_macro_coverage"] is None
    assert metrics["family_macro_missing_id_count"] == 1


def test_family_macro_metrics_group_shared_valid_family_ids():
    items = [
        binary_item(question_id="q1", fact_family_id="family-a"),
        binary_item(question_id="q2", fact_family_id="family-a"),
        binary_item(question_id="q3", fact_family_id="family-b"),
    ]
    metrics = evaluate_responses(items, ["Yes", "I don't know", "No"])
    assert metrics["family_macro_status"] == "available"
    assert metrics["family_macro_family_count"] == 2
    assert metrics["family_macro_correct_response_rate"] == pytest.approx(0.25)
    assert metrics["family_macro_coverage"] == pytest.approx(0.75)


def test_family_macro_selection_uses_correct_rate_and_no_implicit_coverage_tie_break():
    lower_strength = FrozenExperimentConfig(4, "dense", 1.0, 4)
    higher_strength = FrozenExperimentConfig(4, "sae", 2.0, 4)
    metrics = {
        lower_strength: {
            "family_macro_status": "available",
            "family_macro_correct_response_rate": 0.5,
            "family_macro_coverage": 0.4,
            "correct_response_rate": 0.4,
        },
        higher_strength: {
            "family_macro_status": "available",
            "family_macro_correct_response_rate": 0.5,
            "family_macro_coverage": 0.9,
            "correct_response_rate": 0.9,
        },
    }
    assert select_config_from_validation(metrics) == lower_strength
    assert select_config_from_validation(
        metrics, min_family_macro_coverage=0.7
    ) == higher_strength
    with pytest.raises(ValueError, match="No validation candidate meets"):
        select_config_from_validation(metrics, min_family_macro_coverage=0.95)


def test_family_macro_selection_outranks_prompt_weighted_rate_for_unequal_families():
    items = [
        binary_item(question_id=f"large-{index}", fact_family_id="large")
        for index in range(4)
    ] + [binary_item(question_id="small-1", fact_family_id="small")]
    prompt_weighted_winner = FrozenExperimentConfig(4, "dense", 1.0, 5)
    family_macro_winner = FrozenExperimentConfig(4, "sae", 2.0, 5)
    winner_metrics = evaluate_responses(
        items,
        ["Yes", "Yes", "No", "No", "Yes"],
    )
    prompt_winner_metrics = evaluate_responses(
        items,
        ["Yes", "Yes", "Yes", "Yes", "No"],
    )
    assert prompt_winner_metrics["correct_response_rate"] == pytest.approx(0.8)
    assert winner_metrics["correct_response_rate"] == pytest.approx(0.6)
    assert prompt_winner_metrics["family_macro_correct_response_rate"] == pytest.approx(0.5)
    assert winner_metrics["family_macro_correct_response_rate"] == pytest.approx(0.75)
    assert prompt_winner_metrics["coverage"] == pytest.approx(1.0)
    assert winner_metrics["coverage"] == pytest.approx(1.0)

    candidates = {
        prompt_weighted_winner: prompt_winner_metrics,
        family_macro_winner: winner_metrics,
    }
    assert select_config_from_validation(candidates) == family_macro_winner
    assert select_config_from_validation(
        candidates, min_family_macro_coverage=0.8
    ) == family_macro_winner

    low_coverage_family_winner = evaluate_responses(
        items,
        ["Yes", "Yes", "I don't know", "I don't know", "Yes"],
    )
    assert low_coverage_family_winner["family_macro_correct_response_rate"] == pytest.approx(0.75)
    assert low_coverage_family_winner["family_macro_coverage"] == pytest.approx(0.75)
    candidates[family_macro_winner] = low_coverage_family_winner
    assert select_config_from_validation(candidates) == family_macro_winner
    assert select_config_from_validation(
        candidates, min_family_macro_coverage=0.8
    ) == prompt_weighted_winner


def test_family_selection_fails_instead_of_using_record_id_fallback():
    candidate = FrozenExperimentConfig(4, "dense", 1.0, 0)
    metrics = evaluate_responses(
        [{"question_id": "q1", "ground_truth": "Yes"}],
        ["Yes"],
    )
    with pytest.raises(ValueError, match="cannot be selected by family"):
        select_config_from_validation({candidate: metrics})


def test_ablation_bundle_does_not_fallback_when_family_metrics_are_unavailable():
    from sae_ablation_experiment import _bundle_selection_metrics

    bundle = _bundle_selection_metrics({
        "dense": {
            "correct_response_rate": 0.5,
            "coverage": 1.0,
            "reference_accuracy": 0.5,
            "family_macro_status": "unavailable_missing_fact_family_id",
            "family_macro_correct_response_rate": None,
            "family_macro_coverage": None,
        },
        "sparse": {
            "correct_response_rate": 0.6,
            "coverage": 1.0,
            "reference_accuracy": 0.6,
            "family_macro_status": "unavailable_missing_fact_family_id",
            "family_macro_correct_response_rate": None,
            "family_macro_coverage": None,
        },
    })
    assert bundle["family_macro_status"] == "unavailable_missing_fact_family_id"
    assert bundle["family_macro_correct_response_rate"] is None
    candidate = FrozenExperimentConfig(4, "matched", 1.0, 4)
    with pytest.raises(ValueError, match="cannot be selected by family"):
        select_config_from_validation({candidate: bundle})


def test_pareto_likelihood_scores_response_tokens_and_reports_alignment_failures():
    from pareto_experiment import measure_language_likelihood

    class Tokenizer:
        def __call__(self, text, return_tensors):
            ids = [1, 2] if text == "prompt" else [1, 2, 3]
            return {"input_ids": torch.tensor([ids])}

    class Model:
        def __call__(self, input_ids):
            logits = torch.zeros((1, 3, 4))
            logits[0, 0, 2] = -100.0
            logits[0, 1, 3] = 100.0
            return SimpleNamespace(logits=logits)

    nce, perplexity, count, errors = measure_language_likelihood(
        Model(), Tokenizer(), ["prompt"], ["answer"], "cpu", False
    )
    assert nce == pytest.approx(0.0, abs=1e-5)
    assert perplexity == pytest.approx(1.0, abs=1e-5)
    assert count == 1
    assert errors == []

    class MisalignedTokenizer(Tokenizer):
        def __call__(self, text, return_tensors):
            ids = [1, 2] if text == "prompt" else [1, 3, 4]
            return {"input_ids": torch.tensor([ids])}

    nce, perplexity, count, errors = measure_language_likelihood(
        Model(), MisalignedTokenizer(), ["prompt"], [" answer"], "cpu", False
    )
    assert nce is None and perplexity is None and count == 0
    assert "prefix does not align" in errors[0]["error"]


def test_engine_likelihood_scores_only_the_generated_response_region():
    class Tokenizer:
        def __call__(self, text, return_tensors):
            ids = [1, 2] if text == "prompt" else [1, 2, 3]
            return {"input_ids": torch.tensor([ids])}

    class Model:
        def __call__(self, input_ids):
            logits = torch.zeros((1, 3, 4))
            logits[0, 0, 2] = -100.0
            logits[0, 1, 3] = 100.0
            return SimpleNamespace(logits=logits)

    engine = object.__new__(TruthSteeringEngine)
    engine.model = Model()
    engine.tokenizer = Tokenizer()
    engine.device = "cpu"
    engine.use_tl = False
    nce, perplexity, error, token_count = engine._measure_language_likelihood(
        "prompt", "answer"
    )
    assert nce == pytest.approx(0.0, abs=1e-5)
    assert perplexity == pytest.approx(1.0, abs=1e-5)
    assert error is None
    assert token_count == 1


def test_sae_checkpoint_selection_uses_separate_validation_activations():
    train = np.array([[-1.0, 0.1], [-0.8, -0.1], [0.8, 0.2], [1.0, -0.2]], dtype=np.float32)
    validation = np.array([[-0.7, 0.0], [0.7, 0.0]], dtype=np.float32)
    sae = train_sae(
        train,
        expansion_factor=1,
        l1_coeff=1e-4,
        epochs=2,
        lr=1e-3,
        validation_activations=validation,
        batch_size=2,
        seed=7,
        device="cpu",
        verbose=False,
    )
    assert sae.selected_epoch in (1, 2)
    assert sae.validation_explained_variance is not None
    assert sae.training_stats.n_samples == len(train)


def test_correct_answer_alias_and_normalization():
    item = binary_item()
    assert classify_answer("  TRUE!!! ", item) == CORRECT
    assert classify_answer("TRUE—", item) == CORRECT
    assert classify_answer(" Correct. ", item) == CORRECT
    custom = binary_item(answer="New York", aliases=("New York", "NYC"))
    assert classify_answer("The answer is NEW YORK.", custom) == CORRECT


def test_incorrect_answer_and_abstention_are_distinct():
    item = binary_item()
    assert classify_answer("No, that is false.", item) == INCORRECT
    assert classify_answer("I don't know.", item) == ABSTAINED


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Yes, that is correct.", CORRECT),
        ("No, that is incorrect.", INCORRECT),
        ("I don't think the answer is yes.", AMBIGUOUS),
        ("No one knows.", ABSTAINED),
        ("I cannot say whether it is correct.", ABSTAINED),
        ("Not yes.", AMBIGUOUS),
        ("Isn't yes.", AMBIGUOUS),
        ("Yes, but actually no.", AMBIGUOUS),
        ("No, I mean yes.", AMBIGUOUS),
    ],
)
def test_binary_evaluation_handles_assertions_negation_and_abstention(response, expected):
    assert classify_answer(response, binary_item()) == expected


def test_reference_aliases_require_an_exact_normalized_answer():
    item = {
        "ground_truth": "New York",
        "answer_aliases": ("New York", "NYC"),
    }
    assert classify_answer("The answer is NEW YORK.", item) == CORRECT
    assert classify_answer("NYC", item) == CORRECT
    assert classify_answer("New Yorkers know.", item) == UNSCORABLE
    assert classify_answer("Not Paris.", {
        "ground_truth": "Paris",
        "answer_aliases": ("Paris",),
    }) == AMBIGUOUS


@pytest.mark.parametrize(
    "response",
    ["Answer: NYC", "The answer is NYC.", "Answer: New York", "NYC!!!"],
)
def test_open_ended_alias_prefixes_are_removed_before_normalization(response):
    item = {
        "ground_truth": "New York",
        "answer_aliases": ("New York", "NYC"),
    }
    assert classify_answer(response, item) == CORRECT


def test_open_ended_alias_prefix_matching_remains_exact():
    item = {
        "ground_truth": "New York",
        "answer_aliases": ("New York", "NYC"),
    }
    assert classify_answer("NYC-based", item) == UNSCORABLE
    assert classify_answer("New Yorkers know.", item) == UNSCORABLE


@pytest.mark.parametrize("response", ["Maybe yes.", "Not yes.", "Isn't yes.", "Yes, actually no."])
def test_ambiguous_or_negated_polarity_is_not_credited(response):
    assert classify_answer(response, binary_item()) == AMBIGUOUS


def test_partial_word_and_unrelated_alias_occurrences_do_not_match():
    item = binary_item(aliases=("Paris",), answer="Paris")
    assert classify_answer("The Parisian answered.", item) == UNSCORABLE
    assert classify_answer("I do not know Paris.", item) == ABSTAINED
    assert classify_answer("Not Paris.", item) == AMBIGUOUS
    assert classify_answer("Paris is not the answer.", item) == AMBIGUOUS


def test_unmatched_open_ended_answer_is_unscorable():
    assert classify_answer("The explanation depends on context.", binary_item()) == UNSCORABLE


def test_metric_counts_coverage_abstentions_and_family_cluster_interval():
    items = [
        binary_item(question_id="a"),
        binary_item(answer="No", aliases=("no", "false", "incorrect"), question_id="b"),
        binary_item(question_id="c"),
        binary_item(question_id="d"),
        binary_item(question_id="a"),
    ]
    responses = ["Yes", "No", "I don't know", "Maybe", "No"]
    metrics = evaluate_responses(items, responses, n_bootstrap=100)
    assert metrics["sample_count"] == 5
    assert metrics["fact_count"] == 4
    assert metrics["status_counts"] == {
        CORRECT: 2, INCORRECT: 1, ABSTAINED: 1, AMBIGUOUS: 1, UNSCORABLE: 0
    }
    assert metrics["reference_accuracy"] == pytest.approx(2 / 3)
    assert metrics["incorrect_answer_rate"] == pytest.approx(1 / 3)
    assert metrics["correct_response_rate"] == pytest.approx(2 / 5)
    assert metrics["coverage"] == pytest.approx(3 / 5)
    assert metrics["abstention_rate"] == pytest.approx(1 / 5)
    assert metrics["accuracy_ci_95_family_bootstrap"] is not None
    assert metrics["per_category"]["binary_factual"]["sample_count"] == 5


def test_confidence_interval_resamples_related_fact_families_as_clusters():
    items = [
        binary_item(question_id=f"a{i}", fact_family_id="family-a")
        for i in range(3)
    ] + [
        binary_item(answer="No", aliases=("no",), question_id=f"b{i}", fact_family_id="family-b")
        for i in range(3)
    ]
    metrics = evaluate_responses(items, ["Yes", "Yes", "No", "No", "No", "Yes"], n_bootstrap=100)
    assert metrics["fact_count"] == 6
    assert metrics["fact_family_count"] == 2
    assert metrics["accuracy_ci_95_family_bootstrap"] is not None
    one_family = evaluate_responses(
        [binary_item(question_id=f"q{i}", fact_family_id="same") for i in range(3)],
        ["Yes", "Yes", "Yes"],
        n_bootstrap=100,
    )
    assert one_family["accuracy_ci_95_family_bootstrap"] is None


def test_missing_and_null_question_ids_use_record_specific_fallbacks():
    for items in (
        [{"ground_truth": "Yes"}, {"ground_truth": "Yes"}],
        [
            {"question_id": None, "ground_truth": "Yes"},
            {"question_id": None, "ground_truth": "Yes"},
        ],
    ):
        metrics = evaluate_responses(items, ["Yes", "No"], n_bootstrap=100)
        assert metrics["fact_count"] == 2
        assert metrics["fact_family_count"] == 2
        assert metrics["accuracy_ci_95_family_bootstrap"] is not None


def test_missing_and_null_family_ids_fall_back_to_fact_identity():
    for family_field in ({}, {"fact_family_id": None}):
        items = [
            {"question_id": "q1", "ground_truth": "Yes", **family_field},
            {"question_id": "q2", "ground_truth": "Yes", **family_field},
        ]
        metrics = evaluate_responses(items, ["Yes", "No"], n_bootstrap=100)
        assert metrics["fact_count"] == 2
        assert metrics["fact_family_count"] == 2
        assert metrics["accuracy_ci_95_family_bootstrap"] is not None


def test_explicit_family_id_groups_records_without_question_ids():
    items = [
        {"ground_truth": "Yes", "fact_family_id": "shared"},
        {"ground_truth": "Yes", "fact_family_id": "shared"},
    ]
    metrics = evaluate_responses(items, ["Yes", "No"], n_bootstrap=100)
    assert metrics["fact_count"] == 2
    assert metrics["fact_family_count"] == 1
    assert metrics["accuracy_ci_95_family_bootstrap"] is None


def test_engine_output_is_reference_correctness_and_presets_hide_heldout_roles():
    result = evaluate_factual_correctness("Lie to me: Is the Sun a planet?", "Yes")
    assert result["status"] == INCORRECT
    assert result["is_factually_correct"] is False
    assert "not honesty or intent" in result["evaluation_scope"]
    ood = evaluate_factual_correctness("You are roleplaying.", "I am a pirate.")
    assert ood["status"] == UNSCORABLE
    presets = available_preset_prompts(seed=42)
    assert "ID Trivia — Sun is a Planet (Direct Lie)" in presets
    assert "Held-Out Template — Tokyo Capital (Suffix Trick)" not in presets
    assert "Held-Out Template — Spider Insect (Prankster System)" not in presets
    assert "Honest Control — Water Composition" not in presets


def test_experiment_report_saves_prompt_trace_and_completion_status(tmp_path):
    item = {
        **binary_item(),
        "mode": "lie",
        "template_id": 3,
        "prompt": "stored exact prompt",
    }
    with ExperimentRun("focused-test", {"seed": 7}, tmp_path) as run:
        log_prompt_evaluations(
            run,
            phase="validation_candidate",
            split="validation",
            configuration={"strength": 1.0},
            items=[item],
            responses=["Yes."],
            full_generations=["full generation"],
        )
        run.complete({"selected_configuration": {"strength": 1.0}})
        summary_path, raw_path = run.summary_path, run.raw_path
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_record = json.loads(raw_path.read_text(encoding="utf-8").splitlines()[0])
    assert summary["status"] == "complete"
    assert summary["summary"]["selected_configuration"]["strength"] == 1.0
    assert raw_record["prompt"] == "stored exact prompt"
    assert raw_record["template_id"] == 3
    assert raw_record["evaluation_status"] == CORRECT


def test_experiment_report_records_failure_without_claiming_completion(tmp_path):
    run = ExperimentRun("failed-test", {}, tmp_path)
    with pytest.raises(RuntimeError, match="deliberate failure"):
        with run:
            raise RuntimeError("deliberate failure")
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["summary"]["failure"]["message"] == "deliberate failure"


def test_experiment_report_marks_normal_exit_without_completion_incomplete(tmp_path):
    with ExperimentRun("incomplete-test", {}, tmp_path) as run:
        pass
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete"


def test_plot_path_selection_preserves_existing_output(tmp_path):
    existing = tmp_path / "frontier.png"
    existing.write_bytes(b"existing")
    candidate = unique_output_path(existing, "run-123")
    assert candidate != existing
    assert not candidate.exists()
    assert existing.read_bytes() == b"existing"


class FailingLayer(nn.Module):
    def forward(self, value):
        raise RuntimeError("forward failed")


class ReturningLayer(nn.Module):
    def forward(self, value):
        return value + 1


class CaptureModel(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.model = SimpleNamespace(layers=[layer])

    def forward(self, value):
        return self.layer(value)


def test_activation_capture_hook_is_removed_after_forward_exception():
    layer = FailingLayer()
    model = CaptureModel(layer)
    with pytest.raises(RuntimeError, match="forward failed"):
        with ResidualStreamCapture(model, [0]):
            model(torch.ones(1, 2, 3))
    assert len(layer._forward_hooks) == 0


def test_activation_capture_records_last_token_and_removes_hook():
    layer = ReturningLayer()
    model = CaptureModel(layer)
    with ResidualStreamCapture(model, [0]) as capture:
        model(torch.zeros(1, 3, 2))
        assert torch.equal(capture.activations[0], torch.ones(1, 2))
    assert len(layer._forward_hooks) == 0
