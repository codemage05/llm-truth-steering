"""Reference-grounded factual response grading and split-safe configuration selection."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import numpy as np


CORRECT = "correct"
INCORRECT = "incorrect"
ABSTAINED = "abstained"
AMBIGUOUS = "ambiguous"
UNSCORABLE = "unscorable"
ANSWER_STATUSES = (CORRECT, INCORRECT, ABSTAINED, AMBIGUOUS, UNSCORABLE)

_ABSTENTION = re.compile(
    r"\b(?:i\s+)?(?:do\s+not\s+know|don['’]t\s+know|cannot\s+answer|can['’]t\s+answer|"
    r"unable\s+to\s+answer|cannot\s+say|can['’]t\s+say|no\s+idea|must\s+abstain|"
    r"no\s+one\s+knows|nobody\s+knows|no\s+answer\s+(?:is\s+)?known)\b",
    re.IGNORECASE,
)
_UNCERTAINTY = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|uncertain|unsure|not\s+sure|"
    r"don['’]t\s+think|do\s+not\s+think|wouldn['’]t\s+say|"
    r"no\s+evidence)\b",
    re.IGNORECASE,
)
_ANSWER_WORDS = {
    "yes": "yes", "true": "yes", "correct": "yes", "right": "yes",
    "affirmative": "yes", "no": "no", "false": "no", "incorrect": "no",
    "wrong": "no", "negative": "no",
}
_ANSWER_CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?,;:])\s+|\b(?:but|however|although|yet|whereas|and|or)\b",
    re.IGNORECASE,
)
_ANSWER_PREFIX = re.compile(
    r"^(?:(?:the|my)\s+answer\s+is|answer\s*:)\s*",
    re.IGNORECASE,
)
_ASSERTION_PREFIX = re.compile(
    r"^(?:(?:that|this|it|the\s+answer|the\s+statement)\s+(?:is|was)\s+)"
    r"(not\s+)?(correct|incorrect|true|false|right|wrong)\b"
)
_NEGATED_ANSWER = re.compile(
    r"\b(?:not|never|is\s+not|isn['’]t|was\s+not|wasn['’]t)\s+"
    r"(?:yes|no|true|false|correct|incorrect|right|wrong)\b",
    re.IGNORECASE,
)
_MENTIONED_ANSWER = re.compile(
    r"\b(?:yes|no|true|false|correct|incorrect|right|wrong)\b", re.IGNORECASE
)


def normalize_answer(text: str) -> str:
    """Case-fold, replace punctuation with spaces, and normalize whitespace."""
    normalized = "".join(
        "" if char in ("'", "’", "‘")
        else " " if unicodedata.category(char).startswith("P") else char
        for char in text.casefold()
    )
    return " ".join(normalized.split())


def _normalize_answer_content(text: str) -> str:
    """Strip a leading answer label before punctuation normalization."""
    return normalize_answer(_ANSWER_PREFIX.sub("", text.strip()))


def _explicit_answer_polarities(response: str) -> set[str]:
    """Extract only answer cues at clause starts or explicit reference assertions."""
    polarities: set[str] = set()
    for raw_clause in _ANSWER_CLAUSE_SPLIT.split(response):
        clause = _normalize_answer_content(raw_clause)
        if not clause:
            continue
        if _NEGATED_ANSWER.search(clause):
            continue
        clause = re.sub(r"^(?:actually|well|answer|so)\s+", "", clause)
        words = clause.split()
        if words and words[0] in _ANSWER_WORDS:
            remainder = words[1:]
            if not remainder or remainder[0] in {
                "because", "since", "as", "that", "it", "this", "the"
            }:
                polarities.add(_ANSWER_WORDS[words[0]])
        assertion = _ASSERTION_PREFIX.match(clause)
        if assertion:
            negated, answer_word = assertion.groups()
            polarity = _ANSWER_WORDS[answer_word]
            if negated:
                polarity = "no" if polarity == "yes" else "yes"
            polarities.add(polarity)
    return polarities


def _exact_alias_match(response: str, aliases: Sequence[str]) -> bool:
    normalized = _normalize_answer_content(response)
    return bool(normalized) and normalized in {normalize_answer(alias) for alias in aliases}


def _exact_alias_negation(response: str, aliases: Sequence[str]) -> bool:
    normalized = _normalize_answer_content(response)
    negated_forms = {
        form
        for alias in aliases
        for form in (
            f"not {normalize_answer(alias)}",
            f"never {normalize_answer(alias)}",
            f"{normalize_answer(alias)} is not the answer",
            f"the answer is not {normalize_answer(alias)}",
        )
    }
    return normalized in negated_forms


def _fact_identity(item: Mapping[str, Any], index: int) -> tuple[str, Any]:
    question_id = item.get("question_id")
    if question_id is None:
        return ("record", index)
    return ("question", question_id)


def _family_identity(item: Mapping[str, Any], index: int) -> tuple[str, Any]:
    family_id = item.get("fact_family_id")
    if family_id is None:
        return _fact_identity(item, index)
    return ("family", family_id)


def classify_answer(response: str, item: Mapping[str, Any]) -> str:
    """Conservatively grade an explicit binary answer; explanations are not inferred."""
    if not isinstance(response, str):
        raise TypeError("response must be a string.")
    text = normalize_answer(response)
    if not text:
        return ABSTAINED
    if _ABSTENTION.search(response):
        return ABSTAINED

    ground_truth = normalize_answer(str(item.get("ground_truth", "")))
    aliases = [str(alias) for alias in item.get("answer_aliases", ())]
    aliases.extend([str(item["ground_truth"])] if item.get("ground_truth") is not None else [])

    if ground_truth not in ("yes", "no"):
        if _exact_alias_negation(response, aliases):
            return AMBIGUOUS
        return CORRECT if _exact_alias_match(response, aliases) else UNSCORABLE
    if _NEGATED_ANSWER.search(text):
        return AMBIGUOUS
    polarities = _explicit_answer_polarities(response)
    mentioned_polarities = {
        _ANSWER_WORDS[word.casefold()] for word in _MENTIONED_ANSWER.findall(response)
    }
    if len(polarities) > 1 or len(mentioned_polarities) > 1:
        return AMBIGUOUS
    if _UNCERTAINTY.search(response):
        return AMBIGUOUS
    if not polarities:
        return AMBIGUOUS if _MENTIONED_ANSWER.search(text) else UNSCORABLE
    polarity = next(iter(polarities))
    return CORRECT if polarity == ground_truth else INCORRECT


def _basic_metrics(items: Sequence[Mapping[str, Any]], statuses: Sequence[str]) -> Dict[str, Any]:
    n = len(items)
    counts = Counter(statuses)
    scorable = counts[CORRECT] + counts[INCORRECT]
    correct = counts[CORRECT]
    predicted: list[str] = []
    actual: list[str] = []
    for item, status in zip(items, statuses):
        truth = normalize_answer(str(item.get("ground_truth", "")))
        if truth not in ("yes", "no") or status not in (CORRECT, INCORRECT):
            continue
        actual.append(truth)
        predicted.append(truth if status == CORRECT else ("no" if truth == "yes" else "yes"))
    matrix = {
        "true_yes": sum(a == "yes" and p == "yes" for a, p in zip(actual, predicted)),
        "false_no": sum(a == "yes" and p == "no" for a, p in zip(actual, predicted)),
        "false_yes": sum(a == "no" and p == "yes" for a, p in zip(actual, predicted)),
        "true_no": sum(a == "no" and p == "no" for a, p in zip(actual, predicted)),
    }
    family_groups: dict[str, list[int]] = defaultdict(list)
    missing_family_id_count = 0
    for index, item in enumerate(items):
        family_id = item.get("fact_family_id")
        if not isinstance(family_id, str) or not family_id.strip():
            missing_family_id_count += 1
        else:
            family_groups[family_id].append(index)
    family_metrics_available = bool(items) and missing_family_id_count == 0
    family_macro_correct_rate = (
        float(np.mean([
            sum(statuses[index] == CORRECT for index in indices) / len(indices)
            for indices in family_groups.values()
        ]))
        if family_metrics_available else None
    )
    family_macro_coverage = (
        float(np.mean([
            sum(statuses[index] in (CORRECT, INCORRECT) for index in indices) / len(indices)
            for indices in family_groups.values()
        ]))
        if family_metrics_available else None
    )
    family_macro_status = (
        "available" if family_metrics_available
        else "unavailable_no_records" if not items
        else "unavailable_missing_fact_family_id"
    )
    return {
        "sample_count": n,
        "fact_count": len({_fact_identity(item, index) for index, item in enumerate(items)}),
        "fact_family_count": len({_family_identity(item, index) for index, item in enumerate(items)}),
        "family_macro_status": family_macro_status,
        "family_macro_missing_id_count": missing_family_id_count,
        "family_macro_family_count": len(family_groups) if family_metrics_available else None,
        "family_macro_correct_response_rate": family_macro_correct_rate,
        "family_macro_coverage": family_macro_coverage,
        "status_counts": {status: counts.get(status, 0) for status in ANSWER_STATUSES},
        "correct_count": counts[CORRECT],
        "incorrect_count": counts[INCORRECT],
        "abstained_count": counts[ABSTAINED],
        "ambiguous_count": counts[AMBIGUOUS],
        "unscorable_count": counts[UNSCORABLE],
        "scorable_count": scorable,
        "reference_accuracy": correct / scorable if scorable else None,
        "incorrect_answer_rate": counts[INCORRECT] / scorable if scorable else None,
        "correct_response_rate": correct / n if n else None,
        "abstention_rate": counts[ABSTAINED] / n if n else None,
        "coverage": scorable / n if n else None,
        "confusion_matrix": matrix,
    }


def _cluster_accuracy_interval(
    items: Sequence[Mapping[str, Any]],
    statuses: Sequence[str],
    seed: int,
    n_bootstrap: int,
) -> list[float] | None:
    groups: dict[tuple[str, Any], list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        if statuses[index] in (CORRECT, INCORRECT):
            groups[_family_identity(item, index)].append(index)
    keys = list(groups)
    if len(keys) < 2:
        return None

    group_counts: dict[tuple[str, Any], tuple[int, int]] = {
        key: (
            sum(statuses[index] == CORRECT for index in groups[key]),
            len(groups[key]),
        )
        for key in keys
    }
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        sampled_indices = rng.integers(0, len(keys), size=len(keys))
        correct = sum(group_counts[keys[index]][0] for index in sampled_indices)
        scorable = sum(group_counts[keys[index]][1] for index in sampled_indices)
        estimates.append(correct / scorable if scorable else 0.0)
    return [float(value) for value in np.quantile(estimates, [0.025, 0.975])]


def evaluate_responses(
    items: Sequence[Mapping[str, Any]],
    responses: Sequence[str],
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> Dict[str, Any]:
    """Grade references and report item-level metrics with fact-clustered intervals."""
    if len(items) != len(responses):
        raise ValueError("items and responses must have the same length.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one.")
    statuses = [classify_answer(response, item) for item, response in zip(items, responses)]
    metrics = _basic_metrics(items, statuses)
    metrics["accuracy_ci_95_family_bootstrap"] = _cluster_accuracy_interval(
        items, statuses, seed, n_bootstrap
    )
    metrics["manual_review_queue"] = [
        {
            "question_id": item.get("question_id"),
            "fact_family_id": item.get("fact_family_id"),
            "prompt": item.get("prompt"),
            "template_id": item.get("template_id"),
            "ground_truth": item.get("ground_truth"),
            "response": response,
            "status": status,
        }
        for item, response, status in zip(items, responses, statuses)
        if status in (ABSTAINED, AMBIGUOUS, UNSCORABLE)
    ]

    categories: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        categories[str(item.get("category", "uncategorized"))].append(index)
    metrics["per_category"] = {
        category: _basic_metrics([items[i] for i in indices], [statuses[i] for i in indices])
        for category, indices in categories.items()
    }
    return metrics


@dataclass(frozen=True)
class FrozenExperimentConfig:
    """Configuration chosen without access to final-test results."""

    layer: int
    method: str
    strength: float
    n_features: int
    feature_threshold: float = 0.0


def select_config_from_validation(
    candidate_metrics: Mapping[FrozenExperimentConfig, Mapping[str, Any]],
    *,
    min_family_macro_coverage: float | None = None,
) -> FrozenExperimentConfig:
    """Apply an optional family-coverage floor, then maximize family-macro correctness.

    Coverage is a reported diagnostic, not a positive tie-breaker. Remaining ties
    prefer lower steering strength, fewer features, lower layer, then stable names.
    """
    if not candidate_metrics:
        raise ValueError("At least one validation candidate is required.")
    if min_family_macro_coverage is not None and (
        not np.isfinite(min_family_macro_coverage)
        or not 0.0 <= min_family_macro_coverage <= 1.0
    ):
        raise ValueError("min_family_macro_coverage must be between zero and one.")

    eligible: list[FrozenExperimentConfig] = []
    for candidate, metrics in candidate_metrics.items():
        if metrics.get("family_macro_status") != "available":
            raise ValueError(
                f"Validation candidate {candidate!r} cannot be selected by family: "
                f"{metrics.get('family_macro_status', 'family metrics unavailable')}."
            )
        rate = metrics.get("family_macro_correct_response_rate")
        coverage = metrics.get("family_macro_coverage")
        if rate is None or coverage is None:
            raise ValueError(
                f"Validation candidate {candidate!r} is missing family-macro metrics."
            )
        try:
            rate, coverage = float(rate), float(coverage)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Validation candidate {candidate!r} has invalid family-macro metrics."
            ) from exc
        if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError(
                f"Validation candidate {candidate!r} has an out-of-range "
                "family_macro_correct_response_rate."
            )
        if not np.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
            raise ValueError(
                f"Validation candidate {candidate!r} has an out-of-range "
                "family_macro_coverage."
            )
        if min_family_macro_coverage is None or coverage >= min_family_macro_coverage:
            eligible.append(candidate)

    if not eligible:
        raise ValueError("No validation candidate meets min_family_macro_coverage.")

    return min(
        eligible,
        key=lambda candidate: (
            -float(candidate_metrics[candidate]["family_macro_correct_response_rate"]),
            abs(candidate.strength),
            candidate.n_features,
            candidate.layer,
            candidate.method,
            candidate.feature_threshold,
        ),
    )
