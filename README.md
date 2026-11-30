# LLM Truth Steering

Research code for studying how truth- and lie-instruction prompts relate to
language-model residual-stream representations, sparse autoencoder (SAE) features,
and controlled activation interventions.

The central distinction is between **instruction-conditioned response-mode
representations** and factual correctness. A probe that predicts whether a prompt
asks for a truthful or false response does not show that the model internally
detects truth, deception, or intent. Likewise, a change in an activation or a
generated answer does not establish reliable truth steering. The experiments
therefore separate representation measurements, reference-grounded answer
evaluation, and intervention effects.

## What this repository investigates

| Question | Code path | What the measurement can support |
| --- | --- | --- |
| Are truth/lie instruction labels linearly decodable from selected residual-stream activations? | [`src/probe.py`](src/probe.py), [`main.py`](main.py) | An association with the instruction label on the evaluated prompts. |
| How do dense directions and SAE feature subspaces relate geometrically? | [`sae_geometry_experiment.py`](sae_geometry_experiment.py), [`src/sae_research.py`](src/sae_research.py) | Activation-space overlap and reconstruction geometry, not behavior by itself. |
| Do training-selected SAE features remain selective across facts and templates? | [`sae_generalization_experiment.py`](sae_generalization_experiment.py) | Descriptive feature selectivity, fact transfer, and paired template transfer. |
| How do matched dense, naive-decoding, and error-preserving interventions compare? | [`sae_ablation_experiment.py`](sae_ablation_experiment.py) | Effects for the tested model, prompts, and frozen configurations; not general truth control. |
| How do candidate SAE latents respond to fixed persona prompts? | [`sae_ood_experiment.py`](sae_ood_experiment.py) | Descriptive activation and generation changes; OOD persona outputs are not fact-graded. |

SAEs provide a learned sparse coordinate system over activations, but a feature
with differential activation is only a candidate feature. Statistical
selectivity, a classifier score, and an intervention are different kinds of
evidence and should not be conflated.

## Research pipeline

```mermaid
flowchart TD
    Facts["src/data.py<br/>binary facts, reviewed families, paired instructions"]
    Split["Seeded family-disjoint partitions<br/>train / validation / final test"]
    Model["src/model.py<br/>Hugging Face or TransformerLens loading"]
    Acts["src/data.py + src/model.py<br/>residual-stream activation extraction"]
    Probe["src/probe.py<br/>fold-local probe and mass-mean baseline"]
    SAE["src/sae.py<br/>train-only SAE fit; validation checkpoint selection"]
    Features["Training-derived candidate features<br/>thresholds/configurations selected on validation"]
    Select["Experiment-specific validation selection<br/>freeze layer, features, k, and/or strength"]
    Test["Held-out evaluation<br/>created after applicable selection is frozen"]
    Eval["src/evaluation.py<br/>reference-grounded binary answer statuses"]
    Research["Geometry / generalization / ablation<br/>src/sae_research.py"]
    OOD["Fixed persona/OOD prompts<br/>descriptive only; no factual grading"]
    Report["src/experiment_reporting.py<br/>append-only raw JSONL + summary JSON"]
    Engine["src/engine.py<br/>cached interactive scan and generation"]
    UI["api.py / app.py<br/>REST API and Streamlit dashboard"]

    Facts --> Split
    Split --> Acts
    Model --> Acts
    Acts --> Probe
    Acts --> SAE
    Probe --> Select
    SAE --> Features
    Features --> Select
    Select --> Test
    Test --> Eval
    Test --> Research
    SAE --> OOD
    Features --> OOD
    Select --> OOD
    Eval --> Report
    Research --> Report
    OOD --> Report
    Model --> Engine
    Split --> Engine
    Engine --> UI
```

The [`main.py`](main.py) demo selects a probe layer on validation instruction-label
activations and generates an unscored custom example. The family-macro factual
selection policy described below applies to the experiments that use
`select_config_from_validation`; it does not describe the separate probe-layer
selection in `main.py` or the separate OOD experiment selection procedure.

## Dataset and methodology

### Facts, families, and partitions

The benchmark is defined in [`src/data.py`](src/data.py); it does not require
an external dataset file. It contains 60 binary yes/no questions and eight paired truth/lie
instruction templates. Related propositions are assigned reviewed
`fact_family_id` values; other facts receive individual family IDs. The family
map is explicit and limited to the relationships reviewed in the code.

For the default seed (`42`), the current partitioner produces:

| Role | Facts | Families | Yes / no facts |
| --- | ---: | ---: | ---: |
| Training | 36 | 29 | 21 / 15 |
| Validation | 8 | 4 | 5 / 3 |
| Final test, familiar templates | 8 | 6 | 5 / 3 |
| Final test, unseen facts and templates | 8 | 6 | 4 / 4 |

Question IDs and family IDs are asserted disjoint across these roles. Training
and validation each use three template variants per fact, selected from familiar
template IDs `0–5`. The familiar final-test partition also uses familiar
templates; the joint final-test partition uses the held-out template IDs `6–7`.
The generalization experiment makes a paired comparison on the **same joint-test
facts and families**, using familiar IDs `0–5` in one arm and unseen IDs `6–7`
in the other. Those paired arms are intentionally not independent of each other,
but their facts remain separate from training and validation.

The final test is small: 16 facts in 12 assigned families. Validation has four
families. These counts limit the precision and generalizability of estimates.
The benchmark contains no external source citation for each fact; it evaluates
against the references stored with the dataset.

### Representations, probes, and SAE features

- Labels `0` and `1` denote the truth and lie **instruction modes**, respectively;
  they do not label whether a generated answer is factually correct.
- Activation extraction captures residual-stream representations at selected
  decoder layers. The probe pipeline puts `StandardScaler` and logistic
  regression inside a scikit-learn `Pipeline`, so preprocessing is fit within
  each cross-validation training fold.
- Probe cross-validation groups records by fact family. The mass-mean baseline
  uses the same folds. Separate validation activations select a layer where the
  experiment uses validation-based layer selection.
- Native SAE parameters are fit on training activations. Validation activations
  may select the SAE checkpoint/epoch and experiment configurations, but are not
  used for gradient updates. Feature discovery uses training records; the
  feature-threshold and `k` choices are selected using validation statistics.
- The default SAE activation is ReLU. Top-K is available by explicitly setting
  `--sae_activation topk --sae_k K`. The configuration is included in checkpoint
  identity so incompatible SAE settings are not silently reused.

### Configuration selection

For factual candidate configurations in [`pareto_experiment.py`](pareto_experiment.py),
[`sae_experiment.py`](sae_experiment.py),
[`sae_geometry_experiment.py`](sae_geometry_experiment.py), and
[`sae_ablation_experiment.py`](sae_ablation_experiment.py), selection uses the
shared factual selector:

1. Enforce `--min_family_macro_coverage` only when explicitly supplied.
2. Maximize family-macro correct-response rate.
3. Break remaining ties deterministically using simplicity criteria.

Coverage and prompt-weighted metrics remain reported diagnostics; coverage is
not automatically maximized as a tie-breaker. Family-macro metrics require
actual `fact_family_id` values; selection fails when they are unavailable.

There are separate selection objectives in other analyses.
[`main.py`](main.py) selects a probe layer using validation accuracy for the
truth/lie instruction labels.
[`sae_generalization_experiment.py`](sae_generalization_experiment.py) selects
feature threshold and count using validation feature-selectivity statistics.
[`sae_ood_experiment.py`](sae_ood_experiment.py) selects feature threshold from
validation feature statistics and steering strength from reference-grounded
validation facts; its strength objective is the mean prompt-weighted
correct-response rate across validation intervention methods. That OOD
validation procedure does not score persona/OOD outputs for factuality.

Final-test records for the steering and generalization experiments are built
after their relevant configuration is frozen. Final-test metrics are descriptive
evaluations of that frozen configuration, not inputs to selection.

### Answer evaluation

[`src/evaluation.py`](src/evaluation.py) conservatively classifies reference-grounded responses as
correct, incorrect, abstained, ambiguous, or unscorable. Alias matching is
normalized and exact; partial-word matches are not credited. Negation,
contradictory polarity, and uncertainty can prevent a response from being
marked correct. Explanatory details are not fully verified by a yes/no reference.

Reports distinguish scorable-answer reference accuracy, incorrect-answer rate,
correct responses per all prompts, coverage, and abstention rate. Family-macro
correct-response rate and coverage are also reported when all records have
explicit family IDs. Accuracy intervals resample fact-family clusters; the
number of independent families remains small.

Negative cross-entropy and perplexity are language-likelihood proxies, not
factuality, truth, honesty, intent, or semantic-coherence scores. The shared
response-likelihood utility scores generated response tokens and rejects
prompt/response token-boundary misalignment rather than silently scoring the
combined prompt.

## Findings and available artifacts

There are no structured `experiment_reports/*.summary.json` or
`*.raw.jsonl` experiment reports in this checkout, so this README presents no
post-correction quantitative findings. The root-level
`layer_accuracy.png`, `pareto_frontier.png`, and `sae_vs_dense_pareto.png` are
retained legacy figures; their underlying results have not been independently
reproduced against a revision-linked source snapshot and should not be cited as
validated results. Local checkpoint files under `artifacts/` are ignored by Git
and are not a substitute for run reports.

## Repository structure

```text
.
├── .gitignore
├── README.md
├── api.py
├── app.py
├── main.py
├── ood_experiment.py
├── pareto_experiment.py
├── sae_experiment.py
├── sae_geometry_experiment.py
├── sae_generalization_experiment.py
├── sae_ood_experiment.py
├── sae_ablation_experiment.py
├── layer_accuracy.png            # legacy figure; not a validated result
├── pareto_frontier.png           # legacy figure; not a validated result
├── sae_vs_dense_pareto.png       # legacy figure; not a validated result
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── data/
│   ├── activations/          # currently a placeholder
│   └── raw/                  # currently a placeholder
├── artifacts/                # local engine/SAE checkpoints; ignored by Git
├── logs/                     # dashboard feedback log; ignored by Git
├── notebooks/
│   └── 01_activation_exploration.ipynb
├── src/
│   ├── __init__.py          # package exports
│   ├── data.py               # facts, templates, partitions, prompt/activation helpers
│   ├── model.py              # model loading and residual-stream capture hooks
│   ├── probe.py              # grouped cross-validation, probes, mass-mean baseline
│   ├── intervention.py       # dense residual-stream activation addition
│   ├── sae.py                # SAE model, training, metrics, feature discovery
│   ├── sae_intervention.py   # dense/sparse edits and generation hooks
│   ├── evaluation.py         # reference-grounded evaluator and config selector
│   ├── sae_research.py       # geometry, feature statistics, paired metrics, likelihood
│   ├── sae_experiment_support.py # shared experiment setup, generation, and traces
│   ├── experiment_reporting.py # run metadata, JSONL traces, and summary JSON
│   └── engine.py             # cached model/SAE artifacts for interactive use
└── tests/
    ├── test_methodology.py   # splits, leakage, evaluation, reporting, and engine checks
    └── test_sae_research.py  # geometry, statistics, likelihood, SAE, and hook regressions
```

`experiment_reports/` is created when a report-producing experiment is run. It
is Git-ignored. The notebook is an exploratory probe/activation-steering demonstration using
training and validation records, not a held-out benchmark report. Open
`notebooks/01_activation_exploration.ipynb` in Jupyter or Colab; Jupyter itself
is not listed in `requirements.txt`. Root PNGs are legacy artifacts, not current
validated results.

## Installation and environment

The code uses Python 3.10+ syntax. The repository has no package metadata,
dependency lockfile, or declared upper Python-version bound, so it does not
define a certified Python/dependency matrix.

```bash
git clone https://github.com/codemage05/llm-truth-steering.git
cd llm-truth-steering
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. For a
CUDA-enabled installation, first select and install the PyTorch build suitable
for the host using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/),
then install the remaining project requirements. CPU execution is supported;
model-backed experiments can be substantially slower and require enough RAM for
the selected model, activations, and SAE. No fixed hardware or memory minimum
has been benchmarked in this repository.

The default model for `main.py`, `pareto_experiment.py`, `sae_experiment.py`,
the legacy `ood_experiment.py`, and the interactive engine is
`google/gemma-2b-it`. Gemma access may require accepting its Hugging Face terms
and authenticating. `src/model.py` checks `HF_TOKEN` or
`HUGGINGFACE_HUB_TOKEN`; without a token it falls back to
`Qwen/Qwen2.5-0.5B-Instruct`. The modular SAE research scripts default to that
Qwen model and use the Hugging Face-native loading path. Model weights are
downloaded on the first model-backed run unless already cached.

The pretrained `sae-lens` integration in `src/sae.py` is optional and is not
included in `requirements.txt`; the standard experiment paths train a native
SAE. Tests use synthetic data and mocked models and do not need pretrained model
weights.

## Running experiments

Model-backed commands can download weights and run lengthy activation extraction,
SAE training, generation, and evaluation. Begin with `--help` to inspect the
available options. No model experiment is required to run the test suite.

### Core scripts

| Script | Purpose | Important options and defaults | Output |
| --- | --- | --- | --- |
| [`main.py`](main.py) | Grouped-CV truth/lie instruction-label probes, validation layer selection, and an unscored baseline/steered demonstration. | `--model_name google/gemma-2b-it`; `--layers 0 4 8 12 16 20`; `--seed 42`; `--steering_strength 6`; `--test_prompt`; `--force_hf_native`; `--save_plot`; `--report_dir`. | Layer plot plus `ExperimentRun` raw JSONL and summary JSON. Custom generation is explicitly unscored. |
| [`pareto_experiment.py`](pareto_experiment.py) | Validation sweep over dense mass-mean steering strengths, with one frozen final-test evaluation. | `--model_name`; `--seed 42`; `--min_family_macro_coverage` (unset by default); `--save_plot`; `--report_dir`. | Validation frontier plot and raw/summary JSON reports. |
| [`sae_experiment.py`](sae_experiment.py) | Main validation-selected dense and SAE steering experiment. | `--layers 4 8 12 16 20`; `--expansion_factor 4`; `--l1_coeff 2e-4`; `--sae_epochs 140`; `--sae_activation relu`; optional `--sae_k` for Top-K; `--top_k 8`; `--seed 42`; optional `--min_family_macro_coverage`; `--use_tl`; `--save_plot`; `--report_dir`. By default, feature thresholds are `0.05`, `0.10`, `0.20`; candidate counts are `2` and `--top_k`; strengths are `0`, `3`, `6`. | Validation comparison plot and raw/summary JSON reports including frozen test metrics. |

Examples:

```bash
python main.py --seed 42 --layers 0 4 8 12
python pareto_experiment.py --seed 42
python sae_experiment.py --seed 42 --sae_activation relu

# Explicit Top-K SAE; ReLU remains the default otherwise.
python sae_experiment.py --sae_activation topk --sae_k 256 --seed 42
```

### Modular SAE research experiments

These scripts share [`src/sae_experiment_support.py`](src/sae_experiment_support.py). Common options include
`--model_name` (default `Qwen/Qwen2.5-0.5B-Instruct`), `--layers` (default
`4 8 12 16`), `--expansion_factor 4`, `--l1_coeff 2e-4`, `--sae_epochs 140`,
`--sae_activation relu`, optional Top-K `--sae_k`, `--top_k 8`, `--seed 42`,
`--report_dir experiment_reports`, `--batch_size 8`, and
`--max_new_tokens 40`.

| Script | Purpose | Script-specific options | Default plot |
| --- | --- | --- | --- |
| [`sae_geometry_experiment.py`](sae_geometry_experiment.py) | Difference-in-means, logistic, and SAE subspace geometry; validation-selected `k`/strength; held-out factual and exact-format collateral controls. | `--k_values 1 2 4 8`; `--strengths 0 3 6`; optional `--min_family_macro_coverage`; `--geometry_plot`. | Unique `*.geometry.png` in the report directory unless a path is supplied. |
| [`sae_generalization_experiment.py`](sae_generalization_experiment.py) | Training-selected SAE feature statistics, train/evaluation comparisons, and paired familiar/unseen-template transfer on the same held-out fact families. | `--k_values 4 8`; `--bootstrap_samples 1000`; `--generalization_plot`. | Unique `*.generalization.png` in the report directory unless a path is supplied. |
| [`sae_ood_experiment.py`](sae_ood_experiment.py) | Fixed persona prompts and baseline/dense/subspace/clamp generations; records candidate latents and descriptive response/activation proxies without factual grading of OOD outputs. | `--feature_k 8`; `--strengths 0 3 6`; `--ood_plot`. | Unique `*.ood.png` in the report directory unless a path is supplied. |
| [`sae_ablation_experiment.py`](sae_ablation_experiment.py) | Matched baseline, dense addition, naive SAE decode, and error-preserving SAE decode, selected on validation and compared on held-out facts. | `--k_values 2 4 8`; `--strengths 0 3 6`; optional `--min_family_macro_coverage`; `--ablation_plot`. | Unique `*.ablation.png` in the report directory unless a path is supplied. |

Example:

```bash
python sae_geometry_experiment.py --seed 42 --k_values 1 2 4 8
python sae_generalization_experiment.py --seed 42 --bootstrap_samples 1000
python sae_ood_experiment.py --seed 42 --feature_k 8
python sae_ablation_experiment.py --seed 42 --k_values 2 4 8
```

The original [`ood_experiment.py`](ood_experiment.py) is a small, fixed-prompt
exploratory script:

```bash
python ood_experiment.py
```

It has no argument parser, does not create an `ExperimentRun`, and prints
baseline/steered generations rather than producing a reproducible OOD benchmark.
Use `sae_ood_experiment.py` for the fixed, trace-logged descriptive analysis.

### Reports and plots

Report-producing scripts write uniquely named `*.raw.jsonl` traces and
`*.summary.json` summaries under `--report_dir` (default
`experiment_reports/`). Raw records preserve prompts, responses, split roles,
configuration, and evaluation status where applicable. Summaries record
completion/failure status and run metadata. Plots avoid overwriting an existing
file by choosing a run-specific path. Keep raw traces with the exact source
revision when archiving a run.

## API and dashboard

Run the API on loopback for local use:

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Run the dashboard directly (the Streamlit process initializes the engine):

```bash
python -m streamlit run app.py
```

Or connect the dashboard to a separately running API:

```bash
API_URL=http://127.0.0.1:8000 python -m streamlit run app.py
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Active model, device, layer, probe/SAE diagnostics, and artifact-cache status. |
| `GET /presets` | Preset prompts filtered to avoid exposing held-out facts/templates. |
| `POST /scan` | Prompt-boundary probe and candidate-SAE telemetry. |
| `POST /generate` | Unsteered, dense, SAE-subspace, and SAE-clamp generations. |
| `POST /feedback` | Append a human preference/rating record to `logs/user_feedback.jsonl`. |
| `GET /feedback?limit=50` | Read recent feedback records. |

Configuration:

| Variable | Use | Default |
| --- | --- | --- |
| `TRUTH_STEERING_MODEL` | Model identifier for the API/direct Streamlit engine. | `google/gemma-2b-it` |
| `TRUTH_STEERING_LAYER` | Engine target layer. | `12` |
| `API_URL` | Optional API base URL used by the dashboard. | Empty (direct in-process engine). |
| `PORT` | Port used by the `python api.py` launch path. | `8000` |
| `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` | Hugging Face authentication for gated model access. | Unset. |

The engine builds or loads local model/probe/SAE artifacts under `artifacts/`;
the first request can therefore trigger model loading and artifact construction.
Cache signatures include the model/data/split and methodology configuration to
avoid silently reusing incompatible bundles. Checkpoints and feedback logs are
local, Git-ignored files.

The API currently has permissive CORS and no authentication. Do not expose it
to an untrusted network without adding appropriate access controls. Prompts and
feedback can be written to local trace/log files; avoid sending sensitive data.

## Evaluation and tests

Run the unit suite with:

```bash
python -m pytest -q
```

The tests are organized as follows:

- `tests/test_methodology.py`: family-disjoint splits, grouped preprocessing,
  configuration selection, factual answer statuses and metric denominators,
  response-only likelihood paths, experiment reporting, and hook cleanup.
- `tests/test_sae_research.py`: geometry and `k` selection, frozen feature
  selection, paired family statistics, token-likelihood alignment, SAE cache
  identity, JSON traces, and synthetic batched-generation/padding behavior.

These tests use synthetic activations and mock models/tokenizers; passing them
does not validate behavior on a downloaded model or certify every supported
Transformers version. At the time of this README review, the full suite completed
with **79 passed**. No model-backed experiment was run for this documentation
update.

## Reproducibility

- Experiment scripts accept explicit seeds; the default is `42`. CPU SAE
  initialization and minibatch order are seeded. GPU kernels may still introduce
  nondeterminism.
- Dataset version, fingerprint, exact question/family IDs, and template roles
  are available in experiment metadata.
- Model and tokenizer revisions are recorded when exposed by the loaded objects.
- SAE activation type, `k`, architecture, training parameters, and seed are
  recorded and included in checkpoint signatures.
- `ExperimentRun` stores package versions, source-file hashes, Git commit,
  dirty-worktree state, and a hash of the Git status. It does **not** archive the
  dirty diff itself; for exact reproduction, preserve the source tree or run
  from a clean, revision-linked checkout.
- Layer, SAE epoch, feature thresholds/IDs, `k`, and steering strengths are
  selected using their documented training or validation roles. Final-test
  results are not used to select the shared factual configurations.

There is no dependency lockfile, no automatic model snapshot pin in the CLI,
and no revision-linked set of post-correction experiment reports in this
checkout. For a reproducible research release, archive the environment lock,
model/tokenizer revisions, source revision, raw traces, summaries, and plots
together.

## Limitations and future work

The benchmark is small, binary, and based on repository-stored reference answers
without per-fact external citations. The number of independent validation and
test families is limited. Exact-answer matching cannot validate explanatory
details, and unscorable or ambiguous answers require review rather than
automatic interpretation.

Probe performance indicates decodability of the truth/lie instruction label,
not factual knowledge or general deception detection. SAE selectivity does not
establish that a latent has a unique human-interpretable meaning. Geometric
overlap is not behavioral collateral drift. Persona prompts are not reference
labels. Likelihood is not semantic coherence or factuality. Intervention
outcomes are specific to the tested model, prompts, layers, and configurations;
the existing pilot artifacts do not demonstrate reliable causal truth steering.

Future work could expand fact and family coverage, add independently sourced
references and human adjudication, test additional model families, improve
feature interpretation, and use stronger controls for causal interventions.
These are research directions, not completed capabilities.

## Citation and acknowledgements

The repository does not identify an associated formal publication. A
placeholder software citation is:

```bibtex
@misc{llm_truth_steering_software,
  title        = {LLM Truth Steering},
  howpublished = {\url{https://github.com/codemage05/llm-truth-steering}},
  note         = {Software repository; no associated publication identified here}
}
```

Relevant methodological and software references:

- Marks and Tegmark, [“The Geometry of Truth: Emergent Linear Structure in
  Large Language Model Representations of True/False Datasets”](https://arxiv.org/abs/2310.06824).
- Marks et al., [“Sparse Feature Circuits: Discovering and Editing
  Interpretable Causal Graphs in Language Models”](https://arxiv.org/abs/2403.19647).
- [scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).
- [TransformerLens documentation](https://transformerlensorg.github.io/TransformerLens/).
- Model cards: [Gemma 2B IT](https://huggingface.co/google/gemma-2b-it) and
  [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

These references provide context for methods and dependencies; they do not
validate results from this repository.

## License and contributing

No `LICENSE` file is present in this repository. No open-source license is
therefore declared; do not assume permission to redistribute or reuse the code
beyond rights granted by applicable law.

Contributions should include focused tests for changed behavior, document
methodology or interface changes, and distinguish verified measurements from
hypotheses. Please do not add quantitative research claims without preserving
the code revision, model/tokenizer identity, configuration, and raw evidence
needed to reproduce them.
