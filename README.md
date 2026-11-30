# LLM Truth Steering

This repository explores truth/lie instruction-label activation patterns, linear probes,
Sparse Autoencoders (SAEs), and residual-stream interventions in instruction-tuned
language models. Probe performance is correlational; intervention effects are
model-, prompt-, and configuration-specific. Neither feature labels nor steering
effects establish that a model detects deception generally or guarantees truthful
outputs.

## Repository layout

```text
.
├── app.py                   # Streamlit interface
├── api.py                   # FastAPI service
├── main.py                  # Probe and dense-steering demonstration
├── pareto_experiment.py     # Validation sweep; one frozen final-test setting
├── sae_experiment.py        # Dense/SAE validation selection and final evaluation
├── ood_experiment.py        # Exploratory persona prompt comparisons
├── sae_geometry_experiment.py       # SAE subspace geometry and collateral controls
├── sae_generalization_experiment.py # Frozen-feature and paired template transfer
├── sae_ood_experiment.py            # Descriptive persona/OOD latent analysis
├── sae_ablation_experiment.py       # Matched naive/error-preserving decode ablation
├── src/
│   ├── data.py              # Facts, instruction templates, grouped data partitions
│   ├── evaluation.py        # Reference-grounded grading and metrics
│   ├── experiment_reporting.py # Raw JSONL and run-status summary reports
│   ├── sae_experiment_support.py # Shared split-safe setup, generation, and traces
│   ├── sae_research.py      # Geometry, feature, pairing, and likelihood utilities
│   ├── engine.py            # UI/API engine and artifact handling
│   ├── model.py             # Model loading and activation hooks
│   ├── probe.py             # Fold-local probe pipeline and mass-mean baseline
│   ├── sae.py               # SAE training, reconstruction metrics, feature discovery
│   ├── intervention.py      # Dense steering
│   └── sae_intervention.py  # Sparse steering and feature edits
├── tests/
│   └── test_methodology.py  # Leakage, split, grading, and hook regressions
└── notebooks/
    └── 01_activation_exploration.ipynb
```

### Experiment architecture

```mermaid
flowchart TD
    Data["src/data.py<br/>family-disjoint train / validation / final test"]
    Setup["src/sae_experiment_support.py<br/>train-only probe, SAE, feature IDs"]
    Analysis["src/sae_research.py<br/>pure geometry / metrics / alignment helpers"]
    Eval["src/evaluation.py<br/>reference-grounded scoring + family intervals"]
    Report["src/experiment_reporting.py<br/>raw JSONL + summary JSON"]
    Main["sae_experiment.py<br/>main validation-selected steering experiment"]
    Geometry["sae_geometry_experiment.py"]
    Generalization["sae_generalization_experiment.py"]
    OOD["sae_ood_experiment.py"]
    Ablation["sae_ablation_experiment.py"]

    Data --> Setup
    Setup --> Main
    Setup --> Geometry
    Setup --> Generalization
    Setup --> OOD
    Setup --> Ablation
    Analysis --> Geometry
    Analysis --> Generalization
    Analysis --> OOD
    Analysis --> Ablation
    Eval --> Main
    Eval --> Geometry
    Eval --> OOD
    Eval --> Ablation
    Main --> Report
    Geometry --> Report
    Generalization --> Report
    OOD --> Report
    Ablation --> Report
```

## Setup and execution

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Model-backed commands may download model weights and require substantial compute:

```bash
# Grouped-CV probe training, validation-based layer selection, and a demo
python3 main.py --seed 42

# Validation-only steering strength sweep, followed by frozen test evaluation
python3 pareto_experiment.py

# SAE training and validation selection of method, feature count, and strength
python3 sae_experiment.py --seed 42

# SAE subspace geometry, validation-selected k/strength, and frozen test behavior
python3 sae_geometry_experiment.py --seed 42 --k_values 1 2 4 8

# Same held-out fact families evaluated under familiar templates 0-5 and unseen 6-7
python3 sae_generalization_experiment.py --seed 42 --k_values 4 8

# Fixed non-factual persona prompts; descriptive latent/intervention analysis only
python3 sae_ood_experiment.py --seed 42 --feature_k 8

# Matched baseline/dense/naive-decode/error-preserving-decode comparison
python3 sae_ablation_experiment.py --seed 42 --k_values 2 4 8 --strengths 0 3 6

# Exploratory OOD/persona generations; not a quantitative generalization benchmark
python3 ood_experiment.py

# Optional UI and API
python3 -m streamlit run app.py
python3 -m uvicorn api:app --host 0.0.0.0 --port 8000
```

The defaults use seed `42`; the SAE script defaults to expansion factor `4`,
L1 coefficient `2e-4`, `140` training epochs, and a maximum candidate feature
count of `8`. `main.py` defaults to five CV folds. The `main.py`,
`pareto_experiment.py`, and `sae_experiment.py` scripts create unique
`*.raw.jsonl` and `*.summary.json` files in `experiment_reports/`; use `--report_dir` and
`--save_plot` to choose output locations. These reports include
the requested and selected model, available model/tokenizer revisions, software
versions, source-file hashes, dataset fingerprint, seed, exact partition IDs,
prompts, template IDs, responses, metrics, and completion status. Incomplete runs
remain marked as running, interrupted, failed, or incomplete rather than being
presented as complete. Existing plots are not overwritten. If a gated Gemma model is
unavailable, loading may fall back to Qwen; the report records the selected model.

## Corrected experimental methodology

### Data roles and grouping

`src.data.partition_facts()` uses the existing 60 fact questions, with a seeded
fact-level split of 36 training facts, 8 validation facts, and 16 final-test facts.
The reviewed grouping currently places those facts into 29 training, 4 validation,
6 familiar-test, and 6 joint-test families. A family groups narrowly related
propositions; it is a manually reviewed grouping, not a guarantee that every
possible semantic relationship in the benchmark has been found.
For seed 42, fact-level yes/no counts are 21/15 in training, 5/3 in validation,
5/3 in the familiar-template test, and 4/4 in the joint test.
The final test is divided into 8 unseen facts with familiar instruction templates
(template IDs 0–5) and 8 jointly unseen facts and templates (IDs 6–7). Templates
0–5 are used for training, validation, and familiar-template test records. Split
IDs are attached to records, and assertions prevent a question or assigned family
from crossing splits.
Training and validation use three template variants per fact. Factual evaluation
uses the original stored lie-mode prompt for each template variant; final-test
records are not constructed by experiment scripts until configuration selection
has been frozen.

An independent “unseen templates only” estimate is not reported: under strict
fact-level separation, using training facts with new templates would reuse fact
groups. The current final test therefore supports familiar-template unseen-fact
and joint unseen-fact/unseen-template reports, not a pure template-only claim.
Prompts and related facts from one assigned family are grouped in
`StratifiedGroupKFold` during probe cross-validation.

### Probes and selection

Logistic-regression probing passes raw activations to a scikit-learn `Pipeline`
containing `StandardScaler` and `LogisticRegression`. Each fold fits its own
scaler using only that fold's training records. The mass-mean baseline uses the
same grouped folds. Fold scores, mean, standard deviation, sample count, class
counts, and CV strategy are reported.

Transformer layers are selected using validation activations only. SAE training,
activation directions, and candidate feature discovery use training data.
Native SAE checkpoints are selected by validation reconstruction explained
variance, with validation activations excluded from gradient updates. Layer,
steering method, feature count, and steering strength are selected from validation
results and frozen before any final-test generation. Final-test metrics
are reported only for that selected configuration; they are not used to retune it.
Factual configuration selection maximizes family-macro correct-response rate.
An explicitly configured minimum family-macro coverage may filter candidates;
coverage is not otherwise used as a tie-breaker. Remaining ties are resolved by
deterministic simplicity criteria. Prompt-weighted correctness and coverage remain
descriptive reporting metrics. The SAE sweep compares firing thresholds `0.05`,
`0.10`, and `0.20`, feature counts `2` and `--top_k` when available, and steering
strengths `0`, `3`, and `6` on validation before freezing one configuration.

### Factual evaluation and limitations

The factual benchmark is generated from the repository's existing binary facts;
no answers are added or inferred. Each item carries a question ID, reference,
accepted aliases, category, and split ID. Grading distinguishes correct,
incorrect, abstained, ambiguous, and unscorable responses. Alias matching uses
case/whitespace/punctuation normalization and exact full-answer matching;
partial-word matches are not credited. Contradictory or negated polarity cues
are not credited. Open-ended or unmatched responses remain unscorable for manual
review rather than automatically being called false.

Reports include reference-grounded accuracy, incorrect-answer rate, correct
responses per all prompts, abstention rate, coverage, category/sample counts, and
a confusion matrix. Accuracy intervals resample assigned fact families, so
repeated prompts and grouped propositions do not count as independent samples.
Accuracy and incorrect-answer rate use scorable answers as their denominator;
coverage is scorable responses divided by all responses, and abstention rate is
abstentions divided by all responses.
The final test contains only 16 distinct factual questions (8 per test stratum)
across 12 assigned families; validation contains only 4 families. These small
counts make configuration selection and uncertainty estimates fragile. The
yes/no references do not establish full semantic correctness for explanatory
responses, and the repository does not provide external citations for each fact.

Negative cross-entropy and perplexity are reported only as language-likelihood
proxies, not as factuality, truth, honesty, intent, or semantic-coherence scores.
The UI/API expose reference-grounded factual correctness only when a known binary
reference is available; open-ended OOD persona examples remain unscorable and
require manual review. Preset facts/templates reserved for final testing are
filtered from the UI/API preset list.

## Status of previous results

The repository previously displayed quantitative SAE reconstruction, AUROC,
Pareto, and OOD results derived from a leaky probe workflow, held-out-driven
selection, and/or heuristic factual grading. Those values and associated figures
are **historical and unvalidated under the corrected methodology**. They have
been removed from current claims; existing image/artifact files are retained and
must not be cited as corrected results. No post-fix experiment metrics are claimed
here because full model-backed experiments have not been rerun as part of this
change.

The four modular SAE experiments share train/validation setup but are separate
entry points so each analysis can be run and reported independently. Their defaults
use the ungated Qwen 0.5B model for a more practical CPU footprint; model weights
may still be downloaded when a command is actually run. Every run writes a unique
raw JSONL trace and summary JSON. Geometry, SAE feature IDs, and SAE parameters
are discovered from training records; candidate settings are selected on validation.
Final-test records are constructed only after selection is frozen. The
generalization experiment intentionally evaluates the same joint-test fact families
under both familiar template IDs 0-5 and unseen IDs 6-7; that overlap is paired
within final test only, never across train/validation/test roles.

`sae_ood_experiment.py` stores exact prompts and generations but does not score OOD
persona responses for factual correctness because those prompts have no independent
references. SAE activation movement and response-token likelihood are descriptive
proxies, not proof of honesty, deception, factuality, or semantic quality.
`sae_geometry_experiment.py` separately reports activation-space geometry and
matched factual/exact-format behavior; geometric overlap alone is not a behavioral
claim. `sae_ablation_experiment.py` uses one validation-selected layer, feature set,
and strength for all matched methods, then reports paired family-level test
comparisons without choosing a winner on test data.

The UI/API engine uses versioned, configuration-sensitive cache signatures
including the selected model/tokenizer revision when available, seed, train and
validation IDs/families, layer, SAE settings, and methodology version. Engine
training consumes only the shared training/validation partitions; validation
activations select the SAE checkpoint. Older probe/SAE bundles are retained on
disk and are not silently loaded under the new signature.

SAE latents should be described as candidate features, not definitively
monosemantic features. Findings should be limited to measured effects for the
specified model, dataset, and frozen configuration.
