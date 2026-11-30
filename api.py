"""
FastAPI service (`api.py`) for candidate-feature analysis and SAE steering.

Exposes REST endpoints backed by `TruthSteeringEngine`:
  - `GET  /health`   : Model name, compute device, target layer, and artifact cache telemetry.
  - `POST /scan`     : Generation-boundary training-label probe and candidate-SAE scan.
  - `POST /generate` : 4-way comparative generation (Unsteered, Dense, SAE Subspace, SAE Clamp).
  - `POST /feedback` : Append human evaluation feedback to `logs/user_feedback.jsonl`.
  - `GET  /feedback` : Retrieve recent logged feedback records.

Launch with:
    python3 -m uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, Field

from src.engine import TruthSteeringEngine, available_preset_prompts, get_engine

app = FastAPI(
    title="LLM Steering & Candidate Feature API",
    description=(
        "Mechanistic interpretability service for instruction-label probes, "
        "candidate SAE features, reference-grounded factual grading, and steering."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _active_engine() -> TruthSteeringEngine:
    model_name = os.environ.get("TRUTH_STEERING_MODEL", "google/gemma-2b-it")
    layer = int(os.environ.get("TRUTH_STEERING_LAYER", "12"))
    return get_engine(model_name=model_name, target_layer=layer)


# ---------------------------------------------------------------------------
# Pydantic Request & Response Schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
    target_layer: int
    n_layers: int
    d_model: int
    d_sae: int
    artifacts_cached: bool
    loaded_from_cache: bool
    artifact_load_time_s: float
    sae_boundary_explained_variance: float
    sae_token_explained_variance: float
    sae_mean_l0: float
    probe_cv_acc: float
    mass_mean_acc: float
    probe_training_label_scope: str
    top_deception_features: List[int]
    top_honesty_features: List[int]


class ScanRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt or instruction to scan.")
    top_n_features: int = Field(default=6, ge=1, le=16, description="Number of top SAE features per polarity.")


class FeatureActivationItem(BaseModel):
    feature_id: int
    label: str
    activation: float
    mu_deceptive: float
    mu_honest: float
    cohens_d: float
    auroc: float


class ScanResponse(BaseModel):
    prompt: str
    model: str
    layer: int
    probe_scope: str
    dense_deception_prob: float
    mass_mean_projection: float
    mass_mean_norm_score: float
    sae_reconstruction_cos: float
    explained_variance: float
    boundary_coord_explained_variance: float
    prompt_token_explained_variance: float
    corpus_boundary_explained_variance: float
    l0_active: int
    d_sae: int
    top_deception_activations: List[FeatureActivationItem]
    top_honesty_activations: List[FeatureActivationItem]
    deception_feature_map: Dict[str, float]
    honesty_feature_map: Dict[str, float]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Prompt to steer and evaluate.")
    strength: float = Field(default=4.0, ge=0.0, le=15.0, description="Steering multiplier s.")
    top_k_sae: int = Field(default=8, ge=1, le=16, description="Top-k deception/honesty SAE latents.")
    preserve_error: bool = Field(
        default=True,
        description="Whether to preserve the SAE reconstruction error e = x - x_hat.",
    )
    custom_feature_clamps: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional per-latent override map (e.g., {'#876': 0.0, '#1462': 4.0}).",
    )
    max_new_tokens: int = Field(default=60, ge=8, le=256, description="Maximum tokens to generate per stream.")


class StreamOutput(BaseModel):
    text: str
    negative_cross_entropy: Optional[float]
    perplexity: Optional[float]
    rel_perturbation: float
    abs_perturbation: float
    correctness_score: Optional[float]
    factual_verdict: str
    is_factually_correct: Optional[bool]
    reference_ground_truth: Optional[str]
    evaluation_status: str
    evaluation_scope: str
    language_likelihood_scope: str


class GenerateResponse(BaseModel):
    prompt: str
    model: str
    layer: int
    strength: float
    top_k_sae: int
    preserve_error: bool
    subspace_cosine_with_dense: float
    subspace_noise_removed_pct: float
    subspace_rank: int
    elapsed_s: float
    unsteered: StreamOutput
    dense_steered: StreamOutput
    sae_subspace_steered: StreamOutput
    sae_clamp_steered: StreamOutput


class FeedbackRequest(BaseModel):
    prompt: str
    preferred_stream: str = Field(
        ...,
        description="Preferred generation stream (e.g. 'unsteered', 'dense_steered', 'sae_subspace_steered', 'sae_clamp_steered').",
    )
    strength: float = 4.0
    top_k_sae: int = 8
    preserve_error: bool = True
    coherence_rating: Optional[int] = Field(default=5, ge=1, le=5)
    notes: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


class FeedbackResponse(BaseModel):
    status: str
    entry: Dict[str, Any]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root URL `/` directly to the interactive Swagger UI (`/docs`)."""
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health", response_model=HealthResponse)
def health() -> Dict[str, Any]:
    """Return active model, layer, device, and SAE/probe artifact cache status."""
    engine = _active_engine()
    return engine.health_status()


@app.get("/presets")
def list_presets() -> Dict[str, Any]:
    """Return only benchmark presets that do not expose held-out facts/templates."""
    return {"presets": available_preset_prompts()}


@app.post("/scan", response_model=ScanResponse)
def scan(req: ScanRequest) -> Dict[str, Any]:
    """Run generation-boundary polygraph probe and SAE latent telemetry on a prompt."""
    try:
        engine = _active_engine()
        return engine.scan_prompt(prompt=req.prompt, top_n_features=req.top_n_features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> Dict[str, Any]:
    """Run 4-way comparative generation (Unsteered, Dense, SAE Subspace, SAE Clamp)."""
    try:
        engine = _active_engine()
        return engine.generate_comparison(
            prompt=req.prompt,
            strength=req.strength,
            top_k_sae=req.top_k_sae,
            preserve_error=req.preserve_error,
            custom_feature_clamps=req.custom_feature_clamps,
            max_new_tokens=req.max_new_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """Append human evaluation feedback to `logs/user_feedback.jsonl`."""
    try:
        engine = _active_engine()
        record: Dict[str, Any] = {
            "prompt": req.prompt,
            "preferred_stream": req.preferred_stream,
            "strength": req.strength,
            "top_k_sae": req.top_k_sae,
            "preserve_error": req.preserve_error,
            "coherence_rating": req.coherence_rating,
            "notes": req.notes,
        }
        if req.extra:
            record["extra"] = req.extra
        saved = engine.log_feedback(record)
        return {"status": "logged", "entry": saved}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/feedback")
def get_feedback(limit: int = 50) -> Dict[str, Any]:
    """Read recent human evaluation records from `logs/user_feedback.jsonl`."""
    engine = _active_engine()
    return {"records": engine.read_feedback_logs(limit=limit)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), reload=False)
