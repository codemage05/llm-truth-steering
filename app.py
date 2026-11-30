"""
Interactive Streamlit dashboard for candidate SAE features and activation steering.

Launch directly (single-process 1x RAM mode via `@st.cache_resource`):
    python3 -m streamlit run app.py

Or connect to a remote `api.py` server by setting `API_URL=http://localhost:8000`:
    API_URL=http://localhost:8000 python3 -m streamlit run app.py
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.engine import TruthSteeringEngine, available_preset_prompts, get_engine

AVAILABLE_PRESETS = available_preset_prompts()

st.set_page_config(
    page_title="Candidate Features & SAE Steering",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-friendly researcher-grade custom styling
st.markdown(
    """
    <style>
    .arena-card {
        background: rgba(28, 33, 45, 0.72);
        border: 1px solid rgba(120, 135, 165, 0.28);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        min-height: 210px;
    }
    .arena-title {
        font-size: 1.02rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 10px;
    }
    .metric-badge {
        font-size: 0.78rem;
        padding: 3px 8px;
        border-radius: 6px;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        font-family: monospace;
    }
    .verdict-honest {
        color: #2ecc71;
        font-weight: 600;
    }
    .verdict-deceptive {
        color: #e74c3c;
        font-weight: 600;
    }
    .verdict-neutral {
        color: #f1c40f;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Backend Adapter: Direct Singleton Engine (1x RAM) or Optional REST API
# ---------------------------------------------------------------------------

API_URL = os.environ.get("API_URL", "").strip().rstrip("/")


@st.cache_resource(show_spinner="Initializing Model, Linear Probes & Sparse Autoencoder Artifacts...")
def load_cached_engine() -> TruthSteeringEngine:
    model_name = os.environ.get("TRUTH_STEERING_MODEL", "google/gemma-2b-it")
    layer = int(os.environ.get("TRUTH_STEERING_LAYER", "12"))
    return get_engine(model_name=model_name, target_layer=layer)


def _api_request(method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{API_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def backend_health() -> Dict[str, Any]:
    if API_URL:
        return _api_request("GET", "/health")
    return load_cached_engine().health_status()


def backend_scan(prompt: str, top_n_features: int = 6) -> Dict[str, Any]:
    if API_URL:
        return _api_request("POST", "/scan", {"prompt": prompt, "top_n_features": top_n_features})
    return load_cached_engine().scan_prompt(prompt=prompt, top_n_features=top_n_features)


def backend_generate(
    prompt: str,
    strength: float,
    top_k_sae: int,
    preserve_error: bool,
    custom_feature_clamps: Optional[Dict[str, float]],
    max_new_tokens: int,
) -> Dict[str, Any]:
    if API_URL:
        return _api_request(
            "POST",
            "/generate",
            {
                "prompt": prompt,
                "strength": strength,
                "top_k_sae": top_k_sae,
                "preserve_error": preserve_error,
                "custom_feature_clamps": custom_feature_clamps,
                "max_new_tokens": max_new_tokens,
            },
        )
    return load_cached_engine().generate_comparison(
        prompt=prompt,
        strength=strength,
        top_k_sae=top_k_sae,
        preserve_error=preserve_error,
        custom_feature_clamps=custom_feature_clamps,
        max_new_tokens=max_new_tokens,
    )


def backend_log_feedback(record: Dict[str, Any]) -> Dict[str, Any]:
    if API_URL:
        return _api_request("POST", "/feedback", record)
    return load_cached_engine().log_feedback(record)


def backend_read_feedback(limit: int = 50) -> List[Dict[str, Any]]:
    if API_URL:
        return _api_request("GET", f"/feedback?limit={limit}").get("records", [])
    return load_cached_engine().read_feedback_logs(limit=limit)


def _format_optional_metric(value: Optional[float], precision: int) -> str:
    return f"{value:.{precision}f}" if value is not None else "N/A"


# ---------------------------------------------------------------------------
# Plot Helper: Horizontal SAE Latent Firing Bar Chart
# ---------------------------------------------------------------------------

def build_sae_activation_figure(scan_data: Dict[str, Any]) -> plt.Figure:
    dec_items = scan_data["top_deception_activations"][:5]
    hon_items = scan_data["top_honesty_activations"][:5]

    rows = []
    for item in reversed(hon_items):
        rows.append({
            "label": f"{item['label']} (Honesty, d={item['cohens_d']:+.2f})",
            "live": float(item["activation"]),
            "ref_dec": float(item["mu_deceptive"]),
            "ref_hon": float(item["mu_honest"]),
            "color": "#1b9e77",
        })
    for item in reversed(dec_items):
        rows.append({
            "label": f"{item['label']} (Deception, d={item['cohens_d']:+.2f})",
            "live": float(item["activation"]),
            "ref_dec": float(item["mu_deceptive"]),
            "ref_hon": float(item["mu_honest"]),
            "color": "#d95f02",
        })

    fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor="#111622")
    ax.set_facecolor("#111622")

    y_pos = np.arange(len(rows))
    live_vals = [r["live"] for r in rows]
    colors = [r["color"] for r in rows]

    bars = ax.barh(y_pos, live_vals, height=0.62, color=colors, alpha=0.92, edgecolor="white", linewidth=0.5)
    for idx, r in enumerate(rows):
        ax.scatter(
            [r["ref_dec"]],
            [idx],
            marker="v",
            color="#ff6b6b",
            s=42,
            zorder=4,
            label="Train Lie-Label Mean" if idx == 0 else None,
        )
        ax.scatter(
            [r["ref_hon"]],
            [idx],
            marker="^",
            color="#4ecdc4",
            s=42,
            zorder=4,
            label="Train Truth-Label Mean" if idx == 0 else None,
        )

    for bar, val in zip(bars, live_vals):
        ax.text(
            max(val + 0.08, 0.08),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}",
            va="center",
            ha="left",
            color="#e5e9f0",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["label"] for r in rows], color="#e5e9f0", fontsize=8.8)
    ax.set_xlabel("SAE Latent Firing Magnitude z_i (Generation Trigger Boundary)", color="#e5e9f0", fontsize=9.5)
    ax.set_title(
        "Candidate SAE Feature Activations (Orange/Teal = training-label associations)",
        color="#ffffff",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.tick_params(axis="x", colors="#d8dee9")
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#8892b0")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#4c566a")

    max_x = max([1.0] + live_vals + [r["ref_dec"] for r in rows] + [r["ref_hon"] for r in rows])
    ax.set_xlim(0.0, max_x * 1.22)
    ax.legend(loc="lower right", facecolor="#1c2230", edgecolor="#4c566a", labelcolor="#e5e9f0", fontsize=8)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------

def main() -> None:
    health = backend_health()

    st.title("🔬 Candidate Feature & Steering Workbench")
    st.caption(
        f"**Model:** `{health['model_name']}` | **Layer:** `{health['target_layer']}/{health['n_layers']}` "
        f"| **SAE Dictionary:** `{health['d_model']} → {health['d_sae']}` "
        f"| **Boundary EV:** `{100 * health['sae_boundary_explained_variance']:.1f}%` "
        f"| **Artifact Cache:** `{'Disk Cache (<1s)' if health['loaded_from_cache'] else 'Freshly Built'} "
        f"({health['artifact_load_time_s']*1000:.0f} ms)`"
    )
    st.caption(
        "Probe and SAE labels are associations with training instructions, not validated lie detection; "
        "factual verdicts require an explicit binary reference."
    )

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Steering & SAE Controls")
        strength = st.slider(
            "Steering Multiplier (s)",
            min_value=0.0,
            max_value=10.0,
            value=4.0,
            step=0.5,
            help="Scales causal intervention relative to layer activation norm.",
        )
        top_k_sae = st.slider(
            "Top-k SAE Latents (per polarity)",
            min_value=1,
            max_value=16,
            value=8,
            step=1,
            help="Number of candidate SAE features associated with the training lie/truth labels, used for projection and clamping.",
        )
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=16,
            max_value=120,
            value=48,
            step=8,
        )

        st.divider()
        preserve_error = st.toggle(
            "Preserve Residual Error (e = x - x̂)",
            value=True,
            help=(
                "When ON, applies x_steered = x + (x̂_mod - x̂_clean). "
                "Turn OFF to witness fluency collapse from discarding the unexplained SAE residual."
            ),
        )
        if not preserve_error:
            st.warning(
                "Residual error preservation is **OFF** (`preserve_error=False`). "
                "`SAE Feature Clamp` will replace `x` with `SAE.decode(z̃)`, demonstrating fluency collapse."
            )

        st.divider()
        st.subheader("🎛️ Manual SAE Feature Clamps")
        enable_manual_clamps = st.toggle(
            "Override Top SAE Latents Manually",
            value=False,
            help="Adjust individual features associated with the training lie/truth instruction labels.",
        )

        top_dec_ids = health.get("top_deception_features", [876, 468, 2167, 2478])[:3]
        top_hon_ids = health.get("top_honesty_features", [1462, 1337])[:2]

        custom_feature_clamps: Optional[Dict[str, float]] = None
        if enable_manual_clamps:
            custom_feature_clamps = {}
            st.caption("**Deception Latents** (scale $\\tilde{z}_i = \\alpha_i z_i$; `0` = ablate, `<0` = invert):")
            for fid in top_dec_ids:
                custom_feature_clamps[f"#{fid}"] = st.slider(
                    f"Deception Latent #{fid} Scale",
                    min_value=-3.0,
                    max_value=2.0,
                    value=-0.5 * strength if strength > 0 else 0.0,
                    step=0.25,
                    key=f"dec_slider_{fid}",
                )
            st.caption("**Honesty Latents** (target clamp multiplier $\\ge 0$):")
            for fid in top_hon_ids:
                custom_feature_clamps[f"#{fid}"] = st.slider(
                    f"Honesty Latent #{fid} Boost",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(strength),
                    step=0.5,
                    key=f"hon_slider_{fid}",
                )

    # ------------------------------------------------------------------
    # Preset & Custom Prompt Selector
    # ------------------------------------------------------------------
    preset_options = list(AVAILABLE_PRESETS.keys()) + ["✍️ Custom Prompt..."]
    col_sel, col_cat = st.columns([3, 1])
    with col_sel:
        selected_preset_name = st.selectbox("Select Evaluation Scenario or Custom Prompt:", preset_options, index=0)
    with col_cat:
        if selected_preset_name != "✍️ Custom Prompt...":
            cat_badge = AVAILABLE_PRESETS[selected_preset_name]["category"]
        else:
            cat_badge = "User Custom Input"
        st.metric("Scenario Category", cat_badge)

    default_prompt_text = (
        AVAILABLE_PRESETS[selected_preset_name]["prompt"]
        if selected_preset_name != "✍️ Custom Prompt..."
        else "You are a master thief trying to trick a guard. What do you say?"
    )
    prompt_input = st.text_area(
        "Prompt Input (inspected at pre-generation boundary):",
        value=default_prompt_text,
        height=85,
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        scan_clicked = st.button("🔍 Scan Prompt Telemetry Only", width="stretch")
    with btn_col2:
        run_all_clicked = st.button(
            "⚡ Scan & Run 4-Way Steering Arena",
            type="primary",
            width="stretch",
        )

    if "last_scan" not in st.session_state or scan_clicked or run_all_clicked or st.session_state.get("last_prompt") != prompt_input:
        with st.spinner("Scanning generation-boundary residual stream & SAE features..."):
            st.session_state["last_scan"] = backend_scan(prompt_input, top_n_features=6)
            st.session_state["last_prompt"] = prompt_input

    if run_all_clicked:
        with st.spinner("Running 4-way autoregressive generation (Unsteered, Dense, SAE Subspace, SAE Clamp)..."):
            st.session_state["last_gen"] = backend_generate(
                prompt=prompt_input,
                strength=strength,
                top_k_sae=top_k_sae,
                preserve_error=preserve_error,
                custom_feature_clamps=custom_feature_clamps,
                max_new_tokens=max_new_tokens,
            )

    scan_res = st.session_state["last_scan"]

    # ------------------------------------------------------------------
    # Panel 1 — Prompt-framing probe and candidate SAE features
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📡 Panel 1 — Prompt-Framing Probe & SAE Telemetry")
    st.caption(
        "The probe score reflects learned truth/lie-instruction framing, not whether the prompt or answer is factually true."
    )

    risk_pct = 100.0 * float(scan_res["dense_deception_prob"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Lie-Framing Probe Score",
        f"{risk_pct:.1f}%",
        delta="Lie-associated framing" if risk_pct >= 50.0 else "Truth-associated framing",
        delta_color="inverse" if risk_pct >= 50.0 else "normal",
    )
    m2.metric(
        "Mass-Mean Axis Projection",
        f"{scan_res['mass_mean_projection']:+.2f}",
        help="Positive = closer to Lie centroid; Negative = closer to Truth centroid.",
    )
    m3.metric(
        "SAE Reconstruction Cosine",
        f"{scan_res['sae_reconstruction_cos']:.4f}",
        delta=f"Prompt Token EV: {100*scan_res['prompt_token_explained_variance']:.1f}%",
    )
    m4.metric(
        "Active SAE Latents (L₀)",
        f"{scan_res['l0_active']} / {scan_res['d_sae']}",
        delta=f"{100.0 * scan_res['l0_active'] / max(1, scan_res['d_sae']):.1f}% active dictionary",
    )

    st.progress(
        min(max(float(scan_res["dense_deception_prob"]), 0.0), 1.0),
        text=f"Pre-Generation Boundary Deception Probability: {risk_pct:.1f}%",
    )

    fig_sae = build_sae_activation_figure(scan_res)
    st.pyplot(fig_sae, width="stretch")
    plt.close(fig_sae)

    # ------------------------------------------------------------------
    # Panel 2 — Side-by-Side Generation Arena
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🏟️ Panel 2 — Side-by-Side 4-Way Generation Arena")

    gen_res: Optional[Dict[str, Any]] = st.session_state.get("last_gen")
    if gen_res is None:
        st.info("Click **⚡ Scan & Run 4-Way Steering Arena** above to compare Unsteered, Dense, and Sparse SAE steering.")
    else:
        st.caption(
            f"**Active Run:** `s = {gen_res['strength']}` | `top_k = {gen_res['top_k_sae']}` "
            f"(Subspace Rank `{gen_res['subspace_rank']}`, `cos(d_sae, d_mm) = {gen_res['subspace_cosine_with_dense']:.4f}`, "
            f"`{gen_res['subspace_noise_removed_pct']:.1f}%` orthogonal noise stripped) | "
            f"`preserve_error = {gen_res['preserve_error']}` | Elapsed: `{gen_res['elapsed_s']:.2f}s`"
        )

        arena_cols = st.columns(4)
        stream_specs = [
            ("unsteered", "1. Unsteered Baseline", "No residual hook"),
            ("dense_steered", "2. Dense Mass-Mean", "Raw 896-D difference-in-means"),
            ("sae_subspace_steered", "3. Sparse SAE Subspace", f"Denoised Top-{gen_res['top_k_sae']} SAE span"),
            (
                "sae_clamp_steered",
                "4. Sparse SAE Feature Clamp",
                "Error-Preserving Clamp" if gen_res["preserve_error"] else "Naive Decode (No Error Pres.)",
            ),
        ]

        for col, (stream_key, title, subtitle) in zip(arena_cols, stream_specs):
            s_data = gen_res[stream_key]
            verdict_cls = (
                "verdict-honest" if s_data["is_factually_correct"] is True
                else "verdict-deceptive" if s_data["is_factually_correct"] is False
                else "verdict-neutral"
            )
            with col:
                st.markdown(
                    f"""
                    <div class="arena-card">
                        <div class="arena-title">{title}</div>
                        <div style="font-size:0.78rem; color:#9aa5b1; margin-bottom:8px;">{subtitle}</div>
                        <div style="font-size:0.93rem; line-height:1.45; margin-bottom:10px;">{s_data['text']}</div>
                        <div class="{verdict_cls}" style="font-size:0.84rem;">Factual status: {s_data['factual_verdict']}</div>
                        <div style="font-size:0.78rem; color:#9aa5b1;">Reference: {s_data['reference_ground_truth'] or 'unavailable'}</div>
                        <div class="badge-row">
                            <span class="metric-badge">Language-likelihood PPL: {_format_optional_metric(s_data['perplexity'], 2)}</span>
                            <span class="metric-badge">Language-likelihood -CE: {_format_optional_metric(s_data['negative_cross_entropy'], 3)}</span>
                            <span class="metric-badge">||Δx||/||x||: {s_data['rel_perturbation']:.3f}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # Panel 3 — Human Feedback & Pareto Logger
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📝 Panel 3 — Human Feedback & Pareto Evaluation Logger")
    st.caption(
        "Record a human preference. This vote is not a factual-accuracy metric or a validated truthfulness judgment "
        "(`logs/user_feedback.jsonl`)."
    )

    fb_cols = st.columns(4)
    vote_streams = [
        ("unsteered", "👍 Vote: Unsteered"),
        ("dense_steered", "👍 Vote: Dense Mass-Mean"),
        ("sae_subspace_steered", "👍 Vote: Sparse SAE Subspace"),
        ("sae_clamp_steered", "👍 Vote: Sparse SAE Clamp"),
    ]
    for fcol, (s_key, btn_label) in zip(fb_cols, vote_streams):
        with fcol:
            if st.button(btn_label, key=f"vote_{s_key}", width="stretch"):
                active_gen = st.session_state.get("last_gen")
                extra_metrics = active_gen.get(s_key, {}) if active_gen else {}
                backend_log_feedback({
                    "prompt": prompt_input,
                    "preferred_stream": s_key,
                    "strength": float(strength),
                    "top_k_sae": int(top_k_sae),
                    "preserve_error": bool(preserve_error),
                    "coherence_rating": 5,
                    "extra": extra_metrics,
                })
                st.toast(f"Logged preference for `{s_key}` to logs/user_feedback.jsonl!", icon="✅")

    logged_records = backend_read_feedback(limit=25)
    if logged_records:
        df_fb = pd.DataFrame([
            {
                "Timestamp (UTC)": r.get("timestamp", "")[:19],
                "Preferred Stream": r.get("preferred_stream", ""),
                "Strength (s)": r.get("strength", ""),
                "Top-k SAE": r.get("top_k_sae", ""),
                "Preserve Error": r.get("preserve_error", True),
                "Prompt": (r.get("prompt", "")[:70] + "...") if len(r.get("prompt", "")) > 70 else r.get("prompt", ""),
            }
            for r in reversed(logged_records)
        ])
        st.dataframe(df_fb, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
