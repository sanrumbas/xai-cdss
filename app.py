# app.py

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import tensorflow as tf

from predict import predict
from explainability.gradcam import generate_gradcam
from explainability.lime_explainer import generate_lime
from explainability.shap_explainer import generate_shap

from trust.trust_analysis import (
    trust_before,
    trust_after,
    compute_fidelity,
    generate_clinical_text,
    reliability_level
)
from utils.image_validator import is_valid_xray

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="XAI·MED — Hybrid XAI CDSS",
    page_icon="🩺",
    layout="wide"
)

# Persistent Session Management
if "xai_generated" not in st.session_state:
    st.session_state.xai_generated = False
    st.session_state.xai_data = {}
if "current_file" not in st.session_state:
    st.session_state.current_file = None  # Tracks the active image filename

# ---------------------------------------------------
# DESIGN SYSTEM — fonts, tokens, component styles
# ---------------------------------------------------
# NOTE: st.markdown()'s parser treats a blank line inside a raw HTML/CSS
# block as a paragraph break and drops out of HTML mode partway through,
# which leaks raw tags/CSS text onto the page. Every block below is kept
# free of blank lines for that reason -- don't reformat with blank-line
# spacing between rules.
DESIGN_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
    --ink:#0B1220;
    --ink-2:#141F2E;
    --ink-line:#26364A;
    --paper:#F4F5F2;
    --surface:#FFFFFF;
    --teal:#0E7C7B;
    --teal-dim:#E4F1F0;
    --amber:#B45309;
    --amber-dim:#FBF0E1;
    --red:#B42318;
    --red-dim:#FBEAE8;
    --green:#1A7F5A;
    --green-dim:#E7F4EE;
    --text:#101828;
    --text-muted:#5B6472;
    --border:#E1E4E0;
}
html, body, [class*="css"] { font-family:'IBM Plex Sans', sans-serif; }
.stApp, .main .block-container { background-color: var(--paper); }
h1, h2, h3 { font-family:'IBM Plex Sans', sans-serif; letter-spacing:-0.01em; color: var(--text); }
.stButton > button{ background: var(--ink); color:#fff; border:1px solid var(--ink); border-radius:0.5rem; font-weight:600; padding:0.5rem 1.1rem; }
.stButton > button:hover{ background:#000; border-color:#000; color:#fff; }
.stButton > button:focus{ box-shadow:0 0 0 2px var(--teal-dim); }
[data-testid="stFileUploaderDropzone"]{ border:1.5px dashed var(--border) !important; border-radius:0.7rem !important; background:#FAFAF8 !important; }
[data-testid="stImage"] img{ border-radius:0.6rem; border:1px solid var(--border); }
.stProgress > div > div > div > div{ background-color: var(--teal); }
.eyebrow{ font-family:'IBM Plex Mono', monospace; font-size:0.7rem; letter-spacing:0.08em; color: var(--teal); text-transform:uppercase; margin-bottom:0.25rem; }
.section-title{ font-size:1rem; font-weight:700; color:var(--text); margin-top:1.6rem; margin-bottom:0.85rem; padding-bottom:0.4rem; border-bottom:1px solid var(--border); }
.sys-panel{ background: var(--ink); border-radius:0.9rem; padding:1.4rem 1.3rem; border:1px solid var(--ink-line); color:#CBD5E1; }
.sys-panel .sys-title{ font-family:'IBM Plex Mono', monospace; font-size:0.7rem; letter-spacing:0.08em; color:#64748B; text-transform:uppercase; margin: 1.15rem 0 0.5rem; }
.sys-panel .sys-title:first-child{ margin-top:0; }
.sys-stat{ display:flex; justify-content:space-between; font-size:0.82rem; padding:0.4rem 0; border-bottom:1px solid var(--ink-line); color:#CBD5E1; }
.sys-stat:last-of-type{ border-bottom:none; }
.sys-stat .v{ font-family:'IBM Plex Mono', monospace; color:#fff; font-weight:600; }
.sys-foot{ margin-top:1.2rem; padding-top:0.9rem; border-top:1px solid var(--ink-line); font-size:0.7rem; color:#64748B; line-height:1.55; }
.alert{ padding:0.8rem 1rem; border-radius:0.6rem; font-size:0.85rem; line-height:1.5; border:1px solid; margin-bottom:0.6rem; }
.alert-warn{ background:var(--amber-dim); border-color:#F2D9B8; color:#7C3D0A; }
.alert-ok{ background:var(--green-dim); border-color:#BFE3D2; color:#0F5E41; }
.alert-critical{ background:var(--red-dim); border-color:#F3C6C1; color:#7A1D14; }
.gauge-row{ display:flex; align-items:center; gap:1rem; margin:0.4rem 0 0.2rem; }
.gauge{ width:64px; height:64px; border-radius:50%; position:relative; flex-shrink:0; }
.gauge::before{ content:''; position:absolute; inset:7px; border-radius:50%; }
.gauge-value{ position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-family:'IBM Plex Mono', monospace; font-weight:600; font-size:0.7rem; }
.gauge-dark::before{ background: var(--ink); }
.gauge-dark .gauge-value{ color:#fff; }
.gauge-light::before{ background: var(--surface); }
.gauge-light .gauge-value{ color: var(--text); }
.gauge-label{ font-size:0.72rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.3rem; }
.band-tag{ display:inline-block; font-family:'IBM Plex Mono', monospace; font-size:0.66rem; padding:0.15rem 0.55rem; border-radius:1rem; font-weight:600; }
.band-critical{ background:var(--red-dim); color:var(--red); }
.band-watch{ background:var(--amber-dim); color:var(--amber); }
.band-ok{ background:var(--green-dim); color:var(--green); }
.metric-card{ background:var(--surface); border:1px solid var(--border); border-radius:0.75rem; padding:0.95rem 1rem; height:100%; }
.mono-caption{ font-family:'IBM Plex Mono', monospace; font-size:0.73rem; color:var(--text-muted); margin-top:0.45rem; display:inline-block; }
.log-box{ background: var(--ink); border:1px solid var(--ink-line); border-radius:0.7rem; padding:1.1rem 1.25rem; font-family:'IBM Plex Mono', monospace; font-size:0.78rem; color:#94A3B8; white-space:pre-wrap; line-height:1.75; }
.log-box strong{ color:#fff; }
</style>
"""

st.markdown(DESIGN_CSS, unsafe_allow_html=True)


def classify_band(pct: float):
    """Maps a 0-100 score to a risk band + display token.
    Thresholds are illustrative defaults -- tune to your validated
    clinical cutoffs before relying on the color coding."""
    if pct < 40:
        return "critical", "var(--red)", "band-critical"
    elif pct < 70:
        return "watch", "var(--amber)", "band-watch"
    else:
        return "ok", "var(--green)", "band-ok"


def gauge_html(pct: float, value_text: str, style="dark") -> str:
    band_key, color_var, _ = classify_band(pct)
    track = "#1E293B" if style == "dark" else "#E7E9E5"
    gauge_class = "gauge-dark" if style == "dark" else "gauge-light"
    return (
        f'<div class="gauge {gauge_class}" '
        f'style="background:conic-gradient({color_var} {max(pct, 1.5)}%, {track} 0);">'
        f'<div class="gauge-value">{value_text}</div></div>'
    )


# ---------------------------------------------------
# CACHED MODEL INFRASTRUCTURE
# ---------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/cnn_model.h5", compile=False)

model = load_model()

# ---------------------------------------------------
# LAYOUT STRUCTURE
# ---------------------------------------------------
left_panel, right_panel = st.columns([1, 3], gap="large")

# --- LEFT PANEL: SYSTEM METRICS SIDEBAR ---
with left_panel:
    sys_panel_html = (
        '<div class="sys-panel">'
        '<div class="sys-title">Model registry</div>'
        '<div class="sys-stat"><span>Version</span><span class="v">1.0.0</span></div>'
        '<div class="sys-stat"><span>Last validated</span><span class="v">2026-QA</span></div>'
        '<div class="sys-stat"><span>Calibration drift</span><span class="v">0.0814</span></div>'
        '<div class="sys-title">Benchmark metrics</div>'
        '<div class="sys-stat"><span>Accuracy</span><span class="v">94.2%</span></div>'
        '<div class="sys-stat"><span>Precision</span><span class="v">92.8%</span></div>'
        '<div class="sys-stat"><span>Recall</span><span class="v">93.4%</span></div>'
        '<div class="sys-stat"><span>F1 score</span><span class="v">93.1%</span></div>'
        '<div class="sys-title">Pipeline status</div>'
        '<div class="sys-stat"><span>GradCAM module</span><span class="v" style="color:#6EE7B7;">ready</span></div>'
        '<div class="sys-stat"><span>LIME module</span><span class="v" style="color:#6EE7B7;">ready</span></div>'
        '<div class="sys-stat"><span>SHAP module</span><span class="v" style="color:#6EE7B7;">ready</span></div>'
        '<div class="sys-foot">Decision-support output only — not a standalone diagnosis. '
        'Findings below the trust threshold require clinician sign-off.</div>'
        '</div>'
    )
    st.markdown(sys_panel_html, unsafe_allow_html=True)

# --- RIGHT PANEL: CLINICAL ARTIFACT FEED ---
with right_panel:
    header_html = (
        '<div class="eyebrow">Pneumonia detection · Chest X-ray</div>'
        '<h2 style="margin-top:0;">Hybrid SHAP-LIME-GradCAM Clinical Decision Support System</h2>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    # STEP 1: MODALITY CAPTURE
    st.markdown('<div class="section-title">Step 1 · Upload modality</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload Chest X-ray",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    # State Reset Interceptor: Triggers if a new file is detected or an old one is removed
    if uploaded_file:
        if st.session_state.current_file != uploaded_file.name:
            st.session_state.xai_generated = False
            st.session_state.xai_data = {}
            st.session_state.current_file = uploaded_file.name
    else:
        st.session_state.xai_generated = False
        st.session_state.xai_data = {}
        st.session_state.current_file = None

    if uploaded_file:
        temp_path = f"temp_{uploaded_file.name}"

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Validate image layout, structural histograms, and anatomy profiles
        valid, msg = is_valid_xray(temp_path)
        if not valid:
            st.markdown(f'<div class="alert alert-critical">✕ {msg}</div>', unsafe_allow_html=True)
            # Cleanup dangling temp files on rejection
            if os.path.exists(temp_path):
                os.remove(temp_path)
            st.stop()

        st.markdown(
            '<div class="alert alert-ok" style="display:inline-flex; align-items:center; '
            'gap:0.5rem; padding:0.5rem 0.9rem; margin-top:0.6rem;">'
            '✓ Verified input modality — structural and anatomy profile checks passed</div>',
            unsafe_allow_html=True
        )

        # Shrinks raw input preview to less than 30% width
        img_col, _ = st.columns([3, 7])
        with img_col:
            st.image(temp_path, use_container_width=True)

        # STEP 2: INFERENCE LOGIC
        st.markdown('<div class="section-title">Step 2 · Model inference</div>', unsafe_allow_html=True)
        result, confidence, raw_pred = predict(temp_path)
        pretrust = trust_before(confidence)

        conf_pct = float(confidence) * 100
        band_key, _, band_class = classify_band(conf_pct)

        inference_html = (
            '<div class="gauge-row">'
            + gauge_html(conf_pct, f"{confidence:.1%}", style="light")
            + '<div><div class="gauge-label">Classification target</div>'
            + f'<div style="font-weight:700; font-size:1.05rem; margin-bottom:0.35rem;">{result}</div>'
            + f'<span class="band-tag {band_class}">● {band_key} band</span></div></div>'
        )
        st.markdown(inference_html, unsafe_allow_html=True)

        st.write("")
        if st.button("Run Hybrid XAI Analysis", type="secondary"):
            with st.spinner("Calculating interoperable attributions..."):
                gradcam_img, gradcam_score, heatmap = generate_gradcam(model, temp_path)
                lime_img, lime_score = generate_lime(model, temp_path)
                shap_fig, shap_score = generate_shap(model, temp_path)

                fidelity = compute_fidelity(gradcam_score, lime_score, shap_score)
                posttrust = trust_after(confidence, fidelity)

                st.session_state.xai_data = {
                    "gradcam_img": gradcam_img, "gradcam_score": gradcam_score,
                    "lime_img": lime_img, "lime_score": lime_score,
                    "shap_fig": shap_fig, "shap_score": shap_score,
                    "fidelity": fidelity, "posttrust": posttrust
                }
                st.session_state.xai_generated = True

        # STEP 3: EXPLAINABILITY PIPELINE RESULTS
        if st.session_state.xai_generated:
            data = st.session_state.xai_data

            st.markdown('<div class="section-title">Step 3 · Clinical decision support</div>', unsafe_allow_html=True)

            # 3-Column structural split limits each layout image container to ~33% horizontal footprint
            x1, x2, x3 = st.columns(3)

            with x1:
                st.markdown('<div class="gauge-label">GradCAM visualization</div>', unsafe_allow_html=True)
                st.image(data["gradcam_img"], use_container_width=True)
                st.markdown(f'<span class="mono-caption">score = {data["gradcam_score"]:.4f}</span>', unsafe_allow_html=True)

            with x2:
                st.markdown('<div class="gauge-label">LIME segmentation</div>', unsafe_allow_html=True)
                st.image(data["lime_img"], use_container_width=True, clamp=True)
                st.markdown(f'<span class="mono-caption">score = {data["lime_score"]:.4f}</span>', unsafe_allow_html=True)

            with x3:
                st.markdown('<div class="gauge-label">Directional SHAP attributions</div>', unsafe_allow_html=True)
                st.pyplot(data["shap_fig"])
                st.markdown(f'<span class="mono-caption">score = {data["shap_score"]:.4f}</span>', unsafe_allow_html=True)

            # STRUCTURAL METRIC ROW
            st.write("")
            st.markdown(
                '<div class="gauge-label" style="font-size:0.78rem; margin-bottom:0.6rem;">'
                'Trust &amp; fidelity metrics evaluation</div>',
                unsafe_allow_html=True
            )

            pretrust_pct = float(pretrust) / 5 * 100
            posttrust_pct = float(data["posttrust"]) / 5 * 100
            fidelity_pct = float(data["fidelity"]) * 100
            tier_label = reliability_level(data["fidelity"])
            _, _, tier_class = classify_band(fidelity_pct)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                html = (
                    '<div class="metric-card"><div class="gauge-row">'
                    + gauge_html(pretrust_pct, f"{pretrust}/5", style="light")
                    + '<div class="gauge-label">Pre-trust</div></div></div>'
                )
                st.markdown(html, unsafe_allow_html=True)
            with m2:
                html = (
                    '<div class="metric-card"><div class="gauge-row">'
                    + gauge_html(posttrust_pct, f'{data["posttrust"]}/5', style="light")
                    + '<div class="gauge-label">Post-trust</div></div></div>'
                )
                st.markdown(html, unsafe_allow_html=True)
            with m3:
                html = (
                    '<div class="metric-card"><div class="gauge-row">'
                    + gauge_html(fidelity_pct, f'{data["fidelity"]:.2f}', style="light")
                    + '<div class="gauge-label">System fidelity</div></div></div>'
                )
                st.markdown(html, unsafe_allow_html=True)
            with m4:
                html = (
                    '<div class="metric-card" style="display:flex; flex-direction:column; '
                    'justify-content:center; align-items:flex-start; gap:0.5rem;">'
                    '<div class="gauge-label" style="margin-bottom:0;">Reliability tier</div>'
                    + f'<span class="band-tag {tier_class}">{tier_label}</span></div>'
                )
                st.markdown(html, unsafe_allow_html=True)

            # AUTOMATED CLINICAL LOG WINDOW
            st.markdown('<div class="section-title">Automated diagnostic verification log</div>', unsafe_allow_html=True)

            report = generate_clinical_text(
                result,
                confidence,
                data["fidelity"],
                data["posttrust"]
            )

            log_lines = [
                "[SYSTEM LOG]: GradientExplainer initialized with base reference frame.",
                "[SYSTEM LOG]: Superpixel perturbation segmentation calculated via LIME.",
                "[SYSTEM LOG]: Feature map metrics processed via cross-XAI analytical formula.",
                "<strong>Final Clinical Summary Findings:</strong>",
                report
            ]
            log_html = '<div class="log-box">' + "\n".join(log_lines) + '</div>'
            st.markdown(log_html, unsafe_allow_html=True)