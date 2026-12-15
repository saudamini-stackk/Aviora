
import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml_utils import (
    FLIGHT_TYPES,
    PRESETS,
    RATING_LABELS,
    SERVICE_RATINGS,
    TRAVEL_CLASSES,
    calculate_service_drivers,
    compute_split_class_counts,
    generate_recommendations,
    load_trained_model,
    predict_passenger_satisfaction,
    run_what_if_simulation,
)

# ---------------------------------------------------------------------------
# Streamlit Page Configuration, Relative Paths & Dashboard Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Aviora — Passenger Experience Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Resolve asset paths relative to app.py so deployment works on Windows, macOS, and Linux.
BASE_DIR = Path(__file__).resolve().parent
STYLE_PATH = BASE_DIR / "style.css"
MODEL_PATH = BASE_DIR / "stacking_model.pkl"
RESULTS_PATH = BASE_DIR / "model_results.json"
DATASET_PATH = BASE_DIR / "passenger_survey.csv"
WING_SVG_PATH = BASE_DIR / "aviation_wing.svg"

NAV_PAGES = [
    "Satisfaction Predictor",
    "Model Comparison",
    "Dataset Overview",
]

EXPLORER_DEFAULTS = {
    "filter_class": "All",
    "filter_flight": "All",
    "filter_satisfaction": "All",
    "filter_search": "",
    "sort_by": "Row Order",
    "sort_order": "Ascending",
}

# Aviation dark theme colours reused inside Plotly charts and dynamic KPI styling.
COLORS = {
    "obsidian": "#090E16",
    "steel": "#617B91",
    "steel_light": "#8FAEC8",
    "steel_deep": "#395570",
    "mist_silver": "#AEBFCB",
    "cloud_white": "#F4F6FA",
    "border": "rgba(174, 191, 203, 0.16)",
    "positive": "#34D399",
    "positive_soft": "rgba(52, 211, 153, 0.13)",
    "negative": "#F87171",
    "negative_soft": "rgba(248, 113, 113, 0.13)",
    "grid": "rgba(174, 191, 203, 0.10)",
}

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# ---------------------------------------------------------------------------
# Cached Streamlit Resource & Asset Loaders
# ---------------------------------------------------------------------------
# @st.cache_resource loads stacking_model.pkl once into server memory instead of
# reloading the model from disk on every slider change or button click.
@st.cache_resource
def get_model():
    """Cache and return the trained Stacking model loaded via ml_utils."""
    return load_trained_model(MODEL_PATH)


@st.cache_data
def load_results() -> dict[str, Any]:
    """Load saved Bagging vs Stacking metrics exported from ensemble_comparison.ipynb."""
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the synthetic airline passenger survey dataset from CSV."""
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def load_stylesheet() -> str:
    """Load external CSS styling (colours, glassmorphism, grid, and opening sequence)."""
    return STYLE_PATH.read_text(encoding="utf-8")


@st.cache_data
def load_wing_background_uri() -> str:
    """Encode aviation_wing.svg as a base64 data URI for reliable CSS background rendering."""
    if not WING_SVG_PATH.exists():
        return ""
    b64 = base64.b64encode(WING_SVG_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


@st.cache_data
def get_split_class_counts(df: pd.DataFrame, seed: int) -> dict[str, int]:
    """Cache the stratified 80:20 train-test class breakdown from ml_utils."""
    return compute_split_class_counts(df, seed)

# Session State Management & Page Navigation
def init_session_state() -> None:
    """Initialise persistent user state across tab switches and widget reruns."""
    defaults = {
        "intro_played": False,
        "active_page": "Satisfaction Predictor",
        "profile_store": dict(PRESETS["Average"]),
        "prediction_result": None,
        "sim_store": {"category": "Seat Comfort", "rating": 5},
        "explorer_store": dict(EXPLORER_DEFAULTS),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_widgets_from_store(mapping: dict[str, tuple[str, str]]) -> None:
    """Restore widget keys from backing stores after returning from another tab."""
    for widget_key, (store_name, field) in mapping.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = st.session_state[store_name][field]


def make_sync_callback(widget_key: str, store_name: str, field: str):
    """Create a callback that saves widget updates immediately to session state."""
    def _callback() -> None:
        st.session_state[store_name][field] = st.session_state[widget_key]
    return _callback


def set_active_page(page_name: str) -> None:
    """Switch the active dashboard tab while keeping predictions and filters."""
    st.session_state["active_page"] = page_name


def apply_preset(preset_name: str) -> None:
    """Fill the passenger form with example ratings from a demo preset."""
    preset_vals = PRESETS[preset_name]
    st.session_state["profile_store"] = dict(preset_vals)
    for field, val in preset_vals.items():
        st.session_state[f"_w_{field}"] = val


def reset_explorer_filters() -> None:
    """Reset Dataset Explorer filters and sorting back to default values."""
    st.session_state["explorer_store"] = dict(EXPLORER_DEFAULTS)
    for field, val in EXPLORER_DEFAULTS.items():
        st.session_state[f"_w_{field}"] = val


def detect_active_preset(profile: dict[str, Any]) -> str | None:
    """Return matching preset name when current inputs match a preset exactly."""
    for name, preset_vals in PRESETS.items():
        if all(profile[k] == v for k, v in preset_vals.items()):
            return name
    return None


# ---------------------------------------------------------------------------
# Stylesheet Injection, Header, Navigation & Shared UI Components
# ---------------------------------------------------------------------------
def inject_stylesheet(wing_uri: str) -> None:
    """Inject style.css along with the aviation wing background CSS variable."""
    bg_val = f'url("{wing_uri}")' if wing_uri else "none"
    css_text = load_stylesheet()
    st.markdown(
        f"<style>:root {{ --aviora-wing-bg: {bg_val}; }}\n{css_text}</style>",
        unsafe_allow_html=True,
    )


def render_header_and_nav(play_intro: bool) -> None:
    """Render the Aviora header, 3-tab navigation bar, and one-time opening overlay."""
    overlay_html = (
        '<div class="aviora-intro-overlay" aria-hidden="true">'
        '<div class="aviora-intro-wordmark">Aviora</div>'
        '<div class="aviora-intro-tagline">Every journey. Better understood.</div>'
        "</div>"
        if play_intro
        else ""
    )

    st.markdown(
        f"""
        {overlay_html}
        <div class="aviora-header">
            <div class="aviora-brand-left">
                <div class="aviora-logo-badge" aria-hidden="true">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                        <path d="M4 16L20 6L14 18L11 13.5L4 16Z" stroke="#AEBFCB" stroke-width="1.6" stroke-linejoin="round"/>
                        <path d="M11 13.5L20 6" stroke="#8FAEC8" stroke-width="1.3" stroke-linecap="round"/>
                    </svg>
                </div>
                <div>
                    <div class="aviora-wordmark">Aviora</div>
                    <div class="aviora-subrow">
                        <span class="aviora-subtitle">Passenger Experience Intelligence</span>
                        <span class="aviora-sep">·</span>
                        <span class="aviora-tagline">Every journey. Better understood.</span>
                    </div>
                </div>
            </div>
            <div class="aviora-case-pill">Case Study 170 · Stacking vs Bagging</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_cols = st.columns(3, gap="small")
    for idx, page_name in enumerate(NAV_PAGES):
        is_active = st.session_state["active_page"] == page_name
        nav_cols[idx].button(
            page_name,
            key=f"nav_tab_{idx}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=set_active_page,
            args=(page_name,),
        )


def render_kpi_row(cards: list[dict[str, str]], columns: int) -> None:
    """Render an equal-width, equal-height row of glassmorphic KPI cards."""
    grid_cls = "kpi-grid-3" if columns == 3 else "kpi-grid-4"
    parts = []
    for card in cards:
        val_color = card.get("color", COLORS["cloud_white"])
        note = card.get("note", "")
        note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
        parts.append(
            f'<div class="kpi-glass">'
            f'<div class="kpi-label">{html.escape(card["label"])}</div>'
            f'<div class="kpi-value" style="color:{val_color};">{html.escape(card["value"])}</div>'
            f"{note_html}</div>"
        )
    st.markdown(f'<div class="{grid_cls}">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_rating_slider(column, label: str, field_key: str) -> int:
    """Render a 1–5 Streamlit slider along with its text label pill."""
    with column:
        val = st.slider(
            label,
            1,
            5,
            step=1,
            key=f"_w_{field_key}",
            on_change=make_sync_callback(f"_w_{field_key}", "profile_store", field_key),
        )
        st.markdown(
            f'<div class="rating-caption"><span>Scale: 1–5</span>'
            f'<span class="rating-pill">{val}/5 · {RATING_LABELS[val]}</span></div>',
            unsafe_allow_html=True,
        )
    return val


def style_plotly_figure(fig: go.Figure, height: int, margin: dict[str, int] | None = None) -> go.Figure:
    """Apply transparent glass-ready styling, Manrope font, and hover formatting."""
    fig.update_layout(
        height=height,
        margin=margin or dict(l=16, r=20, t=24, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color=COLORS["cloud_white"]),
        hoverlabel=dict(
            bgcolor="#122336",
            bordercolor=COLORS["steel_light"],
            font=dict(family="Manrope, sans-serif", size=12, color=COLORS["cloud_white"]),
        ),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def build_probability_gauge(prob_pct: float | None, outcome_color: str) -> go.Figure:
    """Build a Plotly donut gauge displaying P(Satisfied=1) or awaiting state."""
    if prob_pct is None:
        fig = go.Figure(
            data=[
                go.Pie(
                    values=[100],
                    labels=["Awaiting Analysis"],
                    hole=0.73,
                    sort=False,
                    textinfo="none",
                    marker=dict(colors=["rgba(97, 123, 145, 0.20)"], line=dict(color=COLORS["border"], width=1.5)),
                    hovertemplate="Click <b>Analyse Satisfaction</b> to compute probability<extra></extra>",
                    showlegend=False,
                )
            ]
        )
        center_text = "<b>—</b><br><span style='font-size:11px;color:#AEBFCB;'>Awaiting</span>"
        font_size = 24
    else:
        sat_pct = max(0.0, min(100.0, prob_pct))
        fig = go.Figure(
            data=[
                go.Pie(
                    values=[sat_pct, 100.0 - sat_pct],
                    labels=["Satisfaction Probability", "Dissatisfaction Probability"],
                    hole=0.73,
                    sort=False,
                    direction="clockwise",
                    rotation=0,
                    textinfo="none",
                    marker=dict(colors=[outcome_color, "rgba(97, 123, 145, 0.18)"]),
                    hovertemplate="<b>%{label}</b>: %{value:.1f}%<extra></extra>",
                    showlegend=False,
                )
            ]
        )
        center_text = f"<b>{sat_pct:.1f}%</b><br><span style='font-size:10.5px;color:#AEBFCB;'>Satisfaction</span>"
        font_size = 22

    fig.add_annotation(text=center_text, x=0.5, y=0.5, showarrow=False, font=dict(size=font_size, color=COLORS["cloud_white"]))
    return style_plotly_figure(fig, height=195, margin=dict(l=6, r=6, t=6, b=6))


# ---------------------------------------------------------------------------
# Page 1: Satisfaction Predictor
# ---------------------------------------------------------------------------
def render_predictor_page(model, results: dict[str, Any], df: pd.DataFrame) -> None:
    """Render Passenger Profile inputs, Prediction Overview, Drivers table, and What-if Simulator."""
    sync_widgets_from_store(
        {
            "_w_travel_class": ("profile_store", "travel_class"),
            "_w_flight_type": ("profile_store", "flight_type"),
            "_w_seat_comfort": ("profile_store", "seat_comfort"),
            "_w_inflight_service": ("profile_store", "inflight_service"),
            "_w_checkin_experience": ("profile_store", "checkin_experience"),
            "_w_cleanliness": ("profile_store", "cleanliness"),
            "_w_sim_category": ("sim_store", "category"),
            "_w_sim_rating": ("sim_store", "rating"),
        }
    )

    stk_acc = results["models"]["stacking"]["test_accuracy"] * 100.0

    st.markdown(
        """
        <div class="page-heading">Satisfaction Predictor</div>
        <p class="page-subtitle">
            Predict passenger satisfaction with the trained Stacking model and explore service improvement opportunities.
        </p>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_row(
        [
            {"label": "Total Survey Responses", "value": f"{len(df):,}", "note": "Synthetic airline survey records", "color": COLORS["steel_light"]},
            {"label": "Stacking Test Accuracy", "value": f"{stk_acc:.1f}%", "note": f"Held-out split ({results['dataset']['test_rows']} passengers)", "color": COLORS["steel_light"]},
            {"label": "Service Indicators", "value": f"{len(SERVICE_RATINGS)}", "note": "1–5 ratings + Travel Class & Flight Type", "color": COLORS["steel_light"]},
        ],
        columns=3,
    )

    col_profile, col_overview = st.columns([1.0, 1.12], gap="medium")
    active_preset = detect_active_preset(st.session_state["profile_store"])

    with col_profile:
        with st.container(border=True, key="glass_profile"):
            preset_tag = f"Active preset: {active_preset}" if active_preset else "Custom passenger profile"
            st.markdown(
                f'<div class="section-title">Passenger Profile</div>'
                f'<p class="section-sub">{preset_tag} · Adjust journey details and 1–5 service ratings.</p>',
                unsafe_allow_html=True,
            )

            p_cols = st.columns(3, gap="small")
            for idx, preset_name in enumerate(PRESETS):
                p_cols[idx].button(
                    preset_name,
                    key=f"preset_btn_{idx}",
                    type="primary" if active_preset == preset_name else "secondary",
                    use_container_width=True,
                    on_click=apply_preset,
                    args=(preset_name,),
                )

            d1, d2 = st.columns(2, gap="small")
            with d1:
                st.selectbox("Travel Class", TRAVEL_CLASSES, key="_w_travel_class", on_change=make_sync_callback("_w_travel_class", "profile_store", "travel_class"))
            with d2:
                st.selectbox("Flight Type", FLIGHT_TYPES, key="_w_flight_type", on_change=make_sync_callback("_w_flight_type", "profile_store", "flight_type"))

            r1c1, r1c2 = st.columns(2, gap="small")
            render_rating_slider(r1c1, "Seat Comfort", "seat_comfort")
            render_rating_slider(r1c2, "Inflight Service", "inflight_service")

            r2c1, r2c2 = st.columns(2, gap="small")
            render_rating_slider(r2c1, "Check-in Experience", "checkin_experience")
            render_rating_slider(r2c2, "Cleanliness", "cleanliness")

            analyse_clicked = st.button("Analyse Satisfaction", type="primary", use_container_width=True)

    current_profile = dict(st.session_state["profile_store"])

    #Run ML prediction, service driver calculation, and recommendations via ml_utils.py
    if analyse_clicked:
        pred_class, prob_satisfied = predict_passenger_satisfaction(model, current_profile)
        drivers_df = calculate_service_drivers(model, current_profile, prob_satisfied)
        st.session_state["prediction_result"] = {
            "profile": current_profile,
            "pred_class": pred_class,
            "prob_satisfied": prob_satisfied,
            "drivers_df": drivers_df,
            "recommendations": generate_recommendations(drivers_df, pred_class),
        }

    result = st.session_state.get("prediction_result")

    with col_overview:
        with st.container(border=True, key="glass_overview"):
            st.markdown('<div class="section-title">Prediction Overview</div>', unsafe_allow_html=True)

            if result is None:
                st.markdown('<p class="section-sub">Model-estimated satisfaction summary</p>', unsafe_allow_html=True)
                st.plotly_chart(build_probability_gauge(None, COLORS["steel_light"]), width="stretch", config=PLOTLY_CONFIG, theme=None)
                st.markdown(
                    """
                    <div class="awaiting-body">
                        <div class="awaiting-title">Awaiting Analysis</div>
                        <div class="awaiting-sub">Click <strong>Analyse Satisfaction</strong> to evaluate this passenger profile.</div>
                    </div>
                    <div class="divider"></div>
                    <div class="awaiting-footer">
                        <span>Stacking Ensemble (DT + RF + KNN → LR)</span>
                        <span>Satisfied (1) vs Dissatisfied (0)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                analysed = result["profile"]
                is_outdated = analysed != current_profile
                prob_pct = result["prob_satisfied"] * 100.0
                is_satisfied = result["pred_class"] == 1
                outcome_label = "Satisfied" if is_satisfied else "Dissatisfied"
                outcome_color = COLORS["positive"] if is_satisfied else COLORS["negative"]
                outcome_soft = COLORS["positive_soft"] if is_satisfied else COLORS["negative_soft"]

                if is_outdated:
                    st.markdown(
                        f"""
                        <div class="outdated-banner">
                            <strong>Inputs Modified — Prediction Outdated:</strong> Showing the analysed baseline
                            (<code>{analysed['travel_class']}</code> · <code>{analysed['flight_type']}</code> ·
                            {analysed['seat_comfort']}/{analysed['inflight_service']}/{analysed['checkin_experience']}/{analysed['cleanliness']}).
                            Click <strong>Analyse Satisfaction</strong> to evaluate the updated profile.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<p class="section-sub">Analysed profile: {analysed["travel_class"]} · {analysed["flight_type"]} · '
                        f'Ratings {analysed["seat_comfort"]}/{analysed["inflight_service"]}/{analysed["checkin_experience"]}/{analysed["cleanliness"]}</p>',
                        unsafe_allow_html=True,
                    )

                g_col, info_col = st.columns([0.95, 1.10], gap="small", vertical_alignment="center")
                with g_col:
                    st.plotly_chart(build_probability_gauge(prob_pct, outcome_color), width="stretch", config=PLOTLY_CONFIG, theme=None)
                with info_col:
                    st.markdown(
                        f'<span class="status-badge" style="background:{outcome_soft}; color:{outcome_color}; border:1px solid {outcome_color};">'
                        f'Predicted: {outcome_label}</span>'
                        f'<div class="outcome-caption">Estimated by Stacking Classifier for this passenger journey.</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
                #  Case Study 170 requires native st.metric() for displaying predictions.
                m1, m2 = st.columns(2, gap="small")
                m1.metric("Predicted Outcome", outcome_label)
                m2.metric("Satisfaction Probability", f"{prob_pct:.1f}%")

    # Post-analysis sections: Drivers st.table, Recommendations, and What-if Simulator
    if result is not None:
        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True, key="glass_drivers"):
            st.markdown('<div class="section-title">Service Improvement Drivers</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-sub">Model-estimated probability shift (pp) when each rating is raised individually to 5 while holding other inputs fixed (not causal proof).</p>',
                unsafe_allow_html=True,
            )
            # Case Study 170 requires st.table() for displaying the main service drivers.
            st.table(result["drivers_df"])

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True, key="glass_recommendations"):
            st.markdown('<div class="section-title">Actionable Recommendations</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-sub">Ordered by model-estimated improvement gain. These statistical priorities do not replace airline operational or safety priorities.</p>',
                unsafe_allow_html=True,
            )
            for rec in result["recommendations"]:
                st.markdown(f"- {rec}")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        with st.container(border=True, key="glass_simulator"):
            st.markdown('<div class="section-title">Interactive What-if Simulator</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="section-sub">Test one rating adjustment against the analysed baseline '
                f'({result["profile"]["travel_class"]} · {result["profile"]["flight_type"]}) without altering it.</p>',
                unsafe_allow_html=True,
            )

            w_ctrl, w_vis = st.columns([0.90, 1.60], gap="medium", vertical_alignment="top")
            with w_ctrl:
                sim_cat = st.selectbox("Service Indicator", SERVICE_RATINGS, key="_w_sim_category", on_change=make_sync_callback("_w_sim_category", "sim_store", "category"))
                sim_val = st.slider("Simulated Rating", 1, 5, step=1, key="_w_sim_rating", on_change=make_sync_callback("_w_sim_rating", "sim_store", "rating"))
                st.markdown(
                    f'<div class="rating-caption"><span>Scale: 1–5</span>'
                    f'<span class="rating-pill">{sim_val}/5 · {RATING_LABELS[sim_val]}</span></div>',
                    unsafe_allow_html=True,
                )

            sim = run_what_if_simulation(model, result, sim_cat, sim_val)

            with w_vis:
                sm1, sm2, sm3, sm4 = st.columns([0.85, 0.85, 0.85, 1.35], gap="small")
                sm1.metric("Original Prob.", f"{sim['orig_pct']:.1f}%", sim["orig_label"], delta_color="off", delta_arrow="off")
                sm2.metric(
                    "Revised Prob.",
                    f"{sim['sim_pct']:.1f}%",
                    f"{sim['diff_pp']:+.2f} pp",
                    delta_color="off" if sim["is_zero_diff"] else "normal",
                    delta_arrow="off" if sim["is_zero_diff"] else "auto",
                )
                with sm3:
                    st.markdown(f'<div class="{sim["diff_marker"]}"></div>', unsafe_allow_html=True)
                    st.metric("Difference", f"{sim['diff_pp']:+.2f} pp", sim["diff_tag"], delta_color="off", delta_arrow="off")
                sm4.metric("Revised Outcome", sim["sim_label"], sim["outcome_note"], delta_color="off", delta_arrow="off")

                bar_vals = [sim["sim_pct"], sim["orig_pct"]]
                sim_fig = go.Figure(
                    data=[
                        go.Bar(
                            y=["Revised", "Original"],
                            x=bar_vals,
                            orientation="h",
                            width=0.48,
                            marker_color=[
                                COLORS["positive"] if sim["sim_pred_class"] == 1 else COLORS["negative"],
                                COLORS["steel_light"],
                            ],
                            text=[f"{sim['sim_pct']:.1f}% ({sim['sim_label']})", f"{sim['orig_pct']:.1f}% ({sim['orig_label']})"],
                            textposition=["inside" if v >= 42.0 else "outside" for v in bar_vals],
                            insidetextanchor="end",
                            textfont=dict(
                                color=["#090E16" if v >= 42.0 else COLORS["cloud_white"] for v in bar_vals],
                                size=11.5,
                                family="Manrope, sans-serif",
                            ),
                            cliponaxis=False,
                            hovertemplate="<b>%{y}</b>: %{x:.2f}% satisfaction probability<extra></extra>",
                        )
                    ]
                )
                sim_fig.update_xaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], showgrid=True, gridcolor=COLORS["grid"], ticksuffix="%", zeroline=False)
                sim_fig.update_yaxes(showgrid=False)
                style_plotly_figure(sim_fig, height=145, margin=dict(l=16, r=18, t=10, b=22))
                st.plotly_chart(sim_fig, width="stretch", config=PLOTLY_CONFIG, theme=None)


# ---------------------------------------------------------------------------
# Page 2: Model Comparison
# ---------------------------------------------------------------------------
def build_confusion_matrix_figure(cm_vals: list[list[int]], shared_max: int) -> go.Figure:
    """Create an interactive Plotly confusion matrix heatmap with a shared colour scale."""
    arr = np.array(cm_vals)
    labels = ["Dissatisfied (0)", "Satisfied (1)"]
    descriptions = [
        ["Correctly flagged Dissatisfied (True 0)", "Missed Dissatisfied — predicted Satisfied (False 1)"],
        ["False alert — predicted Dissatisfied (False 0)", "Correctly predicted Satisfied (True 1)"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=labels,
            y=labels,
            zmin=0,
            zmax=shared_max,
            colorscale=[[0.0, "#0E1B29"], [0.5, "#335472"], [1.0, "#8FAEC8"]],
            showscale=False,
            customdata=descriptions,
            hovertemplate="Actual: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Count: <b>%{z}</b><br>%{customdata}<extra></extra>",
        )
    )
    for i in range(2):
        for j in range(2):
            val = int(arr[i, j])
            txt_col = "#090E16" if val > shared_max * 0.58 else COLORS["cloud_white"]
            role = "Correct" if i == j else "Misclassified"
            fig.add_annotation(
                x=labels[j],
                y=labels[i],
                text=f"<b>{val}</b><br><span style='font-size:10px;'>{role}</span>",
                showarrow=False,
                font=dict(size=15, color=txt_col),
            )
    fig.update_yaxes(autorange="reversed", title=dict(text="Actual Class", standoff=12, font=dict(size=11, color=COLORS["mist_silver"])))
    fig.update_xaxes(title=dict(text="Predicted Class", standoff=10, font=dict(size=11, color=COLORS["mist_silver"])))
    return style_plotly_figure(fig, height=290, margin=dict(l=24, r=20, t=12, b=36))


def render_comparison_page(results: dict[str, Any]) -> None:
    """Render Model Comparison metrics, charts, confusion matrices, and takeaway."""
    bag = results["models"]["bagging"]
    stk = results["models"]["stacking"]
    test_n = results["dataset"]["test_rows"]

    st.markdown(
        f"""
        <div class="page-heading">Model Comparison</div>
        <p class="page-subtitle">
            Test-set evaluation of Bagging and Stacking on {test_n} held-out passengers, measuring Dissatisfied (class 0) detection.
        </p>
        """,
        unsafe_allow_html=True,
    )

    fastest_time = min(bag["training_time_sec"], stk["training_time_sec"])
    fastest_model = "Bagging" if bag["training_time_sec"] <= stk["training_time_sec"] else "Stacking"
    speed_ratio = max(bag["training_time_sec"], stk["training_time_sec"]) / max(fastest_time, 1e-6)
    best_recall = max(bag["recall_dissatisfied"], stk["recall_dissatisfied"]) * 100.0
    best_recall_model = "Bagging" if bag["recall_dissatisfied"] >= stk["recall_dissatisfied"] else "Stacking"

    render_kpi_row(
        [
            {"label": "Stacking Accuracy", "value": f"{stk['test_accuracy'] * 100:.2f}%", "note": f"{(stk['test_accuracy'] - bag['test_accuracy']) * 100:+.2f} pp vs Bagging", "color": COLORS["steel_light"]},
            {"label": "Bagging Accuracy", "value": f"{bag['test_accuracy'] * 100:.2f}%", "note": "100 bootstrap Decision Trees", "color": COLORS["steel_light"]},
            {"label": "Fastest Training Time", "value": f"{fastest_time:.4f} s", "note": f"{fastest_model} ({speed_ratio:.2f}x faster fit)", "color": COLORS["steel_light"]},
            {"label": "Highest Dissatisfied Recall", "value": f"{best_recall:.2f}%", "note": f"{best_recall_model} (class 0 detection)", "color": COLORS["steel_light"]},
        ],
        columns=4,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, key="glass_cmp_acc"):
            st.markdown('<div class="section-title">Test Accuracy Comparison</div>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">Evaluated on a 0–100% scale across 200 held-out passengers.</p>', unsafe_allow_html=True)
            acc_fig = go.Figure(
                data=[
                    go.Bar(
                        y=["Bagging", "Stacking"],
                        x=[bag["test_accuracy"] * 100.0, stk["test_accuracy"] * 100.0],
                        orientation="h",
                        width=0.46,
                        marker_color=[COLORS["steel"], COLORS["steel_light"]],
                        text=[f"{bag['test_accuracy'] * 100:.2f}%", f"{stk['test_accuracy'] * 100:.2f}%"],
                        textposition="outside",
                        cliponaxis=False,
                        customdata=[int(round(bag["test_accuracy"] * test_n)), int(round(stk["test_accuracy"] * test_n))],
                        hovertemplate="<b>%{y}</b><br>Accuracy: %{x:.2f}% (%{customdata}/" + f"{test_n})<extra></extra>",
                    )
                ]
            )
            acc_fig.update_xaxes(range=[0, 114], showgrid=True, gridcolor=COLORS["grid"], ticksuffix="%", zeroline=False)
            acc_fig.update_yaxes(showgrid=False)
            style_plotly_figure(acc_fig, height=250, margin=dict(l=16, r=24, t=12, b=24))
            st.plotly_chart(acc_fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with c2:
        with st.container(border=True, key="glass_cmp_time"):
            st.markdown('<div class="section-title">Training Time Comparison</div>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">Measured with time.perf_counter() strictly around model fit.</p>', unsafe_allow_html=True)
            max_t = max(bag["training_time_sec"], stk["training_time_sec"])
            time_fig = go.Figure(
                data=[
                    go.Bar(
                        y=["Bagging", "Stacking"],
                        x=[bag["training_time_sec"], stk["training_time_sec"]],
                        orientation="h",
                        width=0.46,
                        marker_color=[COLORS["steel"], COLORS["steel_light"]],
                        text=[f"{bag['training_time_sec']:.4f} s", f"{stk['training_time_sec']:.4f} s"],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Training time: %{x:.4f} seconds<extra></extra>",
                    )
                ]
            )
            time_fig.update_xaxes(range=[0, max_t * 1.28], showgrid=True, gridcolor=COLORS["grid"], ticksuffix=" s", zeroline=False)
            time_fig.update_yaxes(showgrid=False)
            style_plotly_figure(time_fig, height=250, margin=dict(l=16, r=28, t=12, b=24))
            st.plotly_chart(time_fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True, key="glass_cmp_table"):
        st.markdown('<div class="section-title">Performance Comparison Table</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-sub">Precision, Recall, and F1-score are computed explicitly for <strong>Dissatisfied passengers (class 0)</strong>.</p>',
            unsafe_allow_html=True,
        )

        rows = [
            ("Test Accuracy", f"{bag['test_accuracy']*100:.2f}%", f"{stk['test_accuracy']*100:.2f}%",
             "Stacking" if stk["test_accuracy"] > bag["test_accuracy"] else "Bagging"),
            ("Training Time", f"{bag['training_time_sec']:.4f} s", f"{stk['training_time_sec']:.4f} s",
             "Bagging (Faster)" if bag["training_time_sec"] < stk["training_time_sec"] else "Stacking (Faster)"),
            ("Precision (Dissatisfied = 0)", f"{bag['precision_dissatisfied']*100:.2f}%", f"{stk['precision_dissatisfied']*100:.2f}%",
             "Stacking" if stk["precision_dissatisfied"] > bag["precision_dissatisfied"] else "Bagging"),
            ("Recall (Dissatisfied = 0)", f"{bag['recall_dissatisfied']*100:.2f}%", f"{stk['recall_dissatisfied']*100:.2f}%",
             "Bagging" if bag["recall_dissatisfied"] > stk["recall_dissatisfied"] else "Stacking"),
            ("F1-score (Dissatisfied = 0)", f"{bag['f1_dissatisfied']*100:.2f}%", f"{stk['f1_dissatisfied']*100:.2f}%",
             "Stacking" if stk["f1_dissatisfied"] > bag["f1_dissatisfied"] else "Bagging"),
        ]
        rows_html = "".join(
            f"<tr><td><strong>{m}</strong></td><td>{b}</td><td>{s}</td><td><span class='winner-pill'>{w}</span></td></tr>"
            for m, b, s, w in rows
        )
        st.markdown(
            f"""
            <table class="aviora-table">
                <thead>
                    <tr>
                        <th>Evaluation Metric</th>
                        <th>Bagging (Decision Trees)</th>
                        <th>Stacking (DT + RF + KNN → LR)</th>
                        <th>Observed Edge</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    shared_max = int(max(np.max(bag["confusion_matrix"]), np.max(stk["confusion_matrix"])))
    cm1, cm2 = st.columns(2, gap="medium")

    with cm1:
        with st.container(border=True, key="glass_cmp_cm1"):
            st.markdown('<div class="section-title">Bagging Confusion Matrix</div>', unsafe_allow_html=True)
            st.markdown('<p class="section-sub">Diagonal cells show correct predictions; off-diagonal cells are errors.</p>', unsafe_allow_html=True)
            st.plotly_chart(build_confusion_matrix_figure(bag["confusion_matrix"], shared_max), width="stretch", config=PLOTLY_CONFIG, theme=None)

    with cm2:
        with st.container(border=True, key="glass_cmp_cm2"):
            st.markdown('<div class="section-title">Stacking Confusion Matrix</div>', unsafe_allow_html=True)
            st.markdown(f'<p class="section-sub">Shared Steel Blue scale (0–{shared_max}) across both matrices.</p>', unsafe_allow_html=True)
            st.plotly_chart(build_confusion_matrix_figure(stk["confusion_matrix"], shared_max), width="stretch", config=PLOTLY_CONFIG, theme=None)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    acc_diff_pp = (stk["test_accuracy"] - bag["test_accuracy"]) * 100.0
    rec_diff_pp = (bag["recall_dissatisfied"] - stk["recall_dissatisfied"]) * 100.0
    with st.container(border=True, key="glass_cmp_insight"):
        st.markdown('<div class="section-title">Key Takeaway</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <p class="insight-copy">
                Stacking achieved a marginal accuracy edge over Bagging (<strong>{stk['test_accuracy']*100:.2f}%</strong>
                vs <strong>{bag['test_accuracy']*100:.2f}%</strong>, {acc_diff_pp:+.2f} pp — not evidence of universal
                superiority), whereas Bagging trained faster (<strong>{bag['training_time_sec']:.4f} s</strong> vs
                <strong>{stk['training_time_sec']:.4f} s</strong>; single-run hardware timings) and caught more
                dissatisfied passengers (<strong>{bag['recall_dissatisfied']*100:.2f}%</strong> vs
                <strong>{stk['recall_dissatisfied']*100:.2f}%</strong> recall, {rec_diff_pp:+.2f} pp).
                Bagging suits workflows prioritising recall and speed, while Stacking remains the deployed predictor for Case Study No. 170.
            </p>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.expander("How Bagging Works", expanded=False):
        st.markdown(
            "Bootstrap Aggregating (Bagging) trains 100 Decision Trees independently on random bootstrap samples "
            "(sampling with replacement) of the 800-row training set and combines their predictions to reduce variance."
        )

    with st.expander("How Stacking Works", expanded=False):
        st.markdown(
            "Stacked Generalisation trains diverse base estimators (**Decision Tree**, **Random Forest**, and scaled "
            "**K-Nearest Neighbours**), each encapsulating its own preprocessing pipeline inside 5-fold cross-validation "
            "to generate leakage-free out-of-fold probability predictions for the meta-learner."
        )

    with st.expander("Why Logistic Regression Is Used as the Final Estimator", expanded=False):
        st.markdown(
            f"The Logistic Regression meta-learner combines the base models' out-of-fold probability predictions as a "
            f"weighted linear sum using learned coefficients (`dt={results['stacking_meta_coefficients']['dt']}`, "
            f"`rf={results['stacking_meta_coefficients']['rf']}`, `knn={results['stacking_meta_coefficients']['knn']}`) "
            f"and passes that sum through a **sigmoid function** to output a probability between 0 and 1. "
            f"It does **not** automatically guarantee calibrated probabilities or eliminate overfitting."
        )

    with st.expander("Precision, Recall, and F1-Score for Dissatisfied Passengers", expanded=False):
        st.markdown(
            "- **Precision (Dissatisfied = 0):** Share of passengers predicted dissatisfied who were truly dissatisfied.\n"
            "- **Recall (Dissatisfied = 0):** Share of truly dissatisfied passengers successfully detected.\n"
            "- **F1-score:** Harmonic mean of Precision and Recall."
        )

    with st.expander("Accuracy vs. Training-Time Trade-off", expanded=False):
        st.markdown(
            f"Bagging fits one model family directly (`{bag['training_time_sec']:.4f} s`), whereas Stacking runs 5-fold "
            f"cross-validation with per-fold preprocessing across three model families (`{stk['training_time_sec']:.4f} s`). "
            f"Both remain sub-second for 800 training rows, with a minimal accuracy difference on this split."
        )


# ---------------------------------------------------------------------------
# Page 3: Dataset Overview
# ---------------------------------------------------------------------------
def render_dataset_page(df: pd.DataFrame, results: dict[str, Any]) -> None:
    """Render Survey Intelligence: KPIs, distributions, data quality, split, and explorer."""
    sync_widgets_from_store(
        {
            "_w_filter_class": ("explorer_store", "filter_class"),
            "_w_filter_flight": ("explorer_store", "filter_flight"),
            "_w_filter_satisfaction": ("explorer_store", "filter_satisfaction"),
            "_w_filter_search": ("explorer_store", "filter_search"),
            "_w_sort_by": ("explorer_store", "sort_by"),
            "_w_sort_order": ("explorer_store", "sort_order"),
        }
    )

    ds_meta = results["dataset"]
    total_rows = len(df)
    feature_count = df.shape[1] - 1
    satisfied_count = int((df["Satisfied"] == 1).sum())
    dissatisfied_count = int((df["Satisfied"] == 0).sum())
    satisfied_pct = (satisfied_count / max(total_rows, 1)) * 100.0
    split_counts = get_split_class_counts(df, ds_meta["random_state"])

    head_l, head_r = st.columns([4.2, 1.4], vertical_alignment="center")
    with head_l:
        st.markdown(
            """
            <div class="page-heading">Survey Intelligence</div>
            <p class="page-subtitle">
                Full-dataset profile, missingness audit, 80:20 stratified split, and interactive survey explorer.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with head_r:
        st.download_button(
            label="Download Complete CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="passenger_survey.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_kpi_row(
        [
            {"label": "Total Survey Responses", "value": f"{total_rows:,}", "note": "Full synthetic dataset", "color": COLORS["steel_light"]},
            {"label": "Input Features", "value": f"{feature_count}", "note": "2 categorical · 4 ratings", "color": COLORS["steel_light"]},
            {"label": "Satisfied Passengers (1)", "value": f"{satisfied_count:,}", "note": f"{satisfied_pct:.1f}% of all responses", "color": COLORS["positive"]},
            {"label": "Dissatisfied Passengers (0)", "value": f"{dissatisfied_count:,}", "note": f"{100.0 - satisfied_pct:.1f}% of all responses", "color": COLORS["negative"]},
        ],
        columns=4,
    )

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True, key="glass_ds_donut"):
            st.markdown('<div class="section-title">Satisfaction Distribution</div>', unsafe_allow_html=True)
            st.markdown(f'<p class="section-sub">Full-dataset class balance across all N = {total_rows:,} responses.</p>', unsafe_allow_html=True)
            donut_fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Satisfied (1)", "Dissatisfied (0)"],
                        values=[satisfied_count, dissatisfied_count],
                        hole=0.64,
                        sort=False,
                        textinfo="none",
                        marker=dict(colors=[COLORS["positive"], COLORS["negative"]], line=dict(color=COLORS["obsidian"], width=2)),
                        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            donut_fig.add_annotation(
                text=f"<b>{satisfied_pct:.1f}%</b><br><span style='font-size:11px;color:#AEBFCB;'>Satisfied</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20, color=COLORS["cloud_white"]),
            )
            donut_fig.update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(size=12, color=COLORS["cloud_white"]))
            )
            style_plotly_figure(donut_fig, height=270, margin=dict(l=12, r=12, t=12, b=34))
            st.plotly_chart(donut_fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with c_right:
        with st.container(border=True, key="glass_ds_class"):
            st.markdown('<div class="section-title">Travel Class Distribution</div>', unsafe_allow_html=True)
            st.markdown(f'<p class="section-sub">Percentages computed over total dataset responses (N = {total_rows:,}).</p>', unsafe_allow_html=True)
            class_series = df["Travel Class"].fillna("Missing")
            categories = ["Economy", "Business", "First", "Missing"]
            counts = [int((class_series == cat).sum()) for cat in categories]
            pcts = [(cnt / total_rows) * 100.0 for cnt in counts]
            bar_colors = [COLORS["steel_light"], COLORS["steel"], COLORS["steel_deep"], "#3B4958"]

            cls_fig = go.Figure(
                data=[
                    go.Bar(
                        y=categories[::-1],
                        x=counts[::-1],
                        orientation="h",
                        width=0.50,
                        marker_color=bar_colors[::-1],
                        text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts[::-1], pcts[::-1])],
                        textposition="outside",
                        cliponaxis=False,
                        customdata=pcts[::-1],
                        hovertemplate="<b>%{y}</b><br>Count: %{x:,}<br>Share of N=1,000: %{customdata:.1f}%<extra></extra>",
                    )
                ]
            )
            cls_fig.update_xaxes(range=[0, max(counts) * 1.32], showgrid=True, gridcolor=COLORS["grid"], zeroline=False)
            cls_fig.update_yaxes(showgrid=False)
            style_plotly_figure(cls_fig, height=270, margin=dict(l=16, r=28, t=12, b=24))
            st.plotly_chart(cls_fig, width="stretch", config=PLOTLY_CONFIG, theme=None)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    q_left, q_right = st.columns(2, gap="medium")
    with q_left:
        with st.container(border=True, key="glass_ds_quality"):
            st.markdown('<div class="section-title">Data Quality & Missingness</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-sub">Common <strong>0–10% missingness scale</strong> across all columns. Target <code>Satisfied</code> has 0 missing labels.</p>',
                unsafe_allow_html=True,
            )

            dq_rows = []
            for col in df.columns:
                m_count = int(df[col].isna().sum())
                m_pct = (m_count / total_rows) * 100.0
                bar_pct = min(100.0, (m_pct / 10.0) * 100.0)
                col_tag = " <span class='dq-target-note'>(Target · 0 missing)</span>" if col == "Satisfied" else ""
                bar_col = COLORS["positive"] if m_count == 0 else COLORS["steel_light"]
                dq_rows.append(
                    f"<tr>"
                    f"<td><strong>{html.escape(col)}</strong>{col_tag}</td>"
                    f"<td style='width:30%;'><div class='dq-track'>"
                    f"<div class='dq-fill' style='width:{bar_pct:.1f}%; background:{bar_col};'></div></div></td>"
                    f"<td style='text-align:right; white-space:nowrap;'>{m_count} ({m_pct:.1f}%)</td>"
                    f"</tr>"
                )
            st.markdown(
                f"<table class='aviora-table'><thead><tr><th>Column</th><th>0–10% Scale</th><th style='text-align:right;'>Missing</th></tr></thead>"
                f"<tbody>{''.join(dq_rows)}</tbody></table>",
                unsafe_allow_html=True,
            )

    with q_right:
        with st.container(border=True, key="glass_ds_split"):
            st.markdown('<div class="section-title">Train-Test Split (80:20 Stratified)</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="section-sub">Stratified splitting (<code>random_state={ds_meta["random_state"]}</code>) maintains approximately the same class proportions across partitions.</p>',
                unsafe_allow_html=True,
            )

            tr_pct = (split_counts["train_total"] / total_rows) * 100.0
            te_pct = (split_counts["test_total"] / total_rows) * 100.0
            tr_sat_pct = (split_counts["train_satisfied"] / split_counts["train_total"]) * 100.0
            te_sat_pct = (split_counts["test_satisfied"] / split_counts["test_total"]) * 100.0

            s1, s2 = st.columns(2, gap="small")
            s1.metric("Training Set", f"{split_counts['train_total']:,}", f"{tr_pct:.1f}% of dataset", delta_color="off", delta_arrow="off")
            s2.metric("Testing Set", f"{split_counts['test_total']:,}", f"{te_pct:.1f}% of dataset", delta_color="off", delta_arrow="off")

            st.markdown(
                f"""
                <div class="split-bar-wrap">
                    <div class="split-bar">
                        <div class="split-bar-train">Train · {tr_pct:.0f}%</div>
                        <div class="split-bar-test">Test · {te_pct:.0f}%</div>
                    </div>
                </div>
                <table class="aviora-table">
                    <thead><tr><th>Partition</th><th>Satisfied (1)</th><th>Dissatisfied (0)</th><th>Satisfied Share</th></tr></thead>
                    <tbody>
                        <tr><td><strong>Train</strong></td><td>{split_counts['train_satisfied']}</td><td>{split_counts['train_dissatisfied']}</td><td>{tr_sat_pct:.2f}%</td></tr>
                        <tr><td><strong>Test</strong></td><td>{split_counts['test_satisfied']}</td><td>{split_counts['test_dissatisfied']}</td><td>{te_sat_pct:.2f}%</td></tr>
                    </tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True, key="glass_ds_explorer"):
        exp_head_l, exp_head_r = st.columns([3.8, 1.1], vertical_alignment="center")
        with exp_head_l:
            st.markdown('<div class="section-title">Interactive Dataset Explorer</div>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-sub">Filter, search, and sort individual survey records (KPIs and charts above always reflect the full 1,000-row dataset).</p>',
                unsafe_allow_html=True,
            )
        with exp_head_r:
            st.button("Reset Filters", use_container_width=True, on_click=reset_explorer_filters)

        fc1, fc2, fc3 = st.columns(3, gap="small")
        with fc1:
            sel_class = st.selectbox("Travel Class", ["All", "Economy", "Business", "First", "Missing"], key="_w_filter_class", on_change=make_sync_callback("_w_filter_class", "explorer_store", "filter_class"))
        with fc2:
            sel_flight = st.selectbox("Flight Type", ["All", "Domestic", "International", "Missing"], key="_w_filter_flight", on_change=make_sync_callback("_w_filter_flight", "explorer_store", "filter_flight"))
        with fc3:
            sel_sat = st.selectbox("Satisfaction", ["All", "Satisfied (1)", "Dissatisfied (0)"], key="_w_filter_satisfaction", on_change=make_sync_callback("_w_filter_satisfaction", "explorer_store", "filter_satisfaction"))

        fs1, fs2, fs3 = st.columns(3, gap="small")
        with fs1:
            search_q = st.text_input("Search", placeholder="e.g. Business, 5...", key="_w_filter_search", on_change=make_sync_callback("_w_filter_search", "explorer_store", "filter_search"))
        with fs2:
            sort_col = st.selectbox("Sort By", ["Row Order", "Seat Comfort", "Inflight Service", "Check-in Experience", "Cleanliness", "Travel Class", "Satisfied"], key="_w_sort_by", on_change=make_sync_callback("_w_sort_by", "explorer_store", "sort_by"))
        with fs3:
            sort_dir = st.selectbox("Order", ["Ascending", "Descending"], key="_w_sort_order", on_change=make_sync_callback("_w_sort_order", "explorer_store", "sort_order"))

        filtered = df.copy()
        filtered.insert(0, "Survey ID", np.arange(1, len(filtered) + 1))

        if sel_class == "Missing":
            filtered = filtered[filtered["Travel Class"].isna()]
        elif sel_class != "All":
            filtered = filtered[filtered["Travel Class"] == sel_class]

        if sel_flight == "Missing":
            filtered = filtered[filtered["Flight Type"].isna()]
        elif sel_flight != "All":
            filtered = filtered[filtered["Flight Type"] == sel_flight]

        if sel_sat == "Satisfied (1)":
            filtered = filtered[filtered["Satisfied"] == 1]
        elif sel_sat == "Dissatisfied (0)":
            filtered = filtered[filtered["Satisfied"] == 0]

        if search_q.strip():
            q = search_q.strip().lower()
            mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
            filtered = filtered[mask]

        ascending = sort_dir == "Ascending"
        if sort_col == "Row Order":
            filtered = filtered.sort_values(by="Survey ID", ascending=ascending)
        else:
            filtered = filtered.sort_values(by=sort_col, ascending=ascending, na_position="last")

        meta_l, meta_r = st.columns([3.5, 1.3], vertical_alignment="center")
        with meta_l:
            st.markdown(f'<span class="winner-pill">Filtered Records: {len(filtered):,} of {total_rows:,}</span>', unsafe_allow_html=True)
        with meta_r:
            st.download_button(
                label="Download Filtered CSV",
                data=filtered.drop(columns=["Survey ID"]).to_csv(index=False).encode("utf-8"),
                file_name="passenger_survey_filtered.csv",
                mime="text/csv",
                disabled=filtered.empty,
                use_container_width=True,
            )

        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

        if filtered.empty:
            st.info("No survey records match the selected filters. Click **Reset Filters** to view all responses.")
        else:
            display_df = filtered.copy()
            for col in ["Travel Class", "Flight Type"]:
                display_df[col] = display_df[col].fillna("—")
            for col in SERVICE_RATINGS:
                display_df[col] = display_df[col].map(lambda x: "—" if pd.isna(x) else str(int(x)))
            display_df["Outcome"] = display_df["Satisfied"].map({1: "Satisfied (1)", 0: "Dissatisfied (0)"})
            st.dataframe(
                display_df.drop(columns=["Satisfied"]),
                width="stretch",
                height=340,
                hide_index=True,
                column_config={
                    "Survey ID": st.column_config.NumberColumn("ID", width="small"),
                    "Outcome": st.column_config.TextColumn("Outcome", width="medium"),
                },
            )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    with st.expander("Preprocessing Pipeline & Data Leakage Prevention", expanded=False):
        st.markdown(
            """
- **Numerical Imputation:** `SimpleImputer(strategy="median")` on `Seat Comfort`, `Inflight Service`, `Check-in Experience`, and `Cleanliness`.
- **Categorical Imputation & Encoding:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")` on `Travel Class` and `Flight Type`.
- **Algorithm-Specific Scaling:** `StandardScaler()` is applied exclusively inside the KNN sub-pipeline, leaving tree models unscaled.
- **Leakage Prevention:** In `ensemble_comparison.ipynb`, each Stacking base estimator encapsulates its own `ColumnTransformer` preprocessing pipeline so imputation, encoding, and KNN scaling fit independently within each internal cross-validation fold—and strictly on the 800-row training split, isolated from the 200-row test set.
            """
        )

    st.markdown(
        f"""
        <div class="disclosure-strip">
            <strong>Synthetic Dataset Disclosure:</strong> <code>passenger_survey.csv</code> is a <strong>synthetic dataset</strong>
            generated using fixed random seed <code>{ds_meta['random_state']}</code> for academic demonstration in Case Study No. 170.
            It does not represent real airline passenger records.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialise state, inject stylesheet, run one-time intro, and render active page."""
    init_session_state()

    # Play the 5.5s opening animation only on the first render of a browser session.
    play_intro = not st.session_state["intro_played"]
    if play_intro:
        st.session_state["intro_played"] = True

    inject_stylesheet(load_wing_background_uri())
    render_header_and_nav(play_intro=play_intro)

    model = get_model()
    results = load_results()
    survey_df = load_dataset()

    page = st.session_state["active_page"]
    if page == "Satisfaction Predictor":
        render_predictor_page(model, results, survey_df)
    elif page == "Model Comparison":
        render_comparison_page(results)
    else:
        render_dataset_page(survey_df, results)


if __name__ == "__main__":
    main()
