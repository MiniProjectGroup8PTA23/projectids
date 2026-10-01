"""Enterprise SOC Dashboard for Online DDoS Intrusion Detection & Concept Drift Monitoring.

Run with:
    streamlit run ids/dashboard/app.py
or:
    python -m streamlit run ids/dashboard/app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap: resolves relative to this file regardless of cwd / OS.
# ---------------------------------------------------------------------------
_project_root = Path(__file__).resolve().parents[2]   # .../ddos-ids-project
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

_data_dir = _project_root / 'ids' / 'data'
_default_cache_dir = str(_data_dir / '.cache')

from ids.experiments.streaming import StreamConfig, StreamRunner  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration & Cyberpunk / SOC Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title='DDoS IDS Security Operations Center',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)

# Custom SOC CSS styling
st.markdown("""
<style>
    /* Metric cards styling */
    [data-testid="stMetric"] {
        background-color: rgba(18, 24, 38, 0.7);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        font-weight: 700 !important;
    }
    /* Status banner */
    .status-banner {
        padding: 12px 20px;
        border-radius: 10px;
        margin-bottom: 16px;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .status-normal {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #10B981;
    }
    .status-attack {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: #EF4444;
    }
    .status-drift {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.5);
        color: #F59E0B;
    }
    .status-adapt {
        background: rgba(168, 85, 247, 0.15);
        border: 1px solid rgba(168, 85, 247, 0.5);
        color: #C084FC;
    }
</style>
""", unsafe_allow_html=True)

COLORS = {
    'proposed':  '#10B981',  # emerald green
    'baseline':  '#F97316',  # orange
    'accuracy':  '#38BDF8',  # sky blue
    'f1':        '#A855F7',  # purple
    'recall':    '#14B8A6',  # teal
    'precision': '#F59E0B',  # amber
    'attack':    '#EF4444',  # red
    'neutral':   '#64748B',  # slate
}

# ---------------------------------------------------------------------------
# Data conversion helpers
# ---------------------------------------------------------------------------
def frame(runner: StreamRunner) -> pd.DataFrame:
    if not runner.history:
        return pd.DataFrame()
    return pd.DataFrame([{
        'batch':            h.batch,
        'samples':          h.seen,
        'accuracy':         h.accuracy,
        'precision':        h.precision,
        'recall':           h.recall,
        'f1':               h.f1,
        'attack_rate':      h.attack_rate,
        'mean_ddos_score':  h.mean_ddos_score,
        'drift':            h.drift_detected,
        'confirmed':        h.confirmed,
        'adapted':          h.adapted,
        'profile_distance': h.profile_distance,
        'batch_ms':         h.batch_time * 1000,
        'throughput':       h.throughput,
        'tp':               h.tp,
        'fp':               h.fp,
        'tn':               h.tn,
        'fn':               h.fn,
        'fpr':              h.fpr,
        'detection_delay':  h.detection_delay,
        'is_tp':            h.is_true_positive,
        'is_fp':            h.is_false_positive,
    } for h in runner.history])


def _fingerprint(cfg: StreamConfig) -> tuple:
    return (cfg.data_dir, cfg.mode, cfg.batch_size, cfg.warmup_batches,
            cfg.max_rows, cfg.kswin_alpha, cfg.kswin_window,
            cfg.kswin_stat, cfg.persistence, cfg.cooldown,
            cfg.detector_type, cfg.adwin_delta, cfg.threshold,
            tuple(cfg.true_drift_batches), cfg.cache_dir)


def ensure_runner(cfg: StreamConfig, key: str = 'runner') -> StreamRunner:
    fp = _fingerprint(cfg)
    if st.session_state.get(f'fp_{key}') != fp:
        with st.spinner(f'Initializing stream runner ({cfg.mode})…'):
            try:
                st.session_state[key] = StreamRunner(cfg)
            except Exception as exc:
                st.error(f'Could not initialize dataset: {exc}')
                st.stop()
        st.session_state[f'fp_{key}'] = fp
        st.session_state['playing'] = False
    return st.session_state[key]


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def _layout(fig: go.Figure, height: int = 320, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(t=25, b=15, l=10, r=10),
        hovermode='x unified',
        legend=dict(orientation='h', y=1.15, x=0, font=dict(size=11)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(15, 23, 42, 0.4)',
        xaxis=dict(gridcolor='rgba(148, 163, 184, 0.1)', title='Batch Index'),
        yaxis=dict(gridcolor='rgba(148, 163, 184, 0.1)'),
        **kwargs,
    )
    return fig


def chart_detection(df: pd.DataFrame, adapt_color: str) -> go.Figure:
    cum_acc = df.accuracy.expanding().mean()
    cum_f1  = df.f1.expanding().mean()
    fig = go.Figure()

    # Accuracy lines
    fig.add_trace(go.Scatter(x=df.batch, y=df.accuracy, name='Accuracy (Batch)',
                             mode='lines+markers', line=dict(color=COLORS['accuracy'], width=1.5),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=df.batch, y=cum_acc, name='Accuracy (Cumulative)',
                             mode='lines', line=dict(color=COLORS['accuracy'], dash='dot', width=2)))

    # F1 Score lines
    fig.add_trace(go.Scatter(x=df.batch, y=df.f1, name='F1 Score (Batch)',
                             mode='lines', line=dict(color=COLORS['f1'], width=1.5)))
    fig.add_trace(go.Scatter(x=df.batch, y=cum_f1, name='F1 (Cumulative)',
                             mode='lines', line=dict(color=COLORS['f1'], dash='dot', width=2)))

    # Attack rate overlay
    fig.add_trace(go.Scatter(x=df.batch, y=df.attack_rate, name='Attack Ratio',
                             mode='lines', line=dict(color=COLORS['attack'], width=1.2, dash='dash')))

    # Drift alarm & adaptation vlines
    for b in df[df.drift].batch:
        fig.add_vline(x=b, line_color=COLORS['attack'], line_width=1, opacity=0.35)
    for b in df[df.adapted].batch:
        fig.add_vline(x=b, line_color=adapt_color, line_width=2, line_dash='dash')

    _layout(fig, height=340, yaxis_title='Score / Ratio', yaxis_range=[0.0, 1.05])
    return fig


def chart_precision_recall(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.precision, name='Precision',
                             mode='lines+markers', line=dict(color=COLORS['precision'], width=2),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.recall, name='Recall',
                             mode='lines+markers', line=dict(color=COLORS['recall'], width=2),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.fpr, name='False Positive Rate (FPR)',
                             mode='lines', line=dict(color='#EC4899', width=1.5, dash='dot')))
    _layout(fig, height=270, yaxis_title='Rate', yaxis_range=[0.0, 1.05])
    return fig


def chart_profile_distance(df: pd.DataFrame, adapt_color: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.profile_distance, name='L2 Concept Shift Distance',
                             mode='lines+markers', line=dict(color=COLORS['attack'], width=2),
                             fill='tozeroy', fillcolor='rgba(239, 68, 68, 0.12)',
                             marker=dict(size=4)))
    for b in df[df.drift].batch:
        fig.add_vline(x=b, line_color=COLORS['attack'], line_width=1, opacity=0.35)
    for b in df[df.adapted].batch:
        fig.add_vline(x=b, line_color=adapt_color, line_width=2, line_dash='dash')
    _layout(fig, height=280, yaxis_title='L2 Shift')
    return fig


def chart_throughput(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.throughput, name='Throughput (flows/s)',
                             mode='lines', line=dict(color='#818CF8', width=2),
                             fill='tozeroy', fillcolor='rgba(129, 140, 248, 0.1)'))
    fig.add_trace(go.Scatter(x=df.batch, y=df.batch_ms, name='Batch Latency (ms)',
                             mode='lines', line=dict(color='#F59E0B', width=1.5, dash='dot'),
                             yaxis='y2'))
    _layout(fig, height=230, yaxis_title='Flows / s',
            yaxis2=dict(title='ms', overlaying='y', side='right', gridcolor='rgba(0,0,0,0)'))
    return fig


def chart_heatmap(runner: StreamRunner) -> go.Figure:
    profiles = np.array([h.profile for h in runner.history])
    labels = [n[:24] for n in runner.selected_features]
    fig = go.Figure(go.Heatmap(
        z=profiles.T,
        x=[h.batch for h in runner.history],
        y=labels,
        colorscale='Viridis',
        colorbar=dict(title='Weight', thickness=14),
    ))
    fig.update_layout(
        height=430, margin=dict(t=15, b=15, l=10, r=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title='Batch Index', yaxis=dict(tickfont=dict(size=9)),
    )
    return fig


def chart_confusion_matrix(total_tp: int, total_fp: int, total_tn: int, total_fn: int) -> go.Figure:
    z = [[total_tn, total_fp],
         [total_fn, total_tp]]
    x = ['Pred Benign', 'Pred DDoS']
    y = ['Actual Benign', 'Actual DDoS']
    text = [[f"TN: {total_tn:,}", f"FP: {total_fp:,}"],
            [f"FN: {total_fn:,}", f"TP: {total_tp:,}"]]

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y, text=text, texttemplate="%{text}",
        colorscale='Blues', showscale=False,
    ))
    fig.update_layout(
        height=240, margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def chart_compare(df_b: pd.DataFrame, df_p: pd.DataFrame, col: str, title: str) -> go.Figure:
    fig = go.Figure()
    if not df_b.empty:
        fig.add_trace(go.Scatter(x=df_b.batch, y=df_b[col].expanding().mean(),
                                 name='Baseline (Adapt on alarm)', mode='lines',
                                 line=dict(color=COLORS['baseline'], width=2.2)))
    if not df_p.empty:
        fig.add_trace(go.Scatter(x=df_p.batch, y=df_p[col].expanding().mean(),
                                 name='Proposed (Confirm before adapt)', mode='lines',
                                 line=dict(color=COLORS['proposed'], width=2.2)))
    _layout(fig, height=260, yaxis_title=title)
    return fig


def drift_event_log(runner: StreamRunner) -> pd.DataFrame:
    rows = []
    for h in runner.history:
        if h.drift_detected:
            feat_names = [runner.selected_features[i]
                          for i in h.drift_features
                          if i < len(runner.selected_features)]
            status = ('🔄 Adapted' if h.adapted
                      else ('⚠️ Confirmed' if h.confirmed else '🔴 Alarm (Filtered)'))
            rows.append({
                'Batch':              h.batch,
                'Status':             status,
                'Triggered Features': ', '.join(feat_names) if feat_names else '—',
                'L2 Shift Distance':  round(h.profile_distance, 4),
                'Accuracy at Event':  round(h.accuracy, 4),
                'False Positive Rate': f"{h.fpr * 100:.2f}%",
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['Batch', 'Status', 'Triggered Features', 'L2 Shift Distance', 'Accuracy at Event', 'False Positive Rate'])


# ---------------------------------------------------------------------------
# Sidebar Controls & Dataset Presets
# ---------------------------------------------------------------------------
st.sidebar.markdown("### 🛡️ SOC Stream Configuration")

dashboard_view = st.sidebar.radio(
    'Dashboard View Mode',
    ['Single Pipeline Monitor', 'Baseline vs Proposed Comparison'],
    help='Single: Deep inspection of one detector setup. Comparison: Side-by-side benchmark.'
)

st.sidebar.divider()
st.sidebar.markdown("**📁 Dataset Selection**")

dataset_preset = st.sidebar.selectbox(
    "Dataset Preset",
    [
        "⚡ Quick Synthetic Benchmark (10k flows, 3 drift phases)",
        "📦 CIC-DDoS2019 Kaggle Parquet (431k flows)",
        "🔥 CIC-DDoS2019 Full Raw CSVs (868k flows)",
        "🛠️ Custom Path",
    ],
    index=0,
    help="Select which dataset to stream through the online model."
)

if dataset_preset.startswith("⚡ Quick"):
    data_dir_resolved = str(_data_dir / 'synthetic_ddos.csv')
    default_max_rows = 10000
    default_batch_size = 250
    default_warmup = 4
elif dataset_preset.startswith("📦 CIC-DDoS2019 Kaggle"):
    data_dir_resolved = str(_data_dir)
    default_max_rows = 30000
    default_batch_size = 500
    default_warmup = 6
elif dataset_preset.startswith("🔥 CIC-DDoS2019 Full"):
    data_dir_resolved = str(_data_dir / 'real_csv')
    default_max_rows = 50000
    default_batch_size = 1000
    default_warmup = 6
else:
    data_dir_resolved = st.sidebar.text_input("Data directory or file path", value=str(_data_dir))
    default_max_rows = 10000
    default_batch_size = 500
    default_warmup = 4

st.sidebar.caption(f"Path: `{Path(data_dir_resolved).name}`")

st.sidebar.divider()
st.sidebar.markdown("**🎯 Detection & False Positive Control**")

decision_threshold = st.sidebar.slider(
    'DDoS Decision Threshold (τ)',
    min_value=0.50, max_value=0.95, value=0.70, step=0.05,
    help='Higher threshold strictly requires stronger confidence to flag DDoS, neutralizing false alarms on legitimate traffic.'
)

detector_type = st.sidebar.selectbox(
    'Concept Drift Algorithm',
    ['kswin', 'adwin'],
    help='KSWIN: Kolmogorov-Smirnov test on feature shifts (default). ADWIN: Variable window test.'
)

use_cache = st.sidebar.checkbox(
    'Cache Feature Reducer (ExtraTrees)',
    value=True,
    help='Saves fitted top-20 feature selector to disk, bypassing 30-min refitting.'
)
cache_dir = _default_cache_dir if use_cache else None

st.sidebar.divider()


def build_config(mode: str = 'proposed') -> StreamConfig:
    c1, c2 = st.sidebar.columns(2)
    batch_size = c1.number_input('Batch Size', 50, 5000, default_batch_size, 50, key=f'bs_{mode}')
    warmup     = c2.number_input('Warmup Batches', 1, 40, default_warmup, 1,      key=f'wu_{mode}')
    max_rows   = st.sidebar.number_input('Max Stream Samples', 1000, 200000, default_max_rows, 1000, key=f'mr_{mode}')

    if mode == 'proposed':
        st.sidebar.markdown("**🌊 Drift Confirmation Hyperparameters**")
        c3, c4 = st.sidebar.columns(2)
        persistence = c3.slider('Persistence (Batches)', 1, 8, 3, key=f'pe_{mode}',
                                help='Drift alarms must sustain for N consecutive batches before retraining.')
        cooldown    = c4.slider('Cooldown (Batches)', 0, 15, 5, key=f'co_{mode}')
        alpha       = c3.slider('KSWIN α', 0.005, 0.20, 0.05, 0.005, key=f'al_{mode}')
        window      = c4.slider('Window Size', 4, 30, 12, key=f'win_{mode}')
        stat        = 4
        adwin_delta = 0.002
    else:
        persistence, cooldown, alpha, window, stat, adwin_delta = 1, 0, 0.05, 12, 4, 0.002

    return StreamConfig(
        data_dir=data_dir_resolved,
        max_rows=int(max_rows),
        n_features=20,
        learning_rate=0.01,
        batch_size=int(batch_size),
        warmup_batches=int(warmup),
        kswin_alpha=float(alpha),
        kswin_window=int(window),
        kswin_stat=int(stat),
        persistence=int(persistence),
        cooldown=int(cooldown),
        mode=mode,
        detector_type=detector_type,
        adwin_delta=adwin_delta,
        threshold=decision_threshold,
        cache_dir=cache_dir,
    )


if dashboard_view == 'Single Pipeline Monitor':
    adapt_mode = st.sidebar.selectbox('Adaptation Policy', ['proposed', 'baseline'])
    cfg = build_config(mode=adapt_mode)
else:
    st.sidebar.markdown("**Comparison Configurations**")
    cfg_p = build_config(mode='proposed')
    cfg_b = build_config(mode='baseline')

# Stream Playback
st.sidebar.divider()
st.sidebar.markdown("**⚡ Playback Controls**")
step_n = st.sidebar.slider('Batches per Tick', 1, 10, 1)
tick_delay = st.sidebar.slider('Tick Latency (s)', 0.0, 1.5, 0.05, 0.05)

cp1, cp2, cp3 = st.sidebar.columns(3)
if cp1.button('▶ Play' if not st.session_state.get('playing') else '⏸ Pause', use_container_width=True):
    st.session_state.playing = not st.session_state.get('playing', False)
    if st.session_state.playing:
        st.session_state.pending = st.session_state.get('pending', 0) + step_n

if cp2.button('Step ›', use_container_width=True):
    st.session_state.pending = st.session_state.get('pending', 0) + step_n

if cp3.button('End ⏩', use_container_width=True):
    st.session_state.pending = 9999

if st.sidebar.button('↺ Reset Stream', use_container_width=True):
    for k in ('runner', 'runner_b', 'runner_p', 'fp_runner', 'fp_runner_b', 'fp_runner_p', 'playing', 'pending'):
        st.session_state.pop(k, None)
    st.rerun()

# ---------------------------------------------------------------------------
# Runner Execution
# ---------------------------------------------------------------------------
if dashboard_view == 'Single Pipeline Monitor':
    runner = ensure_runner(cfg, key='runner')
    adapt_color = COLORS[adapt_mode]
else:
    runner_p = ensure_runner(cfg_p, key='runner_p')
    runner_b = ensure_runner(cfg_b, key='runner_b')

to_advance = st.session_state.pop('pending', 0)
if st.session_state.get('playing'):
    to_advance += step_n

if to_advance:
    if dashboard_view == 'Single Pipeline Monitor':
        for _ in range(int(to_advance)):
            if runner.done:
                st.session_state.playing = False
                break
            runner.step()
    else:
        for _ in range(int(to_advance)):
            if runner_p.done and runner_b.done:
                st.session_state.playing = False
                break
            if not runner_p.done:
                runner_p.step()
            if not runner_b.done:
                runner_b.step()
    if st.session_state.get('playing'):
        time.sleep(tick_delay)
    st.rerun()

# ---------------------------------------------------------------------------
# Main Interface: Header & Live Threat Status
# ---------------------------------------------------------------------------
st.title('🛡️ Online DDoS Intrusion Detection System')
st.caption('Real-Time Incremental Learning • UME_CDD Concept Drift Monitoring • False Positive Neutralizer')

# ===========================================================================
# ── VIEW 1: SINGLE PIPELINE MONITOR ─────────────────────────────────────────
# ===========================================================================
if dashboard_view == 'Single Pipeline Monitor':
    df = frame(runner)
    last = df.iloc[-1] if not df.empty else None
    summary = runner.summary()

    # Dynamic SOC Threat Status Banner
    if last is not None:
        if last['adapted']:
            status_html = '<div class="status-banner status-adapt"><span>🔄 CONCEPT DRIFT CONFIRMED — MODEL RETRAINED & ADAPTED</span><span>Batch #' + str(int(last['batch'])) + '</span></div>'
        elif last['drift']:
            status_html = '<div class="status-banner status-drift"><span>⚠️ ANOMALY / DRIFT DETECTED — PERSISTENCE FILTER EVALUATING</span><span>Profile Shift: ' + f"{last['profile_distance']:.3f}" + '</span></div>'
        elif last['attack_rate'] > 0.40:
            status_html = '<div class="status-banner status-attack"><span>🔴 ACTIVE DDoS ATTACK IN PROGRESS</span><span>Attack Flow Ratio: ' + f"{last['attack_rate']*100:.1f}%" + '</span></div>'
        else:
            status_html = '<div class="status-banner status-normal"><span>🟢 NETWORK TRAFFIC NORMAL — DRIFT MONITOR ACTIVE</span><span>Batch Accuracy: ' + f"{last['accuracy']*100:.2f}%" + '</span></div>'
        st.markdown(status_html, unsafe_allow_html=True)
    else:
        st.info("💡 Press **▶ Play** or **Step ›** in the sidebar to stream live network flows.")

    # KPI Top Bar
    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    if last is not None:
        k1.metric('Batch Progress', f"{int(last['batch'])+1} / {runner.n_batches}")
        k2.metric('Flows Inspected', f"{int(last['samples']):,}")
        k3.metric('Mean Accuracy', f"{summary.get('mean_accuracy', last['accuracy'])*100:.2f}%")
        k4.metric('Mean F1 Score', f"{summary.get('mean_f1', last['f1'])*100:.2f}%")
        k5.metric('False Positive Rate', f"{summary.get('overall_fpr', last['fpr'])*100:.2f}%")
        k6.metric('Drift Alarms', runner.n_alarms)
        k7.metric('Adaptations', runner.n_adaptations,
                  delta=f"{summary.get('adaptation_reduction', 0)*100:.1f}% Saved" if runner.n_alarms else None,
                  delta_color='normal')
    else:
        for k in (k1, k2, k3, k4, k5, k6, k7):
            k.metric('—', '—')

    st.divider()

    if df.empty:
        st.stop()

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        '📈 Detection Performance',
        '🎯 Precision, Recall & FPs',
        '🌊 Concept Drift Monitoring',
        '🔥 Feature Importance Dynamics',
        '📋 Event Audit Log & Export',
    ])

    with tab1:
        st.subheader('Live Detection Performance')
        st.plotly_chart(chart_detection(df, adapt_color), use_container_width=True)
        st.caption('🔴 Vertical red bars = Statistical drift alarms fired · 🟢 Dotted lines = Confirmed model retraining events')

        c_t1, c_t2 = st.columns([2, 1])
        with c_t1:
            st.subheader('Throughput & Batch Processing Latency')
            st.plotly_chart(chart_throughput(df), use_container_width=True)
        with c_t2:
            st.subheader('Pipeline Performance')
            st.markdown(f"""
            - **Avg Latency:** `{df['batch_ms'].mean():.1f} ms / batch`
            - **Avg Throughput:** `{df['throughput'].mean():,.0f} flows / sec`
            - **Decision Threshold (τ):** `{decision_threshold:.2f}`
            - **Features Evaluated:** `{cfg.n_features} selected`
            """)

    with tab2:
        c_pr1, c_pr2 = st.columns([2, 1])
        with c_pr1:
            st.subheader('Precision, Recall, and False Alarm Dynamics')
            st.plotly_chart(chart_precision_recall(df), use_container_width=True)
        with c_pr2:
            st.subheader('Cumulative Confusion Matrix')
            st.plotly_chart(chart_confusion_matrix(
                summary.get('total_tp', 0),
                summary.get('total_fp', 0),
                summary.get('total_tn', 0),
                summary.get('total_fn', 0),
            ), use_container_width=True)
            st.caption(f"**False Positive Rate:** `{summary.get('overall_fpr', 0)*100:.3f}%` at τ = {decision_threshold}")

    with tab3:
        st.subheader('Concept Drift Profile Shift (UME_CDD)')
        st.plotly_chart(chart_profile_distance(df, adapt_color), use_container_width=True)
        st.caption('Spikes indicate shifting distributions between consecutive feature-importance profiles.')

        cd1, cd2, cd3 = st.columns(3)
        cd1.metric('Total Drift Alarms', runner.n_alarms)
        cd2.metric('Confirmed Retrains', runner.n_adaptations)
        cd3.metric('False Alarm Filter Efficiency', f"{summary.get('adaptation_reduction', 0)*100:.2f}%")

    with tab4:
        st.subheader('Feature Importance Weight Shifts (Top-20 ExtraTrees)')
        st.plotly_chart(chart_heatmap(runner), use_container_width=True)
        st.caption('Color intensity shows how feature importance evolves across incoming batches.')

    with tab5:
        st.subheader('Concept Drift & Alarm Event Log')
        ev = drift_event_log(runner)
        if ev.empty:
            st.info('No drift alarms triggered yet.')
        else:
            st.dataframe(ev.iloc[::-1], use_container_width=True, height=280)

        st.divider()
        c_exp1, c_exp2 = st.columns(2)
        c_exp1.download_button(
            '⬇️ Export Results CSV',
            data=df.to_csv(index=False).encode(),
            file_name='ids_stream_results.csv',
            mime='text/csv',
            use_container_width=True,
        )
        c_exp2.download_button(
            '⬇️ Export Summary Report JSON',
            data=json.dumps(runner.summary(), indent=2).encode(),
            file_name='ids_summary_report.json',
            mime='application/json',
            use_container_width=True,
        )

# ===========================================================================
# ── VIEW 2: BASELINE VS PROPOSED COMPARISON ─────────────────────────────────
# ===========================================================================
else:
    df_p = frame(runner_p)
    df_b = frame(runner_b)

    sum_p = runner_p.summary()
    sum_b = runner_b.summary()

    # Head-to-Head Comparison Scorecard
    st.subheader('⚖️ Head-to-Head Performance Benchmark')
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)

    acc_b = sum_b.get('mean_accuracy', 0.0) * 100
    acc_p = sum_p.get('mean_accuracy', 0.0) * 100
    sc1.metric('Accuracy', f"{acc_p:.2f}%", delta=f"{acc_p - acc_b:+.2f}% vs Baseline")

    f1_b = sum_b.get('mean_f1', 0.0) * 100
    f1_p = sum_p.get('mean_f1', 0.0) * 100
    sc2.metric('F1 Score', f"{f1_p:.2f}%", delta=f"{f1_p - f1_b:+.2f}% vs Baseline")

    fpr_b = sum_b.get('overall_fpr', 0.0) * 100
    fpr_p = sum_p.get('overall_fpr', 0.0) * 100
    sc3.metric('False Positive Rate', f"{fpr_p:.3f}%", delta=f"{fpr_p - fpr_b:+.3f}%", delta_color='inverse')

    sc4.metric('Baseline Adaptations', runner_b.n_adaptations)
    sc5.metric('Proposed Adaptations', runner_p.n_adaptations,
               delta=f"-{runner_b.n_adaptations - runner_p.n_adaptations} Retrains Saved" if runner_b.n_adaptations else None,
               delta_color='normal')

    st.divider()

    if df_p.empty and df_b.empty:
        st.info("💡 Press **▶ Play** or **Step ›** in the sidebar to stream both pipelines concurrently.")
        st.stop()

    comp_tab1, comp_tab2, comp_tab3 = st.tabs([
        '📈 Accuracy & F1 Benchmark',
        '🌊 Drift Signal & Retraining Events',
        '📋 Event Comparison Log',
    ])

    with comp_tab1:
        cr1, cr2 = st.columns(2)
        with cr1:
            st.subheader('Cumulative Accuracy')
            st.plotly_chart(chart_compare(df_b, df_p, 'accuracy', 'Accuracy'), use_container_width=True)
        with cr2:
            st.subheader('Cumulative F1 Score')
            st.plotly_chart(chart_compare(df_b, df_p, 'f1', 'F1 Score'), use_container_width=True)

    with comp_tab2:
        cd1, cd2 = st.columns(2)
        with cd1:
            st.subheader(f'Baseline (Adapt on Every Alarm) — {runner_b.n_adaptations} Retrains')
            if not df_b.empty:
                st.plotly_chart(chart_profile_distance(df_b, COLORS['baseline']), use_container_width=True)
        with cd2:
            st.subheader(f'Proposed (Persistence Filter) — {runner_p.n_adaptations} Retrains')
            if not df_p.empty:
                st.plotly_chart(chart_profile_distance(df_p, COLORS['proposed']), use_container_width=True)

    with comp_tab3:
        cl1, cl2 = st.columns(2)
        with cl1:
            st.markdown(f"**Baseline Event Log ({runner_b.n_alarms} Alarms)**")
            ev_b = drift_event_log(runner_b)
            if not ev_b.empty:
                st.dataframe(ev_b.iloc[::-1], use_container_width=True, height=300)
            else:
                st.info('No events.')
        with cl2:
            st.markdown(f"**Proposed Event Log ({runner_p.n_alarms} Alarms / {runner_p.n_adaptations} Retrains)**")
            ev_p = drift_event_log(runner_p)
            if not ev_p.empty:
                st.dataframe(ev_p.iloc[::-1], use_container_width=True, height=300)
            else:
                st.info('No events.')
