"""Live streaming IDS monitor — improved dashboard.

Run with:
    streamlit run ids/dashboard/app.py

Or from the project root:
    python -m streamlit run ids/dashboard/app.py

The runner lives in ``ids.experiments.streaming``, which advances one batch per
``step()``; this module only drives it and renders state.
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

_default_data_dir = str(_project_root / 'ids' / 'data')
_default_cache_dir = str(_project_root / 'ids' / 'data' / '.cache')

from ids.experiments.streaming import StreamConfig, StreamRunner  # noqa: E402

# ---------------------------------------------------------------------------
# Page config & theme constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title='DDoS Online IDS Monitor',
    page_icon='🚨',
    layout='wide',
    initial_sidebar_state='expanded',
)

COLORS = {
    'proposed':  '#126E54',
    'baseline':  '#B75A1C',
    'accuracy':  '#1454AE',
    'f1':        '#6C3DB5',
    'recall':    '#0D9488',
    'precision': '#D97706',
    'attack':    '#DC2626',
}

# ---------------------------------------------------------------------------
# Helpers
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
        'detection_delay':  h.detection_delay,
        'is_tp':            h.is_true_positive,
        'is_fp':            h.is_false_positive,
    } for h in runner.history])


def _fingerprint(cfg: StreamConfig) -> tuple:
    return (cfg.data_dir, cfg.mode, cfg.batch_size, cfg.warmup_batches,
            cfg.max_rows, cfg.kswin_alpha, cfg.kswin_window,
            cfg.kswin_stat, cfg.persistence, cfg.cooldown,
            cfg.detector_type, cfg.adwin_delta,
            tuple(cfg.true_drift_batches), cfg.cache_dir)


def ensure_runner(cfg: StreamConfig, key: str = 'runner') -> StreamRunner:
    fp = _fingerprint(cfg)
    if st.session_state.get(f'fp_{key}') != fp:
        with st.spinner('Loading data & fitting initial model…'):
            try:
                st.session_state[key] = StreamRunner(cfg)
            except Exception as exc:
                st.error(f'Could not start stream: {exc}')
                st.stop()
        st.session_state[f'fp_{key}'] = fp
        st.session_state['playing'] = False
    return st.session_state[key]


def _alarm_vlines(fig: go.Figure, df: pd.DataFrame,
                  color: str = COLORS['attack'],
                  width: float = 0.8, opacity: float = 0.25) -> None:
    for b in df[df.drift].batch:
        fig.add_vline(x=b, line_color=color, line_width=width, opacity=opacity)


def _adapt_vlines(fig: go.Figure, df: pd.DataFrame,
                  color: str = COLORS['proposed'], opacity: float = 0.5) -> None:
    for b in df[df.adapted].batch:
        fig.add_vline(x=b, line_color=color, line_dash='dot', opacity=opacity)


def _layout(fig: go.Figure, height: int = 300, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(t=10, b=10, l=0, r=0),
        hovermode='x unified',
        legend=dict(orientation='h', y=1.15, x=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(gridcolor='rgba(128,128,128,0.15)', title='batch'),
        yaxis=dict(gridcolor='rgba(128,128,128,0.15)'),
        **kwargs,
    )
    return fig


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def chart_detection(df: pd.DataFrame, adapt_color: str) -> go.Figure:
    cum_acc = df.accuracy.expanding().mean()
    cum_f1  = df.f1.expanding().mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.accuracy,
                             name='accuracy (batch)', mode='lines+markers',
                             line=dict(color=COLORS['accuracy'], width=1.5),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=df.batch, y=cum_acc,
                             name='accuracy (cumul.)', mode='lines',
                             line=dict(color=COLORS['accuracy'], dash='dot', width=2)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.f1,
                             name='F1 (batch)', mode='lines',
                             line=dict(color=COLORS['f1'], width=1.5)))
    fig.add_trace(go.Scatter(x=df.batch, y=cum_f1,
                             name='F1 (cumul.)', mode='lines',
                             line=dict(color=COLORS['f1'], dash='dot', width=2)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.recall,
                             name='recall', mode='lines',
                             line=dict(color=COLORS['recall'], width=1)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.attack_rate,
                             name='attack rate', mode='lines',
                             line=dict(color=COLORS['attack'], width=1)))
    _alarm_vlines(fig, df)
    _adapt_vlines(fig, df, color=adapt_color)
    _layout(fig, height=340, yaxis_title='score / rate')
    return fig


def chart_precision_recall(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.precision, name='precision',
                             mode='lines+markers',
                             line=dict(color=COLORS['precision'], width=1.5),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=df.batch, y=df.recall, name='recall',
                             mode='lines+markers',
                             line=dict(color=COLORS['recall'], width=1.5),
                             marker=dict(size=4)))
    _layout(fig, height=260, yaxis_title='score')
    return fig


def chart_profile_distance(df: pd.DataFrame, adapt_color: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.profile_distance,
                             name='L2 profile distance',
                             mode='lines+markers',
                             line=dict(color=COLORS['attack'], width=1.5),
                             fill='tozeroy',
                             fillcolor='rgba(220,38,38,0.08)',
                             marker=dict(size=4)))
    _alarm_vlines(fig, df)
    _adapt_vlines(fig, df, color=adapt_color)
    _layout(fig, height=260, yaxis_title='L2 distance')
    return fig


def chart_throughput(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.batch, y=df.throughput,
                             name='flows/s', mode='lines', fill='tozeroy',
                             line=dict(color='#6C3DB5'),
                             fillcolor='rgba(108,61,181,0.08)'))
    fig.add_trace(go.Scatter(x=df.batch, y=df.batch_ms,
                             name='batch ms', mode='lines',
                             line=dict(color='#D97706', dash='dot'),
                             yaxis='y2'))
    _layout(fig, height=220, yaxis_title='flows / s',
            yaxis2=dict(title='ms', overlaying='y', side='right',
                        gridcolor='rgba(0,0,0,0)'))
    return fig


def chart_heatmap(runner: StreamRunner) -> go.Figure:
    profiles = np.array([h.profile for h in runner.history])
    labels = [n[:28] for n in runner.selected_features]
    fig = go.Figure(go.Heatmap(
        z=profiles.T,
        x=[h.batch for h in runner.history],
        y=labels,
        colorscale='Blues',
        colorbar=dict(title='weight', thickness=12),
    ))
    fig.update_layout(
        height=420, margin=dict(t=10, b=10, l=0, r=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title='batch', yaxis=dict(tickfont=dict(size=9)),
    )
    return fig


def chart_compare(df_b: pd.DataFrame, df_p: pd.DataFrame,
                  col: str, title: str) -> go.Figure:
    fig = go.Figure()
    if not df_b.empty:
        fig.add_trace(go.Scatter(
            x=df_b.batch, y=df_b[col].expanding().mean(),
            name='baseline (cumul.)', mode='lines',
            line=dict(color=COLORS['baseline'], width=2)))
    if not df_p.empty:
        fig.add_trace(go.Scatter(
            x=df_p.batch, y=df_p[col].expanding().mean(),
            name='proposed (cumul.)', mode='lines',
            line=dict(color=COLORS['proposed'], width=2)))
    _layout(fig, height=240, yaxis_title=title)
    return fig


def drift_event_log(runner: StreamRunner) -> pd.DataFrame:
    rows = []
    for h in runner.history:
        if h.drift_detected:
            feat_names = [runner.selected_features[i]
                          for i in h.drift_features
                          if i < len(runner.selected_features)]
            status = ('✅ adapted' if h.adapted
                      else ('⚠️ confirmed' if h.confirmed else '🔴 alarm'))
            tp_fp = ('TP' if h.is_true_positive
                     else ('FP' if h.is_false_positive else '—'))
            rows.append({
                'batch':             h.batch,
                'type':              status,
                'TP/FP':             tp_fp,
                'delay (batches)':   h.detection_delay,
                'features_triggered': ', '.join(feat_names) if feat_names else '—',
                'profile_distance':  round(h.profile_distance, 4),
                'accuracy_at_alarm': round(h.accuracy, 4),
            })
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['batch', 'type', 'TP/FP', 'delay (batches)',
                 'features_triggered', 'profile_distance', 'accuracy_at_alarm'])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title('🚨 DDoS IDS Monitor')

dashboard_mode = st.sidebar.radio(
    'Dashboard mode',
    ['Single stream', 'Baseline vs Proposed'],
    help='Single stream: tune one mode. '
         'Baseline vs Proposed: run both simultaneously for comparison.',
)

st.sidebar.divider()
st.sidebar.markdown('**Data & caching**')

data_dir = st.sidebar.text_input(
    'Data directory', value=_default_data_dir,
    help='Path to folder containing CIC-DDoS2019 CSV files (or synthetic_ddos.csv).'
)
st.session_state['data_dir'] = data_dir

use_cache = st.sidebar.checkbox(
    'Cache feature reducer', value=True,
    help='Saves the ExtraTreesClassifier result to disk. '
         'Skips the 30-60 min fit on subsequent runs.')
cache_dir = _default_cache_dir if use_cache else None

st.sidebar.divider()
st.sidebar.markdown('**Detector**')
detector_type = st.sidebar.selectbox(
    'Drift detector', ['kswin', 'adwin'],
    help='KSWIN: Kolmogorov-Smirnov Windowing (default). '
         'ADWIN: Adaptive Windowing — more sensitive to abrupt shifts.')

st.sidebar.markdown('**Ground-truth drift batches** *(optional)*')
gt_input = st.sidebar.text_input(
    'True drift batch indices',
    value='',
    placeholder='e.g. 9,22  (leave blank to disable)',
    help='Comma-separated batch indices where concept drift truly occurs. '
         'Used to compute detection delay and false positive rate.'
)
true_drift_batches = []
if gt_input.strip():
    try:
        true_drift_batches = [int(x.strip()) for x in gt_input.split(',') if x.strip()]
    except ValueError:
        st.sidebar.error('Invalid format — use comma-separated integers, e.g. 9,22')

drift_tolerance = st.sidebar.slider(
    'TP tolerance (batches)', 1, 15, 5,
    help='An alarm within this many batches after a true drift point counts as TP.'
) if true_drift_batches else 5

st.sidebar.divider()


def build_config(mode: str = 'proposed') -> StreamConfig:
    c1, c2 = st.sidebar.columns(2)
    batch_size = c1.number_input('Batch size', 50, 2000, 250, 50,      key=f'bs_{mode}')
    warmup     = c2.number_input('Warmup batches', 1, 40, 4,           key=f'wu_{mode}')
    max_rows   = c1.number_input('Max rows', 1000, 60000, 10000, 1000, key=f'mr_{mode}')

    if mode == 'proposed':
        c3, c4 = st.sidebar.columns(2)
        alpha       = c3.slider('KSWIN α',          0.001, 0.2, 0.05, 0.005, key=f'al_{mode}')
        window      = c4.slider('KSWIN window',     4, 60, 12,                key=f'win_{mode}')
        stat        = c3.slider('KSWIN stat',       2, 30, 4,                 key=f'st_{mode}')
        persistence = c4.slider('Persistence',      1, 10, 3,                 key=f'pe_{mode}')
        cooldown    = c3.slider('Cooldown',         0, 20, 5,                 key=f'co_{mode}')
        adwin_delta = c4.slider('ADWIN delta (log)', -4, -1, -3,              key=f'ad_{mode}')
    else:
        alpha, window, stat, persistence, cooldown, adwin_delta = \
            0.05, 12, 4, 1, 0, -3

    return StreamConfig(
        data_dir=data_dir,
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
        adwin_delta=10 ** adwin_delta,
        true_drift_batches=true_drift_batches,
        drift_tolerance=drift_tolerance,
        cache_dir=cache_dir,
    )


if dashboard_mode == 'Single stream':
    adapt_mode = st.sidebar.selectbox(
        'Adaptation policy', ['proposed', 'baseline'],
        help='proposed = adapt only after persistent drift; '
             'baseline = adapt on every alarm.',
    )
    st.sidebar.divider()
    cfg = build_config(mode=adapt_mode)
else:
    st.sidebar.markdown('**Shared hyper-parameters**')
    cfg_p = build_config(mode='proposed')
    cfg_b = build_config(mode='baseline')

step_n = st.sidebar.slider('Batches per tick', 1, 20, 1)
delay  = st.sidebar.slider('Delay per tick (s)', 0.0, 2.0, 0.1, 0.05)

st.sidebar.divider()

col_play, col_step = st.sidebar.columns(2)

if col_play.button(
        'Pause' if st.session_state.get('playing') else '▶ Play',
        use_container_width=True):
    st.session_state.playing = not st.session_state.get('playing', False)
    if st.session_state.playing:
        st.session_state.pending = st.session_state.get('pending', 0) + step_n

if col_step.button('Step ›', use_container_width=True):
    st.session_state.pending = st.session_state.get('pending', 0) + step_n

if st.sidebar.button('↺ Reset stream', use_container_width=True):
    for k in ('runner', 'runner_b', 'runner_p',
               'fp_runner', 'fp_runner_b', 'fp_runner_p', 'playing', 'pending'):
        st.session_state.pop(k, None)
    st.rerun()

# ---------------------------------------------------------------------------
# Runner setup
# ---------------------------------------------------------------------------

if dashboard_mode == 'Single stream':
    runner = ensure_runner(cfg, key='runner')
    adapt_color = COLORS[adapt_mode]
else:
    runner_p = ensure_runner(cfg_p, key='runner_p')
    runner_b = ensure_runner(cfg_b, key='runner_b')

# ---------------------------------------------------------------------------
# Advance stream
# ---------------------------------------------------------------------------

to_advance = st.session_state.pop('pending', 0)
if st.session_state.get('playing'):
    to_advance += step_n

if to_advance:
    if dashboard_mode == 'Single stream':
        for _ in range(int(to_advance)):
            if runner.done:
                break
            runner.step()
    else:
        for _ in range(int(to_advance)):
            if not runner_p.done:
                runner_p.step()
            if not runner_b.done:
                runner_b.step()
    if st.session_state.get('playing'):
        time.sleep(delay)
    st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title('🚨 Online DDoS Intrusion Detection — Live Monitor')

if dashboard_mode == 'Single stream':
    if runner.schema_warning:
        msg = runner.schema_warning
        st.warning('⚠️ Schema mismatch: ' + (msg[:220] + '…' if len(msg) > 220 else msg))
else:
    warn = runner_p.schema_warning
    if warn:
        st.warning('⚠️ Schema mismatch: ' + (warn[:220] + '…' if len(warn) > 220 else warn))

# ===========================================================================
# ── SINGLE STREAM MODE ──────────────────────────────────────────────────────
# ===========================================================================

if dashboard_mode == 'Single stream':
    df = frame(runner)
    last = df.iloc[-1] if not df.empty else None
    summary = runner.summary()
    dq = summary.get('drift_quality', {})

    # ---- KPI row -----------------------------------------------------------
    k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
    if last is not None:
        k1.metric('Batch',       f"{int(last['batch'])} / {runner.n_batches - 1}")
        k2.metric('Flows seen',  f"{int(last['samples']):,}")
        k3.metric('Accuracy',    f"{last['accuracy']:.3f}")
        k4.metric('F1',          f"{last['f1']:.3f}")
        k5.metric('Recall',      f"{last['recall']:.3f}")
    else:
        for k in (k1, k2, k3, k4, k5):
            k.metric('—', '—')
    k6.metric('Drift alarms', runner.n_alarms)
    k7.metric('Adaptations', runner.n_adaptations,
              delta=f"{runner.n_adaptations} of {runner.n_alarms}",
              delta_color='inverse' if runner.n_alarms else 'off')
    if dq:
        mean_delay = dq.get('mean_detection_delay_batches')
        k8.metric('Avg detect delay',
                  f"{mean_delay:.1f} b" if mean_delay is not None else '—')
    else:
        k8.metric('Detector', detector_type.upper())

    if runner.done:
        st.success('✅ Stream complete. Press **↺ Reset stream** to replay.')
    elif not df.empty:
        st.caption(
            f"mode: **{cfg.label}** · detector: **{detector_type.upper()}** · "
            f"avg latency {df['batch_ms'].mean():.1f} ms/batch · "
            f"{df['throughput'].mean():,.0f} flows/s"
        )

    st.divider()

    if df.empty:
        st.info('Press **▶ Play** or **Step ›** in the sidebar to start.')
        st.stop()

    # ---- Tabs --------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        '📈 Detection',
        '🎯 Precision/Recall',
        '🌊 Drift Signal',
        '🔥 Feature Heatmap',
        '📋 Event Log',
        '🔬 Drift Quality',
    ])

    with tab1:
        st.subheader('Detection performance per batch')
        st.plotly_chart(chart_detection(df, adapt_color), use_container_width=True)
        st.caption(
            '🔴 faint lines = KSWIN/ADWIN alarm · '
            f'coloured dotted lines = adaptation event')
        st.subheader('Throughput & latency')
        st.plotly_chart(chart_throughput(df), use_container_width=True)

    with tab2:
        st.subheader('Precision vs Recall over batches')
        st.plotly_chart(chart_precision_recall(df), use_container_width=True)
        if summary:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric('Mean accuracy',  f"{summary['mean_accuracy']:.4f}")
            s2.metric('Mean F1',        f"{summary['mean_f1']:.4f}")
            s3.metric('Mean precision', f"{summary['mean_precision']:.4f}")
            s4.metric('Mean recall',    f"{summary['mean_recall']:.4f}")

    with tab3:
        st.subheader('Concept drift signal (UME_CDD profile distance)')
        st.plotly_chart(chart_profile_distance(df, adapt_color),
                        use_container_width=True)
        st.caption('Each point is the L2 distance between consecutive '
                   'feature-importance profiles. Spikes indicate concept shift.')

    with tab4:
        st.subheader('Feature importance profile (UME_CDD signal)')
        st.plotly_chart(chart_heatmap(runner), use_container_width=True)
        st.caption('Colour intensity = normalized feature importance weight. '
                   'Column shifts show which features drove the drift signal.')

    with tab5:
        st.subheader('Drift event log')
        ev = drift_event_log(runner)
        if ev.empty:
            st.info('No drift alarms fired yet.')
        else:
            st.dataframe(ev, use_container_width=True, height=320)

        st.subheader('Recent batches (last 15)')
        view = df.tail(15).copy()
        view['state'] = np.where(view.adapted, '✅ adapted',
                                 np.where(view.drift, '🔴 alarm', '🟢 stable'))
        st.dataframe(
            view[['batch', 'samples', 'accuracy', 'precision', 'recall',
                  'f1', 'attack_rate', 'mean_ddos_score',
                  'profile_distance', 'batch_ms', 'state']].round(4).iloc[::-1],
            use_container_width=True, height=340,
            column_config={
                'accuracy':  st.column_config.ProgressColumn(
                    'accuracy',  min_value=0.0, max_value=1.0),
                'f1':        st.column_config.ProgressColumn(
                    'F1',        min_value=0.0, max_value=1.0),
                'recall':    st.column_config.ProgressColumn(
                    'recall',    min_value=0.0, max_value=1.0),
                'precision': st.column_config.ProgressColumn(
                    'precision', min_value=0.0, max_value=1.0),
                'state': st.column_config.TextColumn('state'),
            },
        )

        if not df.empty:
            st.divider()
            col_csv, col_json = st.columns(2)
            col_csv.download_button(
                '⬇️ Download results CSV',
                data=df.to_csv(index=False).encode(),
                file_name='ids_results.csv',
                mime='text/csv',
                use_container_width=True,
            )
            col_json.download_button(
                '⬇️ Download summary JSON',
                data=json.dumps(runner.summary(), indent=2, default=str).encode(),
                file_name='ids_summary.json',
                mime='application/json',
                use_container_width=True,
            )

    with tab6:
        st.subheader('Drift detector quality metrics')
        if not dq:
            st.info(
                'No ground-truth drift batches set. '
                'Enter known drift batch indices in the sidebar under '
                '**Ground-truth drift batches** to enable FPR, detection delay, '
                'and drift precision/recall.')
        else:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric('Drift alarms',     dq.get('n_alarms', 0))
            d2.metric('True positives',   dq.get('true_positives', 0))
            d3.metric('False positives',  dq.get('false_positives', 0))
            mean_delay = dq.get('mean_detection_delay_batches')
            d4.metric('Mean delay (batches)',
                      f"{mean_delay:.1f}" if mean_delay is not None else '—')

            d5, d6, d7, _ = st.columns(4)
            d5.metric('Drift precision', f"{dq.get('drift_precision', 0):.4f}")
            d6.metric('Drift recall',    f"{dq.get('drift_recall', 0):.4f}")
            d7.metric('False positive rate', f"{dq.get('false_positive_rate', 0):.4f}")

            st.caption(
                'TP = alarm within the tolerance window after a true drift point. '
                'FP = alarm with no nearby true drift event.'
            )

        # Model checkpoint
        st.divider()
        st.subheader('Model checkpoint')
        ckpt_col1, ckpt_col2 = st.columns(2)
        ckpt_path = ckpt_col1.text_input(
            'Checkpoint path',
            value=str(_project_root / 'ids' / 'data' / '.cache' / 'model_ckpt.pkl'),
            key='ckpt_path',
        )
        if ckpt_col1.button('💾 Save checkpoint', use_container_width=True):
            try:
                runner.save_checkpoint(ckpt_path)
                st.success(f'Saved to `{ckpt_path}`')
            except Exception as e:
                st.error(str(e))
        if ckpt_col2.button('📂 Load checkpoint', use_container_width=True):
            try:
                runner.load_checkpoint(ckpt_path)
                st.success(f'Loaded from `{ckpt_path}`')
            except Exception as e:
                st.error(str(e))


# ===========================================================================
# ── COMPARISON MODE ─────────────────────────────────────────────────────────
# ===========================================================================

else:
    df_p = frame(runner_p)
    df_b = frame(runner_b)

    # ---- KPI comparison row ------------------------------------------------
    c_label, c_b, c_p = st.columns([1, 2, 2])
    c_label.markdown('&nbsp;', unsafe_allow_html=True)
    c_b.markdown(f'### <span style="color:{COLORS["baseline"]}">Baseline</span>',
                 unsafe_allow_html=True)
    c_p.markdown(f'### <span style="color:{COLORS["proposed"]}">Proposed</span>',
                 unsafe_allow_html=True)

    for label, col, fmt in [
        ('Mean accuracy', 'accuracy', '{:.4f}'),
        ('Mean F1',       'f1',       '{:.4f}'),
        ('Mean recall',   'recall',   '{:.4f}'),
    ]:
        cl, cb, cp = st.columns([1, 2, 2])
        cl.markdown(f'**{label}**')
        bv = df_b[col].mean() if not df_b.empty else 0.0
        pv = df_p[col].mean() if not df_p.empty else 0.0
        cb.metric(label, fmt.format(bv), label_visibility='collapsed')
        cp.metric(label, fmt.format(pv),
                  delta=f'{pv - bv:+.4f}', label_visibility='collapsed')

    cl, cb, cp = st.columns([1, 2, 2])
    cl.markdown('**Drift alarms**')
    cb.metric('Alarms',       runner_b.n_alarms, label_visibility='collapsed')
    cp.metric('Alarms',       runner_p.n_alarms, label_visibility='collapsed')

    cl, cb, cp = st.columns([1, 2, 2])
    cl.markdown('**Adaptations**')
    cb.metric('Adaptations',  runner_b.n_adaptations, label_visibility='collapsed')
    cp.metric('Adaptations',  runner_p.n_adaptations,
              delta=f'{runner_p.n_adaptations - runner_b.n_adaptations:+d} vs baseline',
              delta_color='inverse' if runner_b.n_alarms else 'off',
              label_visibility='collapsed')

    if runner_p.done or runner_b.done:
        st.success('✅ At least one stream is complete.')

    st.divider()

    if df_p.empty and df_b.empty:
        st.info('Press **▶ Play** or **Step ›** in the sidebar to start.')
        st.stop()

    tab_c1, tab_c2, tab_c3, tab_c4 = st.tabs([
        '📈 Accuracy & F1', '🌊 Drift Signal',
        '🔥 Feature Heatmaps', '📋 Event Logs & Export',
    ])

    with tab_c1:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader('Cumulative accuracy')
            st.plotly_chart(chart_compare(df_b, df_p, 'accuracy', 'accuracy'),
                            use_container_width=True)
        with r2:
            st.subheader('Cumulative F1')
            st.plotly_chart(chart_compare(df_b, df_p, 'f1', 'F1'),
                            use_container_width=True)
        r3, r4 = st.columns(2)
        with r3:
            st.subheader('Baseline — per-batch detection')
            if not df_b.empty:
                st.plotly_chart(chart_detection(df_b, COLORS['baseline']),
                                use_container_width=True)
        with r4:
            st.subheader('Proposed — per-batch detection')
            if not df_p.empty:
                st.plotly_chart(chart_detection(df_p, COLORS['proposed']),
                                use_container_width=True)

    with tab_c2:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader('Baseline — profile distance')
            if not df_b.empty:
                st.plotly_chart(chart_profile_distance(df_b, COLORS['baseline']),
                                use_container_width=True)
        with r2:
            st.subheader('Proposed — profile distance')
            if not df_p.empty:
                st.plotly_chart(chart_profile_distance(df_p, COLORS['proposed']),
                                use_container_width=True)

    with tab_c3:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader('Baseline feature heatmap')
            if runner_b.history:
                st.plotly_chart(chart_heatmap(runner_b), use_container_width=True)
        with r2:
            st.subheader('Proposed feature heatmap')
            if runner_p.history:
                st.plotly_chart(chart_heatmap(runner_p), use_container_width=True)

    with tab_c4:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader('Baseline event log')
            ev_b = drift_event_log(runner_b)
            st.dataframe(ev_b, use_container_width=True, height=300) \
                if not ev_b.empty else st.info('No alarms yet.')
        with r2:
            st.subheader('Proposed event log')
            ev_p = drift_event_log(runner_p)
            st.dataframe(ev_p, use_container_width=True, height=300) \
                if not ev_p.empty else st.info('No alarms yet.')

        if not df_b.empty or not df_p.empty:
            st.divider()
            col_b, col_p = st.columns(2)
            if not df_b.empty:
                col_b.download_button(
                    '⬇️ Baseline CSV', data=df_b.to_csv(index=False).encode(),
                    file_name='baseline_results.csv', mime='text/csv',
                    use_container_width=True)
            if not df_p.empty:
                col_p.download_button(
                    '⬇️ Proposed CSV', data=df_p.to_csv(index=False).encode(),
                    file_name='proposed_results.csv', mime='text/csv',
                    use_container_width=True)
