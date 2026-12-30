"""Module 2: SOC dashboard for the DDoS online IDS.

Run from the repository root:
    streamlit run ids/dashboard/app.py
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ids.dashboard import charts, components as ui, export  # noqa: E402
from ids.dashboard.data_adapter import (PRESETS, ReplaySession, Settings,  # noqa: E402
                                        describe_source)
from ids.dashboard.theme import apply_theme  # noqa: E402

CUSTOM = 'Custom path'


def log(action: str, detail: str = '') -> None:
    st.session_state.setdefault('audit', []).append({
        'time_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
        'action': action, 'detail': detail})


def set_playing(value: bool) -> None:
    st.session_state.playing = value
    log('Play' if value else 'Pause')


def request_steps(n: int, label: str) -> None:
    st.session_state.pending = n
    st.session_state.playing = False
    log(label)


def reset_replay() -> None:
    for key in ('session', 'comparison', 'playing', 'pending'):
        st.session_state.pop(key, None)
    log('Reset replay')


def chart(fig, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, **ui.STRETCH)


def sidebar_settings():
    bar = st.sidebar
    bar.header('🛡️ SOC controls')
    choice = bar.selectbox('Dataset', [*PRESETS, CUSTOM])
    path = (bar.text_input('File or folder path') if choice == CUSTOM
            else str(PRESETS[choice]))

    threshold = bar.slider('Detection threshold', 0.05, 0.95, 0.70, 0.05,
                           help='A flow is flagged when its attack probability '
                                'is at least this. Updates results instantly.')
    alert_share = bar.slider('Alert when flagged share reaches', 0.05, 0.95,
                             0.40, 0.05)

    with bar.expander('Drift and model settings'):
        st.caption('Changing any of these restarts the replay.')
        policy = st.selectbox(
            'Retraining policy', ['proposed', 'baseline'],
            format_func={'proposed': 'Proposed (confirm before retraining)',
                         'baseline': 'Baseline (retrain on every alarm)'}.get)
        detector = st.selectbox('Detector that drives retraining',
                                ['kswin', 'adwin'], format_func=str.upper)
        batch = st.number_input('Batch size', 50, 5000, 250, 50)
        warmup = st.number_input('Warm-up batches', 1, 40, 4)
        max_rows = st.number_input('Maximum rows', 1000, 200000, 10000, 1000)
        persistence = st.slider('Persistence (batches)', 1, 8, 3)
        cooldown = st.slider('Cooldown (batches)', 0, 15, 5)
        alpha = st.slider('KSWIN alpha', 0.005, 0.20, 0.05, 0.005)
        window = st.slider('KSWIN window (batches)', 6, 30, 12)

    for key, value, name in (('threshold', threshold, 'Threshold changed'),
                             ('alert_share', alert_share, 'Alert level changed')):
        if st.session_state.get(key, value) != value:
            log(name, f'{st.session_state[key]:.2f} -> {value:.2f}')
        st.session_state[key] = value

    settings = Settings(path=path, policy=policy, detector=detector,
                        batch_size=int(batch), warmup=int(warmup),
                        max_rows=int(max_rows), persistence=persistence,
                        cooldown=cooldown, kswin_alpha=alpha,
                        kswin_window=window)
    return settings, threshold, alert_share


def get_session(settings: Settings) -> ReplaySession:
    session = st.session_state.get('session')
    if session is None or session.settings != settings:
        try:
            with st.spinner('Loading data and training on the warm-up rows…'):
                session = ReplaySession(settings)
        except Exception as exc:  # show any loading problem, never fake data
            st.error(f'Could not start the replay: {exc}')
            st.stop()
        st.session_state.session = session
        st.session_state.playing = False
        st.session_state.pop('comparison', None)
        log('Dataset loaded', session.source.label)
    return session


def playback_controls(session: ReplaySession) -> int:
    bar = st.sidebar
    bar.subheader('Replay')
    per_tick = bar.slider('Batches per tick', 1, 10, 1)
    playing = st.session_state.get('playing', False)
    a, b = bar.columns(2)
    a.button('⏸ Pause' if playing else '▶ Play', on_click=set_playing,
             args=(not playing,), disabled=session.done, **ui.STRETCH)
    b.button('Step ›', on_click=request_steps, args=(per_tick, 'Step'),
             disabled=session.done, **ui.STRETCH)
    a.button('Run to end', on_click=request_steps,
             args=(session.n_total, 'Run to end'), disabled=session.done,
             **ui.STRETCH)
    b.button('↺ Reset', on_click=reset_replay, **ui.STRETCH)
    return per_tick


def overview_tab(session, table, threshold):
    st.subheader('Traffic by batch')
    chart(charts.traffic(table), 'traffic')
    st.subheader('Attack probability')
    left, right = st.columns(2)
    with left:
        st.caption('Latest batch')
        chart(charts.score_histogram(session.scores[-1], threshold), 'histogram')
    with right:
        st.caption('Across the replay')
        chart(charts.score_trend(table, threshold), 'trend')
    with st.expander('Processing speed of this computer'):
        chart(charts.throughput(table), 'throughput')


def detection_tab(table, totals, threshold):
    left, right = st.columns([2, 3])
    with left:
        st.subheader('Confusion matrix')
        chart(charts.confusion_matrix(totals), 'confusion')
        st.caption(f'All replayed flows at threshold {threshold:.2f}. '
                   'Percentages are within each actual class.')
    with right:
        st.subheader('Rates by batch')
        chart(charts.detection_rates(table), 'rates')
    a, b, c = st.columns(3)
    a.metric('Accuracy', ui.pct(totals['accuracy'], 2))
    b.metric('Precision', ui.pct(totals['precision'], 2))
    c.metric('F1 score', ui.pct(totals['f1'], 2))


def drift_tab(session, table):
    for col, name in zip(st.columns(2), ('kswin', 'adwin')):
        with col:
            ui.detector_card(session.detector_status(name))
    st.subheader('Feature-profile shift')
    chart(charts.shift_timeline(table), 'shift')
    st.caption('The drift signal is built by the streaming module from feature '
               'mean shifts and correlation with the true labels, so it is not '
               'unsupervised. KSWIN alarms can differ between runs because it '
               'samples at random.')


def feature_tab(session):
    left, right = st.columns(2)
    with left:
        st.subheader('Top-20 feature importance')
        ranking = session.feature_ranking()
        if ranking.empty:
            st.info('The saved feature selector was not found.')
        else:
            chart(charts.feature_ranking(ranking), 'ranking')
            st.caption('ExtraTrees, fitted once on all loaded rows, including '
                       'rows replayed later.')
    with right:
        st.subheader('Feature shift over time')
        chart(charts.profile_heatmap(*session.profile_matrix()), 'heatmap')
        st.caption('Each column is one batch. Lighter means that feature '
                   'accounts for more of the shift.')


def alerts_tab(session, table, threshold, alert_share):
    st.subheader('Recent alerts')
    alerts = session.alerts(threshold, alert_share)
    if alerts.empty:
        st.info('No alerts so far.')
    else:
        st.dataframe(alerts.head(100), hide_index=True, **ui.STRETCH)
    st.subheader('Audit log')
    audit = pd.DataFrame(st.session_state.get('audit', []),
                         columns=['time_utc', 'action', 'detail'])
    st.dataframe(audit.iloc[::-1], hide_index=True, **ui.STRETCH)

    st.subheader('Export results')
    st.caption(export.DISCLAIMER)
    cols = st.columns(4)
    for col, label, data, name, mime in (
            (cols[0], 'Batch results (CSV)', export.to_csv(
                table.assign(data_source=session.source.label,
                             threshold=threshold)),
             'ids_batch_results.csv', 'text/csv'),
            (cols[1], 'Alerts (CSV)', export.to_csv(alerts),
             'ids_alerts.csv', 'text/csv'),
            (cols[2], 'Audit log (CSV)', export.to_csv(audit),
             'ids_audit_log.csv', 'text/csv'),
            (cols[3], 'Summary (JSON)', export.summary_json(
                session, threshold, alert_share),
             'ids_summary.json', 'application/json')):
        col.download_button(label, data=data, file_name=name, mime=mime,
                            on_click=log, args=('Export', name), **ui.STRETCH)


def compare_tab(session, threshold):
    st.subheader('Baseline and proposed retraining')
    st.caption('Replays the whole dataset once with each policy.')
    if st.button('Run comparison'):
        with st.spinner('Running both policies…'):
            results = {}
            for policy in ('proposed', 'baseline'):
                run = ReplaySession(replace(session.settings, policy=policy))
                run.run_to_end()
                results[policy.title()] = run
        st.session_state.comparison = results
        log('Comparison run', session.source.label)
    results = st.session_state.get('comparison')
    if not results:
        return
    tables = {name: run.table(threshold) for name, run in results.items()}
    summary = []
    for name, run in results.items():
        t = run.totals(threshold)
        summary.append({'Policy': name, 'Accuracy': ui.pct(t['accuracy'], 2),
                        'F1': ui.pct(t['f1'], 2),
                        'False positive rate': ui.pct(t['fpr'], 2),
                        'Drift alarms': t['alarms'], 'Retrains': t['retrains']})
    st.dataframe(pd.DataFrame(summary), hide_index=True, **ui.STRETCH)
    left, right = st.columns(2)
    with left:
        chart(charts.policy_comparison(tables, 'f1', 'F1 score'), 'cmp_f1')
    with right:
        chart(charts.policy_comparison(tables, 'fpr', 'False positive rate'),
              'cmp_fpr')
    st.caption('KSWIN samples at random, so part of any difference between the '
               'two runs is chance.')


def main() -> None:
    st.set_page_config(page_title='DDoS IDS SOC Dashboard', page_icon='🛡️',
                       layout='wide')
    apply_theme()
    settings, threshold, alert_share = sidebar_settings()
    source = describe_source(settings.path)
    if not settings.path or not source.available:
        st.title('DDoS Intrusion Detection: SOC Dashboard')
        st.warning(source.problem if settings.path else 'Enter a data path.')
        st.stop()

    session = get_session(settings)
    pending = st.session_state.pop('pending', 0)
    if pending:
        session.advance(pending)
    if session.done:
        st.session_state.playing = False
    per_tick = playback_controls(session)

    st.title('DDoS Intrusion Detection: SOC Dashboard')
    ui.source_chips(session)
    if session.runner.schema_warning:
        with st.expander('⚠️ This dataset lacks some CIC-DDoS2019 features'):
            st.write(session.runner.schema_warning)

    table = session.table(threshold)
    totals = session.totals(threshold)
    ui.threat_banner(table, alert_share)
    ui.metric_row(totals)

    names = ['Overview', 'Detection', 'Concept drift', 'Features',
             'Alerts and export', 'Compare']
    tabs = st.tabs(names)
    if table.empty:
        for tab in tabs:
            with tab:
                st.info('No batches replayed yet.')
    else:
        with tabs[0]:
            overview_tab(session, table, threshold)
        with tabs[1]:
            detection_tab(table, totals, threshold)
        with tabs[2]:
            drift_tab(session, table)
        with tabs[3]:
            feature_tab(session)
        with tabs[4]:
            alerts_tab(session, table, threshold, alert_share)
        with tabs[5]:
            compare_tab(session, threshold)

    if st.session_state.get('playing'):
        time.sleep(0.4)
        session.advance(per_tick)
        st.rerun()


main()
