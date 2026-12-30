"""Small HTML and layout pieces: banner, metric row, detector cards."""
import html
import math

import streamlit as st

from ids.dashboard.data_adapter import threat_level
from ids.dashboard.theme import STATUS

_version = tuple(int(x) for x in st.__version__.split('.')[:2])
# Newer Streamlit replaced use_container_width with width='stretch'.
STRETCH = ({'width': 'stretch'} if _version >= (1, 50)
           else {'use_container_width': True})


def pct(value: float, digits: int = 1) -> str:
    if math.isnan(value):
        return 'n/a'
    if value == 1:
        return '100%'
    return f'{value * 100:.{digits}f}%'


def _banner(level: str, title: str, sub: str) -> None:
    colour = STATUS[level]
    st.markdown(
        f'<div class="soc-banner" style="border-color:{colour};'
        f'background:{colour}22"><div class="title">{html.escape(title)}</div>'
        f'<div class="sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True)


def source_chips(session) -> None:
    chips = ['⏪ REPLAY: not live network monitoring', session.source.label,
             f'Batch {session.n_done} of {session.n_total}']
    st.markdown(''.join(f'<span class="soc-chip">{html.escape(c)}</span>'
                        for c in chips), unsafe_allow_html=True)


def threat_banner(table, alert_share: float) -> None:
    if table.empty:
        _banner('idle', '⏸ READY', 'Press Play or Step to start the replay.')
        return
    last = table.iloc[-1]
    level = threat_level(last.predicted_share, alert_share)
    title = {'attack': '🔴 DDoS PREDICTED IN THIS BATCH',
             'suspicious': '🟡 SOME FLOWS FLAGGED',
             'normal': '🟢 NO ATTACK PREDICTED'}[level]
    drift = ('model retrained on this batch' if last.retrained else
             'drift alarm on this batch' if last.drift_alarm else
             'no drift alarm')
    _banner(level, title,
            f'{int(last.predicted_attack)} of {int(last.flows)} flows flagged '
            f'({last.predicted_share:.0%}; alert level {alert_share:.0%}). '
            f'Drift: {drift}.')


def metric_row(totals: dict) -> None:
    cols = st.columns(6)
    if not totals:
        values = ['–'] * 6
    else:
        values = [f"{totals['flows']:,}", f"{totals['predicted_attack']:,}",
                  pct(totals['fpr']), pct(totals['recall']),
                  totals['alarms'], totals['retrains']]
    labels = ['Flows replayed', 'Predicted attacks', 'False positive rate',
              'Recall', 'Drift alarms', 'Retrains']
    for col, label, value in zip(cols, labels, values):
        col.metric(label, value)


def detector_card(status: dict) -> None:
    text, colour = {
        'alarm': ('▲ DRIFT ALARM', STATUS['suspicious']),
        'stable': ('● STABLE', STATUS['normal']),
        'collecting': ('… FILLING WINDOW', STATUS['idle']),
        'idle': ('⏸ NOT STARTED', STATUS['idle']),
    }[status['state']]
    last = (f"last at batch {status['last_alarm']}" if status['last_alarm']
            else 'none so far')
    features = ', '.join(status['features'][:4]) or '–'
    st.markdown(
        f'<div class="soc-card"><b>{status["name"]}</b> '
        f'<span class="sub">{status["role"]}</span>'
        f'<div class="state" style="color:{colour}">{text}</div>'
        f'<div class="sub">Alarms: {status["alarms"]} ({last})<br>'
        f'Features alarming now: {html.escape(features)}</div></div>',
        unsafe_allow_html=True)
