"""Plotly figures. Each takes plain data and returns a figure."""
import numpy as np
import plotly.graph_objects as go

from ids.dashboard.theme import (AQUA, BLUE, GRID, MUTED, ORANGE, SEQUENTIAL,
                                 SURFACE, TEXT)


def _style(fig, height=300, x_title='Batch', y_title='', **layout):
    fig.update_layout(
        template='plotly_dark', height=height, paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, font=dict(color=TEXT),
        margin=dict(t=36, b=10, l=10, r=10),
        legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), **layout)
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False)
    return fig


def _line(x, y, name, colour, dash='solid'):
    return go.Scatter(x=x, y=y, name=name, mode='lines',
                      line=dict(color=colour, width=2, dash=dash))


def traffic(df):
    fig = go.Figure()
    for column, name, colour in (('predicted_benign', 'Predicted benign', BLUE),
                                 ('predicted_attack', 'Predicted attack', ORANGE)):
        fig.add_bar(x=df.batch, y=df[column], name=name,
                    marker=dict(color=colour, line=dict(color=SURFACE, width=1)))
    fig.add_trace(_line(df.batch, df.actual_attack,
                        'Actual attacks (dataset label)', MUTED, 'dot'))
    return _style(fig, y_title='Flows', barmode='stack', hovermode='x unified')


def throughput(df):
    fig = go.Figure(_line(df.batch, df.throughput, 'Flows per second', BLUE))
    return _style(fig, height=230, y_title='Flows / s', showlegend=False)


def score_histogram(scores, threshold):
    fig = go.Figure(go.Histogram(
        x=scores, xbins=dict(start=0, end=1.0001, size=0.05),
        marker=dict(color=BLUE, line=dict(color=SURFACE, width=2)),
        hovertemplate='Probability %{x}<br>%{y} flows<extra></extra>'))
    fig.add_vline(x=threshold, line=dict(color=TEXT, dash='dash'),
                  annotation_text=f'threshold {threshold:.2f}')
    fig.update_xaxes(range=[0, 1])
    return _style(fig, x_title='Predicted attack probability', y_title='Flows',
                  showlegend=False)


def score_trend(df, threshold):
    fig = go.Figure([
        _line(df.batch, df.mean_score, 'Mean probability', BLUE),
        _line(df.batch, df.p95_score, '95th percentile', ORANGE)])
    fig.add_hline(y=threshold, line=dict(color=TEXT, dash='dash'),
                  annotation_text='threshold')
    fig.update_yaxes(range=[0, 1.05])
    return _style(fig, y_title='Attack probability', hovermode='x unified')


def confusion_matrix(c):
    counts = np.array([[c['tn'], c['fp']], [c['fn'], c['tp']]])
    totals = counts.sum(axis=1, keepdims=True)
    share = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float),
                      where=totals > 0)
    names = [['TN', 'FP'], ['FN', 'TP']]
    text = [[f'<b>{names[i][j]}</b><br>{counts[i, j]:,}<br>{share[i, j]:.1%}'
             for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=share, zmin=0, zmax=1, x=['Predicted benign', 'Predicted attack'],
        y=['Actual benign', 'Actual attack'], text=text,
        texttemplate='%{text}', hoverinfo='text', colorscale=SEQUENTIAL,
        showscale=False, xgap=3, ygap=3))
    fig.update_yaxes(autorange='reversed')
    return _style(fig, height=320, x_title='')


def detection_rates(df):
    fig = go.Figure([
        _line(df.batch, df.recall, 'Recall', ORANGE),
        _line(df.batch, df.precision, 'Precision', BLUE, 'dash'),
        _line(df.batch, df.fpr, 'False positive rate', AQUA)])
    fig.update_yaxes(range=[-0.02, 1.05], tickformat='.0%')
    return _style(fig, height=320, hovermode='x unified')


def shift_timeline(df):
    fig = go.Figure(_line(df.batch, df.shift_distance, 'Shift distance', BLUE))
    for column, name, colour, symbol in (
            ('drift_alarm', 'Drift alarm', ORANGE, 'triangle-up'),
            ('retrained', 'Model retrained', AQUA, 'diamond')):
        hit = df[df[column]]
        fig.add_scatter(x=hit.batch, y=hit.shift_distance, mode='markers',
                        name=name, marker=dict(color=colour, size=11, symbol=symbol,
                                               line=dict(color=SURFACE, width=2)))
    return _style(fig, y_title='Profile shift (L2)')


def feature_ranking(df):
    df = df.sort_values('importance')
    fig = go.Figure(go.Bar(x=df.importance, y=df.feature, orientation='h',
                           marker=dict(color=BLUE)))
    return _style(fig, height=520, x_title='ExtraTrees importance')


def profile_heatmap(features, batches, z):
    fig = go.Figure(go.Heatmap(z=z, x=batches, y=features, colorscale=SEQUENTIAL,
                               colorbar=dict(title='Shift share', thickness=12)))
    fig.update_yaxes(autorange='reversed')
    return _style(fig, height=520)


def policy_comparison(tables, column, title):
    fig = go.Figure()
    for (name, df), colour in zip(tables.items(), (BLUE, ORANGE)):
        dash = 'dash' if name == 'Baseline' else 'solid'
        fig.add_trace(_line(df.batch, df[column], name, colour, dash))
    fig.update_yaxes(range=[-0.02, 1.05], tickformat='.0%')
    return _style(fig, height=270, y_title=title, hovermode='x unified')
