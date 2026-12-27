"""
Module 2 — SOC Dashboard UI, Visualization and Integration (numpy-only)
Group 4 | DDoS-Specific Online IDS with Explainable Concept Drift
Member: Amrutha Sivani T.B (PTA23CC015)

Terminal-based SOC dashboard shell (no streamlit dependency).
Shows live detection results, drift signals, adaptation events,
and exports an HTML report for the presentation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np


class TerminalDashboard:
    """
    Text-based SOC dashboard for the December presentation.
    Renders live metrics, threat banner, drift signal, and audit log.
    """

    def __init__(self, width: int = 78):
        self.width = width
        self.rows: list[dict] = []
        self.alerts: list[dict] = []
        self.adaptations: int = 0
        self.drift_events: int = 0
        self.total_batches: int = 0
        self.correct: int = 0
        self.total: int = 0

    def _hr(self, ch: str = "=") -> str:
        return ch * self.width

    def _center(self, text: str) -> str:
        return text.center(self.width)

    def update(self, batch_id: int, phase: str, state: str,
               predicted_type: Optional[str], adapted: bool,
               adapted_type: Optional[str], p_attack: float,
               y_true: Optional[int] = None, y_pred: Optional[int] = None):
        """Record one batch result and redraw the dashboard."""
        self.total_batches += 1
        if adapted:
            self.adaptations += 1
            self.alerts.append({
                "batch": batch_id,
                "type": adapted_type or "UNKNOWN",
                "p_attack": p_attack,
                "time": datetime.now().strftime("%H:%M:%S"),
            })
        if state in ("ALARM", "CONFIRM", "ADAPT"):
            self.drift_events += 1
        if y_true is not None and y_pred is not None:
            self.total += 1
            if y_true == y_pred:
                self.correct += 1

        self.rows.append({
            "batch": batch_id,
            "phase": phase,
            "state": state,
            "predicted_type": predicted_type or "-",
            "adapted": adapted,
            "adapted_type": adapted_type or "-",
            "p_attack": p_attack,
        })

        self._render()

    def _render(self):
        """Redraw the full dashboard (clears screen via ANSI escape)."""
        print("\033[2J\033[H", end="")  # clear screen + home cursor
        print(self._hr("="))
        print(self._center("SOC DASHBOARD — DDoS ONLINE IDS (Module 2)"))
        print(self._center("Group 4 | Amrutha Sivani T.B (PTA23CC015)"))
        print(self._hr("="))

        # Threat banner
        recent = self.rows[-5:] if self.rows else []
        active_threat = any(r["state"] in ("ALARM", "CONFIRM", "ADAPT") for r in recent)
        banner = "THREAT DETECTED — ADAPTATION ACTIVE" if active_threat else "SYSTEM NOMINAL — MONITORING"
        print(f"\n{'THREAT BANNER':<20} [{banner}]")
        print(self._hr("-"))

        # Live metrics
        acc = (self.correct / self.total * 100) if self.total > 0 else 0.0
        print(f"{'Batches processed':<25} {self.total_batches}")
        print(f"{'Adaptations triggered':<25} {self.adaptations}")
        print(f"{'Drift events':<25} {self.drift_events}")
        print(f"{'Running accuracy':<25} {acc:.2f}% ({self.correct}/{self.total})")
        print(self._hr("-"))

        # Recent activity table
        print(f"\n{'Batch':<7} {'Phase':<20} {'State':<14} {'Pred Type':<18} {'Adapted':<9} {'P(ATTACK)'}")
        print(self._hr("-"))
        for r in self.rows[-12:]:
            adapted_mark = "YES" if r["adapted"] else "no"
            print(f"{r['batch']:<7} {r['phase']:<20} {r['state']:<14} "
                  f"{r['predicted_type']:<18} {adapted_mark:<9} {r['p_attack']:.3f}")
        print(self._hr("="))

        # Recent alerts
        if self.alerts:
            print("\nRECENT ADAPTATION ALERTS:")
            print(self._hr("-"))
            for a in self.alerts[-8:]:
                print(f"  [{a['time']}] Batch {a['batch']:<5} Type: {a['type']:<20} P(ATTACK): {a['p_attack']:.3f}")
            print(self._hr("="))

    def export_html(self, path: str = "ids/dashboard/soc_report.html"):
        """Export the current dashboard state as an HTML report."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        acc = (self.correct / self.total * 100) if self.total > 0 else 0.0
        rows_html = "\n".join(
            f"<tr><td>{r['batch']}</td><td>{r['phase']}</td><td>{r['state']}</td>"
            f"<td>{r['predicted_type']}</td><td>{'YES' if r['adapted'] else 'no'}</td>"
            f"<td>{r['p_attack']:.3f}</td></tr>"
            for r in self.rows
        )
        alerts_html = "\n".join(
            f"<tr><td>{a['time']}</td><td>{a['batch']}</td><td>{a['type']}</td>"
            f"<td>{a['p_attack']:.3f}</td></tr>"
            for a in self.alerts
        )
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SOC Dashboard — DDoS IDS Report</title>
<style>
  body {{ font-family: 'Courier New', monospace; background: #0a0a0a; color: #e0e0e0; padding: 20px; }}
  h1 {{ color: #00ff00; text-align: center; }}
  .banner {{ padding: 15px; border: 2px solid #00ff00; margin: 20px 0;
             font-weight: bold; text-align: center; font-size: 1.2em; }}
  .banner.threat {{ background: #3a0000; border-color: #ff4444; color: #ff4444; }}
  .banner.normal {{ background: #003a00; border-color: #00ff00; color: #00ff00; }}
  table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
  th, td {{ border: 1px solid #444; padding: 8px; text-align: left; }}
  th {{ background: #222; color: #00ff00; }}
  tr:nth-child(even) {{ background: #1a1a1a; }}
  .metric {{ display: inline-block; margin: 10px 20px; }}
  .metric .val {{ font-size: 1.5em; font-weight: bold; color: #00ff00; }}
  .alert-row {{ background: #3a0000; }}
</style>
</head>
<body>
  <h1>SOC Dashboard — DDoS Online IDS</h1>
  <p><em>Group 4 | Module 2 | Amrutha Sivani T.B (PTA23CC015) | {datetime.now():%Y-%m-%d %H:%M}</em></p>

  <div class="banner {'threat' if self.alerts else 'normal'}">
    {'THREAT DETECTED — ADAPTATION ACTIVE' if self.alerts else 'SYSTEM NOMINAL — MONITORING'}
  </div>

  <div class="metric"><div class="label">Batches Processed</div><div class="val">{self.total_batches}</div></div>
  <div class="metric"><div class="label">Adaptations</div><div class="val">{self.adaptations}</div></div>
  <div class="metric"><div class="label">Drift Events</div><div class="val">{self.drift_events}</div></div>
  <div class="metric"><div class="label">Running Accuracy</div><div class="val">{acc:.2f}%</div></div>

  <h2>Recent Activity</h2>
  <table>
    <thead><tr><th>Batch</th><th>Phase</th><th>State</th><th>Pred Type</th><th>Adapted</th><th>P(ATTACK)</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>

  <h2>Adaptation Alerts</h2>
  <table>
    <thead><tr><th>Time</th><th>Batch</th><th>Attack Type</th><th>P(ATTACK)</th></tr></thead>
    <tbody>{alerts_html}</tbody>
  </table>
</body>
</html>"""
        with open(path, "w") as f:
            f.write(html)
        print(f"\n[Dashboard] HTML report exported to {path}")


__all__ = ["TerminalDashboard"]
