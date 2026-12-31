"""
IDS package — Group 4, Multi-Module DDoS IDS.

Modules:
    models      — ids detection models (Module 4: Sidharth Dileep)
    data        — data ingestion & preprocessing (Module 4: Sidharth Dileep)
    drift       — drift detection (Module 1: Abhinandh Mathew)
    dashboard   — SOC dashboard UI (Module 2: Amrutha Sivani)
"""

from .dashboard.terminal_dashboard import TerminalDashboard
from .models.online_detector import OnlineDDoSDetector
from .models.feature_reduction import FeatureReducer

__all__ = [
    "TerminalDashboard",
    "OnlineDDoSDetector",
    "FeatureReducer",
]
