"""
IDS detection model package — Module 3 (ML)

Exports:
    OnlineDDoSDetector   — numpy incremental SGD detector
    FeatureReducer       — mutual-information feature selection
"""

from .feature_reduction import FeatureReducer
from .online_detector import OnlineDDoSDetector

__all__ = ["OnlineDDoSDetector", "FeatureReducer"]
