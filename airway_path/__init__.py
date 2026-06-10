"""Airway -> mass shortest-path pipeline.

Find and visualise navigation routes through the airway tree from the top of the
trachea to one or more lung masses, with per-route clinical metrics.
"""

from .pipeline import PipelineResult, metrics_dataframe, run

__all__ = ["run", "PipelineResult", "metrics_dataframe"]
__version__ = "0.1.0"
