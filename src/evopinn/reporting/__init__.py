"""Comparison reports: collect run metrics, build tables, write LaTeX."""

from evopinn.reporting.collect import collect_metrics
from evopinn.reporting.latex import write_latex_report

__all__ = ["collect_metrics", "write_latex_report"]
