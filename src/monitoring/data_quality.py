"""
MLOps Sentinel — Data Quality Monitor.

Uses Evidently DataQualityPreset to check for missing values,
range violations, new categories, and other data quality issues.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataQualityPreset
from evidently.report import Report

from src.common.logger import get_logger

logger = get_logger(__name__)


class DataQualityMonitor:
    """Monitors data quality issues in production data."""

    def __init__(
        self,
        reference_data: pd.DataFrame,
        column_mapping: ColumnMapping | None = None,
    ) -> None:
        self.reference_data = reference_data
        self.column_mapping = column_mapping or ColumnMapping()

    def check_quality(
        self,
        current_data: pd.DataFrame,
    ) -> dict[str, Any]:
        """Run data quality checks.

        Args:
            current_data: Recent production data.

        Returns:
            Dict with quality issues and summary.
        """
        if current_data.empty:
            return {
                "has_issues": False,
                "message": "No data available",
                "issues": [],
            }

        report = Report(metrics=[DataQualityPreset()])
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )

        report_dict = report.as_dict()
        return self._parse_quality_results(report_dict, current_data)

    def _parse_quality_results(
        self, report_dict: dict, data: pd.DataFrame
    ) -> dict[str, Any]:
        """Parse Evidently data quality report."""
        issues = []

        # Check for missing values
        for col in data.columns:
            missing_pct = data[col].isna().mean()
            if missing_pct > 0:
                issues.append({
                    "type": "missing_values",
                    "column": col,
                    "severity": "critical" if missing_pct > 0.1 else "warning",
                    "missing_pct": round(missing_pct * 100, 2),
                })

        # Check for constant columns
        for col in data.select_dtypes(include="number").columns:
            if data[col].nunique() <= 1:
                issues.append({
                    "type": "constant_column",
                    "column": col,
                    "severity": "warning",
                })

        # Check for range violations against reference
        for col in data.select_dtypes(include="number").columns:
            if col in self.reference_data.columns:
                ref_min = self.reference_data[col].min()
                ref_max = self.reference_data[col].max()
                cur_min = data[col].min()
                cur_max = data[col].max()

                if cur_min < ref_min * 0.5 or cur_max > ref_max * 2:
                    issues.append({
                        "type": "range_violation",
                        "column": col,
                        "severity": "warning",
                        "ref_range": [float(ref_min), float(ref_max)],
                        "cur_range": [float(cur_min), float(cur_max)],
                    })

        has_issues = len(issues) > 0
        critical_count = sum(1 for i in issues if i["severity"] == "critical")

        logger.info(
            "data_quality_check_complete",
            has_issues=has_issues,
            n_issues=len(issues),
            n_critical=critical_count,
        )

        return {
            "has_issues": has_issues,
            "n_issues": len(issues),
            "n_critical": critical_count,
            "issues": issues,
            "sample_size": len(data),
        }
