"""Structured repair reports and provenance records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np


def _to_plain(value: Any) -> Any:
    """Convert NumPy and Path objects into JSON-serializable values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class RepairIssue:
    """One traceable repair action or data-quality finding.

    Parameters
    ----------
    severity : {"info", "warning", "error"}
        Severity of the finding.
    code : str
        Stable machine-readable issue code.
    message : str
        Human-readable description.
    context : dict[str, object], optional
        Additional structured context such as rotation, initial mass or
        clamped mass.
    """

    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.severity not in ("info", "warning", "error"):
            raise ValueError(f"invalid repair severity {self.severity!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "context": _to_plain(self.context),
        }


@dataclass
class RepairReport:
    """Structured audit trail for one repair operation.

    Parameters
    ----------
    operation : str
        Name of the repair operation.
    model : str, optional
        Model family name.
    version : str | None, optional
        Model version label.
    source : str | Path | None, optional
        Input source identifier.
    issues : list[RepairIssue], optional
        Collected issues.
    metadata : dict[str, object], optional
        Structured details such as grid coverage or per-rotation summaries.
    """

    operation: str
    model: str = "PARSEC"
    version: str | None = None
    source: str | Path | None = None
    issues: list[RepairIssue] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_issue(
        self,
        severity: Literal["info", "warning", "error"],
        code: str,
        message: str,
        **context: Any,
    ) -> RepairIssue:
        """Append an issue and return it.

        Parameters
        ----------
        severity : {"info", "warning", "error"}
            Severity of the finding.
        code : str
            Stable machine-readable issue code.
        message : str
            Human-readable description.
        **context : Any
            Structured context stored in the issue.

        Returns
        -------
        RepairIssue
            The appended issue.
        """
        issue = RepairIssue(
            severity=severity,
            code=code,
            message=message,
            context=dict(context),
        )
        self.issues.append(issue)
        return issue

    def extend_issues(
        self,
        issues: list[RepairIssue] | tuple[RepairIssue, ...],
    ) -> None:
        """Append multiple issues."""
        self.issues.extend(issues)

    def summary(self) -> dict[str, Any]:
        """Return issue counts by severity and code."""
        severities = {"info": 0, "warning": 0, "error": 0}
        codes: dict[str, int] = {}
        for issue in self.issues:
            severities[issue.severity] += 1
            codes[issue.code] = codes.get(issue.code, 0) + 1
        return {
            "n_issues": len(self.issues),
            "severities": severities,
            "codes": dict(sorted(codes.items())),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of the report."""
        return {
            "operation": self.operation,
            "model": self.model,
            "version": self.version,
            "source": _to_plain(self.source),
            "summary": self.summary(),
            "issues": [issue.to_dict() for issue in self.issues],
            "metadata": _to_plain(self.metadata),
        }

    def write_json(self, path: str | Path) -> Path:
        """Write the report to a JSON file.

        Parameters
        ----------
        path : str | Path
            Output JSON path.

        Returns
        -------
        Path
            Written path.
        """
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        )
        return output
