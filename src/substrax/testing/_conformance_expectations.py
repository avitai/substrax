"""Co-located expected-failure and skip metadata for NNX conformance cases.

Pure standard-library leaf module imported by :mod:`substrax.testing.nnx_conformance`
and :mod:`substrax.testing.conformance_registry`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field


_ISSUE_PATTERN = re.compile(r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[1-9]\d*$")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExpectedFailure:
    """Co-located record of a known conformance defect tracked by a public issue.

    Attributes:
        issue: GitHub issue reference such as ``"#142"`` or ``"avitai/artifex#142"``.
        reason: Concise root-cause summary without brittle line numbers.
        match: Optional regular expression that the raised :class:`ConformanceError` message must
            match so fixing one defect cannot silently mask a different failure.

    Raises:
        ValueError: If ``issue`` is not a valid GitHub issue reference, ``reason`` is blank, or
            ``match`` is empty or an invalid regular expression.
    """

    issue: str
    reason: str
    match: str | None = None

    def __post_init__(self) -> None:
        """Validate issue syntax, non-empty reason, and regex syntax."""
        if not _ISSUE_PATTERN.fullmatch(self.issue):
            raise ValueError(
                f"ExpectedFailure.issue must be a GitHub issue reference like '#123' or "
                f"'owner/repo#123', got {self.issue!r}"
            )
        if not self.reason.strip():
            raise ValueError("ExpectedFailure.reason must be a non-empty description")
        if self.match is not None:
            if not self.match.strip():
                raise ValueError("ExpectedFailure.match must be None or a non-empty regex")
            try:
                re.compile(self.match)
            except re.error as exc:
                raise ValueError(f"ExpectedFailure.match is not a valid regex: {exc}") from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseExpectations:
    """Co-located expected-failure and skip metadata for a conformance :class:`Case`.

    Attributes:
        expected_failures: Mapping from check name to :class:`ExpectedFailure` for tracked defects.
        not_applicable: Mapping from check name to a non-empty skip reason for checks that are
            mathematically inapplicable to the case.
    """

    expected_failures: Mapping[str, ExpectedFailure] = field(default_factory=dict)
    not_applicable: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """Whether neither expected failures nor inapplicable skips are recorded."""
        return not self.expected_failures and not self.not_applicable


__all__ = [
    "CaseExpectations",
    "ExpectedFailure",
]
