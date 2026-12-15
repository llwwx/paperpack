"""Core domain data models and pipeline contracts for `paperpack`."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a deterministic human-readable string."""
    if num_bytes <= 0:
        return "0 B"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    units = ("KB", "MB", "GB", "TB")
    value = float(num_bytes)
    selected_unit = "TB"
    for unit in units:
        value /= 1024.0
        selected_unit = unit
        if value < 1024.0:
            break
    return f"{value:.2f} {selected_unit}"


class Profile(str, Enum):
    """Scenario-specific context bundling profiles."""

    PAPER = "paper"
    DEBUG = "debug"
    FULL = "full"


# Alias retained for specification compatibility
ProfileMode = Profile


class OutputFormat(str, Enum):
    """Supported output bundle formats."""

    MD = "md"
    XML = "xml"


class FileCategory(str, Enum):
    """Six-tier scientific repository file routing categories."""

    HARD_IGNORE = "HARD_IGNORE"
    BINARY_ARTIFACT = "BINARY_ARTIFACT"
    CORE_CODE = "CORE_CODE"
    BOILERPLATE_CODE = "BOILERPLATE_CODE"
    EXPERIMENT_LOG = "EXPERIMENT_LOG"
    CONFIG_AND_PAPER = "CONFIG_AND_PAPER"


class MetricDirection(str, Enum):
    """Optimization direction for numeric experiment log metrics."""

    MIN = "MIN"
    MAX = "MAX"
    UNKNOWN = "UNKNOWN"


class BudgetAction(str, Enum):
    """Processing or token-budget disposition recorded per entry."""

    KEPT = "KEPT"
    FOLDED = "FOLDED"
    CONDENSED = "CONDENSED"
    TRUNCATED_SAFE = "TRUNCATED_SAFE"
    TRUNCATED_BY_BUDGET = "TRUNCATED_BY_BUDGET"
    OMITTED_BY_BUDGET = "OMITTED_BY_BUDGET"
    MANIFEST_ONLY = "MANIFEST_ONLY"


@dataclass(slots=True)
class PackConfig:
    """Normalized configuration driving a `paperpack` execution run."""

    repo_path: Path
    output_path: Path | None = None
    output_format: OutputFormat = OutputFormat.MD
    profile: Profile = Profile.PAPER
    max_tokens: int | None = None
    no_sanitize: bool = False
    include_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    dry_run: bool = False
    copy_to_clipboard: bool = False
    max_file_read_bytes: int = 2 * 1024 * 1024

    @property
    def sanitize_enabled(self) -> bool:
        """Return True unless `--no-sanitize` was set."""
        return not self.no_sanitize


@dataclass(slots=True)
class ScannedFile:
    """Single non-ignored repository file discovered by `scanner.py`."""

    rel_path: str
    abs_path: Path
    category: FileCategory
    size_bytes: int
    extension: str
    is_binary: bool = False
    raw_text: str | None = None
    was_size_truncated: bool = False
    encoding_used: str | None = None
    is_streamed_from_disk: bool = False


@dataclass(slots=True)
class ArtifactEntry:
    """Individual binary artifact metadata record (content is never read)."""

    rel_path: str
    size_bytes: int
    extension: str
    artifact_kind: str
    is_model_weight: bool = False
    is_empty_warning: bool = False

    @property
    def size_human(self) -> str:
        return format_bytes(self.size_bytes)


@dataclass(slots=True)
class ArtifactGroup:
    """Aggregated summary for >15 binary files sharing directory and extension."""

    dir_posix: str
    extension: str
    pattern_display: str
    file_count: int
    total_bytes: int
    artifact_kind: str
    is_model_weight: bool = False
    empty_file_count: int = 0

    @property
    def size_human(self) -> str:
        return format_bytes(self.total_bytes)

    @property
    def summary_line(self) -> str:
        return f"{self.pattern_display} ({self.file_count:,} files, {self.size_human})"


@dataclass(slots=True)
class SanitizeStats:
    """Audit counters for deterministic regex sanitization hits."""

    secrets_redacted: int = 0
    project_root_redacted: int = 0
    compute_mounts_redacted: int = 0
    user_homes_redacted: int = 0
    local_paths_redacted: int = 0
    ips_redacted: int = 0

    @property
    def total(self) -> int:
        return (
            self.secrets_redacted
            + self.project_root_redacted
            + self.compute_mounts_redacted
            + self.user_homes_redacted
            + self.local_paths_redacted
            + self.ips_redacted
        )

    def merge(self, other: SanitizeStats) -> None:
        """Accumulate counts from another `SanitizeStats` instance in-place."""
        self.secrets_redacted += other.secrets_redacted
        self.project_root_redacted += other.project_root_redacted
        self.compute_mounts_redacted += other.compute_mounts_redacted
        self.user_homes_redacted += other.user_homes_redacted
        self.local_paths_redacted += other.local_paths_redacted
        self.ips_redacted += other.ips_redacted


@dataclass(slots=True)
class TokenReport:
    """Offline token statistics and budget accounting summary."""

    backend: str = "offline-heuristic"
    raw_tokens: int = 0
    content_packed_tokens: int = 0
    packed_tokens: int = 0
    binary_bytes_skipped: int = 0
    binary_files_count: int = 0
    category_raw_tokens: dict[str, int] = field(default_factory=dict)
    category_packed_tokens: dict[str, int] = field(default_factory=dict)
    max_tokens_budget: int | None = None
    budget_exceeded: bool = False
    files_truncated_by_budget: int = 0
    files_omitted_by_budget: int = 0

    @property
    def compression_ratio(self) -> float:
        """Fraction of raw text tokens reduced in packed content ([0.0, 1.0])."""
        if self.raw_tokens <= 0:
            return 0.0
        target = self.content_packed_tokens if self.content_packed_tokens > 0 else self.packed_tokens
        ratio = 1.0 - (target / self.raw_tokens)
        return max(0.0, min(1.0, ratio))

    @property
    def document_reduction_pct(self) -> float:
        """Percentage change between raw text tokens and final rendered bundle tokens."""
        if self.raw_tokens <= 0:
            return 0.0
        return max(0.0, (1.0 - (self.packed_tokens / self.raw_tokens)) * 100.0)


@dataclass(slots=True)
class ProcessedFile:
    """Processed, sanitized, and token-counted text or log entry ready for rendering."""

    rel_path: str
    category: FileCategory
    content: str
    language: str
    action: str = BudgetAction.KEPT.value
    original_size_bytes: int = 0
    original_lines: int = 0
    processed_lines: int = 0
    raw_tokens: int = 0
    packed_tokens: int = 0
    note: str | None = None


@dataclass(slots=True)
class MetricExtrema:
    """Tracked optimum and range for a scalar metric column (Stage 2)."""

    column: str
    direction: MetricDirection
    best_value: float | None
    best_row_idx: int | None
    best_progress_label: str | None
    min_value: float
    max_value: float
    last_value: float
    tie_count: int = 1


@dataclass(slots=True)
class AnomalySummary:
    """Summary of NaN/Inf numerical divergence rows in an experiment log (Stage 2)."""

    total_anomaly_rows: int
    column_counts: dict[str, int]
    first_row_idx: int
    first_progress_label: str
    first_columns: dict[str, str]
    last_row_idx: int
    last_progress_label: str
    last_columns: dict[str, str]
    debug_context_rows: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CondensedLogResult:
    """Detailed output of streaming tabular/JSONL/text log condensation (Stage 2)."""

    rel_path: str
    log_kind: Literal["tabular", "jsonl", "text_log"]
    total_rows_or_lines: int
    size_bytes: int
    was_condensed: bool
    progress_key: str | None
    metrics: list[MetricExtrema]
    rendered_excerpt: str
    anomaly: AnomalySummary | None = None


@dataclass(slots=True)
class ScanResult:
    """Intermediate output produced by `scanner.scan_repository`."""

    repo_root: Path
    scanned_files: list[ScannedFile]
    individual_artifacts: list[ArtifactEntry]
    aggregated_artifacts: list[ArtifactGroup]
    directory_tree: str
    category_counts: dict[str, int]
    category_bytes: dict[str, int]
    skipped_symlinks: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PackResult:
    """Complete end-to-end packaging result consumed by CLI and tests."""

    config: PackConfig
    scanned_files: list[ScannedFile]
    individual_artifacts: list[ArtifactEntry]
    aggregated_artifacts: list[ArtifactGroup]
    experiment_files: list[ProcessedFile]
    code_and_config_files: list[ProcessedFile]
    directory_tree: str
    sanitize_stats: SanitizeStats
    token_report: TokenReport
    rendered_output: str
    category_counts: dict[str, int] = field(default_factory=dict)
    category_bytes: dict[str, int] = field(default_factory=dict)
    skipped_symlinks: list[str] = field(default_factory=list)
    omitted_by_budget: list[str] = field(default_factory=list)
