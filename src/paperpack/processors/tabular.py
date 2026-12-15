"""Bounded-memory single-pass streaming condenser for CSV, TSV, JSONL, and text training logs."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TextIO

from paperpack.models import (
    BudgetAction,
    MetricDirection,
    ProcessedFile,
    Profile,
    ScannedFile,
    format_bytes,
)

SHORT_TABLE_MAX_ROWS: int = 12
SHORT_TABLE_MAX_BYTES: int = 4096
HEAD_ROWS_KEEP: int = 3
TAIL_ROWS_KEEP: int = 3
MAX_BEST_ROWS: int = 5
MAX_TRACKED_COLS: int = 64
MAX_CELL_DISPLAY_CHARS: int = 140

_COL_SPLIT_RE = re.compile(r"[_/\-\.\s@:]+")
_VALID_HEADER_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_/\-\.%@()]*$")
_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "with", "from", "this", "that", "into", "generated", "created", "copyright"}
)

_PROGRESS_KEYS_PRIORITY: tuple[str, ...] = (
    "epoch",
    "global_step",
    "step",
    "iter",
    "iteration",
)

# Non-performance index, schedule, timing, and hardware columns excluded from `[BEST]` optimization
NON_METRIC_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "epoch",
        "epochs",
        "step",
        "steps",
        "global_step",
        "iter",
        "iters",
        "iteration",
        "iterations",
        "lr",
        "learning_rate",
        "time",
        "wall_time",
        "elapsed",
        "eta",
        "dt",
        "timestamp",
        "seed",
        "fold",
        "batch",
        "batch_size",
        "gpu",
        "gpu_mem",
        "mem",
        "memory",
        "vram",
        "fps",
        "params",
        "flops",
        "macs",
        "id",
        "index",
        "run_id",
        "round",
        "episode",
        "wd",
        "weight_decay",
        "momentum",
    }
)

NON_METRIC_PURE_TOKENS: frozenset[str] = frozenset(
    {
        "epoch",
        "step",
        "iter",
        "iteration",
        "lr",
        "time",
        "elapsed",
        "eta",
        "timestamp",
        "seed",
        "fold",
        "batch",
        "gpu",
        "mem",
        "memory",
        "vram",
        "fps",
        "params",
        "flops",
    }
)

# Compound-name veto tokens: e.g., `dice_loss`, `iou_loss`, `acc_error` MUST always be MIN
MIN_VETO_TOKENS: frozenset[str] = frozenset(
    {
        "loss",
        "losses",
        "err",
        "error",
        "errors",
    }
)

MIN_METRIC_TOKENS: frozenset[str] = MIN_VETO_TOKENS | frozenset(
    {
        "rmse",
        "mse",
        "mae",
        "mape",
        "smape",
        "msle",
        "nrmse",
        "nll",
        "ppl",
        "perplexity",
        "wer",
        "cer",
        "mer",
        "ter",
        "per",
        "ber",
        "fer",
        "ser",
        "fid",
        "kid",
        "fvd",
        "lpips",
        "sam",
        "ergas",
        "bpb",
        "bpc",
        "kl",
        "kld",
        "ece",
        "mce",
        "brier",
        "chamfer",
        "emd",
        "hausdorff",
        "l1",
        "l2",
    }
)

MAX_METRIC_TOKENS: frozenset[str] = frozenset(
    {
        "acc",
        "accuracy",
        "top1",
        "top5",
        "oa",
        "aa",
        "kappa",
        "f1",
        "auc",
        "auroc",
        "auprc",
        "ap",
        "map",
        "mrr",
        "iou",
        "miou",
        "dice",
        "jaccard",
        "psnr",
        "ssim",
        "msssim",
        "bleu",
        "rouge",
        "rouge1",
        "rouge2",
        "rougel",
        "meteor",
        "cider",
        "spice",
        "bertscore",
        "ndcg",
        "recall",
        "rec",
        "precision",
        "prec",
        "r2",
        "spearman",
        "pearson",
        "kendall",
        "mcc",
        "reward",
        "return",
        "hit",
        "hits",
        "hr",
        "pq",
        "sq",
        "rq",
        "mota",
        "motp",
        "idf1",
        "hota",
        "pesq",
        "stoi",
        "sdr",
        "sisdr",
        "sisnr",
        "clip_score",
    }
)

_EVAL_SPLIT_TOKENS: frozenset[str] = frozenset(
    {"val", "valid", "validation", "test", "tst", "eval", "evaluation", "dev"}
)
_TRAIN_SPLIT_TOKENS: frozenset[str] = frozenset({"train", "trn", "training"})

_MISSING_CELL_LITERALS: frozenset[str] = frozenset({"", "none", "null", "n/a", "na", "-"})
_EXPLICIT_ANOMALY_LITERALS: frozenset[str] = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)

# Progress-bar / tqdm spam patterns in `.log` and `.out` files
_TQDM_BAR_RE = re.compile(
    r"(?:"
    r"\b\d{1,3}%\|[█▉▊▋▌▍▎▏#\-\s=.*>]+\|"
    r"|\[\d+:\d+(?::\d+)?<\d+:\d+(?::\d+)?,\s*[\d.?]+\s*(?:it/s|s/it|batch/s|img/s|samples/s|step/s|b/s)\]"
    r"|\b\d+/\d+\s*\[[=>.\-\s]{5,}\]\s*-\s*(?:ETA|\d+s)"
    r"|\b[\d.]+\s*(?:it/s|s/it)\s*\]?\s*$"
    r")",
    re.IGNORECASE,
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_PAPER_EVAL_LINE_RE = re.compile(
    r"\b(?:"
    r"best|final|optimal|checkpoint\s+saved|early\s+stop"
    r"|eval(?:uation)?|val(?:idation)?|test(?:ing)?|summary|results?"
    r"|oa|aa|kappa|auc|auroc|psnr|ssim|f1|miou|iou|dice|bleu|rouge|map|ndcg|accuracy|acc|rmse|mae|fid"
    r")\b",
    re.IGNORECASE,
)
_BATCH_STEP_SPAM_RE = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*)?(?:epoch\s*\d+\s*[,:\-|]?\s*)?(?:step|iter|batch)\s*\d+\s*/\s*\d+",
    re.IGNORECASE,
)

_TRACEBACK_START_RE = re.compile(r"^\s*Traceback \(most recent call last\):")
_CHAINED_EXC_RE = re.compile(
    r"^\s*(?:During handling of the above exception|The above exception was the direct cause)"
)
_EXCEPTION_FINAL_LINE_RE = re.compile(
    r"^\s*[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Fault|Interrupt|Exit)(?::|$)"
)
_STANDALONE_FATAL_RE = re.compile(
    r"(?:"
    r"CUDA out of memory|OutOfMemoryError|RuntimeError|ValueError|KeyError|AssertionError"
    r"|IndexError|TypeError|FileNotFoundError|ModuleNotFoundError|ImportError"
    r"|NCCL error|CUDNN_STATUS|Segmentation fault|SIGSEGV|SIGKILL|FloatingPointError"
    r"|loss is nan|nan loss|diverged"
    r")",
    re.IGNORECASE,
)


def _strip_bom(text: str) -> str:
    """Strip any UTF-8 BOM (`\\ufeff`) prefix or stray BOM character from identifiers."""
    return text.replace("\ufeff", "").strip()


def _tokenize_col(column_name: str) -> list[str]:
    cleaned = _strip_bom(column_name).lower()
    return [tok for tok in _COL_SPLIT_RE.split(cleaned) if tok]


def is_non_metric_column(column_name: str) -> bool:
    """Return True if `column_name` is an index, learning rate, timing, or hardware stat column."""
    cleaned = _strip_bom(column_name).lower()
    if not cleaned:
        return True
    if cleaned in NON_METRIC_EXACT_NAMES:
        return True
    tokens = _tokenize_col(cleaned)
    if not tokens:
        return True
    if tokens[0] in {"lr", "epoch", "step", "iter", "iteration", "seed", "fold", "timestamp"}:
        return True
    if all(tok in NON_METRIC_PURE_TOKENS or tok.isdigit() for tok in tokens):
        return True
    return False


def infer_metric_direction(column_name: str) -> MetricDirection:
    """Infer optimization direction (`MIN`, `MAX`, or `UNKNOWN`) for a metric column.

    Compound names containing `loss`/`err`/`error` (e.g., `dice_loss`, `iou_loss`)
    unconditionally resolve to `MetricDirection.MIN`.
    """
    tokens = _tokenize_col(column_name)
    if not tokens:
        return MetricDirection.UNKNOWN
    token_set = set(tokens)

    # Highest-priority veto: any `loss` or `err`/`error` token forces MIN
    if token_set & MIN_VETO_TOKENS:
        return MetricDirection.MIN
    if any(tok.endswith("loss") or tok.endswith("error") for tok in tokens):
        return MetricDirection.MIN

    if token_set & MIN_METRIC_TOKENS:
        return MetricDirection.MIN
    if token_set & MAX_METRIC_TOKENS:
        return MetricDirection.MAX
    return MetricDirection.UNKNOWN


def _metric_split_priority(column_name: str, col_index: int) -> tuple[int, int]:
    """Rank evaluation splits (`val*`/`test*`/`eval*`) ahead of unprefixed ahead of `train*`."""
    tokens = set(_tokenize_col(column_name))
    if tokens & _EVAL_SPLIT_TOKENS:
        tier = 0
    elif tokens & _TRAIN_SPLIT_TOKENS:
        tier = 2
    else:
        tier = 1
    return (tier, col_index)


def _truncate_cell(val: str) -> str:
    text = _strip_bom(val)
    if len(text) <= MAX_CELL_DISPLAY_CHARS:
        return text
    return text[: MAX_CELL_DISPLAY_CHARS - 3] + "..."


@dataclass(slots=True)
class _RowSnapshot:
    row_idx: int
    progress_label: str
    cells: tuple[str, ...]
    raw_line: str


@dataclass(slots=True)
class _ColumnTracker:
    name: str
    col_index: int
    excluded: bool
    direction: MetricDirection
    valid_count: int = 0
    best_val: float | None = None
    best_raw: str = ""
    best_row_idx: int | None = None
    best_progress: str = ""
    tie_count: int = 0
    min_val: float = math.inf
    min_raw: str = ""
    min_progress: str = ""
    max_val: float = -math.inf
    max_raw: str = ""
    max_progress: str = ""
    last_val: float | None = None
    last_raw: str = ""

    def observe(self, fval: float, raw_display: str, row_idx: int, progress_label: str) -> None:
        self.valid_count += 1
        self.last_val = fval
        self.last_raw = raw_display

        if fval < self.min_val:
            self.min_val = fval
            self.min_raw = raw_display
            self.min_progress = progress_label
        if fval > self.max_val:
            self.max_val = fval
            self.max_raw = raw_display
            self.max_progress = progress_label

        if self.excluded or self.direction == MetricDirection.UNKNOWN:
            return

        if self.best_val is None:
            self.best_val = fval
            self.best_raw = raw_display
            self.best_row_idx = row_idx
            self.best_progress = progress_label
            self.tie_count = 1
            return

        if self.direction == MetricDirection.MIN:
            if fval < self.best_val:
                self.best_val = fval
                self.best_raw = raw_display
                self.best_row_idx = row_idx
                self.best_progress = progress_label
                self.tie_count = 1
            elif fval == self.best_val:
                self.tie_count += 1
        elif self.direction == MetricDirection.MAX:
            if fval > self.best_val:
                self.best_val = fval
                self.best_raw = raw_display
                self.best_row_idx = row_idx
                self.best_progress = progress_label
                self.tie_count = 1
            elif fval == self.best_val:
                self.tie_count += 1


@dataclass(slots=True)
class _AnomalyTracker:
    total_rows: int = 0
    col_counts: dict[str, int] = field(default_factory=dict)
    first_row_idx: int = 0
    first_progress: str = ""
    first_cols: dict[str, str] = field(default_factory=dict)
    first_raw_line: str = ""
    pre_first_context: list[str] = field(default_factory=list)
    last_row_idx: int = 0
    last_progress: str = ""
    last_cols: dict[str, str] = field(default_factory=dict)

    def record_row(
        self,
        row_idx: int,
        progress_label: str,
        bad_cols: dict[str, str],
        raw_line: str,
        prev_healthy: deque[str],
    ) -> None:
        self.total_rows += 1
        for col_name in bad_cols:
            self.col_counts[col_name] = self.col_counts.get(col_name, 0) + 1
        if self.total_rows == 1:
            self.first_row_idx = row_idx
            self.first_progress = progress_label
            self.first_cols = dict(bad_cols)
            self.first_raw_line = raw_line
            self.pre_first_context = list(prev_healthy)
        self.last_row_idx = row_idx
        self.last_progress = progress_label
        self.last_cols = dict(bad_cols)


def _open_scanned_stream(scanned: ScannedFile, *, newline: str = "") -> TextIO:
    """Open `scanned.abs_path` directly as a streaming line reader (bypassing pre-truncation)."""
    if scanned.abs_path.is_file():
        return open(scanned.abs_path, encoding="utf-8-sig", errors="replace", newline=newline)
    return io.StringIO(scanned.raw_text or "")


def _clean_line_stream(fh: TextIO) -> Iterator[str]:
    first = True
    for line in fh:
        cleaned = line.replace("\x00", "")
        if first:
            cleaned = cleaned.lstrip("\ufeff")
            first = False
        yield cleaned


def _parse_cell_value(raw_cell: str) -> tuple[str, float | None]:
    """Classify a raw string cell into `("missing" | "anomaly" | "number" | "text", float_or_none)`.

    Supports standard floats, percentages (`97.85%`), and scientific notation (`1.25e-04`, `-3.4E+02`).
    """
    stripped = _strip_bom(raw_cell)
    lower = stripped.lower()
    if lower in _MISSING_CELL_LITERALS:
        return ("missing", None)
    if lower in _EXPLICIT_ANOMALY_LITERALS:
        return ("anomaly", None)

    numeric_str = stripped[:-1].strip() if stripped.endswith("%") else stripped
    try:
        fval = float(numeric_str)
    except ValueError:
        return ("text", None)

    if math.isnan(fval) or math.isinf(fval):
        return ("anomaly", None)
    return ("number", fval)


def _is_pure_numeric_row(cells: list[str]) -> bool:
    """Return True if a parsed row consists solely of numbers/scientific notation/NaN (no header labels)."""
    non_empty = [c for c in cells if _strip_bom(c)]
    if not non_empty:
        return False
    return all(_parse_cell_value(c)[0] in {"number", "anomaly"} for c in non_empty)


def _detect_delimited_format(first_data_line: str, extension: str) -> str:
    """Detect active delimiter (`,`, `;`, `\\t`, or `" "` whitespace for `numpy.savetxt`)."""
    if extension.lower() == ".tsv":
        if "\t" in first_data_line:
            return "\t"
        if "," in first_data_line:
            return ","
        if ";" in first_data_line:
            return ";"
        if len(first_data_line.split()) >= 2:
            return " "
        return "\t"

    if "," in first_data_line:
        return ","
    if ";" in first_data_line:
        return ";"
    if "\t" in first_data_line:
        return "\t"
    if len(first_data_line.split()) >= 2:
        return " "
    return ","


def _split_delimited_line(line: str, delimiter: str) -> list[str]:
    """Parse a single line using `csv.reader` or whitespace `.split()` when `delimiter == ' '`."""
    if delimiter == " ":
        return line.strip().split()
    return next(csv.reader([line], delimiter=delimiter))


def _try_extract_hash_header(
    comment_lines: list[str],
    expected_cols: int,
    data_delimiter: str,
) -> list[str] | None:
    """Inspect leading `# ...` lines (e.g. `numpy.savetxt(..., header='epoch loss psnr')`) for valid column names."""
    if not comment_lines or expected_cols <= 0:
        return None

    # Inspect closest `#` comment line right above the data block first
    for raw_comment in reversed(comment_lines):
        stripped = _strip_bom(raw_comment).lstrip("#").strip()
        if not stripped:
            continue

        candidate_splits: list[list[str]] = []
        try:
            candidate_splits.append([_strip_bom(c) for c in _split_delimited_line(stripped, data_delimiter)])
        except csv.Error:
            pass
        for alt_delim in (",", ";", "\t", " "):
            if alt_delim == data_delimiter:
                continue
            try:
                candidate_splits.append([_strip_bom(c) for c in _split_delimited_line(stripped, alt_delim)])
            except csv.Error:
                continue

        for cols in candidate_splits:
            clean_cols = [c for c in cols if c != ""] if len(cols) != expected_cols else cols
            if len(clean_cols) != expected_cols:
                continue
            if _is_pure_numeric_row(clean_cols):
                continue
            # Ensure tokens look like column identifiers rather than English prose sentences
            if all(
                bool(tok)
                and len(tok) <= 64
                and _VALID_HEADER_TOKEN_RE.match(tok) is not None
                and tok.lower() not in _PROSE_STOPWORDS
                for tok in clean_cols
            ):
                return clean_cols
    return None


def _resolve_progress_col(headers: list[str]) -> tuple[str | None, int | None]:
    lower_map = {_strip_bom(h).lower(): idx for idx, h in enumerate(headers)}
    for candidate in _PROGRESS_KEYS_PRIORITY:
        if candidate in lower_map:
            idx = lower_map[candidate]
            return (_strip_bom(headers[idx]), idx)
    return (None, None)


def _format_row_line(cells: tuple[str, ...], delimiter: str, tag: str = "") -> str:
    base = delimiter.join(cells)
    if tag:
        return f"{base}  # {tag}"
    return base


def _render_anomaly_block(anomaly: _AnomalyTracker, profile: Profile) -> list[str]:
    if anomaly.total_rows <= 0:
        return []
    first_pairs = ", ".join(f"{k}={v}" for k, v in anomaly.first_cols.items())
    last_pairs = ", ".join(f"{k}={v}" for k, v in anomaly.last_cols.items())
    affected = ", ".join(f"{k} ({cnt} rows)" for k, cnt in anomaly.col_counts.items())
    lines = [
        f"[ANOMALY ALERT] Detected {anomaly.total_rows:,} anomalous row(s) containing NaN/Inf values:",
        f"  - First occurrence : DataRow {anomaly.first_row_idx} ({anomaly.first_progress}) -> {first_pairs}",
        f"  - Last occurrence  : DataRow {anomaly.last_row_idx} ({anomaly.last_progress}) -> {last_pairs}",
        f"  - Affected columns : {affected}",
    ]
    if profile == Profile.DEBUG and (anomaly.pre_first_context or anomaly.first_raw_line):
        lines.append("  - Pre-divergence context (debug):")
        for ctx in anomaly.pre_first_context:
            lines.append(f"      {ctx}")
        if anomaly.first_raw_line:
            lines.append(f"      {anomaly.first_raw_line}  <-- [FIRST NaN/Inf]")
    return lines


def _render_metrics_digest(trackers: list[_ColumnTracker], *, is_headerless_matrix: bool = False) -> list[str]:
    if is_headerless_matrix:
        active_cols = [t for t in trackers if t.valid_count > 0]
        if not active_cols:
            return []
        col_ranges = [
            f"{t.name}: [min={t.min_raw}, max={t.max_raw}, last={t.last_raw}]"
            for t in active_cols[:8]
        ]
        suffix = f" ... (+{len(active_cols) - 8} cols)" if len(active_cols) > 8 else ""
        return ["# Column Value Ranges: " + " | ".join(col_ranges) + suffix]

    optimizable = [
        t
        for t in trackers
        if not t.excluded and t.direction in (MetricDirection.MIN, MetricDirection.MAX) and t.valid_count > 0
    ]
    optimizable.sort(key=lambda t: _metric_split_priority(t.name, t.col_index))

    unknowns = [
        t
        for t in trackers
        if not t.excluded and t.direction == MetricDirection.UNKNOWN and t.valid_count > 0
    ]

    digest_lines: list[str] = []
    if optimizable:
        parts: list[str] = []
        for t in optimizable[:12]:
            tie_note = f", {t.tie_count}x tied (earliest kept)" if t.tie_count > 1 else ""
            parts.append(
                f"{t.name}: best={t.best_raw} ({t.direction.value} @ {t.best_progress}{tie_note})"
            )
        digest_lines.append("# Metric Extrema: " + " | ".join(parts))

    if unknowns:
        unk_parts = [
            f"{t.name} (UNKNOWN): [min={t.min_raw}, max={t.max_raw}, last={t.last_raw}]"
            for t in unknowns[:8]
        ]
        digest_lines.append("# Unclassified Numeric Columns: " + " | ".join(unk_parts))
    return digest_lines


def _assemble_condensed_table(
    *,
    headers: list[str],
    delimiter: str,
    total_data_rows: int,
    total_raw_cols: int,
    size_bytes: int,
    short_raw_lines: list[str],
    head_rows: list[_RowSnapshot],
    tail_rows: deque[_RowSnapshot],
    row_lookup_pool: dict[int, _RowSnapshot],
    trackers: list[_ColumnTracker],
    anomaly: _AnomalyTracker,
    profile: Profile,
    is_headerless_matrix: bool = False,
) -> tuple[str, str, int]:
    """Build final condensed (or short-table preserved) tabular text."""
    is_short = total_data_rows <= SHORT_TABLE_MAX_ROWS and size_bytes <= SHORT_TABLE_MAX_BYTES
    digest_lines = _render_metrics_digest(trackers, is_headerless_matrix=is_headerless_matrix)
    anomaly_lines = _render_anomaly_block(anomaly, profile)

    if is_short:
        out_lines: list[str] = []
        if is_headerless_matrix:
            out_lines.append(
                f"# [paperpack: headerless numeric matrix ({total_data_rows:,} rows x {total_raw_cols} columns)]"
            )
            out_lines.append(delimiter.join(headers))
        out_lines.extend(short_raw_lines)
        if digest_lines or anomaly_lines:
            out_lines.append("")
            out_lines.extend(digest_lines)
            if anomaly_lines:
                out_lines.extend("# " + ln if not ln.startswith("#") else ln for ln in anomaly_lines)
        orig_ln = total_data_rows if is_headerless_matrix else (total_data_rows + 1)
        return ("\n".join(out_lines).rstrip() + "\n", BudgetAction.KEPT.value, orig_ln)

    ranked_opt = (
        []
        if is_headerless_matrix
        else sorted(
            (
                t
                for t in trackers
                if not t.excluded
                and t.direction in (MetricDirection.MIN, MetricDirection.MAX)
                and t.valid_count > 0
                and t.best_row_idx is not None
            ),
            key=lambda t: _metric_split_priority(t.name, t.col_index),
        )
    )

    head_indices = {r.row_idx for r in head_rows}
    tail_indices = {r.row_idx for r in tail_rows}
    boundary_indices = head_indices | tail_indices

    best_tags_by_row: dict[int, list[str]] = {}
    selected_middle_indices: set[int] = set()

    for t in ranked_opt:
        assert t.best_row_idx is not None
        r_idx = t.best_row_idx
        tag_item = f"{t.name}={t.best_raw}"
        if r_idx in boundary_indices or r_idx in selected_middle_indices:
            best_tags_by_row.setdefault(r_idx, []).append(tag_item)
        elif len(selected_middle_indices) < MAX_BEST_ROWS and r_idx in row_lookup_pool:
            selected_middle_indices.add(r_idx)
            best_tags_by_row.setdefault(r_idx, []).append(tag_item)

    ordered_rows: list[_RowSnapshot] = []
    seen_indices: set[int] = set()

    for r in head_rows:
        if r.row_idx not in seen_indices:
            ordered_rows.append(r)
            seen_indices.add(r.row_idx)

    for r_idx in sorted(selected_middle_indices):
        if r_idx not in seen_indices and r_idx in row_lookup_pool:
            ordered_rows.append(row_lookup_pool[r_idx])
            seen_indices.add(r_idx)

    for r in tail_rows:
        if r.row_idx not in seen_indices:
            ordered_rows.append(r)
            seen_indices.add(r.row_idx)

    ordered_rows.sort(key=lambda r: r.row_idx)

    if is_headerless_matrix:
        banner = (
            f"# [paperpack: condensed headerless numeric matrix "
            f"({total_data_rows:,} rows x {total_raw_cols} columns, {format_bytes(size_bytes)})]"
        )
    else:
        banner = (
            f"# [paperpack: streaming condensed {total_data_rows:,} data rows ({format_bytes(size_bytes)})]"
        )

    out_lines = [banner]
    out_lines.extend(digest_lines)
    out_lines.append(delimiter.join(headers))

    prev_idx = 0
    for snap in ordered_rows:
        if snap.row_idx > prev_idx + 1:
            skipped = snap.row_idx - prev_idx - 1
            out_lines.append(f"# ... ({skipped:,} intermediate row(s) omitted) ...")
        tags = best_tags_by_row.get(snap.row_idx)
        tag_str = f"[BEST: {', '.join(tags)}]" if tags else ""
        padded = snap.cells + ("",) * max(0, len(headers) - len(snap.cells))
        out_lines.append(_format_row_line(padded[: len(headers)], delimiter, tag=tag_str))
        prev_idx = snap.row_idx

    if total_data_rows > prev_idx:
        trailing_skipped = total_data_rows - prev_idx
        out_lines.append(f"# ... ({trailing_skipped:,} trailing row(s) omitted) ...")

    if anomaly_lines:
        out_lines.append("")
        out_lines.extend(anomaly_lines)

    orig_ln = total_data_rows if is_headerless_matrix else (total_data_rows + 1)
    return ("\n".join(out_lines).rstrip() + "\n", BudgetAction.CONDENSED.value, orig_ln)


def _condense_delimited_table(scanned: ScannedFile, profile: Profile) -> ProcessedFile:
    """Single-pass O(1) memory streaming condenser for `.csv`, `.tsv`, and `numpy.savetxt` matrices."""
    lang = "tsv" if scanned.extension.lower() == ".tsv" else "csv"

    headers: list[str] = []
    trackers: list[_ColumnTracker] = []
    progress_key: str | None = None
    progress_idx: int | None = None
    is_headerless_matrix = False
    total_raw_cols = 0

    head_rows: list[_RowSnapshot] = []
    tail_rows: deque[_RowSnapshot] = deque(maxlen=TAIL_ROWS_KEEP)
    best_row_pool: dict[int, _RowSnapshot] = {}
    prev_healthy_lines: deque[str] = deque(maxlen=2)
    short_raw_lines: list[str] = []
    anomaly = _AnomalyTracker()

    total_data_rows = 0

    with _open_scanned_stream(scanned) as fh:
        leading_comments: list[str] = []
        first_non_comment_line: str | None = None

        for raw_ln in _clean_line_stream(fh):
            stripped = _strip_bom(raw_ln)
            if not stripped:
                continue
            if stripped.startswith("#"):
                if len(leading_comments) < 12:
                    leading_comments.append(stripped)
                continue
            first_non_comment_line = raw_ln
            break

        if first_non_comment_line is None:
            comment_body = "\n".join(leading_comments) + ("\n" if leading_comments else "")
            return ProcessedFile(
                rel_path=scanned.rel_path,
                category=scanned.category,
                content=comment_body,
                language=lang,
                action=BudgetAction.KEPT.value,
                original_size_bytes=scanned.size_bytes,
                original_lines=len(leading_comments),
                processed_lines=len(leading_comments),
            )

        delimiter = _detect_delimited_format(first_non_comment_line, scanned.extension)
        try:
            first_cells = [_strip_bom(c) for c in _split_delimited_line(first_non_comment_line, delimiter)]
        except csv.Error:
            first_cells = [_strip_bom(first_non_comment_line)]

        total_raw_cols = len(first_cells)
        pending_data_lines: list[str] = []

        if _is_pure_numeric_row(first_cells):
            # First non-comment row is already numeric data! Check for `numpy.savetxt` `# col1 col2` header:
            hash_headers = _try_extract_hash_header(leading_comments, total_raw_cols, delimiter)
            if hash_headers is not None:
                headers = [_truncate_cell(h) or f"col_{i}" for i, h in enumerate(hash_headers[:MAX_TRACKED_COLS])]
                is_headerless_matrix = False
                if scanned.size_bytes <= SHORT_TABLE_MAX_BYTES:
                    short_raw_lines.append(delimiter.join(headers))
            else:
                # Pure headerless floating-point matrix: synthesize `col_0, col_1, ...` without guessing direction
                is_headerless_matrix = True
                headers = [f"col_{i}" for i in range(min(total_raw_cols, MAX_TRACKED_COLS))]
            pending_data_lines.append(first_non_comment_line)
        else:
            # Standard header row
            headers = [_truncate_cell(c) or f"col_{i}" for i, c in enumerate(first_cells[:MAX_TRACKED_COLS])]
            is_headerless_matrix = False
            if scanned.size_bytes <= SHORT_TABLE_MAX_BYTES:
                short_raw_lines.extend(leading_comments[:4])
                short_raw_lines.append(delimiter.join(headers))

        if is_headerless_matrix:
            progress_key, progress_idx = (None, None)
            trackers = [
                _ColumnTracker(
                    name=h,
                    col_index=i,
                    excluded=True,
                    direction=MetricDirection.UNKNOWN,
                )
                for i, h in enumerate(headers)
            ]
        else:
            progress_key, progress_idx = _resolve_progress_col(headers)
            trackers = [
                _ColumnTracker(
                    name=h,
                    col_index=i,
                    excluded=is_non_metric_column(h),
                    direction=infer_metric_direction(h),
                )
                for i, h in enumerate(headers)
            ]

        def _data_line_stream() -> Iterator[str]:
            yield from pending_data_lines
            yield from _clean_line_stream(fh)

        for data_line in _data_line_stream():
            stripped_data = _strip_bom(data_line)
            if not stripped_data or stripped_data.startswith("#"):
                continue
            try:
                row = _split_delimited_line(data_line, delimiter)
            except csv.Error:
                continue
            if not row or all(not _strip_bom(c) for c in row):
                continue

            total_data_rows += 1
            cells = tuple(_truncate_cell(row[i]) if i < len(row) else "" for i in range(len(headers)))
            raw_joined = delimiter.join(cells)

            if total_data_rows <= SHORT_TABLE_MAX_ROWS and scanned.size_bytes <= SHORT_TABLE_MAX_BYTES:
                short_raw_lines.append(raw_joined)

            if progress_idx is not None and progress_idx < len(cells) and cells[progress_idx]:
                prog_label = f"{progress_key}={cells[progress_idx]}"
            else:
                prog_label = f"row={total_data_rows}"

            snap = _RowSnapshot(
                row_idx=total_data_rows,
                progress_label=prog_label,
                cells=cells,
                raw_line=raw_joined,
            )

            if len(head_rows) < HEAD_ROWS_KEEP:
                head_rows.append(snap)
            tail_rows.append(snap)

            bad_cols: dict[str, str] = {}
            row_became_best = False
            for idx, tracker in enumerate(trackers):
                cell_str = cells[idx] if idx < len(cells) else ""
                kind, fval = _parse_cell_value(cell_str)
                if kind == "anomaly":
                    bad_cols[tracker.name] = cell_str.strip()
                elif kind == "number" and fval is not None:
                    prev_best_row = tracker.best_row_idx
                    tracker.observe(fval, cell_str.strip(), total_data_rows, prog_label)
                    if tracker.best_row_idx == total_data_rows and tracker.best_row_idx != prev_best_row:
                        row_became_best = True

            if row_became_best:
                best_row_pool[total_data_rows] = snap
                if len(best_row_pool) > len(trackers) + 4:
                    active_rows = {t.best_row_idx for t in trackers if t.best_row_idx is not None}
                    best_row_pool = {k: v for k, v in best_row_pool.items() if k in active_rows}

            if bad_cols:
                anomaly.record_row(total_data_rows, prog_label, bad_cols, raw_joined, prev_healthy_lines)
            else:
                prev_healthy_lines.append(raw_joined)

    rendered, action, orig_lines = _assemble_condensed_table(
        headers=headers,
        delimiter=delimiter,
        total_data_rows=total_data_rows,
        total_raw_cols=total_raw_cols,
        size_bytes=scanned.size_bytes,
        short_raw_lines=short_raw_lines,
        head_rows=head_rows,
        tail_rows=tail_rows,
        row_lookup_pool=best_row_pool,
        trackers=trackers,
        anomaly=anomaly,
        profile=profile,
        is_headerless_matrix=is_headerless_matrix,
    )
    proc_lines = rendered.count("\n") + (1 if rendered and not rendered.endswith("\n") else 0)
    return ProcessedFile(
        rel_path=scanned.rel_path,
        category=scanned.category,
        content=rendered,
        language=lang,
        action=action,
        original_size_bytes=scanned.size_bytes,
        original_lines=orig_lines,
        processed_lines=proc_lines,
    )


def _flatten_json_record(obj: dict[str, object], prefix: str = "", depth: int = 0) -> dict[str, object]:
    """Flatten nested JSONL metric dicts up to depth 2, stripping any UTF-8 BOM from keys."""
    flat: dict[str, object] = {}
    for k, v in obj.items():
        clean_k = _strip_bom(str(k))
        key = f"{prefix}.{clean_k}" if prefix else clean_k
        if isinstance(v, dict) and depth < 1:
            flat.update(_flatten_json_record(v, prefix=key, depth=depth + 1))
        elif isinstance(v, (list, tuple)):
            continue
        else:
            flat[key] = v
    return flat


def _condense_jsonl_log(scanned: ScannedFile, profile: Profile) -> ProcessedFile:
    """Single-pass O(1) memory streaming condenser for `.jsonl` / `.ndjson` logs with dynamic column union."""
    headers: list[str] = []
    col_to_idx: dict[str, int] = {}
    trackers: list[_ColumnTracker] = []
    progress_key: str | None = None
    progress_idx: int | None = None

    head_rows: list[_RowSnapshot] = []
    tail_rows: deque[_RowSnapshot] = deque(maxlen=TAIL_ROWS_KEEP)
    best_row_pool: dict[int, _RowSnapshot] = {}
    prev_healthy_lines: deque[str] = deque(maxlen=2)
    short_raw_lines: list[str] = []
    anomaly = _AnomalyTracker()

    total_data_rows = 0

    with _open_scanned_stream(scanned, newline="\n") as fh:
        for raw_ln in _clean_line_stream(fh):
            stripped = _strip_bom(raw_ln)
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue

            total_data_rows += 1
            if total_data_rows <= SHORT_TABLE_MAX_ROWS and scanned.size_bytes <= SHORT_TABLE_MAX_BYTES:
                short_raw_lines.append(stripped)

            flat = _flatten_json_record(parsed)
            for key in flat:
                if key not in col_to_idx and len(headers) < MAX_TRACKED_COLS:
                    idx = len(headers)
                    col_to_idx[key] = idx
                    headers.append(key)
                    trackers.append(
                        _ColumnTracker(
                            name=key,
                            col_index=idx,
                            excluded=is_non_metric_column(key),
                            direction=infer_metric_direction(key),
                        )
                    )
                    progress_key, progress_idx = _resolve_progress_col(headers)

            cells_list = [""] * len(headers)
            bad_cols: dict[str, str] = {}
            numeric_updates: list[tuple[_ColumnTracker, float, str]] = []

            for key, val in flat.items():
                idx = col_to_idx.get(key)
                if idx is None:
                    continue
                if val is None or isinstance(val, bool):
                    cells_list[idx] = "" if val is None else str(val)
                    continue
                if isinstance(val, (int, float)):
                    fval = float(val)
                    disp = (
                        f"{val:.6g}"
                        if isinstance(val, float) and not (math.isnan(fval) or math.isinf(fval))
                        else str(val)
                    )
                    cells_list[idx] = disp
                    if math.isnan(fval) or math.isinf(fval):
                        bad_cols[key] = str(val)
                    else:
                        numeric_updates.append((trackers[idx], fval, disp))
                else:
                    s_val = _truncate_cell(str(val))
                    cells_list[idx] = s_val
                    kind, fval_parsed = _parse_cell_value(s_val)
                    if kind == "anomaly":
                        bad_cols[key] = s_val
                    elif kind == "number" and fval_parsed is not None:
                        numeric_updates.append((trackers[idx], fval_parsed, s_val))

            cells = tuple(cells_list)
            if progress_idx is not None and progress_idx < len(cells) and cells[progress_idx]:
                prog_label = f"{progress_key}={cells[progress_idx]}"
            else:
                prog_label = f"row={total_data_rows}"

            row_became_best = False
            for tracker, fval, disp in numeric_updates:
                prev_best_row = tracker.best_row_idx
                tracker.observe(fval, disp, total_data_rows, prog_label)
                if tracker.best_row_idx == total_data_rows and tracker.best_row_idx != prev_best_row:
                    row_became_best = True

            raw_compact = ",".join(cells)
            snap = _RowSnapshot(
                row_idx=total_data_rows,
                progress_label=prog_label,
                cells=cells,
                raw_line=stripped[:240],
            )
            if len(head_rows) < HEAD_ROWS_KEEP:
                head_rows.append(snap)
            tail_rows.append(snap)

            if row_became_best:
                best_row_pool[total_data_rows] = snap
                if len(best_row_pool) > len(trackers) + 4:
                    active_rows = {t.best_row_idx for t in trackers if t.best_row_idx is not None}
                    best_row_pool = {k: v for k, v in best_row_pool.items() if k in active_rows}

            if bad_cols:
                anomaly.record_row(total_data_rows, prog_label, bad_cols, stripped[:240], prev_healthy_lines)
            else:
                prev_healthy_lines.append(raw_compact[:240])

    if not headers:
        return ProcessedFile(
            rel_path=scanned.rel_path,
            category=scanned.category,
            content="",
            language="json",
            action=BudgetAction.KEPT.value,
            original_size_bytes=scanned.size_bytes,
            original_lines=0,
            processed_lines=0,
        )

    is_short = total_data_rows <= SHORT_TABLE_MAX_ROWS and scanned.size_bytes <= SHORT_TABLE_MAX_BYTES
    rendered, action, orig_lines = _assemble_condensed_table(
        headers=headers,
        delimiter=",",
        total_data_rows=total_data_rows,
        total_raw_cols=len(headers),
        size_bytes=scanned.size_bytes,
        short_raw_lines=short_raw_lines,
        head_rows=head_rows,
        tail_rows=tail_rows,
        row_lookup_pool=best_row_pool,
        trackers=trackers,
        anomaly=anomaly,
        profile=profile,
        is_headerless_matrix=False,
    )
    proc_lines = rendered.count("\n") + (1 if rendered and not rendered.endswith("\n") else 0)
    return ProcessedFile(
        rel_path=scanned.rel_path,
        category=scanned.category,
        content=rendered,
        language="json" if is_short else "csv",
        action=action,
        original_size_bytes=scanned.size_bytes,
        original_lines=orig_lines,
        processed_lines=proc_lines,
    )


def _normalize_log_line(raw_line: str) -> tuple[str | None, bool]:
    """Strip carriage-return overwrites & detect `tqdm` progress-bar noise."""
    stripped_nl = raw_line.rstrip("\r\n")
    if "\r" in stripped_nl:
        parts = [seg for seg in stripped_nl.split("\r") if seg.strip()]
        if not parts:
            return ("", False)
        candidate = parts[-1]
        had_cr = len(parts) > 1 or stripped_nl.startswith("\r")
    else:
        candidate = stripped_nl
        had_cr = False

    no_ansi = _ANSI_ESCAPE_RE.sub("", candidate)
    if _TQDM_BAR_RE.search(no_ansi):
        return (None, True)
    if had_cr and re.search(r"\b\d+/\d+\b", no_ansi) and len(no_ansi) < 160:
        return (None, True)
    return (no_ansi.rstrip(), False)


def _condense_plain_text_log(scanned: ScannedFile, profile: Profile) -> ProcessedFile:
    """Single-pass bounded-memory condenser for `.log`, `.out`, and `.err` training outputs."""
    head_cap = 15 if profile == Profile.PAPER else (20 if profile == Profile.DEBUG else 50)
    tail_cap = 20 if profile == Profile.PAPER else (60 if profile == Profile.DEBUG else 100)

    head_lines: list[tuple[int, str]] = []
    tail_lines: deque[tuple[int, str]] = deque(maxlen=tail_cap)
    full_buffer: list[str] = []

    eval_priority_lines: list[tuple[int, str]] = []
    eval_fallback_lines: list[tuple[int, str]] = []
    seen_eval_norm: set[str] = set()

    exception_blocks: list[tuple[int, list[str]]] = []
    seen_exc_signatures: dict[str, int] = {}
    active_tb_start: int = 0
    active_tb_lines: list[str] = []
    in_traceback = False
    post_tb_countdown = 0
    pre_context: deque[tuple[int, str]] = deque(maxlen=2)

    raw_line_count = 0
    valid_line_count = 0
    filtered_progress_count = 0

    def _finalize_traceback() -> None:
        nonlocal in_traceback, active_tb_lines, post_tb_countdown
        if not active_tb_lines:
            in_traceback = False
            post_tb_countdown = 0
            return
        sig = "\n".join(ln.strip() for ln in active_tb_lines[-4:])
        if sig in seen_exc_signatures:
            seen_exc_signatures[sig] += 1
        elif len(exception_blocks) < 20:
            seen_exc_signatures[sig] = 1
            exception_blocks.append((active_tb_start, list(active_tb_lines)))
        active_tb_lines = []
        in_traceback = False
        post_tb_countdown = 0

    with _open_scanned_stream(scanned, newline="\n") as fh:
        for raw_ln in _clean_line_stream(fh):
            raw_line_count += 1
            cleaned, is_prog = _normalize_log_line(raw_ln)
            if is_prog:
                filtered_progress_count += 1
                continue
            assert cleaned is not None
            if not cleaned.strip() and valid_line_count == 0:
                continue

            valid_line_count += 1
            if profile == Profile.FULL and valid_line_count <= 255:
                full_buffer.append(cleaned)

            if len(head_lines) < head_cap:
                head_lines.append((valid_line_count, cleaned))
            tail_lines.append((valid_line_count, cleaned))

            if profile in (Profile.DEBUG, Profile.FULL):
                if _TRACEBACK_START_RE.match(cleaned):
                    if in_traceback and post_tb_countdown > 0:
                        _finalize_traceback()
                    if not in_traceback:
                        in_traceback = True
                        post_tb_countdown = 0
                        active_tb_start = pre_context[0][0] if pre_context else valid_line_count
                        active_tb_lines = [txt for _, txt in pre_context]
                    active_tb_lines.append(cleaned)
                elif in_traceback:
                    active_tb_lines.append(cleaned)
                    if len(active_tb_lines) >= 120:
                        _finalize_traceback()
                    elif post_tb_countdown > 0:
                        post_tb_countdown -= 1
                        if post_tb_countdown == 0:
                            _finalize_traceback()
                    elif _CHAINED_EXC_RE.match(cleaned):
                        post_tb_countdown = 0
                    elif (
                        len(active_tb_lines) >= 3
                        and not cleaned.startswith((" ", "\t"))
                        and _EXCEPTION_FINAL_LINE_RE.match(cleaned)
                    ):
                        post_tb_countdown = 2
                elif _STANDALONE_FATAL_RE.search(cleaned):
                    sig = cleaned.strip()
                    if sig in seen_exc_signatures:
                        seen_exc_signatures[sig] += 1
                    elif len(exception_blocks) < 20:
                        seen_exc_signatures[sig] = 1
                        ctx_block = [txt for _, txt in pre_context] + [cleaned]
                        start_no = pre_context[0][0] if pre_context else valid_line_count
                        exception_blocks.append((start_no, ctx_block))

            if profile in (Profile.PAPER, Profile.FULL) and cleaned.strip():
                if _PAPER_EVAL_LINE_RE.search(cleaned):
                    norm_key = re.sub(r"\s+", " ", cleaned.strip())
                    if norm_key not in seen_eval_norm:
                        if not _BATCH_STEP_SPAM_RE.match(cleaned):
                            if len(eval_priority_lines) < 35:
                                eval_priority_lines.append((valid_line_count, cleaned))
                                seen_eval_norm.add(norm_key)
                        elif len(eval_fallback_lines) < 10:
                            eval_fallback_lines.append((valid_line_count, cleaned))
                            seen_eval_norm.add(norm_key)

            if cleaned.strip():
                pre_context.append((valid_line_count, cleaned))

    if in_traceback:
        _finalize_traceback()

    if profile == Profile.FULL and valid_line_count <= 250:
        header_note = (
            f"# [paperpack: stripped {filtered_progress_count:,} tqdm/progress-bar line(s)]\n"
            if filtered_progress_count > 0
            else ""
        )
        body = header_note + "\n".join(full_buffer).rstrip() + ("\n" if full_buffer else "")
        action = BudgetAction.CONDENSED.value if filtered_progress_count > 0 else BudgetAction.KEPT.value
        return ProcessedFile(
            rel_path=scanned.rel_path,
            category=scanned.category,
            content=body,
            language="text",
            action=action,
            original_size_bytes=scanned.size_bytes,
            original_lines=raw_line_count,
            processed_lines=body.count("\n"),
        )

    out_sections: list[str] = [
        (
            f"# [paperpack: condensed log ({raw_line_count:,} raw lines, "
            f"{filtered_progress_count:,} progress-bar lines filtered, profile={profile.value})]"
        )
    ]

    emitted_line_nos: set[int] = set()
    if head_lines:
        out_sections.append(f"--- [Log Header: first {len(head_lines)} valid lines] ---")
        for lno, txt in head_lines:
            out_sections.append(txt)
            emitted_line_nos.add(lno)

    if profile in (Profile.DEBUG, Profile.FULL) and exception_blocks:
        out_sections.append(f"\n--- [Extracted Exceptions & Tracebacks ({len(exception_blocks)} distinct block(s))] ---")
        for idx, (start_no, blk_lines) in enumerate(exception_blocks, start=1):
            sig = "\n".join(ln.strip() for ln in blk_lines[-4:])
            only_line_sig = blk_lines[-1].strip()
            repeats = max(seen_exc_signatures.get(sig, 1), seen_exc_signatures.get(only_line_sig, 1))
            rep_note = f" (repeated {repeats}x)" if repeats > 1 else ""
            out_sections.append(f"[Exception #{idx} near valid line {start_no}{rep_note}]")
            out_sections.extend(blk_lines)

    if profile in (Profile.PAPER, Profile.FULL):
        chosen_eval = eval_priority_lines if eval_priority_lines else eval_fallback_lines
        tail_nos = {lno for lno, _ in tail_lines}
        unique_eval = [(lno, txt) for lno, txt in chosen_eval if lno not in emitted_line_nos and lno not in tail_nos]
        if unique_eval:
            out_sections.append(f"\n--- [Evaluation & Key Metric Lines ({len(unique_eval)} lines)] ---")
            for lno, txt in unique_eval:
                out_sections.append(txt)
                emitted_line_nos.add(lno)

    remaining_tail = [(lno, txt) for lno, txt in tail_lines if lno not in emitted_line_nos]
    if remaining_tail:
        out_sections.append(f"\n--- [Log Tail: last {len(remaining_tail)} valid lines] ---")
        for _, txt in remaining_tail:
            out_sections.append(txt)

    rendered = "\n".join(out_sections).rstrip() + "\n"
    proc_lines = rendered.count("\n")
    was_condensed = (
        filtered_progress_count > 0
        or valid_line_count > (len(head_lines) + len(remaining_tail))
        or bool(exception_blocks)
    )
    return ProcessedFile(
        rel_path=scanned.rel_path,
        category=scanned.category,
        content=rendered,
        language="text",
        action=BudgetAction.CONDENSED.value if was_condensed else BudgetAction.KEPT.value,
        original_size_bytes=scanned.size_bytes,
        original_lines=raw_line_count,
        processed_lines=proc_lines,
    )


def process_experiment_log(scanned: ScannedFile, profile: Profile) -> ProcessedFile:
    """Dispatch `EXPERIMENT_LOG` file directly from disk to structured or plain-text streaming condenser."""
    ext = scanned.extension.lower()
    if ext in {".csv", ".tsv"}:
        return _condense_delimited_table(scanned, profile)
    if ext in {".jsonl", ".ndjson"}:
        return _condense_jsonl_log(scanned, profile)
    return _condense_plain_text_log(scanned, profile)
