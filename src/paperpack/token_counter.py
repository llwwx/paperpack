"""Zero-network offline token estimator, optional offline-cached tiktoken adapter, and budget planner."""

from __future__ import annotations

import importlib.util
import math
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from paperpack.models import (
    BudgetAction,
    FileCategory,
    ProcessedFile,
    Profile,
    ScannedFile,
    TokenReport,
)

# SHA-1 cache filename used by `tiktoken` for `cl100k_base.tiktoken`
_CL100K_CACHE_SHA1 = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"

_HEURISTIC_TOKEN_RE = re.compile(
    r"(?P<cjk>[\u3000-\u303f\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef])"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<num>\d+(?:\.\d+)?)"
    r"|(?P<ws>[ \t]+)"
    r"|(?P<nl>\n+)"
    r"|(?P<punct>[^\sA-Za-z0-9_\u3000-\u303f\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef])"
)


class TokenCounter(Protocol):
    """Protocol implemented by offline heuristic and cached `tiktoken` estimators."""

    @property
    def backend_name(self) -> str: ...

    def count(self, text: str) -> int: ...


class HeuristicTokenCounter:
    """Pure stdlib zero-network token estimator tuned for Python, LaTeX, logs, and CJK text."""

    @property
    def backend_name(self) -> str:
        return "offline-heuristic"

    def count(self, text: str) -> int:
        if not text:
            return 0
        acc = 0.0
        for m in _HEURISTIC_TOKEN_RE.finditer(text):
            kind = m.lastgroup
            tok = m.group(0)
            if kind == "cjk":
                acc += 1.5
            elif kind == "word":
                length = len(tok)
                if length <= 4:
                    acc += 1.0
                else:
                    acc += math.ceil(length / 4.2)
            elif kind == "num":
                acc += max(1, math.ceil(len(tok) / 3.0))
            elif kind == "ws":
                if len(tok) >= 4:
                    acc += len(tok) / 4.0
            elif kind == "nl":
                acc += 0.5 * len(tok)
            else:
                acc += 0.75
        return max(1, int(math.ceil(acc)))


class _TiktokenEncodingProto(Protocol):
    def encode(self, text: str, *, disallowed_special: tuple[str, ...] = ()) -> list[int]: ...


class OfflineTiktokenCounter:
    """Adapter around `tiktoken` invoked ONLY when local BPE vocabulary cache is already present."""

    def __init__(self, encoding: _TiktokenEncodingProto, encoding_name: str = "cl100k_base") -> None:
        self._encoding = encoding
        self._encoding_name = encoding_name

    @property
    def backend_name(self) -> str:
        return f"tiktoken:{self._encoding_name}"

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))


def _has_local_tiktoken_cache() -> bool:
    """Verify on disk that `cl100k_base` BPE vocabulary cache exists before calling `tiktoken`.

    This prevents `tiktoken.get_encoding` from ever opening an outbound HTTP connection.
    """
    candidate_dirs: list[Path] = []
    for env_key in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            candidate_dirs.append(Path(raw))
    candidate_dirs.append(Path(tempfile.gettempdir()) / "data-gym-cache")

    for d in candidate_dirs:
        cache_file = d / _CL100K_CACHE_SHA1
        try:
            if cache_file.is_file() and cache_file.stat().st_size > 10_000:
                return True
        except OSError:
            continue
    return False


def get_token_counter(*, prefer_tiktoken: bool = True) -> TokenCounter:
    """Return an offline-safe `TokenCounter`, falling back silently to `HeuristicTokenCounter`."""
    if prefer_tiktoken and importlib.util.find_spec("tiktoken") is not None and _has_local_tiktoken_cache():
        try:
            import tiktoken  # type: ignore[import-not-found]

            enc = tiktoken.get_encoding("cl100k_base")
            return OfflineTiktokenCounter(enc, "cl100k_base")
        except Exception:
            return HeuristicTokenCounter()
    return HeuristicTokenCounter()


def _eviction_priority(item: ProcessedFile, profile: Profile) -> int:
    """Lower integer = evicted/truncated FIRST when `--max-tokens` is exceeded."""
    lower_path = item.rel_path.lower()
    if profile == Profile.PAPER:
        if item.category == FileCategory.BOILERPLATE_CODE:
            return 0
        if lower_path.endswith(".bib"):
            return 1
        if lower_path.startswith("readme") or lower_path.endswith(".md"):
            return 2
        if item.category == FileCategory.CORE_CODE:
            return 3
        if item.category == FileCategory.CONFIG_AND_PAPER:
            return 4
        return 5
    if profile == Profile.DEBUG:
        if lower_path.endswith((".bib", ".tex")):
            return 0
        if lower_path.startswith("readme") or lower_path.endswith(".md"):
            return 1
        if item.category == FileCategory.BOILERPLATE_CODE:
            return 2
        if item.category == FileCategory.CORE_CODE:
            return 3
        if item.category == FileCategory.CONFIG_AND_PAPER:
            return 4
        return 5
    # Profile.FULL
    if lower_path.endswith((".bib", ".tex")):
        return 0
    if item.category == FileCategory.BOILERPLATE_CODE:
        return 1
    if item.category == FileCategory.CONFIG_AND_PAPER:
        return 2
    if item.category == FileCategory.CORE_CODE:
        return 3
    return 4


def apply_content_token_budget(
    experiment_files: list[ProcessedFile],
    code_and_config_files: list[ProcessedFile],
    *,
    max_tokens: int | None,
    overhead_reserve: int,
    profile: Profile,
    counter: TokenCounter,
) -> tuple[list[ProcessedFile], list[ProcessedFile], list[str], int, int, bool]:
    """Enforce `--max-tokens` across processed files deterministically.

    Returns:
        `(kept_experiments, kept_code_configs, omitted_paths, truncated_count, omitted_count, exceeded)`
    """
    if max_tokens is None:
        return (experiment_files, code_and_config_files, [], 0, 0, False)

    all_entries = list(experiment_files) + list(code_and_config_files)
    current_total = sum(e.packed_tokens for e in all_entries) + overhead_reserve
    if current_total <= max_tokens:
        return (experiment_files, code_and_config_files, [], 0, 0, False)

    exceeded = True
    available_for_files = max(0, max_tokens - overhead_reserve)
    excess = sum(e.packed_tokens for e in all_entries) - available_for_files

    # Sort candidates to evict lowest-priority, largest-token files first
    indexed = list(enumerate(all_entries))
    eviction_order = sorted(
        indexed,
        key=lambda pair: (_eviction_priority(pair[1], profile), -pair[1].packed_tokens, pair[1].rel_path),
    )

    omitted_indices: set[int] = set()
    omitted_paths: list[str] = []
    truncated_count = 0
    omitted_count = 0

    for idx, entry in eviction_order:
        if excess <= 0:
            break
        if entry.packed_tokens <= excess + 40:
            excess -= entry.packed_tokens
            omitted_indices.add(idx)
            omitted_paths.append(entry.rel_path)
            omitted_count += 1
        else:
            target_tokens = max(32, entry.packed_tokens - excess)
            ratio = target_tokens / max(1, entry.packed_tokens)
            keep_chars = max(80, int(len(entry.content) * ratio * 0.85))
            truncated_body = (
                entry.content[:keep_chars].rstrip()
                + "\n# ... [paperpack: truncated to satisfy --max-tokens budget] ...\n"
            )
            new_tok = counter.count(truncated_body)
            if new_tok >= entry.packed_tokens:
                # A short prefix plus a truncation marker may cost more than the input.
                excess -= entry.packed_tokens
                omitted_indices.add(idx)
                omitted_paths.append(entry.rel_path)
                omitted_count += 1
                continue
            # Retries always start from the complete, sanitized text.
            all_entries[idx] = replace(
                entry,
                content=truncated_body,
                processed_lines=truncated_body.count("\n"),
                packed_tokens=new_tok,
                action=BudgetAction.TRUNCATED_BY_BUDGET.value,
            )
            excess -= entry.packed_tokens - new_tok
            truncated_count += 1

    exp_len = len(experiment_files)
    kept_exp = [e for i, e in enumerate(all_entries[:exp_len]) if i not in omitted_indices]
    kept_code = [e for i, e in enumerate(all_entries[exp_len:], start=exp_len) if i not in omitted_indices]
    return (kept_exp, kept_code, sorted(omitted_paths), truncated_count, omitted_count, exceeded)


# Threshold above which raw token count is extrapolated from sampled byte density
RAW_TOKEN_EXTRAPOLATION_BYTES: int = 65_536
RAW_TOKEN_SAMPLE_WINDOW_BYTES: int = 16_384


def estimate_scanned_raw_tokens(sf: ScannedFile, counter: TokenCounter) -> int:
    """Compute exact raw tokens for regular text files, or extrapolate via byte-density sampling for oversized streamed files."""
    if sf.category == FileCategory.BINARY_ARTIFACT or sf.is_binary or sf.size_bytes <= 0:
        return 0

    raw_text = sf.raw_text or ""
    # If we already have the complete text in memory and it is within full-count threshold, count directly
    if not sf.is_streamed_from_disk and not sf.was_size_truncated and sf.size_bytes <= RAW_TOKEN_EXTRAPOLATION_BYTES:
        return counter.count(raw_text)

    if sf.size_bytes <= RAW_TOKEN_EXTRAPOLATION_BYTES and sf.abs_path.is_file():
        try:
            full_bytes = sf.abs_path.read_bytes()
            text = full_bytes.decode("utf-8", errors="replace")
            return counter.count(text)
        except OSError:
            return counter.count(raw_text)

    # Oversized log / JSON / truncated file: sample head + tail windows from disk for O(1) density extrapolation
    sample_bytes = b""
    if sf.abs_path.is_file():
        try:
            with open(sf.abs_path, "rb") as fh:
                head_chunk = fh.read(RAW_TOKEN_SAMPLE_WINDOW_BYTES)
                if sf.size_bytes > RAW_TOKEN_SAMPLE_WINDOW_BYTES * 2:
                    fh.seek(max(0, sf.size_bytes - RAW_TOKEN_SAMPLE_WINDOW_BYTES))
                    tail_chunk = fh.read(RAW_TOKEN_SAMPLE_WINDOW_BYTES)
                    sample_bytes = head_chunk + b"\n" + tail_chunk
                else:
                    sample_bytes = head_chunk
        except OSError:
            sample_bytes = raw_text.encode("utf-8", errors="ignore")
    else:
        sample_bytes = raw_text.encode("utf-8", errors="ignore")

    if not sample_bytes:
        return 0
    sample_text = sample_bytes.decode("utf-8", errors="replace")
    sample_tokens = counter.count(sample_text)
    density = sample_tokens / max(1, len(sample_bytes))
    return max(sample_tokens, int(round(density * sf.size_bytes)))


def summarize_content(
    experiment_files: list[ProcessedFile], code_and_config_files: list[ProcessedFile]
) -> dict[str, int]:
    """Aggregate the surviving content without re-reading omitted source files."""
    totals = {cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE}
    for item in experiment_files + code_and_config_files:
        totals[item.category.value] += item.packed_tokens
    return totals


def summarize_tokens(
    scanned_files: list[ScannedFile],
    experiment_files: list[ProcessedFile],
    code_and_config_files: list[ProcessedFile],
    *,
    counter: TokenCounter,
    max_tokens_budget: int | None = None,
    budget_exceeded: bool = False,
    files_truncated_by_budget: int = 0,
    files_omitted_by_budget: int = 0,
) -> TokenReport:
    """Compute category-level and repository-level token and binary-skip totals."""
    cat_raw: dict[str, int] = {cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE}

    binary_bytes = 0
    binary_count = 0
    raw_total = 0

    raw_by_path: dict[str, int] = {
        pf.rel_path: pf.raw_tokens for pf in (list(experiment_files) + list(code_and_config_files)) if pf.raw_tokens > 0
    }

    for sf in scanned_files:
        if sf.category == FileCategory.BINARY_ARTIFACT or sf.is_binary:
            binary_bytes += sf.size_bytes
            binary_count += 1
            continue
        tok = raw_by_path.get(sf.rel_path)
        if tok is None:
            tok = estimate_scanned_raw_tokens(sf, counter)
        cat_raw[sf.category.value] = cat_raw.get(sf.category.value, 0) + tok
        raw_total += tok

    cat_packed = summarize_content(experiment_files, code_and_config_files)
    content_packed_total = sum(cat_packed.values())

    return TokenReport(
        backend=counter.backend_name,
        raw_tokens=raw_total,
        content_packed_tokens=content_packed_total,
        packed_tokens=content_packed_total,
        binary_bytes_skipped=binary_bytes,
        binary_files_count=binary_count,
        category_raw_tokens=cat_raw,
        category_packed_tokens=cat_packed,
        max_tokens_budget=max_tokens_budget,
        budget_exceeded=budget_exceeded,
        files_truncated_by_budget=files_truncated_by_budget,
        files_omitted_by_budget=files_omitted_by_budget,
    )
