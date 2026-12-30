"""Plan the content budget against complete, rendered Markdown or XML bundles."""

from __future__ import annotations

from dataclasses import replace

from paperpack.models import PackResult
from paperpack.renderers.writer import render_pack_result
from paperpack.token_counter import TokenCounter, apply_content_token_budget, summarize_content


class BudgetExceeded(ValueError):
    """The strict planner could not produce a document within the selected limit."""

    def __init__(self, *, measured: int, limit: int, backend: str) -> None:
        self.measured = measured
        self.limit = limit
        self.backend = backend
        super().__init__(
            f"Strict budget exceeded ({backend}). Smallest document tried: {measured} tokens, "
            f"limit: {limit}. Narrow the input with --exclude or raise --max-tokens."
        )


def _render_counted(result: PackResult, counter: TokenCounter) -> PackResult:
    """Include the summary's own digits. Always gate on the actual final string."""
    for _ in range(4):
        result.rendered_output = render_pack_result(result)
        measured = counter.count(result.rendered_output)
        if measured == result.token_report.packed_tokens:
            break
        result.token_report.packed_tokens = measured
    return result


def _candidate(original: PackResult, allowance: int, counter: TokenCounter) -> PackResult:
    experiments, documents, omitted, truncated_count, omitted_count, trimmed = apply_content_token_budget(
        original.experiment_files,
        original.code_and_config_files,
        max_tokens=allowance,
        overhead_reserve=0,
        profile=original.config.profile,
        counter=counter,
    )
    categories = summarize_content(experiments, documents)
    report = replace(
        original.token_report,
        category_packed_tokens=categories,
        content_packed_tokens=sum(categories.values()),
        packed_tokens=sum(categories.values()),
        budget_exceeded=trimmed,
        files_truncated_by_budget=truncated_count,
        files_omitted_by_budget=omitted_count,
    )
    result = replace(
        original,
        experiment_files=experiments,
        code_and_config_files=documents,
        omitted_by_budget=omitted,
        token_report=report,
    )
    return _render_counted(result, counter)


def fit_document(original: PackResult, counter: TokenCounter) -> PackResult:
    """Reuse the scan and raw counts while adjusting the content allowance."""
    limit = original.config.max_tokens
    if limit is None:
        return _render_counted(original, counter)
    if not original.config.strict_budget:
        reserve = min(limit // 4, max(160, counter.count(original.directory_tree) + 180))
        return _candidate(original, limit - reserve, counter)

    allowance = min(limit, original.token_report.content_packed_tokens)
    smallest: int | None = None
    # Headings, escaped text and omission notices vary as entries are dropped.
    # Bound the work even for repositories containing thousands of tiny files.
    for attempt in range(9):
        if attempt == 8:
            allowance = 0
        candidate = _candidate(original, allowance, counter)
        measured = candidate.token_report.packed_tokens
        if measured <= limit:
            return candidate
        smallest = measured if smallest is None else min(smallest, measured)
        if not allowance or not candidate.token_report.content_packed_tokens:
            break
        # Reduce by the measured overrun, allowing headers to shrink on each retry.
        next_target = candidate.token_report.content_packed_tokens - (measured - limit)
        allowance = min(allowance - 1, max(allowance // 2, next_target))
    assert smallest is not None
    raise BudgetExceeded(measured=smallest, limit=limit, backend=counter.backend_name)
