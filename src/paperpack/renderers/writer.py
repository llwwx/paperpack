"""Markdown and XML 6-section bundle renderers, atomic writer, and Rich diagnostic reporter."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr as xml_quoteattr

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from paperpack import __version__
from paperpack.models import (
    FileCategory,
    OutputFormat,
    PackResult,
    ProcessedFile,
    Profile,
    format_bytes,
)

_BACKTICK_RUN_RE = re.compile(r"`+")

# Illegal XML 1.0 control characters (even inside CDATA, Expat rejects these!)
_ILLEGAL_XML10_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def compute_markdown_fence(content: str, *, min_len: int = 3) -> str:
    """Return a backtick fence strictly longer than any contiguous backtick run inside `content`."""
    runs = _BACKTICK_RUN_RE.findall(content)
    max_inner = max((len(run) for run in runs), default=0)
    return "`" * max(min_len, max_inner + 1)


def wrap_markdown_code_block(content: str, language: str = "") -> str:
    """Wrap `content` in a breakout-proof dynamic backtick code block."""
    fence = compute_markdown_fence(content, min_len=3)
    body = content if content.endswith("\n") else (content + "\n")
    if not content:
        body = "\n"
    return f"{fence}{language}\n{body}{fence}"


def _clean_xml10_text(text: str) -> str:
    return _ILLEGAL_XML10_CHARS_RE.sub("\ufffd", text)


def _xml_attr(value: object) -> str:
    return xml_quoteattr(_clean_xml10_text(str(value)))


def _xml_text(value: object) -> str:
    return xml_escape(_clean_xml10_text(str(value)))


def wrap_xml_cdata(content: str) -> str:
    """Safely wrap arbitrary text in XML 1.0 CDATA, splitting any literal `]]>` sequence."""
    cleaned = _clean_xml10_text(content)
    safe_inner = cleaned.replace("]]>", "]]]]><![CDATA[>")
    return f"<![CDATA[{safe_inner}]]>"


def sort_code_and_config_files(
    files: list[ProcessedFile],
    profile: Profile,
) -> list[ProcessedFile]:
    """Order Section 6 files deterministically with `CORE_CODE` prioritized ahead of `BOILERPLATE_CODE`."""

    def _group_rank(item: ProcessedFile) -> tuple[int, str]:
        name_lower = PurePosixPath(item.rel_path).name.lower()
        ext_lower = PurePosixPath(item.rel_path).suffix.lower()
        is_readme = name_lower.startswith("readme")
        is_env = name_lower in {
            "pyproject.toml",
            "pipfile",
            "dockerfile",
            "makefile",
            "setup.cfg",
        } or name_lower.startswith(("requirements", "environment"))
        is_tex = ext_lower in {".tex", ".sty", ".cls"}
        is_bib = ext_lower == ".bib"
        is_ipynb = ext_lower == ".ipynb"

        if profile == Profile.PAPER:
            if is_readme:
                rank = 0
            elif item.category == FileCategory.CORE_CODE:
                rank = 1
            elif item.category == FileCategory.CONFIG_AND_PAPER and not (is_tex or is_bib or is_ipynb):
                rank = 2
            elif is_tex:
                rank = 3
            elif is_ipynb:
                rank = 4
            elif is_bib:
                rank = 5
            else:
                rank = 6
        elif profile == Profile.DEBUG:
            if is_env:
                rank = 0
            elif item.category == FileCategory.CONFIG_AND_PAPER and not (is_readme or is_tex or is_bib):
                rank = 1
            elif item.category == FileCategory.CORE_CODE:
                rank = 2
            elif item.category == FileCategory.BOILERPLATE_CODE:
                rank = 3
            elif is_readme:
                rank = 4
            else:
                rank = 5
        else:
            # Profile.FULL
            if is_readme:
                rank = 0
            elif item.category == FileCategory.CORE_CODE:
                rank = 1
            elif item.category == FileCategory.CONFIG_AND_PAPER and not (is_tex or is_bib):
                rank = 2
            elif is_tex or is_bib:
                rank = 3
            else:
                rank = 4

        return (rank, item.rel_path)

    return sorted(files, key=_group_rank)


def render_markdown(result: PackResult) -> str:
    """Render `PackResult` in the canonical 6-section Markdown format."""
    cfg = result.config
    tr = result.token_report
    ss = result.sanitize_stats

    total_artifact_files = len(result.individual_artifacts) + sum(g.file_count for g in result.aggregated_artifacts)
    total_artifact_bytes = sum(a.size_bytes for a in result.individual_artifacts) + sum(
        g.total_bytes for g in result.aggregated_artifacts
    )

    budget_str = "unlimited"
    if tr.max_tokens_budget is not None:
        mode = "strict document cap" if cfg.strict_budget else "planning target"
        budget_str = (
            f"{tr.max_tokens_budget:,} tokens ({mode}, "
            f"{tr.files_truncated_by_budget} truncated, {tr.files_omitted_by_budget} omitted)"
        )

    lines: list[str] = [
        "# Paperpack Repository Context",
        "",
        "## 1. AI Context Guide",
        "",
        f"- **Generator**: `paperpack v{__version__}`",
        f"- **Active Profile**: `{cfg.profile.value}`",
        f"- **Sanitization**: `{'enabled' if cfg.sanitize_enabled else 'disabled'}`",
        "- **Reading Legend**:",
        "  - `[PROJECT_ROOT]`, `[COMPUTE_MOUNT]`, `[USER_HOME]`, `[LOCAL_PATH]`, `[REDACTED_SECRET]`, `[REDACTED_IP]`: Host paths, compute mounts, network IPs, and secrets redacted for double-blind & security compliance.",
        "  - `# ... [paperpack: folded boilerplate body, N lines] ...`: Boilerplate code folded via AST while preserving signatures, docstrings, and `argparse` hyperparameters.",
        "  - `[BEST: metric=value (MIN|MAX)]` / `[ANOMALY ALERT]`: Streaming experiment log optimal epochs and numerical divergence warnings.",
        "  - `Artifact Manifest`: Binary weights and large dataset slices are indexed by metadata without loading raw binary bytes.",
        "",
        "## 2. Repository Summary & Token Report",
        "",
        "- **Root Placeholder**: `[PROJECT_ROOT]`",
        f"- **Token Counter Backend**: `{tr.backend}`",
        f"- **Raw Text Tokens**: `{tr.raw_tokens:,}`",
        f"- **Packed Content Tokens**: `{tr.content_packed_tokens:,}`",
        f"- **Final Document Tokens**: `{tr.packed_tokens:,}` (`{tr.compression_ratio * 100.0:.1f}%` content reduction)",
        f"- **Binary Artifacts Skipped**: `{tr.binary_files_count:,}` files (`{format_bytes(tr.binary_bytes_skipped)}` excluded from text stream)",
        f"- **Token Budget**: `{budget_str}`",
        (
            f"- **Sanitization Summary**: `{ss.total:,}` total replacements "
            f"(secrets={ss.secrets_redacted}, project_root={ss.project_root_redacted}, "
            f"compute_mounts={ss.compute_mounts_redacted}, user_homes={ss.user_homes_redacted}, "
            f"local_paths={ss.local_paths_redacted}, ips={ss.ips_redacted})"
        ),
        "",
        "| Category | Files | Raw Bytes | Raw Tokens | Packed Tokens |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for cat in (
        FileCategory.CORE_CODE,
        FileCategory.BOILERPLATE_CODE,
        FileCategory.CONFIG_AND_PAPER,
        FileCategory.EXPERIMENT_LOG,
        FileCategory.BINARY_ARTIFACT,
    ):
        key = cat.value
        lines.append(
            f"| `{key}` | {result.category_counts.get(key, 0):,} | "
            f"{format_bytes(result.category_bytes.get(key, 0))} | "
            f"{tr.category_raw_tokens.get(key, 0):,} | "
            f"{tr.category_packed_tokens.get(key, 0):,} |"
        )

    if result.omitted_by_budget:
        omitted_preview = ", ".join(f"`{p}`" for p in result.omitted_by_budget[:20])
        lines.extend(["", f"- **Omitted by Token Budget**: {omitted_preview}"])

    # Section 3: Directory Tree
    lines.extend(
        [
            "",
            "## 3. Directory Tree",
            "",
            wrap_markdown_code_block(result.directory_tree, "text"),
            "",
            "## 4. Artifact Manifest",
            "",
        ]
    )

    # Section 4: Artifact Manifest
    if not result.individual_artifacts and not result.aggregated_artifacts:
        lines.append("No binary artifacts detected.")
    else:
        lines.extend(
            [
                f"Total binary artifacts: **{total_artifact_files:,} files** (**{format_bytes(total_artifact_bytes)}**).",
                "",
                "| Path / Aggregated Pattern | Kind | Files | Size | Notes |",
                "| :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for art in result.individual_artifacts:
            notes_parts: list[str] = []
            if art.is_model_weight:
                notes_parts.append("priority model weight")
            if art.is_empty_warning:
                notes_parts.append("WARNING: empty artifact (0 B)")
            notes_str = "; ".join(notes_parts) if notes_parts else "-"
            lines.append(f"| `{art.rel_path}` | `{art.artifact_kind}` | 1 | {art.size_human} | {notes_str} |")

        for grp in result.aggregated_artifacts:
            notes_parts = [f"aggregated: {grp.summary_line}"]
            if grp.empty_file_count > 0:
                notes_parts.append(f"WARNING: {grp.empty_file_count} empty file(s)")
            lines.append(
                f"| `{grp.summary_line}` | `{grp.artifact_kind}` | "
                f"{grp.file_count:,} | {grp.size_human} | {'; '.join(notes_parts)} |"
            )

    # Section 5: Condensed Experiment Results
    lines.extend(
        [
            "",
            "## 5. Condensed Experiment Results",
            "",
        ]
    )
    if not result.experiment_files:
        lines.append("No experiment logs detected.")
    else:
        for idx, exp in enumerate(sorted(result.experiment_files, key=lambda f: f.rel_path)):
            if idx > 0:
                lines.append("")
            lines.append(
                f"### `{exp.rel_path}` [`{exp.action}` | {format_bytes(exp.original_size_bytes)} | {exp.packed_tokens:,} tokens]"
            )
            if exp.note:
                lines.append(f"- **Note**: {exp.note}")
            lines.append("")
            lines.append(wrap_markdown_code_block(exp.content, exp.language))

    # Section 6: Code & Config Files
    lines.extend(
        [
            "",
            "## 6. Code & Config Files",
            "",
        ]
    )
    ordered_docs = sort_code_and_config_files(result.code_and_config_files, cfg.profile)
    if not ordered_docs:
        lines.append("No source code or configuration files included.")
    else:
        for idx, doc in enumerate(ordered_docs):
            if idx > 0:
                lines.append("")
            lines.append(
                f"### `{doc.rel_path}` [`{doc.category.value}` | `{doc.action}` | {doc.packed_tokens:,} tokens]"
            )
            if doc.note:
                lines.append(f"- **Note**: {doc.note}")
            lines.append("")
            lines.append(wrap_markdown_code_block(doc.content, doc.language))

    lines.append("")
    return "\n".join(lines)


def render_xml(result: PackResult) -> str:
    """Render `PackResult` in the canonical 6-section well-formed XML 1.0 format."""
    cfg = result.config
    tr = result.token_report
    ss = result.sanitize_stats

    total_artifact_files = len(result.individual_artifacts) + sum(g.file_count for g in result.aggregated_artifacts)
    total_artifact_bytes = sum(a.size_bytes for a in result.individual_artifacts) + sum(
        g.total_bytes for g in result.aggregated_artifacts
    )

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f"<paperpack version={_xml_attr(__version__)} "
            f"profile={_xml_attr(cfg.profile.value)} "
            f'format="xml" '
            f"sanitized={_xml_attr('true' if cfg.sanitize_enabled else 'false')}>"
        ),
        "  <ai_context_guide>",
        f"    <generator>paperpack v{_xml_text(__version__)}</generator>",
        f"    <active_profile>{_xml_text(cfg.profile.value)}</active_profile>",
        f"    <sanitization>{'enabled' if cfg.sanitize_enabled else 'disabled'}</sanitization>",
        (
            "    <legend>Placeholders [PROJECT_ROOT], [COMPUTE_MOUNT], [USER_HOME], [LOCAL_PATH], "
            "[REDACTED_SECRET], and [REDACTED_IP] indicate sanitized host paths, IPs, and secrets. "
            "Artifact Manifest indexes binary checkpoints and aggregated dataset slices (>15 per folder/ext).</legend>"
        ),
        "  </ai_context_guide>",
        (
            f'  <repository_summary root_placeholder="[PROJECT_ROOT]" '
            f"token_backend={_xml_attr(tr.backend)} "
            f"raw_tokens={_xml_attr(tr.raw_tokens)} "
            f"content_packed_tokens={_xml_attr(tr.content_packed_tokens)} "
            f"packed_tokens={_xml_attr(tr.packed_tokens)} "
            f"compression_ratio={_xml_attr(f'{tr.compression_ratio:.4f}')} "
            f"binary_files_skipped={_xml_attr(tr.binary_files_count)} "
            f"binary_bytes_skipped={_xml_attr(tr.binary_bytes_skipped)}>"
        ),
        (
            f"    <sanitization_stats total={_xml_attr(ss.total)} "
            f"secrets={_xml_attr(ss.secrets_redacted)} "
            f"project_root={_xml_attr(ss.project_root_redacted)} "
            f"compute_mounts={_xml_attr(ss.compute_mounts_redacted)} "
            f"user_homes={_xml_attr(ss.user_homes_redacted)} "
            f"local_paths={_xml_attr(ss.local_paths_redacted)} "
            f"ips={_xml_attr(ss.ips_redacted)} />"
        ),
        "    <categories>",
    ]

    for cat in (
        FileCategory.CORE_CODE,
        FileCategory.BOILERPLATE_CODE,
        FileCategory.CONFIG_AND_PAPER,
        FileCategory.EXPERIMENT_LOG,
        FileCategory.BINARY_ARTIFACT,
    ):
        key = cat.value
        lines.append(
            f"      <category name={_xml_attr(key)} "
            f"files={_xml_attr(result.category_counts.get(key, 0))} "
            f"bytes={_xml_attr(result.category_bytes.get(key, 0))} "
            f"raw_tokens={_xml_attr(tr.category_raw_tokens.get(key, 0))} "
            f"packed_tokens={_xml_attr(tr.category_packed_tokens.get(key, 0))} />"
        )

    lines.append("    </categories>")
    if result.omitted_by_budget:
        lines.append("    <omitted_by_budget>")
        for rel_p in result.omitted_by_budget:
            lines.append(f"      <file path={_xml_attr(rel_p)} />")
        lines.append("    </omitted_by_budget>")
    lines.append("  </repository_summary>")

    # Section 3: Directory Tree
    lines.append(f"  <directory_tree>{wrap_xml_cdata(result.directory_tree)}</directory_tree>")

    # Section 4: Artifact Manifest
    lines.append(
        f"  <artifact_manifest total_files={_xml_attr(total_artifact_files)} "
        f"total_bytes={_xml_attr(total_artifact_bytes)} "
        f"total_size_human={_xml_attr(format_bytes(total_artifact_bytes))}>"
    )
    for art in result.individual_artifacts:
        warn = "empty_artifact" if art.is_empty_warning else ""
        lines.append(
            f"    <artifact path={_xml_attr(art.rel_path)} "
            f"kind={_xml_attr(art.artifact_kind)} "
            f"priority_weight={_xml_attr('true' if art.is_model_weight else 'false')} "
            f"size_bytes={_xml_attr(art.size_bytes)} "
            f"size_human={_xml_attr(art.size_human)} "
            f"warning={_xml_attr(warn)} />"
        )
    for grp in result.aggregated_artifacts:
        lines.append(
            f"    <artifact_group pattern={_xml_attr(grp.pattern_display)} "
            f"summary={_xml_attr(grp.summary_line)} "
            f"kind={_xml_attr(grp.artifact_kind)} "
            f"file_count={_xml_attr(grp.file_count)} "
            f"total_bytes={_xml_attr(grp.total_bytes)} "
            f"size_human={_xml_attr(grp.size_human)} "
            f"empty_files={_xml_attr(grp.empty_file_count)} />"
        )
    lines.append("  </artifact_manifest>")

    # Section 5: Condensed Experiment Results
    lines.append("  <condensed_experiment_results>")
    for exp in sorted(result.experiment_files, key=lambda f: f.rel_path):
        lines.append(
            f"    <experiment_log path={_xml_attr(exp.rel_path)} "
            f"language={_xml_attr(exp.language)} "
            f"action={_xml_attr(exp.action)} "
            f"size_bytes={_xml_attr(exp.original_size_bytes)} "
            f"packed_tokens={_xml_attr(exp.packed_tokens)}>"
            f"{wrap_xml_cdata(exp.content)}"
            f"</experiment_log>"
        )
    lines.append("  </condensed_experiment_results>")

    # Section 6: Code & Config Files
    lines.append("  <code_and_config_files>")
    for doc in sort_code_and_config_files(result.code_and_config_files, cfg.profile):
        lines.append(
            f"    <file path={_xml_attr(doc.rel_path)} "
            f"category={_xml_attr(doc.category.value)} "
            f"language={_xml_attr(doc.language)} "
            f"action={_xml_attr(doc.action)} "
            f"packed_tokens={_xml_attr(doc.packed_tokens)}>"
            f"{wrap_xml_cdata(doc.content)}"
            f"</file>"
        )
    lines.append("  </code_and_config_files>")
    lines.append("</paperpack>")
    lines.append("")
    return "\n".join(lines)


def render_pack_result(result: PackResult) -> str:
    """Dispatch `PackResult` rendering according to `result.config.output_format`."""
    if result.config.output_format == OutputFormat.XML:
        return render_xml(result)
    return render_markdown(result)


def write_output_atomic(content: str, output_path: Path) -> None:
    """Atomically write UTF-8 bundle `content` to `output_path` via a sibling temporary file."""
    parent = output_path.parent if str(output_path.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".paperpack_tmp_", suffix=".part", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def print_summary_panel(
    result: PackResult,
    *,
    console: Console | None = None,
    written_path: Path | None = None,
    clipboard_note: str | None = None,
) -> None:
    """Render a Rich diagnostic summary table/panel (including Top 5 Largest Packed Files)."""
    out_console = console or Console()
    tr = result.token_report
    ss = result.sanitize_stats
    cfg = result.config

    table = Table(title="Category Distribution", show_header=True, header_style="bold cyan", expand=False)
    table.add_column("Category", style="bold")
    table.add_column("Files", justify="right")
    table.add_column("Raw Size", justify="right")
    table.add_column("Raw Tokens", justify="right")
    table.add_column("Packed Tokens", justify="right")

    for cat in (
        FileCategory.CORE_CODE,
        FileCategory.BOILERPLATE_CODE,
        FileCategory.CONFIG_AND_PAPER,
        FileCategory.EXPERIMENT_LOG,
        FileCategory.BINARY_ARTIFACT,
    ):
        k = cat.value
        table.add_row(
            k,
            f"{result.category_counts.get(k, 0):,}",
            format_bytes(result.category_bytes.get(k, 0)),
            f"{tr.category_raw_tokens.get(k, 0):,}",
            f"{tr.category_packed_tokens.get(k, 0):,}",
        )

    mode_banner = "[DRY-RUN: no file written]" if cfg.dry_run else f"Written -> {escape(str(written_path))}"
    if clipboard_note:
        mode_banner = f"{mode_banner}\n{escape(clipboard_note)}"

    budget_note = ""
    if tr.max_tokens_budget is not None:
        mode = "strict" if cfg.strict_budget else "target"
        delta = tr.max_tokens_budget - tr.packed_tokens
        margin = f"{delta:,} left" if delta >= 0 else f"{-delta:,} over"
        budget_note = (
            f"Budget ({mode}): {tr.max_tokens_budget:,} | {margin} | "
            f"{tr.files_truncated_by_budget} truncated, {tr.files_omitted_by_budget} omitted\n"
        )
    header_info = (
        f"Profile: [bold]{cfg.profile.value}[/bold] | "
        f"Format: [bold]{cfg.output_format.value}[/bold] | "
        f"Counter: [bold]{tr.backend}[/bold]\n"
        f"Tokens: [bold]{tr.raw_tokens:,}[/bold] raw -> [bold]{tr.packed_tokens:,}[/bold] final "
        f"({tr.compression_ratio * 100.0:.1f}% content reduction) | "
        f"Sanitized: [bold]{ss.total:,}[/bold] hits\n"
        f"{budget_note}Status: {mode_banner}"
    )
    out_console.print(Panel(header_info, title=f"paperpack v{__version__}", expand=False))
    out_console.print(table)

    all_packed = list(result.experiment_files) + list(result.code_and_config_files)
    if all_packed:
        top_files = sorted(all_packed, key=lambda pf: (-pf.packed_tokens, pf.rel_path))[:5]
        denom = max(1, tr.content_packed_tokens)
        top_table = Table(
            title="Top 5 Largest Packed Files",
            show_header=True,
            header_style="bold magenta",
            expand=False,
        )
        top_table.add_column("#", justify="right", style="dim")
        top_table.add_column("Relative Path", style="bold", overflow="fold")
        top_table.add_column("Category")
        top_table.add_column("Packed Tokens", justify="right")
        top_table.add_column("% of Content", justify="right")

        for rank, pf in enumerate(top_files, start=1):
            share_pct = (pf.packed_tokens / denom) * 100.0 if tr.content_packed_tokens > 0 else 0.0
            top_table.add_row(
                str(rank),
                pf.rel_path,
                pf.category.value,
                f"{pf.packed_tokens:,}",
                f"{share_pct:.1f}%",
            )
        out_console.print(top_table)
