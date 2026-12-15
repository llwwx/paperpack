"""CLI entry point and end-to-end packaging pipeline orchestrator for `paperpack`."""

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from paperpack import __version__
from paperpack.models import (
    FileCategory,
    OutputFormat,
    PackConfig,
    PackResult,
    ProcessedFile,
    Profile,
    SanitizeStats,
)
from paperpack.processors import collect_repo_tex_citations, dispatch_process_file
from paperpack.renderers.writer import (
    print_summary_panel,
    render_pack_result,
    write_output_atomic,
)
from paperpack.sanitizer import Sanitizer
from paperpack.scanner import build_directory_tree, scan_repository
from paperpack.token_counter import (
    apply_content_token_budget,
    estimate_scanned_raw_tokens,
    get_token_counter,
    summarize_tokens,
)

app = typer.Typer(
    name="paperpack",
    help="Offline context bundler and experiment condenser CLI for ML & scientific repositories.",
    add_completion=False,
    no_args_is_help=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"paperpack {__version__}")
        raise typer.Exit(code=0)


def copy_to_system_clipboard(text: str) -> tuple[bool, str]:
    """Copy `text` to the native OS clipboard using zero third-party dependencies.

    Returns:
        `(succeeded, backend_or_error_reason)`
    """
    if sys.platform == "win32":
        candidates: list[tuple[list[str], bytes]] = [(["clip"], text.encode("utf-16"))]
    elif sys.platform == "darwin":
        candidates = [(["pbcopy"], text.encode("utf-8"))]
    else:
        utf8_payload = text.encode("utf-8")
        candidates = [
            (["wl-copy"], utf8_payload),
            (["xclip", "-selection", "clipboard"], utf8_payload),
            (["xsel", "--clipboard", "--input"], utf8_payload),
        ]

    last_error = "no clipboard command available"
    for cmd, payload in candidates:
        try:
            subprocess.run(
                cmd,
                input=payload,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            return (True, cmd[0])
        except FileNotFoundError:
            last_error = f"`{cmd[0]}` not found"
        except (subprocess.SubprocessError, OSError) as exc:
            last_error = f"`{cmd[0]}` failed ({exc})"
    return (False, last_error)


def resolve_default_output_path(
    output: Path | None,
    profile: Profile,
    output_format: OutputFormat,
) -> Path:
    """Resolve explicit `-o/--output` or compute deterministic default bundle path."""
    if output is not None:
        return output
    return Path.cwd() / f"paperpack_{profile.value}.{output_format.value}"


def execute_pack(config: PackConfig) -> PackResult:
    """Execute the full deterministic `scanner -> processors -> sanitizer -> token_counter -> writer` pipeline."""
    scan_res = scan_repository(config)
    sanitizer = Sanitizer(repo_root=scan_res.repo_root, enabled=config.sanitize_enabled)
    counter = get_token_counter(prefer_tiktoken=True)

    total_sanitize_stats = SanitizeStats()
    experiment_files: list[ProcessedFile] = []
    code_and_config_files: list[ProcessedFile] = []

    cited_bib_keys, has_tex_files = collect_repo_tex_citations(scan_res.scanned_files)

    for sf in scan_res.scanned_files:
        if sf.category == FileCategory.BINARY_ARTIFACT or sf.is_binary:
            continue

        processed = dispatch_process_file(
            sf,
            config.profile,
            cited_bib_keys=cited_bib_keys,
            has_tex_files=has_tex_files,
        )
        # Ensure AST-refined category (`CORE_CODE` vs `BOILERPLATE_CODE`) is synced back
        sf.category = processed.category

        sanitized_content, file_stats = sanitizer.sanitize(processed.content)
        total_sanitize_stats.merge(file_stats)

        processed.content = sanitized_content
        processed.processed_lines = sanitized_content.count("\n") + (
            1 if sanitized_content and not sanitized_content.endswith("\n") else 0
        )
        processed.raw_tokens = estimate_scanned_raw_tokens(sf, counter)
        processed.packed_tokens = counter.count(sanitized_content)

        if processed.category == FileCategory.EXPERIMENT_LOG:
            experiment_files.append(processed)
        else:
            code_and_config_files.append(processed)

    # Refresh category counts, byte totals, and directory tree badges after AST reclassification
    refreshed_counts: dict[str, int] = {
        cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE
    }
    refreshed_bytes: dict[str, int] = {
        cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE
    }
    for sf in scan_res.scanned_files:
        refreshed_counts[sf.category.value] = refreshed_counts.get(sf.category.value, 0) + 1
        refreshed_bytes[sf.category.value] = refreshed_bytes.get(sf.category.value, 0) + sf.size_bytes

    refreshed_tree = build_directory_tree(
        repo_name="[PROJECT_ROOT]",
        scanned_files=scan_res.scanned_files,
        individual_artifacts=scan_res.individual_artifacts,
        aggregated_artifacts=scan_res.aggregated_artifacts,
    )

    # Reserve structural overhead (~15% of budget, clamped reasonably) when `--max-tokens` is active
    overhead_reserve = 0
    if config.max_tokens is not None:
        tree_tokens = counter.count(refreshed_tree)
        overhead_reserve = min(int(config.max_tokens * 0.25), max(160, tree_tokens + 180))

    (
        experiment_files,
        code_and_config_files,
        omitted_paths,
        truncated_count,
        omitted_count,
        budget_exceeded,
    ) = apply_content_token_budget(
        experiment_files,
        code_and_config_files,
        max_tokens=config.max_tokens,
        overhead_reserve=overhead_reserve,
        profile=config.profile,
        counter=counter,
    )

    token_report = summarize_tokens(
        scan_res.scanned_files,
        experiment_files,
        code_and_config_files,
        counter=counter,
        max_tokens_budget=config.max_tokens,
        budget_exceeded=budget_exceeded,
        files_truncated_by_budget=truncated_count,
        files_omitted_by_budget=omitted_count,
    )

    result = PackResult(
        config=config,
        scanned_files=scan_res.scanned_files,
        individual_artifacts=scan_res.individual_artifacts,
        aggregated_artifacts=scan_res.aggregated_artifacts,
        experiment_files=experiment_files,
        code_and_config_files=code_and_config_files,
        directory_tree=refreshed_tree,
        sanitize_stats=total_sanitize_stats,
        token_report=token_report,
        rendered_output="",
        category_counts=refreshed_counts,
        category_bytes=refreshed_bytes,
        skipped_symlinks=scan_res.skipped_symlinks,
        omitted_by_budget=omitted_paths,
    )

    # First pass render -> measure exact final document tokens -> sync Section 2 report
    draft_output = render_pack_result(result)
    result.token_report.packed_tokens = counter.count(draft_output)
    result.rendered_output = render_pack_result(result)
    return result


@app.command()
def pack_command(
    repo_path: Annotated[
        Path,
        typer.Argument(help="Target ML or scientific research repository root directory."),
    ] = Path("."),
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output bundle file path (defaults to ./paperpack_<profile>.<format>)."),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", "-f", case_sensitive=False, help="Output document format: md or xml."),
    ] = OutputFormat.MD,
    profile: Annotated[
        Profile,
        typer.Option("--profile", "-p", case_sensitive=False, help="Bundling profile: paper, debug, or full."),
    ] = Profile.PAPER,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Optional upper token budget (>= 500)."),
    ] = None,
    no_sanitize: Annotated[
        bool,
        typer.Option("--no-sanitize", help="Disable automatic path, IP, and secret sanitization."),
    ] = False,
    include: Annotated[
        list[str] | None,
        typer.Option("--include", help="Repeatable POSIX glob filter to include matching paths."),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option("--exclude", help="Repeatable POSIX glob filter to exclude matching paths."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Scan and print token/compression distribution without writing to disk."),
    ] = False,
    copy: Annotated[
        bool,
        typer.Option(
            "-c",
            "--copy",
            help="Copy the generated context bundle to the system clipboard after writing.",
        ),
    ] = False,
    version: Annotated[
        bool,
        typer.Option(
            "-v",
            "-V",
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print paperpack version and exit.",
        ),
    ] = False,
) -> None:
    """Bundle an ML/research repository into an LLM-ready Markdown or XML context document."""
    _ = version
    err_console = Console(stderr=True)
    out_console = Console()

    if not repo_path.exists():
        err_console.print(f"[bold red]Error:[/bold red] Repository path does not exist: {repo_path}")
        raise typer.Exit(code=2)
    if not repo_path.is_dir():
        err_console.print(f"[bold red]Error:[/bold red] Repository path must be a directory: {repo_path}")
        raise typer.Exit(code=2)
    if max_tokens is not None and max_tokens < 500:
        err_console.print("[bold red]Error:[/bold red] `--max-tokens` must be >= 500.")
        raise typer.Exit(code=2)

    target_output = None if dry_run and output is None else resolve_default_output_path(output, profile, output_format)

    config = PackConfig(
        repo_path=repo_path,
        output_path=target_output,
        output_format=output_format,
        profile=profile,
        max_tokens=max_tokens,
        no_sanitize=no_sanitize,
        include_patterns=tuple(include or ()),
        exclude_patterns=tuple(exclude or ()),
        dry_run=dry_run,
        copy_to_clipboard=copy,
    )

    try:
        result = execute_pack(config)
    except OSError as exc:
        err_console.print(f"[bold red]Filesystem Error:[/bold red] {exc}")
        raise typer.Exit(code=3) from exc

    if dry_run:
        clip_note = "Clipboard: skipped in --dry-run" if copy else None
        print_summary_panel(result, console=out_console, written_path=None, clipboard_note=clip_note)
        return

    assert target_output is not None
    try:
        write_output_atomic(result.rendered_output, target_output)
    except OSError as exc:
        err_console.print(f"[bold red]Write Error:[/bold red] Failed to write {target_output}: {exc}")
        raise typer.Exit(code=3) from exc

    clipboard_note: str | None = None
    if copy:
        copied_ok, clip_detail = copy_to_system_clipboard(result.rendered_output)
        if copied_ok:
            clipboard_note = f"Clipboard: copied ({clip_detail})"
        else:
            clipboard_note = "Clipboard: unavailable"
            out_console.print(
                f"[yellow]Notice:[/yellow] Could not copy output to system clipboard ({clip_detail}). "
                f"Bundle was still saved to {target_output}."
            )

    print_summary_panel(
        result,
        console=out_console,
        written_path=target_output,
        clipboard_note=clipboard_note,
    )


def main() -> None:
    """Console script entry point registered in `pyproject.toml`."""
    app()


if __name__ == "__main__":
    main()
