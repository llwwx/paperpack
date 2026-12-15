"""Unified processor dispatcher and cross-file `.tex` citation coordinator."""

from __future__ import annotations

from paperpack.models import FileCategory, ProcessedFile, Profile, ScannedFile
from paperpack.processors.assets import extract_citations_from_tex, process_asset_file
from paperpack.processors.python_ast import process_code_file
from paperpack.processors.tabular import process_experiment_log


def collect_repo_tex_citations(scanned_files: list[ScannedFile]) -> tuple[frozenset[str], bool]:
    """Pre-scan all `.tex` files in `scanned_files` to collect active BibTeX citation keys.

    Returns:
        `(cited_keys_set, has_tex_files)`
    """
    cited: set[str] = set()
    has_tex = False
    for sf in scanned_files:
        if sf.is_binary or sf.category == FileCategory.BINARY_ARTIFACT:
            continue
        if sf.extension.lower() == ".tex":
            has_tex = True
            if sf.raw_text:
                cited.update(extract_citations_from_tex(sf.raw_text))
    return (frozenset(cited), has_tex)


def dispatch_process_file(
    scanned: ScannedFile,
    profile: Profile,
    *,
    cited_bib_keys: frozenset[str] = frozenset(),
    has_tex_files: bool = False,
) -> ProcessedFile:
    """Route a non-binary `ScannedFile` to its category-specific scientific condenser."""
    if scanned.category == FileCategory.EXPERIMENT_LOG:
        return process_experiment_log(scanned, profile)
    if scanned.category == FileCategory.CONFIG_AND_PAPER:
        return process_asset_file(
            scanned,
            profile,
            cited_bib_keys=cited_bib_keys,
            has_tex_files=has_tex_files,
        )
    return process_code_file(scanned, profile)


__all__ = [
    "collect_repo_tex_citations",
    "dispatch_process_file",
    "extract_citations_from_tex",
    "process_asset_file",
    "process_code_file",
    "process_experiment_log",
]
