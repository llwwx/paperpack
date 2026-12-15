"""Processors for Jupyter Notebooks, oversized JSON/YAML configs, BibTeX, and LaTeX paper assets."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Any

import yaml

from paperpack.models import (
    BudgetAction,
    ProcessedFile,
    Profile,
    ScannedFile,
    format_bytes,
)

JSON_PASS_THROUGH_MAX_BYTES: int = 16 * 1024  # 16 KB
YAML_PASS_THROUGH_MAX_BYTES: int = 64 * 1024  # 64 KB
MAX_SAFE_JSON_PARSE_BYTES: int = 32 * 1024 * 1024  # 32 MB
JSON_MAX_LIST_ITEMS: int = 15
JSON_KEEP_LIST_HEAD: int = 3
JSON_MAX_DICT_KEYS: int = 60
JSON_KEEP_DICT_HEAD: int = 10
JSON_MAX_STRING_CHARS: int = 240
BIB_UNCITED_FALLBACK_CAP: int = 30
TEX_COMMENT_FOLD_THRESHOLD: int = 5

_ASSET_LANGUAGE_MAP: dict[str, str] = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".bib": "bibtex",
    ".tex": "latex",
    ".sty": "latex",
    ".cls": "latex",
    ".md": "markdown",
    ".rst": "rst",
    ".ipynb": "python",
    ".txt": "text",
}

_STRIPPED_NOTEBOOK_MIMES: tuple[str, ...] = (
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/webp",
    "image/svg+xml",
    "text/html",
    "application/javascript",
    "application/vnd.plotly.v1+json",
    "application/pdf",
)

_REDUNDANT_BIB_FIELDS: frozenset[str] = frozenset(
    {
        "abstract",
        "file",
        "keywords",
        "annote",
        "annotation",
        "mendeley-groups",
        "mendeley-tags",
        "bdsk-url-1",
        "bdsk-url-2",
        "urldate",
        "timestamp",
        "biburl",
        "bibsource",
        "local-url",
        "pdf",
        "owner",
    }
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TEX_CITE_CMD_RE = re.compile(
    r"\\(?:cite[a-zA-Z*]*|nocite|parencite[a-zA-Z*]*|textcite[a-zA-Z*]*|footcite[a-zA-Z*]*|autocite[a-zA-Z*]*)"
    r"\s*(?:\[[^\]]*\]\s*)*\{([^}]*)\}"
)
_BIB_ENTRY_START_RE = re.compile(r"@([A-Za-z]+)\s*([{(])")


def infer_asset_language(rel_path: str, extension: str) -> str:
    """Infer syntax language tag for configuration, notebook, and paper asset files."""
    fname_lower = PurePosixPath(rel_path).name.lower()
    if fname_lower == "dockerfile":
        return "dockerfile"
    if fname_lower == "makefile":
        return "makefile"
    return _ASSET_LANGUAGE_MAP.get(extension.lower(), "text")


def _read_full_asset_text(scanned: ScannedFile, max_bytes: int = MAX_SAFE_JSON_PARSE_BYTES) -> tuple[str, bool]:
    """Read full text from `scanned.abs_path` when `scanned` only holds a stream sample."""
    if not scanned.is_streamed_from_disk and not scanned.was_size_truncated and scanned.raw_text is not None:
        return (scanned.raw_text, False)

    if scanned.abs_path.is_file():
        if scanned.size_bytes > max_bytes:
            with open(scanned.abs_path, "rb") as fh:
                chunk = fh.read(16_384)
            return (chunk.decode("utf-8", errors="replace").replace("\r\n", "\n"), True)
        raw_bytes = scanned.abs_path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            text = raw_bytes.decode("utf-8-sig", errors="replace")
        else:
            text = raw_bytes.decode("utf-8", errors="replace")
        return (text.replace("\r\n", "\n").replace("\r", "\n"), False)

    return (scanned.raw_text or "", scanned.was_size_truncated)


# ---------------------------------------------------------------------------
# 1. `.ipynb` Jupyter Notebook Purifier
# ---------------------------------------------------------------------------


def _join_nb_lines(val: Any) -> str:
    if isinstance(val, list):
        return "".join(str(x) for x in val)
    if isinstance(val, str):
        return val
    return ""


def purify_ipynb_content(raw_json: str, size_bytes: int, profile: Profile) -> tuple[str, str]:
    """Strip Base64 images/HTML payloads from `.ipynb` and render clean ordered Markdown & Code cells."""
    try:
        nb = json.loads(raw_json)
    except json.JSONDecodeError:
        preview = "\n".join(raw_json.splitlines()[:40])
        return (
            f"# [paperpack: malformed .ipynb JSON ({format_bytes(size_bytes)}); header preview]\n{preview}\n",
            BudgetAction.TRUNCATED_SAFE.value,
        )

    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return (raw_json, BudgetAction.KEPT.value)

    cells: list[Any] = nb["cells"]
    stripped_media_count = 0
    out_blocks: list[str] = []

    for idx, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = str(cell.get("cell_type", "code")).lower()
        source = _join_nb_lines(cell.get("source", "")).replace("\r\n", "\n").rstrip()

        if cell_type == "markdown":
            if not source.strip():
                continue
            md_commented = "\n".join(f"# {ln}" if ln else "#" for ln in source.splitlines())
            out_blocks.append(f"# %% [markdown] (Cell {idx})\n{md_commented}")
            continue

        if cell_type != "code":
            if source.strip():
                out_blocks.append(f"# %% [{cell_type}] (Cell {idx})\n{source}")
            continue

        outputs = cell.get("outputs", [])
        if not source.strip() and not outputs:
            continue

        cell_lines: list[str] = [f"# %% [code] (Cell {idx})"]
        if source.strip():
            cell_lines.append(source)

        if isinstance(outputs, list):
            for out_item in outputs:
                if not isinstance(out_item, dict):
                    continue
                out_type = str(out_item.get("output_type", ""))

                if out_type in {"display_data", "execute_result"}:
                    data = out_item.get("data", {})
                    if isinstance(data, dict):
                        stripped_here = False
                        for mime in _STRIPPED_NOTEBOOK_MIMES:
                            if mime in data:
                                stripped_media_count += 1
                                stripped_here = True
                                cell_lines.append(f"# [paperpack: stripped {mime} output]")
                        if "text/plain" in data:
                            plain = _join_nb_lines(data["text/plain"]).strip()
                            if plain and not (stripped_here and plain.startswith("<Figure size")):
                                plain_lines = plain.splitlines()
                                keep_n = 6
                                for pln in plain_lines[:keep_n]:
                                    cell_lines.append(f"# [out] {pln[:200]}")
                                if len(plain_lines) > keep_n:
                                    cell_lines.append(
                                        f"# [out] ... ({len(plain_lines) - keep_n} more lines omitted)"
                                    )

                elif out_type == "stream":
                    stream_text = _join_nb_lines(out_item.get("text", "")).strip()
                    if stream_text:
                        s_lines = [
                            _ANSI_RE.sub("", ln)
                            for ln in stream_text.splitlines()
                            if ln.strip() and "%|" not in ln
                        ]
                        keep_n = 12 if profile == Profile.DEBUG else 6
                        for sln in s_lines[:keep_n]:
                            cell_lines.append(f"# [stdout] {sln[:200]}")
                        if len(s_lines) > keep_n:
                            cell_lines.append(f"# [stdout] ... ({len(s_lines) - keep_n} more lines omitted)")

                elif out_type == "error":
                    ename = str(out_item.get("ename", "Error"))
                    evalue = str(out_item.get("evalue", ""))
                    tb_raw = out_item.get("traceback", [])
                    tb_lines = [
                        _ANSI_RE.sub("", str(ln))
                        for ln in (tb_raw if isinstance(tb_raw, list) else [])
                    ]
                    if profile in (Profile.DEBUG, Profile.FULL) and tb_lines:
                        cell_lines.append("# [error traceback]")
                        for tbln in tb_lines:
                            for sub_ln in tbln.splitlines():
                                cell_lines.append(f"#   {sub_ln}")
                    else:
                        cell_lines.append(f"# [error] {ename}: {evalue}")
                        if len(tb_lines) > 2:
                            tail_preview = _ANSI_RE.sub("", str(tb_lines[-1])).strip()
                            if tail_preview and tail_preview != f"{ename}: {evalue}":
                                cell_lines.append(f"#   {tail_preview}")

        out_blocks.append("\n".join(cell_lines))

    header = (
        f"# [paperpack: purified Jupyter Notebook ({len(cells)} cells, "
        f"original {format_bytes(size_bytes)}, stripped {stripped_media_count} rich/image media block(s))]"
    )
    rendered = header + "\n\n" + "\n\n".join(out_blocks) + "\n"
    return (rendered, BudgetAction.CONDENSED.value)


# ---------------------------------------------------------------------------
# 2. Oversized `.json` & `.yaml` Recursive Schema Condenser
# ---------------------------------------------------------------------------


def _condense_structure(node: Any, *, depth: int = 0, max_depth: int = 6) -> Any:
    """Recursively preserve schema while folding lists >15 items and dicts >60 keys."""
    if isinstance(node, dict):
        total_keys = len(node)
        if depth >= max_depth and total_keys > 0:
            return f"<dict with {total_keys:,} keys>"
        items = list(node.items())
        if total_keys > JSON_MAX_DICT_KEYS:
            condensed_dict: dict[str, Any] = {}
            for k, v in items[:JSON_KEEP_DICT_HEAD]:
                condensed_dict[str(k)] = _condense_structure(v, depth=depth + 1, max_depth=max_depth)
            omitted = total_keys - JSON_KEEP_DICT_HEAD
            condensed_dict["__paperpack_truncated__"] = (
                f"... ({omitted:,} more keys omitted; {total_keys:,} total keys)"
            )
            return condensed_dict
        return {
            str(k): _condense_structure(v, depth=depth + 1, max_depth=max_depth)
            for k, v in items
        }

    if isinstance(node, list):
        total_items = len(node)
        if depth >= max_depth and total_items > 0:
            return f"<list with {total_items:,} items>"
        if total_items > JSON_MAX_LIST_ITEMS:
            head_part = [
                _condense_structure(item, depth=depth + 1, max_depth=max_depth)
                for item in node[:JSON_KEEP_LIST_HEAD]
            ]
            omitted = total_items - JSON_KEEP_LIST_HEAD
            head_part.append(f"... ({omitted:,} more items omitted; {total_items:,} total items)")
            return head_part
        return [_condense_structure(item, depth=depth + 1, max_depth=max_depth) for item in node]

    if isinstance(node, str) and len(node) > JSON_MAX_STRING_CHARS:
        return node[:180] + f"... ({len(node):,} chars total)"

    return node


def condense_large_json(scanned: ScannedFile) -> tuple[str, str]:
    """Preserve `<= 16 KB` JSON verbatim; condense `> 16 KB` JSON recursively by schema."""
    if scanned.size_bytes <= JSON_PASS_THROUGH_MAX_BYTES and not scanned.was_size_truncated:
        text, _ = _read_full_asset_text(scanned)
        return (text, BudgetAction.KEPT.value)

    full_text, exceeded_parse_cap = _read_full_asset_text(scanned, max_bytes=MAX_SAFE_JSON_PARSE_BYTES)
    if exceeded_parse_cap:
        preview = "\n".join(full_text.splitlines()[:40])
        rendered = (
            f"// [paperpack: oversized JSON ({format_bytes(scanned.size_bytes)}) exceeds in-memory parse cap; "
            f"showing header sample]\n{preview}\n"
        )
        return (rendered, BudgetAction.CONDENSED.value)

    try:
        parsed = json.loads(full_text)
    except json.JSONDecodeError:
        preview = "\n".join(full_text.splitlines()[:45])
        rendered = (
            f"// [paperpack: oversized/non-standard JSON ({format_bytes(scanned.size_bytes)}); "
            f"showing first 45 lines]\n{preview}\n"
        )
        return (rendered, BudgetAction.CONDENSED.value)

    summary_note: str
    if isinstance(parsed, dict):
        summary_note = f"top-level dict with {len(parsed):,} keys"
    elif isinstance(parsed, list):
        summary_note = f"top-level list with {len(parsed):,} items"
    else:
        summary_note = f"top-level {type(parsed).__name__}"

    condensed_obj = _condense_structure(parsed)
    pretty = json.dumps(condensed_obj, indent=2, ensure_ascii=False)
    header = (
        f"// [paperpack: condensed oversized JSON ({format_bytes(scanned.size_bytes)}, {summary_note})]\n"
    )
    return (header + pretty + "\n", BudgetAction.CONDENSED.value)


def process_yaml_or_toml_config(scanned: ScannedFile) -> tuple[str, str]:
    """Preserve original YAML/TOML with inline comments intact unless abnormally oversized (> 64 KB)."""
    if scanned.size_bytes <= YAML_PASS_THROUGH_MAX_BYTES and not scanned.was_size_truncated:
        return (scanned.raw_text or "", BudgetAction.KEPT.value)

    ext = scanned.extension.lower()
    full_text, exceeded = _read_full_asset_text(scanned, max_bytes=8 * 1024 * 1024)
    if not exceeded and ext in {".yaml", ".yml"}:
        try:
            loaded = yaml.safe_load(full_text)
            if isinstance(loaded, (dict, list)):
                condensed = _condense_structure(loaded)
                dumped = yaml.safe_dump(condensed, sort_keys=False, allow_unicode=True)
                header = (
                    f"# [paperpack: condensed oversized YAML ({format_bytes(scanned.size_bytes)}); "
                    f"giant lists/dicts folded]\n"
                )
                return (header + dumped, BudgetAction.CONDENSED.value)
        except yaml.YAMLError:
            pass

    lines = full_text.splitlines()
    preview = "\n".join(lines[:120])
    rendered = (
        f"# [paperpack: truncated oversized config ({format_bytes(scanned.size_bytes)}); first 120 lines]\n"
        f"{preview}\n"
    )
    return (rendered, BudgetAction.CONDENSED.value)


# ---------------------------------------------------------------------------
# 3. `.tex` Citation Extractor, `.tex` Comment Folder & `.bib` Linked Slimmer
# ---------------------------------------------------------------------------


def _strip_unescaped_tex_comment(line: str) -> str:
    """Return the non-comment prefix of a LaTeX line (respecting `\\%`)."""
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "%":
            return line[:idx]
    return line


def extract_citations_from_tex(tex_content: str) -> set[str]:
    """Extract all citation keys referenced via `\\cite*{key1, key2}` outside `%` comments."""
    keys: set[str] = set()
    active_lines = [_strip_unescaped_tex_comment(ln) for ln in tex_content.splitlines()]
    uncommented = "\n".join(active_lines)
    for m in _TEX_CITE_CMD_RE.finditer(uncommented):
        raw_group = m.group(1)
        for token in raw_group.split(","):
            clean_key = token.strip()
            if clean_key and clean_key != "*":
                keys.add(clean_key)
    return keys


def process_latex_content(content: str, profile: Profile) -> tuple[str, str]:
    """Preserve all LaTeX tables (`table`/`tabular`) and math verbatim; fold >5 consecutive `%` comment lines in `paper` mode."""
    if profile != Profile.PAPER or not content:
        return (content, BudgetAction.KEPT.value)

    lines = content.splitlines(keepends=False)
    trailing_nl = content.endswith("\n")
    out_lines: list[str] = []
    comment_run: list[str] = []
    folded_any = False
    in_verbatim = False

    def _flush_comments() -> None:
        nonlocal folded_any
        if not comment_run:
            return
        if len(comment_run) > TEX_COMMENT_FOLD_THRESHOLD:
            first_ws = re.match(r"^[ \t]*", comment_run[0])
            indent = first_ws.group(0) if first_ws else ""
            out_lines.append(f"{indent}% [paperpack: folded {len(comment_run)} commented lines]")
            folded_any = True
        else:
            out_lines.extend(comment_run)
        comment_run.clear()

    for ln in lines:
        stripped = ln.lstrip()
        if r"\begin{verbatim}" in stripped or r"\begin{lstlisting}" in stripped:
            _flush_comments()
            in_verbatim = True
            out_lines.append(ln)
            continue
        if in_verbatim:
            out_lines.append(ln)
            if r"\end{verbatim}" in stripped or r"\end{lstlisting}" in stripped:
                in_verbatim = False
            continue

        if stripped.startswith("%"):
            comment_run.append(ln)
        else:
            _flush_comments()
            out_lines.append(ln)

    _flush_comments()
    rendered = "\n".join(out_lines) + ("\n" if trailing_nl else "")
    action = BudgetAction.FOLDED.value if folded_any else BudgetAction.KEPT.value
    return (rendered, action)


def _find_matching_delimiter(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Find matching `}` or `)` for BibTeX entry starting at `open_pos`, respecting nested `{}` and quotes."""
    depth = 0
    in_quote = False
    escaped = False
    n = len(text)
    for i in range(open_pos, n):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"' and depth <= 1:
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch == open_ch or ch == "{":
            depth += 1
        elif ch == close_ch or ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _split_top_level_bib_items(body: str) -> list[str]:
    """Split BibTeX entry interior on top-level commas (brace depth 0, outside quotes)."""
    parts: list[str] = []
    brace_depth = 0
    in_quote = False
    escaped = False
    start = 0
    for idx, ch in enumerate(body):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"' and brace_depth == 0:
            in_quote = not in_quote
            continue
        if not in_quote:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "," and brace_depth == 0:
                parts.append(body[start:idx])
                start = idx + 1
    tail = body[start:]
    if tail.strip():
        parts.append(tail)
    return parts


def _slim_single_bib_entry(
    entry_type: str,
    cite_key: str,
    field_segments: list[str],
    *,
    strip_redundant: bool,
) -> str:
    kept_fields: list[str] = []
    for seg in field_segments:
        stripped_seg = seg.strip()
        if not stripped_seg or "=" not in stripped_seg:
            continue
        eq_idx = stripped_seg.find("=")
        field_name = stripped_seg[:eq_idx].strip()
        field_val = stripped_seg[eq_idx + 1 :].strip()
        if strip_redundant and field_name.lower() in _REDUNDANT_BIB_FIELDS:
            continue
        kept_fields.append(f"  {field_name} = {field_val}")

    if not kept_fields:
        return f"@{entry_type}{{{cite_key}}}"
    joined_fields = ",\n".join(kept_fields)
    return f"@{entry_type}{{{cite_key},\n{joined_fields}\n}}"


def process_bibtex_content(
    content: str,
    *,
    size_bytes: int,
    profile: Profile,
    cited_keys: frozenset[str],
    has_tex_files: bool,
) -> tuple[str, str]:
    """Slim `.bib` bibliographies with cross-file `.tex` citation awareness."""
    if not content.strip():
        return (content, BudgetAction.KEPT.value)

    entries: list[tuple[str, str, list[str], str]] = []
    string_defs: list[str] = []

    cursor = 0
    n = len(content)
    while cursor < n:
        m = _BIB_ENTRY_START_RE.search(content, cursor)
        if m is None:
            break
        entry_type = m.group(1)
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        open_pos = m.end() - 1
        close_pos = _find_matching_delimiter(content, open_pos, open_ch, close_ch)
        if close_pos == -1:
            break

        raw_entry = content[m.start() : close_pos + 1]
        etype_lower = entry_type.lower()
        if etype_lower == "string":
            string_defs.append(raw_entry.strip())
        elif etype_lower not in {"comment", "preamble"}:
            interior = content[open_pos + 1 : close_pos]
            segments = _split_top_level_bib_items(interior)
            if segments:
                cite_key = segments[0].strip()
                if cite_key:
                    entries.append((entry_type, cite_key, segments[1:], raw_entry))
        cursor = close_pos + 1

    if not entries:
        return (content, BudgetAction.KEPT.value)

    total_entries = len(entries)

    if profile == Profile.DEBUG:
        summary = (
            f"% [paperpack: omitted {total_entries} BibTeX entries in debug profile to focus on source code & logs]\n"
        )
        return (summary, BudgetAction.FOLDED.value)

    if profile == Profile.FULL:
        if size_bytes <= YAML_PASS_THROUGH_MAX_BYTES:
            return (content, BudgetAction.KEPT.value)
        cleaned_all = [
            _slim_single_bib_entry(et, ck, flds, strip_redundant=True)
            for et, ck, flds, _ in entries
        ]
        header = (
            f"% [paperpack: retained all {total_entries} BibTeX entries in full profile; "
            f"stripped abstract/file noise]\n"
        )
        blocks = string_defs + cleaned_all
        return (header + "\n\n".join(blocks) + "\n", BudgetAction.CONDENSED.value)

    # Profile.PAPER: cross-file `.tex` citation filtering + redundant field removal
    cited_lower_map = {k.lower() for k in cited_keys}
    header_notes: list[str] = []

    if cited_keys:
        selected = [
            item
            for item in entries
            if item[1] in cited_keys or item[1].lower() in cited_lower_map
        ]
        filtered_out = total_entries - len(selected)
        header_notes.append(
            f"% [paperpack: kept {len(selected)}/{total_entries} cited BibTeX entries matching .tex citations; "
            f"filtered {filtered_out} uncited entries and stripped abstract/file fields]"
        )
    elif not has_tex_files and total_entries > BIB_UNCITED_FALLBACK_CAP:
        selected = entries[:BIB_UNCITED_FALLBACK_CAP]
        omitted = total_entries - BIB_UNCITED_FALLBACK_CAP
        header_notes.append(
            f"% [paperpack: no .tex citations found; kept first {BIB_UNCITED_FALLBACK_CAP}/{total_entries} "
            f"BibTeX entries ({omitted} omitted) and stripped abstract/file fields]"
        )
    elif total_entries > BIB_UNCITED_FALLBACK_CAP:
        selected = entries[:BIB_UNCITED_FALLBACK_CAP]
        omitted = total_entries - BIB_UNCITED_FALLBACK_CAP
        header_notes.append(
            f"% [paperpack: kept first {BIB_UNCITED_FALLBACK_CAP}/{total_entries} BibTeX entries "
            f"({omitted} omitted) and stripped abstract/file fields]"
        )
    else:
        selected = entries
        header_notes.append(
            f"% [paperpack: slimmed {total_entries} BibTeX entries (stripped abstract/file/keywords fields)]"
        )

    slimmed_blocks = list(string_defs) + [
        _slim_single_bib_entry(et, ck, flds, strip_redundant=True)
        for et, ck, flds, _ in selected
    ]
    body = "\n\n".join(slimmed_blocks)
    rendered = "\n".join(header_notes) + ("\n\n" + body if body else "") + "\n"
    return (rendered, BudgetAction.CONDENSED.value)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def process_asset_file(
    scanned: ScannedFile,
    profile: Profile,
    *,
    cited_bib_keys: frozenset[str] = frozenset(),
    has_tex_files: bool = False,
) -> ProcessedFile:
    """Process configuration, notebook, bibliography, LaTeX, or documentation asset file."""
    ext = scanned.extension.lower()
    raw_initial = scanned.raw_text or ""
    orig_lines = raw_initial.count("\n") + (1 if raw_initial and not raw_initial.endswith("\n") else 0)
    note: str | None = None

    if ext == ".ipynb":
        full_raw, _ = _read_full_asset_text(scanned, max_bytes=MAX_SAFE_JSON_PARSE_BYTES)
        orig_lines = full_raw.count("\n") + (1 if full_raw else 0)
        processed_text, action = purify_ipynb_content(full_raw, scanned.size_bytes, profile)
    elif ext == ".json":
        processed_text, action = condense_large_json(scanned)
    elif ext in {".yaml", ".yml", ".toml"}:
        processed_text, action = process_yaml_or_toml_config(scanned)
    elif ext == ".bib":
        full_bib, _ = _read_full_asset_text(scanned, max_bytes=MAX_SAFE_JSON_PARSE_BYTES)
        orig_lines = full_bib.count("\n") + (1 if full_bib else 0)
        processed_text, action = process_bibtex_content(
            full_bib,
            size_bytes=scanned.size_bytes,
            profile=profile,
            cited_keys=cited_bib_keys,
            has_tex_files=has_tex_files,
        )
    elif ext in {".tex", ".sty", ".cls"}:
        processed_text, action = process_latex_content(raw_initial, profile)
    else:
        processed_text = raw_initial
        action = BudgetAction.KEPT.value
        if scanned.was_size_truncated:
            action = BudgetAction.TRUNCATED_SAFE.value
            note = "Truncated at safe single-file read limit to prevent OOM."
            processed_text = (
                processed_text.rstrip("\n")
                + "\n... [paperpack: truncated at safe file-size read limit] ...\n"
            )

    proc_lines = processed_text.count("\n") + (
        1 if processed_text and not processed_text.endswith("\n") else 0
    )
    return ProcessedFile(
        rel_path=scanned.rel_path,
        category=scanned.category,
        content=processed_text,
        language=infer_asset_language(scanned.rel_path, ext),
        action=action,
        original_size_bytes=scanned.size_bytes,
        original_lines=orig_lines,
        processed_lines=proc_lines,
        note=note,
    )
