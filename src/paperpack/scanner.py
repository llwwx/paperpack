"""Repository scanner, gitignore/glob matcher, and 6-tier scientific file router."""

from __future__ import annotations

import os
import re
import stat
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from paperpack.models import (
    ArtifactEntry,
    ArtifactGroup,
    FileCategory,
    PackConfig,
    ScannedFile,
    ScanResult,
)

BINARY_SNIFF_BYTES: int = 8192
STREAM_SAMPLE_BYTES: int = 32768
ARTIFACT_GROUP_THRESHOLD: int = 15

HARD_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".hypothesis",
        ".ipynb_checkpoints",
        "node_modules",
        "venv",
        ".venv",
        "env",
        ".conda",
        "build",
        "dist",
        ".idea",
        ".vscode",
        ".cursor",
    }
)

HARD_IGNORE_FILENAMES: frozenset[str] = frozenset(
    {
        ".ds_store",
        "thumbs.db",
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
    }
)

HARD_IGNORE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".o",
        ".a",
    }
)

PRIORITY_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
    }
)

MODEL_BINARY_EXTENSIONS: frozenset[str] = PRIORITY_WEIGHT_EXTENSIONS | frozenset(
    {
        ".bin",
        ".h5",
        ".hdf5",
        ".keras",
        ".pb",
        ".tflite",
        ".engine",
        ".plan",
        ".mar",
        ".gguf",
    }
)

DATASET_ARRAY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".npy",
        ".npz",
        ".mat",
        ".parquet",
        ".feather",
        ".arrow",
        ".tfrecord",
        ".lmdb",
        ".mdb",
        ".pkl",
        ".pickle",
        ".joblib",
        ".rds",
        ".rdata",
    }
)

MEDIA_AND_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".tif",
        ".tiff",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".pdf",
        ".eps",
        ".mp4",
        ".avi",
        ".mov",
        ".wav",
        ".flac",
        ".mp3",
    }
)

ARCHIVE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".zst",
    }
)

KNOWN_BINARY_EXTENSIONS: frozenset[str] = (
    MODEL_BINARY_EXTENSIONS
    | DATASET_ARRAY_EXTENSIONS
    | MEDIA_AND_IMAGE_EXTENSIONS
    | ARCHIVE_EXTENSIONS
    | frozenset({".wandb"})
)

EXPERIMENT_LOG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".jsonl",
        ".ndjson",
        ".log",
        ".err",
        ".out",
    }
)

CONFIG_AND_PAPER_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".ini",
        ".cfg",
        ".bib",
        ".tex",
        ".sty",
        ".cls",
        ".md",
        ".rst",
        ".ipynb",
    }
)

CORE_PATH_KEYWORDS: frozenset[str] = frozenset(
    {
        "model",
        "models",
        "arch",
        "architecture",
        "backbone",
        "neck",
        "head",
        "layer",
        "layers",
        "module",
        "modules",
        "block",
        "blocks",
        "attention",
        "transformer",
        "encoder",
        "decoder",
        "loss",
        "losses",
        "criterion",
        "metric",
        "metrics",
        "kernel",
        "kernels",
        "ops",
        "solver",
        "algorithm",
        "diffusion",
        "sampler",
        "ode",
        "pde",
        "physics",
        "network",
        "networks",
        "vit",
        "resnet",
        "unet",
    }
)

BOILERPLATE_PATH_KEYWORDS: frozenset[str] = frozenset(
    {
        "util",
        "utils",
        "helper",
        "helpers",
        "common",
        "misc",
        "logger",
        "logging",
        "vis",
        "visual",
        "visualization",
        "visualize",
        "plot",
        "plots",
        "plotting",
        "draw",
        "cli",
        "args",
        "options",
        "parser",
        "io",
        "checkpoint",
        "saver",
        "download",
        "export",
        "convert",
        "scripts",
        "tools",
        "callbacks",
        "hooks",
        "dist_utils",
        "tests",
        "test",
        "benchmarks",
    }
)

NATIVE_KERNEL_EXTENSIONS: frozenset[str] = frozenset(
    {".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".rs", ".jl"}
)

SHELL_SCRIPT_EXTENSIONS: frozenset[str] = frozenset({".sh", ".bat", ".ps1"})

_SELF_BUNDLE_RE = re.compile(r"^paperpack_(?:paper|debug|full)\.(?:md|xml)$", re.IGNORECASE)
_TOKEN_SPLIT_RE = re.compile(r"[_\-\./]+")


def _glob_to_regex(pattern: str, *, anchored: bool, dir_only: bool) -> re.Pattern[str]:
    """Compile a POSIX gitignore/CLI glob pattern (supporting `**`) into a regex."""
    pat = pattern.strip("/")
    parts: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                # Check `**/` vs `/**` vs standalone `**`
                if i + 2 < n and pat[i + 2] == "/":
                    parts.append("(?:.+/)?")
                    i += 3
                    continue
                parts.append(".*")
                i += 2
                continue
            parts.append("[^/]*")
            i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j < n:
                bracket_body = pat[i + 1 : j]
                if bracket_body.startswith("!"):
                    bracket_body = "^" + bracket_body[1:]
                parts.append(f"[{bracket_body}]")
                i = j + 1
            else:
                parts.append(r"\[")
                i += 1
        else:
            parts.append(re.escape(ch))
            i += 1

    body = "".join(parts)
    prefix = "^" if anchored else "(?:^|/)"
    if dir_only:
        # Matches the directory itself (when is_dir=True) or any descendant file
        suffix = "(?:/.*)?$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(f"{prefix}{body}{suffix}")


@dataclass(slots=True)
class _IgnoreRule:
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    base_prefix: str = ""


class GitIgnoreMatcher:
    """Lightweight stdlib evaluator for `.gitignore` and CLI `--include`/`--exclude` globs."""

    def __init__(self) -> None:
        self._rules: list[_IgnoreRule] = []
        self.has_negation: bool = False

    def add_gitignore_file(self, gitignore_path: Path, base_prefix: str = "") -> None:
        """Load rules from a `.gitignore` file scoped to `base_prefix`."""
        try:
            content = gitignore_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        for raw_line in content.splitlines():
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith(r"\#") or stripped.startswith(r"\!"):
                stripped = stripped[1:]
                negated = False
            elif stripped.startswith("!"):
                negated = True
                stripped = stripped[1:].strip()
            else:
                negated = False
            if not stripped:
                continue

            dir_only = stripped.endswith("/")
            clean = stripped.rstrip("/")
            if not clean:
                continue
            anchored = clean.startswith("/") or ("/" in clean)
            clean = clean.lstrip("/")
            regex = _glob_to_regex(clean, anchored=anchored, dir_only=dir_only)
            self._rules.append(
                _IgnoreRule(
                    regex=regex,
                    negated=negated,
                    dir_only=dir_only,
                    base_prefix=base_prefix.strip("/"),
                )
            )
            if negated:
                self.has_negation = True

    def decide(self, rel_posix: str, *, is_dir: bool = False) -> bool | None:
        """Evaluate accumulated ignore rules in order; returns `True` (ignored), `False` (negated `!`), or `None` (unmatched)."""
        decision: bool | None = None
        for rule in self._rules:
            target = rel_posix
            if rule.base_prefix:
                prefix_slash = rule.base_prefix + "/"
                if not rel_posix.startswith(prefix_slash):
                    continue
                target = rel_posix[len(prefix_slash) :]
            if rule.dir_only and not is_dir:
                parent_parts = target.split("/")[:-1]
                if not parent_parts:
                    continue
                parent_rel = "/".join(parent_parts)
                if not rule.regex.search(parent_rel):
                    continue
            else:
                if not rule.regex.search(target):
                    continue
            decision = not rule.negated
        return decision

    def is_ignored(self, rel_posix: str, *, is_dir: bool = False) -> bool:
        """Evaluate accumulated gitignore rules in order; last matching rule wins."""
        return bool(self.decide(rel_posix, is_dir=is_dir))


def compile_cli_globs(patterns: tuple[str, ...]) -> list[re.Pattern[str]]:
    """Compile user `--include` or `--exclude` POSIX glob patterns."""
    compiled: list[re.Pattern[str]] = []
    for raw in patterns:
        pat = raw.strip().replace("\\", "/")
        if not pat:
            continue
        if pat.startswith("./"):
            pat = pat[2:]
        dir_only = pat.endswith("/")
        clean = pat.strip("/")
        if not clean:
            continue
        anchored = raw.strip().startswith("/") or ("/" in clean and not clean.startswith("**/"))
        compiled.append(_glob_to_regex(clean, anchored=anchored, dir_only=dir_only))
    return compiled


def _matches_any(rel_posix: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(rx.search(rel_posix) is not None for rx in patterns)


def _is_within_root(candidate: Path, root: Path) -> bool:
    """Return True if `candidate` is equal to or strictly inside `root`."""
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        # Handle Windows case differences across drives/paths safely
        cand_norm = os.path.normcase(str(candidate)).rstrip("\\/")
        root_norm = os.path.normcase(str(root)).rstrip("\\/")
        return cand_norm == root_norm or cand_norm.startswith(root_norm + os.sep)


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction_fn = getattr(path, "is_junction", None)
    if callable(is_junction_fn):
        try:
            return bool(is_junction_fn())
        except OSError:
            return True
    return False


def is_hard_ignore_dir(dir_name: str) -> bool:
    """Return True if a directory name must be pruned unconditionally in `os.walk`."""
    lower = dir_name.lower()
    if dir_name in HARD_IGNORE_DIRS or lower in HARD_IGNORE_DIRS:
        return True
    if lower.endswith(".egg-info"):
        return True
    if lower.startswith("debug-internal"):
        return True
    return False


def is_hard_ignore_file(file_name: str, extension: str) -> bool:
    """Return True if a file is unconditionally excluded by built-in safety rules."""
    lower_name = file_name.lower()
    if lower_name in HARD_IGNORE_FILENAMES:
        return True
    if extension in HARD_IGNORE_EXTENSIONS:
        return True
    if _SELF_BUNDLE_RE.match(file_name):
        return True
    return False


def infer_artifact_kind(file_name: str, extension: str) -> tuple[str, bool]:
    """Return `(artifact_kind, is_model_weight)` for a binary artifact."""
    lower_name = file_name.lower()
    if extension in PRIORITY_WEIGHT_EXTENSIONS:
        return ("model_weight", True)
    if extension in MODEL_BINARY_EXTENSIONS:
        return ("model_binary", False)
    if extension in DATASET_ARRAY_EXTENSIONS:
        return ("dataset_array", False)
    if extension in MEDIA_AND_IMAGE_EXTENSIONS:
        return ("image_media", False)
    if extension in ARCHIVE_EXTENSIONS:
        return ("archive", False)
    if lower_name.startswith("events.out.tfevents") or ".tfevents" in lower_name or extension == ".wandb":
        return ("event_log", False)
    return ("binary_blob", False)


def is_known_binary_artifact(file_name: str, extension: str) -> bool:
    """Return True if filename/extension matches known binary scientific artifacts."""
    if extension in KNOWN_BINARY_EXTENSIONS:
        return True
    lower_name = file_name.lower()
    if lower_name.startswith("events.out.tfevents") or ".tfevents" in lower_name:
        return True
    if lower_name.endswith(".pt.trace.json.gz"):
        return True
    return False


def score_code_path(rel_posix: str) -> int:
    """Compute Stage 1 path heuristic score `S_path` for `CORE_CODE` vs `BOILERPLATE_CODE`."""
    p = PurePosixPath(rel_posix)
    fname_lower = p.name.lower()
    ext = p.suffix.lower()

    if ext in SHELL_SCRIPT_EXTENSIONS:
        return -3
    if fname_lower in {"setup.py", "conftest.py"}:
        return -3
    if fname_lower.startswith("test_") or fname_lower.endswith("_test.py"):
        return -3

    parts_lower = [seg.lower() for seg in p.parts[:-1]]
    if any(seg in {"tests", "test", "benchmarks", "docs", "third_party", "vendor"} for seg in parts_lower):
        return -3

    tokens: set[str] = set()
    for seg in parts_lower:
        tokens.update(tok for tok in _TOKEN_SPLIT_RE.split(seg) if tok)
    stem_tokens = [tok for tok in _TOKEN_SPLIT_RE.split(p.stem.lower()) if tok]
    tokens.update(stem_tokens)

    score = 0
    if tokens & CORE_PATH_KEYWORDS:
        score += 3
    if tokens & BOILERPLATE_PATH_KEYWORDS:
        score -= 2

    if ext in NATIVE_KERNEL_EXTENSIONS and score == 0:
        return 2
    return score


def classify_text_file(
    rel_posix: str,
    raw_text: str,
    ast_scorer: Callable[[str, str], int] | None = None,
) -> FileCategory:
    """Classify a decoded text file into `EXPERIMENT_LOG`, `CONFIG_AND_PAPER`, `CORE_CODE`, or `BOILERPLATE_CODE`."""
    p = PurePosixPath(rel_posix)
    fname = p.name
    fname_lower = fname.lower()
    ext = p.suffix.lower()

    if ext in EXPERIMENT_LOG_EXTENSIONS or (fname_lower.startswith("slurm-") and ext == ".out"):
        return FileCategory.EXPERIMENT_LOG

    if (
        ext in CONFIG_AND_PAPER_EXTENSIONS
        or fname_lower in {"dockerfile", "makefile", "pipfile", "license", ".gitignore", ".paperpackignore", ".gitattributes"}
        or fname_lower.startswith(("readme", "license", "requirements", ".env.example", ".env.template"))
    ):
        return FileCategory.CONFIG_AND_PAPER

    if fname_lower == "__init__.py":
        non_trivial_lines = [
            ln.strip()
            for ln in raw_text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        has_class_or_long_def = ("class " in raw_text) or (len(non_trivial_lines) > 15 and "def " in raw_text)
        if not has_class_or_long_def:
            return FileCategory.BOILERPLATE_CODE

    s_path = score_code_path(rel_posix)
    s_ast = ast_scorer(rel_posix, raw_text) if (ast_scorer is not None and ext == ".py") else 0
    if ext == ".py" and ast_scorer is None and s_path == 0:
        # Lightweight Stage 1 structural hint before full Stage 2 AST engine is active
        if "nn.Module" in raw_text or "def forward(" in raw_text or "LightningModule" in raw_text:
            s_ast = 2
    return FileCategory.CORE_CODE if (s_path + s_ast) >= 1 else FileCategory.BOILERPLATE_CODE


def _decode_bytes_with_fallback(raw_bytes: bytes) -> tuple[str, str]:
    """Decode text bytes using `utf-8-sig` -> `utf-8` -> `latin-1` fallback and normalize newlines."""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            decoded = raw_bytes.decode("utf-8-sig")
            encoding_used = "utf-8-sig"
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("latin-1", errors="replace")
            encoding_used = "latin-1"
    else:
        try:
            decoded = raw_bytes.decode("utf-8")
            encoding_used = "utf-8"
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("latin-1", errors="replace")
            encoding_used = "latin-1"
    return (decoded.replace("\r\n", "\n").replace("\r", "\n"), encoding_used)


def _sniff_streamable_file(
    file_path: Path,
    size_bytes: int,
    sample_limit: int = STREAM_SAMPLE_BYTES,
) -> tuple[bool, str | None, bool, str | None]:
    """Sniff first 8 KB for `\\x00` and read only a bounded sample for disk-streamed files.

    Used for `EXPERIMENT_LOG` and large `.ipynb`/`.json` assets so multi-MB files are never
    pre-truncated in memory before `tabular.py` / `assets.py` stream them directly from disk.

    Returns:
        `(is_binary, sample_or_full_text, is_streamed_only_sample, encoding_used)`
    """
    with open(file_path, "rb") as fh:
        head = fh.read(BINARY_SNIFF_BYTES)
        if b"\x00" in head:
            return (True, None, False, None)
        remaining = max(0, sample_limit - len(head))
        rest = fh.read(remaining) if remaining > 0 else b""
        if b"\x00" in rest:
            return (True, None, False, None)
        has_more = len(fh.read(1)) > 0 or size_bytes > sample_limit

    decoded, enc_used = _decode_bytes_with_fallback(head + rest)
    return (False, decoded, has_more, enc_used)


def _read_or_sniff_file(
    file_path: Path,
    size_bytes: int,
    max_read_bytes: int,
) -> tuple[bool, str | None, bool, str | None]:
    """Sniff first 8 KB for `\\x00`; if text, decode safely with UTF-8 -> UTF-8-SIG -> Latin-1 fallback.

    Returns:
        `(is_binary, decoded_text, was_size_truncated, encoding_used)`
    """
    with open(file_path, "rb") as fh:
        head = fh.read(BINARY_SNIFF_BYTES)
        if b"\x00" in head:
            return (True, None, False, None)

        remaining_budget = max(0, max_read_bytes - len(head))
        rest = fh.read(remaining_budget) if remaining_budget > 0 else b""
        if b"\x00" in rest:
            return (True, None, False, None)
        extra = fh.read(1)
        was_truncated = len(extra) > 0 or size_bytes > max_read_bytes

    normalized, encoding_used = _decode_bytes_with_fallback(head + rest)
    return (False, normalized, was_truncated, encoding_used)


def aggregate_artifacts(
    artifacts: list[ArtifactEntry],
    threshold: int = ARTIFACT_GROUP_THRESHOLD,
) -> tuple[list[ArtifactEntry], list[ArtifactGroup]]:
    """Aggregate >`threshold` same-directory, same-extension binary files into `ArtifactGroup` summaries.

    Model weight files (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`) enjoy top display
    priority and are sorted ahead of other individual binary artifacts.
    """
    buckets: dict[tuple[str, str], list[ArtifactEntry]] = defaultdict(list)
    for item in artifacts:
        posix_obj = PurePosixPath(item.rel_path)
        parent_str = "" if str(posix_obj.parent) == "." else posix_obj.parent.as_posix()
        ext_key = item.extension if item.extension else "<no-ext>"
        buckets[(parent_str, ext_key)].append(item)

    individuals: list[ArtifactEntry] = []
    groups: list[ArtifactGroup] = []

    for (dir_posix, ext_key), entries in sorted(buckets.items()):
        if len(entries) > threshold:
            wildcard = f"*{ext_key}" if ext_key != "<no-ext>" else "*"
            pattern_display = f"{dir_posix}/{wildcard}" if dir_posix else wildcard
            total_bytes = sum(e.size_bytes for e in entries)
            empty_count = sum(1 for e in entries if e.is_empty_warning)
            sample = entries[0]
            groups.append(
                ArtifactGroup(
                    dir_posix=dir_posix,
                    extension=ext_key,
                    pattern_display=pattern_display,
                    file_count=len(entries),
                    total_bytes=total_bytes,
                    artifact_kind=sample.artifact_kind,
                    is_model_weight=sample.is_model_weight,
                    empty_file_count=empty_count,
                )
            )
        else:
            individuals.extend(entries)

    individuals.sort(key=lambda a: (not a.is_model_weight, a.rel_path))
    groups.sort(key=lambda g: (not g.is_model_weight, g.pattern_display))
    return (individuals, groups)


def build_directory_tree(
    repo_name: str,
    scanned_files: list[ScannedFile],
    individual_artifacts: list[ArtifactEntry],
    aggregated_artifacts: list[ArtifactGroup],
) -> str:
    """Build a deterministic ASCII directory tree using aggregated artifact summaries."""
    badge_by_cat: dict[FileCategory, str] = {
        FileCategory.CORE_CODE: "[CORE]",
        FileCategory.BOILERPLATE_CODE: "[BOILERPLATE]",
        FileCategory.EXPERIMENT_LOG: "[LOG]",
        FileCategory.CONFIG_AND_PAPER: "[CONFIG/PAPER]",
    }

    leaf_labels: dict[str, str] = {}
    for sf in scanned_files:
        if sf.category == FileCategory.BINARY_ARTIFACT:
            continue
        badge = badge_by_cat.get(sf.category, "")
        leaf_labels[sf.rel_path] = f"{PurePosixPath(sf.rel_path).name} {badge}".rstrip()

    for art in individual_artifacts:
        warn = " [EMPTY!]" if art.is_empty_warning else ""
        tag = "WEIGHT" if art.is_model_weight else "ARTIFACT"
        leaf_labels[art.rel_path] = f"{PurePosixPath(art.rel_path).name} [{tag}: {art.size_human}]{warn}"

    for grp in aggregated_artifacts:
        wildcard = f"*{grp.extension}" if grp.extension != "<no-ext>" else "*"
        synthetic_key = f"{grp.dir_posix}/{wildcard}" if grp.dir_posix else wildcard
        leaf_labels[synthetic_key] = f"{wildcard} ({grp.file_count:,} files, {grp.size_human}) [AGGREGATED]"

    if not leaf_labels:
        return f"{repo_name}/\n└── (empty repository)"

    tree: dict[str, dict] = {}
    for rel_key in sorted(leaf_labels):
        parts = rel_key.split("/")
        cursor = tree
        for seg in parts[:-1]:
            cursor = cursor.setdefault(seg, {})
        cursor[f"\x00{parts[-1]}"] = leaf_labels[rel_key]  # type: ignore[assignment]

    lines: list[str] = [f"{repo_name}/"]

    def _walk(node: dict[str, object], prefix: str) -> None:
        dir_keys = sorted(k for k in node if not k.startswith("\x00"))
        file_keys = sorted(k for k in node if k.startswith("\x00"))
        ordered = [(k, True) for k in dir_keys] + [(k, False) for k in file_keys]
        total = len(ordered)
        for idx, (key, is_dir_entry) in enumerate(ordered):
            is_last = idx == total - 1
            connector = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            if is_dir_entry:
                lines.append(f"{prefix}{connector}{key}/")
                child_node = node[key]
                if isinstance(child_node, dict):
                    _walk(child_node, child_prefix)
            else:
                lines.append(f"{prefix}{connector}{node[key]}")

    _walk(tree, "")
    return "\n".join(lines)


def _build_output_exclusion_set(output_path: Path | None) -> set[str]:
    excluded: set[str] = set()
    if output_path is None:
        return excluded
    excluded.add(os.path.normcase(os.path.abspath(str(output_path))))
    try:
        excluded.add(os.path.normcase(str(output_path.resolve())))
    except OSError:
        pass
    return excluded


def scan_repository(
    config: PackConfig,
    ast_scorer: Callable[[str, str], int] | None = None,
) -> ScanResult:
    """Safely traverse `config.repo_path`, prune `HARD_IGNORE` dirs, and route all files."""
    repo_root = config.repo_path.resolve(strict=True)
    output_exclusions = _build_output_exclusion_set(config.output_path)

    include_rx = compile_cli_globs(config.include_patterns)
    exclude_rx = compile_cli_globs(config.exclude_patterns)

    gitignore = GitIgnoreMatcher()
    root_gitignore = repo_root / ".gitignore"
    if root_gitignore.is_file() and not _is_symlink_or_junction(root_gitignore):
        gitignore.add_gitignore_file(root_gitignore, base_prefix="")

    paperpackignore = GitIgnoreMatcher()
    root_ppignore = repo_root / ".paperpackignore"
    if root_ppignore.is_file() and not _is_symlink_or_junction(root_ppignore):
        paperpackignore.add_gitignore_file(root_ppignore, base_prefix="")

    def _is_soft_ignored(rel_posix_target: str, *, is_dir: bool) -> bool:
        pp_dec = paperpackignore.decide(rel_posix_target, is_dir=is_dir)
        if pp_dec is not None:
            return pp_dec
        return gitignore.is_ignored(rel_posix_target, is_dir=is_dir)

    scanned_files: list[ScannedFile] = []
    raw_artifacts: list[ArtifactEntry] = []
    skipped_symlinks: list[str] = []
    category_counts: dict[str, int] = {cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE}
    category_bytes: dict[str, int] = {cat.value: 0 for cat in FileCategory if cat != FileCategory.HARD_IGNORE}

    for current_root_str, dirs, files in os.walk(repo_root, topdown=True, followlinks=False):
        current_root = Path(current_root_str)
        rel_cur_dir = (
            "" if current_root == repo_root else current_root.relative_to(repo_root).as_posix()
        )

        # Load nested `.gitignore` and `.paperpackignore` if present in subdirectories
        if rel_cur_dir:
            nested_gi = current_root / ".gitignore"
            if nested_gi.is_file() and not _is_symlink_or_junction(nested_gi):
                gitignore.add_gitignore_file(nested_gi, base_prefix=rel_cur_dir)
            nested_ppi = current_root / ".paperpackignore"
            if nested_ppi.is_file() and not _is_symlink_or_junction(nested_ppi):
                paperpackignore.add_gitignore_file(nested_ppi, base_prefix=rel_cur_dir)

        # 1. In-place pruning of subdirectories (`dirs[:] = ...`)
        dirs.sort()
        kept_dirs: list[str] = []
        for d in dirs:
            if is_hard_ignore_dir(d):
                continue

            dir_path = current_root / d
            rel_dir_posix = f"{rel_cur_dir}/{d}" if rel_cur_dir else d

            if _is_symlink_or_junction(dir_path):
                # Never follow symlinked/junction directories: prevents cycles & out-of-repo traversal
                skipped_symlinks.append(rel_dir_posix)
                continue

            try:
                resolved_dir = dir_path.resolve(strict=True)
            except OSError:
                skipped_symlinks.append(rel_dir_posix)
                continue

            if not _is_within_root(resolved_dir, repo_root):
                skipped_symlinks.append(rel_dir_posix)
                continue

            if exclude_rx and _matches_any(rel_dir_posix, exclude_rx):
                continue

            if (
                not include_rx
                and not paperpackignore.has_negation
                and not gitignore.has_negation
                and _is_soft_ignored(rel_dir_posix, is_dir=True)
            ):
                continue

            kept_dirs.append(d)
        dirs[:] = kept_dirs

        # 2. Evaluate files in sorted order
        files.sort()
        for fname in files:
            file_path = current_root / fname
            rel_posix = f"{rel_cur_dir}/{fname}" if rel_cur_dir else fname
            ext = file_path.suffix.lower()

            # Self-inclusion guard for active `-o/--output` file
            norm_abs = os.path.normcase(os.path.abspath(str(file_path)))
            if norm_abs in output_exclusions:
                continue

            if _is_symlink_or_junction(file_path):
                try:
                    resolved_file = file_path.resolve(strict=True)
                except OSError:
                    skipped_symlinks.append(rel_posix)
                    continue
                if not _is_within_root(resolved_file, repo_root) or resolved_file.is_dir():
                    skipped_symlinks.append(rel_posix)
                    continue
                if os.path.normcase(str(resolved_file)) in output_exclusions:
                    continue

            if is_hard_ignore_file(fname, ext):
                continue

            if exclude_rx and _matches_any(rel_posix, exclude_rx):
                continue

            if include_rx:
                if not _matches_any(rel_posix, include_rx):
                    continue
            else:
                if _is_soft_ignored(rel_posix, is_dir=False):
                    continue

            try:
                file_stat = file_path.stat()
            except OSError:
                continue
            # A repository can contain FIFOs, sockets, and device nodes. Reading
            # any of these as ordinary source may block or access external data.
            if not stat.S_ISREG(file_stat.st_mode):
                continue
            size_bytes = file_stat.st_size

            if is_known_binary_artifact(fname, ext):
                kind, is_weight = infer_artifact_kind(fname, ext)
                art = ArtifactEntry(
                    rel_path=rel_posix,
                    size_bytes=size_bytes,
                    extension=ext,
                    artifact_kind=kind,
                    is_model_weight=is_weight,
                    is_empty_warning=(size_bytes == 0),
                )
                raw_artifacts.append(art)
                scanned_files.append(
                    ScannedFile(
                        rel_path=rel_posix,
                        abs_path=file_path,
                        category=FileCategory.BINARY_ARTIFACT,
                        size_bytes=size_bytes,
                        extension=ext,
                        is_binary=True,
                        raw_text=None,
                    )
                )
                category_counts[FileCategory.BINARY_ARTIFACT.value] += 1
                category_bytes[FileCategory.BINARY_ARTIFACT.value] += size_bytes
                continue

            is_exp_log = ext in EXPERIMENT_LOG_EXTENSIONS
            is_disk_managed_asset = ext in {".ipynb", ".json", ".bib"} and size_bytes > min(
                config.max_file_read_bytes, STREAM_SAMPLE_BYTES
            )

            # Sniff first 8 KB for null bytes; streamable logs & large JSON/ipynb bypass pre-truncation
            try:
                if is_exp_log or is_disk_managed_asset:
                    is_bin, text, is_stream_sample, enc_used = _sniff_streamable_file(
                        file_path,
                        size_bytes=size_bytes,
                        sample_limit=STREAM_SAMPLE_BYTES,
                    )
                    was_truncated = False
                else:
                    is_bin, text, was_truncated, enc_used = _read_or_sniff_file(
                        file_path,
                        size_bytes=size_bytes,
                        max_read_bytes=config.max_file_read_bytes,
                    )
                    is_stream_sample = False
            except OSError:
                continue

            if is_bin or text is None:
                kind, is_weight = infer_artifact_kind(fname, ext)
                art = ArtifactEntry(
                    rel_path=rel_posix,
                    size_bytes=size_bytes,
                    extension=ext,
                    artifact_kind=kind,
                    is_model_weight=is_weight,
                    is_empty_warning=(size_bytes == 0),
                )
                raw_artifacts.append(art)
                scanned_files.append(
                    ScannedFile(
                        rel_path=rel_posix,
                        abs_path=file_path,
                        category=FileCategory.BINARY_ARTIFACT,
                        size_bytes=size_bytes,
                        extension=ext,
                        is_binary=True,
                        raw_text=None,
                    )
                )
                category_counts[FileCategory.BINARY_ARTIFACT.value] += 1
                category_bytes[FileCategory.BINARY_ARTIFACT.value] += size_bytes
                continue

            category = classify_text_file(rel_posix, text, ast_scorer=ast_scorer)
            scanned_files.append(
                ScannedFile(
                    rel_path=rel_posix,
                    abs_path=file_path,
                    category=category,
                    size_bytes=size_bytes,
                    extension=ext,
                    is_binary=False,
                    raw_text=text,
                    was_size_truncated=was_truncated,
                    encoding_used=enc_used,
                    is_streamed_from_disk=(is_exp_log or is_stream_sample),
                )
            )
            category_counts[category.value] += 1
            category_bytes[category.value] += size_bytes

    scanned_files.sort(key=lambda sf: sf.rel_path)
    individual_artifacts, aggregated_artifacts = aggregate_artifacts(raw_artifacts)
    directory_tree = build_directory_tree(
        repo_name="[PROJECT_ROOT]",
        scanned_files=scanned_files,
        individual_artifacts=individual_artifacts,
        aggregated_artifacts=aggregated_artifacts,
    )

    return ScanResult(
        repo_root=repo_root,
        scanned_files=scanned_files,
        individual_artifacts=individual_artifacts,
        aggregated_artifacts=aggregated_artifacts,
        directory_tree=directory_tree,
        category_counts=category_counts,
        category_bytes=category_bytes,
        skipped_symlinks=sorted(set(skipped_symlinks)),
    )
