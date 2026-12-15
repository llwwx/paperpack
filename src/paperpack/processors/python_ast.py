"""Line-slicing Python AST model classifier and selective boilerplate folder.

Iron Rule:
- NEVER call `ast.unparse()`! All folding operates directly on the original source line array
  via 1-based `(lineno, end_lineno)` slices so inline tensor dimension comments
  (e.g., `# x: [B, C, H, W] -> [B, N, D]`) and original formatting are preserved character-for-character.
- Every valid Python file folded in `paper` mode is post-verified with `ast.parse()` to guarantee
  zero indentation shifts and zero syntax breakage (functions lacking docstrings receive an
  aligned `...` ellipsis stub beneath the fold marker).
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import PurePosixPath

from paperpack.models import (
    BudgetAction,
    FileCategory,
    ProcessedFile,
    Profile,
    ScannedFile,
)
from paperpack.scanner import score_code_path

BOILERPLATE_FOLD_MIN_LINES: int = 8
CORE_HELPER_FOLD_MIN_LINES: int = 5

_CODE_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".rs": "rust",
    ".jl": "julia",
    ".r": "r",
    ".m": "matlab",
    ".sh": "bash",
    ".bat": "batch",
    ".ps1": "powershell",
}

_CORE_BASE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "Module",
        "LightningModule",
        "PreTrainedModel",
        "Function",
        "Loss",
        "_Loss",
        "_WeightedLoss",
        "Dataset",
        "IterableDataset",
        "VisionDataset",
        "Optimizer",
        "LRScheduler",
        "_LRScheduler",
        "Model",
        "Layer",
        "BaseEstimator",
    }
)

_SCHEMA_DECORATOR_NAMES: frozenset[str] = frozenset(
    {
        "dataclass",
        "define",
        "frozen",
        "mutable",
    }
)

_SCHEMA_BASE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "BaseModel",
        "TypedDict",
        "NamedTuple",
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "Protocol",
    }
)

_CORE_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "forward",
        "backward",
        "compute_loss",
        "loss_fn",
        "training_step",
        "validation_step",
        "test_step",
        "sample",
        "denoise",
        "ode_func",
        "energy",
    }
)

_CORE_DECORATOR_ATTRS: frozenset[str] = frozenset(
    {
        "compile",
        "script",
        "jit",
        "njit",
        "compact",
    }
)

_HIGH_VALUE_TENSOR_FUNCS: frozenset[str] = frozenset(
    {
        "einsum",
        "fft",
        "fft2",
        "rfft",
        "ifft",
        "linalg",
        "grad",
        "vmap",
        "jvp",
        "conv1d",
        "conv2d",
        "conv3d",
        "scaled_dot_product_attention",
        "cross_entropy",
        "mse_loss",
        "l1_loss",
        "kl_div",
        "binary_cross_entropy_with_logits",
    }
)

_TENSOR_NAMESPACES: frozenset[str] = frozenset(
    {"torch", "F", "nn", "jnp", "jax", "np", "scipy", "tl", "triton"}
)

_BOILERPLATE_IMPORTS: frozenset[str] = frozenset(
    {
        "logging",
        "matplotlib",
        "pyplot",
        "plt",
        "seaborn",
        "sns",
        "tqdm",
        "wandb",
        "tensorboard",
        "shutil",
        "subprocess",
        "urllib",
        "requests",
    }
)

# Hyperparameter CLI calls & parser builder names that MUST NEVER be folded
_HYPERPARAM_CALL_NAMES: frozenset[str] = frozenset(
    {
        "add_argument",
        "add_option",
        "add_argument_group",
        "add_mutually_exclusive_group",
        "set_defaults",
        "Option",
        "option",
    }
)

_HYPERPARAM_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "parse_args",
        "get_args",
        "get_parser",
        "build_parser",
        "create_parser",
        "make_parser",
        "add_args",
        "register_args",
        "default_hparams",
    }
)

# Pure engineering helpers eligible for local intra-file folding even inside `CORE_CODE`
_PURE_ENGINEERING_HELPER_EXACT: frozenset[str] = frozenset(
    {
        "setup_logger",
        "init_logger",
        "get_logger",
        "create_logger",
        "configure_logging",
        "build_logger",
        "seed_everything",
        "set_seed",
        "set_random_seed",
        "fix_seed",
        "init_seeds",
        "save_checkpoint",
        "load_checkpoint",
        "init_distributed",
        "init_distributed_mode",
        "setup_distributed",
        "cleanup_distributed",
        "save_code",
        "backup_code",
        "print_environment",
    }
)

_PURE_ENGINEERING_HELPER_PREFIXES: tuple[str, ...] = (
    "plot_",
    "visualize_",
    "draw_",
    "render_plot",
    "save_plot",
    "export_plot",
    "log_images",
)

_LEADING_WS_RE = re.compile(r"^[ \t]*")


def infer_code_language(extension: str) -> str:
    """Map a source file extension to a Markdown/syntax highlight tag."""
    return _CODE_LANGUAGE_MAP.get(extension.lower(), "text")


def _extract_attr_or_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _extract_attr_or_name(node.func)
    if isinstance(node, ast.Subscript):
        return _extract_attr_or_name(node.value)
    return ""


def _extract_root_namespace(node: ast.AST) -> str:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    return ""


def _is_core_base_class(base_node: ast.AST) -> bool:
    leaf = _extract_attr_or_name(base_node)
    if not leaf:
        return False
    if leaf in _CORE_BASE_CLASS_NAMES:
        return True
    if leaf.endswith(("Module", "Loss", "Dataset", "PreTrainedModel", "Layer", "Optimizer")):
        return True
    return False


def _class_inherits_core_base(cls_node: ast.ClassDef) -> bool:
    return any(_is_core_base_class(b) for b in cls_node.bases)


def _is_dataclass_or_schema_class(cls_node: ast.ClassDef) -> bool:
    """Return True if `cls_node` is a `@dataclass`, Pydantic `BaseModel`, `TypedDict`, `Enum`, etc."""
    for dec in cls_node.decorator_list:
        if _extract_attr_or_name(dec) in _SCHEMA_DECORATOR_NAMES:
            return True
    for base in cls_node.bases:
        if _extract_attr_or_name(base) in _SCHEMA_BASE_CLASS_NAMES:
            return True
    return False


def _contains_hyperparam_definitions(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if `fn_node` defines CLI/experiment hyperparameters (e.g., `add_argument`)."""
    if fn_node.name.lower() in _HYPERPARAM_FUNC_NAMES:
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call) and _extract_attr_or_name(sub.func) in (
                _HYPERPARAM_CALL_NAMES | {"ArgumentParser"}
            ):
                return True
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            callee = _extract_attr_or_name(sub.func)
            if callee in _HYPERPARAM_CALL_NAMES:
                return True
    return False


def _is_pure_engineering_helper(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if `fn_node` is a pure logging/seeding/checkpoint/plotting helper."""
    if _contains_hyperparam_definitions(fn_node):
        return False
    name_lower = fn_node.name.lower()
    if name_lower in _PURE_ENGINEERING_HELPER_EXACT:
        return True
    if name_lower.startswith(_PURE_ENGINEERING_HELPER_PREFIXES):
        return True
    return False


def score_python_ast(source: str) -> tuple[int, ast.Module | None, bool]:
    """Parse `source` and compute structural AST score `S_ast`."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return (0, None, True)

    has_core_class = False
    has_core_method_or_jit = False
    has_high_math = False
    tensor_ns_calls = 0
    boilerplate_import_hits = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if _class_inherits_core_base(node):
                has_core_class = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in _CORE_METHOD_NAMES:
                has_core_method_or_jit = True
            for dec in node.decorator_list:
                if _extract_attr_or_name(dec) in _CORE_DECORATOR_ATTRS:
                    has_core_method_or_jit = True
        elif isinstance(node, ast.MatMult):
            has_high_math = True
        elif isinstance(node, ast.Call):
            fn_leaf = _extract_attr_or_name(node.func)
            if fn_leaf in _HIGH_VALUE_TENSOR_FUNCS:
                has_high_math = True
            root_ns = _extract_root_namespace(node.func)
            if root_ns in _TENSOR_NAMESPACES:
                tensor_ns_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                if top_pkg in _BOILERPLATE_IMPORTS or (alias.asname and alias.asname in _BOILERPLATE_IMPORTS):
                    boilerplate_import_hits += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top_pkg = node.module.split(".")[0]
                if top_pkg in _BOILERPLATE_IMPORTS:
                    boilerplate_import_hits += 1

    if tensor_ns_calls >= 5:
        has_high_math = True

    score = 0
    if has_core_class:
        score += 4
    if has_core_method_or_jit:
        score += 3
    if has_high_math:
        score += 2
    if not has_core_class and not has_core_method_or_jit and not has_high_math and boilerplate_import_hits >= 2:
        score -= 2

    score = max(-3, min(6, score))
    return (score, tree, False)


def _is_hard_boilerplate_python_path(rel_posix: str, tree: ast.Module | None) -> bool:
    p = PurePosixPath(rel_posix)
    fname_lower = p.name.lower()
    parts_lower = [seg.lower() for seg in p.parts[:-1]]

    if fname_lower in {"setup.py", "conftest.py"}:
        return True
    if fname_lower.startswith("test_") or fname_lower.endswith("_test.py"):
        return True
    if any(seg in {"tests", "test", "benchmarks", "docs"} for seg in parts_lower):
        return True

    if fname_lower == "__init__.py" and tree is not None:
        has_substantive_def = False
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                has_substantive_def = True
                break
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = stmt.end_lineno or stmt.lineno
                if (end_ln - stmt.lineno + 1) > 10:
                    has_substantive_def = True
                    break
        if not has_substantive_def:
            return True

    return False


def classify_python_source(
    rel_posix: str,
    source: str,
) -> tuple[FileCategory, ast.Module | None, bool]:
    """Compute `S_total = S_path + S_ast` and return `(FileCategory, tree, had_syntax_error)`."""
    s_path = score_code_path(rel_posix)
    s_ast, tree, had_syntax_error = score_python_ast(source)

    if _is_hard_boilerplate_python_path(rel_posix, tree):
        return (FileCategory.BOILERPLATE_CODE, tree, had_syntax_error)

    s_total = s_path + s_ast
    category = FileCategory.CORE_CODE if s_total >= 1 else FileCategory.BOILERPLATE_CODE
    return (category, tree, had_syntax_error)


def _find_signature_end_lineno(
    lines: list[str],
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    first_body_lineno: int,
) -> int:
    """Locate the exact 1-based line number where `def` / `async def` finishes its header `:`.

    Uses Python's standard `tokenize` lexer over the header slice so multi-line strings,
    default dict literals (`{"a": 1}`), type annotations, and comments never confuse `:`.
    """
    if first_body_lineno <= fn_node.lineno:
        return fn_node.lineno

    max_scan_line = min(len(lines), first_body_lineno)
    snippet_lines = lines[fn_node.lineno - 1 : max_scan_line]
    snippet = "\n".join(snippet_lines) + "\n"

    depth = 0
    seen_def_keyword = False
    seen_open_paren = False

    try:
        for tok in tokenize.generate_tokens(io.StringIO(snippet).readline):
            tok_type, tok_str, (rel_line, _), _, _ = tok
            if tok_type == tokenize.NAME and tok_str == "def" and depth == 0:
                seen_def_keyword = True
                continue
            if not seen_def_keyword:
                continue
            if tok_type == tokenize.OP:
                if tok_str in ("(", "[", "{"):
                    depth += 1
                    if tok_str == "(":
                        seen_open_paren = True
                elif tok_str in (")", "]", "}"):
                    depth = max(0, depth - 1)
                elif tok_str == ":" and seen_open_paren and depth == 0:
                    return fn_node.lineno + rel_line - 1
    except (tokenize.TokenError, IndentationError):
        pass

    return max(fn_node.lineno, first_body_lineno - 1)


def _first_stmt_start_lineno(stmt: ast.stmt) -> int:
    """Return earliest 1-based line of `stmt`, accounting for decorators on inner defs/classes."""
    decorators = getattr(stmt, "decorator_list", None)
    if decorators:
        return min([d.lineno for d in decorators] + [stmt.lineno])
    return stmt.lineno


def _compute_function_fold_span(
    lines: list[str],
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    min_fold_lines: int,
) -> tuple[int, int, list[str]] | None:
    """Compute `(fold_start_1based, fold_end_1based, replacement_lines)` for `fn_node`, or None.

    Guarantees:
    - Docstring-only abstract functions (`len(fn_node.body) == 1` with docstring) return `None`.
    - Single-line functions (`def noop(): pass`) return `None`.
    - Multi-line decorators (`@torch.no_grad()`, etc.) sit above `fn_node.lineno` and remain intact.
    - Functions WITHOUT a docstring receive an aligned `...` ellipsis stub statement beneath the
      fold comment so the resulting file remains 100% valid `ast.parse()` Python.
    """
    if not fn_node.body or fn_node.end_lineno is None:
        return None

    first_stmt = fn_node.body[0]
    has_docstring = (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
    )

    if has_docstring:
        # Docstring-only abstract method/stub: nothing left to fold!
        if len(fn_node.body) <= 1 or first_stmt.end_lineno is None:
            return None
        fold_start = first_stmt.end_lineno + 1
        ref_stmt_lineno = _first_stmt_start_lineno(fn_node.body[1])
    else:
        first_body_start = _first_stmt_start_lineno(first_stmt)
        if first_body_start <= fn_node.lineno:
            # Single-line `def noop(): pass` -> never fold
            return None
        sig_end = _find_signature_end_lineno(lines, fn_node, first_body_start)
        if first_body_start <= sig_end:
            # Inline body on final line of multi-line signature (`def f(\n a\n): pass`) -> never fold
            return None
        fold_start = sig_end + 1
        ref_stmt_lineno = first_body_start

    fold_end = fn_node.end_lineno
    folded_count = fold_end - fold_start + 1
    if folded_count <= min_fold_lines or fold_start > len(lines):
        return None

    indent_source_line = lines[min(len(lines) - 1, ref_stmt_lineno - 1)]
    ws_match = _LEADING_WS_RE.match(indent_source_line)
    indent = ws_match.group(0) if (ws_match and ws_match.group(0)) else (" " * (fn_node.col_offset + 4))

    marker = f"{indent}# ... [paperpack: folded {folded_count} lines (L{fold_start}-L{fold_end})] ..."
    replacement_lines = [marker] if has_docstring else [marker, f"{indent}..."]
    return (fold_start, fold_end, replacement_lines)


def _collect_boilerplate_class_spans(
    lines: list[str],
    cls_node: ast.ClassDef,
    fold_spans: list[tuple[int, int, list[str]]],
) -> None:
    """Collect foldable method spans inside auxiliary boilerplate classes while protecting `@dataclass` / core models."""
    if _class_inherits_core_base(cls_node) or _is_dataclass_or_schema_class(cls_node):
        return

    for member in cls_node.body:
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _contains_hyperparam_definitions(member):
                continue
            span = _compute_function_fold_span(
                lines,
                member,
                min_fold_lines=BOILERPLATE_FOLD_MIN_LINES,
            )
            if span is not None:
                fold_spans.append(span)
        elif isinstance(member, ast.ClassDef):
            _collect_boilerplate_class_spans(lines, member, fold_spans)


def fold_python_by_line_slicing(
    source: str,
    tree: ast.Module,
    category: FileCategory,
) -> tuple[str, bool]:
    """Fold boilerplate function/method bodies by slicing original source lines (ZERO `ast.unparse`)."""
    if not source:
        return (source, False)

    lines = source.splitlines(keepends=False)
    trailing_newline = source.endswith("\n")
    fold_spans: list[tuple[int, int, list[str]]] = []

    if category == FileCategory.CORE_CODE:
        # In `CORE_CODE`, ONLY fold top-level pure engineering helpers (`setup_logger`, `plot_*`, etc.)
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_pure_engineering_helper(stmt):
                    span = _compute_function_fold_span(
                        lines,
                        stmt,
                        min_fold_lines=CORE_HELPER_FOLD_MIN_LINES,
                    )
                    if span is not None:
                        fold_spans.append(span)
    else:
        # In `BOILERPLATE_CODE`, preserve imports, constants, `@dataclass` fields, class headers,
        # signatures, docstrings, and `add_argument` functions; fold long bodies (> 8 lines).
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _contains_hyperparam_definitions(stmt):
                    continue
                span = _compute_function_fold_span(
                    lines,
                    stmt,
                    min_fold_lines=BOILERPLATE_FOLD_MIN_LINES,
                )
                if span is not None:
                    fold_spans.append(span)
            elif isinstance(stmt, ast.ClassDef):
                _collect_boilerplate_class_spans(lines, stmt, fold_spans)

    if not fold_spans:
        return (source, False)

    fold_spans.sort(key=lambda item: item[0])
    spliced: list[str] = []
    cursor_1based = 1

    for start_1b, end_1b, repl_lines in fold_spans:
        if start_1b < cursor_1based:
            continue
        spliced.extend(lines[cursor_1based - 1 : start_1b - 1])
        spliced.extend(repl_lines)
        cursor_1based = end_1b + 1

    if cursor_1based <= len(lines):
        spliced.extend(lines[cursor_1based - 1 :])

    reconstructed = "\n".join(spliced)
    if trailing_newline:
        reconstructed += "\n"

    # Compiler-level syntax invariant guard: folded Python MUST remain 100% syntactically valid!
    try:
        ast.parse(reconstructed)
    except SyntaxError:
        return (source, False)

    return (reconstructed, True)


def _fold_shell_script_for_paper(source: str) -> tuple[str, bool]:
    """Keep header comments and first 25 lines for oversized shell batch scripts in `paper` mode."""
    lines = source.splitlines(keepends=False)
    if len(lines) <= 30:
        return (source, False)
    kept = lines[:25]
    omitted = len(lines) - 25
    kept.append(f"# ... [paperpack: folded {omitted} lines (L26-L{len(lines)})] ...")
    return ("\n".join(kept) + ("\n" if source.endswith("\n") else ""), True)


def process_code_file(scanned: ScannedFile, profile: Profile) -> ProcessedFile:
    """Classify Python/code files via AST + path heuristics and perform `paper`-profile line-slice folding."""
    text = scanned.raw_text or ""
    orig_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    ext_lower = scanned.extension.lower()
    note: str | None = None
    was_folded = False

    if ext_lower == ".py":
        final_category, tree, had_syntax_error = classify_python_source(scanned.rel_path, text)
        scanned.category = final_category

        if had_syntax_error:
            note = "SyntaxError detected: AST folding skipped, raw source preserved."
        elif profile == Profile.PAPER and tree is not None and not scanned.was_size_truncated:
            text, was_folded = fold_python_by_line_slicing(text, tree, final_category)
    else:
        final_category = scanned.category
        if (
            profile == Profile.PAPER
            and final_category == FileCategory.BOILERPLATE_CODE
            and ext_lower in {".sh", ".bat", ".ps1"}
            and not scanned.was_size_truncated
        ):
            text, was_folded = _fold_shell_script_for_paper(text)

    if scanned.was_size_truncated:
        action = BudgetAction.TRUNCATED_SAFE.value
        trunc_note = "Truncated at safe single-file read limit to prevent OOM."
        note = f"{note}; {trunc_note}" if note else trunc_note
        text = text.rstrip("\n") + "\n# ... [paperpack: truncated at safe file-size read limit] ...\n"
    elif was_folded:
        action = BudgetAction.FOLDED.value
    else:
        action = BudgetAction.KEPT.value

    proc_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    return ProcessedFile(
        rel_path=scanned.rel_path,
        category=final_category,
        content=text,
        language=infer_code_language(ext_lower),
        action=action,
        original_size_bytes=scanned.size_bytes,
        original_lines=orig_lines,
        processed_lines=proc_lines,
        note=note,
    )
