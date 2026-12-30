"""Stage 3 release-grade hardening, CLI UX, and self-dogfooding acceptance tests."""

from __future__ import annotations

import ast
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from paperpack.cli import app, execute_pack
from paperpack.models import PackConfig, Profile
from paperpack.sanitizer import Sanitizer

runner = CliRunner()
REPO_SELF_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Dirty Scientific Tabular Data Hardening (BOM, savetxt #, matrix, ;, sci)
# ---------------------------------------------------------------------------


def test_tabular_bom_savetxt_headerless_matrix_scinot_and_semicolon(tmp_path: Path) -> None:
    repo = tmp_path / "dirty_tables_repo"
    (repo / "runs").mkdir(parents=True)

    # A. UTF-8 BOM prefixed CSV (`\xef\xbb\xbfepoch,val_loss,val_psnr`)
    bom_rows = ["epoch,val_loss,val_psnr"] + [
        f"{ep},{0.50 - ep * 0.01:.4f},{28.0 + ep * 0.25:.2f}" for ep in range(1, 21)
    ]
    (repo / "runs" / "bom_metrics.csv").write_bytes(b"\xef\xbb\xbf" + ("\n".join(bom_rows) + "\n").encode("utf-8"))

    # B. `numpy.savetxt` `# col1 col2 col3` space-delimited table + scientific notation + mid-file `#`
    savetxt_lines = [
        "# Exported via numpy.savetxt",
        "# epoch train_loss val_psnr",
    ]
    for ep in range(1, 25):
        if ep == 10:
            savetxt_lines.append("# checkpoint saved at epoch 10")
        loss_str = "1.25e-04" if ep == 19 else f"{9.50e-01 * (0.90**ep):.3e}"
        psnr_str = "3.85E+01" if ep == 19 else f"{2.20e01 + ep * 0.4:.2E}"
        savetxt_lines.append(f"{ep} {loss_str} {psnr_str}")
    (repo / "runs" / "savetxt_curve.csv").write_text("\n".join(savetxt_lines) + "\n", encoding="utf-8")

    # C. Pure headerless floating-point numeric matrix CSV (row 1 MUST NOT become column names!)
    matrix_lines = [f"{1.10e-01 * r:.4e},{-3.40e02 + r:.2E},{0.500 + r * 0.01:.4f},{9.81e00:.2e}" for r in range(1, 31)]
    (repo / "runs" / "embedding_matrix.csv").write_text("\n".join(matrix_lines) + "\n", encoding="utf-8")

    # D. Semicolon `;` delimited CSV with scientific notation
    semi_lines = ["epoch;dice_loss;val_oa"] + [
        f"{ep};{'8.20e-02' if ep == 16 else f'{4.50e-01 - ep * 0.01:.2e}'};"
        f"{'97.90%' if ep == 16 else f'{88.0 + ep * 0.3:.2f}%'}"
        for ep in range(1, 22)
    ]
    (repo / "runs" / "semicolon_metrics.csv").write_text("\n".join(semi_lines) + "\n", encoding="utf-8")

    res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    by_path = {ef.rel_path: ef.content for ef in res.experiment_files}

    # Verify A: BOM stripped so `epoch`, `val_loss`, and `val_psnr` match lexicon cleanly
    bom_out = by_path["runs/bom_metrics.csv"]
    assert "\ufeff" not in bom_out
    assert "val_loss: best=0.3000 (MIN @ epoch=20)" in bom_out
    assert "val_psnr: best=33.00 (MAX @ epoch=20)" in bom_out

    # Verify B: `numpy.savetxt` `# epoch train_loss val_psnr` header recognized & sci-notation parsed
    save_out = by_path["runs/savetxt_curve.csv"]
    assert "epoch train_loss val_psnr" in save_out
    assert "train_loss: best=1.25e-04 (MIN @ epoch=19)" in save_out
    assert "val_psnr: best=3.85E+01 (MAX @ epoch=19)" in save_out
    assert "# checkpoint saved at epoch 10" not in save_out

    # Verify C: Headerless numeric matrix synthesized `col_0..col_3`, preserved row 1, and guessed NO `[BEST`
    mat_out = by_path["runs/embedding_matrix.csv"]
    assert "30 rows x 4 columns" in mat_out
    assert "col_0,col_1,col_2,col_3" in mat_out
    assert "1.1000e-01,-3.39E+02,0.5100,9.81e+00" in mat_out  # First row kept as data, not header!
    assert "[BEST:" not in mat_out

    # Verify D: Semicolon CSV parsed accurately
    semi_out = by_path["runs/semicolon_metrics.csv"]
    assert "dice_loss: best=8.20e-02 (MIN @ epoch=16)" in semi_out
    assert "val_oa: best=97.90% (MAX @ epoch=16)" in semi_out


# ---------------------------------------------------------------------------
# 2. Python AST Edge Cases: Multi-line Decorators, async def, dataclass, stubs
# ---------------------------------------------------------------------------


def test_python_ast_decorators_async_dataclass_stubs_and_class_methods(tmp_path: Path) -> None:
    repo = tmp_path / "ast_hardening_repo"
    (repo / "utils").mkdir(parents=True)

    long_body_a = "\n".join(f"    buf_{i} = cfg.get('k', 0) + {i}" for i in range(1, 15))
    long_body_async = "\n".join(f"    chunk_{i} = len(endpoint) + {i}" for i in range(1, 15))
    long_method_body = "\n".join(f"        self._line_{i} = f'msg_{i}'" for i in range(1, 16))
    post_init_body = "\n".join(f"        self.derived_{i} = self.hidden_dim * {i}" for i in range(1, 12))

    source = (
        "from dataclasses import dataclass\n"
        "import torch\n\n"
        "def register_hook(**kwargs):\n"
        "    return lambda fn: fn\n\n"
        "def noop(): pass\n\n"
        "async def async_noop(x: int = 1) -> int: return x\n\n"
        "def abstract_interface(tensor):\n"
        '    """Docstring-only abstract hook; must remain valid Python."""\n\n'
        "@torch.no_grad()\n"
        "@register_hook(\n"
        "    name='vis_exporter',\n"
        "    stage='post_eval:step',\n"
        ")\n"
        "def export_attention_maps(\n"
        "    cfg: dict[str, int] = {'stride': 2},\n"
        ") -> int:\n"
        f"{long_body_a}\n"
        "    return buf_1\n\n"
        "async def upload_experiment_metrics(\n"
        "    endpoint: str,\n"
        "    timeout: float = 5.0,\n"
        ") -> int:\n"
        '    """Async telemetry uploader."""\n'
        f"{long_body_async}\n"
        "    return chunk_1\n\n"
        "@dataclass\n"
        "class TransformerHyperParams:\n"
        "    hidden_dim: int = 768\n"
        "    num_layers: int = 12\n"
        "    dropout: float = 0.1\n\n"
        "    def __post_init__(self) -> None:\n"
        f"{post_init_body}\n\n"
        "class LoggerWrapper:\n"
        '    """Auxiliary logger class whose long methods should be folded."""\n\n'
        "    def flush_all_handlers(self) -> None:\n"
        f"{long_method_body}\n"
    )
    (repo / "utils" / "edge_cases.py").write_text(source, encoding="utf-8")

    res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    folded_code = res.code_and_config_files[0].content

    # Compiler-level invariant: folded Python MUST pass `ast.parse` with zero syntax/indentation errors!
    ast.parse(folded_code)

    # a) Multi-line decorators & default dict with `:` preserved; body folded cleanly
    assert "@torch.no_grad()" in folded_code
    assert "stage='post_eval:step'," in folded_code
    assert "buf_10" not in folded_code

    # b) `async def` signature + docstring preserved; body folded
    assert "async def upload_experiment_metrics(" in folded_code
    assert '"""Async telemetry uploader."""' in folded_code
    assert "chunk_10" not in folded_code

    # c) `@dataclass` fields & `__post_init__` 100% protected; `LoggerWrapper` long method folded
    assert "hidden_dim: int = 768" in folded_code
    assert "self.derived_10 = self.hidden_dim * 10" in folded_code
    assert "self._line_10" not in folded_code
    assert "        # ... [paperpack: folded " in folded_code

    # d) Single-line functions & docstring-only abstract stub preserved verbatim
    assert "def noop(): pass" in folded_code
    assert "async def async_noop(x: int = 1) -> int: return x" in folded_code
    assert '"""Docstring-only abstract hook; must remain valid Python."""' in folded_code


# ---------------------------------------------------------------------------
# 3. `.paperpackignore`, Top 5 panel, `--version`, `--copy` mock, `--profile full`
# ---------------------------------------------------------------------------


def test_cli_paperpackignore_top5_copy_version_and_full_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "ux_repo"
    (repo / "models").mkdir(parents=True)
    (repo / "utils").mkdir()
    (repo / "paper").mkdir()
    (repo / "runs").mkdir()

    (repo / ".gitignore").write_text("git_only_ignored.py\n", encoding="utf-8")
    (repo / ".paperpackignore").write_text(
        "# Exclude scratch notes from LLM context, but rescue git_only_ignored.py\n"
        "scratch_draft.md\n"
        "!git_only_ignored.py\n",
        encoding="utf-8",
    )

    (repo / "scratch_draft.md").write_text("Private brainstorm notes\n", encoding="utf-8")
    (repo / "git_only_ignored.py").write_text("RESCUED_BY_PAPERPACKIGNORE = True\n", encoding="utf-8")
    (repo / "models" / "core_net.py").write_text(
        'SECRET = "sk-proj-TestSecretKey1234567890abcdef"\n'
        "class CoreNet:\n"
        "    def forward(self, x):\n"
        "        return x\n",
        encoding="utf-8",
    )
    (repo / "utils" / "helper.py").write_text(
        "def long_helper():\n" + "\n".join(f"    v_{i} = {i}" for i in range(20)) + "\n",
        encoding="utf-8",
    )
    bib_text = "\n\n".join(f"@article{{k{i},\n  title={{Paper {i}}},\n  year={{2025}}\n}}" for i in range(1, 10))
    (repo / "paper" / "all.bib").write_text(bib_text + "\n", encoding="utf-8")
    (repo / "paper" / "ms.tex").write_text("Only cites~\\cite{k1}.\n", encoding="utf-8")
    (repo / "runs" / "curve.csv").write_text(
        "epoch,val_loss\n" + "\n".join(f"{e},{1.0 / e:.4f}" for e in range(1, 30)) + "\n",
        encoding="utf-8",
    )

    # 1. `-v` and `--version` + Markdown backtick-wrapped paths sanitization check
    md_paths_sample = "Paths: `D:\\lab_alpha\\exp1`、`D:\\\\lab_beta\\\\exp2`、`E:/lab_gamma/run3`"
    san_md, _ = Sanitizer(enabled=True).sanitize(md_paths_sample)
    assert san_md == "Paths: `[LOCAL_PATH]`、`[LOCAL_PATH]`、`[LOCAL_PATH]`"

    for flag in ("-v", "-V", "--version"):
        v_res = runner.invoke(app, [flag])
        assert v_res.exit_code == 0
        assert "paperpack 0.1.0" in v_res.output

    # 2. `.paperpackignore` precedence + `Top 5 Largest Packed Files` in `--dry-run`
    dry = runner.invoke(app, [str(repo), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "Top 5 Largest Packed Files" in dry.output
    assert "models/core_net.py" in dry.output

    pack_default = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    packed_paths = {pf.rel_path for pf in pack_default.code_and_config_files}
    assert "scratch_draft.md" not in packed_paths
    assert "git_only_ignored.py" in packed_paths

    # Explicit `--include` penetrates `.paperpackignore`
    pack_inc = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER, include_patterns=("scratch_draft.md",)))
    assert [pf.rel_path for pf in pack_inc.code_and_config_files] == ["scratch_draft.md"]

    # 3. `--profile full` keeps 100% unfolded boilerplate code & all 9 `.bib` entries while still condensing CSV & sanitizing
    full_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.FULL))
    full_docs = {d.rel_path: d.content for d in full_res.code_and_config_files}
    assert "v_15 = 15" in full_docs["utils/helper.py"]
    for i in range(1, 10):
        assert f"@article{{k{i}," in full_docs["paper/all.bib"]
    assert "[REDACTED_SECRET]" in full_docs["models/core_net.py"]
    assert "streaming condensed 29 data rows" in full_res.experiment_files[0].content

    # 4. `-c / --copy` mocked subprocess success AND graceful headless-server failure fallback
    recorded_cmds: list[list[str]] = []

    def _mock_clip_ok(cmd, **kwargs):  # type: ignore[no-untyped-def]
        recorded_cmds.append(list(cmd))
        assert kwargs.get("input")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _mock_clip_ok)
    out_ok = tmp_path / "copied_bundle.md"
    res_copy_ok = runner.invoke(app, [str(repo), "-o", str(out_ok), "--copy"])
    assert res_copy_ok.exit_code == 0, res_copy_ok.output
    assert out_ok.is_file()
    assert len(recorded_cmds) >= 1
    assert "Clipboard: copied" in res_copy_ok.output

    def _mock_clip_missing(cmd, **kwargs):  # type: ignore[no-untyped-def]
        raise FileNotFoundError("headless server without clipboard binary")

    monkeypatch.setattr(subprocess, "run", _mock_clip_missing)
    out_headless = tmp_path / "headless_bundle.md"
    res_copy_fail = runner.invoke(app, [str(repo), "-o", str(out_headless), "-c"])
    assert res_copy_fail.exit_code == 0, res_copy_fail.output
    assert out_headless.is_file()
    assert "Could not copy output to system clipboard" in res_copy_fail.output


# ---------------------------------------------------------------------------
# 4. Self-Dogfooding Acceptance on `paperpack` Repository (3 Profiles x 2 Formats)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_name", ["paper", "debug", "full"])
@pytest.mark.parametrize("fmt_name", ["md", "xml"])
def test_self_dogfooding_all_profiles_and_formats_zero_path_leak(
    tmp_path: Path,
    profile_name: str,
    fmt_name: str,
) -> None:
    out_file = tmp_path / f"paperpack_self_{profile_name}.{fmt_name}"
    cli_res = runner.invoke(
        app,
        [
            str(REPO_SELF_ROOT),
            "--profile",
            profile_name,
            "--format",
            fmt_name,
            "-o",
            str(out_file),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert out_file.is_file()
    assert "Top 5 Largest Packed Files" in cli_res.output

    rendered = out_file.read_text(encoding="utf-8")
    assert len(rendered) > 5_000

    # Zero host path leakage guarantee (`D:\A0-reserch` / `D:/A0-reserch` must be 100% absent!)
    lower_out = rendered.lower()
    host_fragment = "a0-" + "reserch"
    assert f"d:\\{host_fragment}" not in lower_out
    assert f"d:/{host_fragment}" not in lower_out
    assert host_fragment not in lower_out

    if fmt_name == "xml":
        root = ET.fromstring(rendered)
        assert root.tag == "paperpack"
        assert root.attrib["profile"] == profile_name
        assert [c.tag for c in root] == [
            "ai_context_guide",
            "repository_summary",
            "directory_tree",
            "artifact_manifest",
            "condensed_experiment_results",
            "code_and_config_files",
        ]
    else:
        headers = [
            "## 1. AI Context Guide",
            "## 2. Repository Summary & Token Report",
            "## 3. Directory Tree",
            "## 4. Artifact Manifest",
            "## 5. Condensed Experiment Results",
            "## 6. Code & Config Files",
        ]
        idxs = [rendered.index(h) for h in headers]
        assert idxs == sorted(idxs)
        # README.md contains 4-backtick fences, so outer fence must dynamically expand to >= 5 backticks!
        assert "`````markdown\n" in rendered


@pytest.mark.parametrize("width", [80, 220])
@pytest.mark.parametrize("status", ["copied", "unavailable", "skipped in --dry-run"])
def test_clipboard_status_has_its_own_line_with_long_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int, status: str
) -> None:
    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "main.py").write_text("value = 42\n", encoding="utf-8")
    output = tmp_path / ("results-" + "x" * 50) / "copied_bundle.md"
    copied: list[str] = []

    def fake_copy(content: str) -> tuple[bool, str]:
        copied.append(content)
        return status == "copied", "test backend"

    monkeypatch.setattr("paperpack.cli.copy_to_system_clipboard", fake_copy)
    args = [str(repo), "-o", str(output), "--copy"]
    dry = status.startswith("skipped")
    if dry:
        args.append("--dry-run")
    result = runner.invoke(app, args, env={"COLUMNS": str(width)})
    assert result.exit_code == 0, result.output
    if dry:
        assert not copied and not output.exists()
    else:
        assert copied == [output.read_text(encoding="utf-8")]
    lines = [line for line in result.output.splitlines() if "Clipboard:" in line]
    assert len(lines) == 1
    assert lines[0].lstrip(" │┃║").startswith(f"Clipboard: {status}")
    assert ("Could not copy output to system clipboard" in result.output) == (status == "unavailable")
