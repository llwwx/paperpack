"""Measure the installed bundle's complete text, including its own report."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from paperpack import cli
from paperpack.budget import BudgetExceeded
from paperpack.models import FileCategory, OutputFormat, PackConfig
from paperpack.token_counter import HeuristicTokenCounter


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(cli, "get_token_counter", lambda **kwargs: HeuristicTokenCounter())
    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "metrics.csv").write_bytes(b"epoch,val_loss\n1,0.4\n2,0.2\n3,0.3\n")
    return folder


@pytest.mark.parametrize("fmt", list(OutputFormat))
def test_replan_keeps_best_epoch_and_counts_complete_bundle(repo: Path, fmt: OutputFormat) -> None:
    (repo / "notes.md").write_bytes(("Error analysis 实验记录 ]]>\n" * 1000).encode())
    (repo / "model.pt").write_bytes(b"\x00" * 64)
    config = PackConfig(repo, output_format=fmt, max_tokens=1600, strict_budget=True)
    result = cli.execute_pack(config)
    text = result.rendered_output
    report = result.token_report
    assert "best=0.2 (MIN @ epoch=2)" in text
    assert report.files_truncated_by_budget == 1
    assert text.count("truncated to satisfy") == 1
    assert report.binary_bytes_skipped == 64
    assert report.packed_tokens == HeuristicTokenCounter().count(text) <= 1600
    assert sum(report.category_packed_tokens.values()) == report.content_packed_tokens
    assert report.raw_tokens == cli.execute_pack(PackConfig(repo)).token_report.raw_tokens
    if fmt == OutputFormat.XML:
        summary = ET.fromstring(text).find("repository_summary")
        assert summary is not None and summary.get("packed_tokens") == str(report.packed_tokens)
    else:
        assert f"**Final Document Tokens**: `{report.packed_tokens:,}`" in text
    assert cli.execute_pack(config).rendered_output == text


def test_omission_keeps_original_raw_statistics_and_priority(repo: Path) -> None:
    (repo / "notes.md").write_bytes(b"study error\n" * 1000)
    result = cli.execute_pack(PackConfig(repo, strict_budget=True, max_tokens=800))
    assert result.omitted_by_budget == ["notes.md"]
    assert "best=0.2 (MIN @ epoch=2)" in result.rendered_output
    assert result.token_report.category_packed_tokens[FileCategory.CONFIG_AND_PAPER.value] == 0
    assert result.token_report.raw_tokens > 1000


@pytest.mark.parametrize("preview", [False, True])
def test_failure_leaves_existing_bundle_and_clipboard_untouched(
    repo: Path, preview: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = repo / "review.md"
    out.write_bytes(b"existing review")
    monkeypatch.setattr(cli, "copy_to_system_clipboard", lambda _: pytest.fail("clipboard accessed"))
    args = [str(repo), "-o", str(out), "--copy", "--strict-budget", "--max-tokens", "500"]
    failed = CliRunner().invoke(cli.app, [*args, "--dry-run"] if preview else args)
    assert failed.exit_code == 1, failed.output
    assert "offline-heuristic" in failed.output and "--exclude" in failed.output
    assert "limit: 500" in failed.output
    assert out.read_bytes() == b"existing review"
    assert sorted(p.name for p in repo.iterdir()) == ["metrics.csv", "review.md"]


def test_soft_budget_reports_overrun_and_strict_mode_rejects_without_writing(repo: Path) -> None:
    out = repo.parent / "not-created" / "context.md"
    args = [str(repo), "-o", str(out), "--max-tokens", "500"]
    preview = CliRunner().invoke(cli.app, [*args, "--dry-run"])
    assert preview.exit_code == 0 and "over" in preview.output
    with pytest.raises(BudgetExceeded) as info:
        cli.execute_pack(PackConfig(repo, strict_budget=True, max_tokens=500))
    assert info.value.measured > info.value.limit == 500
    assert CliRunner().invoke(cli.app, [*args, "--strict-budget"]).exit_code == 1
    assert not out.parent.exists()


def test_metadata_only_document_still_has_a_cost(repo: Path) -> None:
    for idx in range(60):
        (repo / f"checkpoint-{idx:02d}.pt").write_bytes(b"\x00")
    with pytest.raises(BudgetExceeded):
        cli.execute_pack(PackConfig(repo, strict_budget=True, max_tokens=800))


def test_strict_budget_requires_limit_before_scan(repo: Path) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        cli.execute_pack(PackConfig(repo / "absent", strict_budget=True))
    invalid = CliRunner().invoke(cli.app, [str(repo), "--strict-budget"])
    assert invalid.exit_code == 2 and "--max-tokens" in invalid.output


def test_exact_cap_is_accepted_and_preview_matches_disk(repo: Path) -> None:
    out = repo / "context.md"
    out.write_bytes(b"old context\n" * 500)
    config = PackConfig(repo, output_path=out, strict_budget=True, max_tokens=800)
    exact = cli.execute_pack(config).token_report.packed_tokens
    args = [str(repo), "--strict-budget", "--max-tokens", str(exact), "-o", str(out)]
    preview = CliRunner().invoke(cli.app, [*args, "--dry-run"])
    assert preview.exit_code == 0 and "0 left" in preview.output
    assert out.read_bytes().startswith(b"old context")
    written = CliRunner().invoke(cli.app, args)
    assert written.exit_code == 0 and "0 left" in written.output
    assert HeuristicTokenCounter().count(out.read_bytes().decode()) == exact
    assert "old context" not in out.read_text("utf-8")
