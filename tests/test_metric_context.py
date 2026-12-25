"""Run the README example against the scanner, formatter and CLI together."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from paperpack.cli import app, execute_pack
from paperpack.models import PackConfig


@pytest.fixture()
def metrics(tmp_path: Path) -> Path:
    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "metrics.csv").write_bytes(b"epoch,val_loss\n1,0.4\n2,0.2\n3,0.3\n")
    return folder


def test_minimum_precedes_last_epoch_and_survives_packing(metrics: Path) -> None:
    config = PackConfig(repo_path=metrics, max_tokens=4000)
    result = execute_pack(config)
    assert len(result.experiment_files) == 1
    assert "# Metric Extrema: val_loss: best=0.2 (MIN @ epoch=2)" in result.rendered_output
    assert execute_pack(config).rendered_output == result.rendered_output
    target = metrics.parent / "context.md"
    cli = CliRunner().invoke(app, [str(metrics), "--profile", "paper", "--max-tokens", "4000", "-o", str(target)])
    assert cli.exit_code == 0, cli.output
    assert target.read_text(encoding="utf-8").strip() == result.rendered_output.strip()


@pytest.mark.parametrize(("budget", "code"), [("0", 2), ("499", 2), ("500", 0), ("4000", 0)])
def test_budget_boundaries_do_not_overwrite_on_preview(metrics: Path, budget: str, code: int) -> None:
    output = metrics.parent / "report.md"
    output.write_bytes(b"existing report")
    report = CliRunner().invoke(app, [str(metrics), "--dry-run", "--max-tokens", budget, "-o", str(output)])
    assert report.exit_code == code, report.output
    assert output.read_bytes() == b"existing report"
