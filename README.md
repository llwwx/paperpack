<div align="center">

<img src="assets/banner.svg" width="100%" alt="paperpack · Validation loss reaches its minimum at epoch two before rising again">

**Bundle research code, configs and metric summaries for review while checking the token cost of the complete Markdown or XML report.**

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/paperpack/actions/workflows/ci.yml) · [License](LICENSE)

[Why paperpack?](#why-paperpack) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

</div>

The last epoch is rarely the only row worth sharing. Pack a loss curve into a short summary, then inspect the remaining context before attaching the report to a prompt.

## Quick start

**One minute with Python 3.10+** · Find the best validation epoch and keep the whole report within a 4,000-token estimate. The bundled [CSV](examples/demo/metrics.csv) records losses of `0.4`, `0.2` and `0.3`.

```bash
git clone https://github.com/llwwx/paperpack.git
cd paperpack
python -m pip install .
paperpack examples/demo --max-tokens 4000 --strict-budget -o context.md
```

Open `context.md` and look for this line.

```text
# Metric Extrema: val_loss: best=0.2 (MIN @ epoch=2)
```

With the offline heuristic this bundle costs **737 tokens**, including the directory tree and report. Strict mode exits `1` before writing or copying if it cannot fit. Counters vary by model. Leave room for your prompt and review redactions before sharing.

## Why paperpack?

A training CSV can exceed the entire prompt budget. Copying only its tail hides the best epoch. Notebook outputs and binary checkpoints also compete with the files a reviewer needs. Inspect the chosen files, summaries and omissions together.

<img src="assets/concept.svg" width="100%" alt="Validation loss reaches its minimum at epoch two before rising again">

This tiny file illustrates how **selection** works. Its summary retains the best validation loss, while the full budget also covers the tree and the report headings.

[Larger synthetic example and previously documented token counts](docs/benchmark.md) · [Architecture](ARCHITECTURE.md)

<img src="assets/demo.svg" width="100%" alt="The 4,000-token run writes context.md and the 500-token preview exits 1">

The terminal excerpt uses a CSV with LF line endings and the offline heuristic, with no optional tokenizer installed. Token counts vary with the counter and input. For this tiny file the report headings cost more tokens than the CSV.

## Reading the result

The paper profile places the CSV in `EXPERIMENT_LOG`. Its summary costs 34 tokens. The terminal shows the remaining 3,263 tokens after counting the entire document.

### Preview a small budget

```bash
paperpack examples/demo --dry-run --max-tokens 500 --strict-budget
```

The offline heuristic reports `Smallest document tried: 703 tokens, limit: 500.` and exits `1`. Use a larger budget or narrow the scan with `--exclude`. Without `--strict-budget`, `--max-tokens` is a planning target and an overrun still exits `0`.

Strict mode retries from the original sanitized files in profile order. It counts each rendered candidate, including XML escaping, file headings, the tree and artifact manifest. A tight limit can leave only metadata. Check the omitted and truncated counts even on success. The bounded search does not guarantee the largest possible excerpt. Python callers can catch `paperpack.budget.BudgetExceeded` and read `measured`, `limit` and `backend`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from paperpack.cli import execute_pack
from paperpack.models import PackConfig

with TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "metrics.csv").write_bytes(b"epoch,val_loss\n1,0.4\n2,0.2\n3,0.3\n")
    report = execute_pack(PackConfig(repo_path=root, max_tokens=4000, strict_budget=True))
    assert report.token_report.packed_tokens <= 4000
    assert "best=0.2 (MIN @ epoch=2)" in report.rendered_output
```

After installing the package, this command can gate a CI job.

```bash
python -m pytest tests/test_metric_context.py tests/test_document_budget.py
```

## Input, output and exit codes

| Item | Contract |
| --- | --- |
| `repo_path` | Supply an existing directory. Keep the output outside it for repeat runs. |
| `--max-tokens` | Use an integer budget of at least 500. Review truncation in the output. |
| `--strict-budget` | Requires `--max-tokens`. Applies to previews and writes with the selected offline counter. |
| `--dry-run` / `-o` | Preview before writing. Review for sensitive content even when sanitizing. |

`0` packed or previewed · `1` strict budget exceeded · `2` invalid arguments or input path · `3` processing or writing error.

Example configuration values, represented as JSON. The default output is Markdown.

```json
{"profile": "paper", "max_tokens": 4000, "strict_budget": true, "dry_run": false}
```

## Workflows

```bash
# 1. Paper Writing Mode (default): core models + configs + best metrics + LaTeX tables + cited BibTeX
paperpack . -o context_paper.md

# 2. One-step pack & copy directly to system clipboard (clip / pbcopy / wl-copy / xclip)
paperpack . --profile paper --copy

# 3. Debug Mode: full unfolded code + env files + full Python Tracebacks / NaN pre-crash rows
paperpack ./failed_exp --profile debug --format xml -o debug_bundle.xml

# 4. Full Archival Mode: Keep full code and bibliography where supported, oversized logs & binaries still safely condensed
paperpack . --profile full -o archive.md

# 5. Budget Inspection (Dry-Run): preview token breakdown & Top 5 largest packed files (0 bytes written)
paperpack . --dry-run --max-tokens 32000

# 6. Penetrate .gitignore for ignored experiment folders using --include
paperpack . --include "models/**" --include "configs/**" --include "runs/ablation/*.csv"
```

### Custom Ignore Rules (`.paperpackignore`)

Drop a `.paperpackignore` file in your repository root using standard `.gitignore` syntax to exclude legacy drafts or scratch scripts without polluting Git tracking. Precedence order:

```text
Built-in HARD_IGNORE (.git, .venv, __pycache__) > --exclude > --include > .paperpackignore > .gitignore
```

---

## CLI Reference

| Option / Argument | Default | Description |
| :--- | :--- | :--- |
| `[REPO_PATH]` | `.` | Target ML or scientific research repository root directory. |
| `-o, --output <PATH>` | `./paperpack_<profile>.<format>` | Output bundle path (written atomically; automatically excluded from self-scanning). |
| `-p, --profile <MODE>` | `paper` | Scenario strategy: `paper`, `debug`, or `full`. |
| `-f, --format <FMT>` | `md` | Output format: `md` (dynamic collision-safe code fences) or `xml` (XML 1.0 CDATA-validated). |
| `--max-tokens <INT>` | `None` | Set a profile-prioritized token target (`>= 500`). |
| `--strict-budget` | `False` | Count the final Markdown or XML bundle and reject overruns before output. |
| `--include <GLOB>` | `[]` | Repeatable POSIX glob filter (penetrates `.gitignore` & `.paperpackignore`). |
| `--exclude <GLOB>` | `[]` | Repeatable POSIX glob veto filter. |
| `--no-sanitize` | `False` | Disable automatic host path, compute mount, IP, and API secret redaction. |
| `--dry-run` | `False` | Print Rich category distribution & Top 5 heaviest packed files without writing to disk. |
| `-c, --copy` | `False` | Copy after writing. A separate line reports whether copying succeeded, failed or was skipped in dry-run mode. The saved bundle remains available if the clipboard is unavailable. |
| `-v, -V, --version` | `False` | Print `paperpack 0.1.0` and exit. |

---

## Fixed 6-Section Output Protocol

Every Markdown or XML bundle adheres to a deterministic 6-section layout so LLMs can navigate repository topology, hardware checkpoints, metrics, and core implementations with a predictable structure:

1. **AI Context Guide** — Declares active profile, sanitization status, and reading legend for folded/condensed markers.
2. **Repository Summary & Token Report** — Raw vs. packed token ratios, category table, budget status, and sanitization audit counts.
3. **Directory Tree** — Annotated ASCII tree (`[CORE]`, `[BOILERPLATE]`, `[LOG]`, `[WEIGHT]`, `[AGGREGATED]`).
4. **Artifact Manifest** — Priority model checkpoints (`.pt`, `.safetensors`, `.onnx`) + aggregated dataset slice summaries (`>15` files).
5. **Condensed Experiment Results** — Streaming optimal epoch extracts, metric extrema, `[ANOMALY ALERT]` blocks, and cleaned logs.
6. **Code & Config Files** — Ordered with `CORE_CODE` first and folded `BOILERPLATE_CODE` last.

For full internal design specifications, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Scope & troubleshooting

Rule-based redaction can miss secrets. Review the bundle before sharing. Token estimates cover the bundle alone. Structural overhead may exceed a tiny budget. Use targeted `--include` for ignored experiments and inspect `--dry-run` first.

## Contributing

Share a redacted minimal directory, command and expected output. Install `python -m pip install ".[dev]"` and run `python -m pytest`.

[Report an issue](https://github.com/llwwx/paperpack/issues) · [MIT License](LICENSE)

## Release checks

<img src="assets/badges.svg" height="22" alt="paperpack 0.1.0 · Python · Typer + Rich + PyYAML · Ruff">

Run from a fresh checkout in an isolated environment. See the [workflow](.github/workflows/ci.yml) for the full platform matrix.

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## License

[MIT](LICENSE)
