# PaperPack

**Bundle research context, not every byte of your experiment directory.**

[![CI](https://github.com/llwwx/paperpack/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/paperpack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-offline-0A7E8C)](pyproject.toml)

**English** · [简体中文](README_zh.md)

PaperPack turns ML code, experiments, notebooks, configs and manuscript files into a structured Markdown/XML bundle. It keeps informative metrics and core model code, condenses logs and strips embedded media, and redacts commonly sensitive patterns by default. Runs locally without model APIs or heavy scientific dependencies.

| Source | What survives |
|---|---|
| CSV / TSV / JSONL | Best epochs, first/last rows and NaN/Inf records |
| Python code | Model source and inline tensor comments; helper folding by profile |
| Notebooks / LaTeX | Concise output, text, tables and cited bibliography |
| Weights / dataset slices | Artifact names, aggregate counts and sizes, not binary content |

## Install and run

~~~bash
git clone https://github.com/llwwx/paperpack.git
cd paperpack
python -m pip install .
~~~
Create a tiny three-epoch experiment from the clone root:
~~~bash
python -c "from pathlib import Path; p=Path('demo'); p.mkdir(exist_ok=True); (p/'metrics.csv').write_text('epoch,val_loss\n1,0.4\n2,0.2\n3,0.3\n', encoding='utf-8')"
paperpack demo --profile paper --max-tokens 4000 -o context.md
~~~

Open `context.md` to inspect the actual extracted optimum:
~~~text
# Metric Extrema: val_loss: best=0.2 (MIN @ epoch=2)
~~~

[Larger synthetic example and previously documented token counts](docs/benchmark.md) · [Architecture](ARCHITECTURE.md)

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
| `--max-tokens <INT>` | `None` | Enforce deterministic profile-prioritized token budget (`>= 500`). |
| `--include <GLOB>` | `[]` | Repeatable POSIX glob filter (penetrates `.gitignore` & `.paperpackignore`). |
| `--exclude <GLOB>` | `[]` | Repeatable POSIX glob veto filter. |
| `--no-sanitize` | `False` | Disable automatic host path, compute mount, IP, and API secret redaction. |
| `--dry-run` | `False` | Print Rich category distribution & Top 5 heaviest packed files without writing to disk. |
| `-c, --copy` | `False` | Copy generated bundle to system clipboard after writing (graceful fallback on headless servers). |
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

Rule-based redaction is not guaranteed anonymization or secret removal; review the bundle before sharing. Token budgeting is estimated, and structural overhead may exceed a tiny budget. Use targeted `--include` for ignored experiments and inspect `--dry-run` first.

## Contributing

Share a redacted minimal directory, command and expected output. Install `python -m pip install ".[dev]"` and run `python -m pytest`.

[Report an issue](https://github.com/llwwx/paperpack/issues) · [MIT License](LICENSE)
