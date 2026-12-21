# PaperPack

[![CI](https://github.com/llwwx/paperpack/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/paperpack/actions/workflows/ci.yml)

**English** | [简体中文](./README_zh.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![Offline First](https://img.shields.io/badge/runtime-100%25%20offline%20%7C%20zero%20heavy%20deps-0A7E8C)](./ARCHITECTURE.md)

> **The LLM context bundler built specifically for Machine Learning & Scientific Research repositories.**

Generic repository bundlers treat an ML experiment folder like a web app—either dumping 50 MB of `metrics.csv`, `tqdm` progress bars, Base64 `.ipynb` plots, and 500 uncited `.bib` abstracts straight into your prompt, or forcing you to ignore the very experiment results you want the LLM to analyze.

**PaperPack** turns messy research repositories into high-signal, double-blind-safe Markdown or XML context bundles in sub-second time using **only Python's standard library + `typer`, `rich`, and `pyyaml`** (no Pandas, no NumPy, no Tree-sitter, zero outbound network calls).

---

## Why PaperPack?

| Capability | `paperpack` | `repomix` / `gitingest` |
| :--- | :--- | :--- |
| **Multi-MB CSV / TSV / JSONL Training Logs** | **$O(1)$ streaming condenser**: keeps header + first/last 3 rows + auto-inferred `[BEST]` epoch rows (`val_loss` MIN, `val_oa`/`psnr` MAX, `dice_loss` veto MIN) + `[ANOMALY ALERT]` for `NaN`/`Inf` | Dumps raw file until token explosion or blindly truncates tail epochs |
| **Dirty Lab Table Formats** | Handles UTF-8 BOM, `numpy.savetxt` `# col1 col2` headers, headerless numeric matrices, scientific notation (`1.25e-04`), and sparse validation steps | Treated as plain text |
| **Python AST Model vs. Boilerplate Folding** | **Raw line-slicing AST** (zero `ast.unparse()`): preserves `# x: [B, C, H, W] -> [B, N, D]` inline tensor comments & **`argparse` `add_argument` hyperparameters** while folding logging/plotting helpers | Full dump or comment-destroying AST pretty-printing |
| **`.log` / Slurm `.out` Training Outputs** | Strips `tqdm` / `\r` progress-bar spam; extracts evaluation summaries (`paper`) or full `CUDA out of memory` Python Tracebacks (`debug`) | Floods context window with thousands of `100%\|████\|` lines |
| **Jupyter Notebooks (`.ipynb`)** | Strips 100 KB+ Base64 `image/png` & HTML blobs while preserving ordered Markdown, Code, and concise stdout/tracebacks | Dumps raw Base64 JSON strings |
| **`.tex` + `.bib` Cross-File Linkage** | Pre-scans `.tex` `\cite*{...}` keys; keeps **only cited BibTeX entries** with `abstract`/`file` stripped, and preserves LaTeX `table`/`tabular` & equations intact | Dumps entire Zotero `.bib` export with hundreds of uncited abstracts |
| **Binary Checkpoints & Dataset Slices** | Stat-only **Artifact Manifest**: prioritizes `.pt`/`.safetensors`/`.onnx` weights (flagging `0 B` corrupt files) and auto-aggregates `>15` slices (`data/patches/*.npy (1,200 files, 4.80 GB)`) | Ignored silently or spams thousands of filenames |
| **Double-Blind & Cluster Privacy Sanitizer** | Enabled by default: scrubs API tokens (`sk-`, `hf_`, `ghp_`, `AKIA`), `[PROJECT_ROOT]`, `[COMPUTE_MOUNT]` (`/root/autodl-tmp`, `/scratch`), `[USER_HOME]`, and network IPs without touching `127.0.0.1` or `torch==2.4.1.0` | Secret detection only; leaks local usernames, university HPC mounts, and Windows paths |
| **Air-Gapped HPC Readiness** | **100% offline** heuristic token estimator (optional local-cache-verified `tiktoken` adapter, zero HTTP requests) | Often requires Node.js runtime or online tokenizer downloads |

---

## Before vs. After: Real Scientific Condensation

### 1. 45,000-Row Sparse Training CSV + Hybrid `train.py`

**Before (`runs/long_train_metrics.csv` — 2.16 MB, ~490,000 raw tokens + 92-line `train.py`):**
- 45,000 epochs with sparse validation every 10 epochs, a mid-run `NaN`/`Inf` spike at epoch 15,000, and tied best `val_loss=0.0812` / `val_oa=98.42%` at epochs 42,500 and 43,100.
- `train.py` mixes a custom `SpectralAttention(nn.Module)` (with `# x: [B, C, H, W]` comments), `get_args()` CLI hyperparameters, and 50+ lines of `setup_logger()` / `plot_curves()` boilerplate.

**After (`paperpack . --profile paper` — ~650 tokens total):**

````markdown
### `runs/long_train_metrics.csv` [`CONDENSED` | 2.06 MB | 248 tokens]
```csv
# [paperpack: streaming condensed 45,000 data rows (2.06 MB)]
# Metric Extrema: val_loss: best=0.0812 (MIN @ epoch=42500, 2x tied (earliest kept)) | val_oa: best=98.42% (MAX @ epoch=42500, 2x tied (earliest kept)) | val_psnr: best=36.85 (MAX @ epoch=42500) | dice_loss: best=0.1140 (MIN @ epoch=42500)
# Unclassified Numeric Columns: alpha (UNKNOWN): [min=0.1000, max=0.9000, last=0.9000]
epoch,lr,train_loss,dice_loss,val_loss,val_oa,val_psnr,alpha,gpu_mem
1,9.999000e-04,0.9500,0.8000,,,,0.1000,11420
2,9.998000e-04,0.9500,0.8000,,,,0.1000,11420
3,9.997000e-04,0.9500,0.8000,,,,0.1001,11420
# ... (42,496 intermediate row(s) omitted) ...
42500,1.422481e-05,0.4778,0.1140,0.0812,98.42%,36.85,0.8556,11420  # [BEST: val_loss=0.0812, val_oa=98.42%, val_psnr=36.85, dice_loss=0.1140]
# ... (2,497 intermediate row(s) omitted) ...
44998,1.110924e-05,0.4500,0.4000,,,,0.9000,11420
44999,1.110813e-05,0.4500,0.4000,,,,0.9000,11420
45000,1.110702e-05,0.4500,0.4000,0.3000,94.00%,34.00,0.9000,11420

[ANOMALY ALERT] Detected 1 anomalous row(s) containing NaN/Inf values:
  - First occurrence : DataRow 15000 (epoch=15000) -> train_loss=NaN, dice_loss=Inf
  - Last occurrence  : DataRow 15000 (epoch=15000) -> train_loss=NaN, dice_loss=Inf
  - Affected columns : train_loss (1 rows), dice_loss (1 rows)
```
````

````python
def get_args() -> argparse.Namespace:
    """Build CLI parser containing sole hyperparameter definitions."""
    parser = argparse.ArgumentParser(description='Spectral ViT')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lambda_kl', type=float, default=0.05, help='KL balance')  # <-- Preserved!
    return parser.parse_args()

def setup_logger(save_dir: str) -> logging.Logger:
    """Configure rank-0 file and console logging."""
    # ... [paperpack: folded 26 lines (L24-L49)] ...

class SpectralAttention(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, N, D] exact inline dimension comment!
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * (c ** -0.5)  # [B, N, N]
        return attn @ v
````

### 2. Measured Token Reduction Benchmark

Measured on a full synthetic hyperspectral vision research repository (`SpectralViT` model, `train.py`, plotting utils, `exp.yaml`, 2,500-key `vocab.json`, `.ipynb` with 90 KB Base64 PNG, 40-entry `refs.bib` + `main.tex` citing 2 papers, 8,000-epoch `metrics.csv`, 1,500-line `tqdm` `train.log` with OOM traceback, `.pt` checkpoint + 20 `.npy` slices):

| Category | Raw Uncompressed | `--profile paper` | `--profile debug` | Behavior Highlight |
| :--- | ---: | ---: | ---: | :--- |
| `CORE_CODE` | 139 tokens | **139 tokens** | **139 tokens** | 100% preserved with inline tensor shape comments |
| `BOILERPLATE_CODE` | 1,324 tokens | **172 tokens** (-87.0%) | **1,324 tokens** (0% fold) | `paper` folds logger/plotter & protects `argparse`; `debug` keeps full code |
| `CONFIG_AND_PAPER` | 53,978 tokens | **449 tokens** (-99.2%) | **432 tokens** (-99.2%) | Strips `.ipynb` PNGs & folds `vocab.json`; `paper` keeps 2 cited `.bib` entries |
| `EXPERIMENT_LOG` | 160,336 tokens | **381 tokens** (-99.8%) | **495 tokens** (-99.7%) | Condenses 8,000-epoch CSV & `tqdm`; `debug` extracts full OOM `Traceback` |
| **Content Total** | **215,777 tokens** | **1,141 tokens (-99.47%)** | **2,390 tokens (-98.89%)** | ~90x–189x signal-to-noise boost |
| **Full 6-Section Doc** | **215,777 tokens** | **2,504 tokens (-98.84%)** | **3,750 tokens (-98.26%)** | Includes AI Context Guide, Tree & Artifact Manifest |

---

## Quick Start

### Installation

```bash
# Install locally in editable or standard mode (Python >= 3.10)
pip install .

# Or run ephemerally with uv (once published / from local path)
uvx --from . paperpack --version
```

### Core Workflows

```bash
# 1. Paper Writing Mode (default): core models + configs + best metrics + LaTeX tables + cited BibTeX
paperpack . -o context_paper.md

# 2. One-step pack & copy directly to system clipboard (clip / pbcopy / wl-copy / xclip)
paperpack . --profile paper --copy

# 3. Debug Mode: full unfolded code + env files + full Python Tracebacks / NaN pre-crash rows
paperpack ./failed_exp --profile debug --format xml -o debug_bundle.xml

# 4. Full Archival Mode: 100% source & BibTeX entries kept, oversized logs & binaries still safely condensed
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

Every Markdown or XML bundle adheres to a deterministic 6-section layout so LLMs can navigate repository topology, hardware checkpoints, metrics, and core implementations with zero hallucination:

1. **AI Context Guide** — Declares active profile, sanitization status, and reading legend for folded/condensed markers.
2. **Repository Summary & Token Report** — Raw vs. packed token ratios, category table, budget status, and sanitization audit counts.
3. **Directory Tree** — Annotated ASCII tree (`[CORE]`, `[BOILERPLATE]`, `[LOG]`, `[WEIGHT]`, `[AGGREGATED]`).
4. **Artifact Manifest** — Priority model checkpoints (`.pt`, `.safetensors`, `.onnx`) + aggregated dataset slice summaries (`>15` files).
5. **Condensed Experiment Results** — Streaming optimal epoch extracts, metric extrema, `[ANOMALY ALERT]` blocks, and cleaned logs.
6. **Code & Config Files** — Ordered with `CORE_CODE` first and folded `BOILERPLATE_CODE` last.

For full internal design specifications, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## License

Released under the [MIT License](./LICENSE).
