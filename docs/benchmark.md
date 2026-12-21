# Previously documented synthetic condensation examples

These are the project’s previously recorded synthetic examples and token counts, not an independent benchmark for all real repositories or a guarantee of anonymity.

[Back to README](../README.md)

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
