# 既有合成数据压缩示例

以下为既有项目文档记录的合成数据例子和 Token 统计，不是所有真实科研仓库的独立基准或匿名保证。

[返回说明](../README_zh.md)

## Before vs. After：直观浓缩效果展示

### 1. 45,000 行稀疏验证 CSV + 混合训练脚本提纯

**处理前（`runs/long_train_metrics.csv` — 2.16 MB，约 490,000 原始 Token + 92 行混合 `train.py`）：**
- 包含 45,000 个训练轮次（每 10 轮评估一次 `val_loss`/`val_oa`/`val_psnr`）、第 15,000 轮出现 `NaN`/`Inf` 梯度爆炸、第 42,500 与 43,100 轮取得并列最优 `val_loss=0.0812` / `val_oa=98.42%`。
- `train.py` 内混杂了带 `# x: [B, C, H, W]` 注释的 `SpectralAttention(nn.Module)`、定义核心超参数的 `get_args()` 以及 50 余行 `setup_logger()` / `plot_curves()` 样板代码。

**经过 `paperpack . --profile paper` 浓缩后（合计仅约 650 Token）：**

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
    parser.add_argument('--lambda_kl', type=float, default=0.05, help='KL balance')  # <-- 超参数完整保留！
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

### 2. 综合模拟科研仓库 Token 压缩实测数据

在包含核心模型、混合 `train.py`、绘图工具、带注释 `exp.yaml`、2,500 键 `vocab.json`、含 90 KB Base64 图像的 `demo.ipynb`、40 篇带长摘要 `refs.bib` + `main.tex`（实际引用 2 篇）、8,000 轮 `metrics.csv`、含 1,500 行 `tqdm` 与 OOM 报错的 `train.log` 以及 `.pt` 权重 + 20 个 `.npy` 切片的综合仓库上实测：

| 统计分类 | 原始未压缩 (Raw) | `--profile paper` | `--profile debug` | 策略行为差异 |
| :--- | ---: | ---: | ---: | :--- |
| `CORE_CODE` | 139 tokens | **139 tokens** | **139 tokens** | 核心架构与张量维度行内注释均 100% 原样保留 |
| `BOILERPLATE_CODE` | 1,324 tokens | **172 tokens** (-87.0%) | **1,324 tokens** (0% 折叠) | `paper` 折叠辅助函数并保护 `argparse`；`debug` 保留完整源码便于对行号 |
| `CONFIG_AND_PAPER` | 53,978 tokens | **449 tokens** (-99.2%) | **432 tokens** (-99.2%) | 剥离 `.ipynb` 图片并折叠 `vocab.json`；`paper` 精准保留被引的 2 篇 `.bib` |
| `EXPERIMENT_LOG` | 160,336 tokens | **381 tokens** (-99.8%) | **495 tokens** (-99.7%) | 浓缩 8,000 轮 CSV 与 `tqdm`；`debug` 完整提取 Python OOM `Traceback` |
| **正文内容合计** | **215,777 tokens** | **1,141 tokens (-99.47%)** | **2,390 tokens (-98.89%)** | 上下文信噪比提升约 90–189 倍 |
| **最终 6 段式完整包** | **215,777 tokens** | **2,504 tokens (-98.84%)** | **3,750 tokens (-98.26%)** | 含 AI 导读头、统计表、目录树与二进制产物清单 |

---
