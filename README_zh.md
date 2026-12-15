# PaperPack

[English](./README.md) | **简体中文**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![Offline First](https://img.shields.io/badge/runtime-100%25%20%E7%BA%AF%E7%A6%BB%E7%BA%BF%20%7C%20%E9%9B%B6%E9%87%8D%E5%9E%8B%E4%BE%9D%E8%B5%96-0A7E8C)](./ARCHITECTURE.md)

> **专为机器学习与科研实验代码仓库打造的离线、双盲审稿安全型 LLM 上下文打包器。**

通用代码打包工具往往将科研实验目录当成普通 Web 项目处理：要么把几十兆的 `metrics.csv`、数千行 `tqdm` 进度条、`.ipynb` 里的 Base64 图片以及几百条未被引用的 Zotero `.bib` 文献摘要原样塞爆上下文窗口；要么迫使你把真正需要大模型分析的实验日志全部忽略。

**PaperPack** 仅依赖 Python 标准库与极简的 `typer`、`rich`、`pyyaml`（不引入 Pandas、NumPy 或 Tree-sitter，**全程零网络请求**），在亚秒级时间内将庞杂的科研仓库提纯为高信噪比、符合双盲匿名规范的单一 Markdown 或 XML 上下文包。

---

## Why PaperPack?（与 `repomix` / `gitingest` 核心特性对比）

| 科研痛点场景 | `paperpack` | `repomix` / `gitingest` |
| :--- | :--- | :--- |
| **百万行 CSV / TSV / JSONL 训练日志** | **$O(1)$ 固定内存单遍流式寻优**：保留表头 + 首尾各 3 行 + 自动推断方向的 `[BEST]` 最优轮次（如 `val_loss` 取最小、`val_oa`/`psnr` 取最大、`dice_loss` 一票否决取最小）+ `NaN`/`Inf` 发散告警 | 原样拼接导致 Token 爆炸，或粗暴截断丢失后半程最优 Epoch |
| **实验室边缘脏数据容错** | 原生免疫 UTF-8 BOM 头、自动识别 `numpy.savetxt` `# col1 col2` 井号表头、保护无表头纯浮点数矩阵、支持科学计数法（`1.25e-04`）与稀疏验证步 | 当作普通纯文本原样倾倒 |
| **Python AST 核心模型保留与样板折叠** | **原生源码行切片（严禁 `ast.unparse()`）**：一字不差保留 `# x: [B, C, H, W] -> [B, N, D]` 张量维度注释与 **`argparse` `add_argument` 超参数默认值**，精准折叠日志/绘图辅助函数并做 `ast.parse` 语法自检 | 全量倾倒源码，或因 AST 反解析彻底抹杀行内维度注释 |
| **`.log` / Slurm `.out` 终端输出** | 自动滤除 `tqdm` 与 `\r` 进度条刷屏；`paper` 模式提取最优评估汇总行，`debug` 模式完整提取 `CUDA out of memory` 等 Python `Traceback` 堆栈 | 数千行 `100%\|████\|` 进度条淹没真实报错与指标 |
| **Jupyter Notebook (`.ipynb`)** | 彻底剥离 100 KB+ 的 Base64 `image/png` 与 HTML 富媒体块，按序保留 Markdown、代码与精简输出/异常摘要 | 直接打包巨型 Base64 JSON 字符串 |
| **跨 `.tex` 引用感知的 `.bib` 瘦身** | 预先扫描仓库内 `.tex` 的 `\cite*{...}` 引用键；`paper` 模式**仅保留被实际引用的文献**并剥离 `abstract`/`file` 冗余字段，同时 100% 保留 LaTeX 实验结果表格与公式 | 将整份 `.bib` 中数百篇未引用文献的长摘要全部打包 |
| **二进制权重与海量切片清单** | 零字节读取生成 **Artifact Manifest**：高优独立列出 `.pt`/`.safetensors`/`.onnx` 模型权重（标注 `0 B` 损坏空文件），同目录超 15 个 `.npy`/`.png` 切片自动聚合为单行摘要 | 完全静默丢失产物信息，或逐行刷屏数千个切片文件名 |
| **双盲审稿级路径与密钥脱敏** | 默认开启：精准脱敏 API 密钥（`sk-`/`hf_`/`ghp_`/`AKIA`）、`[PROJECT_ROOT]`、算力云/超算挂载目录（`/root/autodl-tmp`、`/scratch`）、用户名及公私网 IP，且对 `127.0.0.1`、`torch==2.4.1.0`、论文节号 `3.2.1.4` **零误伤** | 仅做基础密钥扫描，极易泄露作者本机用户名、课题组目录与算力节点路径 |
| **无外网算力集群适配** | **100% 纯离线**启发式 Token 估算器（可选本地缓存校验后的 `tiktoken`，绝不发起 HTTP 下载） | 常依赖 Node.js 运行时或首次运行联网下载词表 |

---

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

## 快速上手（Quick Start）

### 安装

```bash
# 本地安装（要求 Python >= 3.10）
pip install .

# 或使用 uv 免安装直接运行（发布后可直接 `uvx paperpack`）
uvx --from . paperpack --version
```

### 高频科研工作流

```bash
# 1. 论文写作模式（默认）：保留模型核心 + 配置 + 浓缩最优实验表 + LaTeX 表格 + 被引用的 BibTeX
paperpack . -o context_paper.md

# 2. 打包完成后一键写入系统剪贴板（零依赖调用 clip / pbcopy / wl-copy / xclip），直接粘贴给大模型
paperpack . --profile paper --copy

# 3. 报错排查模式：100% 保留完整源码 + 环境依赖 + 完整提取日志中的 Python Traceback 与 NaN 崩溃上下文
paperpack ./failed_exp --profile debug --format xml -o debug_bundle.xml

# 4. 全量归档模式：源码与 BibTeX 条目全部保留，超大日志依然流式浓缩、二进制仅输出清单、默认脱敏
paperpack . --profile full -o archive.md

# 5. 预算探测模式（Dry-Run）：零文件落盘，打印各分类体积分布与 Top 5 最占 Token 文件排行
paperpack . --dry-run --max-tokens 32000

# 6. 使用 --include 穿透 .gitignore 打包被 Git 忽略的实验输出目录
paperpack . --include "models/**" --include "configs/**" --include "runs/ablation/*.csv"
```

### `.paperpackignore` 自定义过滤

在仓库根目录放置 `.paperpackignore`（语法与 `.gitignore` 完全一致），即可在不改动 Git 追踪规则的前提下排除废弃草稿或临时实验目录。完整过滤优先级：

```text
内置 HARD_IGNORE (.git, .venv, __pycache__) > --exclude > --include > .paperpackignore > .gitignore
```

---

## CLI 参数一览

| 参数 / 选项 | 默认值 | 功能说明 |
| :--- | :--- | :--- |
| `[REPO_PATH]` | `.` | 目标机器学习或科研代码仓库根目录。 |
| `-o, --output <PATH>` | `./paperpack_<profile>.<format>` | 输出上下文包路径（原子写入，且自动加入自排除保护集防二次打包自吞噬）。 |
| `-p, --profile <MODE>` | `paper` | 场景模式：`paper`（论文写作）、`debug`（排错诊断）或 `full`（全量归档）。 |
| `-f, --format <FMT>` | `md` | 输出文档格式：`md`（动态反引号防击穿围栏）或 `xml`（XML 1.0 标准 CDATA 校验）。 |
| `--max-tokens <INT>` | `None` | 启用确定性按 Profile 梯队的 Token 预算上限裁剪（`>= 500`）。 |
| `--include <GLOB>` | `[]` | 可重复传入的 POSIX Glob 白名单（可穿透 `.gitignore` 与 `.paperpackignore`）。 |
| `--exclude <GLOB>` | `[]` | 可重复传入的 POSIX Glob 强制排除模式。 |
| `--no-sanitize` | `False` | 关闭默认的本地路径、算力挂载点、IP 与 API 密钥脱敏。 |
| `--dry-run` | `False` | 仅在内存中扫描统计，通过 Rich 打印分类看板与 Top 5 Token 大户文件，不写磁盘。 |
| `-c, --copy` | `False` | 打包落盘后将全文复制到系统剪贴板（无图形界面服务器自动优雅降级，不报错中断）。 |
| `-v, -V, --version` | `False` | 打印 `paperpack 0.1.0` 并以状态码 `0` 退出。 |

---

## 固定 6 段式输出文档协议

无论选择 Markdown 还是 XML 格式，输出文件严格遵循固定 6 大段落顺序，帮助大模型建立全局仓库认知且不产生幻觉：

1. **AI Context Guide** — 声明当前 Profile、脱敏状态以及折叠/极值/异常标记阅读图例。
2. **Repository Summary & Token Report** — 原始与浓缩 Token 对比、分类统计表、预算状态与脱敏替换统计。
3. **Directory Tree** — 带状态角标（`[CORE]`、`[BOILERPLATE]`、`[LOG]`、`[WEIGHT]`、`[AGGREGATED]`）的目录树。
4. **Artifact Manifest** — 模型权重高优独立清单与超 15 个同后缀二进制切片的自动聚合摘要。
5. **Condensed Experiment Results** — 流式提取的实验最优轮次、指标极值、`[ANOMALY ALERT]` 告警块与清洗后日志。
6. **Code & Config Files** — 核心代码（`CORE_CODE`）置前、折叠样板代码（`BOILERPLATE_CODE`）置后的代码与配置正文。

完整架构与算法细节请参阅 [`ARCHITECTURE.md`](./ARCHITECTURE.md)。

## 开源许可

本项目基于 [MIT License](./LICENSE) 开源发布。
