# PaperPack · 科研仓库上下文打包器

**保留关键科研证据，而不是把整个仓库塞进上下文。**

[![CI](https://github.com/llwwx/paperpack/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/paperpack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-offline-0A7E8C)](pyproject.toml)

[English](README.md) · **简体中文**

PaperPack 将机器学习代码、实验日志、Notebook、配置和论文材料汇聚为结构化 Markdown/XML；提取关键实验指标，折叠非核心代码，默认脱敏路径与常见密钥。全程本地处理，无需模型 API 或大型科学计算库。

| 输入 | 输出内容 |
|---|---|
| CSV / TSV / JSONL | 流式提取最优轮次、首尾样本及 NaN/Inf 记录 |
| Python 源码 | 保留模型源码及行内形状注释，按模式折叠辅助函数 |
| Notebook / LaTeX | 去除内嵌图像，保留正文、表格与引用 |
| 权重 / 数据切片 | 文件清单和体积统计，不读取大型二进制内容 |

## 安装与运行

~~~bash
git clone https://github.com/llwwx/paperpack.git
cd paperpack
python -m pip install .
~~~
在仓库根目录新建一个演示目录，生成 3 轮实验日志：
~~~bash
python -c "from pathlib import Path; p=Path('demo'); p.mkdir(exist_ok=True); (p/'metrics.csv').write_text('epoch,val_loss\n1,0.4\n2,0.2\n3,0.3\n', encoding='utf-8')"
paperpack demo --profile paper --max-tokens 4000 -o context.md
~~~

打开 `context.md`，可见真实运行中提取的极值记录：
~~~text
# Metric Extrema: val_loss: best=0.2 (MIN @ epoch=2)
~~~

[大规模合成日志示例与历史压缩统计](docs/benchmark.zh-CN.md) · [完整架构说明](ARCHITECTURE.md)

## 常用工作流

```bash
# 1. 论文写作模式（默认）：保留模型核心 + 配置 + 浓缩最优实验表 + LaTeX 表格 + 被引用的 BibTeX
paperpack . -o context_paper.md

# 2. 打包完成后一键写入系统剪贴板（零依赖调用 clip / pbcopy / wl-copy / xclip），直接粘贴给大模型
paperpack . --profile paper --copy

# 3. 报错排查模式：保留完整源码 + 环境依赖 + 完整提取日志中的 Python Traceback 与 NaN 崩溃上下文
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

无论选择 Markdown 还是 XML 格式，输出文件严格遵循固定 6 大段落顺序，帮助大模型建立全局仓库认知并提供可定位的证据线索：

1. **AI Context Guide** — 声明当前 Profile、脱敏状态以及折叠/极值/异常标记阅读图例。
2. **Repository Summary & Token Report** — 原始与浓缩 Token 对比、分类统计表、预算状态与脱敏替换统计。
3. **Directory Tree** — 带状态角标（`[CORE]`、`[BOILERPLATE]`、`[LOG]`、`[WEIGHT]`、`[AGGREGATED]`）的目录树。
4. **Artifact Manifest** — 模型权重高优独立清单与超 15 个同后缀二进制切片的自动聚合摘要。
5. **Condensed Experiment Results** — 流式提取的实验最优轮次、指标极值、`[ANOMALY ALERT]` 告警块与清洗后日志。
6. **Code & Config Files** — 核心代码（`CORE_CODE`）置前、折叠样板代码（`BOILERPLATE_CODE`）置后的代码与配置正文。

完整架构与算法细节请参阅 [`ARCHITECTURE.md`](./ARCHITECTURE.md)。


## 边界与排查

脱敏是基于规则的辅助，不保证匿名或去除全部秘密；共享前人工审阅生成包。Token 预算为估计值，短预算可能小于结构开销。若实验目录被忽略，使用明确的 `--include`，先通过 `--dry-run` 检查结果。

## 贡献

反馈问题时附脱敏后的最小目录与命令。执行 `python -m pip install ".[dev]"` 和 `python -m pytest`。

[提交问题](https://github.com/llwwx/paperpack/issues) · [MIT 许可证](LICENSE)
