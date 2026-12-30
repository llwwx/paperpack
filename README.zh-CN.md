<div align="center">

<img src="assets/banner.zh-CN.svg" width="100%" alt="paperpack · 验证损失在第二轮达到最低值，随后回升">

**把研究代码、配置和指标摘要整理成便于审阅的 Markdown 或 XML，并核对整份报告的词元开销。**

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/paperpack/actions/workflows/ci.yml) · [许可](LICENSE)

[为什么需要 paperpack？](#为什么需要-paperpack) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

</div>

最后一轮往往不是唯一值得分享的记录。先把损失曲线压缩为摘要，再查看剩余预算，决定能否把整份报告加入提示词。

## 快速上手

**用 Python 3.10+ 在一分钟内试跑** · 找到验证损失最低的轮次，并把整份报告的估算词元数控制在 4,000 以内。仓库自带的 [CSV](examples/demo/metrics.csv) 记录了三轮损失 `0.4`、`0.2` 和 `0.3`。

```bash
git clone https://github.com/llwwx/paperpack.git
cd paperpack
python -m pip install .
paperpack examples/demo --max-tokens 4000 --strict-budget -o context.md
```

打开 `context.md`，可看到这一行。

```text
# Metric Extrema: val_loss: best=0.2 (MIN @ epoch=2)
```

按离线启发式计数，含目录树和报告在内的整份文档占 **737 个词元**。严格模式无法满足预算时返回 `1`，不写文件，也不复制到剪贴板。不同模型的计数可能不同，请为提示词预留空间，分享前复核脱敏结果。

## 为什么需要 paperpack？

训练日志可能占满提示词预算，只截取最后几行又会丢失最佳轮次。Notebook 输出和二进制权重还会挤占关键代码的位置。打包后可一并核对选中的文件、摘要和省略项。

<img src="assets/concept.zh-CN.svg" width="100%" alt="验证损失在第二轮达到最低值，随后回升">

这份小文件展示如何**筛选关键信息**。摘要保留验证损失最小值，整份文档的预算还需覆盖目录树和报告标题。

[大规模合成日志示例与历史压缩统计](docs/benchmark.zh-CN.md) · [完整架构说明](ARCHITECTURE.md)

<img src="assets/demo.zh-CN.svg" width="100%" alt="预算 4,000 词元时写入 context.md，500 词元试跑退出 1">

图中 CSV 使用 LF 换行，计数器为离线启发式估算，未安装可选分词器。不同输入和计数方式会改变结果。这个小样例中，报告标题本身就比 CSV 消耗更多词元。

## 解读结果

论文模式把 CSV 归入 `EXPERIMENT_LOG`，这段摘要占 34 个词元。终端显示整份报告计数后还剩 3,263 个词元。

### 预览小预算的结果

```bash
paperpack examples/demo --dry-run --max-tokens 500 --strict-budget
```

离线启发式计数器显示 `Smallest document tried: 703 tokens, limit: 500.`，命令返回 `1`。可提高预算或用 `--exclude` 缩小扫描范围。单独使用 `--max-tokens` 时，预算只用于规划裁剪，即使超出目标也会返回 `0`。

严格模式按场景优先级从脱敏后的原文重新裁剪，每次都对完整文档计数，包含 XML 转义、文件标题、目录树和权重清单。预算很小时可能只剩元数据，成功后也要查看省略和截断数量。重试次数有限，不保证保留最长片段。Python 调用方可捕获 `paperpack.budget.BudgetExceeded`，读取 `measured`、`limit` 和 `backend`。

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

安装后可将这条命令加入 CI，检查示例是否通过。

```bash
python -m pytest tests/test_metric_context.py tests/test_document_budget.py
```

## 输入、输出与退出码

| 项目 | 约束 |
| --- | --- |
| `repo_path` | 指定已有目录。重复运行时把输出放在该目录之外。 |
| `--max-tokens` | 预算应为不小于 500 的整数。检查输出中被截断的内容。 |
| `--strict-budget` | 需要同时指定 `--max-tokens`。预览和写入均采用本次选择的离线计数器。 |
| `--dry-run` / `-o` | 先预览再写入。即使启用脱敏，也请人工检查敏感内容。 |

`0` 打包或预览成功 · `1` 严格预算超限 · `2` 参数或输入路径错误 · `3` 处理或写入错误。

以 JSON 表示本例配置值。默认输出为 Markdown。

```json
{"profile": "paper", "max_tokens": 4000, "strict_budget": true, "dry_run": false}
```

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
| `--max-tokens <INT>` | `None` | 按场景优先级设定裁剪目标（`>= 500`）。 |
| `--strict-budget` | `False` | 对完整的 Markdown 或 XML 文档计数，超限时停止输出。 |
| `--include <GLOB>` | `[]` | 可重复传入的 POSIX Glob 白名单（可穿透 `.gitignore` 与 `.paperpackignore`）。 |
| `--exclude <GLOB>` | `[]` | 可重复传入的 POSIX Glob 强制排除模式。 |
| `--no-sanitize` | `False` | 关闭默认的本地路径、算力挂载点、IP 与 API 密钥脱敏。 |
| `--dry-run` | `False` | 仅在内存中扫描统计，通过 Rich 打印分类看板与 Top 5 Token 大户文件，不写磁盘。 |
| `-c, --copy` | `False` | 写入文件后复制全文。单独一行显示复制成功、剪贴板不可用或预演时跳过。剪贴板不可用时仍会保留已写入的文件。 |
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

基于规则的脱敏可能漏掉敏感内容，共享前请人工审阅生成包。词元估算只覆盖文档本身，结构开销可能超过小预算。若实验目录被忽略，使用明确的 `--include`，先通过 `--dry-run` 检查结果。

## 贡献

反馈问题时附脱敏后的最小目录与命令。执行 `python -m pip install ".[dev]"` 和 `python -m pytest`。

[提交问题](https://github.com/llwwx/paperpack/issues) · [MIT 许可证](LICENSE)

## 发布前验证

<img src="assets/badges.zh-CN.svg" height="22" alt="paperpack 0.1.0 · Python · Typer + Rich + PyYAML · Ruff">

在独立环境中，从干净的仓库根目录运行。完整平台组合见 [CI 配置](.github/workflows/ci.yml)。

```bash
python -m pip install ".[dev]" build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## 开源许可

[MIT](LICENSE)
