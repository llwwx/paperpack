# `paperpack` 架构与技术规格说明书（Stage 0 Frozen Spec）

> **版本**：`0.1.0` | **状态**：Stage 0 冻结（指导 Stage 1–3 实现与验收）
> **运行时约束**：Python `>=3.10`；核心依赖仅限 `typer`、`rich`、`pyyaml`；全流程**零网络请求**、跨平台路径兼容（Windows / Linux / macOS）、大文件流式有界内存处理。

---

## 0. 系统流水线与模块职责边界

`paperpack` 采用严格单向、确定性的六阶段流水线架构，禁止模块间循环依赖：

```text
CLI Args (cli.py)
  │  PackConfig
  ▼
1. Repository Scanner & 6-Way Router (scanner.py + processors/python_ast.py:classify_python_file)
  │  ScanResult (Directory Tree + Categorized FileEntry / ArtifactEntry list)
  ▼
2. Category Processors (processors/python_ast.py | tabular.py | assets.py)
  │  ProcessedPayload (raw or folded code / condensed log / slimmed bib & tex)
  ▼
3. Privacy & Double-Blind Sanitizer (sanitizer.py)          [默认开启，--no-sanitize 时跳过]
  │  SanitizedPayload + SanitizeReport
  ▼
4. Offline Token Counter & Budget Planner (token_counter.py) [支持 --max-tokens 确定性降级]
  │  PackBundle + TokenBudgetReport
  ▼
5. Output Renderer / Dry-Run Reporter (renderers/writer.py)
     ├── --dry-run : Rich 终端分布与压缩率预估面板（0 字节落盘）
     └── normal    : 原子写入 Markdown / XML 6 段式上下文包 + Rich 完成摘要
```

### 核心数据结构契约（`src/paperpack/models.py`）

Stage 1–3 冻结以下核心枚举与 `dataclass`（均配备完整类型注解与 `slots=True`）：

- `Profile(str, Enum)`（兼容别名 `ProfileMode`）: `PAPER = "paper"`, `DEBUG = "debug"`, `FULL = "full"`
- `OutputFormat(str, Enum)`: `MD = "md"`, `XML = "xml"`
- `FileCategory(str, Enum)`:
  - `HARD_IGNORE = "HARD_IGNORE"`
  - `BINARY_ARTIFACT = "BINARY_ARTIFACT"`
  - `CORE_CODE = "CORE_CODE"`
  - `BOILERPLATE_CODE = "BOILERPLATE_CODE"`
  - `EXPERIMENT_LOG = "EXPERIMENT_LOG"`
  - `CONFIG_AND_PAPER = "CONFIG_AND_PAPER"`
- `MetricDirection(str, Enum)`: `MIN = "MIN"`, `MAX = "MAX"`, `UNKNOWN = "UNKNOWN"`
- `BudgetAction(str, Enum)`: `KEPT = "KEPT"`, `FOLDED = "FOLDED"`, `CONDENSED = "CONDENSED"`, `TRUNCATED_SAFE = "TRUNCATED_SAFE"`, `TRUNCATED_BY_BUDGET = "TRUNCATED_BY_BUDGET"`, `OMITTED_BY_BUDGET = "OMITTED_BY_BUDGET"`, `MANIFEST_ONLY = "MANIFEST_ONLY"`
- `PackConfig`: 封装 CLI 归一化参数（`repo_path: Path`, `output_path: Path | None`, `output_format: OutputFormat`, `profile: Profile`, `max_tokens: int | None`, `no_sanitize: bool`, `include_patterns: tuple[str, ...]`, `exclude_patterns: tuple[str, ...]`, `dry_run: bool`, `max_file_read_bytes: int`）。
- `ScannedFile`: `rel_path: str`, `abs_path: Path`, `category: FileCategory`, `size_bytes: int`, `extension: str`, `is_binary: bool`, `raw_text: str | None`, `was_size_truncated: bool`, `encoding_used: str | None`。
- `ArtifactEntry`: `rel_path: str`, `size_bytes: int`, `extension: str`, `artifact_kind: str`, `is_model_weight: bool`, `is_empty_warning: bool`（含 `size_human` 属性）。
- `ArtifactGroup`: `dir_posix: str`, `extension: str`, `pattern_display: str`, `file_count: int`, `total_bytes: int`, `artifact_kind: str`, `is_model_weight: bool`, `empty_file_count: int`（提供形如 `data/patches/*.npy (1,200 files, 4.80 GB)` 的 `summary_line`）。
- `SanitizeStats`: `secrets_redacted: int`, `project_root_redacted: int`, `compute_mounts_redacted: int`, `user_homes_redacted: int`, `local_paths_redacted: int`, `ips_redacted: int`（提供 `total` 属性与 `merge()` 方法）。
- `TokenReport`: `backend: str`, `raw_tokens: int`, `content_packed_tokens: int`, `packed_tokens: int`, `binary_bytes_skipped: int`, `binary_files_count: int`, `category_raw_tokens: dict[str, int]`, `category_packed_tokens: dict[str, int]`, `max_tokens_budget: int | None`, `budget_exceeded: bool`, `files_truncated_by_budget: int`, `files_omitted_by_budget: int`。
- `ProcessedFile`: `rel_path: str`, `category: FileCategory`, `content: str`, `language: str`, `action: str`, `original_size_bytes: int`, `original_lines: int`, `processed_lines: int`, `raw_tokens: int`, `packed_tokens: int`, `note: str | None = None`。
- `MetricExtrema` / `AnomalySummary` / `CondensedLogResult`: Stage 2 流式实验表浓缩精细结构。
- `PackResult`: 聚合 `config`, `scanned_files`, `individual_artifacts`, `aggregated_artifacts`, `experiment_files`, `code_and_config_files`, `directory_tree`, `sanitize_stats`, `token_report`, `rendered_output`, `category_counts`, `category_bytes`, `skipped_symlinks`, `omitted_by_budget`。

---

## 1. CLI 命令与参数契约（`src/paperpack/cli.py`）

采用 `typer.Typer(add_completion=False, no_args_is_help=False)` 单主命令模式，入口点为 `paperpack = "paperpack.cli:main"`。

### 1.1 命令签名

```bash
paperpack [OPTIONS] [REPO_PATH]
```

### 1.2 参数与选项明细表

| 参数 / 选项 | 类型 | 默认值 | 行为与校验契约 |
| :--- | :--- | :--- | :--- |
| `REPO_PATH` | `Path`（位置参数） | `Path(".")` | 目标科研仓库根目录。必须存在且为目录（若不存在或为普通文件，打印错误并以退出码 `2` 退出）。内部通过 `.resolve()` 解析真实路径用于扫描与脱敏锚点，但打包产物内严禁暴露该绝对路径。 |
| `-o`, `--output` | `Path \| None` | `None` | 输出文件路径。未指定时，默认取当前工作目录下的 `./paperpack_<profile>.<format>`（例如 `./paperpack_paper.md`、`./paperpack_debug.xml`）。写入采用同目录临时文件 `os.replace` 原子落盘，父目录不存在时自动创建。 |
| `--format` | `md \| xml` | `md` | 输出格式（大小写不敏感，归一化为 `OutputFormat`）。非法值由 Typer 拦截并返回退出码 `2`。 |
| `--profile` | `paper \| debug \| full` | `paper` | 打包策略模式（大小写不敏感，归一化为 `ProfileMode`），详见第 2 节矩阵。 |
| `--max-tokens` | `int \| None` | `None` | 目标最大 Token 预算上限。`None` 表示不启用预算裁剪（仅执行当前 Profile 的固有折叠与流式浓缩）。若传入，必须满足 `>= 500`，否则以退出码 `2` 报错退出。 |
| `--no-sanitize` | `bool`（Flag） | `False` | 禁用路径与密钥脱敏。**默认不开启此 Flag（即默认强制开启 `Sanitizer`）**；传入 `--no-sanitize` 时完全跳过第 5 节正则替换，`SanitizeStats` 计数全为 `0`。 |
| `--include` | `list[str]`（可重复） | `[]` | 正向 POSIX Glob 过滤模式（相对 `REPO_PATH`，如 `--include "models/**" --include "runs/*.csv"`）。支持多次传入。 |
| `--exclude` | `list[str]`（可重复） | `[]` | 反向 POSIX Glob 排除模式（相对 `REPO_PATH`，如 `--exclude "legacy/**" --exclude "*.bak"`）。支持多次传入。 |
| `--dry-run` | `bool`（Flag） | `False` | 仅在内存中执行完整的扫描、分类、浓缩、脱敏与 Token 统计，通过 `rich` 打印分类体积分布、预计压缩比、预算达标状态、**Top 5 Largest Packed Files（按打包后 Token 降序及占比）** 及脱敏命中统计面板；**严禁创建或修改任何磁盘文件**。 |
| `-c`, `--copy` | `bool`（Flag） | `False` | 打包落盘后（非 `--dry-run` 时）通过标准库 `subprocess` 调用系统原生剪贴板工具（Windows `clip` UTF-16、macOS `pbcopy`、Linux `wl-copy`/`xclip`/`xsel`）写入剪贴板；无剪贴板环境优雅提示降级，不中断主命令。 |
| `-v`, `-V`, `--version` | `bool`（Flag） | `False` | 输出 `paperpack 0.1.0` 并以退出码 `0` 立即退出。 |

### 1.3 过滤优先级与防自吞契约

1. **自输出文件强制隔离（Self-Inclusion Guard）**：无论用户是否将 `-o` 指向 `REPO_PATH` 内部，解析后的 `output_path.resolve()` 以及匹配 `paperpack_*.md`、`paperpack_*.xml` 的历史生成包均自动注入最高优先级排除集，杜绝二次运行时将上下文包自身打包进去。
2. **Glob 与 `.paperpackignore` 匹配优先级公式**：支持在仓库根目录或子目录放置与 `.gitignore` 同语法的 `.paperpackignore`，所有路径统一转换为不带前导 `./` 的仓库内相对 POSIX 路径，判定布尔优先级严格为：
   ```text
   内置 HARD_IGNORE 目录/文件  >  --exclude  >  --include（非空时同时作白名单且可穿透 .paperpackignore 与 .gitignore）  >  .paperpackignore  >  .gitignore
   ```
   - 当 `--include` 为空时：`.paperpackignore` 规则优先级高于 `.gitignore`（可额外屏蔽 `.gitignore` 未忽略的论文草稿，亦可通过 `!pattern` 放行条目）。
   - 当 `--include` 非空时：仅收录至少命中一条 `--include` 规则的文件；且显式命中 `--include` 的路径**允许穿透 `.paperpackignore` 与 `.gitignore`**，但依然受内置 `HARD_IGNORE`（如 `.git/`、`__pycache__/`）和 `--exclude` 否决。

### 1.4 进程退出码契约

- `0`：正常完成（成功写入文件，或 `--dry-run` 正常输出报告；空仓库亦返回 `0` 并在面板提示）。
- `2`：命令行参数或校验错误（路径不存在、非目录、非法枚举、`--max-tokens < 500`）。
- `3`：文件系统读写失败（目标仓库无读权限、输出路径无法创建或无写权限）。
- `1`：未预期的内部异常。

---

## 2. 三种场景模式（Profile）的差异化策略矩阵

### 2.1 文件分类 × Profile 处理行为矩阵

| 文件分类 / 子类 | `paper`（默认：论文写作与实验分析） | `debug`（报错诊断与环境排错） | `full`（全量可读归档） |
| :--- | :--- | :--- | :--- |
| **`HARD_IGNORE`** | 完全跳过（不入树、不统计内容） | 完全跳过 | 完全跳过 |
| **`BINARY_ARTIFACT`** | 不读字节内容；提取相对路径、体积、类型写入 `Artifact Manifest`（同目录同后缀 `>15` 个自动聚合为单行摘要，模型权重 `.pt`/`.pth`/`.ckpt`/`.safetensors`/`.onnx` 高优置顶并在阈值内逐个列出） | 同左，并对 `0 B` 空权重文件附加 `[WARNING: empty artifact]` | 同 `paper`（仅输出清单与聚合摘要，绝不读取二进制） |
| **`CORE_CODE`** | **完整保留源码**（压缩连续 >=3 空行为 2 空行；文件内仅对 `setup_logger`/`seed_everything`/`plot_*` 等纯工程辅助函数做局部折叠，**严禁折叠含 `add_argument` 的超参数定义函数体**） | **完整保留原始源码**（零 AST 折叠，确保报错行号与上下文一致） | **完整保留原始源码**（零 AST 折叠） |
| **`BOILERPLATE_CODE`** | **Python AST 折叠**：保留模块 Docstring、`import` 语句、顶层常量、类与函数签名（含装饰器与类型注解）、首段 Docstring **以及包含 `add_argument(..., default=...)` 的 CLI 超参数定义函数体**；其余样板函数体替换为 `# ... [paperpack: folded boilerplate body, N lines] ...`；非 Python 脚本（`.sh`/`.bat`）仅保留头 20 行与注释行 | **完整保留原始源码**（DataLoader、训练循环、`utils`、启动 `.sh` 均原样保留） | **完整保留原始源码** |
| **`EXPERIMENT_LOG`**<br>(`.csv`/`.tsv`/`.jsonl`) | **流式浓缩**：超阈值（`>12` 数据行或 `>4 KB`）提取表头 + 前 3 行 + 最优指标行（最多 5 行）+ 后 3 行 + 指标极值摘要 + `NaN`/`Inf` 告警块；未超阈值完整保留并附极值摘要 | **流式浓缩 + 异常展开**：在 `paper` 基础上，若存在 `NaN`/`Inf`，**额外展开首次异常行之前的 2 行健康数据与首次异常完整行**，辅助定位梯度爆炸临界步 | 超阈值（`>12` 行或 `>4 KB`）**依然强制执行流式浓缩**；未超阈值完整保留 |
| **`EXPERIMENT_LOG`**<br>(`.log`/`slurm-*.out`) | 清洗 `tqdm`/`\r` 进度刷新帧；提取匹配评估关键词（`best`/`val`/`test`/`acc`/`loss`/`mAP`/`F1`/`BLEU`/`RMSE` 等）的摘要行（上限 40 行）+ 尾部 20 行 | 清洗进度条控制符；**完整提取所有 `Traceback` 异常栈及 `Error`/`Exception`/`CUDA out of memory`/`NaN` 前后各 5 行上下文窗口**（同类重复报错去重计数）+ 日志尾部 100 行 | 清洗进度条控制符；`<= 200` 行且 `<= 32 KB` 时完整保留，否则保留头 50 行 + 全部去重异常块 + 尾 100 行 |
| **`CONFIG_AND_PAPER`**<br>实验配置 (`.yaml`/`.json`/`.toml`) | 完整保留实验超参数配置；单文件 `> 32 KB` 的大型静态 JSON（如 `tokenizer.json`/`vocab.json`）折叠为顶层键 Schema + 前 5 项采样 | 完整保留实验配置与**全部环境依赖文件**（`pyproject.toml`/`requirements*.txt`/`environment*.yml`/`Dockerfile`/`setup.cfg` 高优置顶）；`> 32 KB` 静态词表 JSON 同左折叠 | 完整保留配置与环境文件；仅对 `> 256 KB` 超大单文件 JSON 做安全截断并标注 |
| **`CONFIG_AND_PAPER`**<br>论文资产 (`.tex`/`.bib`/`README`) | `README.md` 保留；`.tex` **仅提取** `abstract`、`table`/`table*`/`tabular*` 环境及实验/方法核心段落并剥离 `%` 注释与排版导言样板；`.bib` **精简字段**（仅留 key、`title`、`author` 前 3 人+`et al.`、`year`、`booktitle`/`journal`） | `README.md` 保留；`.tex` 与 `.bib` **降级为元数据单行摘要**（仅记录路径、行数与条目数，不占排错上下文） | `README.md`、`.tex`、`.bib` 均保留原文（仅受单文件 `> 256 KB` 安全上限保护） |
| **路径与密钥脱敏** | 默认开启（`--no-sanitize` 可关闭） | 默认开启（`--no-sanitize` 可关闭） | 默认开启（`--no-sanitize` 可关闭） |

### 2.2 `--max-tokens` 预算超限时的确定性降级顺序

当传入 `--max-tokens M` 且初步打包总 Token 超出 `M` 时，固定保留前 4 个结构化导航段落（上限占用 `15% * M`，超长目录树自动折叠同质子目录），剩余预算按当前 Profile 的**从低优到高优逐级裁剪（先驱逐低优层，同层内按 `packed_tokens` 从大到小降级/截断）**：

- `paper` 裁剪顺序（先裁最左）：`BOILERPLATE_CODE`（降为 1 行签名清单） $\rightarrow$ `.bib` $\rightarrow$ `README.md` 尾部 $\rightarrow$ 次要 `CORE_CODE`（按 AST 折叠辅助方法，保留 `forward`/`loss`） $\rightarrow$ 超大配置文件 $\rightarrow$ **最后保底保留 `Condensed Experiment Results` 与 `.tex` 实验表格**。
- `debug` 裁剪顺序（先裁最左）：`.tex`/`.bib` $\rightarrow$ `README.md` $\rightarrow$ 未在 Traceback 中出现的 `BOILERPLATE_CODE` $\rightarrow$ 未在 Traceback 中出现的 `CORE_CODE` $\rightarrow$ **最后保底保留 `.log` 异常栈、`NaN` 实验表快照、环境依赖文件与实验配置**。
- `full` 裁剪顺序（先裁最左）：`.bib`/`.tex` $\rightarrow$ `BOILERPLATE_CODE` $\rightarrow$ 大型 `CONFIG` $\rightarrow$ `CORE_CODE` $\rightarrow$ `Condensed Experiment Results`。

任何因预算被截断或移除正文的文件，其 `BudgetAction` 必须标记为 `TRUNCATED_BY_BUDGET` 或 `OMITTED_BY_BUDGET`，并在 `Repository Summary & Token Report` 与 `Directory Tree` 中显式列出，严禁静默丢失。

---

## 3. 科研文件 6 级分类路由规则（`scanner.py` & `processors/python_ast.py`）

扫描器对 `REPO_PATH` 执行排序遍历（同层目录与文件按字典序排列，且**不跟随指向仓库根目录之外的符号链接**，防止目录环与越权读取）。每个候选条目严格按以下 6 级顺序路由：

### 3.1 第 1 级：`HARD_IGNORE`（最高优先级否决）

命中以下任一条件立即丢弃，不进入目录树与产物清单：
1. **目录名精确命中**：`.git`, `.hg`, `.svn`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `.nox`, `.hypothesis`, `.ipynb_checkpoints`, `node_modules`, `venv`, `.venv`, `env`, `.conda`, `build`, `dist`, `.idea`, `.vscode`, `.cursor`, `wandb`（其中 `wandb/` 下的二进制 `.wandb` 若未被忽略则归入 `BINARY_ARTIFACT`，默认缓存目录 `wandb/debug-internal*` 忽略）。
2. **后缀或文件名命中**：`*.pyc`, `*.pyo`, `*.pyd`, `*.so`, `*.dll`, `*.dylib`, `*.o`, `*.a`, `*.egg-info`, `.DS_Store`, `Thumbs.db`, `.env`, `.env.local`, `.env.production`（注：真实 `.env` 默认硬忽略防泄漏，而 `.env.example` / `.env.template` 放行至 `CONFIG_AND_PAPER`）。
3. **自生成包与用户排除**：当前 `--output` 目标路径、`paperpack_*.md`、`paperpack_*.xml`，以及命中 `--exclude` 或有效 `.gitignore` 的路径（遵循 1.3 节优先级）。

### 3.2 第 2 级：`BINARY_ARTIFACT`（零内容读取，仅 `os.stat` 提取元数据）

1. **科研二进制扩展名与前缀白名单（无需打开文件，直接 `stat()` 路由）**：
   - 模型权重与部署图：`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.bin`, `.h5`, `.hdf5`, `.keras`, `.pb`, `.tflite`, `.engine`, `.plan`, `.mar`, `.gguf`
   - 科学计算数组与序列化数据：`.npy`, `.npz`, `.mat`, `.parquet`, `.feather`, `.arrow`, `.tfrecord`, `.lmdb`, `.mdb`, `.pkl`, `.pickle`, `.joblib`, `.rds`, `.rdata`
   - 图像、音视频与排版成品：`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.webp`, `.ico`, `.pdf`, `.eps`, `.mp4`, `.avi`, `.mov`, `.wav`, `.flac`, `.mp3`
   - 压缩归档包：`.zip`, `.tar`, `.gz`, `.tgz`, `.bz2`, `.xz`, `.7z`, `.rar`, `.zst`
   - TensorBoard / Profiler 事件文件：文件名匹配 `events.out.tfevents*`、`*.tfevents*`、`*.pt.trace.json.gz`、`*.wandb`
2. **未知扩展名二进制嗅探兜底（8 KB Null-Byte Sniffing）**：
   - 对未命中上述已知二进制后缀的文件（包括伪装为 `.txt` 或无后缀的编译产物），读取文本前先探测头部 **8192 Bytes** 是否含空字节 `b"\x00"`；命中则立即停止读取并自动归类为 `BINARY_ARTIFACT`（仅记文件大小，不读全文进内存）；文本解码采用 `utf-8` $\rightarrow$ `utf-8-sig` $\rightarrow$ `latin-1`（`errors="replace"`）容错回退，并施加单文件安全读取字节上限防止 OOM。
3. **`Artifact Manifest` 海量切片自动聚合与权重高优规则**：
   - 按 `(父目录相对 POSIX 路径, 扩展名)` 分组统计：当同一目录下同扩展名的二进制文件（尤其是 `.png`、`.jpg`、`.tif`、`.npy`、`.mat` 等数据集切片）数量 **超过 15 个（`count > 15`）** 时，严禁逐行刷屏，必须自动聚合为单行 `ArtifactGroup` 摘要（例如 `data/patches/*.npy (1,200 files, 4.80 GB)`），目录树内亦同步聚合展示。
   - **模型权重高优策略**：模型权重文件（`.pt`、`.pth`、`.ckpt`、`.safetensors`、`.onnx`）享有最高展示优先级，排在普通产物与聚合组之前，在阈值内逐个完整列出相对路径与精确大小。

### 3.3 第 3 级：`EXPERIMENT_LOG`

- 扩展名或文件名匹配：`.csv`, `.tsv`, `.jsonl`, `.ndjson`, `.log`, `.err`, 以及匹配 `slurm-*.out` 的集群作业输出文件。

### 3.4 第 4 级：`CONFIG_AND_PAPER`

- **实验配置与环境清单**：`.yaml`, `.yml`, `.json`, `.toml`, `.ini`, `.cfg`, `.env.example`, `.env.template`, `requirements*.txt`, `Pipfile`, `Dockerfile`, `Makefile`。
- **论文与说明文档**：`.bib`, `.tex`, `.sty`, `.cls`, `README*`, `LICENSE*`, `*.md`, `*.rst`。

### 3.5 第 5 & 6 级：`CORE_CODE` vs `BOILERPLATE_CODE` 混合启发式判定引擎

所有源码文件（`.py`, `.cu`, `.cuh`, `.cpp`, `.cc`, `.c`, `.h`, `.hpp`, `.rs`, `.jl`, `.R`, `.m`, `.sh`, `.bat`, `.ps1`, `.ipynb`）进入此分类器：

#### A. 非 Python 源码快速规则
- `.cu`, `.cuh`, `.cpp`, `.cc`, `.c`, `.h`, `.hpp`, `.rs`, `.jl`：位于 `tests/`、`benchmarks/`、`third_party/`、`vendor/`、`scripts/`、`tools/` 下判定为 `BOILERPLATE_CODE`，其余默认判定为 `CORE_CODE`（自定义算子与科学仿真核）。
- `.sh`, `.bat`, `.ps1`：统一判定为 `BOILERPLATE_CODE`。
- `.ipynb`：统一剥离所有 `outputs` 与 Base64 图像载荷仅提取 `markdown` 与 `code` 单元格源码，再将拼接后的 Python 代码送入下方 Python 评分器（若位于 `notebooks/`、`vis*`、`explore*` 默认附加 `-2` 路径分）。

#### B. Python 源码双维加权评分模型（`S_total = S_path + S_ast`）

1. **前置硬规则（快速通道）**：
   - `setup.py`、`conftest.py`、`tests/**`、`test_*.py`、`*_test.py`、`benchmarks/**`、`docs/**` $\rightarrow$ 直接判定为 `BOILERPLATE_CODE`。
   - `__init__.py`：若去除注释与导入语句后不包含 `class` 定义，也不包含长度 `> 10` 行的 `def` 函数 $\rightarrow$ 判定为 `BOILERPLATE_CODE`；否则继续执行评分（兼容将核心模块直接写在 `__init__.py` 的小型科研库）。
2. **路径语义分 `S_path`**（对相对路径的目录段与文件名词干按 `_`/`-` 分词后不区分大小写匹配）：
   - **核心路径信号（`+3`）**：命中 `model`, `models`, `arch`, `architecture`, `backbone`, `neck`, `head`, `layer`, `layers`, `module`, `modules`, `block`, `blocks`, `attention`, `transformer`, `encoder`, `decoder`, `loss`, `losses`, `criterion`, `metric`, `metrics`, `kernel`, `kernels`, `ops`, `solver`, `algorithm`, `diffusion`, `sampler`, `ode`, `pde`, `physics`, `network`, `networks`。
   - **混合入口中性路径（`0` 分，交由 AST 裁决）**：`main.py`, `train.py`, `trainer.py`, `eval.py`, `evaluate.py`, `infer.py`, `inference.py`, `run.py`, `experiment.py`, `dataset.py`, `datasets/**`, `data/**`。
   - **样板路径信号（`-2`）**：命中 `util`, `utils`, `helper`, `helpers`, `common`, `misc`, `logger`, `logging`, `log`, `vis`, `visual`, `visualization`, `visualize`, `plot`, `plots`, `plotting`, `draw`, `cli`, `args`, `options`, `parser`, `io`, `checkpoint`, `saver`, `download`, `export`, `convert`, `scripts`, `tools`, `callbacks`, `hooks`, `dist_utils`。
   - 若同一路径同时命中核心词与样板词（例如 `models/model_utils.py` 或 `utils/loss_helper.py`），两者代数相加（`+3 - 2 = +1`），并由 `S_ast` 最终定夺。
3. **AST 结构特征分 `S_ast`**（使用标准库 `ast.parse` 单遍访问语法树，各子项可累加，封顶 `[-3, +6]`）：
   - **`+4`（核心模型基类继承）**：存在 `ast.ClassDef`，其基类名称后缀或全名命中 `nn.Module`, `Module`, `LightningModule`, `PreTrainedModel`, `Model`, `Layer`, `autograd.Function`, `Function`, `Optimizer`, `LRScheduler`, `BaseEstimator`。
   - **`+3`（核心算法方法或编译装饰器）**：存在方法/函数名命中 `forward`, `backward`, `compute_loss`, `loss_fn`, `step`, `sample`, `denoise`, `ode_func`, `energy`，或携带装饰器 `@torch.compile`, `@torch.jit.script`, `@jax.jit`, `@nn.compact`, `@triton.jit`, `@numba.njit`。
   - **`+2`（高密度张量/科学计算算子）**：文件内存在矩阵乘法节点 `ast.MatMult`（`@` 运算符），或调用 `einsum`, `fft`, `linalg`, `autograd.grad`, `vmap`, `jvp`，或累计包含 `>= 6` 次科学计算命名空间属性调用（`torch.*`, `F.*`, `tl.*`, `jnp.*`, `np.*`, `scipy.*`）。
   - **`-2`（重度工程 I/O、CLI 与绘图样板）**：未定义任何上述核心基类，且导入/调用主要由 `argparse`, `typer`, `click`, `logging`, `matplotlib`, `pyplot`, `plt`, `seaborn`, `tqdm`, `wandb`, `tensorboard`, `shutil`, `urllib`, `requests`, `subprocess` 构成（样板导入数 `>= 2` 且无张量数学运算）。
4. **最终判定阈值与异常兜底**：
   - **`S_total >= 1` $\rightarrow$ `CORE_CODE`**；**`S_total <= 0` $\rightarrow$ `BOILERPLATE_CODE`**（零信号未知小脚本默认保守归入样板，在 `paper` 模式下保留签名与 Docstring）。
   - **单文件内混合代码局部折叠与 `argparse` 超参数保护（Intra-File Selective Folding & Hyperparameter Guard）**：
     - 在 `paper` 模式下，许多科研仓库并无独立 YAML 配置文件，核心学习率、网络层数、损失权重等实验超参数仅存在于 `parse_args` / `get_args` 的 `add_argument(..., default=...)` 调用中。
     - 因此，`paper` 模式局部样板折叠**仅允许折叠纯工程辅助函数**（如 `setup_logger`, `init_distributed`, `seed_everything`, `set_seed`, `plot_*`, `visualize_*` 等）；**凡是 AST 函数体内包含 `add_argument`（或 `typer.Option` / `click.option`）超参数定义的函数（无论位于 `CORE_CODE` 还是 `BOILERPLATE_CODE`），以及 `@dataclass` / Schema 类定义，一律严禁将其折叠或抹除**。
   - **原生源码行切片与语法完备性保障**：严禁调用 `ast.unparse()`（以完整保留行内张量维度注释）；基于 `tokenize` 词法器精确定位多行装饰器与 `async def` 签名结束冒号，保护仅含 Docstring 的抽象桩与单行 `pass` 函数；对无 Docstring 的被折叠函数补充对齐的 `...` 语句并在切片后执行 `ast.parse()` 自校验，确保零缩进错位与零语法破坏。
   - **语法错误安全降级**：若目标 `.py` 文件存在 `SyntaxError`（例如科研仓库中残留的未写完草稿或 Python 2 旧脚本），严禁抛出未捕获异常中断打包；此时令 `S_ast = 0` 仅按 `S_path >= 1` 判定分类，并在渲染阶段原样输出文本（不执行 AST 改写），附注 `# [paperpack: AST folding skipped due to SyntaxError]`。

---

## 4. 流式实验日志浓缩算法规格（`src/paperpack/processors/tabular.py`）

针对 `.csv`、`.tsv` 与 `.jsonl`/`.ndjson` 实验日志，采用**单遍流式读取（Single-Pass Streaming）与 $O(C)$ 固定内存状态机**（$C$ 为跟踪的标量指标列数，上限 `MAX_TRACKED_COLS = 64`），禁止将整表读入列表。

### 4.1 触发浓缩阈值

满足以下**任一条件**即触发浓缩输出；若同时不满足（即 `数据行数 <= 12` **且** `文件大小 <= 4096 Bytes`），则保留完整行（适用于小型消融实验汇总表），但**依然执行下述指标极值提取与 `NaN`/`Inf` 异常扫描**：
- **行数阈值**：有效数据行数 `> 12` 行（不含表头、空行与 `#` 注释行）；
- **字节阈值**：文件原始体积 `> 4096` Bytes（4 KB）。

### 4.2 固定内存流式扫描结构

使用 `open(path, "r", encoding="utf-8", errors="replace", newline="")` 逐行迭代：
1. **格式适配、脏数据免疫与动态列发现**：
   - **UTF-8 BOM 免疫与分隔符容错**：彻底剥离首列及字段中的 `\ufeff` BOM 头；原生兼容 `,`、`;`、`\t`、空白分隔以及科学计数法（`1.25e-04`、`-3.4E+02`）。
   - **`numpy.savetxt` 井号表头与无表头数值矩阵保护**：若首行数据前存在 `# epoch train_loss val_psnr` 形式的标识符表头，自动剥离 `#` 识别为有效列名并跳过中途 `#` 注释；若首行全为纯浮点数/科学计数法且无有效表头，自动按无表头数值矩阵合成 `col_0, col_1, ...`，输出前 3 行 + 后 3 行 + 行列维度与值域区间，绝不将首行数据误作列名或盲猜最优方向。
   - `.jsonl` / `.ndjson`：逐行 `json.loads`（坏行计数跳过，不中断整表）；将嵌套字典按 `.` 展开至最大深度 `2`（如 `{"val": {"loss": 0.4}}` $\rightarrow$ `val.loss`），忽略数组/张量非标量字段。**支持稀疏动态列合并**：因验证集指标（如 `val_loss`）常在第 `K` 步才首次出现，状态机在流式扫描中动态追加新发现的标量列（上限 `64` 列）。
2. **有界内存缓冲区**：
   - `header_cols: list[str]`：有序字段列表。
   - `head_buffer: list[RowSnapshot]`：固定容量 `3`，仅记录前 3 条有效数据行。
   - `tail_buffer: deque[RowSnapshot](maxlen=3)`：环形队列，始终保留最后 3 条有效数据行。
   - `progress_key: str | None`：按优先级 `epoch` > `global_step` > `step` > `iter` > `iteration` 自动绑定横轴进度键；若均不存在，使用 `1-based data_row_index`。
   - `best_trackers: dict[str, BestTracker]`：为每个数值指标列维护当前最优值、首次达到最优的行号、对应进度标签及该行快照。
   - `anomaly_state`：维护总异常行数、各列异常计数、首次异常与末次异常快照，以及容量为 `2` 的前置健康行环形窗口 `prev_healthy_rows: deque(maxlen=2)`（专供 `debug` 模式输出崩溃前兆）。

### 4.3 数值指标列识别与方向推断规则

1. **非性能指标列排除（不参与“最优实验行”竞选）**：
   列名归一化后精确匹配横轴索引与系统监控字段：`epoch`, `step`, `global_step`, `iter`, `iteration`, `batch`, `episode`, `round`, `seed`, `fold`, `id`, `index`, `time`, `timestamp`, `wall_time`, `elapsed`, `eta`, `dt`, `lr`, `learning_rate`, `wd`, `weight_decay`, `momentum`, `gpu_mem`, `memory`, `vram`。
2. **指标方向词法推断（将列名按 `[_/\-\.\s@]+` 切分为小写词元列表 `tokens`）**：
   - **规则优先级 1：`MIN`（Lower-is-better，越小越优）** —— 只要词元或前缀命中以下集合即判定为 `MIN`（**复合词冲突时 `loss`/`error` 具有一票否决权**，例如 `dice_loss`、`iou_loss`、`acc_error` 均严格判为 `MIN`）：
     - 损失与误差：`loss`, `err`, `error`, `cer`, `wer`, `mer`, `ter`, `per`, `ber`, `fer`, `ser`
     - 回归与几何距离：`mse`, `rmse`, `mae`, `mape`, `smape`, `msle`, `nrmse`, `l1`, `l2`, `chamfer`, `emd`, `hausdorff`
     - 生成与概率散度：`ppl`, `perplexity`, `bpc`, `bpb`, `nll`, `kl`, `kld`, `fid`, `kid`, `lpips`, `fvd`
     - 校准与耗时：`ece`, `mce`, `brier`, `latency`
   - **规则优先级 2：`MAX`（Higher-is-better，越大越优）** —— 未命中 `MIN` 且词元命中以下集合时判定为 `MAX`：
     - 分类与检索：`acc`, `accuracy`, `top1`, `top5`, `prec`, `precision`, `rec`, `recall`, `f1`, `auc`, `auroc`, `auprc`, `ap`, `map`, `mrr`, `ndcg`, `hit`, `hits`, `hr`
     - 检测与分割：`iou`, `miou`, `dice`, `jaccard`, `pq`, `sq`, `rq`, `mota`, `motp`, `idf1`, `hota`
     - 生成质量、语音与相关性：`bleu`, `rouge`, `rouge1`, `rouge2`, `rougel`, `meteor`, `cider`, `spice`, `bertscore`, `psnr`, `ssim`, `msssim`, `clip_score`, `pesq`, `stoi`, `sdr`, `sisdr`, `sisnr`, `reward`, `return`, `score`, `r2`, `pearson`, `spearman`, `kendall`, `mcc`, `kappa`
   - **规则优先级 3：`UNKNOWN`（未知方向保守处理）**：
     - 对既未命中 `MIN` 也未命中 `MAX` 的自定义数值列（如 `alpha`, `temperature`, `custom_stat`），**禁止臆测优劣方向**；标记为 `UNKNOWN`，仅在摘要头汇报 `[min @ step, max @ step, last]` 区间，不将其单独选为 `[BEST]` 代表行。
3. **最优行选取、并列消解与多列去重**：
   - **严格不等号更新（Earliest-Optimum Tie-Breaking）**：`MIN` 使用 `val < best_val`，`MAX` 使用 `val > best_val`；若后续轮次出现相等最优值，保留**最早达到最优的 Epoch/Step**（契合早停保存首个最优 Checkpoint 的实验惯例），并累加 `tie_count`。
   - **验证/测试集优先与代表行上限（`MAX_BEST_ROWS = 5`）**：当数值指标列众多时，按评估划分优先级对指标排序：**`val*`/`valid*`/`eval*`/`dev*`/`test*`（第 1 梯队）** > **无划分前缀汇总指标（第 2 梯队）** > **`train*`（第 3 梯队）**，最多提取前 `5` 个不同行号的最优快照行并按原始行号升序插入浓缩表；若多个指标在同一行同时达到最优，合并标注于同一行（例如 `← [BEST: val_loss=0.184 (MIN), val_f1=0.912 (MAX)]`），且避免与前 3 行、后 3 行重复打印（若最优行恰好落在前 3 行或后 3 行内，直接在该行末尾原地附加 `[BEST: ...]` 标签）。

### 4.4 稀疏空值 vs `NaN`/`Inf` 异常判定与告警格式

1. **严格区分稀疏缺省与数值发散**：
   - 空字符串 `""`、空白或 JSON `null`（常见于非验证步的 `val_loss` 列）视为**该步未评估（Missing/Skipped）**，**绝不计入 `NaN` 异常**。
   - 仅当单元格显式为大小写无关的 `"nan"`, `"+nan"`, `"-nan"`, `"inf"`, `"+inf"`, `"-inf"`, `"infinity"`, `"-infinity"` 或 `math.isnan(v)` / `math.isinf(v)` 为真时，判定为数值发散异常，且该异常值绝不参与 `MIN`/`MAX` 最优值更新。
2. **标准化告警输出格式**（紧随该文件的浓缩表下方输出）：

```text
[ANOMALY ALERT] Detected <K> anomalous row(s) containing NaN/Inf values:
  - First occurrence : DataRow <R1> (<progress_key>=<P1>) -> <colA>=<raw_val>, <colB>=<raw_val>
  - Last occurrence  : DataRow <R2> (<progress_key>=<P2>) -> <colA>=<raw_val>
  - Affected columns : <colA> (<c1> rows), <colB> (<c2> rows)
```

（在 `--profile debug` 模式下，在此告警块内额外附带 `Context before first anomaly (DataRow R1-2 .. R1):` 的原始行快照。）

---

## 5. 路径与敏感信息脱敏规则（`src/paperpack/sanitizer.py`）

除非传入 `--no-sanitize`，所有待写入上下文包的**文本内容**（源码、配置、浓缩日志、报错栈）均须经过以下 **7 级严格有序正则替换管线**。**注意：文档协议结构中的仓库内相对路径标识（`rel_posix_path`，如 `models/backbone.py`）已经是纯净的相对 POSIX 路径，不送入自由文本路径替换器，从根源杜绝误伤文件头路径。**

### 5.1 多级确定性有序替换优先级表（由高到低依次执行）

| 优先级 | 规则类别 | 匹配目标特征 | 替换占位符 | 关键边界保护 |
| :---: | :--- | :--- | :--- | :--- |
| **P1** | **API 密钥、云凭证与鉴权 Token** | ① 前缀型密钥：`sk-(?:proj-\|ant-)?[A-Za-z0-9_\-]{16,}`, `hf_[A-Za-z0-9]{20,}`, `gh[pousr]_[A-Za-z0-9]{20,}`, `github_pat_[A-Za-z0-9_]{20,}`, `glpat-[A-Za-z0-9_\-]{16,}`, `\b(?:AKIA\|ASIA)[0-9A-Z]{16}\b`<br>② URL 内嵌账密：`(?<=://)[^/\s:@]+:[^/\s@]+(?=@)`<br>③ 显式键值赋值：`api_key` / `secret` / `token` / `password` `= "..."` 或 `: "..."` | `[REDACTED_SECRET]`（键值赋值保留键名与引号结构） | 最高优先级执行；自动豁免 NLP 特殊词元配置键（如 `pad_token`, `eos_token`, `max_tokens`）以及 `None`/`null`/`YOUR_*`/`os.environ*` 占位值。 |
| **P2** | **当前仓库真实绝对路径归一化** | 动态构造当前 `repo_path.resolve()` 的反斜杠、双反斜杠与正斜杠字面量（兼容 Windows 大小写差异及尾部路径边界） | `[PROJECT_ROOT]` | 先于通用盘符/用户路径执行！例如 `D:\Users\alice\exp\models\net.py` 精准归一为 `[PROJECT_ROOT]\models\net.py`，抹除宿主路径同时保留仓库内相对定位。 |
| **P3** | **算力平台挂载目录与系统用户主目录** | ① 算力平台挂载：`/root/autodl-tmp`, `/autodl-fs`, `/autodl-tmp`, `/hy-tmp`, `/workspace`, `/scratch`, `/lustre`, `/gpfs`, `/kaggle/input`, `/kaggle/working`<br>② 系统用户主目录：`C:\Users\<name>`, `C:/Users/<name>`, `/home/<name>`, `/Users/<name>`, `/root` | 算力挂载替换为 `[COMPUTE_MOUNT]`；用户主目录替换为 `[USER_HOME]` | **强制前置负向断言** `(?<![A-Za-z0-9_.\-/\\])`：确保 `/` 为路径起点，绝不误伤仓库内相对路径 `models/workspace/vit.py` 或 `https://github.com/org/workspace`。 |
| **P4** | **其余本地盘符绝对路径** | 任意盘符绝对路径（含 `D:\datasets\...`、`D:\\experiments\\...`、`E:/exp/...`）及 Windows UNC 路径 | `[LOCAL_PATH]` | 强制校验盘符前非字母数字斜杠且冒号后非 `//`（`(?<![A-Za-z0-9_/\\])[A-Za-z]:(?!(?://))`），**严格避开 `http://`、`https://`、`file://` 等 URI 协议头**。 |
| **P5** | **真实网络上下文中的非回环 IPv4** | 校验每段 `0..255` 的非回环 IPv4（内网段 `10.*` / `172.16-31.*` / `192.168.*` / `100.64-127.*` / `169.254.*`，或处于显式网络上下文 `:port`、`://`、`@`、`host/ip/addr/master_addr` 及典型公网路由地址段） | `[REDACTED_IP]` | **保留 `127.0.0.1`、`0.0.0.0` 不脱敏**以维护本地调试语义；**严禁误伤**依赖版本号（`torch==2.4.1.0`、`v1.2.3.4`、`2.4.0.1`）与论文多级章节号（`3.2.1.4`）。 |

---

## 6. 离线 Token 计数与输出文档结构协议

### 6.1 零网络离线 Token 估算器契约（`src/paperpack/token_counter.py`）

1. **默认纯离线启发式估算器（`HeuristicTokenCounter`）**：
   - 100% 基于 Python 标准库，无任何网络 I/O 或外部词表文件依赖。
   - 混合文本分段计数公式：将文本拆分为 CJK 统一表意文字与 ASCII/代码片段；CJK 字符按 `1.5 tokens/char` 计权，ASCII/代码区按正则 `r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]"` 提取词元，其中长度 `> 6` 的长标识符按 `ceil(len(word) / 4.0)` 折算子词（Subword BPE 近似），空白缩进每 4 个连续空格计 `1` token，向上取整。
2. **可选 `tiktoken` 离线安全适配器（`TiktokenCounter`）**：
   - 仅当环境中已安装 `tiktoken` 时尝试加载 `cl100k_base`（或 `o200k_base`）；**必须包裹离线保护**：禁止因本地缺少 BPE 缓存文件而阻塞发起外网下载——捕获任何 `OSError` / 网络异常并在毫秒级无缝回退至 `HeuristicTokenCounter`（且初始化阶段若未检测到本地已缓存词表则直接使用 `HeuristicTokenCounter`）。

### 6.2 输出文档固定 6 段式结构协议（`src/paperpack/renderers/writer.py`）

无论是 Markdown（`--format md`）还是 XML（`--format xml`），**必须严格按以下固定顺序输出全部 6 个一级段落**；若某一段落无匹配文件（例如仓库中无二进制产物或无实验日志），**仍须保留该段落标题/标签并输出显式空状态声明**（如 `No binary artifacts detected.`），以保证下游 Prompt 解析协议的结构不变性。

```text
Section 1: AI Context Guide
Section 2: Repository Summary & Token Report
Section 3: Directory Tree
Section 4: Artifact Manifest
Section 5: Condensed Experiment Results
Section 6: Code & Config Files
```

#### A. Markdown 格式规范（`--format md`）

```markdown
# Paperpack Repository Context

## 1. AI Context Guide
- **Generator**: `paperpack v0.1.0`
- **Active Profile**: `<paper|debug|full>`
- **Sanitization**: `<enabled|disabled>`
- **Reading Legend**:
  - `# ... [paperpack: folded boilerplate body, N lines] ...`: Boilerplate implementation folded via Python AST; signature and docstring are preserved verbatim.
  - `[BEST: metric=value (MIN|MAX)]`: Automatically extracted optimal epoch/step row from streaming log condensation.
  - `[ANOMALY ALERT]`: Numerical divergence (`NaN`/`Inf`) detected in training logs.
  - `[PROJECT_ROOT]`, `[COMPUTE_MOUNT]`, `[USER_HOME]`, `[LOCAL_PATH]`, `[REDACTED_SECRET]`, `[REDACTED_IP]`: Host paths, cluster mounts, IPs, and credentials sanitized for privacy and double-blind compliance.

## 2. Repository Summary & Token Report
- **Root Placeholder**: `[PROJECT_ROOT]`
- **Token Counter**: `<offline-heuristic | tiktoken:cl100k_base>`
- **Token Compression**: `<raw_tokens>` raw -> `<packed_tokens>` packed (`<ratio>%` reduction)
- **Category Breakdown**: (Markdown table of FileCategory | Count | Raw Size | Action)
- **Sanitization Summary**: `<total>` replacements (...)
- **Budget Status**: `<within budget | unlimited | degraded N files to fit M tokens>`

## 3. Directory Tree
(代码块包裹的 ASCII 目录树，每个文件附带 `[CORE]` / `[FOLDED]` / `[CONDENSED]` / `[ARTIFACT: 120.4 MB]` / `[OMITTED: budget]` 状态角标)

## 4. Artifact Manifest
(Markdown 表格：`Path / Pattern | Kind | Count | Size | Notes`；高优列出 `.pt`/`.pth`/`.ckpt`/`.safetensors`/`.onnx` 模型权重，同目录同后缀 `>15` 个二进制切片自动聚合为 `data/patches/*.npy (1,200 files, 4.80 GB)`；空仓库输出 `No binary artifacts detected.`)

## 5. Condensed Experiment Results
### `runs/exp01/metrics.csv` (Tabular, 500 rows, 68.2 KB -> condensed)
- **Progress Key**: `epoch`
- **Metric Extrema**: `val_loss`: min `0.1842` @ `epoch=42` (MIN) | `val_acc`: max `0.9410` @ `epoch=42` (MAX)
(代码块包裹表头 + 前 3 行 + 最优指标行 + 后 3 行，后接可选 `[ANOMALY ALERT]` 块)

## 6. Code & Config Files
### `configs/default.yaml` [`CONFIG_AND_PAPER` | `KEPT` | 185 tokens]
(动态长度反引号代码块包裹内容)
```

- **Markdown 动态围栏防冲突规则**：渲染每个文件内容前，扫描正文中最长连续反引号长度 $L_{\max}$，使用 $\max(3, L_{\max} + 1)$ 个反引号作为外层围栏（防止 `README.md` 或 Docstring 内部自带 ```` ``` ```` 导致代码块提前闭合）。

#### B. XML 格式规范（`--format xml`）

```xml
<?xml version="1.0" encoding="UTF-8"?>
<paperpack version="0.1.0" profile="paper" sanitized="true">
  <ai_context_guide>...</ai_context_guide>
  <repository_summary raw_tokens="..." packed_tokens="..." token_backend="...">...</repository_summary>
  <directory_tree><![CDATA[...]]></directory_tree>
  <artifact_manifest total_count="..." total_bytes="...">
    <artifact path="checkpoints/best.pt" type="checkpoint" size_bytes="432013312" size_human="412.0 MB" warning="" />
  </artifact_manifest>
  <condensed_experiment_results>
    <experiment_log path="runs/exp01/metrics.csv" kind="tabular" total_rows="500" condensed="true" progress_key="epoch">
      <metric_extrema>
        <metric name="val_loss" direction="MIN" best_value="0.1842" best_at="epoch=42" />
      </metric_extrema>
      <condensed_content><![CDATA[...]]></condensed_content>
      <anomaly_alert total_rows="0" />
    </experiment_log>
  </condensed_experiment_results>
  <code_and_config_files>
    <file path="models/backbone.py" category="CORE_CODE" action="KEPT" language="python" packed_tokens="640"><![CDATA[...]]></file>
  </code_and_config_files>
</paperpack>
```

- **XML 转义安全规则**：所有 XML 属性值严格经过 `xml.sax.saxutils.escape(..., {'"': '&quot;'})` 转义；所有代码、目录树与日志正文统一包裹在 `<![CDATA[...]]>` 内，若正文中天然包含子串 `]]>`，必须拆分为 `]]]]><![CDATA[>`，确保生成的 XML 100% 可通过标准 `xml.etree.ElementTree.fromstring` 校验。

#### C. 第 6 段落内部文件的确定性排序规则

为保证跨机器重复打包输出字节级一致（Reproducible Builds），`Code & Config Files` 内按当前 Profile 的阅读优先级分组，同组内严格按 `rel_posix_path` UTF-8 字典序升序排列：
- `paper`：`README*` $\rightarrow$ `.tex` $\rightarrow$ `.bib` $\rightarrow$ 实验配置文件 $\rightarrow$ `CORE_CODE` $\rightarrow$ `BOILERPLATE_CODE`
- `debug`：环境依赖清单 $\rightarrow$ 实验配置文件 $\rightarrow$ `CORE_CODE` $\rightarrow$ `BOILERPLATE_CODE` $\rightarrow$ `README*` $\rightarrow$ `.tex`/`.bib` 元数据摘要
- `full`：`README*` $\rightarrow$ 环境与实验配置文件 $\rightarrow$ `CORE_CODE` $\rightarrow$ `BOILERPLATE_CODE` $\rightarrow$ `.tex` $\rightarrow$ `.bib`
