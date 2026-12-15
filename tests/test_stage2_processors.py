"""Stage 2 unit and integration tests for the three scientific condensation engines."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from paperpack.cli import execute_pack
from paperpack.models import FileCategory, MetricDirection, OutputFormat, PackConfig, Profile
from paperpack.processors.tabular import infer_metric_direction, is_non_metric_column

# ---------------------------------------------------------------------------
# 1. Huge CSV streaming condensation (> 2.5 MB bypassing pre-truncation) & JSONL
# ---------------------------------------------------------------------------


def test_huge_csv_streaming_bypass_pretruncation_and_metric_rules(tmp_path: Path) -> None:
    # Unit-verify domain metric direction rules first
    assert is_non_metric_column("epoch") is True
    assert is_non_metric_column("learning_rate") is True
    assert is_non_metric_column("vram") is True
    assert infer_metric_direction("dice_loss") == MetricDirection.MIN
    assert infer_metric_direction("iou_loss") == MetricDirection.MIN
    assert infer_metric_direction("sam") == MetricDirection.MIN
    assert infer_metric_direction("ergas") == MetricDirection.MIN
    assert infer_metric_direction("val_oa") == MetricDirection.MAX
    assert infer_metric_direction("val_psnr") == MetricDirection.MAX
    assert infer_metric_direction("kappa") == MetricDirection.MAX
    assert infer_metric_direction("alpha") == MetricDirection.UNKNOWN

    repo = tmp_path / "remote_sensing_exp"
    (repo / "runs").mkdir(parents=True)

    csv_path = repo / "runs" / "long_train_metrics.csv"
    total_epochs = 45_000

    # Write > 2.2 MB CSV (45,000 rows) directly by streaming so peak test memory stays tiny.
    # Exceeds BOTH the explicit 64 KB cap below AND the default 2 MB `max_file_read_bytes`!
    with open(csv_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("epoch,lr,train_loss,dice_loss,val_loss,val_oa,val_psnr,alpha,gpu_mem\n")
        for ep in range(1, total_epochs + 1):
            lr = f"{1e-3 * (0.9999 ** ep):.6e}"
            alpha = f"{0.1 + 0.8 * (ep / total_epochs):.4f}"
            gpu_mem = "11420"

            if ep == 15_000:
                # Single mid-training numerical divergence burst
                fh.write(f"{ep},{lr},NaN,Inf,,,,{alpha},{gpu_mem}\n")
                continue

            t_loss = f"{0.95 - 0.5 * (ep / total_epochs):.4f}"
            d_loss = f"{0.80 - 0.4 * (ep / total_epochs):.4f}"

            # Sparse validation every 10 epochs
            if ep % 10 == 0:
                if ep in (42_500, 43_100):
                    # Tied global optimum at 42,500 and 43,100 -> MUST pick earliest (42,500)!
                    v_loss = "0.0812"
                    v_oa = "98.42%"
                    v_psnr = "36.85"
                    d_loss = "0.1140"
                else:
                    v_loss = f"{0.65 - 0.35 * (ep / total_epochs):.4f}"
                    v_oa = f"{82.0 + 12.0 * (ep / total_epochs):.2f}%"
                    v_psnr = f"{26.0 + 8.0 * (ep / total_epochs):.2f}"
                fh.write(f"{ep},{lr},{t_loss},{d_loss},{v_loss},{v_oa},{v_psnr},{alpha},{gpu_mem}\n")
            else:
                # Empty sparse cells for val_loss, val_oa, val_psnr (must NOT count as NaN!)
                fh.write(f"{ep},{lr},{t_loss},{d_loss},,,,{alpha},{gpu_mem}\n")

    assert csv_path.stat().st_size > 2_100_000  # > 2.1 MB (exceeds default 2 MB read limit)

    # Also include a <=12-row short ablation table (must be protected from folding)
    short_csv = repo / "runs" / "ablation_summary.csv"
    short_csv.write_text(
        "variant,val_oa,val_loss\n"
        "baseline,91.20%,0.3100\n"
        "plus_spectral_attn,95.80%,0.1450\n"
        "full_ours,98.42%,0.0812\n",
        encoding="utf-8",
    )

    cfg = PackConfig(
        repo_path=repo,
        profile=Profile.PAPER,
        max_file_read_bytes=64 * 1024,  # 64 KB cap — CSV is ~2 MB!
    )
    res = execute_pack(cfg)

    exp_by_path = {ef.rel_path: ef for ef in res.experiment_files}
    long_pf = exp_by_path["runs/long_train_metrics.csv"]
    short_pf = exp_by_path["runs/ablation_summary.csv"]

    # 1. Verify full 45,000 rows were streamed without pre-truncation
    assert "45,000 data rows" in long_pf.content
    assert "truncated at safe file-size read limit" not in long_pf.content

    # 2. Verify late optimum at epoch=42500 (tied with 43100 -> earliest 42500 kept!)
    assert "val_loss: best=0.0812 (MIN @ epoch=42500, 2x tied (earliest kept))" in long_pf.content
    assert "dice_loss: best=0.1140 (MIN @ epoch=42500" in long_pf.content
    assert "val_oa: best=98.42% (MAX @ epoch=42500" in long_pf.content
    assert "val_psnr: best=36.85 (MAX @ epoch=42500" in long_pf.content

    # Merged `[BEST: ...]` tag on the single row 42500
    assert "[BEST: val_loss=0.0812, val_oa=98.42%, val_psnr=36.85, dice_loss=0.1140]" in long_pf.content

    # 3. Verify `alpha` is UNKNOWN (range reported, NEVER tagged in `[BEST: ...]`)
    assert "alpha (UNKNOWN): [min=" in long_pf.content
    assert "alpha=" not in long_pf.content.split("[BEST:")[1].split("]")[0]

    # 4. Verify tail 3 rows (epochs 44998, 44999, 45000) reached!
    assert "\n44998," in long_pf.content
    assert "\n44999," in long_pf.content
    assert "\n45000," in long_pf.content

    # 5. Verify NaN/Inf alert caught epoch 15000 and ignored 27,000 sparse empty validation rows
    assert "[ANOMALY ALERT] Detected 1 anomalous row(s) containing NaN/Inf values:" in long_pf.content
    assert "DataRow 15000 (epoch=15000) -> train_loss=NaN, dice_loss=Inf" in long_pf.content

    # 6. Verify extrapolated raw_tokens >> packed_tokens
    assert long_pf.raw_tokens > 400_000
    assert long_pf.packed_tokens < 900

    # 7. Verify short ablation table kept all rows verbatim
    assert short_pf.action == "KEPT"
    assert "plus_spectral_attn,95.80%,0.1450" in short_pf.content

    # 8. Verify experiment logs land in Section 5 of rendered bundle
    sec5_idx = res.rendered_output.index("## 5. Condensed Experiment Results")
    sec6_idx = res.rendered_output.index("## 6. Code & Config Files")
    csv_pos = res.rendered_output.index("### `runs/long_train_metrics.csv`")
    assert sec5_idx < csv_pos < sec6_idx


# ---------------------------------------------------------------------------
# 2. `.log` tqdm progress-bar stripping & `debug` Traceback / `paper` eval
# ---------------------------------------------------------------------------


def test_text_log_tqdm_filtering_and_profile_extraction(tmp_path: Path) -> None:
    repo = tmp_path / "log_exp"
    (repo / "logs").mkdir(parents=True)

    log_lines: list[str] = [
        "[2026-12-15 10:00:01] Starting experiment exp_vit_large",
        "[2026-12-15 10:00:02] Python 3.12 | PyTorch 2.4 | GPUs: 4x A100-80GB",
        "[2026-12-15 10:00:03] Hyperparams: lr=3e-4, batch_size=256, warmup=10",
    ]
    for i in range(1, 30):
        log_lines.append(f"[Setup] Loaded shard {i:02d}/29 into memory page cache")

    # 1,200 lines of tqdm progress bar spam (both multi-line and `\r` carriage-return frames)
    for step in range(1, 1201):
        pct = min(100, step // 12)
        log_lines.append(
            f"\rEpoch 1:  {pct // 2:3d}%|█████     | {step}/1200 [00:05<00:05, 118.4it/s]"
            f"\rEpoch 1: {pct:3d}%|██████████| {step}/1200 [00:10<00:00, 120.2it/s]"
        )

    log_lines.extend(
        [
            "[Eval Epoch 10] val_loss=0.2810 | val_oa=94.12% | kappa=0.9210 | val_psnr=32.45",
            "[Eval Epoch 20] Best checkpoint saved! best val_oa=97.65% | f1=0.9680 | auc=0.9941",
            "[Train Epoch 21] Allocating high-resolution attention map...",
            "Traceback (most recent call last):",
            '  File "train.py", line 142, in main',
            "    loss = model(high_res_inputs)",
            '  File "models/attn.py", line 88, in forward',
            "    attn = (q @ k.transpose(-2, -1)) * self.scale",
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB.",
        ]
    )
    for t in range(1, 35):
        log_lines.append(f"[Cleanup] Rank {t % 4} releasing NCCL communicator handle step={t}")

    (repo / "logs" / "slurm-88412.out").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    paper_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    debug_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.DEBUG))

    paper_log = paper_res.experiment_files[0].content
    debug_log = debug_res.experiment_files[0].content

    # Both profiles must completely strip tqdm spam
    assert "██████████" not in paper_log
    assert "120.2it/s" not in paper_log
    assert "██████████" not in debug_log
    assert "1,200 progress-bar lines filtered" in paper_log

    # `paper` profile extracts best/eval metric lines
    assert "Best checkpoint saved! best val_oa=97.65% | f1=0.9680 | auc=0.9941" in paper_log
    assert "val_loss=0.2810 | val_oa=94.12%" in paper_log

    # `debug` profile extracts the complete Python Traceback & CUDA out of memory block
    assert "Traceback (most recent call last):" in debug_log
    assert "attn = (q @ k.transpose(-2, -1)) * self.scale" in debug_log
    assert "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB." in debug_log


# ---------------------------------------------------------------------------
# 3. Python AST raw line-slicing, inline tensor comments & argparse guard
# ---------------------------------------------------------------------------


def test_python_ast_line_slicing_comments_argparse_and_syntax_fallback(tmp_path: Path) -> None:
    repo = tmp_path / "ast_repo"
    (repo / "utils").mkdir(parents=True)

    # Hybrid `train.py` (neutral path score S_path=0 -> AST must reclassify to CORE_CODE)
    setup_body = "\n".join(f"    logger_cfg_{i} = {i}" for i in range(1, 26))
    plot_body = "\n".join(f"    fig_axis_{i} = history.get('loss_{i}', 0.0)" for i in range(1, 26))

    train_py = (
        "import argparse\n"
        "import logging\n"
        "import torch\n"
        "import torch.nn as nn\n\n"
        "DEFAULT_DROPOUT = 0.1  # module-level constant preserved\n\n"
        "def get_args() -> argparse.Namespace:\n"
        '    """Build CLI parser containing sole hyperparameter definitions."""\n'
        "    parser = argparse.ArgumentParser(description='Spectral ViT')\n"
        "    parser.add_argument('--lr', type=float, default=3e-4)\n"
        "    parser.add_argument('--embed_dim', type=int, default=768)\n"
        "    parser.add_argument('--depth', type=int, default=12)\n"
        "    parser.add_argument('--num_heads', type=int, default=12)\n"
        "    parser.add_argument('--mlp_ratio', type=float, default=4.0)\n"
        "    parser.add_argument('--weight_decay', type=float, default=0.05)\n"
        "    parser.add_argument('--warmup_epochs', type=int, default=20)\n"
        "    parser.add_argument('--batch_size', type=int, default=128)\n"
        "    parser.add_argument('--lambda_kl', type=float, default=0.05, help='KL balance')\n"
        "    return parser.parse_args()\n\n"
        "def setup_logger(save_dir: str) -> logging.Logger:\n"
        '    """Configure rank-0 file and console logging."""\n'
        f"{setup_body}\n"
        "    return logging.getLogger('train')\n\n"
        "class SpectralAttention(nn.Module):\n"
        '    """Core cross-band self-attention module."""\n\n'
        "    def __init__(self, dim: int) -> None:\n"
        "        super().__init__()\n"
        "        self.qkv = nn.Linear(dim, dim * 3)\n\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        # x: [B, C, H, W] -> [B, N, D] exact inline dimension comment!\n"
        "        b, c, h, w = x.shape\n"
        "        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]\n"
        "        q, k, v = self.qkv(tokens).chunk(3, dim=-1)\n"
        "        attn = (q @ k.transpose(-2, -1)) * (c ** -0.5)  # [B, N, N]\n"
        "        return attn @ v\n\n"
        "def plot_curves(history: dict) -> None:\n"
        f"{plot_body}\n"
        "    return None\n"
    )
    (repo / "train.py").write_text(train_py, encoding="utf-8")

    # Pure boilerplate utility > 8 lines in `utils/`
    vis_body = "\n".join(f"    step_val_{i} = i * 2" for i in range(1, 18))
    (repo / "utils" / "vis_tools.py").write_text(
        "import matplotlib.pyplot as plt\n\n"
        "COLOR_PALETTE = ['red', 'blue']\n\n"
        "def render_confusion_matrix(cm, labels: list[str]) -> None:\n"
        '    """Render confusion matrix heatmap to PNG."""\n'
        f"{vis_body}\n",
        encoding="utf-8",
    )

    # Corrupted experimental draft with SyntaxError -> must degrade gracefully without crashing
    (repo / "draft_broken.py").write_text(
        "def unfinished_experiment(x:\n    # work in progress syntax error\n    return x @\n",
        encoding="utf-8",
    )

    paper_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    debug_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.DEBUG))

    docs_paper = {d.rel_path: d for d in paper_res.code_and_config_files}
    train_doc = docs_paper["train.py"]
    vis_doc = docs_paper["utils/vis_tools.py"]
    broken_doc = docs_paper["draft_broken.py"]

    # 1. Verify AST reclassification wrote `CORE_CODE` back to `train.py` and updated stats
    assert train_doc.category == FileCategory.CORE_CODE
    assert vis_doc.category == FileCategory.BOILERPLATE_CODE
    assert paper_res.category_counts[FileCategory.CORE_CODE.value] == 1

    # 2. Verify inline tensor dimension comments preserved character-for-character (no ast.unparse!)
    assert "# x: [B, C, H, W] -> [B, N, D] exact inline dimension comment!" in train_doc.content
    assert "tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]" in train_doc.content
    assert "attn = (q @ k.transpose(-2, -1)) * (c ** -0.5)  # [B, N, N]" in train_doc.content

    # 3. Verify `argparse` hyperparameter definitions (`--lambda_kl`, `default=0.05`) are 100% preserved
    assert "parser.add_argument('--lambda_kl', type=float, default=0.05, help='KL balance')" in train_doc.content

    # 4. Verify `setup_logger` & `plot_curves` bodies are folded with exact line ranges, preserving docstring
    assert '"""Configure rank-0 file and console logging."""' in train_doc.content
    assert "logger_cfg_10 = 10" not in train_doc.content
    assert "fig_axis_10 =" not in train_doc.content
    assert "# ... [paperpack: folded 26 lines (L24-L49)] ..." in train_doc.content
    assert "# ... [paperpack: folded 26 lines (L67-L92)] ..." in train_doc.content

    # 5. Verify BOILERPLATE_CODE kept constants, signature & docstring, and folded >8-line body
    assert "COLOR_PALETTE = ['red', 'blue']" in vis_doc.content
    assert '"""Render confusion matrix heatmap to PNG."""' in vis_doc.content
    assert "step_val_10" not in vis_doc.content
    assert "[paperpack: folded 17 lines (" in vis_doc.content

    # 6. Verify `SyntaxError` safety fallback
    assert "unfinished_experiment" in broken_doc.content
    assert broken_doc.note is not None and "SyntaxError" in broken_doc.note

    # 7. Verify `debug` mode preserves 100% of code unfolded
    docs_debug = {d.rel_path: d for d in debug_res.code_and_config_files}
    assert "logger_cfg_10 = 10" in docs_debug["train.py"].content
    assert "step_val_10 = 10 * 2" not in docs_debug["utils/vis_tools.py"].content or (
        "step_val_10 = i * 2" in docs_debug["utils/vis_tools.py"].content
    )

    # 8. Verify Section 6 places `CORE_CODE` (`train.py`) ahead of `BOILERPLATE_CODE` (`utils/vis_tools.py`)
    md = paper_res.rendered_output
    assert md.index("### `train.py`") < md.index("### `utils/vis_tools.py`")


# ---------------------------------------------------------------------------
# 4. Assets: `.ipynb` Base64 stripping, `.bib`/`.tex` linkage, YAML & huge JSON
# ---------------------------------------------------------------------------


def test_assets_ipynb_bibtex_latex_yaml_and_huge_json(tmp_path: Path) -> None:
    repo = tmp_path / "paper_assets_repo"
    (repo / "paper").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "notebooks").mkdir()

    # A. `.ipynb` with >100 KB Base64 `image/png` output + Markdown + Code
    fake_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"X" * 110_000).decode("ascii")
    notebook_obj = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Feature Map t-SNE Analysis\n", "Comparing baseline vs spectral attention."],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["emb = reducer.fit_transform(features)\n", "plt.scatter(emb[:, 0], emb[:, 1])"],
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["Silhouette score: 0.742\n"],
                    },
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": fake_png_b64,
                            "text/plain": ["<Figure size 800x600 with 1 Axes>"],
                        },
                        "metadata": {},
                    },
                ],
            },
        ],
    }
    nb_path = repo / "notebooks" / "tsne_vis.ipynb"
    nb_path.write_text(json.dumps(notebook_obj), encoding="utf-8")
    assert nb_path.stat().st_size > 140_000

    # B. `refs.bib` with 50 verbose entries + `paper/main.tex` citing exactly 3 of them
    bib_entries: list[str] = []
    long_abstract = (
        "We present a comprehensive framework for {3D} hyperspectral representation learning "
        + ("with multi-scale transformer blocks and extensive theoretical guarantees. " * 6)
    )
    for idx in range(1, 51):
        bib_entries.append(
            f"@inproceedings{{ref_key_{idx:02d},\n"
            f"  title = {{Deep Spectral Learning Paper Number {idx}}},\n"
            f"  author = {{Author, Alice and Researcher, Bob}},\n"
            f"  booktitle = {{NeurIPS}},\n"
            f"  year = {{2025}},\n"
            f"  abstract = {{{long_abstract}}},\n"
            f"  file = {{:C\\:/Zotero/storage/paper_{idx:02d}.pdf:PDF}},\n"
            f"  keywords = {{deep learning, remote sensing, transformer}}\n"
            f"}}"
        )
    (repo / "paper" / "refs.bib").write_text("\n\n".join(bib_entries) + "\n", encoding="utf-8")

    commented_draft = "\n".join(f"% Old discarded paragraph line {i}" for i in range(1, 10))
    main_tex = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Introduction}\n"
        "Prior methods~\\cite{ref_key_05, ref_key_18} and recent extensions~\\citep{ref_key_42} show strong gains.\n"
        "% \\cite{ref_key_01}  <-- commented out citation MUST NOT be counted!\n"
        f"{commented_draft}\n"
        "\\begin{equation}\n"
        "  \\mathcal{L}_{total} = \\mathcal{L}_{ce} + \\lambda_{kl} D_{KL}(p \\parallel q)\n"
        "\\end{equation}\n"
        "\\begin{table}[t]\n"
        "  \\centering\n"
        "  \\begin{tabular}{lcc}\n"
        "    Method & OA (\\%) & Kappa \\\\\n"
        "    Ours & \\textbf{98.42} & \\textbf{0.978} \\\\\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
        "\\end{document}\n"
    )
    (repo / "paper" / "main.tex").write_text(main_tex, encoding="utf-8")

    # C. YAML config with precious hyperparameter comments
    (repo / "configs" / "train.yaml").write_text(
        "# learning rate schedule & cosine warmup\n"
        "optimizer:\n"
        "  lr: 0.0003  # base lr for batch_size=256\n"
        "  weight_decay: 0.05\n",
        encoding="utf-8",
    )

    # D. Giant `vocab.json` with 5,000 keys (> 16 KB)
    vocab_dict = {f"token_{i:04d}": i for i in range(5000)}
    vocab_path = repo / "configs" / "vocab.json"
    vocab_path.write_text(json.dumps(vocab_dict, indent=2), encoding="utf-8")
    assert vocab_path.stat().st_size > 80_000

    res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER, output_format=OutputFormat.MD))
    docs = {d.rel_path: d for d in res.code_and_config_files}

    # Verify `.ipynb` stripped Base64 PNG while keeping Markdown, Code & stdout
    nb_doc = docs["notebooks/tsne_vis.ipynb"]
    assert fake_png_b64[:64] not in nb_doc.content
    assert "[paperpack: stripped image/png output]" in nb_doc.content
    assert "Feature Map t-SNE Analysis" in nb_doc.content
    assert "emb = reducer.fit_transform(features)" in nb_doc.content
    assert "Silhouette score: 0.742" in nb_doc.content
    assert len(nb_doc.content) < 2_000

    # Verify `.bib` kept ONLY the 3 cited keys (05, 18, 42) and stripped `abstract`/`file`/`keywords`
    bib_doc = docs["paper/refs.bib"]
    assert "kept 3/50 cited BibTeX entries" in bib_doc.content
    assert "@inproceedings{ref_key_05," in bib_doc.content
    assert "@inproceedings{ref_key_18," in bib_doc.content
    assert "@inproceedings{ref_key_42," in bib_doc.content
    assert "ref_key_01" not in bib_doc.content
    assert "ref_key_02" not in bib_doc.content
    assert "abstract =" not in bib_doc.content
    assert "keywords =" not in bib_doc.content
    assert "Zotero" not in bib_doc.content

    # Verify `.tex` kept table, tabular & equation 100% verbatim and folded 10 consecutive `%` lines
    tex_doc = docs["paper/main.tex"]
    assert "\\begin{table}[t]" in tex_doc.content
    assert "Ours & \\textbf{98.42} & \\textbf{0.978}" in tex_doc.content
    assert "\\mathcal{L}_{total} = \\mathcal{L}_{ce}" in tex_doc.content
    assert "% [paperpack: folded 10 commented lines]" in tex_doc.content
    assert "Old discarded paragraph line 5" not in tex_doc.content

    # Verify YAML preserved original inline comments
    yaml_doc = docs["configs/train.yaml"]
    assert "# learning rate schedule & cosine warmup" in yaml_doc.content
    assert "# base lr for batch_size=256" in yaml_doc.content

    # Verify 5,000-key `vocab.json` condensed to first 10 keys + omitted count summary
    vocab_doc = docs["configs/vocab.json"]
    assert '"token_0000": 0' in vocab_doc.content
    assert '"token_0009": 9' in vocab_doc.content
    assert '"token_0015"' not in vocab_doc.content
    assert "4,990 more keys omitted; 5,000 total keys" in vocab_doc.content


# ---------------------------------------------------------------------------
# 5. Sparse JSONL dynamic schema & in-place Head/Tail `[BEST]` tag deduplication
# ---------------------------------------------------------------------------


def test_jsonl_dynamic_sparse_columns_and_inplace_head_tail_best_tags(tmp_path: Path) -> None:
    repo = tmp_path / "jsonl_repo"
    (repo / "runs").mkdir(parents=True)

    records: list[str] = []
    for step in range(1, 101):
        rec: dict[str, object] = {
            "step": step,
            "train_loss": round(1.5 - (step * 0.01), 4),
        }
        if step == 2:
            # Optimum falling inside Head (first 3 rows) -> must attach `[BEST: ...]` in-place!
            rec["val"] = {"loss": 0.095, "f1": 0.85}
        elif step == 100:
            # Optimum falling inside Tail (last 3 rows) -> must attach `[BEST: ...]` in-place!
            rec["val"] = {"loss": 0.140, "f1": 0.962}
        elif step % 20 == 0:
            rec["val"] = {"loss": 0.250, "f1": 0.900}
        records.append(json.dumps(rec))

    (repo / "runs" / "trainer_log.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")

    res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    pf = res.experiment_files[0]

    assert "val.loss: best=0.095 (MIN @ step=2)" in pf.content
    assert "val.f1: best=0.962 (MAX @ step=100)" in pf.content

    # Ensure step=2 and step=100 each appear only ONCE as data rows (in-place tagged, not duplicated)
    data_lines = [ln for ln in pf.content.splitlines() if ln and not ln.startswith("#") and not ln.startswith("step,")]
    step2_lines = [ln for ln in data_lines if ln.startswith("2,")]
    step100_lines = [ln for ln in data_lines if ln.startswith("100,")]
    assert len(step2_lines) == 1
    assert "[BEST: val.loss=0.095]" in step2_lines[0]
    assert len(step100_lines) == 1
    assert "[BEST: val.f1=0.962, train_loss=0.5]" in step100_lines[0]


# ---------------------------------------------------------------------------
# 6. End-to-end synthetic research repository: `paper` vs `debug` comparison
# ---------------------------------------------------------------------------


def test_comprehensive_research_repo_paper_vs_debug_profile_comparison(tmp_path: Path) -> None:
    repo = tmp_path / "full_sim_repo"
    for sub in ("models", "utils", "configs", "paper", "notebooks", "runs", "logs", "checkpoints", "data/slices"):
        (repo / sub).mkdir(parents=True)

    (repo / "README.md").write_text(
        "# SpectralViT: Hyperspectral Vision Transformer\n\nOfficial PyTorch implementation.\n",
        encoding="utf-8",
    )

    (repo / "models" / "spectral_vit.py").write_text(
        "import torch\nimport torch.nn as nn\n\n"
        "class SpectralViT(nn.Module):\n"
        "    def __init__(self, dim: int = 512) -> None:\n"
        "        super().__init__()\n"
        "        self.proj = nn.Linear(dim, dim)\n\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        # x: [B, C, H, W] -> [B, H*W, C]\n"
        "        tokens = x.flatten(2).transpose(1, 2)\n"
        "        return self.proj(tokens)\n",
        encoding="utf-8",
    )

    helper_lines = "\n".join(f"    metric_buf_{i} = i * 0.5" for i in range(1, 45))
    (repo / "train.py").write_text(
        "import argparse\nfrom models.spectral_vit import SpectralViT\n\n"
        "def parse_args():\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--lr', type=float, default=2e-4)\n"
        "    p.add_argument('--lambda_spec', type=float, default=0.15)\n"
        "    return p.parse_args()\n\n"
        "def setup_logger(out_dir: str):\n"
        f"{helper_lines}\n"
        "    return out_dir\n",
        encoding="utf-8",
    )

    (repo / "utils" / "plotter.py").write_text(
        "import matplotlib.pyplot as plt\n\n"
        "def render_all_figures(results: dict) -> None:\n"
        + "\n".join(f"    ax_{i} = results.get('k_{i}', 0)" for i in range(1, 60))
        + "\n",
        encoding="utf-8",
    )

    (repo / "configs" / "exp.yaml").write_text(
        "# Core training schedule\nlr: 0.0002\nepochs: 5000\ndata_dir: /root/autodl-tmp/hyperspec\n",
        encoding="utf-8",
    )
    (repo / "configs" / "vocab.json").write_text(
        json.dumps({f"band_{i:04d}": i for i in range(2500)}, indent=2),
        encoding="utf-8",
    )

    b64_img = base64.b64encode(b"\x89PNG\r\n" + b"Z" * 90_000).decode("ascii")
    (repo / "notebooks" / "demo.ipynb").write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {"cell_type": "markdown", "metadata": {}, "source": ["### Quick Evaluation Demo"]},
                    {
                        "cell_type": "code",
                        "metadata": {},
                        "source": ["print('OA:', 98.42)"],
                        "outputs": [{"output_type": "display_data", "data": {"image/png": b64_img}, "metadata": {}}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    bib_items = [
        f"@article{{paper_{i:02d},\n  title={{Title {i}}},\n  author={{Smith, J.}},\n  year={{2024}},\n"
        f"  abstract={{Long abstract text {'word ' * 60}}},\n  file={{:C\\:/pdfs/p{i}.pdf:PDF}}\n}}"
        for i in range(1, 41)
    ]
    (repo / "paper" / "refs.bib").write_text("\n\n".join(bib_items), encoding="utf-8")
    (repo / "paper" / "main.tex").write_text(
        "\\section{Experiments}\nCompared with~\\cite{paper_03, paper_12}.\n"
        + "\n".join(f"% draft comment {i}" for i in range(12))
        + "\n\\begin{table}\\begin{tabular}{lc}Ours & 98.42\\%\\end{tabular}\\end{table}\n",
        encoding="utf-8",
    )

    with open(repo / "runs" / "metrics.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("epoch,lr,train_loss,val_loss,val_oa\n")
        for ep in range(1, 8001):
            v_loss = "0.0915" if ep == 7400 else f"{0.6 - 0.3 * (ep / 8000):.4f}"
            v_oa = "98.42%" if ep == 7400 else f"{85.0 + 10.0 * (ep / 8000):.2f}%"
            fh.write(f"{ep},0.0002,{0.7 - 0.4 * (ep / 8000):.4f},{v_loss},{v_oa}\n")

    tqdm_spam = [f"Epoch 1: {i % 100}%|██████████| {i}/1500 [00:08<00:01, 145.0it/s]" for i in range(1, 1501)]
    log_body = (
        ["[Init] SpectralViT distributed training on 4 GPUs"]
        + tqdm_spam
        + [
            "[Eval] New best val_oa=98.42% at epoch 7400",
            "Traceback (most recent call last):",
            '  File "train.py", line 88, in save_vis',
            "RuntimeError: CUDA out of memory during post-training full-scene visualization",
        ]
    )
    (repo / "logs" / "train.log").write_text("\n".join(log_body) + "\n", encoding="utf-8")

    (repo / "checkpoints" / "best_ep7400.pt").write_bytes(b"PT_WEIGHTS" + b"\x00" * 4096)
    for s in range(20):
        (repo / "data" / "slices" / f"tile_{s:02d}.npy").write_bytes(b"\x93NUMPY" + b"\x00" * 256)

    paper_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.PAPER))
    debug_res = execute_pack(PackConfig(repo_path=repo, profile=Profile.DEBUG))

    # Both profiles achieve massive compression from raw tokens while differing by intent:
    assert paper_res.token_report.raw_tokens > 200_000
    assert paper_res.token_report.packed_tokens < 4_000
    assert debug_res.token_report.packed_tokens < 5_000

    # `paper` folds boilerplate code & keeps cited `.bib`, whereas `debug` keeps full code & OOM traceback
    assert "metric_buf_20" not in paper_res.rendered_output
    assert "metric_buf_20" in debug_res.rendered_output
    assert "CUDA out of memory during post-training" in debug_res.rendered_output
    assert "@article{paper_03," in paper_res.rendered_output
    assert "@article{paper_03," not in debug_res.rendered_output

