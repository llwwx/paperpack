"""Stage 1 core unit and end-to-end integration tests for `paperpack`."""

from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from paperpack.cli import app, execute_pack
from paperpack.models import FileCategory, OutputFormat, PackConfig
from paperpack.renderers.writer import compute_markdown_fence
from paperpack.sanitizer import Sanitizer
from paperpack.scanner import scan_repository
from paperpack.token_counter import HeuristicTokenCounter, get_token_counter

runner = CliRunner()


def _create_dir_link_or_junction(link_path: Path, target_dir: Path) -> bool:
    """Create a directory symlink, falling back to a Windows NTFS junction if unprivileged."""
    try:
        os.symlink(target_dir, link_path, target_is_directory=True)
        return True
    except OSError:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(target_dir), str(link_path))
            return True
        return False


# ---------------------------------------------------------------------------
# 1. HARD_IGNORE in-place pruning, .gitignore, external symlinks & self-output
# ---------------------------------------------------------------------------


def test_hard_ignore_pruning_gitignore_symlinks_and_self_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "ml_repo"
    repo.mkdir()

    # HARD_IGNORE directories that must be pruned in-place and never entered by os.walk
    for ignored_dir in (".git", "__pycache__", ".venv", "node_modules"):
        d = repo / ignored_dir / "deep_nested"
        d.mkdir(parents=True)
        (d / "should_never_be_walked.py").write_text("SECRET = 1\n", encoding="utf-8")

    # .gitignore rules (directory rule + wildcard + negation)
    (repo / ".gitignore").write_text(
        "# Ignore scratch outputs and temp files\n"
        "ignored_runs/\n"
        "*.tmp\n"
        "!keep_me.tmp\n",
        encoding="utf-8",
    )
    (repo / "ignored_runs").mkdir()
    (repo / "ignored_runs" / "metrics.csv").write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
    (repo / "drop.tmp").write_text("temporary noise\n", encoding="utf-8")
    (repo / "keep_me.tmp").write_text("negated keep\n", encoding="utf-8")

    # Valid research source file
    (repo / "models").mkdir()
    (repo / "models" / "vit.py").write_text(
        "class TinyViT:\n    def forward(self, x):\n        return x\n",
        encoding="utf-8",
    )

    # Pre-existing `-o` output bundle inside repo (self-cannibalization trap)
    output_bundle = repo / "context.md"
    output_bundle.write_text("CANARY_OLD_OUTPUT_MUST_NOT_BE_SCANNED\n", encoding="utf-8")
    (repo / "paperpack_paper.md").write_text("CANARY_DEFAULT_BUNDLE\n", encoding="utf-8")

    # External directory outside repo + cyclic link back to repo root
    outside_dir = tmp_path / "outside_secret_vault"
    outside_dir.mkdir()
    (outside_dir / "leaked_credentials.py").write_text("LEAK = 'top_secret'\n", encoding="utf-8")

    ext_link = repo / "linked_external"
    created_ext = _create_dir_link_or_junction(ext_link, outside_dir)
    cycle_link = repo / "models" / "cycle_root"
    created_cycle = _create_dir_link_or_junction(cycle_link, repo)

    # Spy on os.walk to prove HARD_IGNORE dirs are pruned in-place without descending into them
    visited_roots: list[Path] = []
    real_os_walk = os.walk

    def _spy_walk(*args, **kwargs):  # type: ignore[no-untyped-def]
        for root_str, dirs, files in real_os_walk(*args, **kwargs):
            visited_roots.append(Path(root_str).resolve())
            yield root_str, dirs, files

    monkeypatch.setattr(os, "walk", _spy_walk)

    cfg = PackConfig(repo_path=repo, output_path=output_bundle)
    scan_res = scan_repository(cfg)
    rel_paths = {sf.rel_path for sf in scan_res.scanned_files}

    # Verify valid files kept and .gitignore respected
    assert "models/vit.py" in rel_paths
    assert "keep_me.tmp" in rel_paths
    assert "drop.tmp" not in rel_paths
    assert "ignored_runs/metrics.csv" not in rel_paths

    # Verify output bundle self-exclusion
    assert "context.md" not in rel_paths
    assert "paperpack_paper.md" not in rel_paths

    # Verify HARD_IGNORE directories were pruned at top level and never entered
    visited_parts = {part for p in visited_roots for part in p.relative_to(repo.resolve()).parts}
    for forbidden in (".git", "__pycache__", ".venv", "node_modules"):
        assert forbidden not in visited_parts

    # Verify external & cyclic directory links were skipped and never traversed
    assert not any("leaked_credentials.py" in p for p in rel_paths)
    if created_ext:
        assert "linked_external" in scan_res.skipped_symlinks
    if created_cycle:
        assert "models/cycle_root" in scan_res.skipped_symlinks


# ---------------------------------------------------------------------------
# 2. Null-byte disguised binary detection & >15 artifact aggregation
# ---------------------------------------------------------------------------


def test_disguised_binary_detection_and_artifact_manifest_aggregation(tmp_path: Path) -> None:
    repo = tmp_path / "vision_exp"
    (repo / "data" / "patches").mkdir(parents=True)
    (repo / "checkpoints").mkdir()

    # Disguised binary files: `.txt` and extensionless file containing `\x00` within first 8 KB
    (repo / "disguised_notes.txt").write_bytes(b" fake text header\n\x00\xff\xfe\x10binary_payload")
    (repo / "cuda_runner").write_bytes(b"\x7fELF\x02\x01\x01\x00compiled_elf_binary")

    # 25 `.npy` dataset slices in the same directory (> 15 threshold -> must aggregate into 1 group)
    for idx in range(25):
        (repo / "data" / "patches" / f"slice_{idx:03d}.npy").write_bytes(b"\x93NUMPY" + b"\x00" * 122)

    # Priority model weights (.pt, .safetensors) -> must be listed individually at top of manifest
    (repo / "checkpoints" / "best_epoch42.pt").write_bytes(b"PK\x03\x04" + b"W" * 2048)
    (repo / "checkpoints" / "empty_corrupt.ckpt").write_bytes(b"")

    cfg = PackConfig(repo_path=repo, output_format=OutputFormat.MD)
    result = execute_pack(cfg)

    by_path = {sf.rel_path: sf for sf in result.scanned_files}
    assert by_path["disguised_notes.txt"].category == FileCategory.BINARY_ARTIFACT
    assert by_path["disguised_notes.txt"].is_binary is True
    assert by_path["disguised_notes.txt"].raw_text is None

    assert by_path["cuda_runner"].category == FileCategory.BINARY_ARTIFACT
    assert by_path["cuda_runner"].raw_text is None

    # Check aggregation: 25 `.npy` collapsed into 1 ArtifactGroup
    assert len(result.aggregated_artifacts) == 1
    npy_group = result.aggregated_artifacts[0]
    assert npy_group.pattern_display == "data/patches/*.npy"
    assert npy_group.file_count == 25
    assert "data/patches/*.npy (25 files," in npy_group.summary_line

    # Check priority model weights listed individually first
    ind_paths = [a.rel_path for a in result.individual_artifacts]
    assert ind_paths[:2] == ["checkpoints/best_epoch42.pt", "checkpoints/empty_corrupt.ckpt"]
    assert "disguised_notes.txt" in ind_paths
    assert "cuda_runner" in ind_paths

    # Ensure rendered Markdown has aggregated summary and does NOT spam 25 individual slice lines
    md = result.rendered_output
    assert "data/patches/*.npy (25 files," in md
    assert "slice_000.npy" not in md
    assert "`checkpoints/best_epoch42.pt`" in md
    assert "WARNING: empty artifact (0 B)" in md


# ---------------------------------------------------------------------------
# 3. Sanitizer positive redactions & zero false-positive guarantees
# ---------------------------------------------------------------------------


def test_sanitizer_positive_redactions_and_negative_preservation(tmp_path: Path) -> None:
    project_root = tmp_path / "my_blind_submission"
    project_root.mkdir()

    sanitizer = Sanitizer(repo_root=project_root, enabled=True)

    raw_sample = "\n".join(
        [
            # Positive targets (must be sanitized)
            f'traceback_file = "{project_root}\\models\\vit.py"',
            f'posix_proj = "{project_root.as_posix()}/configs/base.yaml"',
            r'win_back = "D:\A0-reserch\secret_lab\dataset\train.pt"',
            'win_fwd = "E:/exp/2026_ablation/log.txt"',
            r'win_user = "C:\Users\alice_phd\Desktop\notes.md"',
            'unix_user = "/home/zhangsan/experiments/run1"',
            'autodl_dir = "/root/autodl-tmp/imagenet1k/train"',
            'autodl_fs = "/autodl-fs/checkpoints/last.ckpt"',
            'cluster_dir = "/scratch/group_cv/raw_patches"',
            'openai_key = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456"',
            'hf_tok = "hf_abcdefghijklmnopqrstuvwxyz123456"',
            'gh_tok = "ghp_1234567890abcdefghijklmnopqrstuv"',
            'aws_id = "AKIAIOSFODNN7EXAMPLE"',
            'password = "UltraSecretLabPass!2026"',
            'ddp_master = "tcp://192.168.10.45:29500"',
            'remote_api = "http://47.104.88.19:8000/v1/infer"',
            'ssh_cmd = "ssh root@8.8.8.8 -p 22"',
            # Negative targets (MUST NOT be damaged!)
            'rel_import = "models/backbone/vit.py"',
            'rel_workspace = "src/workspace/attention.py"',
            'paper_repo = "https://github.com/facebookresearch/mae"',
            'file_uri = "file:///shared/spec/schema.json"',
            'local_debug = "http://127.0.0.1:8080/health"',
            'bind_all = "0.0.0.0"',
            'dep_pin = "torch==2.4.1.0"',
            'npm_ver = "pkg@1.2.3.4"',
            'tag_ver = "v1.2.3.4"',
            'bare_ver = "2.4.0.1"',
            'paper_sec = "See Section 3.2.1.4 and 3.2.1.4 for ablation details."',
            'pad_token = "<pad>"',
            'max_tokens = 4096',
        ]
    )

    cleaned, stats = sanitizer.sanitize(raw_sample)

    # Positive assertions: zero sensitive literals remain
    assert str(project_root) not in cleaned
    assert project_root.as_posix() not in cleaned
    assert "[PROJECT_ROOT]\\models\\vit.py" in cleaned
    assert "[PROJECT_ROOT]/configs/base.yaml" in cleaned

    assert ("A0-" + "reserch") not in cleaned
    assert "E:/exp" not in cleaned
    assert "[LOCAL_PATH]" in cleaned

    assert "alice_phd" not in cleaned
    assert "zhangsan" not in cleaned
    assert "[USER_HOME]" in cleaned

    assert "/root/autodl-tmp" not in cleaned
    assert "/autodl-fs" not in cleaned
    assert "/scratch" not in cleaned
    assert "[COMPUTE_MOUNT]/imagenet1k/train" in cleaned
    assert "[COMPUTE_MOUNT]/checkpoints/last.ckpt" in cleaned

    assert "sk-proj-" not in cleaned
    assert "hf_abcdef" not in cleaned
    assert "ghp_12345" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "UltraSecretLabPass!2026" not in cleaned
    assert "[REDACTED_SECRET]" in cleaned

    assert "192.168.10.45" not in cleaned
    assert "47.104.88.19" not in cleaned
    assert "8.8.8.8" not in cleaned
    assert "tcp://[REDACTED_IP]:29500" in cleaned
    assert "http://[REDACTED_IP]:8000/v1/infer" in cleaned
    assert 'ssh_cmd = "ssh root@[REDACTED_IP] -p 22"' in cleaned

    assert stats.secrets_redacted >= 5
    assert stats.project_root_redacted == 2
    assert stats.compute_mounts_redacted == 3
    assert stats.user_homes_redacted == 2
    assert stats.local_paths_redacted == 2
    assert stats.ips_redacted == 3

    # Negative assertions: zero false positives on repo paths, URLs, loopback, versions & NLP tokens
    assert 'rel_import = "models/backbone/vit.py"' in cleaned
    assert 'rel_workspace = "src/workspace/attention.py"' in cleaned
    assert 'paper_repo = "https://github.com/facebookresearch/mae"' in cleaned
    assert 'file_uri = "file:///shared/spec/schema.json"' in cleaned
    assert 'local_debug = "http://127.0.0.1:8080/health"' in cleaned
    assert 'bind_all = "0.0.0.0"' in cleaned
    assert 'dep_pin = "torch==2.4.1.0"' in cleaned
    assert 'npm_ver = "pkg@1.2.3.4"' in cleaned
    assert 'tag_ver = "v1.2.3.4"' in cleaned
    assert 'bare_ver = "2.4.0.1"' in cleaned
    assert 'paper_sec = "See Section 3.2.1.4 and 3.2.1.4 for ablation details."' in cleaned
    assert 'pad_token = "<pad>"' in cleaned
    assert "max_tokens = 4096" in cleaned

    # `--no-sanitize` bypass check
    disabled = Sanitizer(repo_root=project_root, enabled=False)
    untouched, zero_stats = disabled.sanitize(raw_sample)
    assert untouched == raw_sample
    assert zero_stats.total == 0


# ---------------------------------------------------------------------------
# 4. Dynamic Markdown backtick fence & XML ElementTree well-formedness
# ---------------------------------------------------------------------------


def test_markdown_dynamic_backtick_fence_and_xml_well_formedness(tmp_path: Path) -> None:
    repo = tmp_path / "tricky_syntax_repo"
    (repo / "models").mkdir(parents=True)
    (repo / "logs").mkdir()

    readme_with_fences = (
        "# Reproduction Guide\n\n"
        "Run training via:\n"
        "```bash\n"
        "python train.py --lr 1e-4\n"
        "```\n"
    )
    (repo / "README.md").write_text(readme_with_fences, encoding="utf-8")

    tricky_code = (
        '"""Model inheriting <nn.Module> with tricky XML & CDATA tokens."""\n\n'
        "class CustomBlock:  # inherits <nn.Module> & BaseLayer\n"
        "    def check(self, a: int, b: int) -> bool:\n"
        '        marker = "cdata_end_token_]]>_inside_code"\n'
        "        return (a < b) & (b > 0) and len(marker) > 0\n"
    )
    (repo / "models" / "block.py").write_text(tricky_code, encoding="utf-8")

    # Include ANSI ESC control character `\x1b` in log to verify XML 1.0 illegal-char scrubbing
    (repo / "logs" / "train.log").write_text(
        "\x1b[32mINFO\x1b[0m epoch=1 loss=0.42 <ok> & stable\n",
        encoding="utf-8",
    )

    assert compute_markdown_fence(readme_with_fences) == "````"

    # A. Markdown Verification
    md_res = execute_pack(PackConfig(repo_path=repo, output_format=OutputFormat.MD))
    md_out = md_res.rendered_output

    # Verify strict 6-section ordering
    section_headers = [
        "## 1. AI Context Guide",
        "## 2. Repository Summary & Token Report",
        "## 3. Directory Tree",
        "## 4. Artifact Manifest",
        "## 5. Condensed Experiment Results",
        "## 6. Code & Config Files",
    ]
    positions = [md_out.index(h) for h in section_headers]
    assert positions == sorted(positions)

    # Verify README.md containing ```bash...``` is enclosed in 4-backtick fences (````markdown ... ````)
    assert "````markdown\n" in md_out
    assert re.search(r"````markdown\n# Reproduction Guide.*?```bash.*?```\n````", md_out, re.DOTALL) is not None

    # B. XML Verification via stdlib `xml.etree.ElementTree.fromstring`
    xml_res = execute_pack(PackConfig(repo_path=repo, output_format=OutputFormat.XML))
    xml_out = xml_res.rendered_output

    root_elem = ET.fromstring(xml_out)
    assert root_elem.tag == "paperpack"
    child_tags = [child.tag for child in root_elem]
    assert child_tags == [
        "ai_context_guide",
        "repository_summary",
        "directory_tree",
        "artifact_manifest",
        "condensed_experiment_results",
        "code_and_config_files",
    ]

    code_section = root_elem.find("code_and_config_files")
    assert code_section is not None
    files_by_path = {el.attrib["path"]: (el.text or "") for el in code_section.findall("file")}
    assert "<nn.Module> & BaseLayer" in files_by_path["models/block.py"]
    assert "cdata_end_token_]]>_inside_code" in files_by_path["models/block.py"]
    assert "(a < b) & (b > 0)" in files_by_path["models/block.py"]


# ---------------------------------------------------------------------------
# 5. Offline token counter & CLI `--dry-run` / `-o context.md` end-to-end
# ---------------------------------------------------------------------------


def test_offline_token_counter_and_cli_end_to_end(tmp_path: Path) -> None:
    counter = get_token_counter(prefer_tiktoken=True)
    heuristic = HeuristicTokenCounter()
    sample = "def compute_loss(pred, target): # 计算交叉熵损失\n    return (pred - target) ** 2\n"
    assert heuristic.count(sample) > 10
    assert counter.count(sample) > 10
    assert heuristic.count("") == 0

    repo = tmp_path / "cli_exp"
    (repo / "models").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "runs").mkdir()

    (repo / "models" / "net.py").write_text(
        'API_KEY = "sk-proj-SecretKeyValue1234567890abcd"\n'
        "class Net:\n"
        "    def forward(self, x):\n"
        "        return x * 2\n",
        encoding="utf-8",
    )
    (repo / "configs" / "exp.yaml").write_text(
        "data_root: /root/autodl-tmp/cifar10\nlr: 0.001\n",
        encoding="utf-8",
    )
    (repo / "runs" / "metrics.csv").write_text("epoch,val_loss\n1,0.82\n2,0.41\n", encoding="utf-8")

    # 1. `--dry-run` must return exit code 0, print report, and NOT create any file on disk
    dry_target = tmp_path / "should_not_exist.md"
    dry_res = runner.invoke(app, [str(repo), "-o", str(dry_target), "--dry-run"])
    assert dry_res.exit_code == 0, dry_res.output
    assert "DRY-RUN" in dry_res.output
    assert not dry_target.exists()

    # 2. `-o context.md` inside `repo` itself: writes file and resists self-inclusion on rerun
    out_md = repo / "context.md"
    run1 = runner.invoke(app, [str(repo), "-o", str(out_md)])
    assert run1.exit_code == 0, run1.output
    assert out_md.is_file()
    content1 = out_md.read_text(encoding="utf-8")
    assert "## 1. AI Context Guide" in content1
    assert "[REDACTED_SECRET]" in content1
    assert "sk-proj-SecretKeyValue" not in content1
    assert "[COMPUTE_MOUNT]/cifar10" in content1
    assert "### `context.md`" not in content1

    # Rerun writing to the same `-o` inside `repo`: output must remain deterministic & self-excluded
    run2 = runner.invoke(app, [str(repo), "-o", str(out_md)])
    assert run2.exit_code == 0, run2.output
    content2 = out_md.read_text(encoding="utf-8")
    assert "### `context.md`" not in content2
    assert content1 == content2

    # 3. XML CLI output mode verification
    out_xml = tmp_path / "bundle.xml"
    run_xml = runner.invoke(app, [str(repo), "-o", str(out_xml), "--format", "xml"])
    assert run_xml.exit_code == 0, run_xml.output
    parsed_xml = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert parsed_xml.tag == "paperpack"


# ---------------------------------------------------------------------------
# 6. Encoding fallbacks, single-file OOM cap, include/exclude & token budget
# ---------------------------------------------------------------------------


def test_encoding_fallbacks_size_cap_filters_and_budget(tmp_path: Path) -> None:
    repo = tmp_path / "edge_repo"
    (repo / "runs").mkdir(parents=True)
    (repo / "utils").mkdir()
    (repo / "models").mkdir()

    (repo / ".gitignore").write_text("runs/\n", encoding="utf-8")
    (repo / "runs" / "ablation.csv").write_text("epoch,acc\n1,0.91\n", encoding="utf-8")
    (repo / "runs" / "skip.csv").write_text("epoch,acc\n1,0.10\n", encoding="utf-8")

    # UTF-8 with BOM + Latin-1 `±` (\xb1) non-UTF8 scientific table text
    (repo / "models" / "bom_model.py").write_bytes(
        b"\xef\xbb\xbfclass BomModel:\n    def forward(self, x):\n        return x\n"
    )
    (repo / "latin1_table.tex").write_bytes(b"% Accuracy: 94.2 \xb1 0.3%\n\\begin{tabular}{cc}\\end{tabular}\n")

    # Oversized boilerplate text file to verify safe read cap & token budget eviction
    (repo / "utils" / "huge_helper.py").write_text(
        "def helper():\n    pass\n" * 400,
        encoding="utf-8",
    )

    # `--include` penetrates `.gitignore` (`runs/**`), while `--exclude` still vetoes `runs/skip.csv`
    cfg = PackConfig(
        repo_path=repo,
        include_patterns=("runs/**", "models/**", "latin1_table.tex", "utils/**"),
        exclude_patterns=("runs/skip.csv",),
        max_file_read_bytes=1024,
        max_tokens=550,
    )
    res = execute_pack(cfg)
    scanned_by_path = {sf.rel_path: sf for sf in res.scanned_files}

    assert "runs/ablation.csv" in scanned_by_path
    assert "runs/skip.csv" not in scanned_by_path
    assert scanned_by_path["models/bom_model.py"].encoding_used == "utf-8-sig"
    assert not (scanned_by_path["models/bom_model.py"].raw_text or "").startswith("\ufeff")
    assert scanned_by_path["latin1_table.tex"].encoding_used == "latin-1"
    assert scanned_by_path["utils/huge_helper.py"].was_size_truncated is True
    assert res.token_report.budget_exceeded is True

    # CLI validation checks (`--version` -> 0, `--max-tokens 100` -> 2, missing path -> 2)
    ver_res = runner.invoke(app, ["--version"])
    assert ver_res.exit_code == 0
    assert "paperpack 0.1.0" in ver_res.output

    bad_budget = runner.invoke(app, [str(repo), "--max-tokens", "100", "--dry-run"])
    assert bad_budget.exit_code == 2

    missing_repo = runner.invoke(app, [str(tmp_path / "does_not_exist"), "--dry-run"])
    assert missing_repo.exit_code == 2



@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
def test_scanner_skips_named_pipe(tmp_path, monkeypatch):
    from paperpack import scanner
    fifo = tmp_path / "blocking.py"
    os.mkfifo(fifo)
    (tmp_path / "source.py").write_text("x = 1\n", encoding="utf-8")
    original = scanner._read_or_sniff_file

    def guarded_read(path, **kwargs):
        assert path != fifo, "scanner must never open a FIFO"
        return original(path, **kwargs)

    monkeypatch.setattr(scanner, "_read_or_sniff_file", guarded_read)
    result = scan_repository(PackConfig(repo_path=tmp_path))
    assert {f.rel_path for f in result.scanned_files} == {"source.py"}
