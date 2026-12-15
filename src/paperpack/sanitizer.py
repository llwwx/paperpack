"""Multi-stage deterministic regex sanitizer for paths, cluster mounts, IPs, and secrets."""

from __future__ import annotations

import re
from pathlib import Path

from paperpack.models import SanitizeStats

PLACEHOLDER_SECRET = "[REDACTED_SECRET]"
PLACEHOLDER_PROJECT_ROOT = "[PROJECT_ROOT]"
PLACEHOLDER_COMPUTE_MOUNT = "[COMPUTE_MOUNT]"
PLACEHOLDER_USER_HOME = "[USER_HOME]"
PLACEHOLDER_LOCAL_PATH = "[LOCAL_PATH]"
PLACEHOLDER_IP = "[REDACTED_IP]"

# 1a. Standalone well-known token prefixes (OpenAI, Anthropic, GitHub, HuggingFace, GitLab, PyPI, Slack, AWS)
_PREFIX_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|ant-(?:api\d+-)?|live-|test-)?[A-Za-z0-9_\-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|glpat-[A-Za-z0-9_\-]{16,}"
    r"|pypi-[A-Za-z0-9_\-]{24,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{16,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r")\b"
)

# 1b. Credentials embedded in URLs: `scheme://user:password@host`
_URI_CREDENTIAL_RE = re.compile(
    r"((?:[A-Za-z][A-Za-z0-9+.\-]*://)[^/\s:@\"'`]+:)"
    r"([^/\s@\"'`]{4,})"
    r"(@)"
)

# 1c. Explicit secret/key/token/password assignments (`key = "val"`, `key: "val"`, `KEY=val`)
_KV_SECRET_RE = re.compile(
    r"(?i)"
    r"([\"']?\b(?P<key>[A-Za-z0-9_]*?"
    r"(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token"
    r"|bearer[_-]?token|hf[_-]?token|github[_-]?token|wandb[_-]?(?:api[_-]?)?key"
    r"|token|password|passwd|pwd)"
    r")\b[\"']?\s*[:=]\s*)"
    r"(?P<quote>[\"'`]?)"
    r"(?P<val>[^\s\"'`,;#\r\n)\]}\u3000-\u303f\uff00-\uffef]{6,})"
    r"(?P=quote)"
)

# NLP / tokenizer hyperparameter keys that end with `token` and must NOT be mistaken for credentials
_NON_SECRET_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "pad_token",
        "eos_token",
        "bos_token",
        "unk_token",
        "cls_token",
        "sep_token",
        "mask_token",
        "special_token",
        "additional_special_tokens",
        "max_tokens",
        "max_new_tokens",
        "min_tokens",
        "num_tokens",
        "total_tokens",
        "n_tokens",
    }
)

_SAFE_VALUE_LITERALS: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "true",
        "false",
        "changeme",
        "your_api_key",
        "your_token",
        "your_token_here",
        "replace_me",
        "[redacted_secret]",
    }
)

# 3a. Cloud & HPC compute platform mounts (anchored to path start, never matching mid-path or URL paths)
_COMPUTE_MOUNT_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-/\\])"
    r"/(?:"
    r"root/autodl-(?:tmp|fs|pub|nas)"
    r"|autodl-(?:fs|tmp|pub|nas)"
    r"|hy-tmp"
    r"|workspace"
    r"|scratch"
    r"|lustre"
    r"|gpfs"
    r"|cfs"
    r"|kaggle/(?:input|working)"
    r"|content/drive/MyDrive"
    r")"
    r"(?=/|[\"'`\s,;:)\]}<>\u3000-\u303f\uff00-\uffef]|$)"
)

# 3b. Windows & Unix system user home directories (`C:\Users\<name>`, `C:/Users/<name>`, `/home/<name>`, `/Users/<name>`, `/root`)
_WIN_USER_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_/\\])"
    r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[^\\/\s\"'`:;|<>?*,\r\n)\]}\u3000-\u303f\uff00-\uffef]+",
    re.IGNORECASE,
)

_UNIX_USER_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-/\\])"
    r"/(?:"
    r"(?:home|Users)/[^\\/\s\"'`:;|<>?*,\r\n)\]}\u3000-\u303f\uff00-\uffef]+"
    r"|root(?=/|[\"'`\s,;:)\]}<>\u3000-\u303f\uff00-\uffef]|$)"
    r")"
)

# 4. Remaining Windows drive-letter absolute paths (`D:\...`, `D:\\...`, `E:/...`) & UNC shares
# Strictly avoids `http://`, `https://`, `file://`, `s3://`, etc., and stops cleanly at Markdown backticks & CJK delimiters
_WIN_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_/\\])"
    r"[A-Za-z]:(?!(?://))"
    r"(?:\\\\|\\|/)"
    r"[^\s\"'`:;|<>?*,\r\n)\]}\u3000-\u303f\uff00-\uffef]+"
)

_UNC_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/\\])"
    r"\\\\[A-Za-z0-9_.\-]+\\[A-Za-z0-9_.\-$]+"
    r"(?:\\[^\s\"'`:;|<>?*,\r\n)\]}\u3000-\u303f\uff00-\uffef]+)*"
)

# 5. Four-octet candidate pattern for context-aware IPv4 inspection
_IPV4_CANDIDATE_RE = re.compile(
    r"(?<![0-9.])"
    r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})"
    r"(?![0-9.])"
)

_VERSION_OR_SECTION_PREFIX_RE = re.compile(
    r"(?i)(?:"
    r"(?:==|>=|<=|~=|!=|===|[vV])$"
    r"|(?:\b(?:version|ver|release|torch|torchvision|torchaudio|cuda|cudnn|nccl|python|pip|gcc|cmake"
    r"|section|sec|chapter|chap|figure|fig|table|tab|appendix|eq)\.?[\s:=~vV]*)$"
    r"|(?:^\s*#{1,6}\s+)$"
    r")"
)

_NETWORK_CONTEXT_BEFORE_RE = re.compile(
    r"(?i)(?:"
    r"://(?:[^/\s@]+@)?$"
    r"|\b(?:ssh|scp|sftp|rsync)\b[^\r\n]{0,32}@$"
    r"|\b(?:ip|host|hostname|addr|address|master_addr|server|endpoint|proxy|gateway|dns|node_ip"
    r"|url|uri|connect|bind|listen|ssh|scp|rsync|curl|wget|ping|http|https|tcp|udp)\b[^\r\n]{0,24}$"
    r")"
)

_NETWORK_CONTEXT_AFTER_RE = re.compile(
    r"^(?:"
    r":\d{2,5}\b"
    r"|/(?:[89]|[12]\d|3[0-2])\b"
    r")"
)


def _is_non_secret_kv(key_raw: str, val_raw: str, quote_raw: str) -> bool:
    key_lower = key_raw.lower()
    if key_lower in _NON_SECRET_TOKEN_KEYS or key_lower.endswith(
        ("_pad_token", "_eos_token", "_bos_token", "_unk_token", "_max_tokens")
    ):
        return True

    val_lower = val_raw.strip().lower()
    if val_lower in _SAFE_VALUE_LITERALS:
        return True
    if val_raw.startswith(("${", "$", "os.environ", "os.getenv", "env.", "args.", "cfg.", "config.")):
        return True
    if val_raw.startswith("<") and val_raw.endswith(">"):
        return True
    if val_raw.startswith("[") and val_raw.endswith("]"):
        return True
    # Unquoted pure numbers or function calls are hyperparameters/code expressions, not secrets
    if not quote_raw and (
        re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", val_lower) is not None
        or "(" in val_raw
    ):
        return True
    return False


def _is_private_or_special_routable_ipv4(o1: int, o2: int) -> bool:
    if o1 == 10:
        return True
    if o1 == 172 and 16 <= o2 <= 31:
        return True
    if o1 == 192 and o2 == 168:
        return True
    if o1 == 100 and 64 <= o2 <= 127:
        return True
    if o1 == 169 and o2 == 254:
        return True
    return False


def _should_redact_ipv4(full_text: str, match: re.Match[str]) -> bool:
    """Return True only if the 4-octet match is a genuine non-loopback IPv4 in network context."""
    octets_str = (match.group(1), match.group(2), match.group(3), match.group(4))
    # Reject leading zeroes like `01.02.03.04`
    for part in octets_str:
        if len(part) > 1 and part.startswith("0"):
            return False

    o1, o2, o3, o4 = (int(part) for part in octets_str)
    if any(v > 255 for v in (o1, o2, o3, o4)):
        return False

    # Preserve loopback (`127.0.0.0/8`), unspecified (`0.0.0.0`), and broadcast (`255.255.255.255`)
    if o1 == 127 or (o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0):
        return False
    if o1 == 255 and o2 == 255 and o3 == 255:
        return False

    start, end = match.span()
    line_start = full_text.rfind("\n", 0, start) + 1
    before_on_line = full_text[line_start:start]
    after_slice = full_text[end : min(len(full_text), end + 16)]

    # Never redact package versions (`torch==2.4.1.0`, `v1.2.3.4`) or paper section headings (`3.2.1.4`)
    if _VERSION_OR_SECTION_PREFIX_RE.search(before_on_line):
        return False

    # 1. Standard private / link-local / CGNAT cluster ranges are unambiguously IPs
    if _is_private_or_special_routable_ipv4(o1, o2):
        return True

    # 2. Explicit syntactic network context (`http://...`, `user@...`, `:8080`, `/24`, `host=...`)
    if _NETWORK_CONTEXT_BEFORE_RE.search(before_on_line) or _NETWORK_CONTEXT_AFTER_RE.search(after_slice):
        return True

    # 3. Bare public IPv4 vs small-digit version/section tuples (`2.4.0.1`, `3.2.1.4`):
    # Require non-trivial routable octet magnitudes so bare `2.4.0.1` / `3.2.1.4` are never touched.
    if o1 >= 11 and max(o1, o2, o3, o4) >= 32:
        return True

    return False


def _compile_project_root_regex(repo_root: Path | None) -> re.Pattern[str] | None:
    if repo_root is None:
        return None
    resolved_str = str(repo_root.resolve()).rstrip("\\/")
    if not resolved_str:
        return None

    posix_form = resolved_str.replace("\\", "/")
    win_form = resolved_str.replace("/", "\\")
    escaped_json_form = win_form.replace("\\", "\\\\")

    variants = sorted({escaped_json_form, win_form, posix_form}, key=len, reverse=True)
    joined = "|".join(re.escape(v) for v in variants if v)
    if not joined:
        return None
    # Match exact project root followed by path separator, delimiter, or end-of-string
    pattern = r"(?:" + joined + r")(?=(?:\\\\|\\|/)|[\"'`\s,;:)\]}<>\u3000-\u303f\uff00-\uffef]|$)"
    return re.compile(pattern, re.IGNORECASE)


class Sanitizer:
    """Configurable multi-stage regex sanitizer for research repositories."""

    def __init__(self, repo_root: Path | None = None, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._project_root_re = _compile_project_root_regex(repo_root)

    def sanitize(self, text: str) -> tuple[str, SanitizeStats]:
        """Sanitize `text` and return `(sanitized_text, stats)`."""
        stats = SanitizeStats()
        if not self.enabled or not text:
            return (text, stats)

        current = text

        # Stage a) Secrets & API Tokens -> `[REDACTED_SECRET]`
        def _replace_uri_cred(m: re.Match[str]) -> str:
            if m.group(2) == PLACEHOLDER_SECRET:
                return m.group(0)
            stats.secrets_redacted += 1
            return f"{m.group(1)}{PLACEHOLDER_SECRET}{m.group(3)}"

        current = _URI_CREDENTIAL_RE.sub(_replace_uri_cred, current)

        current, prefix_count = _PREFIX_SECRET_RE.subn(PLACEHOLDER_SECRET, current)
        stats.secrets_redacted += prefix_count

        def _replace_kv_secret(m: re.Match[str]) -> str:
            key_name = m.group("key")
            val = m.group("val")
            quote = m.group("quote")
            if _is_non_secret_kv(key_name, val, quote):
                return m.group(0)
            stats.secrets_redacted += 1
            return f"{m.group(1)}{quote}{PLACEHOLDER_SECRET}{quote}"

        current = _KV_SECRET_RE.sub(_replace_kv_secret, current)

        # Stage b) Current repository absolute path -> `[PROJECT_ROOT]`
        if self._project_root_re is not None:
            current, root_count = self._project_root_re.subn(PLACEHOLDER_PROJECT_ROOT, current)
            stats.project_root_redacted += root_count

        # Stage c) Compute platform mounts & system user home directories
        current, mount_count = _COMPUTE_MOUNT_RE.subn(PLACEHOLDER_COMPUTE_MOUNT, current)
        stats.compute_mounts_redacted += mount_count

        current, win_home_count = _WIN_USER_HOME_RE.subn(PLACEHOLDER_USER_HOME, current)
        current, unix_home_count = _UNIX_USER_HOME_RE.subn(PLACEHOLDER_USER_HOME, current)
        stats.user_homes_redacted += win_home_count + unix_home_count

        # Stage d) Remaining local drive absolute paths & UNC paths -> `[LOCAL_PATH]`
        current, win_local_count = _WIN_LOCAL_PATH_RE.subn(PLACEHOLDER_LOCAL_PATH, current)
        current, unc_local_count = _UNC_LOCAL_PATH_RE.subn(PLACEHOLDER_LOCAL_PATH, current)
        stats.local_paths_redacted += win_local_count + unc_local_count

        # Stage e) Non-loopback IPv4 addresses in genuine network contexts -> `[REDACTED_IP]`
        snapshot_for_ip = current

        def _replace_ipv4(m: re.Match[str]) -> str:
            if _should_redact_ipv4(snapshot_for_ip, m):
                stats.ips_redacted += 1
                return PLACEHOLDER_IP
            return m.group(0)

        current = _IPV4_CANDIDATE_RE.sub(_replace_ipv4, current)

        return (current, stats)
