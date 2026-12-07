#!/usr/bin/env python3
"""Stdlib-only training run discovery, log parser, and standalone HTTP server."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import glob
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import statistics
import struct
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse


HEAD_BYTES = 64 * 1024
TAIL_BYTES = 2 * 1024 * 1024
LIVE_THRESHOLD_S = 600.0
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "external",
    ".pytest_cache",
    "build",
    "dist",
    ".mypy_cache",
    "checkpoints",
    "data",
    "cache",
    "results",
    "docs",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
PR_URL_RE = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+")
CLEANUP_RE = re.compile(r"Cleanup starting \(rc=(\d+),\s*succeeded=(\d+),\s*elapsed=(\d+)s\)")
EVAL_PAIR_RE = re.compile(r"([A-Za-z0-9_.-]+)=([+-]?[0-9]+(?:\.[0-9]+)?)%")

# Combo multi-repo runner markers (colab_combo_nb.py)
COMBO_LAUNCH_RE = re.compile(r"\[combo\]\s+Launching\s+(?:\(sequential\)\s+)?([A-Za-z0-9_-]+)\s*->")
COMBO_DONE_RE = re.compile(r"\[combo\]\s+Finished\s+([A-Za-z0-9_-]+)\s+\(exit=(\d+),\s*elapsed=([0-9.]+)m\)")
COMBO_HB_RE = re.compile(r"\[combo:hb\]\s+(.+)$")

# Galcon Gen 6 / 6.5 Multi-Wave Colab (galcon/gen6_train.py + notebooks/train_gen6_colab.ipynb)
G6_WAVE_RE = re.compile(
    r"={5,}\s*WAVE\s+v(\d+)\s+\((\d+)/(\d+)\)\s*\|\s*elapsed=([0-9.]+)h/([0-9.]+)h\s*"
    r"\|\s*work=([0-9.]+)/([0-9.]+)\s*\|\s*PR gate=([0-9.]+)/([0-9.]+)"
)
G6_COLLECT_RE = re.compile(
    r"\[gen6 collect\]\s+(\d+)g\s+\(oracle\s+(\d+)-(\d+)-(\d+)\s+([0-9.]+)%"
    r"(?:,\s*win_only=(True|False))?\)\s*->\s*([\d,]+)\s+samples.*?in\s+([0-9.]+)s"
)
G6_BC_EP_RE = re.compile(
    r"\[(main|open)\s+ep\s+(\d+)/(\d+)\]\s+tr=([0-9.]+)\s+\(tgt=([0-9.]+)\s+sel=([0-9.]+)\s+wdl=([0-9.]+)"
    r"(?:\s+kl=([0-9.]+))?\)\s+val=([0-9.]+)(?:\s+val_pol=([0-9.]+))?\s+tgt_acc=\s*([0-9.]+)%"
)
G6_EI_GATE_RE = re.compile(
    r"\[ei gate\]\s+(ACCEPTED|REJECTED)\s+EI\s+\(([0-9.]+)%\s*(?:vs|<)\s*ref\s+([0-9.]+)%"
)
G6_PPO_INIT_RE = re.compile(
    r"\[gen6 ppo\s+0/(\d+)\]\s+device=(\S+)\s+open_lr_scale=([0-9.]+).*?"
    r"(?:eval_sb=(\d+)\s*\|\s*)?INIT greedy_eval=(\d+)-(\d+)-(\d+)\s+\(([0-9.]+)%\)"
)
G6_PPO_ITER_RE = re.compile(
    r"\[gen6 ppo\s+(\d+)/(\d+)\]\s+roll=\s*(\d+)-\s*(\d+)-\s*(\d+)\s+\(ext=\s*([0-9.]+)%\)\s+"
    r"snd=\s*([0-9.]+)\s+rdr=\s*([0-9.]+)\s*\|\s*"
    r"main\(kl=([0-9.]+),cl=([0-9.]+),kl_c=([0-9.]+),lr=([0-9eE.+-]+)\)\s+"
    r"open\(kl=([0-9.]+)\)\s*\|\s*eval=(\d+)-(\d+)-(\d+)\s+\(([0-9.]+)%\)"
    r"(.*?)(?:\s+\(([0-9.]+)s\))?$"
)
G6_EVAL_ROW_RE = re.compile(
    r"^\|\s*`(pure_26r_40k|pure_26r_50k|pure_26nr_40k|pure_16r_40k|search_26r_40k|search_26r_50k)`\s*"
    r"\|\s*\*\*([0-9.]+)\s*±\s*([0-9.]+)\*\*\s*\|\s*#(\d+)/(\d+)\s*\|\s*(\d+-\d+-\d+)\s+\(([0-9.]+)%\)"
)
G6_WAVE_EVAL_HDR_RE = re.compile(r"===\s*Wave\s+v(\d+)\s+Held-Out Results\s+\(([0-9.]+)\s*min\)\s*===")
G6_NOOP_RE = re.compile(r"\[eval\]\s+Skipping redundant.*for v(\d+).*?([0-9.]+)\s*min\)")
G6_PROMO_RE = re.compile(
    r"\*\*\*\s*ADVANCED WORK CHAMPION v(\d+)\s+\([^:]+:\s*pure=([0-9.]+),\s*search=([0-9.]+)\)\s*\*\*\*"
)
G6_GATE_KEEP_RE = re.compile(
    r"\[gate\]\s+Wave\s+v(\d+)\s+kept prior work champion\s+\(pure=([0-9.]+)\s+vs\s+([0-9.]+),\s*"
    r"search=([0-9.]+)\s+vs\s+([0-9.]+),\s*nr=([0-9.]+),\s*s16=([0-9.]+)\)"
)
G6_HEALTH_RE = re.compile(
    r"-\s*\*\*Health flags:\*\*\s*`opening_hole=(True|False)`\s*"
    r"\(`wn t40 prod_d=([+-]?[0-9.]+)`,\s*`wo t30=([+-]?[0-9.]+)`\),\s*"
    r"`midgame_passive=(True|False)`.*?`eval_overfit=(True|False)`,\s*"
    r"`s16_dip=(True|False)`.*?`stagnation=(\d+)`"
)
G6_STEER_RE = re.compile(r"-\s*\*\*Auto-steer decisions:\*\*\s*(.+)")
G6_SUMMARY_ROW_RE = re.compile(
    r"^v(\d+)\s+\[(PR_OPEN|WORK_UP|rejected|noop\w*)\s*\]\s*\|\s*"
    r"pure26=\s*([0-9.]+)\s+\(40k:([0-9.]+)\s+50k:([0-9.]+)\)\s*\|\s*"
    r"search26=\s*([0-9.]+)\s*\|\s*nr26=\s*([0-9.]+)\s*\|\s*s16=\s*([0-9.]+)"
)
G6_END_RE = re.compile(
    r"===\s*Gen 6(?:\.5)? Multi-Wave Summary|\[cap\]\s+Completed\s+\d+/\d+\s+waves|"
    r"\[cap\]\s+Reached\s+[0-9.]+h|\[dials\]\s+pause_after_wave=true"
)
G6_CONFIG_RE = re.compile(r"Workers=(\d+)\s*\|\s*Device=(\S+)\s*\|\s*Batch=(\d+)\s*\|\s*Waves=(\d+)")

# Galcon Gen 7 GPU-Batched PFSP Self-Play (galcon/gen7_train.py + notebooks/train_gen7_colab.ipynb)
G7_BLOCK_RE = re.compile(
    r"={5,}\s*GEN 7 BLOCK\s+(\d+)\s+\((gen7_b(\d+)|\S+)\)\s*\|\s*"
    r"elapsed=([0-9.]+)h/([0-9.]+)h\s*\|\s*best_pure=([0-9.]+)"
)
G7_SP_HDR_RE = re.compile(
    r"\[gen7 selfplay\]\s+L=(\d+)\s+D=(\d+)\s+\(([\d,]+)\s+params\).*?"
    r"envs=(\d+)\s+x\s+(\d+)t.*?bs=(\d+).*?pool=(\d+).*?"
    r"start_iter=(\d+)\s+prior_games=([\d,]+)"
)
G7_IT_RE = re.compile(
    r"\[gen7 it\s+(\d+)\]\s+g=\s*(\d+)\s+\(tot=\s*([\d,]+)\s*\|\s*([0-9.]+)\s+g/m\s*\|\s*([0-9.]+)\s+env-t/s\)\s+"
    r"len=([0-9.]+)\s+snd/t=([0-9.]+)\s+rdr/t=([0-9.]+)\s+pfsp=([0-9.]+)%\((\d+)\)"
    r"(?:\s+anc=(\d+)-(\d+)-(\d+)\(\s*([0-9.]+)%\))?\s*\|\s*"
    r"pol=([+-]?[0-9.]+)\s+val=([0-9.]+)\s+kl=([0-9.]+)\s+cl=([0-9.]+)\s+"
    r"ent=([0-9.]+)/([0-9.]+)\s+lr=([0-9eE.+-]+)\s+\(([0-9.]+)s\+([0-9.]+)s\)"
)
G7_OPEN_RE = re.compile(
    r"\[gen7 open\s+(\d+)/(\d+)\]\s+(\d+)-\s*(\d+)-\s*(\d+)\s+\(\s*([0-9.]+)%\)\s*\|\s*"
    r"n=(\d+)\s+pol=([+-]?[0-9.]+)\s+kl=([0-9.]+)\s+ent=([0-9.]+)/([0-9.]+)\s+\(([0-9.]+)s\)"
)
G7_EVAL_HDR_RE = re.compile(r"===\s*(gen7_b(\d+))\s+Held-Out Results\s+\(([\d,]+)\s+total games\)\s*===")
G7_EVAL_ROW_RE = re.compile(
    r"^\|\s*`(pure_26r_40k|pure_26r_50k|pure_26nr_40k|pure_16r_40k|search_26r_40k|search_26r_50k)`\s*"
    r"\|\s*\*\*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)\*\*\s*\|\s*#(\d+)/(\d+)\s*\|\s*(\d+-\d+-\d+)\s+\(([0-9.]+)%\)"
)
G7_LIVE_EVAL_RE = re.compile(
    r"ours:(gen7_b(\d+))_(pure_26r_40k|pure_26r_50k|pure_26nr_40k|pure_16r_40k|search_26r_40k|search_26r_50k):\s*"
    r"Elo\s+([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)"
)
G7_DIAG_ROW_RE = re.compile(
    r"^\|\s*`arena:(wafflenn|waffleopt)`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*([+-]?\d+)\s*\|\s*([+-]?\d+).*?\|\s*([+-]?\d+)\s*\|"
)
G7_TELEMETRY_RE = re.compile(r"\[telemetry\]\s+Pushed\s+colab_gen7_telemetry\s+\((\S+):\s*([A-Z_]+)\)")
G7_END_RE = re.compile(
    r"===\s*Gen 7 Session Summary|\[stop\]\s+Stopping cleanly after block|"
    r"Notebook finished \(exit=0\)"
)

# AGI-GTOC Multi-Wave GPU Search (gtocx)
GTOC_WAVE_RE = re.compile(
    r"STARTING WAVE\s+v([\d.]+)/(\d+)\s*\((?:next publish slot v\d+,\s*)?seed=(\d+),\s*elapsed=([0-9.]+)h"
)
GTOC_CONTROL_RE = re.compile(r"CONTROL=([0-9.]+)")
GTOC_GATE_RE = re.compile(r"\[WAVE\s+(\d+)\s+GATE\]\s+(\d+)\s+candidate\(s\)\s+passed")
GTOC_PROMO_RE = re.compile(
    r"PROMOTED\s+\[([^\]]+)\]\s+(\S+)\s*\|\s*J300=([0-9.]+)\s*\(([+-][0-9.]+)\s+vs\s+bar\s+([0-9.]+)\)"
    r"(?:\s+J500=([0-9.]+)\(([+-][0-9.]+)\))?"
)
GTOC_PARTNER_RE = re.compile(r"Selected M-2 stacking partner\(s\):.*?\(J300=([0-9.]+)\)")
GTOC_TABLE_ROW_RE = re.compile(
    r"^\s*(?:(\d+)\s+(\S+)\s+)?([A-Z0-9][A-Z0-9_]{6,})\s+([0-9.]{6,8})\s+([+-][0-9.]+)\s+"
    r"([0-9.]{6,8}|-)\s+([+-][0-9.]+|-)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)"
)
GTOC_VERIFIED_RE = re.compile(r"\[VERIFIED\s+#\s*(\d+)\s+([^\]]+)\]\s+dv=([0-9.]+)")
GTOC_BAR_RE = re.compile(r"Final J300 bar:\s*(.+)")
GTOC_DONE_RE = re.compile(
    r"\[WAVE CAP\]\s+Completed\s+(\d+)/(\d+)|===\s*Wave v[\d.]+\s+Overnight Session Summary|"
    r"\[CREDIT CAP\]\s+Elapsed"
)

# Exoplanet GPU Transit Hunt (exoplanet-candidate)
EXO_SHARD_RE = re.compile(
    r"^===\s*\[(\d+)/(\d+)\]\s+(\S+)(?:\s*\(elapsed\s+([0-9.]+)\s*h(?:,\s*free disk\s+([0-9.]+)\s*GiB)?\))?",
    re.MULTILINE,
)
EXO_STAR_RE = re.compile(
    r"^\[(\d+)/(\d+)\]\s+TIC\s+(\d+)\s+(\d+)s\s+P=([0-9.]+)\s+SDE=([0-9.]+)\s+SNR=([0-9.]+)\s+flags=(.*)$",
    re.MULTILINE,
)
EXO_CPU_RE = re.compile(r"CPU threads:\s*(\d+)")
EXO_FIN_RE = re.compile(r"Session finished in\s+([0-9.]+)\s+min(?:\s*\|\s*Disk free:\s*([0-9.]+)\s*/\s*([0-9.]+)\s*GiB)?")
EXO_DONE_RE = re.compile(r"Session finished in\s+[0-9.]+\s+min|All \d+ shard\(s\) completed|Completed all \d+ shard|Total combo wall time:")

# Legacy: Orbit Wars League PPO
OW_PPO_HDR_RE = re.compile(
    r"\[RL-League-PPO\]\s+Loaded\s+(\S+)(?:.*?\|\s*dev=(\S+))?(?:.*?\|\s*iters=(\d+))?"
    r"(?:.*?workers=(\d+))?(?:.*?lr=([0-9eE.+-]+))?"
)
OW_PPO_BASE_RE = re.compile(r"\[Baseline EVAL\((\d+)g\)\]\s+(.+)")
OW_PPO_ITER_RE = re.compile(
    r"^\s*iter\s+(\d+)/(\d+)\s+\(\s*([0-9.]+)s"
    r"(?:\s+\[roll=([0-9.]+)s\s+upd=([0-9.]+)s\])?\)\s*\|\s*"
    r"states=(\d+)\s*\|\s*2P=\s*([0-9.]+)%"
    r"(?:\s*\(sw=(\d+),\s*sp=(\d+)\))?"
    r"(?:\s+4P=\s*([0-9.]+)%\(rk=([0-9.]+)\))?\s*\|\s*"
    r"rew=([+-]?[0-9.]+)\s+kl=([0-9.]+)\s+akl=([0-9.]+)\s+ent=([0-9.]+)\s+vl=([0-9.]+)"
    r"(?:\s+aux=([0-9.]+)%)?"
    r"(?:\s*\|\s*EVAL\((\d+)g\):\s*(.+))?"
)
OW_PPO_DONE_RE = re.compile(r"\[RL-League-PPO\]\s+Saved best ->")

# Legacy: Orbit Wars Soft-KD / 4M Ensemble
SKD_ENS_RE = re.compile(r"\[Ensemble4M\]\s+Device=(\S+)")
SKD_PHASE_RE = re.compile(r"\[(Ensemble4M|SoftKD)\s+(Collect|Label)\]\s+(.+)")
SKD_HDR_RE = re.compile(
    r"\[SoftKD Train\]\s+(.+?)\s*->\s*([0-9.]+[MK])\s+params\s+\(device=([^)]+)\)\s*\|"
    r".*?epochs=(\d+)(?:.*?batch=(\d+))?(?:.*?lr=([0-9eE.+-]+))?"
)
SKD_EP_RE = re.compile(
    r"^\s*ep\s+(\d+)/(\d+)\s+\(\s*([0-9.]+)s,\s*([0-9.]+)s/ep\)\s*\|\s*"
    r"tr_kl=([0-9.]+)\s+val_kl=([0-9.]+)\s*\|\s*"
    r"val_all=\s*([0-9.]+)%\s+val_launch=\s*([0-9.]+)%\s+val_tgt=\s*([0-9.]+)%\s+"
    r"aux_own=\s*([0-9.]+)%\s+vsign=\s*([0-9.]+)%"
)
SKD_EVAL_RE = re.compile(r"\[Ensemble4M Eval\((\d+)g\)\]\s+(.+)")
SKD_DONE_RE = re.compile(r"\[SoftKD Train\]\s+Saved best")

# Legacy: Galcon Gen4 PPO / Supervised
GALCON_PPO_HDR_RE = re.compile(
    r"\[(Galcon[^\]]*PPO[^\]]*)\]\s+Start\s+(\d+)g[^=]*=\s*([0-9.]+)%(?:\s*\(pool=(\d+)\))?"
)
GALCON_PPO_ITER_RE = re.compile(
    r"\[Galcon[^\]]*PPO\]\s+iter\s+(\d+)/(\d+)\s+\(eps=(\d+),\s*([0-9.]+)s"
    r"(?:\s+\[roll=([0-9.]+)s\s+upd=([0-9.]+)s\])?\)\s*\|\s*"
    r"wins=(\d+)/(\d+)\s*\(([^)]*)\)\s*\|\s*states=(\d+)\s*\|\s*pool=(\d+)"
    r"(?:\s*\|\s*val_\d+g=([0-9.]+)%(.*))?"
)
GALCON_RATIO_RE = re.compile(r"(sp|bots|boss)=(\d+)/(\d+)")
GALCON_SUP_EP_RE = re.compile(
    r"^\s*\[([^\]]+)\]\s+ep\s+(\d+)/(\d+)\s+\(\s*([0-9.]+)s\)\s*\|\s*"
    r"val_bce=([0-9.]+)\s+rec=\s*([0-9.]+)%\s+prec=\s*([0-9.]+)%\s+"
    r"aux=\s*([0-9.]+)%\s+vsign=\s*([0-9.]+)%"
)
GALCON_DONE_RE = re.compile(r"\[Galcon[^\]]*(?:Promoted|Saved)\b|Held-Out Multi-Map Gauntlet")

# Generic fallback log line
GEN_STEP_RE = re.compile(
    r"(?:^|\b)(?:epoch|ep|iter|iteration|step)\s*[:=#]?\s*(\d+)(?:\s*/\s*(\d+))?",
    re.IGNORECASE,
)
GEN_KV_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_./-]{0,24})\s*=\s*([+-]?\d+(?:\.\d+)?)(%?)")

# Process-wide file parse cache keyed by (resolved_path, mtime_ns, size)
_FILE_PARSE_CACHE_LOCK = threading.Lock()
_FILE_PARSE_CACHE: Dict[str, Tuple[int, int, List[Dict[str, Any]]]] = {}


def _read_text_bounded(path: Path) -> str:
    """Read small files completely or head+tail slices for large logs."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size <= HEAD_BYTES + TAIL_BYTES:
            return fh.read().decode("utf-8", errors="replace")
        head = fh.read(HEAD_BYTES)
        fh.seek(max(HEAD_BYTES, size - TAIL_BYTES))
        tail = fh.read(TAIL_BYTES)
    nl = tail.find(b"\n")
    if nl != -1:
        tail = tail[nl + 1 :]
    return head.decode("utf-8", errors="replace") + "\n...\n" + tail.decode("utf-8", errors="replace")


def _extract_colab_md_outputs(text: str) -> str:
    """Strip Python source code blocks from colab_log.md, keeping only Output blocks and session headers."""
    out: List[str] = []
    in_py = False
    for raw in text.splitlines():
        s = raw.strip()
        if s == "...":
            in_py = False  # reset fence state across head/tail splice boundary
            continue
        if in_py:
            if s == "```":
                in_py = False
            continue
        if s.startswith("```python") or s.startswith("```bash"):
            in_py = True
            continue
        if s in ("```", "**Output**:") or s.startswith("### Execution ("):
            continue
        out.append(raw)
    return "\n".join(out)


def _detect_gpu_short(text: str) -> str:
    if "Blackwell" in text or "RTX PRO 6000" in text or "gpu-g4-" in text:
        return "G4"
    if "H100" in text or "gpu-h100-" in text:
        return "H100"
    if "A100" in text or "gpu-a100-" in text:
        return "A100"
    if "NVIDIA L4" in text or "gpu-l4-" in text:
        return "L4"
    if "Tesla T4" in text or "gpu-t4-" in text:
        return "T4"
    return ""


def _extract_prs(text: str) -> List[str]:
    seen = set(PR_URL_RE.findall(text))
    return sorted(seen, key=lambda u: int(u.rsplit("/", 1)[-1]))


def _parse_pct_pairs(fragment: str) -> OrderedDict[str, float]:
    out: OrderedDict[str, float] = OrderedDict()
    for key, val in EVAL_PAIR_RE.findall(fragment):
        try:
            out[key] = float(val)
        except ValueError:
            continue
    return out


def _clean_workspace_paths(raw_list: List[str]) -> List[Path]:
    seen = set()
    roots: List[Path] = []
    for item in raw_list:
        for part in item.split(","):
            s = part.strip()
            if not s:
                continue
            if s.startswith("file://"):
                s = unquote(urlparse(s).path)
            p = Path(s).expanduser()
            try:
                rp = p.resolve()
            except OSError:
                continue
            if rp.is_dir() and str(rp) not in seen:
                seen.add(str(rp))
                roots.append(rp)
    return roots


def _run_stem_key(path: Path) -> Optional[str]:
    """Derive a canonical job+timestamp key so live scratch .log deduplicates archived colab_log.md."""
    if path.name == "colab_log.md":
        parent = path.parent.name
        if parent.startswith("colab_"):
            return parent[6:]
        return parent
    m = re.match(r"^(.+_\d{8}_\d{6})\.log$", path.name)
    if m:
        return m.group(1)
    return None


def _discover_sources(app_data: Path, workspace_paths: List[Path], max_age_days: int) -> List[Tuple[Path, str]]:
    """Return candidate (path, source_label) pairs within max_age_days, deduplicating scratch vs archive logs."""
    cutoff = time.time() - max(1, max_age_days) * 86400.0
    found: Dict[str, Tuple[Path, str]] = {}
    live_stems: set[str] = set()

    brain_roots: List[Path] = []
    primary_brain = app_data / "brain"
    if primary_brain.is_dir():
        brain_roots.append(primary_brain)
    else:
        for cand in glob.glob(str(Path.home() / ".gemini" / "*" / "brain")):
            p = Path(cand)
            if p.is_dir():
                brain_roots.append(p)

    # 1. Live Colab job logs in brain/*/scratch/*.log + background task logs + scratch metrics.jsonl + tfevents
    for broot in brain_roots:
        for pat in (
            "*/scratch/*.log",
            "*/.system_generated/tasks/*.log",
            "*/scratch/*metrics*.jsonl",
            "*/scratch/**/events.out.tfevents.*",
        ):
            for m in glob.glob(str(broot / pat), recursive="**" in pat):
                p = Path(m)
                if p.name in ("coordinator.log",):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_mtime >= cutoff and st.st_size > 0:
                    conv_id = p.parts[len(broot.parts)] if len(p.parts) > len(broot.parts) else ""
                    if "events.out.tfevents." in p.name:
                        label = f"tb/{p.parent.name}"
                    elif p.parent.name == "scratch":
                        label = f"colab/{p.name}"
                        stem = _run_stem_key(p)
                        if stem:
                            live_stems.add(stem)
                    else:
                        label = f"{p.name}" + (f" ({conv_id[:8]})" if conv_id else "")
                    found[str(p.resolve())] = (p, label)

    # 2. Fast targeted scan of workspace outputs/colab_*/colab_log.md + shallow metrics.jsonl + tfevents
    jsonl_names = {"metrics.jsonl", "train_metrics.jsonl"}
    tb_dirs_seen: Dict[str, Tuple[float, Path, str]] = {}
    ws_count = 0
    for wroot in workspace_paths:
        # Targeted glob for Colab archive logs at depth 1 or 2 (avoids slow deep os.walk over multi-repo roots)
        for pat in ("outputs/colab_*/colab_log.md", "*/outputs/colab_*/colab_log.md"):
            for m in glob.glob(str(wroot / pat)):
                p = Path(m)
                stem = _run_stem_key(p)
                if stem and stem in live_stems:
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_mtime >= cutoff and st.st_size > 0:
                    found[str(p.resolve())] = (p, f"{p.parents[2].name}/{p.parent.name}")
                    ws_count += 1
                    if ws_count >= 80:
                        break
            if ws_count >= 80:
                break

        # Shallow walk (depth <= 3) for workspace metrics.jsonl and TensorBoard events.out.tfevents.* files
        for cur, dirs, files in os.walk(wroot):
            rel_depth = len(Path(cur).relative_to(wroot).parts) if cur != str(wroot) else 0
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            if rel_depth >= 3:
                dirs[:] = []
            for fname in files:
                if fname in jsonl_names or fname.endswith(".metrics.jsonl"):
                    if rel_depth > 2:
                        continue
                    p = Path(cur) / fname
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_mtime >= cutoff and st.st_size > 0:
                        rel = str(p.relative_to(wroot))
                        found[str(p.resolve())] = (p, f"{wroot.name}/{rel}")
                        ws_count += 1
                        if ws_count >= 80:
                            break
                elif "events.out.tfevents." in fname:
                    p = Path(cur) / fname
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_mtime >= cutoff and st.st_size > 0:
                        dkey = str(p.parent.resolve())
                        rel_dir = str(p.parent.relative_to(wroot))
                        prev = tb_dirs_seen.get(dkey)
                        if prev is None or st.st_mtime > prev[0]:
                            tb_dirs_seen[dkey] = (st.st_mtime, p, f"tb/{wroot.name}/{rel_dir}")
            if ws_count >= 80:
                break
    for _mt, p, lbl in tb_dirs_seen.values():
        found[str(p.resolve())] = (p, lbl)
    return list(found.values())


def _median_step_time(elapsed_points: List[Tuple[int, float]]) -> Optional[float]:
    """Compute seconds-per-step using median of recent consecutive elapsed deltas."""
    deltas: List[float] = []
    for i in range(1, len(elapsed_points)):
        dx = elapsed_points[i][0] - elapsed_points[i - 1][0]
        dt = elapsed_points[i][1] - elapsed_points[i - 1][1]
        if dx > 0 and dt > 0:
            deltas.append(dt / dx)
    if deltas:
        return statistics.median(deltas[-5:])
    if elapsed_points and elapsed_points[-1][0] > 0 and elapsed_points[-1][1] > 0:
        return elapsed_points[-1][1] / elapsed_points[-1][0]
    return None


def _compute_eta_s(
    status: str,
    step: int,
    total_steps: Optional[int],
    elapsed_points: List[Tuple[int, float]],
    age_s: float,
) -> Tuple[Optional[float], Optional[float]]:
    sec_per_step = _median_step_time(elapsed_points)
    if status != "live" or total_steps is None or step <= 0 or step >= total_steps or sec_per_step is None:
        return sec_per_step, None
    rem = (total_steps - step) * sec_per_step - min(age_s, sec_per_step * 0.85)
    return sec_per_step, max(0.0, rem)


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def _make_series(key: str, label: str, points: List[Dict[str, Any]], bold: bool = False) -> Dict[str, Any]:
    return {"key": key, "label": label, "bold": bold, "points": points}


# Plain-English glossary for TensorBoard scalar tags (used by both native tfevents and log parsers)
TB_TAG_META: Dict[str, Dict[str, str]] = {
    "eval/pure_26r_avg": {
        "group": "eval",
        "title": "Pure Neural Elo (26-Planet)",
        "label": "Pure Neural Elo",
        "help": "Held-out 20-game tournament rating using the raw neural network alone (~2 ms/turn). Higher is better.",
        "direction": "higher",
    },
    "eval/search_26r_avg": {
        "group": "eval",
        "title": "Search Elo (26-Planet, 1-Step)",
        "label": "Search Elo (1-step)",
        "help": "Held-out 20-game rating adding 1-step physics lookahead scored by the neural value head. Higher is better.",
        "direction": "higher",
    },
    "eval/pure_16r": {
        "group": "eval",
        "title": "Generalization Rating (16-Planet Elo)",
        "label": "Pure Neural Elo (16p)",
        "help": "Held-out rating on smaller 16-planet maps to verify the bot generalizes beyond 26-planet layouts. Higher is better.",
        "direction": "higher",
    },
    "eval/search_lift": {
        "group": "eval",
        "title": "Search Gain over Pure Neural (Elo)",
        "label": "Search Lift (+Elo)",
        "help": "Extra Elo gained by 1-step lookahead over raw policy. Positive values confirm the value head accurately scores positions.",
        "direction": "higher",
    },
    "train/approx_kl": {
        "group": "train",
        "title": "Policy Update Shift (KL Divergence)",
        "label": "Policy Shift (KL)",
        "help": "How much the bot's decisions changed in one update. Healthy range is 0.015–0.030; above 0.045 triggers an automatic safety brake.",
        "direction": "target",
    },
    "train/clip_frac": {
        "group": "train",
        "title": "Clipped Policy Updates",
        "label": "Clipped Fraction",
        "help": "Fraction of training transitions whose update hit the PPO safety clip bound. Healthy range is 0.05–0.20.",
        "direction": "target",
    },
    "train/value_loss": {
        "group": "train",
        "title": "Win-Predictor Error (Value Loss)",
        "label": "Value Error",
        "help": "How accurately the network predicts who will win from a given board state. Lower is better.",
        "direction": "lower",
    },
    "train/policy_loss": {
        "group": "train",
        "title": "Policy Objective Loss",
        "label": "Policy Loss",
        "help": "PPO clipped surrogate policy loss (fluctuates near zero as self-play opponents adapt).",
        "direction": "target",
    },
    "train/ent_act": {
        "group": "train",
        "title": "Target Selection Exploration (Entropy)",
        "label": "Target Exploration",
        "help": "Variety of planets the bot considers targeting. Dropping near zero means the bot got locked into rigid habits.",
        "direction": "target",
    },
    "train/ent_sel": {
        "group": "train",
        "title": "Fleet Selection Exploration (Entropy)",
        "label": "Fleet Exploration",
        "help": "Variety of source planets and fleets chosen to send/redirect.",
        "direction": "target",
    },
    "train/lr": {
        "group": "train",
        "title": "Learning Rate",
        "label": "Learning Rate",
        "help": "Optimizer step size along the cosine decay schedule.",
        "direction": "target",
    },
    "train/early_stop": {
        "group": "train",
        "title": "KL Safety Brake Triggers",
        "label": "Early Stop",
        "help": "1 when an update stopped early because policy shift exceeded 1.5x target KL; 0 during normal updates.",
        "direction": "lower",
    },
    "league/pfsp_wr": {
        "group": "league",
        "title": "Win Rate vs Self-Play Pool (%)",
        "label": "Self-Play Pool Win %",
        "help": "Win rate against past snapshots of itself. Healthy range is 45–55% because the league prioritizes tough past versions.",
        "direction": "target",
    },
    "league/anchor_wr": {
        "group": "league",
        "title": "Win Rate vs Benchmark Bots (%)",
        "label": "Benchmark Bots Win %",
        "help": "Win rate against fixed sparring bots (WaffleOpt, Waffle, Sparkyn, Hivemind, Gen 6.5). Higher is better.",
        "direction": "higher",
    },
    "league/ep_len": {
        "group": "league",
        "title": "Average Game Length (Ticks)",
        "label": "Game Length (ticks)",
        "help": "Mean duration of self-play matches in ticks (4 ticks = 1 second; 240 ticks = 60s max).",
        "direction": "target",
    },
    "league/sends_per_tick": {
        "group": "league",
        "title": "Planet Launches per Tick",
        "label": "Sends / tick",
        "help": "Average planet-to-planet launch orders issued per tick.",
        "direction": "target",
    },
    "league/redirs_per_tick": {
        "group": "league",
        "title": "Fleet Redirects per Tick",
        "label": "Redirects / tick",
        "help": "Average mid-flight fleet redirects issued per tick (reflects tactical responsiveness).",
        "direction": "target",
    },
    "perf/games_per_min": {
        "group": "perf",
        "title": "Training Throughput (Games / Min)",
        "label": "Games / min",
        "help": "Self-play games completed per wall-clock minute. Higher means faster progress per GPU hour.",
        "direction": "higher",
    },
    "perf/env_ticks_per_sec": {
        "group": "perf",
        "title": "Simulator Speed (Env Ticks / Sec)",
        "label": "Env ticks / sec",
        "help": "Combined C++ game simulation + GPU inference ticks per second. Higher is faster.",
        "direction": "higher",
    },
    "perf/dt_roll_s": {
        "group": "perf",
        "title": "Game Rollout Time (sec / iter)",
        "label": "Rollout (sec)",
        "help": "Seconds per iteration spent playing parallel self-play games. Lower is faster.",
        "direction": "lower",
    },
    "perf/dt_upd_s": {
        "group": "perf",
        "title": "GPU Weight Update Time (sec / iter)",
        "label": "GPU Update (sec)",
        "help": "Seconds per iteration spent running PPO gradient updates on GPU. Lower is faster.",
        "direction": "lower",
    },
    "diag/wn_t40_prod_d": {
        "group": "diag",
        "title": "Early Economy vs WaffleNN @ 10s",
        "label": "vs WaffleNN @ 10s (tick 40)",
        "help": "Production lead/deficit vs held-out WaffleNN at 10 seconds (tick 40). Closer to 0 or positive is better.",
        "direction": "higher",
    },
    "diag/wo_t30_prod_d": {
        "group": "diag",
        "title": "Early Economy vs WaffleOpt @ 7.5s",
        "label": "vs WaffleOpt @ 7.5s (tick 30)",
        "help": "Production lead/deficit vs held-out WaffleOpt at 7.5 seconds (tick 30). Positive means ahead on economy.",
        "direction": "higher",
    },
}


def _pb_read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            break
    return val, pos


def _pb_iter_fields(buf: bytes) -> List[Tuple[int, int, Any]]:
    """Minimal zero-dependency protobuf wire decoder for TensorBoard Event/Summary scalars."""
    out: List[Tuple[int, int, Any]] = []
    pos = 0
    n = len(buf)
    while pos < n:
        tag_v, pos = _pb_read_varint(buf, pos)
        field_no = tag_v >> 3
        wire = tag_v & 0x07
        if wire == 0:
            v, pos = _pb_read_varint(buf, pos)
            out.append((field_no, wire, v))
        elif wire == 1:
            if pos + 8 > n:
                break
            out.append((field_no, wire, buf[pos : pos + 8]))
            pos += 8
        elif wire == 2:
            ln, pos = _pb_read_varint(buf, pos)
            if pos + ln > n:
                break
            out.append((field_no, wire, buf[pos : pos + ln]))
            pos += ln
        elif wire == 5:
            if pos + 4 > n:
                break
            out.append((field_no, wire, buf[pos : pos + 4]))
            pos += 4
        else:
            break
    return out


def _decode_tfevents_scalars(paths: List[Path], max_bytes: int = 16 * 1024 * 1024) -> Tuple[Dict[str, List[Tuple[int, float, float]]], Optional[float], Optional[float]]:
    """Read scalar (step, value, wall_time) series from TensorBoard events.out.tfevents.* files."""
    series_map: Dict[str, List[Tuple[int, float, float]]] = OrderedDict()
    first_wall: Optional[float] = None
    last_wall: Optional[float] = None
    for p in sorted(paths, key=lambda x: x.name):
        try:
            raw = p.read_bytes()[:max_bytes]
        except OSError:
            continue
        pos = 0
        n = len(raw)
        while pos + 12 <= n:
            rec_len = struct.unpack_from("<Q", raw, pos)[0]
            pos += 12  # uint64 length + uint32 masked_crc
            if rec_len == 0 or pos + rec_len + 4 > n:
                break
            payload = raw[pos : pos + rec_len]
            pos += rec_len + 4  # payload + uint32 masked_crc
            wall_t = 0.0
            step = 0
            summary_bytes: Optional[bytes] = None
            for fno, wire, val in _pb_iter_fields(payload):
                if fno == 1 and wire == 1:
                    wall_t = struct.unpack("<d", val)[0]
                elif fno == 2 and wire == 0:
                    step = int(val)
                elif fno == 5 and wire == 2:
                    summary_bytes = val
            if wall_t > 0:
                if first_wall is None or wall_t < first_wall:
                    first_wall = wall_t
                if last_wall is None or wall_t > last_wall:
                    last_wall = wall_t
            if not summary_bytes:
                continue
            for sfno, swire, sval in _pb_iter_fields(summary_bytes):
                if sfno != 1 or swire != 2:
                    continue
                tag = ""
                s_val: Optional[float] = None
                for vfno, vwire, vval in _pb_iter_fields(sval):
                    if vfno == 1 and vwire == 2:
                        tag = vval.decode("utf-8", errors="replace")
                    elif vfno == 2 and vwire == 5:
                        s_val = float(struct.unpack("<f", vval)[0])
                    elif vfno == 8 and vwire == 2 and s_val is None:
                        # TensorProto scalar fallback (TF2 / PyTorch add_scalar tensor encoding)
                        for tfno, twire, tval in _pb_iter_fields(vval):
                            if tfno == 4 and twire == 2 and len(tval) == 4:
                                s_val = float(struct.unpack("<f", tval)[0])
                            elif tfno == 5 and twire == 5:
                                s_val = float(struct.unpack("<f", tval)[0])
                            elif tfno == 5 and twire == 2 and len(tval) >= 4:
                                s_val = float(struct.unpack_from("<f", tval, 0)[0])
                if tag and s_val is not None and not (s_val != s_val):
                    series_map.setdefault(tag, []).append((step, s_val, wall_t))
    return series_map, first_wall, last_wall


def _monotonize_tfevents_series(
    pts_raw: List[Tuple[int, float, float]],
) -> List[Tuple[int, int, float, float]]:
    """Order TensorBoard scalar events chronologically and unwrap step rollbacks monotonically.

    Returns ``[(eff_step, raw_step, value, wall_time), ...]`` with strictly non-decreasing
    ``eff_step`` so checkpoint rollbacks continue forward in time instead of zig-zagging backward.
    """
    indexed = list(enumerate(pts_raw))
    has_wall = any(wt > 0.0 for _, (_, _, wt) in indexed)
    if has_wall:
        indexed.sort(key=lambda item: (item[1][2] if item[1][2] > 0.0 else float("inf"), item[0]))

    out: List[Tuple[int, int, float, float]] = []
    prev_raw: Optional[int] = None
    prev_eff = 0
    offset = 0
    last_pos_delta = 0

    for _, (raw_st, val, wt) in indexed:
        if prev_raw is None:
            eff_st = raw_st
            out.append((eff_st, raw_st, val, wt))
            prev_raw = raw_st
            prev_eff = eff_st
            continue
        if raw_st == prev_raw:
            out[-1] = (prev_eff, raw_st, val, wt)
            continue
        if raw_st < prev_raw:
            gap = last_pos_delta if last_pos_delta > 0 else 1
            offset = (prev_eff + gap) - raw_st
            eff_st = raw_st + offset
        else:
            delta = raw_st - prev_raw
            if delta > 0:
                last_pos_delta = delta
            eff_st = raw_st + offset
            if eff_st <= prev_eff:
                eff_st = prev_eff + max(1, delta)
                offset = eff_st - raw_st
        out.append((eff_st, raw_st, val, wt))
        prev_raw = raw_st
        prev_eff = eff_st
    return out


def _parse_tfevents(path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    """Parse native TensorBoard events.out.tfevents.* files into Training Monitor's unified format."""
    siblings = sorted(path.parent.glob("events.out.tfevents.*")) or [path]
    series_map, first_wall, last_wall = _decode_tfevents_scalars(siblings)
    if not series_map:
        return None

    t0 = first_wall or mtime
    all_steps: List[int] = []
    grouped: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = OrderedDict()
    for tag, pts_raw in series_map.items():
        mono = _monotonize_tfevents_series(pts_raw)
        pts: List[Dict[str, Any]] = []
        for eff_st, raw_st, val, wt in mono:
            pt: Dict[str, Any] = {
                "x": eff_st,
                "games": eff_st,
                "rel_h": round(max(0.0, (wt - t0) / 3600.0), 3) if wt > 0 else 0.0,
                "y": round(val, 6),
            }
            if eff_st != raw_st:
                pt["raw_games"] = raw_st
            pts.append(pt)
            all_steps.append(eff_st)
        if not pts:
            continue
        meta_t = TB_TAG_META.get(tag, {})
        grp = meta_t.get("group") or (tag.split("/", 1)[0].lower() if "/" in tag else "metrics")
        grouped.setdefault(grp, []).append((tag, pts))

    if not grouped:
        return None

    # Build one card per tag (or combine eval Elo pure/search when both exist!)
    cards: List[Dict[str, Any]] = []
    used_tags: set[str] = set()
    if "eval" in grouped:
        eval_dict = dict(grouped["eval"])
        if "eval/pure_26r_avg" in eval_dict or "eval/search_26r_avg" in eval_dict:
            ser = []
            for k_tag, k_id, lbl in (
                ("eval/pure_26r_avg", "pure_26r", "Pure Neural Elo (26p)"),
                ("eval/search_26r_avg", "search_26r", "Search Elo (26p)"),
            ):
                if k_tag in eval_dict:
                    ser.append(_make_series(k_id, lbl, eval_dict[k_tag], bold=True))
                    used_tags.add(k_tag)
            cards.append(
                {
                    "id": "eval_elo_26p",
                    "group": "eval",
                    "tag": "eval/arena_elo_26p",
                    "label": "26-Planet Elo",
                    "title": "Arena Strength (26-Planet Elo)",
                    "help": "Held-out tournament rating averaged across 20 games. Higher is better.",
                    "direction": "higher",
                    "unit": "",
                    "x_label": "step",
                    "ref_lines": [
                        {"y": 1668.4, "label": "WaffleOpt (1668)", "optional": True},
                        {"y": 1679.1, "label": "Gen 6.5 Pure (1679)", "optional": True},
                        {"y": 1822.0, "label": "Gen 6.5 Search (1822)", "optional": True},
                        {"y": 2253.2, "label": "WaffleNN (2253)", "optional": True},
                    ],
                    "series": ser,
                }
            )

    for grp, items in grouped.items():
        for tag, pts in items:
            if tag in used_tags:
                continue
            meta_t = TB_TAG_META.get(tag, {})
            short = tag.split("/", 1)[-1] if "/" in tag else tag
            nice = meta_t.get("title") or short.replace("_", " ").title()
            lbl = meta_t.get("label") or nice
            cards.append(
                {
                    "id": re.sub(r"[^a-zA-Z0-9_]+", "_", tag).strip("_"),
                    "group": grp,
                    "tag": tag,
                    "label": lbl,
                    "title": nice,
                    "help": meta_t.get("help", f"TensorBoard scalar tag `{tag}`."),
                    "direction": meta_t.get("direction", ""),
                    "unit": "%" if ("wr" in short.lower() or "acc" in short.lower() or "pct" in short.lower()) else "",
                    "x_label": "step",
                    "series": [_make_series(tag, lbl, pts, bold=True)],
                }
            )

    primary = cards[0]
    secondary = cards[1:]
    max_step = max(all_steps) if all_steps else 0
    elapsed_s = max(0.0, (last_wall - first_wall)) if (first_wall and last_wall and last_wall > first_wall) else None

    kpis: List[Dict[str, Any]] = []
    for c in cards[:4]:
        s0 = c["series"][0]
        last_pt = s0["points"][-1]
        kpis.append(
            {
                "label": c["label"],
                "value": f"{last_pt['y']:.4g}{c.get('unit', '')}",
                "sub": f"step {last_pt['x']:,}",
                "help": c.get("help", ""),
                "tone": "neutral",
            }
        )

    all_tags = list(series_map.keys())
    is_galcon = any("26r" in t or "pfsp" in t or "gen7" in label.lower() for t in all_tags)
    return {
        "kind": "tfevents",
        "category": "galcon" if is_galcon else "other",
        "kind_label": "TensorBoard Events",
        "title": f"TensorBoard · {path.parent.name}",
        "gpu": "",
        "prs": [],
        "health": [{"label": f"{len(series_map)} scalar tags", "tone": "neutral", "help": "Native TensorBoard tfevents scalars parsed directly without requiring a TensorBoard server."}],
        "step": max_step,
        "total_steps": None,
        "step_label": "step",
        "elapsed_s": elapsed_s,
        "elapsed_points": [],
        "is_done": False,
        "phase_note": f"{len(siblings)} event file{'s' if len(siblings) != 1 else ''} · {len(series_map)} tags",
        "meta": {"format": "tfevents", "tags": str(len(series_map))},
        "timing": None,
        "kpis": kpis,
        "charts": {"primary": primary, "secondary": secondary},
        "table": {
            "columns": ["Tag", "Latest Value", "Step", "Points"],
            "rows": [
                [
                    tag,
                    f"{pts[-1][1]:.4g}",
                    f"{pts[-1][0]:,}",
                    str(len(pts)),
                ]
                for tag, pts in list(series_map.items())[:20]
            ],
        },
        "headline": " · ".join(f"{k['label']} {k['value']}" for k in kpis[:2]),
    }


def _avg_timing(rows: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    rolls = [r["roll_s"] for r in rows if r.get("roll_s") is not None]
    upds = [r["upd_s"] for r in rows if r.get("upd_s") is not None]
    if not rolls and not upds:
        return None
    out: Dict[str, float] = {}
    if rolls:
        out["last_roll_s"] = rolls[-1]
        out["avg_roll_s"] = statistics.mean(rolls[-5:])
    if upds:
        out["last_upd_s"] = upds[-1]
        out["avg_upd_s"] = statistics.mean(upds[-5:])
    return out


# ---------------------------------------------------------------------------
# First-Class 2026 Parsers: Galcon Gen 6.5, AGI-GTOC, Exoplanet Transit Hunt
# ---------------------------------------------------------------------------


def _g7_session_short_label(path: Path) -> str:
    name = path.parent.name if path.name == "colab_log.md" else path.stem
    m = re.search(r"gen7_(s\d+)", name, re.IGNORECASE)
    return m.group(1) if m else name[:16]


def _g7_session_num(tag: str) -> int:
    m = re.match(r"^s(\d+)$", str(tag or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else 10**9


def _stitch_galcon_gen7_runs(g7_runs: List[Dict[str, Any]], now_s: float) -> Optional[Dict[str, Any]]:
    """Combine 2+ Galcon Gen 7 session runs into one continuous All-Sessions TensorBoard timeline.

    Handles checkpoint rollbacks cleanly by applying a continuous monotonic cumulative-games and
    iteration offset whenever a newer session reverts to an earlier step counter, while preserving
    the original checkpoint count (``raw_games``) and annotating the rollback session divider.
    """
    valid = [r for r in g7_runs if r.get("_g7_stitch") and (r["_g7_stitch"]["blocks"] or r["_g7_stitch"]["iters"])]
    if len(valid) < 2:
        return None

    def _sort_key(r: Dict[str, Any]) -> Tuple[int, int, int]:
        st = r["_g7_stitch"]
        s_num = _g7_session_num(st.get("session_tag", ""))
        min_b = min((b["b_num"] for b in st["blocks"]), default=10**9)
        return (s_num, min_b, r["mtime_ms"])

    ordered = sorted(valid, key=_sort_key)

    # Deduplicate overlapping blocks by b_num (prefer latest / evaluated copy) and keep X monotonic across rollbacks
    merged_blocks_map: Dict[int, Dict[str, Any]] = {}
    merged_iters: List[Dict[str, Any]] = []
    iter_rel_h: List[float] = []
    session_markers: List[Dict[str, Any]] = []
    cum_h = 0.0
    all_prs: List[str] = []
    seen_iters: set[Tuple[int, int]] = set()

    games_offset = 0
    iter_offset = 0
    prev_raw_games: Optional[int] = None
    prev_eff_games = 0
    prev_raw_iter: Optional[int] = None
    prev_eff_iter = 0
    reversion_count = 0
    last_reverted_to: Optional[int] = None

    for idx_s, r in enumerate(ordered):
        st = r["_g7_stitch"]
        s_tag = st.get("session_tag") or f"s{idx_s + 1}"
        s_gpu = st.get("gpu") or ""
        s_lbl = f"{s_tag} ({s_gpu})" if s_gpu else s_tag
        all_prs.extend(st.get("prs", []))

        sess_reverted_to: Optional[int] = None
        first_eff_g: Optional[int] = None
        first_eff_it: Optional[int] = None
        first_seq_b: Optional[int] = None
        sess_raw_to_eff: Dict[int, int] = {}

        # Block-only session fallback: detect rollback before projecting blocks
        if not st["iters"]:
            for b in st["blocks"]:
                raw_bg0 = int(b.get("total_games") or 0)
                if raw_bg0 > 0:
                    if prev_raw_games is not None and raw_bg0 < prev_raw_games:
                        base_raw_g = max(0, raw_bg0 - 1)
                        games_offset = prev_eff_games - base_raw_g
                        sess_reverted_to = base_raw_g
                        reversion_count += 1
                        last_reverted_to = base_raw_g
                    break

        sess_iter_s = 0.0
        for it in st["iters"]:
            raw_g = int(it["total_games"])
            raw_it = int(it["iter"])
            g_inc = max(1, int(it.get("g", 0) or 192))
            if prev_raw_games is not None and raw_g < prev_raw_games:
                base_raw_g = max(0, raw_g - g_inc)
                games_offset = prev_eff_games - base_raw_g
                if sess_reverted_to is None:
                    sess_reverted_to = base_raw_g
                    reversion_count += 1
                    last_reverted_to = base_raw_g
            if prev_raw_iter is not None and raw_it <= prev_raw_iter:
                iter_offset = prev_eff_iter - max(0, raw_it - 1)

            eff_g = raw_g + games_offset
            eff_it = raw_it + iter_offset
            sess_raw_to_eff[raw_g] = eff_g
            key_it = (eff_it, eff_g)
            if key_it in seen_iters:
                continue
            seen_iters.add(key_it)
            if first_eff_g is None:
                first_eff_g = eff_g
            if first_eff_it is None:
                first_eff_it = eff_it
            sess_iter_s += float(it["dt_s"])
            itc = dict(it)
            itc["raw_games"] = raw_g
            itc["eff_games"] = eff_g
            itc["raw_iter"] = raw_it
            itc["eff_iter"] = eff_it
            merged_iters.append(itc)
            iter_rel_h.append(round(cum_h + sess_iter_s / 3600.0, 3))
            prev_raw_games = raw_g
            prev_eff_games = eff_g
            prev_raw_iter = raw_it
            prev_eff_iter = eff_it

        sess_games_offset = games_offset

        for b in st["blocks"]:
            bn = int(b["b_num"])
            bc = dict(b)
            raw_bg = int(b.get("total_games") or 0)
            eff_bg = sess_raw_to_eff.get(raw_bg, raw_bg + sess_games_offset) if raw_bg > 0 else 0
            bc["raw_games"] = raw_bg
            bc["eff_games"] = eff_bg
            bc["rel_h"] = round(cum_h + float(b.get("elapsed_h", 0.0)), 3)
            bc["_session_idx"] = idx_s
            prev = merged_blocks_map.get(bn)
            # If a reverted session restarted block numbering from an already-used b_num, append monotonically
            if prev is not None and prev.get("_session_idx") != idx_s and sess_reverted_to is not None:
                seq_bn = max(merged_blocks_map) + 1
                bc["seq_b_num"] = seq_bn
                merged_blocks_map[seq_bn] = bc
                if first_seq_b is None:
                    first_seq_b = seq_bn
            else:
                bc["seq_b_num"] = bn
                if first_seq_b is None:
                    first_seq_b = bn
                if prev is None or (bc["pure_avg"] is not None and (prev["pure_avg"] is None or len(bc["evals"]) >= len(prev["evals"]))):
                    merged_blocks_map[bn] = bc
            if raw_bg > 0:
                if first_eff_g is None:
                    first_eff_g = eff_bg
                if prev_raw_games is None or eff_bg > prev_eff_games:
                    prev_raw_games = raw_bg
                    prev_eff_games = eff_bg

        if idx_s > 0:
            m_lbl = f"{s_lbl} ↩{sess_reverted_to // 1000}k" if sess_reverted_to is not None else s_lbl
            session_markers.append(
                {
                    "label": m_lbl,
                    "games": first_eff_g,
                    "iter": first_eff_it,
                    "block": first_seq_b,
                    "rel_h": round(cum_h, 3),
                    "reverted": sess_reverted_to is not None,
                }
            )
        sess_dur_h = max(
            float(st.get("elapsed_s", 0.0)) / 3600.0,
            max((float(b.get("elapsed_h", 0.0)) for b in st["blocks"]), default=0.0),
            sess_iter_s / 3600.0,
        )
        cum_h += sess_dur_h

    blocks = [merged_blocks_map[k] for k in sorted(merged_blocks_map)]
    eval_blocks = [b for b in blocks if b["pure_avg"] is not None]
    search_blocks = [b for b in eval_blocks if b["search_avg"] is not None]
    best_pure_b = max(eval_blocks, key=lambda b: b["pure_avg"]) if eval_blocks else None
    best_search_b = max(search_blocks, key=lambda b: b["search_avg"]) if search_blocks else None
    latest_run = next((r for r in reversed(ordered) if r["status"] == "live"), ordered[-1])
    last_it = merged_iters[-1] if merged_iters else None
    prs = sorted(set(all_prs), key=lambda u: int(u.rsplit("/", 1)[-1]))

    def _blk_pt(b: Dict[str, Any], y_val: float, *, best: bool = False) -> Dict[str, Any]:
        eff_g = int(b.get("eff_games") or 0)
        raw_g = int(b.get("raw_games") or b.get("total_games") or 0)
        seq_b = int(b.get("seq_b_num") or b["b_num"])
        pt: Dict[str, Any] = {
            "x": eff_g or seq_b,
            "block": seq_b,
            "games": eff_g,
            "rel_h": b["rel_h"],
            "y": y_val,
        }
        if best:
            pt["best"] = True
        if raw_g and eff_g and raw_g != eff_g:
            pt["raw_games"] = raw_g
        return pt

    def _it_pt(r: Dict[str, Any], rel_h: float, y_val: float) -> Dict[str, Any]:
        eff_g = int(r["eff_games"])
        raw_g = int(r["raw_games"])
        pt: Dict[str, Any] = {
            "x": eff_g,
            "iter": int(r["eff_iter"]),
            "games": eff_g,
            "rel_h": rel_h,
            "y": y_val,
        }
        if raw_g != eff_g:
            pt["raw_games"] = raw_g
        return pt

    elo_ref_lines = [
        {"y": 1668.4, "label": "WaffleOpt (1668)", "optional": True},
        {"y": 1679.1, "label": "Gen 6.5 Pure (1679)", "optional": True},
        {"y": 1822.0, "label": "Gen 6.5 Search (1822)", "optional": True},
        {"y": 2253.2, "label": "WaffleNN (2253)", "optional": True},
        {"y": 2352.2, "label": "WaffleNN IM5 (2352)", "optional": True},
    ]

    prim_series = []
    if eval_blocks:
        prim_series.append(
            _make_series(
                "pure_26r",
                "Pure Neural Elo (26p)",
                [
                    _blk_pt(b, b["pure_avg"], best=bool(best_pure_b and b["seq_b_num"] == best_pure_b["seq_b_num"]))
                    for b in eval_blocks
                ],
                bold=True,
            )
        )
    if search_blocks:
        prim_series.append(
            _make_series(
                "search_26r",
                "Search Elo (26p, 1-step)",
                [
                    _blk_pt(b, b["search_avg"], best=bool(best_search_b and b["seq_b_num"] == best_search_b["seq_b_num"]))
                    for b in search_blocks
                ],
                bold=True,
            )
        )
    primary_chart: Dict[str, Any] = {
        "id": "eval_elo_26p",
        "group": "eval",
        "tag": "eval/arena_elo_26p",
        "label": "26-Planet Elo",
        "title": "Arena Strength Across All Sessions (26-Planet Elo)",
        "help": "Full stitched training curve across all Gen 7 sessions. Pure Neural = raw network (~2 ms/turn); Search = network + 1-step lookahead.",
        "direction": "higher",
        "unit": "",
        "x_label": "games",
        "ref_lines": elo_ref_lines,
        "session_markers": session_markers,
        "series": prim_series,
    }

    secondary: List[Dict[str, Any]] = []
    s16_pts = [_blk_pt(b, b["s16_elo"]) for b in eval_blocks if b["s16_elo"] is not None]
    if s16_pts:
        secondary.append(
            {
                "id": "s16",
                "group": "eval",
                "tag": "eval/arena_elo_16p",
                "label": "16-Planet Elo",
                "title": "Generalization Rating (16-Planet Elo)",
                "help": "Held-out rating on smaller 16-planet maps across all sessions. Higher is better (~450 pts lower scale than 26-planet).",
                "direction": "higher",
                "unit": "",
                "x_label": "games",
                "ref_lines": [
                    {"y": 1224.0, "label": "WaffleOpt 16p (1224)", "optional": True},
                    {"y": 1700.4, "label": "WaffleNN 16p (1700)", "optional": True},
                ],
                "session_markers": session_markers,
                "series": [_make_series("s16_elo", "Pure Neural Elo (16p)", s16_pts, bold=True)],
            }
        )
    if merged_iters:
        # Downsample very dense iter curves gracefully (>600 pts) while preserving every point up to 600
        stride = max(1, len(merged_iters) // 500)
        it_sample = [(i, merged_iters[i]) for i in range(0, len(merged_iters), stride)]
        if it_sample[-1][0] != len(merged_iters) - 1:
            it_sample.append((len(merged_iters) - 1, merged_iters[-1]))

        secondary.extend(
            [
                {
                    "id": "wr",
                    "group": "league",
                    "tag": "league/win_rate",
                    "label": "Matchup Win Rate",
                    "title": "Win Rate vs Past Self & Benchmark Bots (%)",
                    "help": "Self-Play Pool = win rate vs past snapshots (healthy ~45–55%). Benchmark Bots = win rate vs fixed sparring bots (higher is better).",
                    "direction": "target",
                    "unit": "%",
                    "x_label": "games",
                    "y_min": 0,
                    "y_max": 100,
                    "ref_line": 50.0,
                    "ref_label": "50% even",
                    "session_markers": session_markers,
                    "series": [
                        _make_series(
                            "pfsp_wr",
                            "Self-Play Pool Win %",
                            [_it_pt(r, iter_rel_h[i], r["pfsp_wr"]) for i, r in it_sample],
                            bold=True,
                        ),
                        _make_series(
                            "anc_wr",
                            "Benchmark Bots Win %",
                            [_it_pt(r, iter_rel_h[i], r["anc_wr"]) for i, r in it_sample if r["anc_wr"] is not None],
                        ),
                    ],
                },
                {
                    "id": "kl",
                    "group": "train",
                    "tag": "train/policy_stability",
                    "label": "Update Stability (KL)",
                    "title": "Policy Update Shift (KL) & Clipped Fraction",
                    "help": "How much the bot's behavior shifted per update. Healthy KL is 0.015–0.030; spikes above 0.045 trigger an automatic safety brake.",
                    "direction": "target",
                    "unit": "",
                    "x_label": "games",
                    "ref_line": 0.03,
                    "ref_label": "target KL (0.03)",
                    "session_markers": session_markers,
                    "series": [
                        _make_series(
                            "kl",
                            "Policy Shift (KL)",
                            [_it_pt(r, iter_rel_h[i], r["kl"]) for i, r in it_sample],
                            bold=True,
                        ),
                        _make_series(
                            "clip",
                            "Clipped Updates",
                            [_it_pt(r, iter_rel_h[i], r["clip"]) for i, r in it_sample],
                        ),
                    ],
                },
                {
                    "id": "val_ent",
                    "group": "train",
                    "tag": "train/value_and_exploration",
                    "label": "Value Error & Exploration",
                    "title": "Win-Predictor Error & Move Exploration",
                    "help": "Value Error measures win-prediction accuracy (lower is better). Exploration measures target & fleet selection variety.",
                    "direction": "lower",
                    "unit": "",
                    "x_label": "games",
                    "session_markers": session_markers,
                    "series": [
                        _make_series(
                            "val",
                            "Value Error (lower = better)",
                            [_it_pt(r, iter_rel_h[i], r["val"]) for i, r in it_sample],
                            bold=True,
                        ),
                        _make_series(
                            "ent_a",
                            "Target Exploration",
                            [_it_pt(r, iter_rel_h[i], r["ent_a"]) for i, r in it_sample],
                        ),
                        _make_series(
                            "ent_s",
                            "Fleet Exploration",
                            [_it_pt(r, iter_rel_h[i], r["ent_s"]) for i, r in it_sample],
                        ),
                    ],
                },
                {
                    "id": "speed",
                    "group": "perf",
                    "tag": "perf/throughput",
                    "label": "Training Speed",
                    "title": "Self-Play Throughput (Games per Minute)",
                    "help": "Self-play games completed per minute across hardware tiers (L4 vs G4). Higher is faster.",
                    "direction": "higher",
                    "unit": "",
                    "x_label": "games",
                    "session_markers": session_markers,
                    "series": [
                        _make_series(
                            "g_per_m",
                            "Games / min",
                            [_it_pt(r, iter_rel_h[i], r["g_per_m"]) for i, r in it_sample],
                            bold=True,
                        ),
                    ],
                },
                {
                    "id": "step_time",
                    "group": "perf",
                    "tag": "perf/step_time",
                    "label": "Step Time Split",
                    "title": "Iteration Time: Game Simulation vs GPU Update (sec)",
                    "help": "Seconds spent each iteration running parallel game rollouts vs GPU gradient updates. Lower is faster.",
                    "direction": "lower",
                    "unit": "s",
                    "x_label": "games",
                    "session_markers": session_markers,
                    "series": [
                        _make_series(
                            "roll_s",
                            "Game Rollout (sec)",
                            [_it_pt(r, iter_rel_h[i], r["roll_s"]) for i, r in it_sample],
                            bold=True,
                        ),
                        _make_series(
                            "upd_s",
                            "GPU Update (sec)",
                            [_it_pt(r, iter_rel_h[i], r["upd_s"]) for i, r in it_sample],
                        ),
                    ],
                },
            ]
        )

    wn20 = [_blk_pt(b, b["wn_t20"]) for b in blocks if b["wn_t20"] is not None]
    wn40 = [_blk_pt(b, b["wn_t40"]) for b in blocks if b["wn_t40"] is not None]
    wo20 = [_blk_pt(b, b["wo_t20"]) for b in blocks if b["wo_t20"] is not None]
    if wn20 or wn40 or wo20:
        secondary.append(
            {
                "id": "opening",
                "group": "diag",
                "tag": "diag/early_economy",
                "label": "Early Economy Gap",
                "title": "Early-Game Production Lead vs Top Bots (5s & 10s)",
                "help": "Planet production lead/deficit vs held-out WaffleNN and WaffleOpt at 5 seconds (tick 20) and 10 seconds (tick 40). Closer to 0 or positive is better.",
                "direction": "higher",
                "unit": "",
                "x_label": "games",
                "ref_line": 0.0,
                "ref_label": "tied (0)",
                "session_markers": session_markers,
                "series": [
                    s
                    for s in (
                        _make_series("wn_t20", "vs WaffleNN @ 5s (tick 20)", wn20, bold=True) if wn20 else None,
                        _make_series("wo_t20", "vs WaffleOpt @ 5s (tick 20)", wo20) if wo20 else None,
                        _make_series("wn_t40", "vs WaffleNN @ 10s (tick 40)", wn40) if wn40 else None,
                    )
                    if s is not None
                ],
            }
        )

    first_lbl = ordered[0]["_g7_stitch"].get("session_tag") or "s1"
    last_lbl = ordered[-1]["_g7_stitch"].get("session_tag") or f"s{len(ordered)}"
    tot_g = int(last_it["eff_games"]) if last_it else (int(blocks[-1]["eff_games"]) if blocks else 0)
    raw_tot_g = int(last_it["raw_games"]) if last_it else (int(blocks[-1]["raw_games"]) if blocks else 0)
    tot_sub = (
        f"ckpt {raw_tot_g:,}g (↩{last_reverted_to // 1000}k) · {len(ordered)} sessions · {cum_h:.1f}h"
        if reversion_count > 0 and last_reverted_to is not None
        else f"{len(ordered)} sessions · {cum_h:.1f}h total GPU time"
    )
    kpis = [
        {
            "label": "Best Pure Elo (26p)",
            "value": f"{best_pure_b['pure_avg']:.1f}" if best_pure_b else "—",
            "sub": f"{best_pure_b['tag']} ({best_pure_b['raw_games']:,}g)" if best_pure_b else "—",
            "help": "Highest 20-game held-out rating across all sessions using the raw neural network alone.",
            "tone": "good" if best_pure_b and best_pure_b["pure_avg"] >= 1679.1 else "neutral",
        },
        {
            "label": "Best Search Elo (26p)",
            "value": f"{best_search_b['search_avg']:.1f}" if best_search_b else "—",
            "sub": f"{best_search_b['tag']} ({best_search_b['raw_games']:,}g)" if best_search_b else "—",
            "help": "Highest 20-game held-out rating across all sessions with 1-step physics lookahead.",
            "tone": "good" if best_search_b and best_search_b["search_avg"] >= 1700.0 else "neutral",
        },
        {
            "label": "Total Games Played",
            "value": f"{tot_g:,}" if tot_g else "—",
            "sub": tot_sub,
            "help": "Cumulative self-play & sparring games across all stitched Gen 7 sessions (continuous across checkpoint rollbacks).",
            "tone": "neutral",
        },
        {
            "label": "Latest Update Stability (KL)",
            "value": f"{last_it['kl']:.4f}" if last_it else "—",
            "sub": f"value err {last_it['val']:.3f} · {last_it['g_per_m']:.0f} games/min" if last_it else "—",
            "help": "Most recent policy shift per update (healthy: 0.015–0.030) and win-predictor error.",
            "tone": "good" if (last_it and last_it["kl"] <= 0.032) else "neutral",
        },
    ]

    hl_parts = []
    if best_pure_b:
        hl_parts.append(f"pure {best_pure_b['pure_avg']:.1f}")
    if best_search_b:
        hl_parts.append(f"search {best_search_b['search_avg']:.1f}")
    if tot_g:
        hl_parts.append(f"{tot_g:,}g")
    hl_parts.append(f"{len(ordered)} sessions")

    table_cols = ["Block", "Total Games", "Pure Elo (26p)", "Search Elo (26p)", "16-Planet Elo", "Early Prod vs WaffleNN (5s / 10s)", "Status"]
    table_rows = [
        [
            b["tag"],
            (
                f"{b['eff_games']:,} (ckpt {b['raw_games']:,})"
                if b["eff_games"] and b["raw_games"] and b["eff_games"] != b["raw_games"]
                else (f"{b['raw_games']:,}" if b["raw_games"] else "—")
            ),
            f"{b['pure_avg']:.1f}" if b["pure_avg"] is not None else "—",
            f"{b['search_avg']:.1f}" if b["search_avg"] is not None else "—",
            f"{b['s16_elo']:.1f}" if b["s16_elo"] is not None else "—",
            (
                f"{b['wn_t20']:+.0f} / {b['wn_t40']:+.0f}"
                if (b["wn_t20"] is not None and b["wn_t40"] is not None)
                else (f"— / {b['wn_t40']:+.0f}" if b["wn_t40"] is not None else "—")
            ),
            b["status"],
        ]
        for b in reversed(blocks[-20:])
    ]

    return {
        "id": "galcon_gen7_all_sessions",
        "title": f"Galcon Gen 7 · All Sessions ({first_lbl}–{last_lbl})",
        "kind": "galcon_gen7",
        "category": "galcon",
        "kind_label": "Galcon Gen 7 (Stitched)",
        "gpu": latest_run.get("gpu", ""),
        "status": latest_run["status"],
        "step": len(blocks),
        "total_steps": None,
        "step_label": "block",
        "mtime_ms": latest_run["mtime_ms"],
        "age_s": round(max(0.0, now_s - latest_run["mtime_ms"] / 1000.0), 1),
        "source": f"{len(ordered)} stitched Gen 7 sessions",
        "path": latest_run["path"],
        "sec_per_step": latest_run.get("sec_per_step"),
        "eta_s": latest_run.get("eta_s"),
        "elapsed_s": round(cum_h * 3600.0, 1),
        "phase_note": latest_run.get("phase_note"),
        "meta": {
            "sessions": f"{len(ordered)} ({first_lbl}..{last_lbl})",
            "blocks": f"{blocks[0]['tag']}..{blocks[-1]['tag']}" if blocks else "—",
            "gpu_hours": f"{cum_h:.1f}h",
        },
        "timing": _avg_timing(merged_iters),
        "prs": prs,
        "health": latest_run.get("health", []),
        "kpis": kpis,
        "charts": {"primary": primary_chart, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": " · ".join(hl_parts),
        "tail": latest_run.get("tail", []),
    }


def _parse_galcon_gen7(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    has_sig = bool(G7_BLOCK_RE.search(text) or G7_SP_HDR_RE.search(text) or G7_IT_RE.search(text))
    if not has_sig:
        return None

    gpu = _detect_gpu_short(text)
    scoped_prs = re.findall(r"\[pr\]\s+Opened Draft PR\s*->\s*(https://github\.com/\S+/pull/\d+)", text)
    prs = (
        sorted(set(scoped_prs), key=lambda u: int(u.rsplit("/", 1)[-1]))
        if scoped_prs
        else [u for u in _extract_prs(text) if "/galcon/" in u.lower()]
    )

    blocks: List[Dict[str, Any]] = []
    cur_b: Optional[Dict[str, Any]] = None
    iters: List[Dict[str, Any]] = []
    init_best_pure: Optional[float] = None
    max_hours: Optional[float] = None
    cur_phase = "Initializing"
    arch_str: Optional[str] = None
    envs_str: Optional[str] = None
    pool_size: Optional[int] = None
    latest_health: Optional[Dict[str, Any]] = None
    in_eval_table = False

    def _ensure_block(b_num: int, tag: str, s_idx: int) -> Dict[str, Any]:
        nonlocal cur_b
        existing = next((b for b in blocks if b["tag"] == tag), None)
        if existing is not None:
            cur_b = existing
            return existing
        b: Dict[str, Any] = {
            "b_num": b_num,
            "tag": tag,
            "s_idx": s_idx,
            "elapsed_h": 0.0,
            "total_games": 0,
            "evals": {},
            "pure_avg": None,
            "search_avg": None,
            "s16_elo": None,
            "wn_t20": None,
            "wn_t40": None,
            "wo_t20": None,
            "wo_t30": None,
            "status": "running",
            "pr": "",
        }
        blocks.append(b)
        cur_b = b
        return b

    def _update_eval(blk: Dict[str, Any], suite: str, elo: float) -> None:
        blk["evals"][suite] = elo
        ev = blk["evals"]
        if "pure_26r_40k" in ev and "pure_26r_50k" in ev:
            blk["pure_avg"] = round(0.5 * (ev["pure_26r_40k"] + ev["pure_26r_50k"]), 1)
        if "search_26r_40k" in ev and "search_26r_50k" in ev:
            blk["search_avg"] = round(0.5 * (ev["search_26r_40k"] + ev["search_26r_50k"]), 1)
        if "pure_16r_40k" in ev:
            blk["s16_elo"] = ev["pure_16r_40k"]

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue

        m_b = G7_BLOCK_RE.search(ln)
        if m_b:
            s_idx = int(m_b.group(1))
            tag = m_b.group(2)
            b_num = int(m_b.group(3)) if m_b.group(3) else s_idx
            el_h, cap_h, bp = float(m_b.group(4)), float(m_b.group(5)), float(m_b.group(6))
            if init_best_pure is None and bp > 0:
                init_best_pure = bp
            max_hours = cap_h
            b = _ensure_block(b_num, tag, s_idx)
            b["elapsed_h"] = el_h
            cur_phase = f"{tag} · Self-play starting"
            in_eval_table = False
            continue

        m_hdr = G7_SP_HDR_RE.search(ln)
        if m_hdr:
            arch_str = f"L{m_hdr.group(1)}/D{m_hdr.group(2)}"
            envs_str = m_hdr.group(4)
            pool_size = int(m_hdr.group(7))
            continue

        m_it = G7_IT_RE.search(ln)
        if m_it:
            it_n = int(m_it.group(1))
            tot_g = int(m_it.group(3).replace(",", ""))
            g_per_m = float(m_it.group(4))
            env_ts = float(m_it.group(5))
            snd_t = float(m_it.group(7))
            rdr_t = float(m_it.group(8))
            pfsp_wr = float(m_it.group(9))
            anc_wr = float(m_it.group(14)) if m_it.group(14) is not None else None
            pol = float(m_it.group(15))
            val = float(m_it.group(16))
            kl = float(m_it.group(17))
            clip = float(m_it.group(18))
            ent_a = float(m_it.group(19))
            ent_s = float(m_it.group(20))
            lr_s = m_it.group(21)
            roll_s = float(m_it.group(22))
            upd_s = float(m_it.group(23))
            if "+snap#" in ln:
                sm = re.search(r"\+snap#(\d+)", ln)
                if sm:
                    pool_size = min(24, max(pool_size or 0, int(sm.group(1))))
            row = {
                "iter": it_n,
                "g": int(m_it.group(2)),
                "total_games": tot_g,
                "g_per_m": g_per_m,
                "env_ts": env_ts,
                "snd_t": snd_t,
                "rdr_t": rdr_t,
                "pfsp_wr": pfsp_wr,
                "anc_wr": anc_wr,
                "pol": pol,
                "val": val,
                "kl": kl,
                "clip": clip,
                "ent_a": ent_a,
                "ent_s": ent_s,
                "lr": lr_s,
                "roll_s": roll_s,
                "upd_s": upd_s,
                "dt_s": roll_s + upd_s,
            }
            iters.append(row)
            if cur_b is not None:
                cur_b["total_games"] = tot_g
                cur_phase = f"{cur_b['tag']} · it {it_n} ({tot_g:,}g · {env_ts:.0f} env-t/s)"
            else:
                cur_phase = f"it {it_n} ({tot_g:,}g · {env_ts:.0f} env-t/s)"
            continue

        m_op = G7_OPEN_RE.search(ln)
        if m_op:
            if cur_b is not None:
                cur_phase = f"{cur_b['tag']} · Opening specialist {m_op.group(1)}/{m_op.group(2)} ({m_op.group(6)}%)"
            continue

        if "scripts/eval_arena_elo.py" in ln and cur_b is not None:
            sm = re.search(r"--label\s+\S+_(pure_26r_40k|pure_26r_50k|pure_16r_40k|search_26r_40k|search_26r_50k)", ln)
            if sm:
                cur_phase = f"{cur_b['tag']} · Eval {sm.group(1)}"
            continue

        m_le = G7_LIVE_EVAL_RE.search(ln)
        if m_le:
            tag, b_num, suite, elo = m_le.group(1), int(m_le.group(2)), m_le.group(3), float(m_le.group(4))
            blk = _ensure_block(b_num, tag, len(blocks) + 1)
            _update_eval(blk, suite, elo)
            continue

        m_eh = G7_EVAL_HDR_RE.search(ln)
        if m_eh:
            tag, b_num, tot_g = m_eh.group(1), int(m_eh.group(2)), int(m_eh.group(3).replace(",", ""))
            blk = _ensure_block(b_num, tag, len(blocks) + 1)
            blk["total_games"] = tot_g
            cur_phase = f"{tag} · Held-Out Eval Complete"
            in_eval_table = True
            continue

        if in_eval_table:
            m_er = G7_EVAL_ROW_RE.match(ln)
            if m_er and cur_b is not None:
                _update_eval(cur_b, m_er.group(1), float(m_er.group(2)))
                continue
            if ln.startswith("$") or ln.startswith("###") or ln.startswith("["):
                in_eval_table = False

        m_hl = G6_HEALTH_RE.search(ln)
        if m_hl:
            latest_health = {
                "opening_hole": m_hl.group(1) == "True",
                "wn_t40": float(m_hl.group(2)),
                "wo_t30": float(m_hl.group(3)),
                "midgame_passive": m_hl.group(4) == "True",
                "eval_overfit": m_hl.group(5) == "True",
                "s16_dip": m_hl.group(6) == "True",
                "stagnation": int(m_hl.group(7)),
            }
            if cur_b is not None:
                cur_b["wn_t40"] = latest_health["wn_t40"]
                cur_b["wo_t30"] = latest_health["wo_t30"]
            continue

        m_dr = G7_DIAG_ROW_RE.match(ln)
        if m_dr and cur_b is not None:
            opp, t20, t40 = m_dr.group(1), float(m_dr.group(2)), float(m_dr.group(3))
            if opp == "wafflenn":
                cur_b["wn_t20"] = t20
                cur_b["wn_t40"] = t40
            elif opp == "waffleopt":
                cur_b["wo_t20"] = t20
            continue

        m_tel = G7_TELEMETRY_RE.search(ln)
        if m_tel:
            tag, st = m_tel.group(1), m_tel.group(2)
            tgt = next((b for b in blocks if b["tag"] == tag), cur_b)
            if tgt is not None:
                tgt["status"] = st
            continue

        if "[pr] Opened Draft PR" in ln and cur_b is not None:
            pr_m = PR_URL_RE.search(ln)
            if pr_m:
                cur_b["status"] = "PR_OPEN"
                cur_b["pr"] = pr_m.group(0)
            continue

    is_done = bool(G7_END_RE.search(text) or CLEANUP_RE.search(text))
    if is_done:
        for b in blocks:
            if b["status"] == "running" and b["pure_avg"] is not None:
                b["status"] = "DONE"

    # Elapsed & progress
    m_clean = None
    for m in CLEANUP_RE.finditer(text):
        m_clean = m
    elapsed_s: Optional[float] = None
    if m_clean:
        elapsed_s = float(m_clean.group(3))
    elif blocks:
        base_s = blocks[-1]["elapsed_h"] * 3600.0
        # Add wall time of iterations in the active block since its block header
        active_block_iters = [r["dt_s"] for r in iters[-25:]] if blocks[-1]["status"] == "running" else []
        elapsed_s = base_s + sum(active_block_iters) if (base_s > 0 or active_block_iters) else None

    last_it = iters[-1] if iters else None
    eval_blocks = [b for b in blocks if b["pure_avg"] is not None]
    best_pure_b = max(eval_blocks, key=lambda b: b["pure_avg"]) if eval_blocks else None
    search_blocks = [b for b in eval_blocks if b["search_avg"] is not None]
    best_search_b = max(search_blocks, key=lambda b: b["search_avg"]) if search_blocks else None
    latest_eval_b = eval_blocks[-1] if eval_blocks else None

    # Step & progress: track session iterations (0% -> 100% over session cap) for accurate ETA
    if iters:
        cur_step = len(iters)
        step_label = "session it"
        if is_done:
            total_steps = cur_step
        elif max_hours and elapsed_s and elapsed_s > 60 and cur_step >= 3:
            sec_per_it = elapsed_s / max(1, cur_step)
            total_steps = max(cur_step, int(round((max_hours * 3600.0) / max(10.0, sec_per_it))))
        else:
            total_steps = None
    else:
        cur_step = len(eval_blocks)
        step_label = "block"
        total_steps = cur_step if is_done and cur_step > 0 else None

    elapsed_points: List[Tuple[int, float]] = []
    iter_rel_h: List[float] = []
    if iters:
        cum = 0.0
        for idx_it, r in enumerate(iters, start=1):
            cum += r["dt_s"]
            elapsed_points.append((idx_it, cum))
            iter_rel_h.append(round(cum / 3600.0, 3))

    # Build plain-English Gen 7 TensorBoard-unified charts with multi-axis coordinates (block/iter, games, rel_h)
    elo_ref_lines: List[Dict[str, Any]] = []
    if init_best_pure is not None and init_best_pure > 0:
        elo_ref_lines.append({"y": init_best_pure, "label": "Session Start Best", "optional": False})
    elo_ref_lines.extend(
        [
            {"y": 1668.4, "label": "WaffleOpt (1668)", "optional": True},
            {"y": 1679.1, "label": "Gen 6.5 Pure (1679)", "optional": True},
            {"y": 1822.0, "label": "Gen 6.5 Search (1822)", "optional": True},
            {"y": 2253.2, "label": "WaffleNN (2253)", "optional": True},
            {"y": 2352.2, "label": "WaffleNN IM5 (2352)", "optional": True},
        ]
    )

    if eval_blocks:
        prim_series = [
            _make_series(
                "pure_26r",
                "Pure Neural Elo (26p)",
                [
                    {
                        "x": b["b_num"],
                        "block": b["b_num"],
                        "games": b["total_games"],
                        "rel_h": round(b["elapsed_h"], 3),
                        "y": b["pure_avg"],
                        "best": bool(best_pure_b and b["b_num"] == best_pure_b["b_num"]),
                    }
                    for b in eval_blocks
                ],
                bold=True,
            ),
        ]
        if search_blocks:
            prim_series.append(
                _make_series(
                    "search_26r",
                    "Search Elo (26p, 1-step)",
                    [
                        {
                            "x": b["b_num"],
                            "block": b["b_num"],
                            "games": b["total_games"],
                            "rel_h": round(b["elapsed_h"], 3),
                            "y": b["search_avg"],
                            "best": bool(best_search_b and b["b_num"] == best_search_b["b_num"]),
                        }
                        for b in search_blocks
                    ],
                    bold=True,
                )
            )
        primary_chart: Dict[str, Any] = {
            "id": "eval_elo_26p",
            "group": "eval",
            "tag": "eval/arena_elo_26p",
            "label": "26-Planet Elo",
            "title": "Arena Strength (26-Planet Elo, 20-Game Avg)",
            "help": "Held-out tournament rating averaged across 20 standard 26-planet games. Pure Neural = raw network (~2 ms/turn); Search = network + 1-step lookahead.",
            "direction": "higher",
            "unit": "",
            "x_label": "b",
            "ref_line": init_best_pure,
            "ref_label": "start best",
            "ref_lines": elo_ref_lines,
            "series": prim_series,
        }
    else:
        primary_chart = {
            "id": "wr",
            "group": "league",
            "tag": "league/win_rate",
            "label": "Matchup Win Rate",
            "title": "Live Win Rate vs Past Self & Benchmark Bots (%)",
            "help": "Self-Play Pool = win rate against past snapshots (healthy around 45–55%). Benchmark Bots = win rate against fixed sparring bots (higher is better).",
            "direction": "target",
            "unit": "%",
            "x_label": "iter",
            "y_min": 0,
            "y_max": 100,
            "ref_line": 50.0,
            "ref_label": "50% even",
            "series": [
                _make_series(
                    "pfsp_wr",
                    "Self-Play Pool Win %",
                    [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["pfsp_wr"]} for i, r in enumerate(iters)],
                    bold=True,
                ),
                _make_series(
                    "anc_wr",
                    "Benchmark Bots Win %",
                    [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["anc_wr"]} for i, r in enumerate(iters) if r["anc_wr"] is not None],
                ),
            ],
        }

    # Secondary cards organized by TensorBoard namespaces (eval/, league/, train/, perf/, diag/)
    secondary: List[Dict[str, Any]] = []
    s16_pts = [
        {"x": b["b_num"], "block": b["b_num"], "games": b["total_games"], "rel_h": round(b["elapsed_h"], 3), "y": b["s16_elo"]}
        for b in eval_blocks
        if b["s16_elo"] is not None
    ]
    if s16_pts:
        secondary.append(
            {
                "id": "s16",
                "group": "eval",
                "tag": "eval/arena_elo_16p",
                "label": "16-Planet Elo",
                "title": "Generalization Rating (16-Planet Elo)",
                "help": "Held-out rating on smaller 16-planet maps to confirm the bot generalizes beyond 26-planet boards. Scale sits ~450 pts lower than 26-planet.",
                "direction": "higher",
                "unit": "",
                "x_label": "b",
                "ref_line": 1224.0,
                "ref_label": "WaffleOpt 16p",
                "ref_lines": [
                    {"y": 1224.0, "label": "WaffleOpt 16p (1224)", "optional": True},
                    {"y": 1700.4, "label": "WaffleNN 16p (1700)", "optional": True},
                ],
                "series": [_make_series("s16_elo", "Pure Neural Elo (16p)", s16_pts, bold=True)],
            }
        )
    if iters:
        if eval_blocks:
            secondary.append(
                {
                    "id": "wr",
                    "group": "league",
                    "tag": "league/win_rate",
                    "label": "Matchup Win Rate",
                    "title": "Live Win Rate vs Past Self & Benchmark Bots (%)",
                    "help": "Self-Play Pool = win rate vs past snapshots (healthy ~45–55% as pool strengthens). Benchmark Bots = win rate vs fixed sparring bots (WaffleOpt, Waffle, Sparkyn, Hivemind, Gen 6.5).",
                    "direction": "target",
                    "unit": "%",
                    "x_label": "iter",
                    "y_min": 0,
                    "y_max": 100,
                    "ref_line": 50.0,
                    "ref_label": "50% even",
                    "series": [
                        _make_series(
                            "pfsp_wr",
                            "Self-Play Pool Win %",
                            [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["pfsp_wr"]} for i, r in enumerate(iters)],
                            bold=True,
                        ),
                        _make_series(
                            "anc_wr",
                            "Benchmark Bots Win %",
                            [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["anc_wr"]} for i, r in enumerate(iters) if r["anc_wr"] is not None],
                        ),
                    ],
                }
            )
        secondary.append(
            {
                "id": "kl",
                "group": "train",
                "tag": "train/policy_stability",
                "label": "Update Stability (KL)",
                "title": "Policy Update Shift (KL) & Clipped Fraction",
                "help": "How much the bot's decisions changed in one update. Healthy KL is 0.015–0.030; spiking above 0.045 triggers an automatic safety brake so training stays stable.",
                "direction": "target",
                "unit": "",
                "x_label": "iter",
                "ref_line": 0.03,
                "ref_label": "target KL (0.03)",
                "series": [
                    _make_series(
                        "kl",
                        "Policy Shift (KL)",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["kl"]} for i, r in enumerate(iters)],
                        bold=True,
                    ),
                    _make_series(
                        "clip",
                        "Clipped Updates",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["clip"]} for i, r in enumerate(iters)],
                    ),
                ],
            }
        )
        secondary.append(
            {
                "id": "val_ent",
                "group": "train",
                "tag": "train/value_and_exploration",
                "label": "Value Error & Exploration",
                "title": "Win-Predictor Error & Move Exploration",
                "help": "Value Error = how wrong the bot's win-probability estimate is (lower is better). Exploration = move variety for target & fleet choice (near 0 means getting stuck).",
                "direction": "lower",
                "unit": "",
                "x_label": "iter",
                "series": [
                    _make_series(
                        "val",
                        "Value Error (lower = better)",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["val"]} for i, r in enumerate(iters)],
                        bold=True,
                    ),
                    _make_series(
                        "ent_a",
                        "Target Exploration",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["ent_a"]} for i, r in enumerate(iters)],
                    ),
                    _make_series(
                        "ent_s",
                        "Fleet Exploration",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["ent_s"]} for i, r in enumerate(iters)],
                    ),
                ],
            }
        )
        secondary.append(
            {
                "id": "speed",
                "group": "perf",
                "tag": "perf/throughput",
                "label": "Training Speed",
                "title": "Self-Play Throughput (Games per Minute)",
                "help": "Self-play games completed per minute of wall-clock time. Higher means more experience collected per GPU hour.",
                "direction": "higher",
                "unit": "",
                "x_label": "iter",
                "series": [
                    _make_series(
                        "g_per_m",
                        "Games / min",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["g_per_m"]} for i, r in enumerate(iters)],
                        bold=True,
                    ),
                ],
            }
        )
        secondary.append(
            {
                "id": "step_time",
                "group": "perf",
                "tag": "perf/step_time",
                "label": "Step Time Split",
                "title": "Iteration Time: Game Simulation vs GPU Update (sec)",
                "help": "Seconds spent each iteration running parallel game rollouts vs GPU gradient updates. Lower is faster; reveals where the hardware bottleneck sits.",
                "direction": "lower",
                "unit": "s",
                "x_label": "iter",
                "series": [
                    _make_series(
                        "roll_s",
                        "Game Rollout (sec)",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["roll_s"]} for i, r in enumerate(iters)],
                        bold=True,
                    ),
                    _make_series(
                        "upd_s",
                        "GPU Update (sec)",
                        [{"x": r["iter"], "iter": r["iter"], "games": r["total_games"], "rel_h": iter_rel_h[i], "y": r["upd_s"]} for i, r in enumerate(iters)],
                    ),
                ],
            }
        )
    wn20 = [{"x": b["b_num"], "block": b["b_num"], "games": b["total_games"], "rel_h": round(b["elapsed_h"], 3), "y": b["wn_t20"]} for b in blocks if b["wn_t20"] is not None]
    wn40 = [{"x": b["b_num"], "block": b["b_num"], "games": b["total_games"], "rel_h": round(b["elapsed_h"], 3), "y": b["wn_t40"]} for b in blocks if b["wn_t40"] is not None]
    wo20 = [{"x": b["b_num"], "block": b["b_num"], "games": b["total_games"], "rel_h": round(b["elapsed_h"], 3), "y": b["wo_t20"]} for b in blocks if b["wo_t20"] is not None]
    if wn20 or wn40 or wo20:
        secondary.append(
            {
                "id": "opening",
                "group": "diag",
                "tag": "diag/early_economy",
                "label": "Early Economy Gap",
                "title": "Early-Game Production Lead vs Top Bots (5s & 10s)",
                "help": "Planet production lead or deficit against held-out bots at 5 seconds (tick 20) and 10 seconds (tick 40). Zero = tied; positive = ahead on economy.",
                "direction": "higher",
                "unit": "",
                "x_label": "b",
                "ref_line": 0.0,
                "ref_label": "tied (0)",
                "series": [
                    s
                    for s in (
                        _make_series("wn_t20", "vs WaffleNN @ 5s (tick 20)", wn20, bold=True) if wn20 else None,
                        _make_series("wo_t20", "vs WaffleOpt @ 5s (tick 20)", wo20) if wo20 else None,
                        _make_series("wn_t40", "vs WaffleNN @ 10s (tick 40)", wn40) if wn40 else None,
                    )
                    if s is not None
                ],
            }
        )

    # Plain-English KPIs (with built-in hover explanations)
    p_delta = (best_pure_b["pure_avg"] - init_best_pure) if (best_pure_b and init_best_pure is not None) else None
    best_p_str = f"{best_pure_b['pure_avg']:.1f}" if best_pure_b else (f"{init_best_pure:.1f}" if init_best_pure else "—")
    best_p_sub = (
        f"{best_pure_b['tag']}"
        + (f" ({p_delta:+.1f} this run)" if p_delta is not None else "")
        if best_pure_b
        else "awaiting Block 1 eval"
    )
    if best_search_b:
        s_gain = best_search_b["search_avg"] - (best_search_b["pure_avg"] or 0.0)
        kpi2 = {
            "label": "Best Search Elo (26p)",
            "value": f"{best_search_b['search_avg']:.1f}",
            "sub": f"{best_search_b['tag']} · {s_gain:+.1f} over pure",
            "help": "Highest 20-game rating when adding 1-step physics lookahead scored by the neural value head.",
            "tone": "good" if s_gain > 0 else "neutral",
        }
    else:
        kpi2 = {
            "label": "Latest 16-Planet Elo",
            "value": f"{latest_eval_b['s16_elo']:.1f}" if (latest_eval_b and latest_eval_b["s16_elo"] is not None) else "—",
            "sub": latest_eval_b["tag"] if latest_eval_b else "16-planet generalization",
            "help": "Held-out rating on 16-planet maps to verify generalization beyond 26-planet games.",
            "tone": "neutral",
        }

    kl_status = (
        "healthy"
        if (last_it and last_it["kl"] <= 0.032)
        else ("high — braking" if (last_it and last_it["kl"] > 0.045) else "elevated")
    )
    kpis = [
        {
            "label": "Best Pure Elo (26p)",
            "value": best_p_str,
            "sub": best_p_sub,
            "help": "Highest 20-game held-out tournament rating using the raw neural network alone (~2 ms/turn).",
            "tone": "good" if (p_delta is not None and p_delta > 0) else "neutral",
        },
        kpi2,
        {
            "label": "Total Games Played",
            "value": f"{last_it['total_games']:,}" if last_it else "—",
            "sub": f"{last_it['g_per_m']:.0f} games/min · iter {last_it['iter']}" if last_it else "starting",
            "help": "Cumulative self-play & sparring games trained on so far, plus current games-per-minute throughput.",
            "tone": "neutral",
        },
        {
            "label": "Update Stability (KL)",
            "value": f"{last_it['kl']:.4f}" if last_it else "—",
            "sub": f"{kl_status} · value err {last_it['val']:.3f} · lr {last_it['lr']}" if last_it else "—",
            "help": "Policy shift per update (healthy: 0.015–0.030) and win-predictor error (lower is better).",
            "tone": (
                "good"
                if (last_it and last_it["kl"] <= 0.032)
                else ("warn" if (last_it and last_it["kl"] > 0.045) else "neutral")
            ),
        },
    ]

    # Plain-English health chips (no cryptic wn/wo abbreviations)
    health: List[Dict[str, str]] = []
    diag_blk = next((b for b in reversed(blocks) if b["wn_t20"] is not None or b["wn_t40"] is not None), None)
    if diag_blk and diag_blk["wn_t20"] is not None:
        t20_lbl = f"5s Economy: WaffleNN {diag_blk['wn_t20']:+.0f}" + (f" / WaffleOpt {diag_blk['wo_t20']:+.0f}" if diag_blk["wo_t20"] is not None else "")
        health.append(
            {
                "label": t20_lbl,
                "tone": "good" if diag_blk["wn_t20"] >= -10 else "neutral",
                "help": "Planet production difference at 5 seconds (tick 20) vs held-out WaffleNN and WaffleOpt.",
            }
        )
    if latest_health:
        oh = latest_health["opening_hole"]
        health.append(
            {
                "label": f"10s vs WaffleNN: {latest_health['wn_t40']:+.0f}",
                "tone": "warn" if oh else "good",
                "help": "Planet production difference at 10 seconds (tick 40) vs held-out WaffleNN. Green = healthy opening; amber = falling behind early.",
            }
        )
        health.append(
            {
                "label": f"Midgame: {'Passive' if latest_health['midgame_passive'] else 'Active'}",
                "tone": "warn" if latest_health["midgame_passive"] else "good",
                "help": "Checks whether the bot actively redirects fleets and contests midgame planets.",
            }
        )
        if latest_health["s16_dip"]:
            health.append(
                {
                    "label": "16-Planet Dip",
                    "tone": "warn",
                    "help": "16-planet generalization rating dipped relative to recent blocks.",
                }
            )
    if pool_size is not None:
        health.append(
            {
                "label": f"Self-Play Pool: {pool_size} bots",
                "tone": "neutral",
                "help": "Number of past checkpoints in the prioritized self-play opponent pool.",
            }
        )

    # Plain-English table (clean 20-game averages, no cryptic abbreviations)
    if eval_blocks:
        table_cols = ["Block", "Total Games", "Pure Elo (26p)", "Search Elo (26p)", "16-Planet Elo", "Early Prod vs WaffleNN (5s / 10s)", "Status"]
        table_rows = [
            [
                b["tag"],
                f"{b['total_games']:,}" if b["total_games"] else "—",
                f"{b['pure_avg']:.1f}" if b["pure_avg"] is not None else "—",
                f"{b['search_avg']:.1f}" if b["search_avg"] is not None else "—",
                f"{b['s16_elo']:.1f}" if b["s16_elo"] is not None else "—",
                (
                    f"{b['wn_t20']:+.0f} / {b['wn_t40']:+.0f}"
                    if (b["wn_t20"] is not None and b["wn_t40"] is not None)
                    else (f"— / {b['wn_t40']:+.0f}" if b["wn_t40"] is not None else "—")
                ),
                b["status"],
            ]
            for b in reversed(blocks[-15:])
        ]
    else:
        table_cols = ["Iter", "Total Games", "Games/Min", "Self-Play %", "Bot Spar %", "Shift (KL)", "Value Err", "LR"]
        table_rows = [
            [
                str(r["iter"]),
                f"{r['total_games']:,}",
                f"{r['g_per_m']:.0f}",
                f"{r['pfsp_wr']:.1f}%",
                f"{r['anc_wr']:.1f}%" if r["anc_wr"] is not None else "—",
                f"{r['kl']:.4f}",
                f"{r['val']:.3f}",
                r["lr"],
            ]
            for r in reversed(iters[-15:])
        ]

    meta: Dict[str, str] = {}
    if arch_str:
        meta["arch"] = arch_str
    if envs_str:
        meta["envs"] = envs_str
    if max_hours is not None:
        meta["cap"] = f"{max_hours:.1f}h"
    if blocks:
        meta["blocks"] = f"{blocks[0]['tag']}..{blocks[-1]['tag']}"

    headline_parts = []
    if best_pure_b:
        headline_parts.append(f"pure {best_pure_b['pure_avg']:.1f}")
    if best_search_b:
        headline_parts.append(f"search {best_search_b['search_avg']:.1f}")
    if last_it:
        headline_parts.append(f"{last_it['total_games']:,}g")
    if prs:
        headline_parts.append(f"{len(prs)} PR{'s' if len(prs) != 1 else ''}")

    return {
        "kind": "galcon_gen7",
        "category": "galcon",
        "kind_label": "Galcon Gen 7",
        "title": f"Galcon Gen 7 · {Path(path).parent.name if path.name == 'colab_log.md' else path.stem}",
        "gpu": gpu,
        "prs": prs,
        "health": health,
        "step": cur_step,
        "total_steps": total_steps,
        "step_label": step_label,
        "elapsed_s": elapsed_s,
        "elapsed_points": elapsed_points,
        "is_done": is_done,
        "phase_note": None if is_done else cur_phase,
        "meta": meta,
        "timing": _avg_timing(iters),
        "kpis": kpis,
        "charts": {"primary": primary_chart, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": " · ".join(headline_parts) if headline_parts else "running",
        "_g7_stitch": {
            "blocks": blocks,
            "iters": iters,
            "elapsed_s": elapsed_s or 0.0,
            "gpu": gpu,
            "prs": prs,
            "health": health,
            "latest_health": latest_health,
            "pool_size": pool_size,
            "arch_str": arch_str,
            "envs_str": envs_str,
            "session_tag": _g7_session_short_label(path),
        },
    }


def _parse_galcon_gen6(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    has_sig = bool(G6_WAVE_RE.search(text) or G6_PPO_INIT_RE.search(text) or G6_PPO_ITER_RE.search(text))
    if not has_sig:
        return None

    gpu = _detect_gpu_short(text)
    scoped_prs = re.findall(r"\[pr\]\s+Opened Draft PR\s*->\s*(https://github\.com/\S+/pull/\d+)", text)
    prs = sorted(set(scoped_prs), key=lambda u: int(u.rsplit("/", 1)[-1])) if scoped_prs else [u for u in _extract_prs(text) if "/galcon/" in u.lower()]
    cfg_m = G6_CONFIG_RE.search(text)
    workers = cfg_m.group(1) if cfg_m else None
    batch = cfg_m.group(3) if cfg_m else None

    waves: List[Dict[str, Any]] = []
    cur_w: Optional[Dict[str, Any]] = None
    ppo_iters: List[Dict[str, Any]] = []
    cur_ppo_is_nr = False
    cur_ppo_wave_v = 0
    cur_ppo_init_eval: Optional[float] = None
    cur_ppo_total = 10
    cur_phase = "Initializing"
    init_pure: Optional[float] = None
    init_search: Optional[float] = None
    max_hours: Optional[float] = None
    max_waves: Optional[int] = None
    global_ppo_idx = 0
    ei_attempts = 0
    ei_accepts = 0
    latest_health: Optional[Dict[str, Any]] = None
    latest_steer: Optional[str] = None
    in_eval_table = False

    def _ensure_wave(wv: int, idx: int, tot: int) -> Dict[str, Any]:
        nonlocal cur_w
        w: Dict[str, Any] = {
            "wave_v": wv,
            "idx": idx,
            "total": tot,
            "elapsed_h": 0.0,
            "ei": "—",
            "oracle_wr": None,
            "ppo_init": None,
            "ppo_best": None,
            "ppo_iters": 0,
            "ppo_total": cur_ppo_total,
            "evals": {},
            "pure_avg": None,
            "search_avg": None,
            "nr_elo": None,
            "s16_elo": None,
            "status": "running",
            "duration_min": None,
            "wn_t40": None,
            "wo_t30": None,
            "pr": "",
        }
        waves.append(w)
        cur_w = w
        return w

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue

        m_w = G6_WAVE_RE.search(ln)
        if m_w:
            wv, idx, tot = int(m_w.group(1)), int(m_w.group(2)), int(m_w.group(3))
            el_h, cap_h = float(m_w.group(4)), float(m_w.group(5))
            wp, ws = float(m_w.group(6)), float(m_w.group(7))
            if init_pure is None:
                init_pure, init_search = wp, ws
            max_hours = cap_h
            max_waves = tot
            w = _ensure_wave(wv, idx, tot)
            w["elapsed_h"] = el_h
            cur_ppo_wave_v = wv
            cur_phase = f"Wave v{wv} ({idx}/{tot}) · Starting"
            in_eval_table = False
            continue

        m_col = G6_COLLECT_RE.search(ln)
        if m_col:
            ei_attempts += 1
            if cur_w is not None:
                cur_w["oracle_wr"] = float(m_col.group(5))
                cur_phase = f"Wave v{cur_w['wave_v']} · EI BC ({m_col.group(1)}g, oracle {m_col.group(5)}%)"
            continue

        m_bc = G6_BC_EP_RE.search(ln)
        if m_bc and cur_w is not None:
            cur_phase = f"Wave v{cur_w['wave_v']} · EI {m_bc.group(1)} ep {m_bc.group(2)}/{m_bc.group(3)}"
            continue

        m_eg = G6_EI_GATE_RE.search(ln)
        if m_eg:
            acc = m_eg.group(1) == "ACCEPTED"
            if acc:
                ei_accepts += 1
            if cur_w is not None:
                cur_w["ei"] = f"{'ACC' if acc else 'REJ'} {float(m_eg.group(2)):.1f}%"
                cur_phase = f"Wave v{cur_w['wave_v']} · EI {m_eg.group(1).lower()} ({m_eg.group(2)}% vs {m_eg.group(3)}%)"
            continue

        m_pi = G6_PPO_INIT_RE.search(ln)
        if m_pi:
            cur_ppo_total = int(m_pi.group(1))
            open_ls = float(m_pi.group(3))
            init_pct = float(m_pi.group(8))
            cur_ppo_is_nr = (open_ls == 0.0) and ("wopt:" in ln and "opt26:" not in ln)
            if not cur_ppo_is_nr:
                cur_ppo_init_eval = init_pct
                if cur_w is not None:
                    cur_w["ppo_init"] = init_pct
                    cur_w["ppo_best"] = init_pct
                    cur_w["ppo_total"] = cur_ppo_total
                    cur_phase = f"Wave v{cur_w['wave_v']} · PPO 0/{cur_ppo_total} (init {init_pct:.1f}%)"
            else:
                if cur_w is not None:
                    cur_phase = f"Wave v{cur_w['wave_v']} · Redir-OFF PPO 0/{cur_ppo_total}"
            continue

        m_it = G6_PPO_ITER_RE.search(ln)
        if m_it:
            it_n, it_tot = int(m_it.group(1)), int(m_it.group(2))
            ext_pct = float(m_it.group(6))
            kl = float(m_it.group(9))
            clip = float(m_it.group(10))
            kl_c = float(m_it.group(11))
            lr_s = m_it.group(12)
            open_kl = float(m_it.group(13))
            eval_pct = float(m_it.group(17))
            tail_frag = m_it.group(18) or ""
            is_best = "*BEST*" in tail_frag
            dt_s = float(m_it.group(19)) if m_it.group(19) else None
            if not cur_ppo_is_nr:
                global_ppo_idx += 1
                row = {
                    "g_idx": global_ppo_idx,
                    "wave_v": cur_ppo_wave_v,
                    "iter": it_n,
                    "total_iters": it_tot,
                    "ext_pct": ext_pct,
                    "eval_pct": eval_pct,
                    "kl": kl,
                    "open_kl": open_kl,
                    "clip": clip,
                    "kl_c": kl_c,
                    "lr": lr_s,
                    "is_best": is_best,
                    "dt_s": dt_s,
                }
                ppo_iters.append(row)
                if cur_w is not None:
                    cur_w["ppo_iters"] = it_n
                    cur_w["ppo_total"] = it_tot
                    if cur_w["ppo_best"] is None or eval_pct > cur_w["ppo_best"]:
                        cur_w["ppo_best"] = eval_pct
                    cur_phase = f"Wave v{cur_w['wave_v']} · PPO iter {it_n}/{it_tot} (eval {eval_pct:.1f}%)"
            else:
                if cur_w is not None:
                    cur_phase = f"Wave v{cur_w['wave_v']} · Redir-OFF PPO {it_n}/{it_tot} ({eval_pct:.1f}%)"
            continue

        m_eh = G6_WAVE_EVAL_HDR_RE.search(ln)
        if m_eh:
            wv = int(m_eh.group(1))
            if cur_w is not None and cur_w["wave_v"] == wv:
                cur_w["duration_min"] = float(m_eh.group(2))
                cur_phase = f"Wave v{wv} · Held-Out Eval Complete ({m_eh.group(2)}m)"
            in_eval_table = True
            continue

        if in_eval_table:
            m_er = G6_EVAL_ROW_RE.match(ln)
            if m_er and cur_w is not None:
                suite = m_er.group(1)
                elo = float(m_er.group(2))
                cur_w["evals"][suite] = elo
                ev = cur_w["evals"]
                if "pure_26r_40k" in ev and "pure_26r_50k" in ev:
                    cur_w["pure_avg"] = round(0.5 * (ev["pure_26r_40k"] + ev["pure_26r_50k"]), 1)
                if "search_26r_40k" in ev and "search_26r_50k" in ev:
                    cur_w["search_avg"] = round(0.5 * (ev["search_26r_40k"] + ev["search_26r_50k"]), 1)
                if "pure_26nr_40k" in ev:
                    cur_w["nr_elo"] = ev["pure_26nr_40k"]
                if "pure_16r_40k" in ev:
                    cur_w["s16_elo"] = ev["pure_16r_40k"]
                continue

        m_no = G6_NOOP_RE.search(ln)
        if m_no and cur_w is not None:
            cur_w["status"] = "noop"
            cur_w["duration_min"] = float(m_no.group(2))
            prev_eval = next((w for w in reversed(waves[:-1]) if w["pure_avg"] is not None), None)
            if prev_eval:
                for fk in ("pure_avg", "search_avg", "nr_elo", "s16_elo"):
                    cur_w[fk] = prev_eval[fk]
                cur_w["evals"] = dict(prev_eval["evals"])
            cur_phase = f"Wave v{cur_w['wave_v']} · noop skip ({m_no.group(2)}m)"
            in_eval_table = False
            continue

        m_pr_adv = G6_PROMO_RE.search(ln)
        if m_pr_adv and cur_w is not None:
            cur_w["status"] = "WORK_UP"
            cur_w["pure_avg"] = float(m_pr_adv.group(2))
            cur_w["search_avg"] = float(m_pr_adv.group(3))
            in_eval_table = False
            continue

        m_gk = G6_GATE_KEEP_RE.search(ln)
        if m_gk and cur_w is not None:
            if cur_w["status"] == "running":
                cur_w["status"] = "rejected"
            cur_w["pure_avg"] = float(m_gk.group(2))
            cur_w["search_avg"] = float(m_gk.group(4))
            cur_w["nr_elo"] = float(m_gk.group(6))
            cur_w["s16_elo"] = float(m_gk.group(7))
            in_eval_table = False
            continue

        if "[pr] Opened Draft PR" in ln and cur_w is not None:
            pr_m = PR_URL_RE.search(ln)
            if pr_m:
                cur_w["status"] = "PR_OPEN"
                cur_w["pr"] = pr_m.group(0)
            continue

        m_hl = G6_HEALTH_RE.search(ln)
        if m_hl:
            latest_health = {
                "opening_hole": m_hl.group(1) == "True",
                "wn_t40": float(m_hl.group(2)),
                "wo_t30": float(m_hl.group(3)),
                "midgame_passive": m_hl.group(4) == "True",
                "eval_overfit": m_hl.group(5) == "True",
                "s16_dip": m_hl.group(6) == "True",
                "stagnation": int(m_hl.group(7)),
            }
            if cur_w is not None:
                cur_w["wn_t40"] = latest_health["wn_t40"]
                cur_w["wo_t30"] = latest_health["wo_t30"]
            continue

        m_st = G6_STEER_RE.search(ln)
        if m_st:
            latest_steer = m_st.group(1).strip()
            continue

        if "--- Held-Out Eval:" in ln and cur_w is not None:
            suite_m = re.search(r"/\s*([a-z0-9_]+)\s*---", ln)
            if suite_m:
                cur_phase = f"Wave v{cur_w['wave_v']} · Eval {suite_m.group(1)}"
            continue

        m_sr = G6_SUMMARY_ROW_RE.match(ln)
        if m_sr:
            wv = int(m_sr.group(1))
            tgt_w = next((w for w in waves if w["wave_v"] == wv), None)
            if tgt_w is not None:
                st_tok = m_sr.group(2)
                if tgt_w["status"] != "noop":
                    tgt_w["status"] = st_tok
                tgt_w["pure_avg"] = float(m_sr.group(3))
                tgt_w["evals"]["pure_26r_40k"] = float(m_sr.group(4))
                tgt_w["evals"]["pure_26r_50k"] = float(m_sr.group(5))
                tgt_w["search_avg"] = float(m_sr.group(6))
                tgt_w["nr_elo"] = float(m_sr.group(7))
                tgt_w["s16_elo"] = float(m_sr.group(8))

    is_done = bool(G6_END_RE.search(text) or CLEANUP_RE.search(text))
    completed_waves = [w for w in waves if w["status"] != "running"]
    total_waves = max_waves or (waves[-1]["total"] if waves else None)
    cur_step = len(completed_waves) if is_done else (waves[-1]["idx"] if waves else len(ppo_iters))
    if not waves and ppo_iters:
        total_waves = ppo_iters[-1]["total_iters"]
        cur_step = ppo_iters[-1]["iter"]

    # Elapsed time calculation
    m_clean = None
    for m in CLEANUP_RE.finditer(text):
        m_clean = m
    elapsed_s: Optional[float] = None
    if m_clean:
        elapsed_s = float(m_clean.group(3))
    elif waves:
        last_w = waves[-1]
        base_s = last_w["elapsed_h"] * 3600.0
        if last_w["duration_min"] is not None:
            elapsed_s = base_s + last_w["duration_min"] * 60.0
        else:
            elapsed_s = base_s if base_s > 0 else None

    elapsed_points: List[Tuple[int, float]] = []
    for w in completed_waves:
        if w["duration_min"] is not None:
            elapsed_points.append((w["idx"], w["elapsed_h"] * 3600.0 + w["duration_min"] * 60.0))

    eval_waves = [w for w in waves if w["search_avg"] is not None and w["pure_avg"] is not None]
    best_search_w = max(eval_waves, key=lambda w: w["search_avg"]) if eval_waves else None
    best_pure_w = max(eval_waves, key=lambda w: w["pure_avg"]) if eval_waves else None
    last_ppo = ppo_iters[-1] if ppo_iters else None

    # Primary chart: Held-Out Elo across waves (or live PPO Greedy/Ext % during Wave 1 before first held-out eval)
    if eval_waves:
        search_pts = [
            {
                "x": w["wave_v"],
                "y": w["search_avg"],
                "best": bool(best_search_w and w["wave_v"] == best_search_w["wave_v"]) or w["status"] in ("PR_OPEN", "WORK_UP"),
            }
            for w in eval_waves
        ]
        pure_pts = [
            {"x": w["wave_v"], "y": w["pure_avg"], "best": bool(best_pure_w and w["wave_v"] == best_pure_w["wave_v"])}
            for w in eval_waves
        ]
        prim_series = [
            _make_series("search_26r", "Search26 Avg", search_pts, bold=True),
            _make_series("pure_26r", "Pure26 Avg", pure_pts, bold=False),
        ]
        nr_pts = [{"x": w["wave_v"], "y": w["nr_elo"]} for w in eval_waves if w["nr_elo"] is not None]
        if nr_pts:
            prim_series.append(_make_series("nr_26", "Redir-OFF 26", nr_pts))
        primary_chart = {
            "title": "Held-Out Calibrated Arena Elo (40k + 50k)",
            "unit": "",
            "x_label": "v",
            "ref_line": init_search,
            "ref_label": "init search",
            "series": prim_series,
        }
    else:
        primary_chart = {
            "title": "Live PPO Greedy Eval & Rollout Ext (%)",
            "unit": "%",
            "x_label": "iter",
            "y_min": 0,
            "y_max": 100,
            "ref_line": cur_ppo_init_eval,
            "ref_label": "init",
            "series": [
                _make_series(
                    "eval_pct",
                    "Greedy Eval %",
                    [{"x": r["g_idx"], "y": r["eval_pct"], "best": r["is_best"]} for r in ppo_iters],
                    bold=True,
                ),
                _make_series(
                    "ext_pct",
                    "Rollout Ext %",
                    [{"x": r["g_idx"], "y": r["ext_pct"]} for r in ppo_iters],
                ),
            ],
        }

    # Secondary chart tabs
    secondary: List[Dict[str, Any]] = []
    if ppo_iters and eval_waves:
        secondary.append(
            {
                "id": "ppo_eval",
                "label": "PPO Eval %",
                "title": "PPO Greedy Eval & Fresh Rollout Ext (%) Across Session",
                "unit": "%",
                "x_label": "step",
                "y_min": 0,
                "y_max": 100,
                "series": [
                    _make_series(
                        "eval_pct",
                        "Greedy Eval %",
                        [{"x": r["g_idx"], "y": r["eval_pct"], "best": r["is_best"]} for r in ppo_iters],
                        bold=True,
                    ),
                    _make_series("ext_pct", "Rollout Ext %", [{"x": r["g_idx"], "y": r["ext_pct"]} for r in ppo_iters]),
                ],
            }
        )
    if ppo_iters:
        secondary.append(
            {
                "id": "kl",
                "label": "KL & Clip",
                "title": "PPO Main KL, Open KL & Clip Fraction",
                "unit": "",
                "x_label": "step",
                "series": [
                    _make_series("kl", "Main KL", [{"x": r["g_idx"], "y": r["kl"]} for r in ppo_iters], bold=True),
                    _make_series("open_kl", "Open KL", [{"x": r["g_idx"], "y": r["open_kl"]} for r in ppo_iters]),
                    _make_series("clip", "Clip Frac", [{"x": r["g_idx"], "y": r["clip"]} for r in ppo_iters]),
                ],
            }
        )
    if any("search_26r_40k" in w["evals"] and "search_26r_50k" in w["evals"] for w in eval_waves):
        secondary.append(
            {
                "id": "seeds",
                "label": "40k vs 50k",
                "title": "Cross-Seed Stability (40k vs 50k Held-Out Elo)",
                "unit": "",
                "x_label": "v",
                "series": [
                    _make_series(
                        "s40",
                        "Search 40k",
                        [{"x": w["wave_v"], "y": w["evals"]["search_26r_40k"]} for w in eval_waves if "search_26r_40k" in w["evals"]],
                        bold=True,
                    ),
                    _make_series(
                        "s50",
                        "Search 50k",
                        [{"x": w["wave_v"], "y": w["evals"]["search_26r_50k"]} for w in eval_waves if "search_26r_50k" in w["evals"]],
                        bold=True,
                    ),
                    _make_series(
                        "p40",
                        "Pure 40k",
                        [{"x": w["wave_v"], "y": w["evals"]["pure_26r_40k"]} for w in eval_waves if "pure_26r_40k" in w["evals"]],
                    ),
                    _make_series(
                        "p50",
                        "Pure 50k",
                        [{"x": w["wave_v"], "y": w["evals"]["pure_26r_50k"]} for w in eval_waves if "pure_26r_50k" in w["evals"]],
                    ),
                ],
            }
        )
    s16_pts = [{"x": w["wave_v"], "y": w["s16_elo"]} for w in eval_waves if w["s16_elo"] is not None]
    if s16_pts:
        secondary.append(
            {
                "id": "s16",
                "label": "Standard16",
                "title": "Standard16 Redir-ON Held-Out Elo (40k)",
                "unit": "",
                "x_label": "v",
                "ref_line": 1180.0,
                "ref_label": "1180 target",
                "series": [_make_series("s16_elo", "Pure 16p Elo", s16_pts, bold=True)],
            }
        )
    open_pts_wn = [{"x": w["wave_v"], "y": w["wn_t40"]} for w in waves if w["wn_t40"] is not None]
    open_pts_wo = [{"x": w["wave_v"], "y": w["wo_t30"]} for w in waves if w["wo_t30"] is not None]
    if open_pts_wn or open_pts_wo:
        secondary.append(
            {
                "id": "opening",
                "label": "Opening Δ",
                "title": "Opening Production Deficit vs Wafflenn (t=40) & Waffleopt (t=30)",
                "unit": "",
                "x_label": "v",
                "ref_line": 0.0,
                "ref_label": "even",
                "series": [
                    _make_series("wn_t40", "wn t=40 prod Δ", open_pts_wn, bold=True),
                    _make_series("wo_t30", "wo t=30 prod Δ", open_pts_wo),
                ],
            }
        )
    if any(r["dt_s"] is not None for r in ppo_iters):
        secondary.append(
            {
                "id": "timing",
                "label": "Iter Time",
                "title": "PPO Iteration Wall Time (s)",
                "unit": "s",
                "x_label": "step",
                "series": [
                    _make_series(
                        "dt_s",
                        "s / iter",
                        [{"x": r["g_idx"], "y": r["dt_s"]} for r in ppo_iters if r["dt_s"] is not None],
                        bold=True,
                    )
                ],
            }
        )

    # KPIs
    s_delta = (best_search_w["search_avg"] - init_search) if (best_search_w and init_search is not None) else None
    p_delta = (best_pure_w["pure_avg"] - init_pure) if (best_pure_w and init_pure is not None) else None
    kpis = [
        {
            "label": "Best Search26 Elo",
            "value": f"{best_search_w['search_avg']:.1f}" if best_search_w else (f"{init_search:.1f}" if init_search else "—"),
            "sub": (
                f"v{best_search_w['wave_v']} · {s_delta:+.1f} vs init"
                + (
                    f" ({best_search_w['evals'].get('search_26r_40k', 0):.0f}/{best_search_w['evals'].get('search_26r_50k', 0):.0f})"
                    if "search_26r_50k" in best_search_w["evals"]
                    else ""
                )
                if best_search_w and s_delta is not None
                else ("awaiting first held-out eval")
            ),
            "tone": "good" if (s_delta is not None and s_delta >= 5.0) else "neutral",
        },
        {
            "label": "Best Pure26 Elo",
            "value": f"{best_pure_w['pure_avg']:.1f}" if best_pure_w else (f"{init_pure:.1f}" if init_pure else "—"),
            "sub": (
                f"v{best_pure_w['wave_v']} · {p_delta:+.1f} · s16 {best_pure_w['s16_elo']:.1f}"
                if best_pure_w and p_delta is not None and best_pure_w["s16_elo"] is not None
                else (f"v{best_pure_w['wave_v']} · {p_delta:+.1f}" if best_pure_w and p_delta is not None else "baseline")
            ),
            "tone": "good" if (p_delta is not None and p_delta >= 2.0) else "neutral",
        },
        {
            "label": "Latest PPO Eval",
            "value": _fmt_pct(last_ppo["eval_pct"] if last_ppo else cur_ppo_init_eval),
            "sub": (
                f"v{last_ppo['wave_v']} it {last_ppo['iter']}/{last_ppo['total_iters']} · ext {last_ppo['ext_pct']:.1f}%"
                if last_ppo
                else "initializing PPO"
            ),
            "tone": "good" if (last_ppo and last_ppo["is_best"]) else "neutral",
        },
        {
            "label": "KL / EI Rate",
            "value": f"{last_ppo['kl']:.3f}" if last_ppo else "—",
            "sub": (
                f"open {last_ppo['open_kl']:.3f} · cl {last_ppo['clip']:.2f} · EI {ei_accepts}/{ei_attempts}"
                if last_ppo
                else f"EI {ei_accepts}/{ei_attempts}"
            ),
            "tone": "warn" if (last_ppo and last_ppo["kl"] > 0.08) else "neutral",
        },
    ]

    # Health chips
    health: List[Dict[str, str]] = []
    if latest_health:
        oh = latest_health["opening_hole"]
        health.append(
            {
                "label": f"open_hole {'YES' if oh else 'OK'} (wn {latest_health['wn_t40']:+.0f})",
                "tone": "warn" if oh else "good",
            }
        )
        if latest_health["s16_dip"]:
            health.append({"label": "s16_dip (<1180)", "tone": "warn"})
        if latest_health["eval_overfit"]:
            health.append({"label": "eval_overfit", "tone": "warn"})
        if latest_health["stagnation"] >= 2:
            health.append({"label": f"stagnation {latest_health['stagnation']}w", "tone": "warn"})
    if ei_attempts > 0:
        health.append({"label": f"EI {ei_accepts}/{ei_attempts}", "tone": "good" if ei_accepts > 0 else "neutral"})
    if latest_steer:
        health.append({"label": f"steer: {latest_steer[:72]}", "tone": "neutral"})

    # Table: wave scorecard if >=1 wave exists, else PPO iterations
    if waves:
        table_cols = ["Wave", "Status", "Search26", "Pure26", "s16", "PPO Best", "EI"]
        table_rows = [
            [
                f"v{w['wave_v']}",
                w["status"],
                f"{w['search_avg']:.1f}" if w["search_avg"] is not None else "—",
                f"{w['pure_avg']:.1f}" if w["pure_avg"] is not None else "—",
                f"{w['s16_elo']:.1f}" if w["s16_elo"] is not None else "—",
                f"{w['ppo_best']:.1f}%" if w["ppo_best"] is not None else "—",
                w["ei"],
            ]
            for w in reversed(waves[-15:])
        ]
    else:
        table_cols = ["Iter", "Eval %", "Ext %", "Main KL", "Open KL", "Clip", "Time"]
        table_rows = [
            [
                f"{r['iter']}/{r['total_iters']}",
                f"{r['eval_pct']:.1f}%{'*' if r['is_best'] else ''}",
                f"{r['ext_pct']:.1f}%",
                f"{r['kl']:.3f}",
                f"{r['open_kl']:.3f}",
                f"{r['clip']:.2f}",
                f"{r['dt_s']:.0f}s" if r["dt_s"] is not None else "—",
            ]
            for r in reversed(ppo_iters[-15:])
        ]

    meta: Dict[str, str] = {}
    if workers:
        meta["workers"] = workers
    if batch:
        meta["batch"] = batch
    if max_hours is not None:
        meta["cap"] = f"{max_hours:.1f}h"
    if waves:
        meta["waves"] = f"v{waves[0]['wave_v']}..v{waves[-1]['wave_v']}"

    headline_parts = []
    if best_search_w:
        headline_parts.append(f"search {best_search_w['search_avg']:.1f}")
    if best_pure_w:
        headline_parts.append(f"pure {best_pure_w['pure_avg']:.1f}")
    if not headline_parts and last_ppo:
        headline_parts.append(f"eval {last_ppo['eval_pct']:.1f}%")
    if prs:
        headline_parts.append(f"{len(prs)} PR{'s' if len(prs) != 1 else ''}")

    return {
        "kind": "galcon_gen6",
        "category": "galcon",
        "kind_label": "Galcon Gen 6.5",
        "title": f"Galcon Gen 6.5 · {Path(path).parent.name if path.name == 'colab_log.md' else path.stem}",
        "gpu": gpu,
        "prs": prs,
        "health": health,
        "step": cur_step,
        "total_steps": total_waves,
        "step_label": "wave" if waves else "iter",
        "elapsed_s": elapsed_s,
        "elapsed_points": elapsed_points,
        "is_done": is_done,
        "phase_note": None if is_done else cur_phase,
        "meta": meta,
        "timing": None,
        "kpis": kpis,
        "charts": {"primary": primary_chart, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": " · ".join(headline_parts) if headline_parts else "running",
    }


def _parse_agi_gtoc(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    if not (GTOC_WAVE_RE.search(text) or GTOC_PROMO_RE.search(text) or "[gpu_parallel_search]" in text):
        return None

    gpu = _detect_gpu_short(text)
    scoped_prs = re.findall(r"\[DRAFT PR OPENED\]\s+#\d+\s*->\s*(https://github\.com/\S+/pull/\d+)", text)
    prs = sorted(set(scoped_prs), key=lambda u: int(u.rsplit("/", 1)[-1])) if scoped_prs else [u for u in _extract_prs(text) if "gtoc" in u.lower()]
    ctrl_m = GTOC_CONTROL_RE.search(text)
    control_j = float(ctrl_m.group(1)) if ctrl_m else None

    waves: List[Dict[str, Any]] = []
    cur_w: Optional[Dict[str, Any]] = None
    promoted_list: List[Dict[str, Any]] = []
    top_candidates: List[Dict[str, Any]] = []
    final_bars = ""
    cur_phase = "Initializing"

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue

        m_w = GTOC_WAVE_RE.search(ln)
        if m_w:
            idx = len(waves) + 1
            cur_w = {
                "idx": idx,
                "tag": f"v{m_w.group(1)}",
                "total": int(m_w.group(2)),
                "seed": m_w.group(3),
                "elapsed_h": float(m_w.group(4)),
                "best_j300": None,
                "best_dj300": None,
                "verified": 0,
                "promoted": 0,
                "gate_done": False,
            }
            waves.append(cur_w)
            cur_phase = f"Wave {cur_w['tag']}/{cur_w['total']} (seed {cur_w['seed']})"
            continue

        m_ver = GTOC_VERIFIED_RE.search(ln)
        if m_ver and cur_w is not None:
            cur_w["verified"] += 1
            continue

        m_pt = GTOC_PARTNER_RE.search(ln)
        if m_pt and cur_w is not None:
            jv = float(m_pt.group(1))
            if cur_w["best_j300"] is None or jv > cur_w["best_j300"]:
                cur_w["best_j300"] = jv
                if control_j is not None:
                    cur_w["best_dj300"] = round(jv - control_j, 2)
            continue

        m_tr = GTOC_TABLE_ROW_RE.match(ln)
        if m_tr:
            j300 = float(m_tr.group(4))
            dj300 = float(m_tr.group(5))
            j500 = float(m_tr.group(6)) if m_tr.group(6) != "-" else None
            cand = {
                "rank": int(m_tr.group(1)) if m_tr.group(1) else None,
                "source": m_tr.group(2) or (f"wave_{cur_w['idx']}" if cur_w else "search"),
                "label": m_tr.group(3),
                "j300": j300,
                "dj300": dj300,
                "j500": j500,
                "er": float(m_tr.group(9)),
                "eth": float(m_tr.group(10)),
            }
            if cand["rank"] is not None:
                top_candidates.append(cand)
            elif cur_w is not None and (cur_w["best_j300"] is None or j300 > cur_w["best_j300"]):
                cur_w["best_j300"] = j300
                cur_w["best_dj300"] = dj300
            continue

        m_g = GTOC_GATE_RE.search(ln)
        if m_g and cur_w is not None:
            cur_w["promoted"] = int(m_g.group(2))
            cur_w["gate_done"] = True
            cur_phase = f"Wave {cur_w['tag']} gate: {cur_w['promoted']} promoted"
            continue

        m_p = GTOC_PROMO_RE.search(ln)
        if m_p:
            j300 = float(m_p.group(3))
            dj = float(m_p.group(4))
            promoted_list.append(
                {
                    "cat": m_p.group(1),
                    "label": m_p.group(2),
                    "j300": j300,
                    "margin": dj,
                    "bar": float(m_p.group(5)),
                    "j500": float(m_p.group(6)) if m_p.group(6) else None,
                }
            )
            if cur_w is not None and (cur_w["best_j300"] is None or j300 > cur_w["best_j300"]):
                cur_w["best_j300"] = j300
                cur_w["best_dj300"] = round(j300 - control_j, 2) if control_j is not None else dj
            continue

        m_fb = GTOC_BAR_RE.search(ln)
        if m_fb:
            final_bars = m_fb.group(1).strip()

    is_done = bool(GTOC_DONE_RE.search(text) or CLEANUP_RE.search(text))
    total_waves = waves[-1]["total"] if waves else None
    cur_step = len([w for w in waves if w["gate_done"]]) if is_done else len(waves)

    m_clean = None
    for m in CLEANUP_RE.finditer(text):
        m_clean = m
    elapsed_s = float(m_clean.group(3)) if m_clean else (waves[-1]["elapsed_h"] * 3600.0 if waves else None)
    elapsed_points = [(w["idx"], w["elapsed_h"] * 3600.0) for w in waves if w["elapsed_h"] > 0]

    # Best J300 across promoted, leaderboard, and per-wave highs
    all_j = [p["j300"] for p in promoted_list] + [c["j300"] for c in top_candidates] + [w["best_j300"] for w in waves if w["best_j300"] is not None]
    best_j300 = max(all_j) if all_j else None
    best_dj = (best_j300 - control_j) if (best_j300 is not None and control_j is not None) else None

    wave_j_pts = []
    cum_j_pts = []
    running_max = control_j or 0.0
    for w in waves:
        if w["best_j300"] is not None:
            running_max = max(running_max, w["best_j300"])
            wave_j_pts.append({"x": w["idx"], "y": w["best_j300"], "best": w["promoted"] > 0})
            cum_j_pts.append({"x": w["idx"], "y": running_max, "best": False})

    primary_chart = {
        "title": "Wave Best J300 vs Control Baseline",
        "unit": "",
        "x_label": "wave",
        "ref_line": control_j,
        "ref_label": f"control {control_j:.1f}" if control_j else None,
        "series": [
            _make_series("wave_j300", "Wave Best J300", wave_j_pts, bold=True),
            _make_series("cum_j300", "Session Max J300", cum_j_pts),
        ],
    }

    secondary: List[Dict[str, Any]] = []
    dj_pts = [{"x": w["idx"], "y": w["best_dj300"], "best": w["promoted"] > 0} for w in waves if w["best_dj300"] is not None]
    if dj_pts:
        secondary.append(
            {
                "id": "dj300",
                "label": "ΔJ300",
                "title": "Wave Best ΔJ300 vs Control",
                "unit": "",
                "x_label": "wave",
                "ref_line": 0.0,
                "ref_label": "0",
                "series": [_make_series("dj300", "ΔJ300", dj_pts, bold=True)],
            }
        )
    if waves:
        secondary.append(
            {
                "id": "verified",
                "label": "Verified / Promoted",
                "title": "Verified Novel Ships & Promoted Winners per Wave",
                "unit": "",
                "x_label": "wave",
                "series": [
                    _make_series("verified", "Verified Ships", [{"x": w["idx"], "y": w["verified"]} for w in waves], bold=True),
                    _make_series("promoted", "Promoted", [{"x": w["idx"], "y": w["promoted"]} for w in waves]),
                ],
            }
        )

    tot_promo = sum(w["promoted"] for w in waves) or len(promoted_list)
    tot_ver = sum(w["verified"] for w in waves)
    kpis = [
        {
            "label": "Best J300",
            "value": f"{best_j300:.2f}" if best_j300 is not None else "—",
            "sub": f"{best_dj:+.2f} vs ctrl {control_j:.2f}" if best_dj is not None and control_j is not None else "searching",
            "tone": "good" if (best_dj is not None and best_dj > 0) else "neutral",
        },
        {
            "label": "Promoted / PRs",
            "value": f"{tot_promo} / {len(prs)}",
            "sub": f"{tot_ver} verified ships" if tot_ver else f"{len(waves)} waves",
            "tone": "good" if tot_promo > 0 else "neutral",
        },
        {
            "label": "Control J300",
            "value": f"{control_j:.2f}" if control_j is not None else "—",
            "sub": "base solution",
            "tone": "neutral",
        },
        {
            "label": "Best J500",
            "value": f"{max((p['j500'] for p in promoted_list if p['j500']), default=0):.2f}" if any(p["j500"] for p in promoted_list) else "—",
            "sub": "500-sweep confirm",
            "tone": "neutral",
        },
    ]

    health: List[Dict[str, str]] = []
    if final_bars:
        health.append({"label": f"bars: {final_bars[:72]}", "tone": "neutral"})

    if top_candidates:
        table_cols = ["#", "Label", "J300", "dJ300", "J500", "Er", "Eth"]
        table_rows = [
            [
                str(c["rank"] or i + 1),
                c["label"][-26:],
                f"{c['j300']:.2f}",
                f"{c['dj300']:+.2f}",
                f"{c['j500']:.2f}" if c["j500"] is not None else "—",
                f"{c['er']:.3f}",
                f"{c['eth']:.3f}",
            ]
            for i, c in enumerate(top_candidates[:12])
        ]
    else:
        table_cols = ["Wave", "Seed", "Best J300", "ΔJ300", "Verified", "Promoted"]
        table_rows = [
            [
                w["tag"],
                w["seed"],
                f"{w['best_j300']:.2f}" if w["best_j300"] is not None else "—",
                f"{w['best_dj300']:+.2f}" if w["best_dj300"] is not None else "—",
                str(w["verified"]),
                str(w["promoted"]),
            ]
            for w in reversed(waves[-15:])
        ]

    hl = f"best J300 {best_j300:.2f}" if best_j300 is not None else f"{len(waves)} waves"
    if best_dj is not None:
        hl += f" ({best_dj:+.1f})"
    if prs:
        hl += f" · {len(prs)} PR"

    return {
        "kind": "agi_gtoc",
        "category": "gtoc",
        "kind_label": "AGI-GTOC Search",
        "title": f"AGI-GTOC · {Path(path).parent.name if path.name == 'colab_log.md' else path.stem}",
        "gpu": gpu,
        "prs": prs,
        "health": health,
        "step": cur_step,
        "total_steps": total_waves,
        "step_label": "wave",
        "elapsed_s": elapsed_s,
        "elapsed_points": elapsed_points,
        "is_done": is_done,
        "phase_note": None if is_done else cur_phase,
        "meta": {"control": f"{control_j:.2f}"} if control_j else {},
        "timing": None,
        "kpis": kpis,
        "charts": {"primary": primary_chart, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": hl,
    }


def _parse_exoplanet(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    has_shard = bool(EXO_SHARD_RE.search(text))
    has_star = bool(EXO_STAR_RE.search(text))
    if not (has_shard or has_star):
        return None

    gpu = _detect_gpu_short(text)
    scoped_prs = re.findall(r"\[publish\]\s+opened Draft PR:\s*(https://github\.com/\S+/pull/\d+)", text)
    prs = sorted(set(scoped_prs), key=lambda u: int(u.rsplit("/", 1)[-1])) if scoped_prs else [u for u in _extract_prs(text) if "exoplanet" in u.lower()]
    cpu_m = EXO_CPU_RE.search(text)
    cpu_th = cpu_m.group(1) if cpu_m else None

    shards: List[Dict[str, Any]] = []
    cur_shard: Optional[Dict[str, Any]] = None
    total_shards: Optional[int] = None
    star_cur = 0
    star_tot = 0
    clean_hits: List[Dict[str, Any]] = []
    flagged_count = 0
    clean_count = 0
    high_sde_clean = 0
    star_sec_samples: List[Tuple[int, float]] = []
    sde_buckets: List[Dict[str, Any]] = []
    bucket_sdes: List[float] = []
    bucket_clean = 0
    bucket_n = 0
    bucket_idx = 0

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue

        m_sh = EXO_SHARD_RE.match(ln)
        if m_sh:
            cur_n, tot_n = int(m_sh.group(1)), int(m_sh.group(2))
            total_shards = tot_n
            cur_shard = {
                "idx": cur_n,
                "total": tot_n,
                "tag": m_sh.group(3),
                "elapsed_h": float(m_sh.group(4)) if m_sh.group(4) else None,
                "disk_gib": float(m_sh.group(5)) if m_sh.group(5) else None,
                "stars": 0,
                "star_tot": 0,
                "clean": 0,
                "high_sde": 0,
            }
            shards.append(cur_shard)
            star_cur = 0
            star_tot = 0
            continue

        m_st = EXO_STAR_RE.match(ln)
        if m_st:
            sc, st_n = int(m_st.group(1)), int(m_st.group(2))
            tic = m_st.group(3)
            sec = float(m_st.group(4))
            per = float(m_st.group(5))
            sde = float(m_st.group(6))
            snr = float(m_st.group(7))
            flags = m_st.group(8).strip()
            star_cur, star_tot = sc, st_n
            is_clean = not flags
            if is_clean:
                clean_count += 1
                if sde >= 10.0:
                    high_sde_clean += 1
                    clean_hits.append(
                        {
                            "tic": tic,
                            "shard": cur_shard["tag"] if cur_shard else "—",
                            "p": per,
                            "sde": sde,
                            "snr": snr,
                        }
                    )
            else:
                flagged_count += 1
            if cur_shard is not None:
                cur_shard["stars"] = sc
                cur_shard["star_tot"] = st_n
                if is_clean:
                    cur_shard["clean"] += 1
                    if sde >= 10.0:
                        cur_shard["high_sde"] += 1

            bucket_sdes.append(sde)
            bucket_clean += 1 if (is_clean and sde >= 10.0) else 0
            bucket_n += 1
            if bucket_n >= 100:
                bucket_idx += 1
                sde_buckets.append(
                    {
                        "x": bucket_idx * 100,
                        "mean_sde": round(statistics.mean(bucket_sdes), 2),
                        "max_sde": round(max(bucket_sdes), 2),
                        "hi_pct": round(100.0 * bucket_clean / bucket_n, 1),
                        "sec": round(sec, 1),
                    }
                )
                star_sec_samples.append((bucket_idx * 100, sec))
                bucket_sdes = []
                bucket_clean = 0
                bucket_n = 0

    if bucket_n > 0:
        bucket_idx += 1
        sde_buckets.append(
            {
                "x": (bucket_idx - 1) * 100 + bucket_n,
                "mean_sde": round(statistics.mean(bucket_sdes), 2),
                "max_sde": round(max(bucket_sdes), 2),
                "hi_pct": round(100.0 * bucket_clean / bucket_n, 1),
                "sec": round(star_sec_samples[-1][1], 1) if star_sec_samples else 0.0,
            }
        )

    m_clean = None
    for m in CLEANUP_RE.finditer(text):
        m_clean = m
    is_done = bool(m_clean or EXO_DONE_RE.search(text))
    if not is_done and cur_shard and total_shards and cur_shard["idx"] >= total_shards and star_tot > 0 and star_cur >= star_tot and prs:
        is_done = True

    # Progress: use star progress within current shard, or shard progress across multi-shard run
    if total_shards and cur_shard:
        shard_frac = (star_cur / star_tot) if star_tot > 0 else 0.0
        overall_pct = 100.0 if is_done else round(100.0 * ((cur_shard["idx"] - 1) + shard_frac) / total_shards, 1)
        step = star_cur if star_tot > 0 else cur_shard["idx"]
        total_steps = star_tot if star_tot > 0 else total_shards
        step_label = "star" if star_tot > 0 else "shard"
        phase_note = f"Shard {cur_shard['idx']}/{total_shards} ({cur_shard['tag']}) · {overall_pct:.1f}% overall"
    else:
        step = star_cur
        total_steps = star_tot or None
        step_label = "star"
        phase_note = f"Scanning TIC lightcurves ({star_cur:,}/{star_tot:,})" if star_tot else None

    m_fin = None
    for m in EXO_FIN_RE.finditer(text):
        m_fin = m
    elapsed_s: Optional[float] = None
    if m_clean:
        elapsed_s = float(m_clean.group(3))
    elif m_fin:
        elapsed_s = float(m_fin.group(1)) * 60.0
    elif cur_shard and cur_shard["elapsed_h"] is not None:
        elapsed_s = cur_shard["elapsed_h"] * 3600.0

    # Keep top clean high-SDE detections sorted by SDE descending
    clean_hits.sort(key=lambda h: (-h["sde"], -h["snr"]))
    top_hits = clean_hits[:15]
    tot_seen = clean_count + flagged_count
    clean_pct = (100.0 * clean_count / tot_seen) if tot_seen > 0 else None
    max_sde = top_hits[0]["sde"] if top_hits else (max((b["max_sde"] for b in sde_buckets), default=None))

    primary_chart = {
        "title": "Transit Detection SDE (per 100-star window)",
        "unit": "",
        "x_label": "stars",
        "ref_line": 10.0,
        "ref_label": "SDE 10",
        "series": [
            _make_series("max_sde", "Window Max SDE", [{"x": b["x"], "y": b["max_sde"], "best": b["max_sde"] >= 14.0} for b in sde_buckets], bold=True),
            _make_series("mean_sde", "Mean SDE", [{"x": b["x"], "y": b["mean_sde"]} for b in sde_buckets]),
        ],
    }

    secondary: List[Dict[str, Any]] = []
    if sde_buckets:
        secondary.append(
            {
                "id": "hit_rate",
                "label": "Clean SDE>=10 %",
                "title": "Clean High-SDE Candidate Rate (% per 100 stars)",
                "unit": "%",
                "x_label": "stars",
                "series": [_make_series("hi_pct", "Clean SDE>=10 %", [{"x": b["x"], "y": b["hi_pct"]} for b in sde_buckets], bold=True)],
            }
        )
    if star_sec_samples:
        secondary.append(
            {
                "id": "throughput",
                "label": "Star Time",
                "title": "Per-Star GPU+Vet Latency (s)",
                "unit": "s",
                "x_label": "stars",
                "series": [_make_series("sec", "s / star", [{"x": x, "y": s} for x, s in star_sec_samples], bold=True)],
            }
        )

    kpis = [
        {
            "label": "Shard Progress",
            "value": f"{cur_shard['idx']}/{total_shards}" if (cur_shard and total_shards) else f"{star_cur:,}",
            "sub": f"{cur_shard['tag']} · {star_cur:,}/{star_tot:,} stars" if cur_shard and star_tot else f"{tot_seen:,} parsed",
            "tone": "good" if is_done else "neutral",
        },
        {
            "label": "Clean SDE >= 10",
            "value": f"{high_sde_clean:,}",
            "sub": f"max SDE {max_sde:.1f}" if max_sde is not None else "scanning",
            "tone": "good" if high_sde_clean > 0 else "neutral",
        },
        {
            "label": "Clean Rate",
            "value": _fmt_pct(clean_pct),
            "sub": f"{clean_count:,} clean · {flagged_count:,} flagged",
            "tone": "neutral",
        },
        {
            "label": "Draft PRs",
            "value": str(len(prs)),
            "sub": f"disk {cur_shard['disk_gib']:.0f} GiB free" if (cur_shard and cur_shard["disk_gib"] is not None) else "shards published",
            "tone": "good" if prs else "neutral",
        },
    ]

    health: List[Dict[str, str]] = []
    if cur_shard and cur_shard["disk_gib"] is not None:
        health.append(
            {
                "label": f"disk {cur_shard['disk_gib']:.1f} GiB free",
                "tone": "warn" if cur_shard["disk_gib"] < 20.0 else "good",
            }
        )
    if top_hits:
        health.append({"label": f"top TIC {top_hits[0]['tic']} (SDE {top_hits[0]['sde']:.1f}, P={top_hits[0]['p']:.2f}d)", "tone": "good"})

    table_cols = ["TIC", "Shard", "Period (d)", "SDE", "SNR"]
    table_rows = [
        [h["tic"], h["shard"][-18:], f"{h['p']:.4f}", f"{h['sde']:.1f}", f"{h['snr']:.1f}"]
        for h in top_hits
    ]

    meta: Dict[str, str] = {}
    if cpu_th:
        meta["threads"] = cpu_th
    if cur_shard:
        meta["shard"] = cur_shard["tag"]

    hl_parts = []
    if cur_shard and total_shards:
        hl_parts.append(f"shard {cur_shard['idx']}/{total_shards}")
    if star_tot > 0:
        hl_parts.append(f"{star_cur:,}/{star_tot:,} stars")
    if high_sde_clean > 0:
        hl_parts.append(f"{high_sde_clean} SDE>=10")
    if prs:
        hl_parts.append(f"{len(prs)} PR")

    return {
        "kind": "exoplanet",
        "category": "exoplanet",
        "kind_label": "Exoplanet Hunt",
        "title": f"Exoplanet · {Path(path).parent.name if path.name == 'colab_log.md' else path.stem}",
        "gpu": gpu,
        "prs": prs,
        "health": health,
        "step": step,
        "total_steps": total_steps,
        "step_label": step_label,
        "elapsed_s": elapsed_s,
        "elapsed_points": [],
        "is_done": is_done,
        "phase_note": None if is_done else phase_note,
        "meta": meta,
        "timing": None,
        "kpis": kpis,
        "charts": {"primary": primary_chart, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": " · ".join(hl_parts) if hl_parts else "scanning",
    }


# ---------------------------------------------------------------------------
# Legacy Parsers (Orbit Wars PPO, Soft-KD, Galcon Gen4 PPO/Sup, JSONL, Generic)
# ---------------------------------------------------------------------------


def _parse_orbit_ppo(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    hdr_m = OW_PPO_HDR_RE.search(text)
    base_m = OW_PPO_BASE_RE.search(text)
    lines = text.splitlines()
    rows: List[Dict[str, Any]] = []
    for ln in lines:
        m = OW_PPO_ITER_RE.match(ln)
        if m:
            evals = _parse_pct_pairs(m.group(19) or "")
            is_best = "*BEST*" in (m.group(19) or "")
            rows.append(
                {
                    "step": int(m.group(1)),
                    "total_steps": int(m.group(2)),
                    "elapsed_s": float(m.group(3)),
                    "roll_s": float(m.group(4)) if m.group(4) else None,
                    "upd_s": float(m.group(5)) if m.group(5) else None,
                    "states": int(m.group(6)),
                    "rollout_wr": float(m.group(7)),
                    "wr_4p": float(m.group(10)) if m.group(10) else None,
                    "rk_4p": float(m.group(11)) if m.group(11) else None,
                    "rew": float(m.group(12)),
                    "kl": float(m.group(13)),
                    "akl": float(m.group(14)),
                    "ent": float(m.group(15)),
                    "vl": float(m.group(16)),
                    "aux": float(m.group(17)) if m.group(17) else None,
                    "eval_games": int(m.group(18)) if m.group(18) else None,
                    "evals": evals,
                    "is_best": is_best,
                }
            )

    if not hdr_m and not base_m and not rows:
        return None

    ckpt = Path(hdr_m.group(1)).stem if hdr_m else "orbit_ppo"
    device = hdr_m.group(2) if hdr_m and hdr_m.group(2) else None
    total_steps = int(hdr_m.group(3)) if hdr_m and hdr_m.group(3) else (rows[-1]["total_steps"] if rows else None)
    workers = hdr_m.group(4) if hdr_m else None
    lr = hdr_m.group(5) if hdr_m else None

    base_evals = _parse_pct_pairs(base_m.group(2)) if base_m else OrderedDict()
    cur_step = rows[-1]["step"] if rows else 0
    is_done = bool(OW_PPO_DONE_RE.search(text)) or (total_steps is not None and cur_step >= total_steps and cur_step > 0)

    eval_keys: List[str] = []
    for k in base_evals:
        if k not in eval_keys:
            eval_keys.append(k)
    for r in rows:
        for k in r["evals"]:
            if k not in eval_keys:
                eval_keys.append(k)
    if "avg" in eval_keys:
        eval_keys = ["avg"] + [k for k in eval_keys if k != "avg"]

    primary_series: List[Dict[str, Any]] = []
    for k in eval_keys:
        pts: List[Dict[str, Any]] = []
        if k in base_evals:
            pts.append({"x": 0, "y": base_evals[k], "best": False})
        for r in rows:
            if k in r["evals"]:
                pts.append({"x": r["step"], "y": r["evals"][k], "best": r["is_best"] if k == "avg" else False})
        if pts:
            lbl = "Eval Avg" if k == "avg" else k
            primary_series.append(_make_series(k, lbl, pts, bold=(k == "avg")))

    best_eval: Optional[Tuple[int, float]] = None
    latest_eval: Optional[Tuple[int, float]] = None
    if "avg" in base_evals:
        best_eval = (0, base_evals["avg"])
        latest_eval = (0, base_evals["avg"])
    for r in rows:
        if "avg" in r["evals"]:
            val = r["evals"]["avg"]
            latest_eval = (r["step"], val)
            if best_eval is None or val >= best_eval[1]:
                best_eval = (r["step"], val)

    secondary = [
        {
            "id": "kl",
            "label": "KL & Anchor",
            "title": "KL & Anchor Divergence",
            "unit": "",
            "series": [
                _make_series("kl", "KL", [{"x": r["step"], "y": r["kl"]} for r in rows], bold=True),
                _make_series("akl", "Anchor KL", [{"x": r["step"], "y": r["akl"]} for r in rows]),
            ],
        },
        {
            "id": "vl",
            "label": "Value Loss",
            "title": "Critic Value Loss",
            "unit": "",
            "series": [_make_series("vl", "Value Loss", [{"x": r["step"], "y": r["vl"]} for r in rows], bold=True)],
        },
        {
            "id": "ent",
            "label": "Entropy",
            "title": "Policy Entropy",
            "unit": "",
            "series": [_make_series("ent", "Entropy", [{"x": r["step"], "y": r["ent"]} for r in rows], bold=True)],
        },
        {
            "id": "rollout",
            "label": "2P Rollout %",
            "title": "Self-Play & League Rollout Win Rate (%)",
            "unit": "%",
            "y_min": 0,
            "y_max": 100,
            "ref_line": 50.0,
            "ref_label": "50%",
            "series": [_make_series("rollout_wr", "2P Win %", [{"x": r["step"], "y": r["rollout_wr"]} for r in rows], bold=True)],
        },
    ]
    if any(r["aux"] is not None for r in rows):
        secondary.append(
            {
                "id": "aux",
                "label": "Aux t+10 %",
                "title": "Future Ownership Aux Accuracy (%)",
                "unit": "%",
                "y_min": 50,
                "y_max": 100,
                "series": [
                    _make_series(
                        "aux",
                        "Aux Own %",
                        [{"x": r["step"], "y": r["aux"]} for r in rows if r["aux"] is not None],
                        bold=True,
                    )
                ],
            }
        )
    if any(r["roll_s"] is not None for r in rows):
        secondary.append(
            {
                "id": "timing",
                "label": "Step Time",
                "title": "Iteration Time Breakdown (s)",
                "unit": "s",
                "series": [
                    _make_series("roll_s", "Rollout (s)", [{"x": r["step"], "y": r["roll_s"]} for r in rows if r["roll_s"] is not None], bold=True),
                    _make_series("upd_s", "Update (s)", [{"x": r["step"], "y": r["upd_s"]} for r in rows if r["upd_s"] is not None]),
                ],
            }
        )

    last = rows[-1] if rows else None
    kpis = [
        {
            "label": "Best Eval Avg",
            "value": _fmt_pct(best_eval[1]) if best_eval else "—",
            "sub": (
                f"@ iter {best_eval[0]}" + (f" (base {base_evals['avg']:.1f}%)" if "avg" in base_evals and best_eval[0] > 0 else "")
                if best_eval
                else "awaiting first eval"
            ),
            "tone": "good" if best_eval and "avg" in base_evals and best_eval[1] > base_evals["avg"] else "neutral",
        },
        {
            "label": "Latest Eval Avg" if latest_eval else "2P Rollout WR",
            "value": _fmt_pct(latest_eval[1]) if latest_eval else _fmt_pct(last["rollout_wr"] if last else None),
            "sub": (
                f"@ iter {latest_eval[0]} · 2P {_fmt_pct(last['rollout_wr'] if last else None)}"
                if latest_eval and last
                else (f"rew {last['rew']:+.2f}" if last else "running baseline eval")
            ),
            "tone": "neutral",
        },
        {
            "label": "Aux Own t+10",
            "value": _fmt_pct(last["aux"] if last else None),
            "sub": f"states {last['states']:,}" if last else "—",
            "tone": "neutral",
        },
        {
            "label": "Policy KL / VL",
            "value": _fmt_num(last["kl"], 4) if last else "—",
            "sub": f"ent {last['ent']:.3f} · vl {last['vl']:.3f}" if last else "—",
            "tone": "neutral",
        },
    ]

    table_cols = ["Iter", "Eval Avg", "2P WR", "KL", "Ent", "VL", "Aux %"]
    table_rows = []
    for r in reversed(rows[-15:]):
        ev_avg = f"{r['evals']['avg']:.1f}%{'*' if r['is_best'] else ''}" if "avg" in r["evals"] else "—"
        table_rows.append(
            [
                f"{r['step']}/{r['total_steps']}",
                ev_avg,
                f"{r['rollout_wr']:.1f}%",
                f"{r['kl']:.4f}",
                f"{r['ent']:.3f}",
                f"{r['vl']:.3f}",
                f"{r['aux']:.1f}%" if r["aux"] is not None else "—",
            ]
        )

    headline_parts = []
    if best_eval:
        headline_parts.append(f"best {best_eval[1]:.1f}%")
    if last and last["aux"] is not None:
        headline_parts.append(f"aux {last['aux']:.1f}%")
    elif last:
        headline_parts.append(f"2P {last['rollout_wr']:.1f}%")

    return {
        "kind": "orbit_ppo",
        "category": "orbit",
        "kind_label": "Orbit Wars PPO",
        "title": f"Orbit Wars PPO · {ckpt}",
        "gpu": _detect_gpu_short(text),
        "prs": _extract_prs(text),
        "health": [],
        "step": cur_step,
        "total_steps": total_steps,
        "step_label": "iter",
        "elapsed_s": last["elapsed_s"] if last else None,
        "elapsed_points": [(r["step"], r["elapsed_s"]) for r in rows],
        "is_done": is_done,
        "phase_note": "Running baseline eval..." if not rows and hdr_m else None,
        "meta": {k: v for k, v in [("device", device), ("workers", workers), ("lr", lr)] if v},
        "timing": _avg_timing(rows),
        "kpis": kpis,
        "charts": {
            "primary": {
                "title": "Eval Win Rate (%)",
                "unit": "%",
                "x_label": "iter",
                "y_min": 0,
                "y_max": 100,
                "ref_line": 50.0,
                "ref_label": "50% even",
                "series": primary_series,
            },
            "secondary": secondary,
        },
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": " · ".join(headline_parts) if headline_parts else "baseline eval",
    }


def _parse_orbit_softkd(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    ens_m = SKD_ENS_RE.search(text)
    hdr_m = SKD_HDR_RE.search(text)
    eval_m = SKD_EVAL_RE.search(text)
    rows: List[Dict[str, Any]] = []
    phase_notes: List[str] = []

    for ln in text.splitlines():
        m = SKD_EP_RE.match(ln)
        if m:
            rows.append(
                {
                    "step": int(m.group(1)),
                    "total_steps": int(m.group(2)),
                    "elapsed_s": float(m.group(3)),
                    "step_s": float(m.group(4)),
                    "tr_kl": float(m.group(5)),
                    "val_kl": float(m.group(6)),
                    "val_all": float(m.group(7)),
                    "val_launch": float(m.group(8)),
                    "val_tgt": float(m.group(9)),
                    "aux_own": float(m.group(10)),
                    "vsign": float(m.group(11)),
                }
            )
            continue
        pm = SKD_PHASE_RE.search(ln)
        if pm:
            phase_notes.append(pm.group(0).strip())

    if not hdr_m and not ens_m and not rows:
        return None

    params = hdr_m.group(2) if hdr_m else None
    device = (hdr_m.group(3) if hdr_m else None) or (ens_m.group(1) if ens_m else None)
    total_steps = int(hdr_m.group(4)) if hdr_m else (rows[-1]["total_steps"] if rows else None)
    batch = hdr_m.group(5) if hdr_m else None
    lr = hdr_m.group(6) if hdr_m else None
    cur_step = rows[-1]["step"] if rows else 0
    is_done = bool(SKD_DONE_RE.search(text) or eval_m) or (
        total_steps is not None and cur_step >= total_steps and cur_step > 0
    )

    post_eval = _parse_pct_pairs(eval_m.group(2)) if eval_m else OrderedDict()
    best_row = min(rows, key=lambda r: r["val_kl"]) if rows else None
    last = rows[-1] if rows else None

    primary = {
        "title": "Distillation KL Divergence (lower is better)",
        "unit": "",
        "x_label": "ep",
        "series": [
            _make_series(
                "val_kl",
                "Val KL",
                [{"x": r["step"], "y": r["val_kl"], "best": bool(best_row and r["step"] == best_row["step"])} for r in rows],
                bold=True,
            ),
            _make_series("tr_kl", "Train KL", [{"x": r["step"], "y": r["tr_kl"]} for r in rows]),
        ],
    }

    secondary = [
        {
            "id": "accs",
            "label": "Val Acc %",
            "title": "Validation Policy & Aux Accuracies (%)",
            "unit": "%",
            "y_min": 0,
            "y_max": 100,
            "series": [
                _make_series("val_all", "val_all", [{"x": r["step"], "y": r["val_all"]} for r in rows], bold=True),
                _make_series("val_tgt", "val_tgt", [{"x": r["step"], "y": r["val_tgt"]} for r in rows]),
                _make_series("val_launch", "val_launch", [{"x": r["step"], "y": r["val_launch"]} for r in rows]),
                _make_series("aux_own", "aux_own", [{"x": r["step"], "y": r["aux_own"]} for r in rows]),
                _make_series("vsign", "vsign", [{"x": r["step"], "y": r["vsign"]} for r in rows]),
            ],
        },
        {
            "id": "time",
            "label": "Epoch Time",
            "title": "Seconds per Epoch (s)",
            "unit": "s",
            "series": [_make_series("step_s", "s/epoch", [{"x": r["step"], "y": r["step_s"]} for r in rows], bold=True)],
        },
    ]

    kpis = [
        {
            "label": "Best Val KL",
            "value": _fmt_num(best_row["val_kl"], 3) if best_row else "—",
            "sub": f"@ ep {best_row['step']} · tr {best_row['tr_kl']:.3f}" if best_row else "collecting/labeling",
            "tone": "good" if best_row else "neutral",
        },
        {
            "label": "Val All / Launch",
            "value": _fmt_pct(last["val_all"] if last else None),
            "sub": f"launch {_fmt_pct(last['val_launch'] if last else None)} · tgt {_fmt_pct(last['val_tgt'] if last else None)}",
            "tone": "neutral",
        },
        {
            "label": "Aux Own t+10",
            "value": _fmt_pct(last["aux_own"] if last else None),
            "sub": f"value sign {_fmt_pct(last['vsign'] if last else None)}",
            "tone": "neutral",
        },
        {
            "label": "Post-Eval Avg" if "avg" in post_eval else "Speed",
            "value": _fmt_pct(post_eval["avg"]) if "avg" in post_eval else (f"{last['step_s']:.1f}s/ep" if last else "—"),
            "sub": (
                " ".join(f"{k}={v:.1f}%" for k, v in post_eval.items() if k != "avg")[:44]
                if post_eval
                else (f"params {params}" if params else "Soft-KD")
            ),
            "tone": "neutral",
        },
    ]

    table_cols = ["Epoch", "Tr KL", "Val KL", "Val All", "Launch", "Tgt", "Aux Own"]
    table_rows = [
        [
            f"{r['step']}/{r['total_steps']}",
            f"{r['tr_kl']:.3f}",
            f"{r['val_kl']:.3f}",
            f"{r['val_all']:.1f}%",
            f"{r['val_launch']:.1f}%",
            f"{r['val_tgt']:.1f}%",
            f"{r['aux_own']:.1f}%",
        ]
        for r in reversed(rows[-15:])
    ]

    headline = (
        f"val_kl {best_row['val_kl']:.3f} · aux {last['aux_own']:.1f}%"
        if best_row and last
        else (phase_notes[-1][:48] if phase_notes else "initializing")
    )

    return {
        "kind": "orbit_softkd",
        "category": "orbit",
        "kind_label": "Orbit Wars Soft-KD",
        "title": f"Orbit Wars Soft-KD ({params})" if params else "Orbit Wars Soft-KD",
        "gpu": _detect_gpu_short(text),
        "prs": _extract_prs(text),
        "health": [],
        "step": cur_step,
        "total_steps": total_steps,
        "step_label": "ep",
        "elapsed_s": last["elapsed_s"] if last else None,
        "elapsed_points": [(r["step"], r["elapsed_s"]) for r in rows],
        "is_done": is_done,
        "phase_note": phase_notes[-1] if not rows and phase_notes else None,
        "meta": {k: v for k, v in [("device", device), ("params", params), ("batch", batch), ("lr", lr)] if v},
        "timing": {"avg_step_s": statistics.mean(r["step_s"] for r in rows)} if rows else None,
        "kpis": kpis,
        "charts": {"primary": primary, "secondary": secondary},
        "table": {"columns": table_cols, "rows": table_rows},
        "headline": headline,
    }


def _parse_galcon_ppo(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    hdr_m = GALCON_PPO_HDR_RE.search(text)
    rows: List[Dict[str, Any]] = []
    for ln in text.splitlines():
        m = GALCON_PPO_ITER_RE.search(ln)
        if not m:
            continue
        tot_w, tot_g = int(m.group(7)), max(1, int(m.group(8)))
        subs: Dict[str, float] = {}
        for sk, sw, sg in GALCON_RATIO_RE.findall(m.group(9) or ""):
            if int(sg) > 0:
                subs[f"{sk}_wr"] = round(100.0 * int(sw) / int(sg), 1)
        rows.append(
            {
                "step": int(m.group(1)),
                "total_steps": int(m.group(2)),
                "eps": int(m.group(3)),
                "elapsed_s": float(m.group(4)),
                "roll_s": float(m.group(5)) if m.group(5) else None,
                "upd_s": float(m.group(6)) if m.group(6) else None,
                "rollout_wr": round(100.0 * tot_w / tot_g, 1),
                "states": int(m.group(10)),
                "pool": int(m.group(11)),
                "val_wr": float(m.group(12)) if m.group(12) else None,
                "is_best": "*BEST*" in (m.group(13) or ""),
                **subs,
            }
        )

    if not hdr_m and not rows:
        return None

    base_val = float(hdr_m.group(3)) if hdr_m else None
    cur_step = rows[-1]["step"] if rows else 0
    total_steps = rows[-1]["total_steps"] if rows else None
    is_done = bool(GALCON_DONE_RE.search(text)) or (total_steps is not None and cur_step >= total_steps and cur_step > 0)

    val_pts: List[Dict[str, Any]] = []
    if base_val is not None:
        val_pts.append({"x": 0, "y": base_val, "best": False})
    for r in rows:
        if r["val_wr"] is not None:
            val_pts.append({"x": r["step"], "y": r["val_wr"], "best": r["is_best"]})

    primary_series = []
    if val_pts:
        primary_series.append(_make_series("val_wr", "Val Gauntlet %", val_pts, bold=True))
    primary_series.append(
        _make_series("rollout_wr", "Rollout %", [{"x": r["step"], "y": r["rollout_wr"]} for r in rows], bold=(not val_pts))
    )
    for k, lbl in (("boss_wr", "LuaBoss %"), ("bots_wr", "Bots %"), ("sp_wr", "Self-Play %")):
        pts = [{"x": r["step"], "y": r[k]} for r in rows if k in r]
        if pts:
            primary_series.append(_make_series(k, lbl, pts))

    secondary = [
        {
            "id": "states",
            "label": "States & Pool",
            "title": "Collected States per Iteration",
            "unit": "",
            "series": [_make_series("states", "States", [{"x": r["step"], "y": r["states"]} for r in rows], bold=True)],
        }
    ]
    if any(r["roll_s"] is not None for r in rows):
        secondary.insert(
            0,
            {
                "id": "timing",
                "label": "Step Time",
                "title": "Rollout vs Update Time (s)",
                "unit": "s",
                "series": [
                    _make_series("roll_s", "Rollout (s)", [{"x": r["step"], "y": r["roll_s"]} for r in rows if r["roll_s"] is not None], bold=True),
                    _make_series("upd_s", "Update (s)", [{"x": r["step"], "y": r["upd_s"]} for r in rows if r["upd_s"] is not None]),
                ],
            },
        )

    best_val = max(val_pts, key=lambda p: p["y"]) if val_pts else None
    last = rows[-1] if rows else None
    kpis = [
        {
            "label": "Best Val WR",
            "value": _fmt_pct(best_val["y"]) if best_val else "—",
            "sub": f"@ iter {best_val['x']}" + (f" (base {base_val:.1f}%)" if base_val is not None and best_val["x"] > 0 else "") if best_val else "—",
            "tone": "good" if best_val and base_val is not None and best_val["y"] > base_val else "neutral",
        },
        {
            "label": "Rollout Win %",
            "value": _fmt_pct(last["rollout_wr"] if last else None),
            "sub": f"boss {_fmt_pct(last.get('boss_wr')) if last else '—'} · pool {last['pool'] if last else '—'}",
            "tone": "neutral",
        },
        {
            "label": "Episodes / States",
            "value": f"{last['eps']:,}" if last else "—",
            "sub": f"states {last['states']:,}" if last else "—",
            "tone": "neutral",
        },
        {
            "label": "Roll / Upd",
            "value": f"{last['roll_s']:.1f}s / {last['upd_s']:.1f}s" if last and last["roll_s"] is not None else "—",
            "sub": f"total {last['elapsed_s']:.1f}s" if last else "—",
            "tone": "neutral",
        },
    ]

    return {
        "kind": "galcon_ppo",
        "category": "galcon",
        "kind_label": "Galcon PPO",
        "title": hdr_m.group(1) if hdr_m else "Galcon Gen4 PPO",
        "gpu": _detect_gpu_short(text),
        "prs": _extract_prs(text),
        "health": [],
        "step": cur_step,
        "total_steps": total_steps,
        "step_label": "iter",
        "elapsed_s": last["elapsed_s"] if last else None,
        "elapsed_points": [(r["step"], r["elapsed_s"]) for r in rows],
        "is_done": is_done,
        "phase_note": None,
        "meta": {"pool": str(last["pool"])} if last else {},
        "timing": _avg_timing(rows),
        "kpis": kpis,
        "charts": {
            "primary": {
                "title": "Val & Rollout Win Rate (%)",
                "unit": "%",
                "x_label": "iter",
                "y_min": 0,
                "y_max": 100,
                "ref_line": 50.0,
                "ref_label": "50%",
                "series": primary_series,
            },
            "secondary": secondary,
        },
        "table": {
            "columns": ["Iter", "Val %", "Rollout %", "Boss %", "States", "Pool"],
            "rows": [
                [
                    f"{r['step']}/{r['total_steps']}",
                    f"{r['val_wr']:.1f}%{'*' if r['is_best'] else ''}" if r["val_wr"] is not None else "—",
                    f"{r['rollout_wr']:.1f}%",
                    _fmt_pct(r.get("boss_wr")),
                    f"{r['states']:,}",
                    str(r["pool"]),
                ]
                for r in reversed(rows[-15:])
            ],
        },
        "headline": f"val {best_val['y']:.1f}%" if best_val else "galcon ppo",
    }


def _parse_galcon_sup(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    rows = []
    title = None
    for ln in text.splitlines():
        m = GALCON_SUP_EP_RE.match(ln)
        if m:
            title = title or m.group(1)
            rows.append(
                {
                    "step": int(m.group(2)),
                    "total_steps": int(m.group(3)),
                    "elapsed_s": float(m.group(4)),
                    "val_bce": float(m.group(5)),
                    "rec": float(m.group(6)),
                    "prec": float(m.group(7)),
                    "aux": float(m.group(8)),
                    "vsign": float(m.group(9)),
                }
            )
    if not rows:
        return None
    best_r = min(rows, key=lambda r: r["val_bce"])
    last = rows[-1]
    return {
        "kind": "galcon_sup",
        "category": "galcon",
        "kind_label": "Galcon Supervised",
        "title": title or "Galcon Supervised",
        "gpu": _detect_gpu_short(text),
        "prs": _extract_prs(text),
        "health": [],
        "step": last["step"],
        "total_steps": last["total_steps"],
        "step_label": "ep",
        "elapsed_s": last["elapsed_s"],
        "elapsed_points": [(r["step"], r["elapsed_s"]) for r in rows],
        "is_done": last["step"] >= last["total_steps"],
        "phase_note": None,
        "meta": {},
        "timing": None,
        "kpis": [
            {"label": "Best Val BCE", "value": f"{best_r['val_bce']:.3f}", "sub": f"@ ep {best_r['step']}", "tone": "good"},
            {"label": "Recall / Prec", "value": f"{last['rec']:.1f}% / {last['prec']:.1f}%", "sub": "multi-send", "tone": "neutral"},
            {"label": "Aux Own", "value": f"{last['aux']:.1f}%", "sub": f"vsign {last['vsign']:.1f}%", "tone": "neutral"},
            {"label": "Elapsed", "value": f"{last['elapsed_s']:.1f}s", "sub": f"{last['step']}/{last['total_steps']} ep", "tone": "neutral"},
        ],
        "charts": {
            "primary": {
                "title": "Validation BCE Loss",
                "unit": "",
                "x_label": "ep",
                "series": [_make_series("val_bce", "Val BCE", [{"x": r["step"], "y": r["val_bce"], "best": r["step"] == best_r["step"]} for r in rows], bold=True)],
            },
            "secondary": [
                {
                    "id": "accs",
                    "label": "Metrics %",
                    "title": "Recall, Precision, Aux & Value Sign (%)",
                    "unit": "%",
                    "y_min": 0,
                    "y_max": 100,
                    "series": [
                        _make_series("rec", "Recall", [{"x": r["step"], "y": r["rec"]} for r in rows], bold=True),
                        _make_series("prec", "Precision", [{"x": r["step"], "y": r["prec"]} for r in rows]),
                        _make_series("aux", "Aux Own", [{"x": r["step"], "y": r["aux"]} for r in rows]),
                        _make_series("vsign", "Value Sign", [{"x": r["step"], "y": r["vsign"]} for r in rows]),
                    ],
                }
            ],
        },
        "table": {
            "columns": ["Ep", "Val BCE", "Recall", "Prec", "Aux", "VSign"],
            "rows": [
                [f"{r['step']}/{r['total_steps']}", f"{r['val_bce']:.3f}", f"{r['rec']:.1f}%", f"{r['prec']:.1f}%", f"{r['aux']:.1f}%", f"{r['vsign']:.1f}%"]
                for r in reversed(rows[-15:])
            ],
        },
        "headline": f"val_bce {best_r['val_bce']:.3f} · aux {last['aux']:.1f}%",
    }


def _parse_jsonl(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    if not records:
        return None

    step_keys = ("step", "iter", "iteration", "epoch", "ep")
    step_label = "step"
    for sk in step_keys:
        if any(sk in r for r in records):
            step_label = "ep" if sk in ("epoch", "ep") else ("iter" if sk.startswith("iter") else "step")
            break

    total_steps = None
    title = None
    device = None
    elapsed_points: List[Tuple[int, float]] = []
    numeric_keys: List[str] = []
    meta_ignore = set(step_keys) | {
        "total_steps",
        "total_iters",
        "total_epochs",
        "elapsed_s",
        "time_s",
        "roll_s",
        "upd_s",
        "timestamp",
        "ts",
        "best",
        "is_best",
    }

    parsed_rows: List[Tuple[int, Dict[str, Any]]] = []
    for idx, rec in enumerate(records, start=1):
        step = idx
        for sk in step_keys:
            if isinstance(rec.get(sk), (int, float)):
                step = int(rec[sk])
                break
        for tk in ("total_steps", "total_iters", "total_epochs"):
            if isinstance(rec.get(tk), (int, float)):
                total_steps = int(rec[tk])
        title = title or rec.get("run_name") or rec.get("title")
        device = device or rec.get("device")
        el = rec.get("elapsed_s", rec.get("time_s"))
        if isinstance(el, (int, float)):
            elapsed_points.append((step, float(el)))
        for k, v in rec.items():
            if k not in meta_ignore and isinstance(v, (int, float)) and not isinstance(v, bool):
                if k not in numeric_keys:
                    numeric_keys.append(k)
        parsed_rows.append((step, rec))

    if not numeric_keys:
        return None

    primary_kws = ("eval", "val", "acc", "win", "wr", "score", "reward", "f1", "auc", "elo")
    primary_keys = [k for k in numeric_keys if any(w in k.lower() for w in primary_kws) and "loss" not in k.lower()]
    if not primary_keys:
        primary_keys = numeric_keys[:2]
    secondary_keys = [k for k in numeric_keys if k not in primary_keys]

    primary_series = []
    for idx, k in enumerate(primary_keys[:6]):
        pts = [
            {"x": st, "y": float(rec[k]), "best": bool(rec.get("best") or rec.get("is_best")) if idx == 0 else False}
            for st, rec in parsed_rows
            if isinstance(rec.get(k), (int, float)) and not isinstance(rec.get(k), bool)
        ]
        if pts:
            primary_series.append(_make_series(k, k, pts, bold=(idx == 0)))

    secondary = []
    for k in secondary_keys[:6]:
        pts = [
            {"x": st, "y": float(rec[k])}
            for st, rec in parsed_rows
            if isinstance(rec.get(k), (int, float)) and not isinstance(rec.get(k), bool)
        ]
        if pts:
            secondary.append(
                {
                    "id": k,
                    "label": k,
                    "title": k,
                    "unit": "",
                    "series": [_make_series(k, k, pts, bold=True)],
                }
            )

    last_step, last_rec = parsed_rows[-1]
    kpis = []
    for k in numeric_keys[:4]:
        vals = [(st, float(r[k])) for st, r in parsed_rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
        if vals:
            cur_v = vals[-1][1]
            kpis.append({"label": k, "value": f"{cur_v:.4g}", "sub": f"{step_label} {vals[-1][0]}", "tone": "neutral"})

    has_timing = any(isinstance(r.get("roll_s"), (int, float)) for _, r in parsed_rows)
    timing_rows = [{"roll_s": r.get("roll_s"), "upd_s": r.get("upd_s")} for _, r in parsed_rows if isinstance(r.get("roll_s"), (int, float))]

    table_keys = numeric_keys[:5]
    return {
        "kind": "jsonl",
        "category": "other",
        "kind_label": "Metrics JSONL",
        "title": str(title) if title else label,
        "gpu": "",
        "prs": [],
        "health": [],
        "step": last_step,
        "total_steps": total_steps,
        "step_label": step_label,
        "elapsed_s": elapsed_points[-1][1] if elapsed_points else None,
        "elapsed_points": elapsed_points,
        "is_done": bool(last_rec.get("done")) or (total_steps is not None and last_step >= total_steps),
        "phase_note": None,
        "meta": {k: str(v) for k, v in [("device", device)] if v},
        "timing": _avg_timing(timing_rows) if has_timing else None,
        "kpis": kpis,
        "charts": {
            "primary": {
                "title": " / ".join(s["label"] for s in primary_series[:3]) or "Primary Metrics",
                "unit": "",
                "x_label": step_label,
                "series": primary_series,
            },
            "secondary": secondary,
        },
        "table": {
            "columns": [step_label.title(), *table_keys],
            "rows": [
                [str(st)] + [f"{rec[k]:.4g}" if isinstance(rec.get(k), (int, float)) else "—" for k in table_keys]
                for st, rec in reversed(parsed_rows[-15:])
            ],
        },
        "headline": " · ".join(f"{k} {last_rec[k]:.4g}" for k in numeric_keys[:2] if isinstance(last_rec.get(k), (int, float))),
    }


def _parse_generic_log(text: str, path: Path, label: str, mtime: float) -> Optional[Dict[str, Any]]:
    # Skip non-training Antigravity shell/test task logs (e.g., pytest runs that happen to print key=val lines)
    if ".system_generated/tasks" in str(path):
        head_sample = text[:4096]
        if any(tok in head_sample for tok in ("pytest", "passed,", "deselected in", "collected ", "FAILED tests/", "git ")):
            return None
    metric_hints = (
        "loss", "acc", "val", "eval", "score", "reward", "kl", "f1", "auc",
        "elo", "mse", "mae", "bce", "wr", "ppl", "top1", "iou", "psnr", "sde",
    )
    rows: List[Tuple[int, Optional[int], Dict[str, float]]] = []
    key_order: List[str] = []
    for ln in text.splitlines():
        sm = GEN_STEP_RE.search(ln)
        if not sm:
            continue
        kvs = GEN_KV_RE.findall(ln)
        if len(kvs) < 2:
            continue
        metrics: Dict[str, float] = {}
        for k, v, _pct in kvs:
            kl = k.lower()
            if kl in ("step", "iter", "iteration", "epoch", "ep", "lr") or k.isupper():
                continue
            try:
                metrics[k] = float(v)
            except ValueError:
                continue
            if k not in key_order:
                key_order.append(k)
        if len(metrics) < 2:
            continue
        rows.append((int(sm.group(1)), int(sm.group(2)) if sm.group(2) else None, metrics))

    distinct_steps = {st for st, _tot, _m in rows}
    has_metric_key = any(any(h in k.lower() for h in metric_hints) for k in key_order)
    if len(distinct_steps) < 2 or not key_order or not has_metric_key:
        return None

    last_step, total_steps, last_m = rows[-1]
    primary_keys = key_order[:2]
    secondary_keys = key_order[2:6]
    return {
        "kind": "generic_log",
        "category": "other",
        "kind_label": "Generic Training Log",
        "title": label,
        "gpu": _detect_gpu_short(text),
        "prs": _extract_prs(text),
        "health": [],
        "step": last_step,
        "total_steps": total_steps,
        "step_label": "step",
        "elapsed_s": None,
        "elapsed_points": [],
        "is_done": bool(total_steps and last_step >= total_steps),
        "phase_note": None,
        "meta": {},
        "timing": None,
        "kpis": [{"label": k, "value": f"{last_m[k]:.4g}", "sub": f"step {last_step}", "tone": "neutral"} for k in key_order[:4] if k in last_m],
        "charts": {
            "primary": {
                "title": " / ".join(primary_keys),
                "unit": "",
                "x_label": "step",
                "series": [
                    _make_series(k, k, [{"x": st, "y": m[k]} for st, _tot, m in rows if k in m], bold=(idx == 0))
                    for idx, k in enumerate(primary_keys)
                ],
            },
            "secondary": [
                {
                    "id": k,
                    "label": k,
                    "title": k,
                    "unit": "",
                    "series": [_make_series(k, k, [{"x": st, "y": m[k]} for st, _tot, m in rows if k in m], bold=True)],
                }
                for k in secondary_keys
            ],
        },
        "table": {
            "columns": ["Step", *key_order[:5]],
            "rows": [[str(st)] + [f"{m[k]:.4g}" if k in m else "—" for k in key_order[:5]] for st, _tot, m in reversed(rows[-15:])],
        },
        "headline": " · ".join(f"{k} {last_m[k]:.4g}" for k in key_order[:2] if k in last_m),
    }


PARSERS: List[Callable[[str, Path, str, float], Optional[Dict[str, Any]]]] = [
    _parse_galcon_gen7,
    _parse_galcon_gen6,
    _parse_agi_gtoc,
    _parse_exoplanet,
    _parse_orbit_ppo,
    _parse_orbit_softkd,
    _parse_galcon_ppo,
    _parse_galcon_sup,
    _parse_generic_log,
]


def _pick_ordered_parsers(path: Path, text: str) -> List[Callable[[str, Path, str, float], Optional[Dict[str, Any]]]]:
    """Prioritize parser matching the file/folder name so reused sticky-VM logs pick the active repo."""
    hint = f"{path.parent.name}/{path.name}".lower()
    if "exoplanet" in hint:
        return [_parse_exoplanet] + [p for p in PARSERS if p is not _parse_exoplanet]
    if "gtoc" in hint:
        return [_parse_agi_gtoc] + [p for p in PARSERS if p is not _parse_agi_gtoc]
    if "galcon_gen7" in hint or "gen7" in hint:
        return [_parse_galcon_gen7] + [p for p in PARSERS if p is not _parse_galcon_gen7]
    if "galcon_gen6" in hint or "gen65" in hint:
        return [_parse_galcon_gen6] + [p for p in PARSERS if p is not _parse_galcon_gen6]
    return PARSERS


def _split_combo_streams(text: str) -> Optional[List[Tuple[str, str, Optional[str], Optional[int]]]]:
    """Demultiplex 2-on-1 colab_combo_nb.py logs into per-job (sub_label, text, latest_hb, exit_rc) streams."""
    labels = list(dict.fromkeys(COMBO_LAUNCH_RE.findall(text)))
    if not labels:
        return None
    gpu_hdr = "\n".join(ln for ln in text.splitlines()[:40] if any(k in ln for k in ("NVIDIA", "Blackwell", "RTX PRO", "A100", "H100", "CPUs:", "gpu-")))
    done_map: Dict[str, int] = {}
    for lbl, rc_s, _el in COMBO_DONE_RE.findall(text):
        done_map[lbl] = int(rc_s)
    latest_hb: Optional[str] = None
    for m in COMBO_HB_RE.finditer(text):
        latest_hb = m.group(1).strip()

    buckets: Dict[str, List[str]] = {lbl: ([gpu_hdr] if gpu_hdr else []) for lbl in labels}
    for raw in text.splitlines():
        for lbl in labels:
            pref = f"[{lbl}] "
            if raw.startswith(pref):
                buckets[lbl].append(raw[len(pref) :])
                break
    return [(lbl, "\n".join(buckets[lbl]), latest_hb, done_map.get(lbl)) for lbl in labels]


def _finalize_parsed_run(
    parsed: Dict[str, Any],
    path: Path,
    label: str,
    text: str,
    mtime: float,
    now_s: float,
    *,
    id_suffix: str = "",
) -> Dict[str, Any]:
    age_s = max(0.0, now_s - mtime)
    status = "done" if parsed["is_done"] else ("live" if age_s <= LIVE_THRESHOLD_S else "stale")
    sec_per_step, eta_s = _compute_eta_s(
        status,
        parsed["step"],
        parsed["total_steps"],
        parsed.pop("elapsed_points", []),
        age_s,
    )
    tail = [ln[:300] for ln in text.splitlines() if ln.strip()][-25:]
    id_src = f"{path.resolve()}::{id_suffix}" if id_suffix else str(path.resolve())
    run_id = hashlib.sha1(id_src.encode("utf-8")).hexdigest()[:12]

    out = dict(parsed)
    out.update(
        {
            "id": run_id,
            "status": status,
            "mtime_ms": int(mtime * 1000),
            "age_s": round(age_s, 1),
            "source": label,
            "path": str(path),
            "sec_per_step": round(sec_per_step, 1) if sec_per_step is not None else None,
            "eta_s": round(eta_s, 1) if eta_s is not None else None,
            "tail": tail,
        }
    )
    out.setdefault("category", "other")
    out.setdefault("gpu", "")
    out.setdefault("prs", [])
    out.setdefault("health", [])
    out.pop("is_done", None)
    return out


def _parse_file_raw(path: Path, label: str, st: os.stat_result) -> List[Tuple[Dict[str, Any], str, str, str]]:
    """Parse one file into raw (parsed_dict, source_label, tail_text, id_suffix) entries (cacheable)."""
    if "events.out.tfevents." in path.name:
        p_tb = _parse_tfevents(path, label, st.st_mtime)
        return [(p_tb, label, "", "")] if p_tb is not None else []

    try:
        raw_text = _read_text_bounded(path)
    except OSError:
        return []

    clean_text = ANSI_RE.sub("", raw_text)
    if path.name == "colab_log.md":
        clean_text = _extract_colab_md_outputs(clean_text)

    if path.suffix == ".jsonl":
        p = _parse_jsonl(clean_text, path, label, st.st_mtime)
        return [(p, label, clean_text, "")] if p is not None else []

    # Check for 2-on-1 combo log first and demultiplex into individual live sub-runs
    combo_streams = _split_combo_streams(clean_text)
    if combo_streams:
        items: List[Tuple[Dict[str, Any], str, str, str]] = []
        for sub_lbl, sub_txt, latest_hb, sub_rc in combo_streams:
            parsed: Optional[Dict[str, Any]] = None
            for fn in _pick_ordered_parsers(Path(sub_lbl), sub_txt):
                parsed = fn(sub_txt, path, f"{label} [{sub_lbl}]", st.st_mtime)
                if parsed is not None:
                    break
            if parsed is None:
                continue
            parsed["title"] = f"{parsed['kind_label']} · {sub_lbl} (combo)"
            if sub_rc is not None:
                parsed["is_done"] = True
            if latest_hb and not parsed["is_done"]:
                parsed.setdefault("health", []).append({"label": f"combo: {latest_hb[:68]}", "tone": "neutral"})
            items.append((parsed, f"{label} [{sub_lbl}]", sub_txt, sub_lbl))
        if items:
            return items

    for fn in _pick_ordered_parsers(path, clean_text):
        parsed = fn(clean_text, path, label, st.st_mtime)
        if parsed is not None:
            return [(parsed, label, clean_text, "")]
    return []


def parse_file_multi(path: Path, label: str, now_s: float) -> List[Dict[str, Any]]:
    """Parse a file (using mtime+size cache) into 0, 1, or N (combo) run payloads."""
    try:
        st = path.stat()
        key = str(path.resolve())
    except OSError:
        return []

    with _FILE_PARSE_CACHE_LOCK:
        hit = _FILE_PARSE_CACHE.get(key)
        if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            raw_entries = hit[2]
        else:
            raw_entries = None

    if raw_entries is None:
        raw_entries = _parse_file_raw(path, label, st)
        with _FILE_PARSE_CACHE_LOCK:
            if len(_FILE_PARSE_CACHE) > 256:
                _FILE_PARSE_CACHE.clear()
            _FILE_PARSE_CACHE[key] = (st.st_mtime_ns, st.st_size, raw_entries)

    out: List[Dict[str, Any]] = []
    for parsed, src_lbl, tail_txt, id_suf in raw_entries:
        # Deep-copy mutable top-level fields popped during finalization (elapsed_points)
        p_copy = dict(parsed)
        p_copy["elapsed_points"] = list(parsed.get("elapsed_points", []))
        out.append(_finalize_parsed_run(p_copy, path, src_lbl, tail_txt, st.st_mtime, now_s, id_suffix=id_suf))
    return out


def parse_file(path: Path, label: str, now_s: float) -> Optional[Dict[str, Any]]:
    """Backwards-compatible single-run parser wrapper."""
    items = parse_file_multi(path, label, now_s)
    return items[0] if items else None


def collect_runs(
    app_data: Path,
    workspaces: List[str],
    selected_id: Optional[str] = None,
    max_age_days: int = 7,
    compare_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan logs and build the /api/runs JSON response payload."""
    now_s = time.time()
    ws_paths = _clean_workspace_paths(workspaces)
    sources = _discover_sources(app_data, ws_paths, max_age_days)

    runs: List[Dict[str, Any]] = []
    for path, label in sources:
        runs.extend(parse_file_multi(path, label, now_s))

    # Synthesize a stitched All-Sessions Gen 7 TensorBoard run whenever 2+ Gen 7 sessions exist
    g7_sessions = [r for r in runs if r.get("kind") == "galcon_gen7"]
    stitched_g7 = _stitch_galcon_gen7_runs(g7_sessions, now_s) if len(g7_sessions) >= 2 else None
    for r in runs:
        r.pop("_g7_stitch", None)
    if stitched_g7 is not None:
        runs.insert(0, stitched_g7)

    # Prioritize live runs, stitched composite ahead of single session when equal status, first-class ahead of generic
    runs.sort(
        key=lambda r: (
            0 if r["status"] == "live" else 1,
            0 if r["id"] == "galcon_gen7_all_sessions" else 1,
            0 if r["kind"] != "generic_log" else 1,
            -r["mtime_ms"],
        )
    )
    # Keep all live runs plus up to 50 most recent completed/idle runs so dropdown stays fast
    live_runs = [r for r in runs if r["status"] == "live"]
    other_runs = [r for r in runs if r["status"] != "live"][:50]
    runs = live_runs + other_runs
    active = next((r for r in runs if r["id"] == selected_id), runs[0] if runs else None)

    # Optional comparison run overlay (TensorBoard-style multi-run comparison)
    compare_run: Optional[Dict[str, Any]] = None
    if compare_id and compare_id != (active["id"] if active else None):
        compare_run = next((r for r in runs if r["id"] == compare_id), None)

    summary_keys = (
        "id",
        "title",
        "kind",
        "category",
        "kind_label",
        "gpu",
        "status",
        "step",
        "total_steps",
        "step_label",
        "mtime_ms",
        "age_s",
        "source",
        "path",
        "headline",
        "prs",
    )
    summaries = [{k: r[k] for k in summary_keys} for r in runs]
    return {
        "generated_at_ms": int(now_s * 1000),
        "runs": summaries,
        "active": active,
        "compare": compare_run,
    }


def _resolve_app_data(cli_arg: str) -> Path:
    """Resolve Antigravity appData dir from ANTIGRAVITY_EXECUTABLE_DATA_DIR or fallback."""
    exec_dir = os.environ.get("ANTIGRAVITY_EXECUTABLE_DATA_DIR", "").strip()
    if exec_dir:
        cur = Path(exec_dir).expanduser()
        while cur != cur.parent:
            if cur.name == "sidecar_data":
                return cur.parent
            cur = cur.parent
    return Path(cli_arg).expanduser()


def _env_workspaces() -> List[str]:
    """Extract workspace URIs/paths from Antigravity environment variables if set."""
    out: List[str] = []
    for var in ("ANTIGRAVITY_WORKSPACE_URIS", "ANTIGRAVITY_WORKSPACE_PATH", "ANTIGRAVITY_WORKSPACES"):
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    out.extend(str(x) for x in parsed if isinstance(x, str))
                    continue
            except json.JSONDecodeError:
                pass
        out.append(raw)
    return out


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve_standalone(port: int, app_data: Path, default_workspaces: List[str], max_age_days: int) -> None:
    """Run local read-only HTTP server for Antigravity sidecar UI and standalone preview."""
    static_dir = Path(__file__).resolve().parent
    files = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    }
    cache_lock = threading.Lock()
    cache: Dict[Tuple[Optional[str], Optional[str], Tuple[str, ...], int], Tuple[float, bytes]] = {}
    cache_ttl_s = 0.5

    def get_runs_bytes(run_id: Optional[str], compare_id: Optional[str], ws: List[str], days: int) -> bytes:
        key = (run_id, compare_id, tuple(ws), days)
        now = time.monotonic()
        with cache_lock:
            hit = cache.get(key)
            if hit is not None and (now - hit[0]) < cache_ttl_s:
                return hit[1]
        payload = json.dumps(collect_runs(app_data, ws, run_id, days, compare_id=compare_id)).encode("utf-8")
        with cache_lock:
            if len(cache) > 16:
                cache.clear()
            cache[key] = (now, payload)
        return payload

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, body: bytes, *, send_body: bool = True, no_store: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if no_store:
                self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if send_body:
                self.wfile.write(body)

        def do_HEAD(self) -> None:
            path = urlparse(self.path).path
            if path in ("/health", "/healthz"):
                self._send(200, "text/plain; charset=utf-8", b"ok\n", send_body=False)
                return
            if path == "/preload.js":
                body = b"// Pure-Python sidecar theme shim\n"
                self._send(200, "application/javascript; charset=utf-8", body, send_body=False)
                return
            if path in files:
                fname, ctype = files[path]
                body = (static_dir / fname).read_bytes()
                self._send(200, ctype, body, send_body=False)
                return
            self.send_error(404)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/health", "/healthz"):
                self._send(200, "text/plain; charset=utf-8", b"ok\n")
                return
            if parsed.path == "/preload.js":
                self._send(200, "application/javascript; charset=utf-8", b"// Pure-Python sidecar theme shim\n")
                return
            if parsed.path == "/api/runs":
                qs = parse_qs(parsed.query)
                run_id = qs.get("run", [None])[0]
                compare_id = qs.get("compare", [None])[0]
                try:
                    days = max(1, min(90, int(qs.get("days", [str(max_age_days)])[0])))
                except ValueError:
                    days = max_age_days
                ws = qs.get("workspaces", []) + default_workspaces + _env_workspaces()
                payload = get_runs_bytes(run_id, compare_id, ws, days)
                self._send(200, "application/json; charset=utf-8", payload, no_store=True)
                return
            if parsed.path in files:
                fname, ctype = files[parsed.path]
                body = (static_dir / fname).read_bytes()
                self._send(200, ctype, body, no_store=True)
                return
            self.send_error(404)

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

    srv = _ReusableThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Training Monitor serving at http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(description="Training Monitor log parser & server")
    ap.add_argument("--app-data", default=str(Path.home() / ".gemini" / "antigravity"))
    ap.add_argument("--workspaces", action="append", default=[])
    ap.add_argument("--run", default=None)
    ap.add_argument("--max-age-days", type=int, default=7)
    ap.add_argument("--serve", type=int, default=0)
    args = ap.parse_args()

    app_data = _resolve_app_data(args.app_data)
    if args.serve > 0:
        port = int(os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT") or os.environ.get("PORT") or args.serve)
        serve_standalone(port, app_data, args.workspaces, args.max_age_days)
        return 0

    data = collect_runs(app_data, args.workspaces + _env_workspaces(), args.run, args.max_age_days)
    sys.stdout.write(json.dumps(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
