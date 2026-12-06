# Antigravity Training Monitor (v2.1)

A zero-dependency, pure-Python Antigravity side-pane UI plugin that monitors live and archived Colab & local ML/RL training runs (default 7-day history window) with interactive curves, diagnostics pills, GPU badges, clickable Draft PR links, and auto-follow live polling.

## Install / Update

Clone directly into Antigravity's global plugins directory (no `pip` or `npm` install needed — stdlib Python 3 only):

```bash
git clone https://github.com/AClaybrook/antigravity-training-monitor ~/.gemini/config/plugins/training-monitor
```

Then open **Training Monitor** from the side pane (`+` menu) or click the chat pill link.

To update later:

```bash
git -C ~/.gemini/config/plugins/training-monitor pull
```

## What It Auto-Discovers

1. **Live Colab GPU job logs** (`~/.gemini/antigravity/brain/*/scratch/*.log`, automatically skipping `coordinator.log` and **demultiplexing 2-on-1 `colab_combo_nb.py` runs** into separate selectable views per job).
2. **Downloaded Colab archives** (`<workspace>/**/outputs/colab_*/colab_log.md`, automatically stripping Python source blocks and deduplicating against live scratch logs).
3. **Antigravity background task logs** (`~/.gemini/antigravity/brain/*/.system_generated/tasks/*.log`).
4. **Universal `metrics.jsonl` files** in any workspace (`metrics.jsonl`, `train_metrics.jsonl`, `*.metrics.jsonl`) or conversation `scratch/` directory.

## First-Class Supported Run Types
- **Galcon Gen 6.5 (`galcon_gen6`):** Multi-wave held-out Elo curves (`Search26`, `Pure26`, `Redir-OFF`, `Standard16`, `40k vs 50k`), live PPO Greedy Eval % & Rollout Ext %, main/open KL & clip, opening production deficit (`wn t=40`, `wo t=30`), EI acceptance rate, health/auto-steer pills, and Draft PR links.
- **Exoplanet Transit Hunt (`exoplanet`):** Live shard & star progress, rolling 100-star max/mean SDE & clean SDE≥10 hit-rate curves, per-star latency, top clean high-SDE TIC detections table, free disk indicator, and Draft PR links.
- **AGI-GTOC GPU Search (`agi_gtoc`):** Wave `J300` & cumulative max vs `CONTROL` baseline, signed `ΔJ300`, verified/promoted ship counts, top leaderboard candidates, and Draft PR links.
- **Legacy & Generic:** Orbit Wars League PPO, Orbit Wars Soft-KD, Galcon Gen4 PPO/Supervised, `metrics.jsonl`, and generic `epoch`/`step` `key=value` logs.

## Standalone Browser Mode

```bash
/usr/bin/python3 ~/.gemini/config/plugins/training-monitor/sidecars/monitor/parser.py \
  --serve 8765 \
  --workspaces /path/to/your/workspace
```

## Tests

```bash
python3 tests/test_parser.py
```
