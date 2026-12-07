#!/usr/bin/env python3
"""Portable unit and HTTP tests for Training Monitor v2 plugin."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

PLUGIN_DIR = Path(__file__).resolve().parents[1]
SIDECAR_DIR = PLUGIN_DIR / "sidecars" / "monitor"
sys.path.insert(0, str(SIDECAR_DIR))

import parser  # noqa: E402


def test_manifests() -> None:
    p_json = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
    allowed_keys = {
        "name", "description", "logo", "suggestedPrompts", "displayName",
        "version", "author", "homepage", "repository", "disabled",
    }
    assert set(p_json.keys()) <= allowed_keys, f"Unexpected keys: {set(p_json.keys()) - allowed_keys}"
    assert p_json["name"] == "training-monitor"
    assert (PLUGIN_DIR / p_json["logo"]).is_file()

    s_json = json.loads((SIDECAR_DIR / "sidecar.json").read_text(encoding="utf-8"))
    assert s_json["command"] in ("python3", "/usr/bin/python3")
    assert s_json["args"] == ["parser.py", "--serve", "8765"]
    assert s_json["has_web_ui"] is True
    assert s_json["ui_config"]["views"][0]["entrypoint"] == "SIDECAR_UI_ENTRYPOINT_AUX_PANE"
    assert s_json["ui_config"]["views"][0]["path"] == "/"


def test_all_log_formats() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tm_unit_"))
    try:
        app_data = tmp / "app"
        conv_root = app_data / "brain" / "11111111-1111-1111-1111-111111111111"
        task_dir = conv_root / ".system_generated" / "tasks"
        scratch_dir = conv_root / "scratch"
        task_dir.mkdir(parents=True)
        scratch_dir.mkdir(parents=True)

        # 1. Orbit Wars PPO (live)
        (task_dir / "task-267.log").write_text(
            "[RL-League-PPO] Loaded checkpoints/planet_transformer_gen10_4m_base.pt | dev=dml | pool=['init'] | iters=30 pairs=24 (2P=48ep) workers=10 | lr=2.5e-05 clip=0.15\n"
            "  [Baseline EVAL(36g)] init=50.0% gen9_balanced=25.0% gen9_softkd=58.3% avg=44.4%\n"
            "  iter  1/30 ( 93.3s [roll=26.8s upd=19.7s]) | states=5717 | 2P= 31.2% (sw=3, sp=9) | rew=-0.38 kl=0.0032 akl=0.0032 ent=0.873 vl=0.037 aux=95.6%\n"
            "  iter  3/30 (223.0s [roll=28.0s upd=17.9s]) | states=6521 | 2P= 25.0% (sw=5, sp=2) | rew=-0.50 kl=0.0091 akl=0.0091 ent=0.887 vl=0.032 aux=95.3% | EVAL(36g): init=58.3% gen9_balanced=41.7% gen9_softkd=50.0% avg=50.0% *BEST*\n"
            "  iter  6/30 (403.1s [roll=29.3s upd=16.9s]) | states=5874 | 2P= 16.7% (sw=3, sp=2) | rew=-0.67 kl=0.0179 akl=0.0179 ent=1.075 vl=0.019 aux=95.1% | EVAL(36g): init=33.3% gen9_balanced=41.7% gen9_softkd=58.3% avg=44.4%\n",
            encoding="utf-8",
        )

        # 2. Orbit Wars Soft-KD (done)
        (task_dir / "task-255.log").write_text(
            "[Ensemble4M] Device=dml | teachers=['a.pt'] weights=[1.0]\n"
            "[SoftKD Train] Fresh init (d=256, h=8, L=7, ff=640) -> 4.35M params (device=dml) | train=21717 val=2961 | epochs=14 batch=256 lr=0.0008 | mid_w=2.0\n"
            "  ep  1/14 ( 27.1s, 27.1s/ep) | tr_kl=0.525 val_kl=0.340 | val_all= 77.7% val_launch= 32.5% val_tgt= 66.1% aux_own= 95.1% vsign= 72.0%\n"
            "  ep 14/14 (358.6s, 25.5s/ep) | tr_kl=0.043 val_kl=0.052 | val_all= 89.0% val_launch= 74.3% val_tgt= 88.2% aux_own= 96.4% vsign= 83.8%\n"
            "[SoftKD Train] Saved best 2P Specialist -> checkpoints/planet_transformer_gen10_4m_base.pt (17037.9 KB)\n"
            "[Ensemble4M Eval(32g)] gen9_balanced=31.2% gen9_softkd=25.0% avg=28.1%\n",
            encoding="utf-8",
        )

        # 3. Legacy Galcon Gen4 PPO
        (task_dir / "task-galcon.log").write_text(
            "[Galcon Gen4 Multi-Send Mirror PPO+LuaBoss(foo) x8w dml] Start 36g std+large val score = 58.3% (pool=2)\n"
            "[Galcon Gen4 Multi-Send PPO] iter  1/5 (eps=16,  8.1s [roll=3.9s upd=2.9s]) | wins=6/16 (sp=2/4, bots=2/4, boss=2/8, splits=3) | states=1100 | pool=2\n"
            "[Galcon Gen4 Multi-Send PPO] iter  2/5 (eps=32,  15.3s [roll=3.7s upd=2.8s]) | wins=5/16 (sp=2/4, bots=2/4, boss=1/8, splits=3) | states=1092 | pool=2 | val_36g=61.1% *BEST*\n",
            encoding="utf-8",
        )

        # 4. Legacy Galcon Supervised
        (task_dir / "task-gsup.log").write_text(
            "  [Galcon Gen4 Multi-Send] ep  1/4 (12.3s) | val_bce=0.412 rec= 71.0% prec= 82.4% aux= 91.2% vsign= 74.0%\n"
            "  [Galcon Gen4 Multi-Send] ep  2/4 (24.1s) | val_bce=0.351 rec= 75.5% prec= 85.1% aux= 93.0% vsign= 78.2%\n",
            encoding="utf-8",
        )

        # 5. Generic log
        (task_dir / "task-generic.log").write_text(
            "Epoch 1/10 | loss=0.912 val_loss=0.844 val_acc=68.5%\n"
            "Epoch 2/10 | loss=0.610 val_loss=0.580 val_acc=79.1%\n",
            encoding="utf-8",
        )

        # 6. Live Colab Galcon Gen 6.5 scratch log (also test dedup against archive colab_log.md!)
        (scratch_dir / "galcon_gen65_20261205_092005.log").write_text(
            "NVIDIA L4, 23034 MiB\n"
            "Workers=12 | Device=auto | Batch=512 | Waves=10 (cap=3.0h)\n"
            "==================== WAVE v30 (1/10) | elapsed=0.02h/3.0h | work=1667.0/1791.5 | PR gate=1667.0/1791.5 ====================\n"
            "[gen6 collect] 360g (oracle 260-0-100 72.2%, win_only=True) -> 71,200 samples (41,000 policy, 6,200 redir, 12,000 hold) in 240.5s -> outputs/gen6_v30_ei.npz\n"
            "  [main ep  1/1] tr=0.990 (tgt=0.460 sel=0.050 wdl=0.380 kl=0.015) val=0.730 val_pol=0.520 tgt_acc=85.5% sel=0.048 (18.0s)\n"
            "[ei gate] ACCEPTED EI (43.8% vs ref 41.7%)\n"
            "[gen6 ppo  0/10] device=cuda open_lr_scale=0.35 ppo_ep=2 kl_c=0.10 tgt_kl=0.025 max_kl=0.12 patience=5 eval_sb=38100 | INIT greedy_eval=42-0-54 (43.8%) [opt26:10-10] (24.0s)\n"
            "[gen6 ppo  1/10] roll=62- 0-66 (ext=48.4%) snd=102.0 rdr= 65.0 | main(kl=0.011,cl=0.04,kl_c=0.10,lr=2.5e-05) open(kl=0.002) | eval=45-0-51 (46.9%) [opt26:12-8] *BEST* (78.2s)\n"
            "=== Wave v30 Held-Out Results (18.4 min) ===\n"
            "| `pure_26r_40k` | **1680.0 ± 73.0** | #3/14 | 92-0-68 (57.5%) | 11.2 ms/t | waffleopt:10-10 |\n"
            "| `pure_26r_50k` | **1690.0 ± 73.0** | #3/14 | 94-0-66 (58.8%) | 11.1 ms/t | waffleopt:11-9 |\n"
            "| `pure_26nr_40k` | **1645.0 ± 72.5** | #3/14 | 74-0-66 (52.9%) | 7.0 ms/t | waffleopt:14-6 |\n"
            "| `pure_16r_40k` | **1192.4 ± 42.5** | #5/26 | 58-0-70 (45.3%) | 9.4 ms/t | waffleopt:9-7 |\n"
            "| `search_26r_40k` | **1802.0 ± 76.0** | #3/14 | 104-0-56 (65.0%) | 38.5 ms/t | waffleopt:14-6 |\n"
            "| `search_26r_50k` | **1834.0 ± 77.0** | #3/14 | 109-0-51 (68.1%) | 38.1 ms/t | waffleopt:15-5 |\n"
            "- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-72`, `wo t30=+14`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=10.0/32.0`, `stagnation=0`\n"
            "- **Auto-steer decisions:** healthy progression\n"
            "*** ADVANCED WORK CHAMPION v30 (Gen 6.5: pure=1685.0, search=1818.0) ***\n"
            "[pr] Opened Draft PR -> https://github.com/AClaybrook/galcon/pull/39\n",
            encoding="utf-8",
        )

        # 6b. Live Colab Galcon Gen 7 PFSP self-play scratch log
        (scratch_dir / "galcon_gen7_s3_20261206_141536.log").write_text(
            "NVIDIA L4, 23034 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b16) | elapsed=0.01h/2.90h | best_pure=1500.4 ====================\n"
            "[gen7 selfplay] L=3 D=128 (788,786 params) | device=cuda | envs=128 x 240t | ppo_ep=3 bs=512 | lr=1.6e-04->4.0e-05 ent=0.0060->0.0015 | sp_frac=0.45 pool=8 wr=[15%..100%] | anchors=16 | start_iter=375 prior_games=38,880\n"
            "[gen7 it  376] g=128 (tot= 39,008 |    178 g/m |   1529 env-t/s) len=231.3 snd/t=0.77 rdr/t=4.55 pfsp=51.4%(70) | pol=+0.037 val=0.194 kl=0.0281 cl=0.21 ent=1.53/0.26 lr=1.1e-04 (19.4s+23.9s)\n"
            "[gen7 it  377] g=144 (tot= 39,152 |    176 g/m |   1615 env-t/s) len=225.6 snd/t=0.76 rdr/t=4.54 pfsp=48.6%(70) anc=5-0-11(31.2%) | pol=+0.024 val=0.224 kl=0.0292 cl=0.21 ent=1.51/0.25 lr=1.1e-04 (17.9s+24.3s) +snap#32\n"
            "=== gen7_b16 Held-Out Results (42,272 total games) ===\n"
            "| `pure_26r_40k` | **1463.9 +/- 72.4** | #7/15 | 63-0-97 (39.4%) | 7.9 ms/t | wafflenn:1-19 |\n"
            "| `pure_26r_50k` | **1582.7 +/- 72.8** | #6/15 | 79-0-81 (49.4%) | 7.7 ms/t | waffle:11-9 |\n"
            "| `pure_16r_40k` | **1078.1 +/- 43.3** | #10/27 | 41-2-85 (32.8%) | 6.3 ms/t | counter:9-7 |\n"
            "| `search_26r_40k` | **1513.0 +/- 72.6** | #7/15 | 69-0-91 (43.1%) | 28.3 ms/t | counter:14-6 |\n"
            "| `search_26r_50k` | **1635.2 +/- 73.2** | #5/15 | 86-0-74 (53.8%) | 28.9 ms/t | waffleopt:10-10 |\n"
            "- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-130`, `wo t30=-33`), `midgame_passive=False` (`wn mid rdr/t=0.92`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`\n"
            "| `arena:wafflenn` | 1-0-15 (123t) | 29%/1.15/2.15 (opp 15%/1.07/0.97) | 59%/0.70/0.92 (opp 34%/0.96/0.99) | -1 | -130 (`-0.57`) | -106 |\n"
            "| `arena:waffleopt` | 6-0-10 (134t) | 29%/1.17/1.78 (opp 7%/1.05/1.79) | 37%/0.61/1.32 (opp 12%/1.22/2.06) | +14 | -41 (`-0.24`) | -214 |\n"
            "[telemetry] Pushed colab_gen7_telemetry (gen7_b16: NEW_BEST)\n",
            encoding="utf-8",
        )

        # 7. 2-on-1 Combo Colab log (demultiplexes into Exoplanet + AGI-GTOC sub-runs!)
        (scratch_dir / "combo_r9_gtoc_20261205_150000.log").write_text(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB\n"
            "[combo] Launching exoplanet_r9 -> log /content/combo_logs/exoplanet_r9.log\n"
            "[combo] Launching agi_gtoc_r4 -> log /content/combo_logs/agi_gtoc_r4.log\n"
            "[exoplanet_r9] === [1/4] v4-hunt16-s0of4 (elapsed 0.05 h, free disk 210.0 GiB) ===\n"
            "[exoplanet_r9] [1/500] TIC 141761128 18s P=4.1234 SDE=13.4 SNR=8.2 flags=\n"
            "[exoplanet_r9] [2/500] TIC 286165382 19s P=9.5100 SDE=11.8 SNR=7.1 flags=centroid_flag\n"
            "[exoplanet_r9] [publish] opened Draft PR: https://github.com/AClaybrook/exoplanet-candidate/pull/120 (branch=colab/v4-hunt16-s0of4)\n"
            "[agi_gtoc_r4] Base solution : solutions/winners/neon1.txt (CONTROL=5087.22)\n"
            "[agi_gtoc_r4] STARTING WAVE v4.1/6 (next publish slot v8, seed=8101, elapsed=0.06h)\n"
            "[agi_gtoc_r4]   [VERIFIED # 1 4P:bal_112_4p] dv=440.2 max_br=298.0\n"
            "[agi_gtoc_r4] [WAVE 1 GATE] 1 candidate(s) passed strict Wave v4 DOP853 + dynamic gate:\n"
            "[agi_gtoc_r4]   PROMOTED [m2] SUPERM2_4P_M2_1_2_3_4 | J300=5140.50 (+33.28 vs bar 5107.22) J500=5340.10(+58.97) | Er=0.81 Eth=0.20\n"
            "[agi_gtoc_r4] [DRAFT PR OPENED] #64 -> https://github.com/AClaybrook/AGI-GTOC/pull/64 (branch: colab/gpu-search-v8)\n"
            "[combo:hb] exoplanet_r9:run(12m), agi_gtoc_r4:run(12m) | GPU: 72 %, 9100 MiB, 97887 MiB, 220 W\n",
            encoding="utf-8",
        )

        # coordinator.log must be ignored
        (scratch_dir / "coordinator.log").write_text("[12:00:00] 1/2 active: galcon(L4) | wait 120s\n", encoding="utf-8")

        # 8. Workspace metrics.jsonl (with trailing partial write) + duplicate colab_log.md (must dedup!) + archived colab_log.md with python code block
        ws = tmp / "my_project"
        ws.mkdir()
        (ws / "metrics.jsonl").write_text(
            '{"step": 1, "total_steps": 10, "run_name": "CustomExp", "val_acc": 72.5, "loss": 0.62, "elapsed_s": 5.0}\n'
            '{"step": 2, "total_steps": 10, "run_name": "CustomExp", "val_acc": 78.9, "loss": 0.44, "elapsed_s": 10.2, "best": true}\n'
            '{"step": 3, "partial_unfinished_line":',
            encoding="utf-8",
        )
        dup_arch = ws / "outputs" / "colab_galcon_gen65_20261205_092005"
        dup_arch.mkdir(parents=True)
        (dup_arch / "colab_log.md").write_text(
            "```python\nprint('STARTING WAVE v9.9/9 (seed=1, elapsed=0.1h)')\n```\n**Output**:\n```\nWAVE v30 (1/10)\n```\n",
            encoding="utf-8",
        )
        # Standalone archive colab_log.md where Python code block contains template strings that must NOT trigger false matches
        exo_arch = ws / "outputs" / "colab_exoplanet_r8_20261204_110000"
        exo_arch.mkdir(parents=True)
        (exo_arch / "colab_log.md").write_text(
            "# Colab Session: exoplanet_r8\n"
            "```python\n"
            'print(f"==================== WAVE v99 (9/10) | elapsed=1.0h/3.0h | work=1.0/1.0 | PR gate=1.0/1.0 ====================")\n'
            "```\n"
            "**Output**:\n"
            "```\n"
            "NVIDIA L4, 23034 MiB\n"
            "=== [2/2] v4-hunt15-s1of2 (elapsed 0.50 h, free disk 180.2 GiB) ===\n"
            "[100/100] TIC 999888777 15s P=2.5000 SDE=14.2 SNR=9.5 flags=\n"
            "Session finished in 45.2 min | Disk free: 180.0 / 235.7 GiB\n"
            "```\n",
            encoding="utf-8",
        )

        # Unrelated noise & pytest task logs must be ignored
        (task_dir / "task-noise.log").write_text("pytest 31 passed in 1.2s\n", encoding="utf-8")
        (task_dir / "task-pytest-kv.log").write_text(
            "pytest -q tests/test_galcon.py\n"
            "step 1: val=0.50 loss=0.20\n"
            "step 2: val=0.45 loss=0.18\n"
            "10 passed, 64 deselected in 17.5s\n",
            encoding="utf-8",
        )
        # Old (>7d) log must be hidden under default 7-day window, visible with max_age_days=14
        old_log = scratch_dir / "old_gen65_20261120_000000.log"
        old_log.write_text(
            "NVIDIA L4, 23034 MiB\n"
            "==================== WAVE v1 (1/2) | elapsed=0.1h/2.0h | work=1500.0/1600.0 | PR gate=1500.0/1600.0 ====================\n",
            encoding="utf-8",
        )
        old_ts = time.time() - 10 * 86400.0
        os.utime(old_log, (old_ts, old_ts))

        res = parser.collect_runs(app_data, [f"file://{ws}"])
        kinds = {}
        for r in res["runs"]:
            kinds.setdefault(r["kind"], []).append(r)
        assert len(res["runs"]) == 11, f"Expected 11 runs (6 legacy + galcon_gen6 + galcon_gen7 + 2 combo sub-runs + 1 exo archive), got {len(res['runs'])}: {[r['kind'] + ':' + r['title'] for r in res['runs']]}"
        # Verify 10-day-old run appears only when window expanded
        res_14d = parser.collect_runs(app_data, [f"file://{ws}"], max_age_days=14)
        assert len(res_14d["runs"]) == 12

        # Verify Galcon Gen 7
        g7 = kinds["galcon_gen7"][0]
        assert g7["status"] == "live" and g7["gpu"] == "L4" and g7["category"] == "galcon"
        assert "pure 1523.3" in g7["headline"] and "search 1574.1" in g7["headline"]
        g7_detail = parser.collect_runs(app_data, [str(ws)], selected_id=g7["id"])["active"]
        assert g7_detail["timing"]["last_roll_s"] == 17.9
        prim_ids = [s["key"] for s in g7_detail["charts"]["primary"]["series"]]
        assert prim_ids == ["pure_26r", "search_26r"], f"Expected clean Avg-only primary chart, got {prim_ids}"
        assert any(s["id"] == "kl" for s in g7_detail["charts"]["secondary"])
        assert any(s["id"] == "step_time" for s in g7_detail["charts"]["secondary"])
        assert any(s["id"] == "opening" for s in g7_detail["charts"]["secondary"])
        assert g7_detail["charts"]["primary"]["group"] == "eval"
        assert g7_detail["charts"]["primary"]["help"]
        assert any("WaffleNN -1 / WaffleOpt +14" in h["label"] for h in g7_detail["health"])

        # Verify Galcon Gen 6.5
        g6 = kinds["galcon_gen6"][0]
        assert g6["status"] == "live" and g6["gpu"] == "L4"
        assert g6["step"] == 1 and g6["total_steps"] == 10
        assert "search 1818.0" in g6["headline"] and "pure 1685.0" in g6["headline"]
        assert g6["prs"] == ["https://github.com/AClaybrook/galcon/pull/39"]
        g6_detail = parser.collect_runs(app_data, [str(ws)], selected_id=g6["id"])["active"]
        assert any(s["id"] == "opening" for s in g6_detail["charts"]["secondary"])
        assert any("open_hole OK" in h["label"] for h in g6_detail["health"])

        # Verify 2-on-1 combo demultiplexed cleanly into live Exoplanet + live AGI-GTOC
        gtoc = kinds["agi_gtoc"][0]
        assert gtoc["status"] == "live" and gtoc["gpu"] == "G4" and "(combo)" in gtoc["title"]
        assert "5140.50" in gtoc["headline"]
        assert gtoc["prs"] == ["https://github.com/AClaybrook/AGI-GTOC/pull/64"]

        exo_runs = kinds["exoplanet"]
        assert len(exo_runs) == 2
        exo_combo = next(r for r in exo_runs if "(combo)" in r["title"])
        exo_done = next(r for r in exo_runs if "(combo)" not in r["title"])
        assert exo_combo["status"] == "live" and exo_combo["gpu"] == "G4"
        assert exo_combo["prs"] == ["https://github.com/AClaybrook/exoplanet-candidate/pull/120"]
        assert exo_done["status"] == "done" and exo_done["gpu"] == "L4" and exo_done["step"] == 100

        # Verify legacy formats still work identically
        op = kinds["orbit_ppo"][0]
        assert op["status"] == "live" and op["step"] == 6 and op["total_steps"] == 30
        assert "best 50.0%" in op["headline"]
        assert kinds["orbit_softkd"][0]["status"] == "done" and kinds["orbit_softkd"][0]["step"] == 14
        assert kinds["galcon_ppo"][0]["status"] == "live" and "val 61.1%" in kinds["galcon_ppo"][0]["headline"]
        assert kinds["galcon_sup"][0]["status"] == "live"
        assert kinds["jsonl"][0]["title"] == "CustomExp" and kinds["jsonl"][0]["step"] == 2
        assert kinds["generic_log"][0]["step"] == 2

        detail = parser.collect_runs(app_data, [str(ws)], selected_id=op["id"])["active"]
        assert detail["eta_s"] is not None and detail["eta_s"] > 0
        assert detail["timing"]["last_roll_s"] == 29.3
        avg_series = next(s for s in detail["charts"]["primary"]["series"] if s["key"] == "avg")
        assert [p["x"] for p in avg_series["points"]] == [0, 3, 6]
        assert avg_series["points"][1]["best"] is True

        for f in (SIDECAR_DIR / "index.html", SIDECAR_DIR / "styles.css", SIDECAR_DIR / "app.js"):
            assert f.is_file() and f.stat().st_size > 100

        env = {**os.environ, "ANTIGRAVITY_SIDECAR_WEB_PORT": "18767"}
        proc = subprocess.Popen(
            [sys.executable, str(SIDECAR_DIR / "parser.py"), "--app-data", str(app_data), "--workspaces", str(ws), "--serve", "8765"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            for _ in range(25):
                try:
                    health = urllib.request.urlopen("http://127.0.0.1:18767/health", timeout=1)
                    assert health.status == 200 and health.read().decode("utf-8").strip() == "ok"

                    head_req = urllib.request.Request("http://127.0.0.1:18767/", method="HEAD")
                    assert urllib.request.urlopen(head_req, timeout=1).status == 200

                    html = urllib.request.urlopen("http://127.0.0.1:18767/?token=test", timeout=1).read().decode("utf-8")
                    assert "Training Monitor" in html and 'id="btn-theme"' in html and 'id="filter-row"' in html
                    assert 'id="tb-bar"' in html and 'id="tb-grid"' in html and 'id="tb-smooth"' in html and 'id="tb-compare"' in html
                    css = urllib.request.urlopen("http://127.0.0.1:18767/styles.css", timeout=1).read().decode("utf-8")
                    assert "color-scheme: dark;" in css and ".pr-link" in css and ".tb-grid" in css
                    api_res = json.loads(urllib.request.urlopen("http://127.0.0.1:18767/api/runs", timeout=1).read().decode("utf-8"))
                    assert len(api_res["runs"]) == 11
                    api_cmp = json.loads(
                        urllib.request.urlopen(f"http://127.0.0.1:18767/api/runs?run={g7['id']}&compare={g6['id']}", timeout=1).read().decode("utf-8")
                    )
                    assert api_cmp["compare"] is not None and api_cmp["compare"]["id"] == g6["id"]
                    api_14d = json.loads(urllib.request.urlopen("http://127.0.0.1:18767/api/runs?days=14", timeout=1).read().decode("utf-8"))
                    assert len(api_14d["runs"]) == 12
                    break
                except Exception:
                    time.sleep(0.1)
            else:
                raise AssertionError("Standalone HTTP server failed to respond on ANTIGRAVITY_SIDECAR_WEB_PORT")
        finally:
            proc.terminate()
            proc.wait(timeout=3)

        print("ALL UNIT TESTS PASSED:", sorted(kinds.keys()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _encode_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _make_tfevent_record(step: int, wall_time: float, tag: str, value: float) -> bytes:
    import struct

    tag_b = tag.encode("utf-8")
    # Summary.Value: field 1 = tag (wire 2), field 2 = simple_value (wire 5)
    val_msg = b"\x0a" + _encode_varint(len(tag_b)) + tag_b + b"\x15" + struct.pack("<f", value)
    # Summary: field 1 = value (wire 2)
    sum_msg = b"\x0a" + _encode_varint(len(val_msg)) + val_msg
    # Event: field 1 = wall_time (wire 1), field 2 = step (wire 0), field 5 = summary (wire 2)
    ev_msg = (
        b"\x09" + struct.pack("<d", wall_time)
        + b"\x10" + _encode_varint(step)
        + b"\x2a" + _encode_varint(len(sum_msg)) + sum_msg
    )
    return struct.pack("<QI", len(ev_msg), 0) + ev_msg + struct.pack("<I", 0)


def test_tfevents_and_gen7_stitching() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tm_tb_"))
    try:
        app_data = tmp / "app"
        scratch_dir = app_data / "brain" / "22222222-2222-2222-2222-222222222222" / "scratch"
        scratch_dir.mkdir(parents=True)
        ws = tmp / "proj"
        tb_dir = ws / "outputs" / "tb_gen7"
        tb_dir.mkdir(parents=True)

        # 1. Write native TensorBoard tfevents file
        t0 = time.time() - 600.0
        tb_bytes = (
            _make_tfevent_record(10000, t0, "eval/pure_26r_avg", 1612.5)
            + _make_tfevent_record(10000, t0 + 1.0, "eval/search_26r_avg", 1645.0)
            + _make_tfevent_record(20000, t0 + 300.0, "eval/pure_26r_avg", 1711.5)
            + _make_tfevent_record(20000, t0 + 301.0, "train/approx_kl", 0.0195)
        )
        (tb_dir / "events.out.tfevents.1700000000.test").write_bytes(tb_bytes)

        # 2. Write two sequential Gen 7 sessions -> must auto-synthesize stitched All-Sessions run
        (scratch_dir / "galcon_gen7_s3_20261206_140000.log").write_text(
            "NVIDIA L4, 23034 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b20) | elapsed=0.50h/2.90h | best_pure=1500.0 ====================\n"
            "[gen7 it  500] g=128 (tot= 50,000 |    180 g/m |   1600 env-t/s) len=220.0 snd/t=0.55 rdr/t=2.50 pfsp=50.0%(70) | pol=+0.010 val=0.180 kl=0.0200 cl=0.10 ent=1.70/0.15 lr=6.0e-05 (15.0s+20.0s)\n"
            "=== gen7_b20 Held-Out Results (50,000 total games) ===\n"
            "| `pure_26r_40k` | **1580.0 +/- 72.0** | #6/15 | 70-0-90 (43.8%) | 3.0 ms/t | waffle:10-10 |\n"
            "| `pure_26r_50k` | **1620.0 +/- 72.0** | #5/15 | 75-0-85 (46.9%) | 3.0 ms/t | waffle:12-8 |\n"
            "=== Gen 7 Session Summary (2.80h) ===\n",
            encoding="utf-8",
        )
        (scratch_dir / "galcon_gen7_s4_20261206_180000.log").write_text(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b30) | elapsed=0.40h/2.90h | best_pure=1600.0 ====================\n"
            "[gen7 it  900] g=192 (tot= 120,000 |    800 g/m |   7000 env-t/s) len=225.0 snd/t=0.50 rdr/t=2.80 pfsp=49.0%(106) | pol=-0.005 val=0.150 kl=0.0180 cl=0.08 ent=1.85/0.12 lr=4.5e-05 (6.0s+7.0s)\n"
            "=== gen7_b30 Held-Out Results (120,000 total games) ===\n"
            "| `pure_26r_40k` | **1680.0 +/- 72.0** | #4/15 | 80-0-80 (50.0%) | 2.4 ms/t | waffleopt:14-6 |\n"
            "| `pure_26r_50k` | **1740.0 +/- 72.0** | #4/15 | 86-0-74 (53.8%) | 2.4 ms/t | waffleopt:16-4 |\n",
            encoding="utf-8",
        )

        res = parser.collect_runs(app_data, [str(ws)])
        ids = [r["id"] for r in res["runs"]]
        assert "galcon_gen7_all_sessions" in ids, f"Missing stitched Gen 7 run in {ids}"
        stitched = parser.collect_runs(app_data, [str(ws)], selected_id="galcon_gen7_all_sessions")["active"]
        assert stitched["status"] == "live" and stitched["gpu"] == "G4"
        pts = stitched["charts"]["primary"]["series"][0]["points"]
        assert [p["games"] for p in pts] == [50000, 120000]
        assert len(stitched["charts"]["primary"]["session_markers"]) == 1

        tb_runs = [r for r in res["runs"] if r["kind"] == "tfevents"]
        assert len(tb_runs) == 1, f"Expected 1 tfevents run, got {tb_runs}"
        tb_det = parser.collect_runs(app_data, [str(ws)], selected_id=tb_runs[0]["id"])["active"]
        assert tb_det["charts"]["primary"]["tag"] == "eval/arena_elo_26p"
        assert tb_det["charts"]["primary"]["series"][0]["points"][-1]["y"] == 1711.5
        assert any(c["tag"] == "train/approx_kl" for c in tb_det["charts"]["secondary"])
        print("TFEVENTS + GEN7 STITCHING TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_step_reversion_monotonic_timeline() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tm_revert_"))
    try:
        app_data = tmp / "app"
        scratch_dir = app_data / "brain" / "33333333-3333-3333-3333-333333333333" / "scratch"
        scratch_dir.mkdir(parents=True)
        ws = tmp / "proj"
        tb_dir = ws / "outputs" / "tb_revert"
        tb_dir.mkdir(parents=True)

        # 1. Native TensorBoard tfevents with a checkpoint rollback (10k -> 20k -> rollback to 12k -> 15k)
        t0 = time.time() - 900.0
        tb_bytes = (
            _make_tfevent_record(10000, t0 + 0.0, "eval/pure_26r_avg", 1600.0)
            + _make_tfevent_record(20000, t0 + 100.0, "eval/pure_26r_avg", 1640.0)
            + _make_tfevent_record(12000, t0 + 200.0, "eval/pure_26r_avg", 1750.0)
            + _make_tfevent_record(15000, t0 + 300.0, "eval/pure_26r_avg", 1795.0)
        )
        (tb_dir / "events.out.tfevents.1700000100.revert").write_bytes(tb_bytes)

        # 2. Gen 7 multi-session rollback + continuation (s6 345k -> s7 rollback to 265.7k -> s8 continues cleanly)
        (scratch_dir / "galcon_gen7_s6_20261207_035133.log").write_text(
            "NVIDIA L4, 23034 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b60) | elapsed=2.50h/2.90h | best_pure=1720.1 ====================\n"
            "[gen7 it 1995] g=192 (tot=345,488 |    240 g/m |   1800 env-t/s) len=210.0 snd/t=0.55 rdr/t=2.50 pfsp=50.0%(106) | pol=+0.005 val=0.140 kl=0.0180 cl=0.09 ent=2.40/0.15 lr=4.0e-05 (15.0s+20.0s)\n"
            "=== gen7_b60 Held-Out Results (345,488 total games) ===\n"
            "| `pure_26r_40k` | **1630.0 +/- 72.0** | #5/15 | 70-0-90 (43.8%) | 3.0 ms/t | waffle:10-10 |\n"
            "| `pure_26r_50k` | **1650.0 +/- 72.0** | #5/15 | 72-0-88 (45.0%) | 3.0 ms/t | waffle:11-9 |\n"
            "=== Gen 7 Session Summary (2.90h) ===\n",
            encoding="utf-8",
        )
        (scratch_dir / "galcon_gen7_s7_20261207_125321.log").write_text(
            "NVIDIA A100-SXM4-40GB, 40960 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b61) | elapsed=0.01h/2.90h | best_pure=1720.1 ====================\n"
            "[gen7 it 1536] g=192 (tot=265,888 |    520 g/m |   2100 env-t/s) len=208.0 snd/t=0.78 rdr/t=3.30 pfsp=52.0%(106) | pol=-0.010 val=0.280 kl=0.0320 cl=0.14 ent=0.95/0.15 lr=8.6e-05 (19.0s+2.1s)\n"
            "[gen7 it 1580] g=208 (tot=274,576 |    500 g/m |   1900 env-t/s) len=200.0 snd/t=0.75 rdr/t=3.10 pfsp=58.0%(106) | pol=-0.006 val=0.222 kl=0.0250 cl=0.12 ent=1.08/0.13 lr=8.6e-05 (21.0s+2.0s)\n"
            "=== gen7_b61 Held-Out Results (274,576 total games) ===\n"
            "| `pure_26r_40k` | **1703.7 +/- 74.1** | #4/15 | 76-0-84 (47.5%) | 8.4 ms/t | waffleopt:15-5 |\n"
            "| `pure_26r_50k` | **1797.4 +/- 75.6** | #4/15 | 87-0-73 (54.4%) | 8.2 ms/t | waffleopt:14-6 |\n"
            "=== Gen 7 Session Summary (2.90h) ===\n",
            encoding="utf-8",
        )
        (scratch_dir / "galcon_gen7_s8_20261207_160000.log").write_text(
            "NVIDIA A100-SXM4-40GB, 40960 MiB\n"
            "==================== GEN 7 BLOCK 1 (gen7_b62) | elapsed=0.01h/2.90h | best_pure=1750.6 ====================\n"
            "[gen7 it 1581] g=192 (tot=274,768 |    530 g/m |   2100 env-t/s) len=204.0 snd/t=0.77 rdr/t=3.20 pfsp=56.0%(106) | pol=-0.005 val=0.215 kl=0.0240 cl=0.11 ent=1.05/0.13 lr=8.4e-05 (19.0s+2.1s)\n"
            "=== gen7_b62 Held-Out Results (274,768 total games) ===\n"
            "| `pure_26r_40k` | **1740.0 +/- 74.0** | #4/15 | 80-0-80 (50.0%) | 8.3 ms/t | waffleopt:16-4 |\n"
            "| `pure_26r_50k` | **1820.0 +/- 75.0** | #4/15 | 90-0-70 (56.3%) | 8.2 ms/t | waffleopt:16-4 |\n",
            encoding="utf-8",
        )

        res = parser.collect_runs(app_data, [str(ws)], selected_id="galcon_gen7_all_sessions")
        stitched = res["active"]
        elo_pts = stitched["charts"]["primary"]["series"][0]["points"]
        xs = [p["games"] for p in elo_pts]
        # Must be strictly monotonic forward in time (no jump back from 345,488 to 274,576!)
        assert xs == sorted(xs) and len(set(xs)) == 3, f"Non-monotonic Elo games: {xs}"
        assert xs[0] == 345488
        # s7 started from prior 265,696 (265,888 - 192) -> +8,880 games in b61 -> 345,488 + 8,880 = 354,368
        assert xs[1] == 354368 and elo_pts[1]["raw_games"] == 274576
        # s8 continued seamlessly from s7 (+192 games) -> 354,560 (keeping the same offset!)
        assert xs[2] == 354560 and elo_pts[2]["raw_games"] == 274768

        # Iteration series must also be strictly increasing in BOTH games and iter
        wr_chart = next(c for c in stitched["charts"]["secondary"] if c["id"] == "wr")
        it_pts = wr_chart["series"][0]["points"]
        it_games = [p["games"] for p in it_pts]
        it_iters = [p["iter"] for p in it_pts]
        assert it_games == [345488, 345680, 354368, 354560], f"Unexpected iter games: {it_games}"
        assert it_iters == [1995, 1996, 2040, 2041], f"Unexpected iter nums: {it_iters}"

        # Session marker for s7 flags rollback cleanly at the continuation boundary (not back at 265k!)
        markers = stitched["charts"]["primary"]["session_markers"]
        assert len(markers) == 2
        assert markers[0]["reverted"] is True and "↩265k" in markers[0]["label"]
        assert markers[0]["games"] == 345680
        assert markers[1]["reverted"] is False and markers[1]["games"] == 354560

        # Verify TensorBoard tfevents rollback stayed chronological and strictly monotonic
        tb_runs = [r for r in res["runs"] if r["kind"] == "tfevents"]
        assert len(tb_runs) == 1
        tb_det = parser.collect_runs(app_data, [str(ws)], selected_id=tb_runs[0]["id"])["active"]
        tb_pts = tb_det["charts"]["primary"]["series"][0]["points"]
        assert [p["y"] for p in tb_pts] == [1600.0, 1640.0, 1750.0, 1795.0]
        assert [p["games"] for p in tb_pts] == [10000, 20000, 30000, 33000]
        assert tb_pts[2]["raw_games"] == 12000 and tb_pts[3]["raw_games"] == 15000
        print("STEP REVERSION MONOTONIC TIMELINE TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_manifests()
    test_all_log_formats()
    test_tfevents_and_gen7_stitching()
    test_step_reversion_monotonic_timeline()
