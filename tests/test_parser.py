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

        # Unrelated noise log ignored
        (task_dir / "task-noise.log").write_text("pytest 31 passed in 1.2s\n", encoding="utf-8")

        res = parser.collect_runs(app_data, [f"file://{ws}"])
        kinds = {}
        for r in res["runs"]:
            kinds.setdefault(r["kind"], []).append(r)
        assert len(res["runs"]) == 10, f"Expected 10 runs (6 legacy + galcon_gen6 + 2 combo sub-runs + 1 exo archive), got {len(res['runs'])}: {[r['kind'] + ':' + r['title'] for r in res['runs']]}"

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
                    css = urllib.request.urlopen("http://127.0.0.1:18767/styles.css", timeout=1).read().decode("utf-8")
                    assert "color-scheme: dark;" in css and ".pr-link" in css
                    api_res = json.loads(urllib.request.urlopen("http://127.0.0.1:18767/api/runs", timeout=1).read().decode("utf-8"))
                    assert len(api_res["runs"]) == 10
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


if __name__ == "__main__":
    test_manifests()
    test_all_log_formats()
