#!/usr/bin/env python3
"""End-to-End Repository Smoke Test for dexia2/badminton-analysis.

Zero-dependency Python 3 integration test script that exercises the full
4-layer badminton analysis & simulation repository inside a temporary directory
and prints a concise PASS/FAIL summary table:

  1. sim/physics/shuttle_aerodynamics.py self-tests
  2. pipelines/tactics/convert_shuttleset.py --synthetic-test
  3. pipelines/tactics/train_policy_bc.py --synthetic-test (exporting policy_checkpoint.json)
  4. sim/engine/rally_simulator.py with --policy-checkpoint & --attach-skeleton
  5. pipelines/cv/scripts/validate_shuttleset_3d.py on exported shuttleset_3d_records
  6. pipelines/tactics/fit_era_posteriors.py --synthetic-test
  7. pipelines/cv/scripts/rally_segmenter.py --synthetic-test
  8. sim/motion/smpl_motion_library.py --self-test
  9. JSON/JSONL integrity check across priors, knowledge bases, schema & pilot notebook

Usage:
    python3 scripts/run_e2e_smoke.py
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CheckResult:
    index: int
    name: str
    passed: bool
    elapsed_s: float
    detail: str


def _run_cmd(cmd: List[str], cwd: Path = REPO_ROOT) -> Tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _last_nonempty_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _run_check(
    index: int,
    name: str,
    fn: Callable[[], str],
) -> CheckResult:
    t0 = time.monotonic()
    try:
        detail = fn()
        return CheckResult(index=index, name=name, passed=True, elapsed_s=time.monotonic() - t0, detail=detail)
    except Exception as exc:
        return CheckResult(index=index, name=name, passed=False, elapsed_s=time.monotonic() - t0, detail=str(exc))


def main() -> int:
    py = sys.executable
    results: List[CheckResult] = []

    with tempfile.TemporaryDirectory(prefix="badminton_e2e_smoke_") as tmp:
        tmp_dir = Path(tmp)
        ckpt_path = tmp_dir / "policy_checkpoint.json"
        replay_path = tmp_dir / "replay_stage2.json"
        records_path = tmp_dir / "shuttleset_3d_records.json"
        val_report_path = tmp_dir / "validation_report.json"
        rallies_path = tmp_dir / "rallies.json"

        # 1. sim/physics/shuttle_aerodynamics.py self-tests
        def check_1() -> str:
            rc, out, err = _run_cmd([py, "sim/physics/shuttle_aerodynamics.py"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "self-tests passed"

        # 2. pipelines/tactics/convert_shuttleset.py --synthetic-test
        def check_2() -> str:
            rc, out, err = _run_cmd([py, "pipelines/tactics/convert_shuttleset.py", "--synthetic-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "synthetic-test passed"

        # 3. pipelines/tactics/train_policy_bc.py --synthetic-test (exporting policy_checkpoint.json)
        def check_3() -> str:
            rc, out, err = _run_cmd([py, "pipelines/tactics/train_policy_bc.py", "--synthetic-test"])
            if rc != 0:
                raise RuntimeError(f"CLI --synthetic-test exit={rc}: {err or out}")

            # Export portable policy_checkpoint.json into temp dir for Step 4
            export_code = (
                "from pathlib import Path; import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "from pipelines.tactics.train_policy_bc import run_synthetic_test; "
                f"raise SystemExit(run_synthetic_test(backend='stdlib', out_path=Path({str(ckpt_path)!r})))"
            )
            rc2, out2, err2 = _run_cmd([py, "-c", export_code])
            if rc2 != 0:
                raise RuntimeError(f"checkpoint export exit={rc2}: {err2 or out2}")
            if not ckpt_path.exists():
                raise RuntimeError(f"checkpoint not created at {ckpt_path}")
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            eras = len(ckpt.get("era_policies") or {})
            top1 = (ckpt.get("evaluation_metrics") or {}).get("overall_era_conditioned", {}).get("top1_accuracy")
            return f"eras={eras}, top1={top1}, exported {ckpt_path.name}"

        # 4. sim/engine/rally_simulator.py with --policy-checkpoint & --attach-skeleton
        def check_4() -> str:
            if not ckpt_path.exists():
                raise RuntimeError("missing policy_checkpoint.json from Check 3")
            rc, out, err = _run_cmd([
                py,
                "sim/engine/rally_simulator.py",
                "--player-a", "lin_dan_2012",
                "--player-b", "wang_shixian_2014",
                "--points", "3",
                "--policy-checkpoint", str(ckpt_path),
                "--attach-skeleton",
                "--out", str(replay_path),
            ])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            replay = json.loads(replay_path.read_text(encoding="utf-8"))
            if replay.get("stage") != 2:
                raise RuntimeError(f"expected stage=2, got {replay.get('stage')}")
            if not replay.get("policy_checkpoint"):
                raise RuntimeError("replay missing policy_checkpoint metadata")
            topo = replay.get("skeleton_topology") or {}
            if len(topo.get("joint_names") or []) != 24:
                raise RuntimeError("skeleton_topology does not have 24 joints")
            rallies = replay.get("rallies") or []
            if not rallies:
                raise RuntimeError("no rallies simulated")
            total_frames = 0
            for r in rallies:
                frames = r.get("frames") or []
                if not frames:
                    raise RuntimeError(f"rally {r.get('rally_id')} has no frames")
                total_frames += len(frames)
                fr0 = frames[0]
                if "skeleton_a" not in fr0 or "skeleton_b" not in fr0:
                    raise RuntimeError("frames missing skeleton_a / skeleton_b")
                if len(fr0["skeleton_a"].get("joints") or []) != 24 or len(fr0["skeleton_b"].get("joints") or []) != 24:
                    raise RuntimeError("skeleton frame does not contain 24 joints")
            recs = replay.get("shuttleset_3d_records") or []
            if not recs:
                raise RuntimeError("shuttleset_3d_records is empty")
            records_path.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
            score = replay["summary"]["final_score"]
            return f"stage=2, score={score[0]}-{score[1]}, rallies={len(rallies)}, frames={total_frames}, records={len(recs)}"

        # 5. pipelines/cv/scripts/validate_shuttleset_3d.py on exported shuttleset_3d_records
        def check_5() -> str:
            if not records_path.exists():
                raise RuntimeError("missing shuttleset_3d_records.json from Check 4")
            rc, out, err = _run_cmd([
                py,
                "pipelines/cv/scripts/validate_shuttleset_3d.py",
                "--input", str(records_path),
                "--report-json", str(val_report_path),
            ])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            report = json.loads(val_report_path.read_text(encoding="utf-8"))
            summary = report.get("summary") or {}
            total = summary.get("total_records", 0)
            valid = summary.get("valid_records", 0)
            invalid = summary.get("invalid_records", 0)
            if not report.get("passed") or invalid:
                raise RuntimeError(f"validation failed: {valid}/{total} valid, {invalid} invalid")
            return f"valid={valid}/{total}, schema_ok"

        # 6. pipelines/tactics/fit_era_posteriors.py --synthetic-test
        def check_6() -> str:
            rc, out, err = _run_cmd([py, "pipelines/tactics/fit_era_posteriors.py", "--synthetic-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "synthetic-test passed"

        # 7. pipelines/cv/scripts/rally_segmenter.py --synthetic-test
        def check_7() -> str:
            rc, out, err = _run_cmd([
                py,
                "pipelines/cv/scripts/rally_segmenter.py",
                "--synthetic-test",
                "--out", str(rallies_path),
            ])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "synthetic-test passed"

        # 8. sim/motion/smpl_motion_library.py --self-test
        def check_8() -> str:
            rc, out, err = _run_cmd([py, "sim/motion/smpl_motion_library.py", "--self-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "self-test passed"

        # 9. JSON/JSONL integrity check
        def check_9() -> str:
            prior_files = sorted(REPO_ROOT.glob("players/*/era_parameters_prior.json"))
            kb_files = sorted(REPO_ROOT.glob("players/*/knowledge_base.jsonl"))
            schema_file = REPO_ROOT / "docs/schema/shuttleset_3d_schema.json"
            nb_file = REPO_ROOT / "pipelines/cv/notebooks/e2e_single_match_pilot.ipynb"

            if len(prior_files) < 2:
                raise RuntimeError(f"expected >=2 era_parameters_prior.json files, found {len(prior_files)}")
            if len(kb_files) < 2:
                raise RuntimeError(f"expected >=2 knowledge_base.jsonl files, found {len(kb_files)}")

            for pf in prior_files:
                data = json.loads(pf.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not data.get("eras"):
                    raise RuntimeError(f"{pf.relative_to(REPO_ROOT)} missing 'eras' object")

            kb_entries = 0
            for kf in kb_files:
                lines = [ln.strip() for ln in kf.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    raise RuntimeError(f"{kf.relative_to(REPO_ROOT)} is empty")
                for ln_no, ln in enumerate(lines, start=1):
                    obj = json.loads(ln)
                    if not isinstance(obj, dict):
                        raise RuntimeError(f"{kf.relative_to(REPO_ROOT)}:{ln_no} is not a JSON object")
                kb_entries += len(lines)

            schema_data = json.loads(schema_file.read_text(encoding="utf-8"))
            if not isinstance(schema_data, dict) or "properties" not in schema_data:
                raise RuntimeError("shuttleset_3d_schema.json missing 'properties'")

            nb_data = json.loads(nb_file.read_text(encoding="utf-8"))
            cells = nb_data.get("cells")
            if not isinstance(cells, list) or not cells:
                raise RuntimeError("e2e_single_match_pilot.ipynb has no cells")

            return (
                f"priors={len(prior_files)}, kb_files={len(kb_files)} ({kb_entries} entries), "
                f"schema_props={len(schema_data['properties'])}, nb_cells={len(cells)}"
            )

        # 10. Clip Studio index builder self-test (synthetic Stage 4 data)
        def check_10() -> str:
            rc, out, err = _run_cmd([py, "pipelines/cv/scripts/build_clip_index.py", "--self-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "self-test passed"

        # 11. Viewer server self-test (Range 206/416, traversal, annotations API, write confinement)
        def check_11() -> str:
            rc, out, err = _run_cmd([py, "scripts/serve_viewer.py", "--self-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "self-test passed"

        # 12. Repeated-frame (25p -> 30p padding) detector self-test
        def check_12() -> str:
            rc, out, err = _run_cmd([py, "pipelines/cv/scripts/repeated_frame_check.py", "--self-test"])
            if rc != 0:
                raise RuntimeError(f"exit={rc}: {err or out}")
            return _last_nonempty_line(out) or "self-test passed"

        checks = [
            (1, "shuttle_aerodynamics.py self-tests", check_1),
            (2, "convert_shuttleset.py --synthetic-test", check_2),
            (3, "train_policy_bc.py --synthetic-test + ckpt", check_3),
            (4, "rally_simulator.py + policy + skeleton", check_4),
            (5, "validate_shuttleset_3d.py on replay records", check_5),
            (6, "fit_era_posteriors.py --synthetic-test", check_6),
            (7, "rally_segmenter.py --synthetic-test", check_7),
            (8, "smpl_motion_library.py --self-test", check_8),
            (9, "JSON/JSONL/Schema/Notebook integrity", check_9),
            (10, "build_clip_index.py --self-test", check_10),
            (11, "serve_viewer.py --self-test (Range/API)", check_11),
            (12, "repeated_frame_check.py --self-test", check_12),
        ]

        for idx, label, fn in checks:
            results.append(_run_check(idx, label, fn))

    # Print formatted PASS/FAIL summary table
    total_time = sum(r.elapsed_s for r in results)
    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)

    print()
    print("=== badminton-analysis End-to-End Smoke Test ===")
    header = f"{'#':>2} | {'Check':<44} | {'Status':<6} | {'Time':>6} | Detail"
    sep = "-" * len(header) + "-" * 24
    print(header)
    print(sep)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        detail = r.detail if len(r.detail) <= 96 else (r.detail[:93] + "...")
        print(f"{r.index:>2} | {r.name:<44} | {status:<6} | {r.elapsed_s:>5.2f}s | {detail}")
    print(sep)
    print(f"Summary: {n_pass}/{n_total} checks PASSED in {total_time:.2f}s")
    print()

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
