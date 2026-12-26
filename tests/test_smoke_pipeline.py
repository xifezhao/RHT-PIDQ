"""End-to-end minimal smoke tests for scripts 01, 02, 07 (dry-run), and 08."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


EXP_ROOT = Path(__file__).resolve().parent.parent


def test_smoke_theory_and_gemm_and_backfill_dry_run(tmp_path: Path) -> None:
    theory_out = tmp_path / "theory"
    gemm_out = tmp_path / "gemm"

    subprocess.run(
        [
            sys.executable,
            str(EXP_ROOT / "scripts" / "01_run_theory_verification.py"),
            "--config",
            str(EXP_ROOT / "configs" / "theory_mc.yaml"),
            "--output-dir",
            str(theory_out),
            "--smoke",
        ],
        check=True,
    )
    assert (theory_out / "theorem1_mc.json").exists()
    assert (theory_out / "hardware_bitexact.json").exists()
    assert (theory_out / "side_information.json").exists()

    hw = json.loads((theory_out / "hardware_bitexact.json").read_text(encoding="utf-8"))
    assert all(r["thm3_satisfied"] for r in hw["records"])

    subprocess.run(
        [
            sys.executable,
            str(EXP_ROOT / "scripts" / "02_run_gemm_nmse.py"),
            "--config",
            str(EXP_ROOT / "configs" / "gemm_nmse.yaml"),
            "--output-dir",
            str(gemm_out),
            "--smoke",
        ],
        check=True,
    )
    assert (gemm_out / "gemm_nmse_d128.json").exists()

    # Dry-run backfill & audit report
    subprocess.run(
        [
            sys.executable,
            str(EXP_ROOT / "scripts" / "07_backfill_paper.py"),
            "--tex",
            str(EXP_ROOT.parent / "bare_jrnl_new_sample4.tex"),
            "--results-dir",
            str(tmp_path),
            "--dry-run",
        ],
        check=True,
    )
    assert (tmp_path / "backfill_manifest.json").exists()

    subprocess.run(
        [
            sys.executable,
            str(EXP_ROOT / "scripts" / "08_generate_audit_report.py"),
            "--results-dir",
            str(tmp_path),
        ],
        check=True,
    )
    assert (tmp_path / "audit_report.md").exists()
