#!/usr/bin/env python3
"""3-gate adversarial pre-flight verifier for `helical-mrope` (Unit B).

Usage:
    python3 .agents/skills/verify-helical-mrope/scripts/verify_repo.py [--full] [--skip-pdf]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[4]

CORE_TESTS = [
    "tests/test_v2_key_bias_2ch.py",
    "tests/test_stage14_factorial_dedup_flow.py",
    "tests/test_jacobian_mrope.py",
]


def _run(cmd: list[str], cwd: pathlib.Path = ROOT, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, text=True, capture_output=True)


def gate_1_frozen_artifacts() -> None:
    print("\n=== Gate 1: Frozen Pre-Registrations & Confirmatory Stage JSON Integrity ===")
    ref = _run(["git", "rev-parse", "--verify", "origin/main"], check=False)
    if ref.returncode != 0:
        print("  [WARN] origin/main not found; skipped git diff check.")
        return
    tracked = _run(
        ["git", "ls-tree", "-r", "--name-only", "origin/main"],
        check=True,
    ).stdout.splitlines()
    frozen = [p for p in tracked if re.match(r"^PREREG_.*\.md$", p) or re.match(r"^results/stage.*\.json$", p)]
    if frozen:
        diff = _run(["git", "diff", "--name-only", "origin/main", "--", *frozen], check=True).stdout.strip()
        if diff:
            raise AssertionError(f"Frozen pre-registrations or stage JSONs modified vs origin/main:\n{diff}")
        n_prereg = sum(1 for p in frozen if p.startswith("PREREG_"))
        n_json = len(frozen) - n_prereg
        print(f"  [OK] {n_prereg} PREREG_*.md and {n_json} origin/main results/stage*.json artifacts are untouched.")


def gate_2_pytest_suite(full: bool = False) -> None:
    label = "Full 185-test suite" if full else "Core 29-test causality/2-ch/factorial/KV suite"
    print(f"\n=== Gate 2: {label} (pytest) ===")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "pytest", "-q"] if full else [sys.executable, "-m", "pytest", "-q", *CORE_TESTS]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(f"pytest failed ({dt:.1f}s):\n{proc.stdout}\n{proc.stderr}")
    summary_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    print(f"  [OK] {summary_line} ({dt:.1f}s)")


def gate_3_manuscript_and_guards(skip_pdf: bool = False) -> None:
    print("\n=== Gate 3: Canonical Preprint Sync, Regression-String Guards & Double-Blind Hygiene ===")
    tex = (ROOT / "paper" / "main.tex").read_text()
    bbl = (ROOT / "paper" / "main.bbl").read_text()
    readme = (ROOT / "README.md").read_text()
    paper_md = (ROOT / "PAPER.md").read_text()

    assert "\\anonymousfalse" in tex, "paper/main.tex must default to \\anonymousfalse"
    assert "D_{\\mathrm{KL}}" in tex, "paper/main.tex must explicitly define D_KL!"

    # Regression guards against previously retracted/stale strings
    for name, content in [("README.md", readme), ("PAPER.md", paper_md), ("paper/main.tex", tex)]:
        for forbidden in ("17.96 GB", "34.79 GB", "while training ~14% faster"):
            assert forbidden not in content, f"Forbidden stale string {forbidden!r} reappeared in {name}!"
    assert "while training `~14%` faster" not in paper_md, "Retracted '~14% faster' claim reappeared in PAPER.md!"
    assert (ROOT / "STAGE15_16_GATE_SCORECARD.md").exists(), "Missing STAGE15_16_GATE_SCORECARD.md!"
    print("  [OK] Regression-string guards (binary GiB, ~14% retraction, D_KL definition, scorecard) passed.")

    uncommented = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())
    cited: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", uncommented):
        for key in grp.split(","):
            k = key.strip()
            if k:
                cited.add(k)
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl))
    missing = cited - bbl_keys
    extra = bbl_keys - cited
    assert not missing and not extra, f"paper/main.tex <-> paper/main.bbl mismatch! missing={missing}, extra={extra}"
    print(f"  [OK] paper/main.tex <-> paper/main.bbl exact 1-to-1 bijection ({len(cited)} citations).")

    if skip_pdf:
        print("  [SKIP] Skipping tectonic double-blind PDF compile (--skip-pdf).")
        return

    tectonic = shutil.which("tectonic") or ("/opt/homebrew/bin/tectonic" if pathlib.Path("/opt/homebrew/bin/tectonic").exists() else None)
    pdftotext = shutil.which("pdftotext")
    if not tectonic or not pdftotext:
        print("  [WARN] tectonic or pdftotext not found; skipping live double-blind PDF build.")
        return

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        pdir = ROOT / "paper"
        shutil.copy(pdir / "main.tex", td / "main.tex")
        shutil.copy(pdir / "references.bib", td / "references.bib")
        shutil.copy(pdir / "tmlr.sty", td / "tmlr.sty")
        shutil.copy(pdir / "tmlr.bst", td / "tmlr.bst")
        shutil.copytree(pdir / "figures", td / "figures")
        (td / "main.tex").write_text(tex.replace("\\anonymousfalse", "\\anonymoustrue", 1))
        res = _run([tectonic, "--keep-intermediates", "--keep-logs", "main.tex"], cwd=td, check=False)
        if res.returncode != 0:
            raise AssertionError(f"Anonymous tectonic build failed:\n{res.stdout}\n{res.stderr}")
        log_txt = (td / "main.log").read_text(errors="ignore")
        bad_log = [ln for ln in log_txt.splitlines() if re.search(r"Overfull|Undefined|Multiply", ln)]
        assert not bad_log, "Overfull/Undefined warnings in anonymous build:\n" + "\n".join(bad_log[:10])
        anon_bbl = (td / "main.bbl").read_text()
        anon_pdf_txt = _run([pdftotext, str(td / "main.pdf"), "-"], cwd=td).stdout
        pat = r"(Peter\s+Wei|peterwei|metanoetes|github\.com|huggingface\.co)"
        leaks_bbl = re.findall(pat, anon_bbl, re.I)
        leaks_pdf = re.findall(pat, anon_pdf_txt, re.I)
        assert not leaks_bbl and not leaks_pdf, f"Double-blind leaks! bbl={leaks_bbl}, pdf={leaks_pdf}"
    print("  [OK] \\anonymoustrue tectonic build passed with 0 Overfull/Undefined and 0 author/repo leaks.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run all 185 pytest tests instead of 29 core tests")
    parser.add_argument("--skip-pdf", action="store_true", help="Skip live tectonic double-blind PDF check")
    args = parser.parse_args()
    t0 = time.perf_counter()
    gate_1_frozen_artifacts()
    gate_2_pytest_suite(full=args.full)
    gate_3_manuscript_and_guards(skip_pdf=args.skip_pdf)
    print(f"\nALL 3 VERIFICATION GATES PASSED in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
