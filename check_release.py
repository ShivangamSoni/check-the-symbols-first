"""Quick check of this repository, without datasets and without a GPU.

Copies the repository to a temporary folder, builds the table rows again from results/, compares them with the rows
that the paper uses, and scores the pair check again. Nothing in this folder changes.
Needs numpy and pandas. Usage: python check_release.py
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ["paper/tables/make_tables.py", "paper/tables/make_ext_tables.py", "scripts/p1_table6.py"]
ROWS = {"Table 1": ["main_rows.tex", "main_rows_compact.tex"], "Table 2": ["hyp_rows.tex", "hyp_rows_compact.tex"],
        "Table 4": ["p1_rows.tex"], "Table 5": ["shared_rows.tex"], "Table 6": ["audit_rows.tex"],
        "Table 7": ["cost_rows.tex"]}


def norm(p):
    return p.read_text(encoding="utf-8").replace("\r\n", "\n").strip()


ok = True
with tempfile.TemporaryDirectory() as t:
    W = Path(t) / "copy"
    shutil.copytree(ROOT, W, ignore=shutil.ignore_patterns(".git", "datasets", "data", "__pycache__", ".venv", "venv"))
    for names in ROWS.values():          # delete the rows first, so that an old file cannot pass the check
        for n in names:
            (W / "paper" / "tables" / n).unlink()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for s in BUILD:
        r = subprocess.run([sys.executable, "-W", "ignore", str(W / s)], cwd=W, env=env, capture_output=True, text=True,
                           encoding="utf-8")
        if r.returncode:
            ok = False
            print("FAILED", s, "\n", r.stderr[-800:])
    for table, names in ROWS.items():
        for n in names:
            new = W / "paper" / "tables" / n
            same = new.exists() and norm(new) == norm(ROOT / "paper" / "tables" / n)
            ok &= same
            print(("same      " if same else "DIFFERENT ") + table + ": " + n)
    out = Path(t) / "pair_check.json"
    r = subprocess.run([sys.executable, str(W / "scripts/pair_check_score.py"),
                        str(W / "annotation/pair_check/pair_check_answers.csv"), str(out)],
                       cwd=W, env=env, capture_output=True, text=True, encoding="utf-8")
    old = ROOT / "results/extension/pair_check_human/result.json"
    same = r.returncode == 0 and json.loads(out.read_text(encoding="utf-8")) == json.loads(old.read_text(encoding="utf-8"))
    ok &= same
    print(("same      " if same else "DIFFERENT ") + "pair check" + ("" if r.returncode == 0 else "\n" + r.stderr[-800:]))
print("All checks passed." if ok else "At least one check failed.")
sys.exit(0 if ok else 1)
