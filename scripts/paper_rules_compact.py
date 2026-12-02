"""Single-column version of the rules table for the page budget: drops the confidence and p-value columns of
paper/tables/rules_rows.tex (written by scripts/11_tables_figures.py) and writes paper/tables/rules_rows_compact.tex.
Columns kept: ID, antecedent, consequent, count, added value, weight. Keeps the six relaxed rules (X) with the
largest added value (listed in ID order) and the three mismatch rules (M); all rules are in rules/rules_F2r.json.
"""
from pathlib import Path

T = Path(__file__).resolve().parents[1] / "paper" / "tables"
N_X = 6
rows = []
for line in (T / "rules_rows.tex").read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if not s.endswith("\\\\"):
        rows.append(("raw", line)); continue
    cells = [c.strip() for c in s[:-2].split("&")]
    if len(cells) != 8:
        rows.append(("raw", line)); continue
    rid, ante, cons, cnt, c, av, p, w = cells
    rows.append(("rule", rid, f"{rid} & {ante} & {cons} & {cnt} & {av} & {w} \\\\", float(av)))
xs = [r for r in rows if r[0] == "rule" and r[1].startswith("X")]
keep = {r[1] for r in sorted(xs, key=lambda r: -r[3])[:N_X]}
out = [r[1] if r[0] == "raw" else r[2] for r in rows if r[0] == "raw" or not r[1].startswith("X") or r[1] in keep]
(T / "rules_rows_compact.tex").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
