"""Data table (Table 2) from results/data_audit.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RESULTS, ROOT, read_json

a = read_json(RESULTS / "data_audit.json")
TAB = ROOT / "paper" / "tables"; TAB.mkdir(exist_ok=True)
rows = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Split & Memes & Hum. & Sar. & Off. & Mot. \\", r"\midrule"]
for sp, name in [("train", "Memotion 1 train"), ("val", "Memotion 1 validation"), ("test", "Memotion 1 test")]:
    d = a[sp]
    rows.append(f"{name} & {d['n']:,} & " + " & ".join(f"{d['P_'+l]*100:.1f}" for l in ["hum", "sar", "off", "mot"]) + r" \\")
rows.append(r"\midrule")
n = a["m2_train"]["n"] + a["m2_val"]["n"]
rate = {l: (a["m2_train"]["P_" + l] * a["m2_train"]["n"] + a["m2_val"]["P_" + l] * a["m2_val"]["n"]) / n for l in ["hum", "sar", "off", "mot"]}
rows.append(f"Memotion 2 (transfer) & {n:,} & " + " & ".join(f"{rate[l]*100:.1f}" for l in rate) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
(TAB / "data_rows.tex").write_text("\n".join(rows), encoding="utf-8")
print("\n".join(rows))
