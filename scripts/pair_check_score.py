"""Score the human pair check (rule fixed before the check starts).

Input: annotation/pair_check/pair_check_answers.csv from the blind form (or a path given as the first argument).
All 80 answers are needed, each one same / different / cant_tell. Per group (50 accepted, 30 rejected only by the
text test) the result is the number judged the same meme out of all pairs in the group; "cant_tell" counts as not the
same and is also reported. No pair is dropped and the matching rule does not change.
Writes results/extension/pair_check_human/result.json (with a second argument: to that path instead).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.common import RESULTS, ROOT, write_json

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "annotation" / "pair_check" / "pair_check_answers.csv"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "extension" / "pair_check_human" / "result.json"
key = pd.read_csv(RESULTS / "extension" / "pair_check_human" / "key.csv")
a = pd.read_csv(src, dtype=str, keep_default_na=False)
ANS = ["same", "different", "cant_tell"]
if not a.pair_id.is_unique or set(a.pair_id) != set(key.pair_id):
    sys.exit("The file must hold each of the 80 pair ids exactly once.")
if not a.answer.isin(ANS).all():
    sys.exit("Unknown or missing answer for: " + ", ".join(a.pair_id[~a.answer.isin(ANS)]))
d = key.merge(a, on="pair_id")
out = {}
for g, x in d.groupby("group"):
    out[g] = {"n": int(len(x)), **{k: int((x.answer == k).sum()) for k in ANS},
              "not_same_pairs": x[x.answer != "same"][["pair_id", "sample_id", "memotion_id", "answer"]].to_dict("records")}
write_json(out, dst)
for g, v in out.items():
    print(g, v)
