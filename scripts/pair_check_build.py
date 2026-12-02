"""Blind form for the human pair check. Same 80 pairs as the samples drawn in scripts/shared_images.py
(50 accepted, seed 2041; 30 rejected only by the text test, seed 2042). Order and left/right side are shuffled (seed
2051). The form shows only the two images: no group, hash distance, caption, similarity, dataset name or earlier
verdict. Only the pair ids are read from the sample files.

Writes annotation/pair_check/pair_check_form.html (contains dataset images, not included) and
results/extension/pair_check_human/key.csv (the checker must not open it before finishing).
Scoring: scripts/pair_check_score.py.
"""
import base64, io, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image
from src.common import PROC, RESULTS, ROOT

from src.common import RAW as DATA
SRC = RESULTS / "extension" / "pair_check_final"
KEY = RESULTS / "extension" / "pair_check_human"; KEY.mkdir(parents=True, exist_ok=True)
FORM = ROOT / "annotation" / "pair_check"; FORM.mkdir(parents=True, exist_ok=True)

parts = []
for group, f in [("accepted", "accepted_50.csv"), ("rejected", "rejected_30.csv")]:
    parts.append(pd.read_csv(SRC / f, usecols=["sample_id", "memotion_id"]).assign(group=group))
d = pd.concat(parts, ignore_index=True)
assert len(d) == 80 and not d.duplicated(["sample_id", "memotion_id"]).any()
rng = np.random.default_rng(2051)
d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
d["pair_id"] = [f"P{i + 1:02d}" for i in range(len(d))]
d["left"] = np.where(rng.random(len(d)) < 0.5, "metmeme", "memotion")
met = pd.read_csv(PROC / "metmeme_samples.csv", keep_default_na=False).set_index("sample_id").image_path
mem = pd.read_csv(PROC / "samples.csv", keep_default_na=False).set_index("sample_id").image_path


def b64(rel):
    im = Image.open(DATA / str(rel).replace("\\", "/")).convert("RGB")
    im.thumbnail((900, 900))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


pairs = []
for r in d.itertuples():
    a, b = b64(met[r.sample_id]), b64(mem[r.memotion_id])
    pairs.append({"id": r.pair_id, "l": a if r.left == "metmeme" else b, "r": b if r.left == "metmeme" else a})
d[["pair_id", "group", "sample_id", "memotion_id", "left"]].to_csv(KEY / "key.csv", index=False)

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pair check</title>
<style>
 body{font:16px/1.45 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1b1b1b}
 main{max-width:1200px;margin:0 auto;padding:14px 18px}
 .rule{background:#fff;border:1px solid #d5d5d0;border-radius:6px;padding:8px 14px;margin:8px 0}
 .imgs{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}
 .imgs a{display:flex;align-items:center;justify-content:center;background:#fff;border:1px solid #d5d5d0;height:56vh}
 .imgs img{max-width:100%;max-height:100%}
 button{font:inherit;padding:9px 16px;margin:0 6px 6px 0;border:1px solid #777;border-radius:6px;background:#fff;cursor:pointer}
 button.on{background:#1f4e79;color:#fff;border-color:#1f4e79} button:disabled{opacity:.45;cursor:default}
 input{font:inherit;padding:8px;width:100%;max-width:600px;box-sizing:border-box}
 .nav{margin-top:10px}
</style></head><body><main>
<div><b id="pos"></b> &nbsp; answered: <span id="count"></span></div>
<div class="rule"><b>Are these two images the same meme?</b> <b>Same:</b> same picture and same words.
Ignore size, quality, cropping of the border, colour, and site names or watermarks.
<b>Different:</b> another picture, or the same template with different words. <b>Can't tell:</b> you cannot read or see enough.
Click an image to enlarge it.</div>
<div class="imgs"><a id="la" target="_blank"><img id="l" alt="left image"></a><a id="ra" target="_blank"><img id="r" alt="right image"></a></div>
<div id="btns"><button data-v="same">Same (1)</button><button data-v="different">Different (2)</button><button data-v="cant_tell">Can't tell (3)</button></div>
<label>Note (optional)<br><input id="note" autocomplete="off"></label>
<div class="nav"><button id="prev">Back</button><button id="next">Next</button><button id="miss">Next unanswered</button>
<button id="save">Save answers (CSV)</button> <span id="msg"></span></div>
</main><script>
const P=__PAIRS__, KEY="pair_check_v1"; let A={}, i=0;
try{A=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const $=x=>document.getElementById(x), done=()=>P.filter(p=>A[p.id]&&A[p.id].v).length;
function keep(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){$("msg").textContent="Progress cannot be stored here: do not close this tab before saving."}}
function show(){const p=P[i],a=A[p.id]||{};$("pos").textContent=p.id+" ("+(i+1)+" of "+P.length+")";
 $("l").src=p.l;$("r").src=p.r;$("note").value=a.n||"";$("count").textContent=done()+" of "+P.length;
 document.querySelectorAll("#btns button").forEach(b=>b.classList.toggle("on",b.dataset.v===a.v));
 $("prev").disabled=i===0;$("next").disabled=i===P.length-1;$("save").disabled=done()<P.length;
 $("miss").disabled=done()===P.length}
function pick(v){const id=P[i].id;A[id]=Object.assign({},A[id],{v:v});keep();show()}
function csv(){const q=s=>'"'+String(s||"").replace(/"/g,'""')+'"';
 return "pair_id,answer,note\n"+P.map(p=>[p.id,A[p.id].v,q(A[p.id].n)].join(",")).join("\n")+"\n"}
function big(src){const w=window.open("");if(w){w.document.title="Image";const im=w.document.createElement("img");im.src=src;w.document.body.appendChild(im)}}
$("la").onclick=e=>{e.preventDefault();big(P[i].l)};$("ra").onclick=e=>{e.preventDefault();big(P[i].r)};
document.querySelectorAll("#btns button").forEach(b=>b.onclick=()=>pick(b.dataset.v));
$("note").oninput=()=>{const id=P[i].id;A[id]=Object.assign({},A[id],{n:$("note").value});keep()};
$("prev").onclick=()=>{i--;show()};$("next").onclick=()=>{i++;show()};
$("miss").onclick=()=>{const k=P.findIndex(p=>!(A[p.id]&&A[p.id].v));if(k>=0){i=k;show()}};
$("save").onclick=()=>{const u=URL.createObjectURL(new Blob([csv()],{type:"text/csv"})),a=document.createElement("a");
 a.href=u;a.download="pair_check_answers.csv";a.click();setTimeout(()=>URL.revokeObjectURL(u),2000);$("msg").textContent="Saved to your Downloads folder."};
document.onkeydown=e=>{if(e.target.id==="note"||e.ctrlKey||e.metaKey||e.altKey)return;
 const v={"1":"same","2":"different","3":"cant_tell"}[e.key];if(v)pick(v);
 else if(e.key==="ArrowRight"&&i<P.length-1){i++;show()}else if(e.key==="ArrowLeft"&&i>0){i--;show()}};
show();
</script></body></html>"""
(FORM / "pair_check_form.html").write_text(HTML.replace("__PAIRS__", json.dumps(pairs)), encoding="utf-8")
print("pairs:", len(pairs), "| form MB:", round((FORM / "pair_check_form.html").stat().st_size / 1e6, 1))
