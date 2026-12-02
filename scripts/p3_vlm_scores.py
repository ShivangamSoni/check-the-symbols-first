"""Qwen2.5-VL as one more zero-shot recogniser, scored like the others.

For each meme and each of the four fixed questions in config/vlm_prompts.yaml, the user turn ends at "Answer:"
and the score is the next-token probability of each option's first token (summed over spelling variants),
renormalised over the options. No generation, no tuning, not used for training or rules.

Runs (in order): m1test (Memotion 1 test, 1,878), met (MET-Meme English, 3,994), m2 (2,000 random Memotion 2,
seed 2029, optional). Resumable: a shard of 200 memes is written to results/vlm/shards/ as soon as it is done,
and finished ids are skipped on restart. The merged file is rewritten after each shard.

Usage: python scripts/p3_vlm_scores.py --run m1test [--limit 20 --tag smoke] [--model ...]
"""
import sys, time, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, yaml
from PIL import Image, ImageFile
from src.common import RAW, FEAT, CONFIG, RESULTS, ROOT, load_samples

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=["m1test", "met", "m2"])
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--tag", default="")
ap.add_argument("--model", default=None)
ap.add_argument("--shard", type=int, default=200)
args = ap.parse_args()
CFG = yaml.safe_load(open(CONFIG / "vlm_prompts.yaml", encoding="utf-8"))
mid = args.model or CFG["model"]
run = next(r for r in CFG["runs"] if r["name"] == args.run)
OUTD = RESULTS / "vlm"; SH = OUTD / "shards"; SH.mkdir(parents=True, exist_ok=True)
stem = f"{args.tag}_{args.run}" if args.tag else args.run
out_f = OUTD / (f"{stem}.csv" if args.tag else Path(run["out"]).name)

# ---------- items: (id, image path) ----------
if args.run == "m1test":
    S = load_samples(); S = S[(S.dataset == "m1") & (S.split == "test")]
    items = [(r.sample_id, RAW / r.image_path) for r in S.itertuples()]; key = "sample_id"
elif args.run == "m2":
    S = load_samples(); S = S[S.dataset == "m2"].sample(n=run["n"], random_state=run["seed"])
    items = [(r.sample_id, RAW / r.image_path) for r in S.itertuples()]; key = "sample_id"
else:
    M = pd.read_csv(FEAT / "metmeme_predicates.csv")
    items = [(f, RAW / "MET-Meme" / "Eimages" / f) for f in M.file_name]; key = "file_name"
if args.limit:
    items = items[:args.limit]
done = set()
for f in sorted(SH.glob(f"{stem}_*.csv")):
    done |= set(pd.read_csv(f)[key].astype(str))
todo = [(i, p) for i, p in items if str(i) not in done]
print(f"{args.run}: {len(items)} items, {len(done)} done, {len(todo)} to do; model {mid}", flush=True)

# ---------- model ----------
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
proc = AutoProcessor.from_pretrained(mid, max_pixels=CFG["max_pixels"], min_pixels=CFG["min_pixels"])
proc.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(
    mid, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                bnb_4bit_compute_dtype=torch.float16),
    dtype=torch.float16, device_map="cuda:0").eval()
tok = proc.tokenizer


def first_ids(word):
    ids = set()
    for v in {word, word.capitalize(), " " + word, " " + word.capitalize()}:
        ids.add(tok.encode(v, add_special_tokens=False)[0])
    return sorted(ids)


Qs = CFG["questions"]; QN = list(Qs)
OPT = {q: {o: first_ids(o) for o in Qs[q]["options"]} for q in QN}
for q in QN:                                                      # options must start with different tokens
    sets = [set(v) for v in OPT[q].values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1:]), (q, OPT[q])
print("option first tokens:", json.dumps({q: {o: [tok.decode([i]) for i in v] for o, v in OPT[q].items()} for q in QN}))
TEXTS = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Qs[q]["text"]}]}],
                                  add_generation_prompt=True, tokenize=False) for q in QN]
COLS = [c for q in QN for c in Qs[q]["scores"]]


def load(p):
    try:
        with Image.open(p) as im:
            im.seek(0); im = im.convert("RGB")
    except Exception as e:
        print("  image error", p, e, flush=True); return None
    w, h = im.size; s = min(1.0, (CFG["max_pixels"] / (w * h)) ** 0.5)
    return im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC) if s < 1 else im


@torch.inference_mode()
def score(im):
    x = proc(text=TEXTS, images=[im] * len(TEXTS), padding=True, return_tensors="pt").to("cuda:0")
    lp = torch.softmax(model(**x).logits[:, -1].float(), -1).cpu().numpy()
    row = {}
    for k, q in enumerate(QN):
        mass = {o: float(lp[k, ids].sum()) for o, ids in OPT[q].items()}
        tot = sum(mass.values())
        for col, o in Qs[q]["scores"].items():
            row[col] = mass[o] / tot if tot > 0 else np.nan
        row[f"mass_{q}"] = tot                                    # how much probability the options got
    return row


def merge():
    fs = sorted(SH.glob(f"{stem}_*.csv"))
    if fs:
        pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(key, keep="last").to_csv(out_f, index=False)


buf, t0, k0 = [], time.time(), len(list(SH.glob(f"{stem}_*.csv")))
torch.cuda.reset_peak_memory_stats()
for n, (i, p) in enumerate(todo, 1):
    im = load(p)
    r = score(im) if im is not None else {**{c: np.nan for c in COLS}, **{f"mass_{q}": np.nan for q in QN}}
    buf.append({key: i, **r})
    if n % args.shard == 0 or n == len(todo):
        pd.DataFrame(buf).to_csv(SH / f"{stem}_{k0:03d}.csv", index=False); k0 += 1; buf = []; merge()
        el = time.time() - t0
        print(f"[{n}/{len(todo)}] {el / n:.2f} s/meme, ~{el / n * (len(todo) - n) / 60:.0f} min left, "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
meta = OUTD / f"{stem}_meta.json"
prev = json.loads(meta.read_text()) if meta.exists() else {"seconds": 0.0}
json.dump({"model": mid, "quantisation": "4-bit NF4, fp16 compute", "max_pixels": CFG["max_pixels"],
           "n_items": len(items), "seconds": prev["seconds"] + time.time() - t0,
           "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}, open(meta, "w"), indent=1)
print("done ->", out_f)
