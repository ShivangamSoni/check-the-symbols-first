"""Exploratory recogniser check on MET-Meme (English): do the same affect recognisers track affect
labels on memes when the labels are themselves affect categories?  Compare with Memotion.

An exploratory analysis of recogniser coverage. Reuses the exact
predicate code (text recognisers + CLIP zero-shot prompts). Writes results/metmeme_check.json.
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, yaml
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score
from src.common import RAW, FEAT, CONFIG, RESULTS, write_json, load_samples

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
import importlib.util
spec = importlib.util.spec_from_file_location("pred", Path(__file__).parent / "03_extract_predicates.py")
pred = importlib.util.module_from_spec(spec); spec.loader.exec_module(pred)

met = RAW / "MET-Meme"
lab = pd.read_csv(met / "label_E.csv", encoding="gbk")
txt = pd.read_csv(met / "E_text.csv", encoding="gbk", keep_default_na=False)
df = lab.merge(txt, on="file_name")
df["text"] = df.text.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df["cat"] = df["sentiment category"].str.extract(r"\((\w+)\)")[0]
df["off"] = df["offensiveness detection"].str.extract(r"^(\d)")[0].astype(float)
df = df[df.cat.notna()].reset_index(drop=True)
texts = [pred.prep(t) if t else "." for t in df.text]
q = pd.DataFrame(index=df.index)
P, L = pred.run(pred.MODELS["irony"], texts); q["txt_irony"] = P[:, L.index("irony")]
P, L = pred.run(pred.MODELS["sent"], texts); q["txt_pos"] = P[:, L.index("positive")]; q["txt_neg"] = P[:, L.index("negative")]
P, L = pred.run(pred.MODELS["emo"], texts)
for e in ["joy", "anger", "disgust", "sadness", "fear", "surprise"]:
    q[f"txt_{e}"] = P[:, L.index(e)]

# CLIP zero-shot valence with the same prompts
from transformers import CLIPModel, CLIPProcessor
mid = "openai/clip-vit-large-patch14"
model = CLIPModel.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval(); proc = CLIPProcessor.from_pretrained(mid)
Pr = yaml.safe_load(open(CONFIG / "prompts.yaml"))


def feats(o):
    return o if torch.is_tensor(o) else o.pooler_output


@torch.inference_mode()
def cemb(ps):
    t = proc.tokenizer(ps, padding=True, return_tensors="pt").to("cuda")
    e = feats(model.get_text_features(**t)).float(); e = e / e.norm(dim=-1, keepdim=True); m = e.mean(0)
    return m / m.norm()


W = torch.stack([cemb(Pr["valence"][c]) for c in ["positive", "negative", "neutral"]])
V = []
with torch.inference_mode():
    for i in range(0, len(df), 32):
        ims = []
        for f in df.file_name[i:i + 32]:
            try:
                with Image.open(met / "Eimages" / f) as im:
                    im.seek(0); ims.append(im.convert("RGB"))
            except Exception:
                ims.append(Image.new("RGB", (224, 224)))
        x = proc.image_processor(images=ims, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        z = feats(model.get_image_features(pixel_values=x)).float(); z = z / z.norm(dim=-1, keepdim=True)
        V.append(torch.softmax(100.0 * z @ W.T, -1).cpu().numpy())
V = np.concatenate(V); q["img_pos"] = V[:, 0]; q["img_neg"] = V[:, 1]
del model; torch.cuda.empty_cache()
save = q.copy(); save.insert(0, "file_name", df.file_name.values); save.insert(1, "category", df.cat.values)
save.insert(2, "offensiveness", df.off.values); save.to_csv(FEAT / "metmeme_predicates.csv", index=False)


def auc(y, s):
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


POS = {"happiness", "love"}; NEG = {"anger", "sorrow", "fear", "hate"}
out = {"n": int(len(df)), "category_counts": df.cat.value_counts().to_dict(), "met": {}, "memotion": {}}
c = df.cat
out["met"] = {
    "txt_joy->happiness": auc(c == "happiness", q.txt_joy),
    "txt_anger->anger": auc(c == "anger", q.txt_anger),
    "txt_sadness->sorrow": auc(c == "sorrow", q.txt_sadness),
    "txt_fear->fear": auc(c == "fear", q.txt_fear),
    "txt_disgust->hate": auc(c == "hate", q.txt_disgust),
    "txt_surprise->surprise": auc(c == "surprise", q.txt_surprise),
    "txt_pos->positive(happiness|love)": auc(c.isin(POS), q.txt_pos),
    "txt_neg->negative(anger|sorrow|fear|hate)": auc(c.isin(NEG), q.txt_neg),
    "img_pos->positive": auc(c.isin(POS), q.img_pos),
    "img_neg->negative": auc(c.isin(NEG), q.img_neg),
    "txt_neg->offensive(>=1)": auc(df.off >= 1, q.txt_neg),
    "txt_anger->offensive(>=1)": auc(df.off >= 1, q.txt_anger),
}
# Memotion, same recognisers, its own labels (train split)
S = load_samples(); Q = pd.read_csv(FEAT / "predicates.csv")
m = (S.split == "train").values; s, Qm = S[m], Q[m]
out["memotion"] = {
    "txt_pos->positive sentiment": auc(s.s == 2, Qm.txt_pos), "txt_neg->negative sentiment": auc(s.s == 0, Qm.txt_neg),
    "img_pos->positive sentiment": auc(s.s == 2, Qm.img_pos), "img_neg->negative sentiment": auc(s.s == 0, Qm.img_neg),
    "txt_irony->sarcasm": auc(s.y_sar == 1, Qm.txt_irony), "txt_neg->offensive": auc(s.y_off == 1, Qm.txt_neg),
    "txt_anger->offensive": auc(s.y_off == 1, Qm.txt_anger), "txt_joy->humour": auc(s.y_hum == 1, Qm.txt_joy),
    "txt_pos->motivational": auc(s.y_mot == 1, Qm.txt_pos), "mis->sarcasm": auc(s.y_sar == 1, Qm.mis),
}
# bootstrap CIs for the MET-Meme AUCs
rng = np.random.default_rng(0)
cis = {}
pairs = {"txt_joy->happiness": (c == "happiness", q.txt_joy), "txt_anger->anger": (c == "anger", q.txt_anger),
         "txt_sadness->sorrow": (c == "sorrow", q.txt_sadness), "txt_pos->positive(happiness|love)": (c.isin(POS), q.txt_pos),
         "txt_neg->negative(anger|sorrow|fear|hate)": (c.isin(NEG), q.txt_neg), "img_pos->positive": (c.isin(POS), q.img_pos),
         "img_neg->negative": (c.isin(NEG), q.img_neg)}
for k, (y, sc) in pairs.items():
    y = np.asarray(y).astype(int); sc = np.asarray(sc); bs = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y)); bs.append(roc_auc_score(y[i], sc[i]))
    cis[k] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out["met_ci"] = cis
write_json(out, RESULTS / "metmeme_check.json")
import json; print(json.dumps(out, indent=1))
