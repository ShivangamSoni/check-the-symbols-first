"""Text affect predicates from pretrained classifiers trained on other corpora, then assemble q(x).

txt_irony            cardiffnlp/twitter-roberta-base-irony
txt_pos, txt_neg     cardiffnlp/twitter-roberta-base-sentiment-latest
txt_{joy,anger,disgust,sadness,fear,surprise}  j-hartmann/emotion-english-distilroberta-base (neutral dropped)
Derived: mis = img_pos*txt_neg + img_neg*txt_pos ; img_neutral = 1 - img_pos - img_neg
Empty captions get all-zero text predicates.
"""
import sys, re, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.common import FEAT, load_samples, write_json, ALL_PREDS

MODELS = {
    "irony": "cardiffnlp/twitter-roberta-base-irony",
    "sent": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "emo": "j-hartmann/emotion-english-distilroberta-base",
}


def prep(t):  # TweetEval preprocessing
    t = re.sub(r"@\w+", "@user", t)
    return re.sub(r"http\S+|www\.\S+", "http", t)


@torch.inference_mode()
def run(mid, texts, bs=64):
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForSequenceClassification.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        out.append(torch.softmax(m(**b).logits.float(), -1).cpu().numpy())
    labels = [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
    del m; torch.cuda.empty_cache()
    return np.concatenate(out), labels


def main():
    t0 = time.time()
    df = load_samples()
    texts = [prep(c) if c else "." for c in df.caption.tolist()]
    empty = df.caption_empty.values == 1
    q = pd.DataFrame({"sample_id": df.sample_id})
    info = {}
    P, L = run(MODELS["irony"], texts); info["irony"] = L
    q["txt_irony"] = P[:, L.index("irony")]
    P, L = run(MODELS["sent"], texts); info["sent"] = L
    q["txt_pos"] = P[:, L.index("positive")]; q["txt_neg"] = P[:, L.index("negative")]
    P, L = run(MODELS["emo"], texts); info["emo"] = L
    for e in ["joy", "anger", "disgust", "sadness", "fear", "surprise"]:
        q[f"txt_{e}"] = P[:, L.index(e)]
    tcols = [c for c in q.columns if c.startswith("txt_")]
    q.loc[empty, tcols] = 0.0

    c = pd.read_csv(FEAT / "clip_predicates.csv")
    assert (c.sample_id.values == q.sample_id.values).all()
    for k in ["img_pos", "img_neg", "img_texty"]:
        q[k] = c[k].values
    q["mis"] = q.img_pos * q.txt_neg + q.img_neg * q.txt_pos
    q["img_neutral"] = (1 - q.img_pos - q.img_neg).clip(0, 1)
    q = q[["sample_id"] + ALL_PREDS]
    assert q[ALL_PREDS].min().min() >= 0 and q[ALL_PREDS].max().max() <= 1 + 1e-5
    q.to_csv(FEAT / "predicates.csv", index=False)
    write_json({"models": MODELS, "label_orders": info, "max_length": 128, "dtype": "fp16",
                "empty_captions_zeroed": int(empty.sum()), "minutes": round((time.time() - t0) / 60, 2)},
               FEAT / "manifest_predicates.json")
    print(q[ALL_PREDS].describe().T.round(3))


if __name__ == "__main__":
    main()
