"""Extract the unchanged predicates (and, for MET-Meme and MMSD2.0, the embeddings) for an extension dataset.

Same models, prompts, scale, preprocessing and dtype as 02_extract_embeddings.py and 03_extract_predicates.py
(the text recognisers are imported from 03; the CLIP code is the same as in 02). Resumable via image shards.
Writes data/features/ext/<ds>_predicates.csv, <ds>_z_img.npy, <ds>_z_txt.npy, <ds>_manifest.json.
Usage: python scripts/ext02_extract.py metmeme hateful mmsd
"""
import sys, time, importlib.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, yaml
from PIL import Image, ImageFile
from src.common import RAW, CONFIG, ALL_PREDS, write_json
from src.extdata import load, EXT

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
spec = importlib.util.spec_from_file_location("p03", Path(__file__).parent / "03_extract_predicates.py")
p03 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p03)
CLIP_ID = "openai/clip-vit-large-patch14"
SHARD = 500
EMB = {"metmeme", "mmsd"}


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, proc):
        self.paths, self.proc = paths, proc
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        try:
            with Image.open(RAW / self.paths[i]) as im:
                im.seek(0)
                im = im.convert("RGB")
            ok = 1
        except Exception:
            im = Image.new("RGB", (224, 224)); ok = 0
        return self.proc(images=im, return_tensors="pt")["pixel_values"][0], ok


def feats(out):
    return out if torch.is_tensor(out) else (out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out[0])


def clip_part(ds, df):
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda"
    model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    P = yaml.safe_load(open(CONFIG / "prompts.yaml"))

    @torch.inference_mode()
    def class_emb(prompts):
        t = proc.tokenizer(prompts, padding=True, return_tensors="pt").to(dev)
        e = feats(model.get_text_features(**t)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        m = e.mean(0)
        return m / m.norm()
    val_W = torch.stack([class_emb(P["valence"][c]) for c in ["positive", "negative", "neutral"]])
    tex_W = torch.stack([class_emb(P["texty"][c]) for c in ["text", "picture"]])
    scale = float(P["logit_scale"])
    sdir = EXT / f"{ds}_clip_shards"; sdir.mkdir(exist_ok=True)
    paths = df.image_path.tolist()
    n_sh = (len(paths) + SHARD - 1) // SHARD
    t0 = time.time()
    for s in range(n_sh):
        f = sdir / f"shard_{s:03d}.npz"
        if f.exists():
            continue
        dl = torch.utils.data.DataLoader(DS(paths[s * SHARD:(s + 1) * SHARD], proc.image_processor), batch_size=32, num_workers=0)
        Z, OK = [], []
        with torch.inference_mode():
            for x, ok in dl:
                e = feats(model.get_image_features(pixel_values=x.to(dev, torch.float16))).float()
                Z.append((e / e.norm(dim=-1, keepdim=True)).cpu()); OK.append(ok)
        Z = torch.cat(Z); OK = torch.cat(OK)
        v = torch.softmax(scale * Z.to(dev) @ val_W.T, -1).cpu()
        tx = torch.softmax(scale * Z.to(dev) @ tex_W.T, -1).cpu()
        np.savez(f, z=Z.numpy().astype(np.float32), ok=OK.numpy(), val=v.numpy(), texty=tx[:, 0].numpy())
        print(f"{ds} shard {s + 1}/{n_sh}  {(time.time() - t0) / 60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()
    sh = [np.load(sdir / f"shard_{s:03d}.npz") for s in range(n_sh)]
    return (np.concatenate([x["z"] for x in sh]), np.concatenate([x["ok"] for x in sh]),
            np.concatenate([x["val"] for x in sh]), np.concatenate([x["texty"] for x in sh]))


def main(ds):
    t0 = time.time()
    df = load(ds)
    zI, ok, val, texty = clip_part(ds, df)
    assert len(zI) == len(df)
    texts = [p03.prep(c) if c else "." for c in df.caption.tolist()]
    empty = df.caption_empty.values == 1
    q = pd.DataFrame({"sample_id": df.sample_id})
    P, L = p03.run(p03.MODELS["irony"], texts); q["txt_irony"] = P[:, L.index("irony")]
    P, L = p03.run(p03.MODELS["sent"], texts); q["txt_pos"] = P[:, L.index("positive")]; q["txt_neg"] = P[:, L.index("negative")]
    P, L = p03.run(p03.MODELS["emo"], texts)
    for e in ["joy", "anger", "disgust", "sadness", "fear", "surprise"]:
        q[f"txt_{e}"] = P[:, L.index(e)]
    tcols = [c for c in q.columns if c.startswith("txt_")]
    q.loc[empty, tcols] = 0.0
    q["img_pos"], q["img_neg"], q["img_texty"] = val[:, 0], val[:, 1], texty
    q["mis"] = q.img_pos * q.txt_neg + q.img_neg * q.txt_pos
    q["img_neutral"] = (1 - q.img_pos - q.img_neg).clip(0, 1)
    q["img_ok"] = ok
    q[["sample_id"] + ALL_PREDS + ["img_ok"]].to_csv(EXT / f"{ds}_predicates.csv", index=False)
    man = {"n": len(df), "failed_images": int((ok == 0).sum()), "empty_captions": int(empty.sum())}
    if ds in EMB:
        np.save(EXT / f"{ds}_z_img.npy", zI.astype(np.float32))
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda"); st.max_seq_length = 128
        zT = st.encode(df.caption.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        zT[empty] = 0.0
        np.save(EXT / f"{ds}_z_txt.npy", zT.astype(np.float32))
        del st; torch.cuda.empty_cache()
    man["minutes"] = round((time.time() - t0) / 60, 2)
    write_json(man, EXT / f"{ds}_manifest.json")
    print(ds, man, flush=True)


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        main(ds)
