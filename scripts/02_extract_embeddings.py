"""Pretrained embeddings + CLIP zero-shot image predicates.

z_I : CLIP ViT-L/14 (openai) image embedding, L2-normalised (768-d)
z_T : all-MiniLM-L6-v2 caption embedding, L2-normalised (384-d), max 128 tokens
img_pos/img_neg/img_neutral : 3-way softmax over averaged prompt-set embeddings (config/prompts.yaml)
img_texty : 2-way softmax, "mostly text" vs "mostly a picture"
Resumable: image shards of 500 written to data/features/clip_shards/.
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, yaml
from PIL import Image, ImageFile
from src.common import RAW, FEAT, CONFIG, load_samples, write_json

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
CLIP_ID = "openai/clip-vit-large-patch14"
SHARD = 500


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


def main():
    from transformers import CLIPModel, CLIPProcessor
    df = load_samples()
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

    sdir = FEAT / "clip_shards"; sdir.mkdir(exist_ok=True)
    paths = df.image_path.tolist()
    n_sh = (len(paths) + SHARD - 1) // SHARD
    t0 = time.time()
    for s in range(n_sh):
        f = sdir / f"shard_{s:03d}.npz"
        if f.exists():
            continue
        sub = paths[s * SHARD:(s + 1) * SHARD]
        dl = torch.utils.data.DataLoader(DS(sub, proc.image_processor), batch_size=32, num_workers=4)
        Z, OK = [], []
        with torch.inference_mode():
            for x, ok in dl:
                e = feats(model.get_image_features(pixel_values=x.to(dev, torch.float16))).float()
                Z.append((e / e.norm(dim=-1, keepdim=True)).cpu()); OK.append(ok)
        Z = torch.cat(Z); OK = torch.cat(OK)
        v = torch.softmax(scale * Z.to(dev) @ val_W.T, -1).cpu()
        tx = torch.softmax(scale * Z.to(dev) @ tex_W.T, -1).cpu()
        np.savez(f, z=Z.numpy().astype(np.float32), ok=OK.numpy(), val=v.numpy(), texty=tx[:, 0].numpy())
        el = time.time() - t0
        print(f"shard {s+1}/{n_sh}  {el/60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()

    sh = [np.load(sdir / f"shard_{s:03d}.npz") for s in range(n_sh)]
    zI = np.concatenate([x["z"] for x in sh]); ok = np.concatenate([x["ok"] for x in sh])
    val = np.concatenate([x["val"] for x in sh]); texty = np.concatenate([x["texty"] for x in sh])
    assert len(zI) == len(df)
    np.save(FEAT / "z_img.npy", zI)
    pd.DataFrame({"sample_id": df.sample_id, "img_ok": ok, "img_pos": val[:, 0], "img_neg": val[:, 1],
                  "img_neutral": val[:, 2], "img_texty": texty}).to_csv(FEAT / "clip_predicates.csv", index=False)

    # ---- caption embeddings ----
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
    st.max_seq_length = 128
    caps = df.caption.tolist()
    zT = st.encode(caps, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    zT[df.caption_empty.values == 1] = 0.0
    np.save(FEAT / "z_txt.npy", zT.astype(np.float32))

    import transformers, sentence_transformers
    write_json({"z_img": {"model": CLIP_ID, "dtype": "fp16", "norm": "L2", "dim": int(zI.shape[1]),
                          "failed_images": int((ok == 0).sum())},
                "z_txt": {"model": "sentence-transformers/all-MiniLM-L6-v2", "max_seq_length": 128, "norm": "L2",
                          "dim": int(zT.shape[1]), "empty_captions_zeroed": int(df.caption_empty.sum())},
                "clip_zero_shot": {"prompts": P, "scale": scale},
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                             "sentence_transformers": sentence_transformers.__version__},
                "minutes": round((time.time() - t0) / 60, 2)}, FEAT / "manifest_embeddings.json")
    print("done", zI.shape, zT.shape, "failed images", int((ok == 0).sum()))


if __name__ == "__main__":
    main()
