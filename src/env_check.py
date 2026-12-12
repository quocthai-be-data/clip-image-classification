"""Environment smoke test: load CLIP ViT-B/32, zero-shot 1 demo image, check 5 sample images, dump environment.json.

Usage:  .venv/Scripts/python.exe src/env_check.py [--device cpu|cuda]
Writes: environment.json, logs/env_check_<device>.log
Everything is fp32 and deterministic, so the printed labels/probs should match exactly across machines
(CPU: bit-for-bit expected on same torch build; cuda: expect last-digit drift, labels identical).
"""
import argparse, hashlib, json, platform, sys
from importlib import metadata
from pathlib import Path

import clip, sklearn, torch, torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ["airplane", "motorbike", "butterfly", "pizza", "sunflower", "dog", "cat", "car", "ship", "tree"]
SAMPLES = ["airplanes", "Motorbikes", "butterfly", "pizza", "sunflower"]  # samples/<name>.jpg

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
dev = ap.parse_args().device
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # TF32 conv shifted probs at 1e-3
out = []


def log(s=""):
    print(s); out.append(s)


# --- environment.json ---
env = dict(
    python=platform.python_version(), platform=platform.platform(),
    device="cuda" if torch.cuda.is_available() else "cpu",
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
    torch=torch.__version__, torchvision=torchvision.__version__, scikit_learn=sklearn.__version__,
    clip_commit=json.loads(Path(metadata.distribution("clip").locate_file("clip-1.0.dist-info/direct_url.json")
                                ).read_text())["vcs_info"]["commit_id"],
)
(ROOT / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
log(json.dumps(env, indent=2))

# --- load model ---
model, preprocess = clip.load("ViT-B/32", device=dev)
model = model.float().eval()  # clip.load keeps fp16 on cuda; force fp32 for reproducibility
ckpt = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
log(f"\n[OK] loaded ViT-B/32 on {dev} | ckpt sha256={hashlib.sha256(ckpt.read_bytes()).hexdigest()}")
log(f"     params={sum(p.numel() for p in model.parameters()):,} | input_resolution={model.visual.input_resolution}")

with torch.no_grad():
    text = model.encode_text(clip.tokenize([f"a photo of a {c}" for c in CANDIDATES]).to(dev))
    text = text / text.norm(dim=-1, keepdim=True)


@torch.no_grad()
def predict(path):
    img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(dev)
    f = model.encode_image(img); f = f / f.norm(dim=-1, keepdim=True)
    p = (100.0 * f @ text.T).softmax(-1)[0]
    return p, f


# --- demo on 1 image ---
p, _ = predict(ROOT / "samples" / f"{SAMPLES[0]}.jpg")
log(f"\n[DEMO] samples/{SAMPLES[0]}.jpg  candidates={CANDIDATES}")
for c, v in sorted(zip(CANDIDATES, p.tolist()), key=lambda t: -t[1])[:3]:
    log(f"       {c:<10} {v:.4f}")

# --- 5-image reproducibility check ---
log("\n[CHECK] 5 sample images (name | sha256[:12] | top1 | prob | feat_l1)")
for n in SAMPLES:
    path = ROOT / "samples" / f"{n}.jpg"
    p, f = predict(path)
    i = int(p.argmax())
    log(f"  {n:<11}| {hashlib.sha256(path.read_bytes()).hexdigest()[:12]} | {CANDIDATES[i]:<10} | {p[i]:.4f} | {f.abs().sum():.3f}")

(ROOT / "logs").mkdir(exist_ok=True)
(ROOT / "logs" / f"env_check_{dev}.log").write_text("\n".join(out) + "\n", encoding="utf-8")
