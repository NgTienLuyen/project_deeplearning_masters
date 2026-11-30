"""Sinh các hình gọn (không tiêu đề) dùng cho slide.  Chạy: py slides/make_slide_assets.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Project"
RUNS = PROJECT / "runs"
DATA = PROJECT / "DeepLearningAndApplications" / "extracted" / "Kvasir-SEG"
OUT = ROOT / "slides" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 256


def cell_sources(nb_path, starts):
    nb = json.load(open(nb_path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and any("".join(c["source"]).lstrip().startswith(k) for k in starts)]


ns = dict(torch=torch, nn=nn, F=F)
for src in cell_sources(ROOT / "BTL_Nhom4_Detai5_Unet_YKhoa.ipynb", ["class DoubleConv", "class UNet"]):
    exec(src, ns)
for src in cell_sources(ROOT / "BTL_Nhom4_Detai5_NangCao.ipynb",
                        ["from torchvision.models import resnet34", "class AttentionGate"]):
    exec(src, ns)


def load(run):
    cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("arch", "unet")
    if arch == "unet":
        m = ns["UNet"](base=cfg["base"], up_mode=cfg["up_mode"], skip_mode=cfg["skip_mode"])
    elif arch == "resnet34_unet":
        m = ns["ResNet34UNet"](pretrained=False, up_mode=cfg["up_mode"])
    else:
        m = ns["AttentionUNet"](base=cfg["base"], up_mode=cfg["up_mode"])
    m.load_state_dict(torch.load(RUNS / run / "best_model.pt", map_location=DEVICE, weights_only=True))
    return m.to(DEVICE).eval()


def sample(i):
    img = Image.open(DATA / "images" / f"{i}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)
    msk = Image.open(DATA / "masks" / f"{i}.jpg").convert("L").resize((S, S), Image.NEAREST)
    return img, (np.asarray(msk) > 127)


@torch.no_grad()
def predict(model, img):
    x = TF.to_tensor(img)[None].to(DEVICE)
    return torch.sigmoid(model(x))[0, 0].cpu().numpy()


def outline(img, mask, color=(255, 230, 0), width=3):
    """Vẽ đường biên mask lên ảnh."""
    m = Image.fromarray((mask * 255).astype(np.uint8))
    edge = np.asarray(m.filter(ImageFilter.MaxFilter(width))) != np.asarray(m.filter(ImageFilter.MinFilter(width)))
    a = np.asarray(img).copy()
    a[edge] = color
    return Image.fromarray(a)


def grid(tiles, cols, gap=6, bg=(255, 255, 255)):
    rows = (len(tiles) + cols - 1) // cols
    W = cols * S + (cols - 1) * gap
    H = rows * S + (rows - 1) * gap
    canvas = Image.new("RGB", (W, H), bg)
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % cols) * (S + gap), (k // cols) * (S + gap)))
    return canvas


def mask_tile(m):
    return Image.fromarray((m * 255).astype(np.uint8)).convert("RGB")


test = pd.read_csv(PROJECT / "splits" / "test.csv")
order = np.argsort(test.fg_ratio.to_numpy())
ids_by_rank = lambda k: test.id.iloc[order[k]]

# 1) Ba ví dụ dữ liệu: polyp nhỏ / vừa / lớn, viền vàng là mask thật.
train = pd.read_csv(PROJECT / "splits" / "train.csv")
tr_order = np.argsort(train.fg_ratio.to_numpy())
ex = [train.id.iloc[tr_order[k]] for k in (40, 420, 760)]
tiles = [outline(*sample(i)) for i in ex]
grid(tiles, 1, gap=10).save(OUT / "samples.png")
print("samples fg:", [round(float(train.set_index("id").fg_ratio[i]) * 100, 1) for i in ex])

# 2) So sánh trực quan: 5 ảnh test x (ảnh, GT, ResNet34-ImageNet, Attention, U-Net mốc, Tversky).
RUNS_Q = ["adv_resnet34_pretrained_bce_full", "adv_attention_unet_bce_full", "up_bilinear_bce_full", "loss_tversky_full"]
models = {r: load(r) for r in RUNS_Q}
pos = np.linspace(0, len(order) - 1, 10).round().astype(int)
rows = [pos[k] for k in (0, 3, 6, 8, 9)]
tiles = []
for k in rows:
    img, gt = sample(ids_by_rank(k))
    tiles += [img, mask_tile(gt)] + [mask_tile(predict(models[r], img) >= 0.5) for r in RUNS_Q]
grid(tiles, 6).save(OUT / "qualitative.png")
print("qual fg:", [round(float(test.fg_ratio.iloc[order[k]]) * 100, 1) for k in rows])

# 3) Bản đồ lỗi 2 ca: polyp nhỏ (FP) và polyp lớn dẹt (FN).
best = models["up_bilinear_bce_full"]
tiles = []
for k in (5, 95):
    img, gt = sample(ids_by_rank(k))
    pred = predict(best, img) >= 0.5
    rgb = np.zeros((S, S, 3), np.uint8)
    rgb[pred & gt] = (60, 170, 80)
    rgb[pred & ~gt] = (220, 50, 50)
    rgb[~pred & gt] = (50, 90, 230)
    tiles += [img, mask_tile(gt), Image.fromarray(rgb)]
grid(tiles, 3).save(OUT / "error_map.png")
print("err fg:", [round(float(test.fg_ratio.iloc[order[k]]) * 100, 1) for k in (5, 95)])

# 4) Checkerboard: ảnh lọc thông cao của logit (vùng 64x64) cho 3 cách tăng mẫu.
val = pd.read_csv(PROJECT / "splits" / "val.csv")
vid = val.id.iloc[int(np.argsort(-val.fg_ratio.to_numpy())[30])]
img, _ = sample(vid)
tiles = []
for r in ["loss_bce_full", "up_bilinear_bce_full", "up_unpool_bce_full"]:
    with torch.no_grad():
        lg = load(r)(TF.to_tensor(img)[None].to(DEVICE))[0, 0].float().cpu().numpy()
    c = lg[96:160, 96:160]
    hp = c[1:-1, 1:-1] * 4 - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
    g = np.clip((hp / 1.5 + 1) / 2 * 255, 0, 255).astype(np.uint8)
    tiles.append(Image.fromarray(g).resize((S, S), Image.NEAREST).convert("RGB"))
grid(tiles, 3, gap=10).save(OUT / "checkerboard.png")
print("done")
