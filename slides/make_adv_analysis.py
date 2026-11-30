"""Phân tích bổ sung cho phần nâng cao từ checkpoint có sẵn (không train lại).

Chạy: py slides/make_adv_analysis.py  → slides/assets/adv_analysis.json
Tất cả đánh giá trên tập test (100 ảnh) sau khi mô hình đã được chọn bằng validation.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Project"
RUNS = PROJECT / "runs"
DATA = PROJECT / "DeepLearningAndApplications" / "extracted" / "Kvasir-SEG"
OUT = ROOT / "slides" / "assets"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 256

ns = dict(torch=torch, nn=nn, F=F)
for nb, starts in [("BTL_Nhom4_Detai5_Unet_YKhoa.ipynb", ["class DoubleConv", "class UNet"]),
                   ("BTL_Nhom4_Detai5_NangCao.ipynb", ["from torchvision.models import resnet34", "class AttentionGate"])]:
    for c in json.load(open(ROOT / nb, encoding="utf-8"))["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and any(src.lstrip().startswith(k) for k in starts):
            exec(src, ns)


def load(run):
    cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("arch", "unet")
    m = (ns["UNet"](base=cfg["base"], up_mode=cfg["up_mode"], skip_mode=cfg["skip_mode"]) if arch == "unet" else
         ns["ResNet34UNet"](pretrained=False, up_mode=cfg["up_mode"]) if arch == "resnet34_unet" else
         ns["AttentionUNet"](base=cfg["base"], up_mode=cfg["up_mode"]))
    m.load_state_dict(torch.load(RUNS / run / "best_model.pt", map_location=DEVICE, weights_only=True))
    return m.to(DEVICE).eval()


test = pd.read_csv(PROJECT / "splits" / "test.csv")
imgs, msks = [], []
for i in test.id:
    imgs.append(TF.to_tensor(Image.open(DATA / "images" / f"{i}.jpg").convert("RGB").resize((S, S), Image.BILINEAR)))
    msks.append(torch.from_numpy(np.asarray(Image.open(DATA / "masks" / f"{i}.jpg").convert("L").resize((S, S), Image.NEAREST)) > 127))
X = torch.stack(imgs)
Y = torch.stack(msks).float()[:, None]
size_bin = pd.qcut(test.fg_ratio, 3, labels=["small", "medium", "large"]).to_numpy()
sessile = test.is_sessile.to_numpy().astype(bool)

RUNS_A = {"unet": "up_bilinear_bce_full", "resnet_pre": "adv_resnet34_pretrained_bce_full",
          "resnet_scratch": "adv_resnet34_scratch_bce_full", "attention": "adv_attention_unet_bce_full"}


@torch.no_grad()
def probs(model, tta=False, bs=16):
    out = []
    for k in range(0, len(X), bs):
        x = X[k:k + bs].to(DEVICE)
        p = torch.sigmoid(model(x))
        if tta:
            p = (p + torch.flip(torch.sigmoid(model(torch.flip(x, [-1]))), [-1])
                 + torch.flip(torch.sigmoid(model(torch.flip(x, [-2]))), [-2])) / 3
        out.append(p.float().cpu())
    return torch.cat(out)


def per_image(p):
    pr = (p >= 0.5).float()
    inter = (pr * Y).sum((1, 2, 3))
    den = pr.sum((1, 2, 3)) + Y.sum((1, 2, 3))
    dice = ((2 * inter + 1e-8) / (den + 1e-8)).numpy()
    return dice, pr.sum((1, 2, 3)).numpy()


res = {"size_bins_fg_pct": [round(float(x) * 100, 1) for x in np.quantile(test.fg_ratio, [0, 1/3, 2/3, 1])],
       "n_sessile": int(sessile.sum()), "models": {}}
for key, run in RUNS_A.items():
    m = load(run)
    d, area = per_image(probs(m))
    d_tta, _ = per_image(probs(m, tta=True))
    h = pd.read_csv(RUNS / run / "history.csv")
    reach = h.epoch[h.val_dice >= 0.80]
    res["models"][key] = {
        "dice_mean": round(float(d.mean()), 4),
        "dice_median": round(float(np.median(d)), 4),
        "dice_by_size": {b: round(float(d[size_bin == b].mean()), 4) for b in ("small", "medium", "large")},
        "dice_sessile": round(float(d[sessile].mean()), 4),
        "dice_non_sessile": round(float(d[~sessile].mean()), 4),
        "missed_dice_lt_0_1": int((d < 0.1).sum()),
        "empty_predictions": int((area == 0).sum()),
        "good_dice_ge_0_9": int((d >= 0.9).sum()),
        "tta_dice_mean": round(float(d_tta.mean()), 4),
        "first_epoch_val_dice_ge_0_80": int(reach.iloc[0]) if len(reach) else None,
        "val_dice_epoch5": round(float(h.val_dice.iloc[4]), 4),
        "last5_std": round(float(h.val_dice.tail(5).std()), 4),
    }
    del m
    torch.cuda.empty_cache()

(OUT / "adv_analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=2, ensure_ascii=False))
