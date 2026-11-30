"""Sinh hình và số liệu phụ cho báo cáo từ Project/ (không train lại).

Chạy từ thư mục gốc:  py report/make_figures.py
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Project"
RUNS = PROJECT / "runs"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256
DATA = PROJECT / "DeepLearningAndApplications" / "extracted" / "Kvasir-SEG"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- Lấy định nghĩa mô hình nguyên văn từ notebook ----
def cell_sources(nb_path, starts):
    nb = json.load(open(nb_path, encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and any(s.lstrip().startswith(k) for k in starts):
            out.append(s)
    return out

ns = dict(torch=torch, nn=nn, F=F)
for src in cell_sources(ROOT / "BTL_Nhom4_Detai5_Unet_YKhoa.ipynb",
                        ["class DoubleConv", "class UNet"]):
    exec(src, ns)
adv = cell_sources(ROOT / "BTL_Nhom4_Detai5_NangCao.ipynb",
                   ["from torchvision.models import resnet34", "class AttentionGate"])
for src in adv:
    exec(src, ns)
UNet, ResNet34UNet, AttentionUNet = ns["UNet"], ns["ResNet34UNet"], ns["AttentionUNet"]


def load(run):
    cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("arch", "unet")
    if arch == "unet":
        m = UNet(base=cfg["base"], up_mode=cfg["up_mode"], skip_mode=cfg["skip_mode"])
    elif arch == "resnet34_unet":
        m = ResNet34UNet(pretrained=False, up_mode=cfg["up_mode"])
    else:
        m = AttentionUNet(base=cfg["base"], up_mode=cfg["up_mode"])
    m.load_state_dict(torch.load(RUNS / run / "best_model.pt", map_location=DEVICE, weights_only=True))
    return m.to(DEVICE).eval()


def load_sample(i):
    img = Image.open(DATA / "images" / f"{i}.jpg").convert("RGB")
    msk = Image.open(DATA / "masks" / f"{i}.jpg").convert("L")
    img = TF.to_tensor(TF.resize(img, [IMG_SIZE] * 2, interpolation=InterpolationMode.BILINEAR))
    msk = (TF.pil_to_tensor(TF.resize(msk, [IMG_SIZE] * 2, interpolation=InterpolationMode.NEAREST)) > 127).float()
    return img, msk


splits = {n: pd.read_csv(PROJECT / "splits" / f"{n}.csv") for n in ("train", "val", "test")}
stats = {}

# ---- Hình 1: thống kê dữ liệu ----
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
allf = pd.concat(splits.values())
axes[0].hist(allf.fg_ratio * 100, bins=30, color="#4C72B0", edgecolor="white")
axes[0].axvline(allf.fg_ratio.mean() * 100, color="#C44E52", ls="--", lw=1)
axes[0].set_xlabel("Tỷ lệ pixel polyp (%)"); axes[0].set_ylabel("Số ảnh")
axes[0].set_title("(a) Phân bố diện tích polyp (1.000 ảnh)")
for name, color in zip(("train", "val", "test"), ("#4C72B0", "#55A868", "#C44E52")):
    v = np.sort(splits[name].fg_ratio.values * 100)
    axes[1].plot(v, np.linspace(0, 1, len(v)), label=f"{name} (n={len(v)})", color=color)
axes[1].set_xlabel("Tỷ lệ pixel polyp (%)"); axes[1].set_ylabel("Tỷ lệ tích lũy")
axes[1].set_title("(b) Phân bố tích lũy theo tập"); axes[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / "fig_data.png", dpi=200); plt.close()

# ---- Hình 2: đường cong học của 6 loss ----
LOSSES = ["bce", "weighted_bce", "dice", "bce_dice", "focal", "tversky"]
LABEL = {"bce": "BCE", "weighted_bce": "Weighted BCE", "dice": "Dice", "bce_dice": "BCE+Dice",
         "focal": "Focal", "tversky": "Tversky"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for l in LOSSES:
    h = pd.read_csv(RUNS / f"loss_{l}_full" / "history.csv")
    axes[0].plot(h.epoch, h.val_dice, label=LABEL[l], lw=1.2)
    axes[1].plot(h.epoch, h.val_recall - h.val_precision, lw=1.2)
axes[0].set_title("(a) Val Dice theo epoch"); axes[0].set_xlabel("Epoch"); axes[0].set_ylim(0.3, 0.9)
axes[1].axhline(0, color="gray", lw=0.6)
axes[1].set_title("(b) Recall − Precision trên val"); axes[1].set_xlabel("Epoch")
axes[0].legend(frameon=False, fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig(OUT / "fig_loss_curves.png", dpi=200); plt.close()

# ---- Hình 3: precision vs recall của 6 loss ----
lc = pd.read_csv(PROJECT / "loss_comparison.csv")
fig, ax = plt.subplots(figsize=(3.6, 3.0))
ax.scatter(lc.val_recall, lc.val_precision, s=40, color="#4C72B0")
for _, r in lc.iterrows():
    ax.annotate(f"{LABEL[r.loss_name]}\nDice {r.val_dice:.3f}", (r.val_recall, r.val_precision),
                textcoords="offset points", xytext=(5, -4), fontsize=7.5)
ax.set_xlabel("Val recall"); ax.set_ylabel("Val precision"); ax.set_xlim(0.76, 0.93)
ax.set_title("Đánh đổi precision–recall")
plt.tight_layout(); plt.savefig(OUT / "fig_loss_pr.png", dpi=200); plt.close()

# ---- Dự đoán trên val cho các phân tích ----
val_ids = splits["val"].id.tolist()
val_fg = splits["val"].set_index("id").fg_ratio
val_imgs = torch.stack([load_sample(i)[0] for i in val_ids])
val_msks = torch.stack([load_sample(i)[1] for i in val_ids])


@torch.no_grad()
def logits_of(model, imgs, bs=16):
    return torch.cat([model(imgs[i:i + bs].to(DEVICE)).float().cpu() for i in range(0, len(imgs), bs)])


def per_image_dice(logits, masks):
    p = (logits >= 0).float()
    inter = (p * masks).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + masks.sum((1, 2, 3))
    return ((2 * inter + 1e-8) / (den + 1e-8)).numpy()


# ---- Checkerboard: phổ tần của logit ----
UP_RUNS = {"Transposed conv": "loss_bce_full", "Bilinear + conv": "up_bilinear_bce_full",
           "Max-unpooling": "up_unpool_bce_full"}
up_logits = {k: logits_of(load(r), val_imgs) for k, r in UP_RUNS.items()}


def periodic_peak(logits):
    """Tỷ số năng lượng tại tần số chu kỳ 2 px (Nyquist) so với tần số lân cận."""
    x = logits[:, 0].numpy()
    x = x - x.mean(axis=(1, 2), keepdims=True)
    # Sai phân bậc hai loại bỏ thành phần trơn, giữ dao động chu kỳ ngắn.
    lap = x[:, 1:-1, 1:-1] * 4 - x[:, :-2, 1:-1] - x[:, 2:, 1:-1] - x[:, 1:-1, :-2] - x[:, 1:-1, 2:]
    P = (np.abs(np.fft.fft2(lap)) ** 2).mean(0)
    n = P.shape[0]; c = n // 2
    row = P[c, :].mean() + P[:, c].mean()            # dải Nyquist (chu kỳ 2 px)
    near = np.r_[P[c - 4:c - 1, :].mean(1), P[c + 2:c + 5, :].mean(1)].mean() + \
           np.r_[P[:, c - 4:c - 1].mean(0), P[:, c + 2:c + 5].mean(0)].mean()
    return float(row / near)


stats["checkerboard_peak_ratio"] = {k: round(periodic_peak(v), 3) for k, v in up_logits.items()}
# Ảnh val có polyp lớn để soi vùng phẳng của logit.
j = val_ids.index(val_ids[int(np.argsort(-val_fg.loc[val_ids].values)[30])])
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6))
img_np = val_imgs[j].permute(1, 2, 0).numpy()
axes[0, 0].imshow(img_np); axes[0, 0].add_patch(plt.Rectangle((96, 96), 64, 64, fill=False, ec="yellow", lw=1))
axes[1, 0].imshow(val_msks[j, 0], cmap="gray")
axes[0, 0].set_title("Ảnh (khung vàng = vùng phóng to)", fontsize=8)
axes[1, 0].set_title("Mask thật", fontsize=8)
for c, (k, lg) in enumerate(up_logits.items(), start=1):
    crop = lg[j, 0, 96:160, 96:160].numpy()  # phóng to 64x64 px
    hp = crop[1:-1, 1:-1] * 4 - crop[:-2, 1:-1] - crop[2:, 1:-1] - crop[1:-1, :-2] - crop[1:-1, 2:]
    axes[0, c].imshow(crop, cmap="RdBu_r", vmin=-8, vmax=8, interpolation="nearest")
    axes[1, c].imshow(hp, cmap="gray", vmin=-1.5, vmax=1.5, interpolation="nearest")
    axes[0, c].set_title(f"{k}\nlogit", fontsize=8)
    axes[1, c].set_title(f"lọc thông cao (tỷ số đỉnh {stats['checkerboard_peak_ratio'][k]:.1f})", fontsize=7.5)
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / "fig_checkerboard.png", dpi=220); plt.close()

# ---- Skip ablation: Dice theo kích thước polyp trên val ----
SKIP_RUNS = {"Full": "up_bilinear_bce_full", "Half": "skip_half_bilinear_bce_full",
             "None": "skip_none_bilinear_bce_full"}
bins = pd.qcut(val_fg.loc[val_ids].values, 3, labels=["Nhỏ", "Vừa", "Lớn"])
skip_rows = []
for k, r in SKIP_RUNS.items():
    d = per_image_dice(logits_of(load(r), val_imgs), val_msks)
    for b in ["Nhỏ", "Vừa", "Lớn"]:
        skip_rows.append({"skip": k, "bin": b, "dice": float(d[bins == b].mean())})
    skip_rows.append({"skip": k, "bin": "TB ảnh", "dice": float(d.mean())})
skip_df = pd.DataFrame(skip_rows).pivot(index="skip", columns="bin", values="dice")
skip_df = skip_df.loc[["Full", "Half", "None"], ["Nhỏ", "Vừa", "Lớn", "TB ảnh"]]
stats["skip_by_size"] = skip_df.round(4).to_dict()
stats["val_size_bins_fg_pct"] = [round(float(x) * 100, 2) for x in
                                  np.quantile(val_fg.loc[val_ids].values, [0, 1/3, 2/3, 1])]

fig, ax = plt.subplots(figsize=(3.6, 2.7))
w = 0.26
for i, k in enumerate(["Full", "Half", "None"]):
    ax.bar(np.arange(3) + (i - 1) * w, skip_df.loc[k, ["Nhỏ", "Vừa", "Lớn"]], w, label=k,
           color=["#4C72B0", "#DD8452", "#C44E52"][i])
ax.set_xticks(range(3)); ax.set_xticklabels(["Polyp nhỏ", "Polyp vừa", "Polyp lớn"])
ax.set_ylabel("Dice trung bình/ảnh (val)"); ax.set_ylim(0.5, 0.95)
ax.legend(frameon=False, title="Skip", fontsize=8, title_fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "fig_skip_size.png", dpi=200); plt.close()

# ---- Error map của mô hình chính thức trên test ----
test_ids = splits["test"].id.tolist()
test_fg = splits["test"].set_index("id").fg_ratio
order = np.argsort(test_fg.loc[test_ids].values)
show = [test_ids[order[k]] for k in (5, 35, 65, 95)]
best = load("up_bilinear_bce_full")
fig, axes = plt.subplots(len(show), 4, figsize=(6.4, 6.6))
for r, i in enumerate(show):
    img, msk = load_sample(i)
    with torch.no_grad():
        prob = torch.sigmoid(best(img[None].to(DEVICE)))[0, 0].cpu().numpy()
    pred, tgt = prob >= 0.5, msk[0].numpy() > 0.5
    rgb = np.zeros((*pred.shape, 3)); rgb[pred & tgt] = [0.2, 0.7, 0.3]
    rgb[pred & ~tgt] = [0.85, 0.2, 0.2]; rgb[~pred & tgt] = [0.2, 0.35, 0.9]
    axes[r, 0].imshow(img.permute(1, 2, 0)); axes[r, 1].imshow(tgt, cmap="gray")
    axes[r, 2].imshow(prob, cmap="viridis", vmin=0, vmax=1); axes[r, 3].imshow(rgb)
    axes[r, 0].set_ylabel(f"fg {100*test_fg[i]:.1f}%")
    for ax in axes[r]: ax.set_xticks([]); ax.set_yticks([])
for c, t in enumerate(["Ảnh", "Mask thật", "Xác suất", "TP / FP / FN"]):
    axes[0, c].set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "fig_error_map.png", dpi=200); plt.close()

# ---- Bản đồ attention ----
att = load("adv_attention_unet_bce_full")
fig, axes = plt.subplots(3, 4, figsize=(6.4, 4.9))
for r, i in enumerate([test_ids[order[k]] for k in (20, 60, 90)]):
    img, msk = load_sample(i)
    with torch.no_grad():
        prob = torch.sigmoid(att(img[None].to(DEVICE)))[0, 0].cpu().numpy()
    alpha = att.att1.last_alpha[0, 0].cpu().numpy()
    axes[r, 0].imshow(img.permute(1, 2, 0)); axes[r, 1].imshow(msk[0], cmap="gray")
    axes[r, 2].imshow(alpha, cmap="jet", vmin=0, vmax=1); axes[r, 3].imshow(prob >= 0.5, cmap="gray")
    for ax in axes[r]: ax.axis("off")
for c, t in enumerate(["Ảnh", "Mask thật", "Attention α (att1)", "Dự đoán"]):
    axes[0, c].set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "fig_attention.png", dpi=200); plt.close()

# ---- Đường cong học phần nâng cao ----
ADV = {"ResNet-34 (ImageNet)": "adv_resnet34_pretrained_bce_full",
       "ResNet-34 (ngẫu nhiên)": "adv_resnet34_scratch_bce_full",
       "Attention U-Net": "adv_attention_unet_bce_full", "U-Net tự cài": "up_bilinear_bce_full"}
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for k, r in ADV.items():
    h = pd.read_csv(RUNS / r / "history.csv"); ax.plot(h.epoch, h.val_dice, label=k, lw=1.2)
ax.set_xlabel("Epoch"); ax.set_ylabel("Val Dice"); ax.set_ylim(0.4, 0.92)
ax.legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig(OUT / "fig_adv_curves.png", dpi=200); plt.close()

# Epoch đạt val Dice tốt nhất và mức dao động 5 epoch cuối (đo độ ổn định).
for r in list(UP_RUNS.values()) + [f"loss_{l}_full" for l in LOSSES] + list(ADV.values()) + list(SKIP_RUNS.values()):
    h = pd.read_csv(RUNS / r / "history.csv")
    stats.setdefault("last5_std", {})[r] = round(float(h.val_dice.tail(5).std()), 4)

(OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(stats, indent=2, ensure_ascii=False))
