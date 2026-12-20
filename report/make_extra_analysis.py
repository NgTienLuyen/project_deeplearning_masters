"""Phân tích bổ sung cho báo cáo bài tập lớn (không train lại, chỉ dùng checkpoint có sẵn).

Chạy:  py report/make_extra_analysis.py
Sinh vào report/figures/:
  fig_loss_theory.png   – đồ thị lý thuyết: loss và gradient theo xác suất dự đoán
  fig_dice_iou.png      – quan hệ Dice–IoU và minh họa TP/FP/FN
  fig_threshold.png     – Dice theo ngưỡng quyết định (validation) của 6 hàm mất mát
  fig_prob_hist.png     – phân bố xác suất dự đoán trên pixel polyp / nền (validation)
  fig_adv_breakdown.png – Dice theo kích thước, sessile, và phân bố Dice theo ảnh (test)
  extra_stats.json      – số liệu tương ứng để trích trong báo cáo
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
FIG = ROOT / "report" / "figures"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 256

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
C = {"bce": "#1f77b4", "bce_dice": "#17becf", "dice": "#2ca02c", "focal": "#ff7f0e",
     "weighted_bce": "#d62728", "tversky": "#9467bd"}
LBL = {"bce": "BCE", "bce_dice": "BCE + Dice", "dice": "Dice", "focal": "Focal",
       "weighted_bce": "Weighted BCE", "tversky": "Tversky"}
stats = {}

# ---------------------------------------------------------------- 1. lý thuyết loss
p = np.linspace(0.001, 0.999, 500)
w_pos, alpha, gamma = 5.4821, 0.75, 2.0
bce = -np.log(p)
wbce = w_pos * bce
focal = alpha * (1 - p) ** gamma * bce
g_bce = 1 - p                                    # |dL/dz| với z là logit, nhãn y = 1
g_wbce = w_pos * (1 - p)
g_focal = alpha * ((1 - p) ** (gamma + 1) - gamma * p * (1 - p) ** gamma * np.log(p))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(p, bce, label="BCE", c=C["bce"])
ax[0].plot(p, wbce, label="Weighted BCE (w+ = 5.48)", c=C["weighted_bce"])
ax[0].plot(p, focal, label="Focal (α = 0.75, γ = 2)", c=C["focal"])
ax[0].set_ylim(0, 8); ax[0].set_xlabel("Xác suất dự đoán p cho một pixel polyp (y = 1)")
ax[0].set_ylabel("Giá trị loss"); ax[0].set_title("(a) Mức phạt theo độ tự tin"); ax[0].legend(frameon=False)
ax[1].plot(p, g_bce, label="BCE", c=C["bce"])
ax[1].plot(p, g_wbce, label="Weighted BCE", c=C["weighted_bce"])
ax[1].plot(p, np.abs(g_focal), label="Focal", c=C["focal"])
ax[1].set_xlabel("Xác suất dự đoán p cho một pixel polyp (y = 1)")
ax[1].set_ylabel("|∂L/∂z| (độ lớn gradient theo logit)"); ax[1].set_title("(b) Tín hiệu học mà pixel đó tạo ra")
ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_loss_theory.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. Dice – IoU
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
iou = np.linspace(0, 1, 200)
ax[0].plot(iou, 2 * iou / (1 + iou), c="#1f3a5f", label="Dice = 2·IoU / (1 + IoU)")
ax[0].plot(iou, iou, "--", c="grey", lw=1, label="Dice = IoU")
for name, (i_, d_) in {"U-Net (test)": (0.660, 0.795), "ResNet-34 ImageNet (test)": (0.735, 0.847)}.items():
    ax[0].scatter([i_], [d_], zorder=3); ax[0].annotate(name, (i_, d_), xytext=(-150, 8), textcoords="offset points")
ax[0].set_xlabel("IoU"); ax[0].set_ylabel("Dice"); ax[0].set_title("(a) Dice luôn ≥ IoU, chênh lớn nhất ở vùng giữa")
ax[0].legend(frameon=False, loc="lower right")
from matplotlib.patches import Circle
a = ax[1]; a.set_aspect("equal"); a.axis("off")
a.add_patch(Circle((0.40, 0.5), 0.28, color="#2ca02c", alpha=0.35))
a.add_patch(Circle((0.62, 0.5), 0.28, color="#d62728", alpha=0.35))
a.text(0.24, 0.5, "FN\nbỏ sót", ha="center", va="center", fontsize=11)
a.text(0.51, 0.5, "TP", ha="center", va="center", fontsize=12, weight="bold")
a.text(0.79, 0.5, "FP\nbáo nhầm", ha="center", va="center", fontsize=11)
a.text(0.40, 0.84, "Mask thật (G)", ha="center", color="#1b5e20"); a.text(0.64, 0.84, "Dự đoán (P)", ha="center", color="#8b0000")
a.text(0.5, 0.08, "TN: mọi pixel nền nằm ngoài cả hai vùng", ha="center", fontsize=10, style="italic")
a.set_xlim(0, 1.02); a.set_ylim(0, 1); a.set_title("(b) Bốn loại pixel của ma trận nhầm lẫn")
fig.tight_layout(); fig.savefig(FIG / "fig_dice_iou.png"); plt.close(fig)

# ---------------------------------------------------------------- 3. tải mô hình và dữ liệu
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


def load_split(name):
    df = pd.read_csv(PROJECT / "splits" / f"{name}.csv")
    X = torch.stack([TF.to_tensor(Image.open(DATA / "images" / f"{i}.jpg").convert("RGB").resize((S, S), Image.BILINEAR))
                     for i in df.id])
    Y = torch.stack([torch.from_numpy(np.asarray(Image.open(DATA / "masks" / f"{i}.jpg").convert("L")
                                                 .resize((S, S), Image.NEAREST)) > 127) for i in df.id]).float()[:, None]
    return df, X, Y


@torch.no_grad()
def probs(model, X, bs=16):
    return torch.cat([torch.sigmoid(model(X[k:k + bs].to(DEVICE))).float().cpu() for k in range(0, len(X), bs)])


# ---------------------------------------------------------------- 4. ngưỡng quyết định (validation)
val_df, Xv, Yv = load_split("val")
ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
yv = Yv.bool().flatten()
thr, hist = {}, {}
bins = np.linspace(0, 1, 21)
for l in ["bce", "bce_dice", "dice", "focal", "weighted_bce", "tversky"]:
    m = load(f"loss_{l}_full")
    pv = probs(m, Xv).flatten()
    rows = []
    for t in ths:
        pr = pv >= t
        tp = (pr & yv).sum().item(); fp = (pr & ~yv).sum().item(); fn = (~pr & yv).sum().item()
        rows.append(dict(t=float(t), dice=2 * tp / (2 * tp + fp + fn), precision=tp / max(1, tp + fp), recall=tp / (tp + fn)))
    thr[l] = rows
    hist[l] = {"polyp": np.histogram(pv[yv].numpy(), bins=bins)[0].tolist(),
               "nen": np.histogram(pv[~yv].numpy(), bins=bins)[0].tolist(),
               "mean_p_polyp": float(pv[yv].mean()), "mean_p_nen": float(pv[~yv].mean()),
               "frac_mid": float(((pv > 0.1) & (pv < 0.9)).float().mean())}
    del m; torch.cuda.empty_cache()

stats["threshold"] = {}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for l, rows in thr.items():
    d = pd.DataFrame(rows)
    best = d.loc[d.dice.idxmax()]
    at05 = d.loc[(d.t - 0.5).abs().idxmin()]
    stats["threshold"][l] = {"dice_at_0.5": round(at05.dice, 4), "best_t": round(best.t, 2),
                             "best_dice": round(best.dice, 4), "gain": round(best.dice - at05.dice, 4)}
    ax[0].plot(d.t, d.dice, c=C[l], label=LBL[l]); ax[0].scatter([best.t], [best.dice], c=C[l], s=18, zorder=3)
    ax[1].plot(d.recall, d.precision, c=C[l], label=LBL[l])
    ax[1].scatter([at05.recall], [at05.precision], c=C[l], marker="o", s=22, zorder=3, edgecolor="k", lw=0.5)
ax[0].axvline(0.5, ls="--", c="grey", lw=1)
ax[0].set_xlabel("Ngưỡng quyết định t"); ax[0].set_ylabel("Val Dice"); ax[0].set_ylim(0.70, 0.86)
ax[0].set_title("(a) Dice theo ngưỡng (chấm: ngưỡng tốt nhất)"); ax[0].legend(frameon=False, fontsize=9, ncol=2)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_xlim(0.6, 1); ax[1].set_ylim(0.6, 1)
ax[1].set_title("(b) Đường precision–recall khi quét ngưỡng\n(chấm viền đen: ngưỡng 0.5)")
fig.tight_layout(); fig.savefig(FIG / "fig_threshold.png"); plt.close(fig)

fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
centers = (bins[:-1] + bins[1:]) / 2
for a, l in zip(axs.flat, ["bce", "bce_dice", "dice", "focal", "weighted_bce", "tversky"]):
    h = hist[l]
    a.bar(centers, np.array(h["nen"]) / sum(h["nen"]), width=0.045, color="#9e9e9e", alpha=0.8, label="pixel nền")
    a.bar(centers, np.array(h["polyp"]) / sum(h["polyp"]), width=0.045, color=C[l], alpha=0.7, label="pixel polyp")
    a.set_yscale("log"); a.set_ylim(1e-4, 1.2); a.axvline(0.5, ls="--", c="k", lw=0.8)
    a.set_title(f"{LBL[l]} · {h['frac_mid'] * 100:.1f}% pixel có 0.1 < p < 0.9", fontsize=10)
for a in axs[1]: a.set_xlabel("Xác suất dự đoán p")
for a in axs[:, 0]: a.set_ylabel("Tỷ lệ pixel (log)")
axs[0, 0].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_prob_hist.png"); plt.close(fig)
stats["prob_hist"] = {l: {k: round(v, 4) for k, v in h.items() if not isinstance(v, list)} for l, h in hist.items()}

# ---------------------------------------------------------------- 5. phần nâng cao (test)
test_df, Xt, Yt = load_split("test")
size_bin = pd.qcut(test_df.fg_ratio, 3, labels=["Nhỏ", "Vừa", "Lớn"]).to_numpy()
sess = test_df.is_sessile.to_numpy().astype(bool)
ADV = {"U-Net tự cài": "up_bilinear_bce_full", "Attention U-Net": "adv_attention_unet_bce_full",
       "ResNet-34 ngẫu nhiên": "adv_resnet34_scratch_bce_full", "ResNet-34 ImageNet": "adv_resnet34_pretrained_bce_full"}
AC = ["#7f7f7f", "#9467bd", "#ff7f0e", "#1f77b4"]
per = {}
for name, run in ADV.items():
    m = load(run)
    pr = (probs(m, Xt) >= 0.5).float()
    inter = (pr * Yt).sum((1, 2, 3)); den = pr.sum((1, 2, 3)) + Yt.sum((1, 2, 3))
    per[name] = ((2 * inter + 1e-8) / (den + 1e-8)).numpy()
    del m; torch.cuda.empty_cache()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 0.8, 1.2]})
x = np.arange(3); w = 0.2
for k, (name, d) in enumerate(per.items()):
    ax[0].bar(x + (k - 1.5) * w, [d[size_bin == b].mean() for b in ["Nhỏ", "Vừa", "Lớn"]], w, color=AC[k], label=name)
    ax[1].bar(np.array([0, 1]) + (k - 1.5) * w, [d[sess].mean(), d[~sess].mean()], w, color=AC[k])
    ax[2].boxplot(d, positions=[k], widths=0.55, patch_artist=True, boxprops=dict(facecolor=AC[k], alpha=0.45),
                  medianprops=dict(color="k"), flierprops=dict(marker="o", markersize=3))
ax[0].set_xticks(x, ["Polyp nhỏ", "Polyp vừa", "Polyp lớn"]); ax[0].set_ylim(0.6, 0.95); ax[0].set_ylabel("Dice trung bình theo ảnh")
ax[0].set_title("(a) Theo kích thước polyp"); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
ax[1].set_xticks([0, 1], ["Sessile (19)", "Không sessile (81)"]); ax[1].set_ylim(0.6, 0.95); ax[1].set_title("(b) Polyp dẹt")
ax[2].set_xticks(range(4), ["U-Net", "Attention", "R34 ngẫu\nnhiên", "R34\nImageNet"], fontsize=9)
ax[2].set_ylabel("Dice từng ảnh"); ax[2].set_title("(c) Phân bố Dice trên 100 ảnh test")
fig.tight_layout(); fig.savefig(FIG / "fig_adv_breakdown.png"); plt.close(fig)
stats["adv_per_image"] = {n: {"q25": round(float(np.quantile(d, .25)), 4), "median": round(float(np.median(d)), 4),
                              "lt_0_5": int((d < 0.5).sum())} for n, d in per.items()}

(FIG / "extra_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(stats, indent=2, ensure_ascii=False))
