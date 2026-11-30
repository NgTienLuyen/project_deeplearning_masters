"""Ứng dụng demo phân đoạn polyp – BTL Học sâu, Nhóm 4, Đề tài 5.

Chạy (từ thư mục gốc dự án):
    py -m streamlit run demo/app.py
"""
import io
import json
import time
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter

import models

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
PROJECT = ROOT / "Project"
RUNS = PROJECT / "runs"
SAMPLES = APP_DIR / "samples"
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tên hiển thị → thư mục run. Nhóm theo vai trò trong báo cáo.
MODEL_GROUPS = {
    "Mô hình chính": {
        "U-Net tự cài · BCE · bilinear (mô hình chính thức)": "up_bilinear_bce_full",
        "ResNet-34 U-Net · ImageNet (tốt nhất)": "adv_resnet34_pretrained_bce_full",
        "Attention U-Net": "adv_attention_unet_bce_full",
        "ResNet-34 U-Net · khởi tạo ngẫu nhiên": "adv_resnet34_scratch_bce_full",
    },
    "Thí nghiệm A – hàm mất mát (transposed conv)": {
        "Loss BCE": "loss_bce_full",
        "Loss Weighted BCE": "loss_weighted_bce_full",
        "Loss Dice": "loss_dice_full",
        "Loss BCE + Dice": "loss_bce_dice_full",
        "Loss Focal": "loss_focal_full",
        "Loss Tversky": "loss_tversky_full",
    },
    "Thí nghiệm B, C – tăng mẫu và skip": {
        "Upsampling max-unpool": "up_unpool_bce_full",
        "Skip giữ một nửa": "skip_half_bilinear_bce_full",
        "Skip bỏ toàn bộ": "skip_none_bilinear_bce_full",
    },
}
ALL_MODELS = {name: run for g in MODEL_GROUPS.values() for name, run in g.items()}
DEFAULT_COMPARE = list(MODEL_GROUPS["Mô hình chính"])

COL_TP, COL_FP, COL_FN = (60, 170, 80), (220, 50, 50), (50, 90, 230)

st.set_page_config(page_title="Phân đoạn polyp – Nhóm 4", page_icon="🩺", layout="wide")


# =====================================================================
# Nạp mô hình và dữ liệu
# =====================================================================
def run_available(run):
    return (RUNS / run / "best_model.pt").exists()


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def load_model(run):
    cfg = json.loads((RUNS / run / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("arch", "unet")
    if arch == "unet":
        m = models.UNet(base=cfg["base"], up_mode=cfg["up_mode"], skip_mode=cfg["skip_mode"])
    elif arch == "resnet34_unet":
        m = models.ResNet34UNet(pretrained=False, up_mode=cfg["up_mode"])   # trọng số lấy từ checkpoint
    else:
        m = models.AttentionUNet(base=cfg["base"], up_mode=cfg["up_mode"])
    state = torch.load(RUNS / run / "best_model.pt", map_location=DEVICE, weights_only=True)
    m.load_state_dict(state)
    m = m.to(DEVICE).eval()
    with torch.no_grad():                      # làm nóng GPU để thời gian đo phản ánh đúng suy luận
        for _ in range(3):
            m(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE))
    return m


@st.cache_data
def run_info(run):
    s = json.loads((RUNS / run / "summary.json").read_text(encoding="utf-8"))
    info = {"val_dice": s["val_dice"], "params": s["parameters"], "loss": s["loss_name"],
            "up": s["up_mode"], "skip": s["skip_mode"], "arch": s.get("arch", "unet")}
    adv = PROJECT / "advanced_comparison_test.csv"
    if adv.exists():
        t = pd.read_csv(adv).set_index("run_name")
        if run in t.index:
            info["test_dice"] = float(t.loc[run, "test_dice"])
    return info


@st.cache_data
def list_samples():
    meta = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8")) if (SAMPLES / "samples.json").exists() else []
    out = []
    for k, m in enumerate(meta, 1):
        size = "nhỏ" if m["fg_ratio"] < 0.08 else "vừa" if m["fg_ratio"] < 0.17 else "lớn"
        tag = ", sessile" if m["is_sessile"] else ""
        out.append((f"Ảnh test {k} – polyp {size} ({m['fg_ratio']*100:.1f}%{tag})", m["id"]))
    return out


# =====================================================================
# Suy luận và hậu xử lý
# =====================================================================
def to_tensor(img):
    x = TF.to_tensor(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    return x[None].to(DEVICE)


@torch.no_grad()
def predict(model, img, tta=False):
    """Trả về (xác suất 256×256, thời gian ms). TTA: gốc + lật ngang + lật dọc."""
    x = to_tensor(img)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    p = torch.sigmoid(model(x))
    if tta:
        p = (p + torch.flip(torch.sigmoid(model(torch.flip(x, [-1]))), [-1])
             + torch.flip(torch.sigmoid(model(torch.flip(x, [-2]))), [-2])) / 3
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    return p[0, 0].float().cpu().numpy(), ms


def upscale(prob, size):
    """Đưa bản đồ xác suất về kích thước ảnh gốc (W, H) để hiển thị đẹp."""
    t = torch.from_numpy(prob)[None, None]
    return F.interpolate(t, size=(size[1], size[0]), mode="bilinear", align_corners=False)[0, 0].numpy()


def overlay(img, mask, alpha=0.4, color=(255, 40, 40)):
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    m = mask.astype(bool)
    a[m] = a[m] * (1 - alpha) + np.array(color) * alpha
    pil_m = Image.fromarray((m * 255).astype(np.uint8))
    edge = np.asarray(pil_m.filter(ImageFilter.MaxFilter(5))) != np.asarray(pil_m.filter(ImageFilter.MinFilter(5)))
    a[edge] = (255, 230, 0)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def heatmap(prob):
    rgba = matplotlib.colormaps["viridis"](prob)
    return Image.fromarray((rgba[..., :3] * 255).astype(np.uint8))


def gt_at(gt_img, size):
    return np.asarray(gt_img.convert("L").resize(size, Image.NEAREST)) > 127


def metrics(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    e = 1e-8
    return {"Dice": 2 * tp / (2 * tp + fp + fn + e), "IoU": tp / (tp + fp + fn + e),
            "Precision": tp / (tp + fp + e), "Recall": tp / (tp + fn + e)}


def error_map(pred, gt):
    rgb = np.zeros((*pred.shape, 3), np.uint8)
    rgb[pred & gt] = COL_TP
    rgb[pred & ~gt] = COL_FP
    rgb[~pred & gt] = COL_FN
    return Image.fromarray(rgb)


def png_bytes(arr_or_img):
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def fit_width(img, w=520):
    return img if img.width <= w else img.resize((w, int(img.height * w / img.width)), Image.BILINEAR)


# =====================================================================
# Thanh bên
# =====================================================================
with st.sidebar:
    st.markdown("### 🩺 Phân đoạn polyp đại tràng")
    st.caption("BTL Học sâu · Nhóm 4 · Đề tài 5 · Kvasir-SEG")
    group = st.selectbox("Nhóm mô hình", list(MODEL_GROUPS))
    model_name = st.selectbox("Mô hình", list(MODEL_GROUPS[group]))
    run = ALL_MODELS[model_name]
    threshold = st.slider("Ngưỡng quyết định", 0.05, 0.95, 0.50, 0.05,
                          help="Pixel có xác suất ≥ ngưỡng được coi là polyp. Báo cáo dùng 0.5.")
    tta = st.toggle("Test-time augmentation (gốc + lật ngang + lật dọc)", value=False)
    alpha = st.slider("Độ đậm lớp phủ", 0.1, 0.8, 0.4, 0.05)
    st.divider()
    st.caption(f"Thiết bị: **{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}**")
    if run_available(run):
        i = run_info(run)
        st.caption(f"Val Dice: **{i['val_dice']:.3f}**" + (f" · Test Dice: **{i['test_dice']:.3f}**" if "test_dice" in i else ""))
        st.caption(f"Tham số: {i['params']/1e6:.2f}M · loss {i['loss']} · {i['up']} · skip {i['skip']}")

# =====================================================================
# Nguồn ảnh
# =====================================================================
st.title("Phân đoạn polyp đại tràng với U-Net")
st.caption("Ứng dụng minh họa các mô hình nhóm đã huấn luyện trên Kvasir-SEG. "
           "Chọn ảnh mẫu từ tập test (có mask thật để chấm điểm) hoặc tải ảnh nội soi của bạn lên.")

src = st.radio("Nguồn ảnh", ["Ảnh mẫu từ tập test", "Tải ảnh lên"], horizontal=True, label_visibility="collapsed")
image, gt = None, None
if src == "Ảnh mẫu từ tập test":
    samples = list_samples()
    if samples:
        label = st.selectbox("Chọn ảnh mẫu (sắp theo diện tích polyp tăng dần)", [s[0] for s in samples],
                             index=min(3, len(samples) - 1))
        sid = dict(samples)[label]
        image = Image.open(SAMPLES / "images" / f"{sid}.jpg").convert("RGB")
        gt = Image.open(SAMPLES / "masks" / f"{sid}.jpg")
    else:
        st.warning("Không tìm thấy ảnh mẫu trong demo/samples.")
else:
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Ảnh nội soi (JPG/PNG)", type=["jpg", "jpeg", "png"])
    up_mask = c2.file_uploader("Mask thật (không bắt buộc – để tính Dice)", type=["jpg", "jpeg", "png"])
    if up:
        image = Image.open(up).convert("RGB")
    if up_mask:
        gt = Image.open(up_mask)

if not run_available(run):
    st.error(f"Không tìm thấy checkpoint `Project/runs/{run}/best_model.pt`.")
    st.stop()

tab_seg, tab_cmp, tab_res, tab_about = st.tabs(["Phân đoạn", "So sánh mô hình", "Kết quả thực nghiệm", "Giới thiệu"])

# =====================================================================
# Tab 1 – Phân đoạn
# =====================================================================
with tab_seg:
    if image is None:
        st.info("Hãy chọn một ảnh mẫu hoặc tải ảnh lên.")
    else:
        model = load_model(run)
        prob, ms = predict(model, image, tta)
        prob_full = upscale(prob, image.size)
        mask_full = prob_full >= threshold
        area = mask_full.mean() * 100

        k = st.columns(6 if gt is not None else 2)
        k[0].metric("Thời gian suy luận", f"{ms:.1f} ms", help="Trên thiết bị hiện tại" + (", gồm 3 lượt do TTA" if tta else ""))
        k[1].metric("Diện tích polyp", f"{area:.1f}%", help="Tỷ lệ pixel được dự đoán là polyp")
        if gt is not None:
            # Chấm điểm ở 256×256, giống hệt cách đánh giá trong báo cáo.
            g256 = gt_at(gt, (IMG_SIZE, IMG_SIZE))
            m = metrics(prob >= threshold, g256)
            for col, key in zip(k[2:], ["Dice", "IoU", "Precision", "Recall"]):
                col.metric(key, f"{m[key]:.3f}")

        cols = st.columns(3)
        cols[0].image(fit_width(image), caption=f"Ảnh gốc ({image.width}×{image.height})")
        cols[1].image(fit_width(overlay(image, mask_full, alpha)), caption=f"Vùng polyp dự đoán (ngưỡng {threshold:.2f})")
        cols[2].image(fit_width(heatmap(prob_full)), caption="Bản đồ xác suất (vàng = chắc chắn là polyp)")
        if gt is not None:
            g_full = gt_at(gt, image.size)
            c = st.columns(3)
            c[0].image(fit_width(overlay(image, g_full, alpha, color=(40, 200, 80))), caption="Mask thật (bác sĩ gán nhãn)")
            c[1].image(fit_width(error_map(mask_full, g_full)), caption="Bản đồ lỗi: xanh lá TP · đỏ FP · xanh dương FN")
            with c[2]:
                st.markdown("**Đọc bản đồ lỗi**")
                st.markdown("- 🟩 **TP** – dự đoán đúng là polyp\n- 🟥 **FP** – báo nhầm (nền bị coi là polyp)\n"
                            "- 🟦 **FN** – bỏ sót (polyp bị bỏ qua)")
                st.caption("Dice/IoU được tính ở độ phân giải 256×256 như trong báo cáo.")
        st.download_button("Tải mask dự đoán (PNG)", png_bytes((mask_full * 255).astype(np.uint8)),
                           file_name=f"mask_{run}.png", mime="image/png")

# =====================================================================
# Tab 2 – So sánh nhiều mô hình
# =====================================================================
with tab_cmp:
    if image is None:
        st.info("Hãy chọn một ảnh mẫu hoặc tải ảnh lên.")
    else:
        chosen = st.multiselect("Các mô hình cần so sánh", list(ALL_MODELS), default=DEFAULT_COMPARE)
        chosen = [c for c in chosen if run_available(ALL_MODELS[c])]
        if chosen:
            rows, tiles = [], []
            g256 = gt_at(gt, (IMG_SIZE, IMG_SIZE)) if gt is not None else None
            g_full = gt_at(gt, image.size) if gt is not None else None
            for name in chosen:
                p, ms = predict(load_model(ALL_MODELS[name]), image, tta)
                mk = upscale(p, image.size) >= threshold
                r = {"Mô hình": name, "Thời gian (ms)": round(ms, 1), "Diện tích dự đoán (%)": round(mk.mean() * 100, 1)}
                if g256 is not None:
                    r.update({k_: round(v, 3) for k_, v in metrics(p >= threshold, g256).items()})
                rows.append(r)
                tiles.append((name, mk, r.get("Dice")))
            if g_full is not None:
                st.image(fit_width(overlay(image, g_full, alpha, color=(40, 200, 80)), 300), caption="Mask thật")
            per_row = 4
            for start in range(0, len(tiles), per_row):
                cs = st.columns(per_row)
                for c_, (name, mk, d) in zip(cs, tiles[start:start + per_row]):
                    cap = name + (f" · Dice {d:.3f}" if d is not None else "")
                    if g_full is not None:
                        c_.image(fit_width(error_map(mk, g_full), 300), caption=cap)
                    else:
                        c_.image(fit_width(overlay(image, mk, alpha), 300), caption=cap)
            df = pd.DataFrame(rows)
            if "Dice" in df:
                df = df.sort_values("Dice", ascending=False)
            st.dataframe(df, hide_index=True)
            if g_full is not None:
                st.caption("Ảnh là bản đồ lỗi: xanh lá TP · đỏ FP · xanh dương FN.")

# =====================================================================
# Tab 3 – Kết quả thực nghiệm (đọc từ file kết quả của notebook)
# =====================================================================
with tab_res:
    st.subheader("Kết quả trên tập test – phần nâng cao (RQ4)")
    adv = PROJECT / "advanced_comparison_test.csv"
    if adv.exists():
        t = pd.read_csv(adv)
        names = {"adv_resnet34_pretrained_bce_full": "ResNet-34 ImageNet", "adv_attention_unet_bce_full": "Attention U-Net",
                 "adv_resnet34_scratch_bce_full": "ResNet-34 ngẫu nhiên", "up_bilinear_bce_full": "U-Net tự cài (chính thức)"}
        t = t.assign(**{"Mô hình": t.run_name.map(names)})
        show = t[["Mô hình", "test_iou", "test_dice", "test_precision", "test_recall", "test_tta_dice", "ms_per_image"]]
        show.columns = ["Mô hình", "IoU", "Dice", "Precision", "Recall", "Dice + TTA", "ms/ảnh"]
        st.dataframe(show.round(3), hide_index=True)
        long = show.melt(id_vars="Mô hình", value_vars=["Dice", "Dice + TTA"], var_name="Chỉ số", value_name="Giá trị")
        bars = alt.Chart(long).mark_bar().encode(
            y=alt.Y("Mô hình:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            yOffset="Chỉ số:N",
            x=alt.X("Giá trị:Q", scale=alt.Scale(domain=[0.75, 0.88], clamp=True), title="Test Dice"),
            color=alt.Color("Chỉ số:N", scale=alt.Scale(range=["#C00000", "#E59F0D"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Mô hình", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".3f")])
        labels = bars.mark_text(align="left", dx=3, fontSize=11).encode(text=alt.Text("Giá trị:Q", format=".3f"),
                                                                        color=alt.value("#262626"))
        st.altair_chart((bars + labels).properties(height=260))
    c1, c2 = st.columns(2)
    for col, title, f in [(c1, "Thí nghiệm A – 6 hàm mất mát (val)", "loss_comparison.csv"),
                          (c2, "Thí nghiệm B – tăng mẫu (val)", "upsampling_comparison.csv")]:
        p = PROJECT / f
        if p.exists():
            d = pd.read_csv(p)
            key = "loss_name" if "loss" in f else "up_mode"
            d = d[[key, "val_iou", "val_dice", "val_precision", "val_recall", "val_boundary_accuracy"]]
            d.columns = ["Cấu hình", "IoU", "Dice", "Precision", "Recall", "Biên"]
            col.markdown(f"**{title}**")
            col.dataframe(d.round(3), hide_index=True)
    p = PROJECT / "skip_ablation.csv"
    if p.exists():
        d = pd.read_csv(p)[["skip_mode", "val_iou", "val_dice", "val_precision", "val_recall", "val_boundary_accuracy"]]
        d.columns = ["Skip", "IoU", "Dice", "Precision", "Recall", "Biên"]
        st.markdown("**Thí nghiệm C – ablation skip connection (val)**")
        st.dataframe(d.round(3), hide_index=True)
    st.caption("Số liệu đọc trực tiếp từ các file kết quả trong Project/, do notebook sinh ra.")

# =====================================================================
# Tab 4 – Giới thiệu
# =====================================================================
with tab_about:
    st.markdown("""
**Bài toán.** Phân đoạn nhị phân polyp đại tràng trên ảnh nội soi (Kvasir-SEG, 1.000 ảnh; chia 800/100/100).

**Cách mô hình xử lý một ảnh**
1. Ảnh được đưa về 256×256 (nội suy bilinear), giá trị pixel trong [0, 1].
2. Mạng trả về một logit cho mỗi pixel; qua sigmoid thành xác suất là polyp.
3. Pixel có xác suất ≥ ngưỡng được coi là polyp. Bản đồ xác suất được phóng về kích thước ảnh gốc để hiển thị.
4. Nếu bật TTA: dự đoán thêm ảnh lật ngang và lật dọc, đảo lại rồi lấy trung bình.

**Các mô hình**
- *U-Net tự cài* – encoder–decoder 4 mức, 32→512 kênh, BCE, tăng mẫu bilinear, đầy đủ skip (mô hình chính thức, chọn theo val Dice).
- *ResNet-34 U-Net (ImageNet)* – encoder ResNet-34 tiền huấn luyện, decoder tự viết; tốt nhất trên test.
- *Attention U-Net* – U-Net tự cài thêm attention gate trên 4 skip.
- *ResNet-34 khởi tạo ngẫu nhiên* – đối chứng để tách tác dụng của trọng số ImageNet.
- Các mô hình của thí nghiệm A, B, C để so sánh hàm mất mát, cách tăng mẫu và skip connection.

**Lưu ý.** Đây là sản phẩm học tập, không dùng cho chẩn đoán lâm sàng.
""")
