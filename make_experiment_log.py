"""Tổng hợp nhật ký thí nghiệm từ Project/runs/*/ thành experiment_log.csv.

Chạy:  py make_experiment_log.py
Mỗi run cần có config.json, summary.json và history.csv (do run_experiment sinh ra).
"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "Project"
RUNS = PROJECT / "runs"

# Thông số huấn luyện chung (cố định trong notebook, không lưu trong config.json).
COMMON = dict(optimizer="AdamW", weight_decay=1e-4, scheduler="OneCycleLR", amp=True,
              batch_size=8, img_size=256, split="800/100/100 (phân tầng theo 5 khoảng fg_ratio, seed 42)")

GROUPS = [
    ("adv_", "Nâng cao: kiến trúc", "BTL_Nhom4_Detai5_NangCao.ipynb",
     "Google Colab (Tesla T4)"),
    ("loss_", "So sánh hàm mất mát", "BTL_Nhom4_Detai5_Unet_YKhoa.ipynb",
     "Google Colab (Tesla T4)"),
    ("up_", "So sánh upsampling", "BTL_Nhom4_Detai5_Unet_YKhoa.ipynb",
     "Google Colab (Tesla T4)"),
    ("skip_", "Ablation skip connection", "BTL_Nhom4_Detai5_Unet_YKhoa.ipynb",
     "Google Colab (Tesla T4)"),
]
LOCAL_GPU = "Máy local (NVIDIA RTX A2000 Laptop GPU)"

NOTES = {
    "loss_bce_full": "Mốc so sánh loss (transpose conv)",
    "loss_weighted_bce_full": "pos_weight=5.4821 (tỉ lệ nền/polyp trên train)",
    "loss_focal_full": "alpha=0.75, gamma=2",
    "loss_tversky_full": "alpha=0.3, beta=0.7 (phạt FN nặng hơn)",
    "up_bilinear_bce_full": "MÔ HÌNH CHÍNH THỨC (chọn theo val Dice); test đã chạy lại trên máy local cho kết quả giống hệt Colab",
    "skip_half_bilinear_bce_full": "Chỉ giữ 1/2 kênh skip",
    "skip_none_bilinear_bce_full": "Bỏ toàn bộ skip connection",
    "adv_resnet34_pretrained_bce_full": "Encoder ResNet-34 tiền huấn luyện ImageNet",
    "adv_resnet34_scratch_bce_full": "Cùng kiến trúc ResNet-34 nhưng khởi tạo ngẫu nhiên (đối chứng)",
    "adv_attention_unet_bce_full": "Attention gate (Oktay et al., 2018) trên 4 skip",
}


def group_of(name):
    for prefix, group, notebook, env in GROUPS:
        if name.startswith(prefix):
            env = LOCAL_GPU if prefix == "adv_" else env
            return group, notebook, env
    return "Khác", "", ""


# Kết quả test (chỉ có cho mô hình chính thức và các mô hình nâng cao).
test = {}
adv_test = PROJECT / "advanced_comparison_test.csv"
if adv_test.exists():
    for _, r in pd.read_csv(adv_test).iterrows():
        test[r.run_name] = dict(test_iou=r.test_iou, test_dice=r.test_dice,
                                test_tta_dice=r.test_tta_dice, ms_per_image=r.ms_per_image)

rows = []
for run_dir in sorted(RUNS.iterdir()):
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        continue
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = pd.read_csv(run_dir / "history.csv")
    best = hist.loc[hist.val_dice.idxmax()]
    group, notebook, env = group_of(run_dir.name)
    rows.append(dict(
        run_name=run_dir.name,
        nhom_thi_nghiem=group,
        notebook=notebook,
        moi_truong=env,
        hoan_thanh_luc=datetime.fromtimestamp(summary_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        arch=s.get("arch", "unet"),
        pretrained=run_dir.name.startswith("adv_resnet34_pretrained"),
        loss=s["loss_name"], up_mode=s["up_mode"], skip_mode=s["skip_mode"],
        base_channels=s["base"], epochs=s["epochs"], lr=s["lr"], seed=s["seed"],
        **COMMON,
        best_epoch=int(best.epoch),
        val_iou=round(s["val_iou"], 4), val_dice=round(s["val_dice"], 4),
        val_precision=round(s["val_precision"], 4), val_recall=round(s["val_recall"], 4),
        val_accuracy=round(s["val_accuracy"], 4),
        val_boundary_accuracy=round(s["val_boundary_accuracy"], 4),
        val_loss=round(s["val_loss"], 4),
        parameters=s["parameters"],
        train_minutes=round(s["elapsed_seconds"] / 60, 1),
        **{k: round(v, 4) for k, v in test.get(run_dir.name, {}).items()},
        checkpoint=str((run_dir / "best_model.pt").relative_to(ROOT)),
        ghi_chu=NOTES.get(run_dir.name, ""),
    ))

order = {g: i for i, (_, g, _, _) in enumerate([GROUPS[1], GROUPS[2], GROUPS[3], GROUPS[0]])}
log = (pd.DataFrame(rows)
       .assign(_g=lambda d: d.nhom_thi_nghiem.map(order))
       .sort_values(["_g", "hoan_thanh_luc"]).drop(columns="_g"))
log.insert(0, "stt", range(1, len(log) + 1))
out = ROOT / "experiment_log.csv"
log.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig để Excel đọc đúng tiếng Việt
print(f"Đã ghi {len(log)} run vào {out}")
print(log[["stt", "run_name", "val_dice", "best_epoch", "train_minutes"]].to_string(index=False))
