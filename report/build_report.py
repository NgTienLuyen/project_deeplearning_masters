"""Dựng báo cáo PDF từ hình trong report/figures và số liệu trong Project/.

Chạy:  py report/make_figures.py   (một lần, cần GPU/CPU + checkpoint)
       py report/build_report.py
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, CondPageBreak)
from reportlab.lib.fonts import addMapping

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Project"
FIG = ROOT / "report" / "figures"
OUT = ROOT / "BTL_Nhom4_Detai5_BaoCao.pdf"

# ---------- Font tiếng Việt ----------
FONTS = Path(r"C:\Windows\Fonts")
for name, f in [("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"), ("TNR-BI", "timesbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B")
addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")

BODY = ParagraphStyle("body", fontName="TNR", fontSize=11, leading=14.4, alignment=TA_JUSTIFY,
                      spaceAfter=5)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=3, spaceAfter=2.5)
H1 = ParagraphStyle("h1", fontName="TNR-B", fontSize=14.5, leading=18, spaceBefore=10, spaceAfter=6,
                    textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", fontName="TNR-B", fontSize=12.3, leading=15.5, spaceBefore=7, spaceAfter=4,
                    textColor=colors.HexColor("#1F3A5F"))
CAP = ParagraphStyle("cap", fontName="TNR-I", fontSize=10, leading=12.5, alignment=TA_CENTER,
                     spaceBefore=3, spaceAfter=9, textColor=colors.HexColor("#333333"))
EQ = ParagraphStyle("eq", fontName="TNR", fontSize=11, leading=20, alignment=TA_CENTER, spaceAfter=4)
CELL = ParagraphStyle("cell", fontName="TNR", fontSize=9.6, leading=11.6)
CELLC = ParagraphStyle("cellc", parent=CELL, alignment=TA_CENTER)
REF = ParagraphStyle("ref", parent=BODY, fontSize=10.5, leading=13.5, leftIndent=18, firstLineIndent=-18,
                     alignment=0, spaceAfter=2.5)

WIDTH = A4[0] - 4.4 * cm
story = []
fig_no = [0]
tab_no = [0]


def P(text, style=BODY):
    story.append(Paragraph(text, style))


def B(items):
    for t in items:
        story.append(Paragraph(t, BULLET, bulletText="•"))


def H(text, style=H1):
    story.append(CondPageBreak(4 * cm))
    story.append(Paragraph(text, style))


def figure(path, caption, width_frac=1.0, max_h=None):
    from PIL import Image as PILImage
    w0, h0 = PILImage.open(path).size
    w = WIDTH * width_frac
    h = w * h0 / w0
    if max_h and h > max_h:
        h = max_h; w = h * w0 / h0
    fig_no[0] += 1
    story.append(KeepTogether([Image(str(path), width=w, height=h),
                               Paragraph(f"<b>Hình {fig_no[0]}.</b> {caption}", CAP)]))
    return fig_no[0]


def table(rows, caption, col_widths=None, header_rows=1, bold_rows=(), align_left_cols=(0,), fs=9.6):
    tab_no[0] += 1
    cell = ParagraphStyle("c%d" % tab_no[0], parent=CELL, fontSize=fs, leading=fs * 1.2)
    cellc = ParagraphStyle("cc%d" % tab_no[0], parent=cell, alignment=TA_CENTER)
    head = ParagraphStyle("h%d" % tab_no[0], parent=cellc, fontSize=fs - 0.6, leading=(fs - 0.6) * 1.2)
    data = []
    for r_i, r in enumerate(rows):
        line = []
        for c_i, v in enumerate(r):
            txt = str(v)
            if r_i < header_rows or r_i in bold_rows:
                txt = f"<b>{txt}</b>"
            st = head if r_i < header_rows else (cell if c_i in align_left_cols else cellc)
            line.append(Paragraph(txt, st))
        data.append(line)
    t = Table(data, colWidths=col_widths, repeatRows=header_rows, hAlign="CENTER")
    style = [
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#E8EEF5")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
    ]
    for r in bold_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F5F8EC")))
    t.setStyle(TableStyle(style))
    story.append(KeepTogether([Paragraph(f"<b>Bảng {tab_no[0]}.</b> {caption}", CAP), t, Spacer(1, 8)]))
    return tab_no[0]


f4 = lambda x: f"{x:.4f}"
f3 = lambda x: f"{x:.3f}"
stats = json.loads((FIG / "stats.json").read_text(encoding="utf-8"))
log = pd.read_csv(ROOT / "experiment_log.csv").set_index("run_name")
lc = pd.read_csv(PROJECT / "loss_comparison.csv").set_index("loss_name")
upc = pd.read_csv(PROJECT / "upsampling_comparison.csv").set_index("up_mode")
skc = pd.read_csv(PROJECT / "skip_ablation.csv").set_index("skip_mode")
advv = pd.read_csv(PROJECT / "advanced_comparison_val.csv").set_index("run_name")
advt = pd.read_csv(PROJECT / "advanced_comparison_test.csv").set_index("run_name")
final = json.loads((PROJECT / "final_test_metrics.json").read_text(encoding="utf-8"))

# =====================================================================
# Trang bìa
# =====================================================================
story.append(Spacer(1, 2.2 * cm))
cover = ParagraphStyle("cover", fontName="TNR-B", fontSize=13, leading=18, alignment=TA_CENTER)
story.append(Paragraph("BÀI TẬP LỚN MÔN HỌC SÂU", cover))
story.append(Spacer(1, 2.2 * cm))
story.append(Paragraph("ĐỀ TÀI 5", ParagraphStyle("c2", parent=cover, fontSize=14)))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("PHÂN ĐOẠN ẢNH Y SINH VỚI U-NET<br/>VÀ SO SÁNH CÁC HÀM MẤT MÁT",
                       ParagraphStyle("c3", parent=cover, fontSize=20, leading=27,
                                      textColor=colors.HexColor("#1F3A5F"))))
story.append(Spacer(1, 0.4 * cm))
story.append(Paragraph("Thực nghiệm trên bộ dữ liệu polyp đại tràng Kvasir-SEG",
                       ParagraphStyle("c4", parent=BODY, fontName="TNR-I", alignment=TA_CENTER, fontSize=13)))
story.append(Spacer(1, 2.4 * cm))
story.append(Paragraph("NHÓM 4", ParagraphStyle("c5", parent=cover, fontSize=14)))
story.append(Spacer(1, 0.4 * cm))
mem = Table([[Paragraph("<b>STT</b>", CELLC), Paragraph("<b>Họ và tên</b>", CELLC), Paragraph("<b>Mã học viên</b>", CELLC)],
             ["1", "", ""], ["2", "", ""], ["3", "", ""]],
            colWidths=[1.4 * cm, 7.5 * cm, 4 * cm], rowHeights=[0.75 * cm] * 4)
mem.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTNAME", (0, 0), (-1, -1), "TNR"),
                         ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
story.append(mem)
story.append(Spacer(1, 3.2 * cm))
story.append(Paragraph("Tháng 11 năm 2026", ParagraphStyle("c6", parent=BODY, alignment=TA_CENTER)))
story.append(PageBreak())

# =====================================================================
# 1. Giới thiệu
# =====================================================================
H("1. Giới thiệu")
P("Ung thư đại trực tràng phần lớn khởi phát từ polyp, và việc phát hiện, khoanh vùng polyp trong ảnh nội soi "
  "giúp bác sĩ cắt bỏ tổn thương sớm. Bài toán phân đoạn polyp khó vì ba lý do: polyp có kích thước rất khác nhau "
  "(từ dưới 1% tới hơn 80% diện tích ảnh), đường biên thường mờ và lẫn với niêm mạc xung quanh, và lớp nền chiếm áp đảo "
  "(trung bình 85% số pixel). Điều kiện mất cân bằng lớp nặng này khiến lựa chọn hàm mất mát và thiết kế decoder "
  "ảnh hưởng trực tiếp tới kết quả.")
P("Mục tiêu của đề tài là <b>tự cài đặt U-Net</b> [1] (không dùng thư viện segmentation dựng sẵn) và trả lời bằng "
  "thực nghiệm có kiểm soát ba câu hỏi: (i) hàm mất mát nào phù hợp cho phân đoạn mất cân bằng lớp; "
  "(ii) cách tăng mẫu nào trong decoder tốt hơn và có gây checkerboard artifact không; "
  "(iii) skip connection đóng góp bao nhiêu, đặc biệt ở vùng biên và polyp nhỏ. "
  "Đóng góp của nhóm gồm:")
B(["Cài đặt U-Net với ba chế độ upsampling và ba chế độ skip trong cùng một lớp, sáu hàm mất mát và bộ metric pixel-level "
   "(IoU, Dice, precision, recall, accuracy) cùng boundary accuracy.",
   "Thực hiện 10 thí nghiệm chính trên cùng split, seed, optimizer và ngân sách 40 epoch; chọn mô hình hoàn toàn bằng "
   "validation, đánh giá test đúng một lần.",
   "Đo định lượng checkerboard artifact bằng phổ tần của logit, phân tích ablation skip theo kích thước polyp.",
   "Phần nâng cao: ResNet-34 encoder tiền huấn luyện (và bản khởi tạo ngẫu nhiên để đối chứng), Attention U-Net và "
   "test-time augmentation (TTA). Toàn bộ 13 lượt chạy được ghi trong nhật ký thí nghiệm."])

# =====================================================================
# 2. Cơ sở lý thuyết
# =====================================================================
H("2. Cơ sở lý thuyết")
H("2.1. Mạng encoder–decoder và U-Net", H2)
P("Mạng tích chập hoàn toàn (FCN) [2] thay tầng fully-connected bằng tích chập để dự đoán cho từng pixel. "
  "U-Net [1] mở rộng ý tưởng này thành kiến trúc đối xứng: <b>encoder</b> lặp lại khối hai tích chập 3×3 và max-pooling "
  "để giảm độ phân giải, tăng số kênh và thu ngữ cảnh rộng; <b>bottleneck</b> mã hóa thông tin ngữ nghĩa ở độ phân giải thấp "
  "nhất; <b>decoder</b> tăng mẫu dần về kích thước gốc. <b>Skip connection</b> nối feature map của encoder vào decoder cùng "
  "mức, bù lại chi tiết không gian bị mất khi pooling — yếu tố quyết định để vẽ đúng đường biên. "
  "BatchNorm [13] được chèn sau mỗi tích chập để ổn định huấn luyện.")
H("2.2. Các phương pháp tăng mẫu và checkerboard artifact", H2)
P("<b>Transposed convolution</b> học trực tiếp phép tăng mẫu. Khi kích thước kernel không chia hết cho stride, các vùng "
  "đóng góp chồng lấp không đều tạo hoa văn bàn cờ (checkerboard) [4]; ngay cả khi kernel = stride = 2, mỗi vị trí trong "
  "khối 2×2 đầu ra dùng một bộ trọng số riêng nên vẫn có thể sinh dao động chu kỳ 2 pixel. "
  "<b>Bilinear + conv</b> nội suy cố định rồi mới học tích chập 3×3, được [4] khuyến nghị để tránh artifact. "
  "<b>Max-unpooling</b> (SegNet [5]) đặt giá trị về đúng vị trí cực đại đã ghi nhớ khi pooling, các vị trí khác bằng 0, "
  "nên đầu ra thưa và phụ thuộc mạnh vào các tầng tích chập sau đó để lấp đầy.")
H("2.3. Hàm mất mát cho phân đoạn mất cân bằng", H2)
P("Gọi <i>p</i><sub>i</sub> là xác suất dự đoán và <i>g</i><sub>i</sub> (0 hoặc 1) là nhãn của pixel <i>i</i>. "
  "<b>BCE</b> lấy trung bình −[<i>g</i> log <i>p</i> + (1−<i>g</i>) log(1−<i>p</i>)] trên mọi pixel, nên bị lớp nền chi phối. "
  "<b>Weighted BCE</b> nhân số hạng dương với <i>w</i><sub>+</sub> = N<sub>nền</sub>/N<sub>polyp</sub> để cân bằng lại. "
  "<b>Focal loss</b> [7] nhân thêm α<sub>t</sub>(1−<i>p</i><sub>t</sub>)<super>γ</super> để giảm trọng số pixel dễ. "
  "Các hàm theo vùng tối ưu trực tiếp độ chồng lấp và ít nhạy với tỷ lệ lớp [6, 15]:")
story.append(Paragraph("L<sub>Dice</sub> = 1 − (2Σ<i>p</i><sub>i</sub><i>g</i><sub>i</sub> + ε) / (Σ<i>p</i><sub>i</sub> + Σ<i>g</i><sub>i</sub> + ε),"
                       "&nbsp;&nbsp;&nbsp; L<sub>Tversky</sub> = 1 − (TP + ε) / (TP + α·FP + β·FN + ε)", EQ))
P("với TP = Σ<i>p</i><sub>i</sub><i>g</i><sub>i</sub>, FP = Σ<i>p</i><sub>i</sub>(1−<i>g</i><sub>i</sub>), "
  "FN = Σ(1−<i>p</i><sub>i</sub>)<i>g</i><sub>i</sub>. Tversky [8] với β > α phạt bỏ sót nặng hơn báo nhầm, nhằm tăng recall; "
  "Dice là trường hợp α = β = 0.5. <b>BCE + Dice</b> kết hợp tín hiệu gradient ổn định của BCE với mục tiêu chồng lấp của Dice.")
H("2.4. Độ đo đánh giá", H2)
P("Mọi metric được tính từ tổng TP, FP, FN, TN trên <i>toàn bộ</i> tập (không lấy trung bình theo batch), ngưỡng 0.5: "
  "IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN), precision = TP/(TP+FP), recall = TP/(TP+FN). Accuracy pixel gần như "
  "luôn cao (~95%) vì nền chiếm đa số nên không dùng để so sánh. <b>Boundary accuracy</b> là tỷ lệ pixel đúng trong dải "
  "rộng ±2 pixel quanh biên mask thật (tính bằng hiệu max-pool và min-pool 5×5), phản ánh chất lượng đường viền.")
H("2.5. Kỹ thuật nâng cao", H2)
P("<b>Học chuyển giao</b>: encoder ResNet-34 [9] tiền huấn luyện trên ImageNet [14] cung cấp đặc trưng tổng quát, "
  "hữu ích khi dữ liệu y tế ít. <b>Attention gate</b> [10] tính hệ số α = σ(ψ<super>T</super>ReLU(W<sub>x</sub>x + "
  "W<sub>g</sub>g)) cho từng pixel của skip feature <i>x</i> dựa trên tín hiệu decoder <i>g</i>, để làm mờ vùng không liên quan. "
  "<b>Test-time augmentation</b> [16] lấy trung bình dự đoán trên các phiên bản biến đổi của ảnh rồi đảo ngược phép biến đổi.")

# =====================================================================
# 3. Dữ liệu
# =====================================================================
H("3. Dữ liệu")
P("Nhóm sử dụng <b>Kvasir-SEG</b> [3]: 1.000 ảnh nội soi đại tràng RGB kèm mask polyp do chuyên gia gán nhãn, lấy từ "
  "thư mục Google Drive của môn học. Kích thước ảnh không đồng nhất, từ 332×352 đến 1920×1072 (trung bình 625×545). "
  "Gói kèm <i>sessile-main-Kvasir-SEG</i> gồm 196 ảnh polyp dạng dẹt (sessile) <b>trùng</b> với ảnh trong Kvasir-SEG, "
  "nên nhóm không ghép thêm (tránh rò rỉ giữa các tập) mà chỉ dùng như nhãn phụ để kiểm tra phân bố.")
P("<b>Tiền xử lý.</b> Mask lưu dạng JPEG nên có nhiều mức xám do nén; mask được chuyển sang ảnh xám và nhị phân hóa với ngưỡng 127. "
  "Ảnh được đưa về 256×256 bằng nội suy bilinear, mask bằng nearest-neighbor để giữ nhãn 0/1; giá trị pixel ở thang [0,1]. "
  "Tăng cường dữ liệu chỉ áp dụng cho tập train: lật ngang, lật dọc (xác suất 0.5), xoay bội số 90°, áp dụng đồng thời "
  "cho ảnh và mask; thay đổi độ sáng và độ tương phản ±15% chỉ cho ảnh.")
P("<b>Thống kê và chia tập.</b> Tỷ lệ pixel polyp trung bình là 15.39%, trung vị 11.40%, và 200/1.000 ảnh có polyp "
  "chiếm dưới 5% diện tích (Hình 1a). Trên tập train, tỷ lệ nền/polyp là 5.48 — đây cũng là <i>w</i><sub>+</sub> của "
  "Weighted BCE. Dữ liệu được chia 800/100/100 bằng <font face='TNR'>train_test_split</font> phân tầng theo 5 khoảng "
  "(quintile) của tỷ lệ polyp, seed 42, và lưu thành CSV để mọi thí nghiệm dùng chung (Bảng 1, Hình 1b).")
table([["Tập", "Số ảnh", "Tỷ lệ polyp TB", "Số ảnh sessile"],
       ["Train", "800", "15.42%", "160"], ["Validation", "100", "15.60%", "17"], ["Test", "100", "14.93%", "19"]],
      "Chia tập dữ liệu (phân tầng theo tỷ lệ diện tích polyp, seed 42).",
      col_widths=[3.2 * cm, 2.4 * cm, 3.4 * cm, 3.2 * cm])
figure(FIG / "fig_data.png", "(a) Phân bố tỷ lệ diện tích polyp trên 1.000 ảnh, đường đứt là trung bình; "
       "(b) phân bố tích lũy của ba tập gần như trùng nhau, cho thấy phép chia phân tầng giữ được cấu trúc kích thước polyp.")

# =====================================================================
# 4. Phương pháp
# =====================================================================
H("4. Phương pháp")
H("4.1. Kiến trúc U-Net tự cài", H2)
P("Mô hình được viết từ đầu bằng PyTorch với số kênh cơ sở 32 (Bảng 2). Khối <b>DoubleConv</b> gồm hai lần "
  "Conv 3×3 (không bias) – BatchNorm – ReLU. Encoder có bốn mức, mỗi mức DoubleConv rồi MaxPool 2×2 (lưu chỉ số để dùng cho "
  "unpooling). Ở decoder, mỗi mức tăng mẫu ×2, nối (concatenate) với skip feature cùng mức rồi qua DoubleConv. "
  "Tầng cuối Conv 1×1 trả về <b>một logit</b> cho mỗi pixel; sigmoid chỉ dùng trong loss và lúc đánh giá.")
table([["Thành phần", "Kênh ra", "Độ phân giải", "Ghi chú"],
       ["enc1 – enc4", "32, 64, 128, 256", "256 → 32", "DoubleConv, sau mỗi mức MaxPool 2×2"],
       ["Bottleneck", "512", "16×16", "DoubleConv"],
       ["up4…up1 + dec4…dec1", "256, 128, 64, 32", "32 → 256", "UpSampler ×2, concat skip, DoubleConv"],
       ["Head", "1", "256×256", "Conv 1×1, logit"]],
      "Cấu trúc U-Net tự cài (ảnh vào 3×256×256, base = 32).",
      col_widths=[3.9 * cm, 3.0 * cm, 2.6 * cm, 6.8 * cm])
P("Lớp <b>UpSampler</b> có ba chế độ: (a) <i>transpose</i> — ConvTranspose2d kernel 2, stride 2; (b) <i>bilinear</i> — "
  "nội suy bilinear về đúng kích thước skip rồi Conv 3×3; (c) <i>unpool</i> — Conv 1×1 giảm kênh rồi MaxUnpool2d với chỉ số "
  "pooling của encoder. Số tham số tương ứng là 7.76M, 8.63M và 7.24M. "
  "<b>Ablation skip</b> được cài bằng hệ số cổng (g<sub>4</sub>, g<sub>3</sub>, g<sub>2</sub>, g<sub>1</sub>) nhân vào skip "
  "feature trước khi concat: <i>full</i> = (1,1,1,1), <i>half</i> = (0,0,1,1) giữ hai skip độ phân giải cao nhất (enc1, enc2), "
  "<i>none</i> = (0,0,0,0). Cách này giữ nguyên kiến trúc và số tham số giữa ba chế độ, nên khác biệt chỉ đến từ thông tin skip.")
H("4.2. Hàm mất mát và siêu tham số", H2)
P("Sáu hàm mất mát được cài theo mục 2.3 với tham số: Weighted BCE <i>w</i><sub>+</sub> = 5.4821 (tính trên train); "
  "Focal α = 0.75, γ = 2; Tversky α = 0.3, β = 0.7; Dice và Tversky dùng ε = 1 và cộng dồn theo cả batch. "
  "Các siêu tham số huấn luyện được giữ cố định cho mọi thí nghiệm (Bảng 3).")
table([["Siêu tham số", "Giá trị", "Siêu tham số", "Giá trị"],
       ["Optimizer", "AdamW [11], weight decay 1e-4", "Số epoch", "40 (100 bước/epoch)"],
       ["Learning rate", "OneCycleLR [12], max 1e-3", "Batch size", "8"],
       ["Mixed precision", "AMP float16 [17] trên GPU", "Kích thước ảnh", "256×256"],
       ["Seed", "42 (Python, NumPy, PyTorch)", "Chọn checkpoint", "Val Dice cao nhất"]],
      "Siêu tham số huấn luyện chung cho mọi thí nghiệm.",
      col_widths=[3.0 * cm, 5.4 * cm, 3.1 * cm, 4.8 * cm], align_left_cols=(0, 2))
H("4.3. Quy trình thực nghiệm", H2)
P("Trước khi train dài, nhóm chạy <b>sanity check</b>: U-Net nhỏ (base 16) học thuộc 8 ảnh train trong 300 bước và đạt "
  "Dice 0.991, xác nhận pipeline dữ liệu, loss và metric không có lỗi. Các thí nghiệm sau đó tiến hành theo trình tự tham lam "
  "(greedy), mỗi bước chỉ thay một yếu tố:")
B(["<b>Thí nghiệm A – loss:</b> U-Net transpose, full skip; thay lần lượt 6 hàm mất mát → chọn <i>BEST_LOSS</i> theo val Dice.",
   "<b>Thí nghiệm B – upsampling:</b> giữ <i>BEST_LOSS</i>, so sánh transpose / bilinear / unpool → chọn <i>BEST_UP_MODE</i>.",
   "<b>Thí nghiệm C – skip:</b> giữ hai lựa chọn trên, so sánh full / half / none.",
   "<b>Chốt mô hình</b> có val Dice cao nhất trong 10 run, rồi mới đánh giá test <i>một lần</i>, trực quan hóa và thử TTA "
   "(trung bình xác suất của ảnh gốc, lật ngang và lật dọc).",
   "<b>Phần nâng cao:</b> dùng cùng pipeline, loss BCE và bilinear upsampling, train ResNet-34 U-Net (ImageNet / ngẫu nhiên) và "
   "Attention U-Net; test chỉ báo cáo bổ sung, không dùng để chọn lại mô hình."])
P("ResNet-34 U-Net dùng stem và layer1–4 của torchvision làm encoder (kênh 64/64/128/256/512 ở độ phân giải 1/2 tới 1/32), "
  "decoder năm mức tự viết bằng UpSampler bilinear và DoubleConv; ảnh được chuẩn hóa theo mean/std ImageNet bên trong "
  "<i>forward</i>. Attention U-Net giữ nguyên U-Net tự cài và thêm attention gate trên cả bốn skip, chỉ tăng 88 nghìn tham số. "
  "Thí nghiệm A–C chạy trên Google Colab (Tesla T4, 7–9 phút/run); phần nâng cao chạy trên RTX A2000 Laptop (14–17 phút/run). "
  "Notebook chính được chạy lại trên máy local và cho đúng test Dice 0.79547 như trên Colab, xác nhận khả năng tái lập.")

# =====================================================================
# 5. Thí nghiệm và kết quả
# =====================================================================
H("5. Thí nghiệm và kết quả")
H("5.1. Thí nghiệm A – so sánh hàm mất mát", H2)
order = ["bce", "bce_dice", "dice", "focal", "weighted_bce", "tversky"]
LBL = {"bce": "BCE", "bce_dice": "BCE + Dice", "dice": "Dice", "focal": "Focal", "weighted_bce": "Weighted BCE",
       "tversky": "Tversky"}
rows = [["Loss", "IoU", "Dice", "Precision", "Recall", "Boundary acc.", "Epoch tốt nhất", "Std Dice 5 epoch cuối"]]
for l in order:
    r = lc.loc[l]; run = f"loss_{l}_full"
    rows.append([LBL[l], f4(r.val_iou), f4(r.val_dice), f4(r.val_precision), f4(r.val_recall),
                 f4(r.val_boundary_accuracy), int(log.loc[run].best_epoch), f"{stats['last5_std'][run]:.4f}"])
table(rows, "Kết quả trên validation của 6 hàm mất mát (U-Net, transposed conv, full skip, 40 epoch).",
      col_widths=[2.6 * cm, 1.6 * cm, 1.6 * cm, 1.8 * cm, 1.6 * cm, 2.0 * cm, 2.0 * cm, 2.9 * cm], bold_rows=(1,))
P("Bảng 4 cho thấy <b>BCE đạt Dice (0.8400) và IoU (0.7241) cao nhất</b>, sát sau là BCE + Dice (0.8370). Hai hàm thuần "
  "theo vùng (Dice, Tversky) và hai hàm tái cân bằng lớp (Weighted BCE, Focal) đều kém hơn 0.03–0.05 Dice. "
  "Nhóm hàm tái cân bằng thể hiện rõ đánh đổi precision–recall (Hình 3): Weighted BCE có recall cao nhất (0.9011) nhưng "
  "precision thấp nhất (0.7157); Focal tương tự (recall 0.8806, precision 0.7540). Đáng chú ý, Tversky dù đặt β > α "
  "lại không cho recall cao hơn BCE (0.8122 so với 0.8274). Đường cong học (Hình 2) cho thấy Weighted BCE, Focal và Tversky "
  "dao động mạnh hơn ở cuối quá trình (độ lệch chuẩn Dice 5 epoch cuối 0.009–0.012, gấp 4–5 lần BCE).")
figure(FIG / "fig_loss_curves.png", "(a) Val Dice theo epoch của 6 hàm mất mát; (b) hiệu recall − precision: Weighted BCE và "
       "Focal luôn nằm phía trên 0 (thiên về recall), BCE và BCE + Dice hội tụ quanh 0.")
figure(FIG / "fig_loss_pr.png", "Vị trí của 6 hàm mất mát trên mặt phẳng precision–recall (validation).", width_frac=0.55)

H("5.2. Thí nghiệm B – so sánh cách tăng mẫu", H2)
rows = [["Upsampling", "IoU", "Dice", "Prec.", "Recall", "Bound.", "Tham số", "Phút train (T4)", "Tỷ số đỉnh 2 px"]]
UPL = {"bilinear": "Bilinear + conv", "transpose": "Transposed conv", "unpool": "Max-unpooling"}
UPK = {"bilinear": "Bilinear + conv", "transpose": "Transposed conv", "unpool": "Max-unpooling"}
for m in ["bilinear", "transpose", "unpool"]:
    r = upc.loc[m]
    rows.append([UPL[m], f4(r.val_iou), f4(r.val_dice), f4(r.val_precision), f4(r.val_recall),
                 f4(r.val_boundary_accuracy), f"{r.parameters/1e6:.2f}M", f"{r.elapsed_seconds/60:.1f}",
                 f"{stats['checkerboard_peak_ratio'][UPK[m]]:.1f}"])
table(rows, "So sánh ba cách tăng mẫu (loss BCE, full skip) trên validation. Cột cuối: tỷ số năng lượng phổ của logit "
      "tại tần số chu kỳ 2 pixel so với các tần số lân cận (≈1 nghĩa là không có dao động tuần hoàn).",
      col_widths=[3.0 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm], bold_rows=(1,))
P("Ba cách tăng mẫu cho Dice rất sát nhau (0.8376–0.8408, Bảng 5); bilinear + conv cao nhất nên được chọn theo quy tắc "
  "validation, nhưng chênh lệch so với transposed conv chỉ 0.0008 Dice — nhỏ hơn mức dao động giữa các epoch cuối "
  "của cùng một run (~0.0025). Khác biệt rõ hơn nằm ở <b>hình thái lỗi</b>: bilinear có precision cao nhất (0.8994) nhưng "
  "recall và boundary accuracy thấp hơn hai phương án còn lại, tức mask gọn và “thận trọng” hơn.")
P("<b>Checkerboard artifact.</b> Để kiểm tra, nhóm lấy logit của 100 ảnh validation, lọc thông cao bằng toán tử Laplace, "
  "rồi so năng lượng phổ tại tần số Nyquist (chu kỳ 2 pixel) với các tần số lân cận. Transposed conv và max-unpooling có "
  "tỷ số lần lượt <b>5.5</b> và <b>6.2</b>, trong khi bilinear chỉ <b>1.0</b>. Hình 4 cho thấy hoa văn lưới 2×2 hiện rõ "
  "ở vùng nền của transposed conv và đặc biệt max-unpooling (do 3/4 vị trí đầu ra ban đầu bằng 0). Sau khi lấy ngưỡng 0.5, "
  "artifact này phần lớn bị che vì logit ở vùng nền rất âm, nhưng vẫn biểu hiện thành các đốm lấm tấm ở vùng xác suất gần "
  "ngưỡng (Hình 7, cột transposed conv và unpool).")
figure(FIG / "fig_checkerboard.png", "Logit phóng to vùng 64×64 pixel (hàng trên) và ảnh sau lọc thông cao (hàng dưới) của "
       "ba cách tăng mẫu trên cùng một ảnh validation. Lưới chu kỳ 2 pixel xuất hiện ở transposed conv và max-unpooling, "
       "không có ở bilinear + conv.")

H("5.3. Thí nghiệm C – ablation skip connection", H2)
rows = [["Skip", "IoU", "Dice", "Prec.", "Recall", "Bound.", "Dice/ảnh polyp nhỏ", "polyp vừa", "polyp lớn"]]
sb = stats["skip_by_size"]
for m, k in [("full", "Full"), ("half", "Half"), ("none", "None")]:
    r = skc.loc[m]
    rows.append([k, f4(r.val_iou), f4(r.val_dice), f4(r.val_precision), f4(r.val_recall), f4(r.val_boundary_accuracy),
                 f3(sb["Nhỏ"][k]), f3(sb["Vừa"][k]), f3(sb["Lớn"][k])])
b = stats["val_size_bins_fg_pct"]
table(rows, f"Ablation skip connection (BCE, bilinear) trên validation. Ba cột cuối là Dice trung bình theo ảnh, chia theo "
      f"tam phân vị diện tích polyp: nhỏ {b[0]:.1f}–{b[1]:.1f}%, vừa {b[1]:.1f}–{b[2]:.1f}%, lớn {b[2]:.1f}–{b[3]:.1f}%.",
      col_widths=[1.4 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 2.6 * cm, 1.8 * cm, 1.8 * cm], bold_rows=(1,))
P("Bỏ dần skip connection làm Dice giảm đơn điệu: full 0.8408 → half 0.8352 → none 0.8319 (Bảng 6). Ảnh hưởng tổng thể "
  "nhỏ, nhưng tập trung đúng vào hai nơi cần thông tin độ phân giải cao. Thứ nhất, <b>boundary accuracy</b> của mô hình "
  "không skip giảm mạnh còn 0.6439 (−0.047 so với full), trong khi half — vẫn giữ hai skip độ phân giải cao nhất — "
  "không bị giảm (0.6980). Thứ hai, với <b>polyp nhỏ</b>, Dice theo ảnh giảm từ 0.822 (full) xuống 0.807 (half) và 0.786 (none), "
  "tức −3.6 điểm; polyp vừa giảm 1.9 điểm; còn polyp lớn thì không bị ảnh hưởng (half và none thậm chí nhỉnh hơn full) "
  "vì hình dạng khối lớn đã được mã hóa đủ ở bottleneck (Hình 5).")
figure(FIG / "fig_skip_size.png", "Dice trung bình theo ảnh trên validation theo kích thước polyp và chế độ skip: "
       "bỏ skip ảnh hưởng mạnh nhất tới polyp nhỏ.", width_frac=0.55)

H("5.4. Mô hình chính thức trên tập test", H2)
P("Trong 10 run, <b>U-Net + BCE + bilinear + full skip</b> (<i>up_bilinear_bce_full</i>) có val Dice cao nhất và được "
  "chốt làm mô hình chính thức trước khi mở tập test. Kết quả test (Bảng 7) thấp hơn validation khoảng 0.045 Dice; "
  "precision cao hơn recall rõ rệt, nghĩa là lỗi chủ yếu là <b>bỏ sót</b> vùng polyp. TTA với lật ngang/dọc tăng Dice thêm "
  "0.010 (chủ yếu nhờ precision tăng) với chi phí suy luận gấp 3 lần.")
table([["Tập", "IoU", "Dice", "Precision", "Recall", "Accuracy", "Boundary"],
       ["Validation", "0.7254", "0.8408", "0.8994", "0.7894", "0.9534", "0.6906"],
       ["Test", f4(final["iou"]), f4(final["dice"]), f4(final["precision"]), f4(final["recall"]),
        f4(final["accuracy"]), f4(final["boundary_accuracy"])],
       ["Test + TTA", "0.6747", "0.8058", "0.8851", "0.7395", "0.9468", "–"]],
      "Kết quả của mô hình chính thức up_bilinear_bce_full.",
      col_widths=[2.8 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm])

H("5.5. Phần nâng cao: ResNet-34 encoder, Attention U-Net và TTA", H2)
ADV = [("adv_resnet34_pretrained_bce_full", "ResNet-34 U-Net (ImageNet)"),
       ("adv_attention_unet_bce_full", "Attention U-Net"),
       ("adv_resnet34_scratch_bce_full", "ResNet-34 U-Net (ngẫu nhiên)"),
       ("up_bilinear_bce_full", "U-Net tự cài (mốc)")]
rows = [["Mô hình", "Val Dice", "Δ val Dice", "Test IoU", "Test Dice", "Test Prec.", "Test Recall", "Test biên",
         "Test Dice + TTA", "Tham số", "ms/ ảnh"]]
for run, name in ADV:
    v, t = advv.loc[run], advt.loc[run]
    rows.append([name, f3(v.val_dice), f"{v.delta_dice_vs_baseline:+.3f}", f3(t.test_iou), f3(t.test_dice),
                 f3(t.test_precision), f3(t.test_recall), f3(t.test_boundary_accuracy), f3(t.test_tta_dice),
                 f"{v.parameters/1e6:.1f}M", f"{t.ms_per_image:.1f}"])
table(rows, "So sánh phần nâng cao (BCE, bilinear, 40 epoch, cùng split và seed). Thời gian suy luận đo trên RTX A2000, "
      "batch 1, ảnh 256×256.",
      col_widths=[3.2 * cm, 1.15 * cm, 1.4 * cm, 1.15 * cm, 1.15 * cm, 1.2 * cm, 1.25 * cm, 1.2 * cm, 1.4 * cm, 1.35 * cm, 1.0 * cm],
      bold_rows=(1,), fs=9.0)
P("ResNet-34 tiền huấn luyện là mô hình tốt nhất trên mọi chỉ số chính: val Dice 0.8830 (+0.042 so với mốc), test Dice 0.8474 "
  "(+0.052) và 0.8528 khi dùng TTA, đồng thời là mô hình duy nhất có recall cân bằng với precision (0.854/0.841). Đổi lại số "
  "tham số gấp 2.9 lần và thời gian suy luận tăng 16% (11.0 so với 9.5 ms/ảnh). Bản ResNet-34 khởi tạo ngẫu nhiên — cùng "
  "kiến trúc, cùng số tham số — chỉ ngang mốc trên validation (+0.001). Attention U-Net tăng nhẹ (+0.007 val, +0.026 test, "
  "recall tăng từ 0.735 lên 0.791) với chi phí rất nhỏ. Hình 6 cho thấy bản tiền huấn luyện hội tụ nhanh hơn hẳn và ổn định "
  "nhất (độ lệch chuẩn Dice 5 epoch cuối 0.0007).")
figure(FIG / "fig_adv_curves.png", "Val Dice theo epoch của các mô hình phần nâng cao.", width_frac=0.55)

H("5.6. So sánh trực quan", H2)
P("Hình 7 trình bày 10 ảnh test cố định, lấy mẫu đều theo diện tích polyp từ nhỏ nhất đến lớn nhất, với ba cấu hình tốt nhất "
  "theo validation (bilinear-BCE, transpose-BCE, unpool-BCE) và cấu hình tệ nhất (Tversky). Các ảnh polyp vừa (hàng 2–7) "
  "được cả bốn mô hình phân đoạn gần như trùng mask thật. Khác biệt nằm ở hai đầu phân bố: polyp cực nhỏ ở hàng 1 bị "
  "mô hình tốt nhất bỏ sót hoàn toàn, còn transpose và unpool báo nhầm vùng khác, Tversky tô cả một khối lớn sai; polyp lớn, "
  "dẹt ở hàng 10 khiến mọi mô hình thất bại. Mask của unpool và transpose lấm tấm hơn ở biên (hàng 8–9), phù hợp với phân "
  "tích checkerboard. Bộ ảnh tương ứng của phần nâng cao nằm ở Phụ lục D.")
from PIL import Image as _PI
_q = _PI.open(FIG / "fig_qual_main.jpg")
_q.crop((0, 0, _q.width, _q.height // 2)).save(FIG / "fig_qual_main_a.jpg", quality=90)
_q.crop((0, _q.height // 2, _q.width, _q.height)).save(FIG / "fig_qual_main_b.jpg", quality=90)
figure(FIG / "fig_qual_main_a.jpg", "(hàng 1–5) 10 ảnh test cố định: ảnh gốc, mask thật, dự đoán của 3 cấu hình tốt nhất "
       "(up_bilinear_bce, loss_bce [transpose], up_unpool_bce) và cấu hình tệ nhất (loss_tversky).")
fig_no[0] -= 1
figure(FIG / "fig_qual_main_b.jpg", "(tiếp, hàng 6–10) Polyp lớn dần; hàng 10 là ca khó nhất với mọi cấu hình.")

# =====================================================================
# 6. Phân tích và thảo luận
# =====================================================================
H("6. Phân tích và thảo luận")
H("6.1. Vì sao BCE thắng các hàm mất mát “chuyên cho mất cân bằng”?", H2)
P("Kết quả trái với kỳ vọng phổ biến rằng Dice/Tversky/Focal tốt hơn BCE trên dữ liệu mất cân bằng. Nhóm cho rằng có ba "
  "nguyên nhân. (1) Mức mất cân bằng của Kvasir-SEG chỉ là trung bình (~1:5.5), không cực đoan như phân đoạn tổn thương nhỏ "
  "trong ảnh 3D, nên BCE vẫn nhận đủ tín hiệu từ pixel polyp. (2) Metric được đánh giá ở ngưỡng cố định 0.5. Weighted BCE và "
  "Focal (với α = 0.75) dịch chuyển xác suất dự đoán lên phía lớp dương, nên ở ngưỡng 0.5 mô hình báo nhầm nhiều hơn — "
  "recall tăng nhưng precision giảm mạnh hơn, khiến Dice thấp hơn. Đây là đánh đổi có chủ đích, phù hợp nếu ứng dụng ưu "
  "tiên không bỏ sót (sàng lọc), nhưng không tối ưu Dice. (3) Dice và Tversky được tính trên cả batch 8 ảnh nên gradient phụ "
  "thuộc tổng diện tích polyp trong batch; với batch nhỏ, các ảnh polyp lớn chi phối và mục tiêu dao động theo thành phần "
  "batch, thể hiện ở đường cong không ổn định (Hình 2) và recall của Tversky không tăng như lý thuyết. "
  "BCE + Dice gần bằng BCE vì thành phần BCE giữ cho gradient ổn định. Theo khảo sát [15], các hàm kết hợp và hàm theo "
  "phân phối thường bền vững nhất giữa các bộ dữ liệu, phù hợp với quan sát này.")
H("6.2. Upsampling, checkerboard và skip connection", H2)
P("Với decoder có DoubleConv phía sau mỗi bước tăng mẫu, cả ba cách tăng mẫu đều đạt Dice tương đương; tác động chính "
  "của lựa chọn này là <b>tính trơn</b> của bản đồ xác suất. Transposed conv và max-unpooling tạo dao động chu kỳ 2 pixel "
  "đo được (tỷ số phổ 5.5–6.2), làm xuất hiện đốm nhiễu ở vùng xác suất gần ngưỡng; bilinear + conv loại bỏ hoàn toàn hiện "
  "tượng này với chi phí thêm 11% tham số và khoảng 20% thời gian train. "
  "Về skip connection, ablation xác nhận vai trò của thông tin độ phân giải cao: thiếu skip, decoder phải khôi phục chi tiết "
  "chỉ từ bản đồ 16×16, đủ cho vị trí và hình dạng thô của polyp lớn nhưng không đủ cho đường biên và polyp nhỏ (biên giảm "
  "0.047, polyp nhỏ giảm 3.6 điểm Dice). Mức giảm Dice tổng thể nhỏ (0.009) vì Dice cộng theo pixel bị polyp lớn chi phối, "
  "nhắc rằng cần phân tích theo nhóm kích thước thay vì chỉ nhìn một con số.")
H("6.3. Phân tích lỗi", H2)
P("Hình 8 phân rã lỗi của mô hình chính thức thành TP (xanh lá), FP (đỏ), FN (xanh dương). Ở polyp nhỏ (2.6%), mô hình "
  "định vị đúng nhưng có thêm vùng FP trên nếp niêm mạc có màu tương tự. Ở polyp vừa, lỗi chỉ là viền mỏng ở biên — "
  "đúng với boundary accuracy chỉ ~0.67–0.69 dù Dice cao. Ở polyp lớn và dẹt (37.3%), mô hình bỏ sót gần một nửa tổn thương "
  "do bề mặt polyp gần như cùng màu và kết cấu với niêm mạc. Đây là ba dạng lỗi chính: (i) bỏ sót polyp rất nhỏ hoặc dẹt "
  "(giải thích recall test chỉ 0.735), (ii) báo nhầm trên nếp gấp, bọt khí và vùng phản xạ ánh sáng, (iii) sai lệch biên vài "
  "pixel. Học chuyển giao giải quyết tốt nhất dạng lỗi (i): ResNet-34 tiền huấn luyện là mô hình duy nhất bắt được polyp "
  "cực nhỏ và khoanh được polyp lớn dẹt (Phụ lục D), và tăng recall test lên 0.854.")
figure(FIG / "fig_error_map.png", "Bản đồ lỗi của mô hình chính thức trên 4 ảnh test với diện tích polyp tăng dần "
       "(xanh lá: TP, đỏ: FP, xanh dương: FN).", width_frac=0.72)
H("6.4. Phần nâng cao", H2)
P("So sánh cặp ResNet-34 tiền huấn luyện và khởi tạo ngẫu nhiên cho thấy toàn bộ mức cải thiện (+0.042 val Dice) đến từ "
  "<b>trọng số ImageNet</b>, không phải từ encoder sâu hơn hay nhiều tham số hơn: với chỉ 800 ảnh train, đặc trưng cạnh, kết "
  "cấu và màu học sẵn giúp mô hình tổng quát tốt hơn và hội tụ nhanh hơn. Attention gate cho mức tăng nhỏ; bản đồ α ở skip "
  "độ phân giải cao nhất (Phụ lục D) giống một bộ dò cạnh/kết cấu hơn là một “mặt nạ chú ý” khu trú vào polyp, và có giá trị "
  "cao ở vùng viền đen của ảnh. Vì vậy nhóm không khẳng định attention giúp mô hình “nhìn đúng chỗ”; mức tăng có thể đến từ "
  "khả năng điều chỉnh độ mạnh skip theo dữ liệu. TTA cải thiện ổn định 0.005–0.010 Dice cho mọi mô hình trừ ResNet-34 "
  "ngẫu nhiên, là cách rẻ nhất để tăng chất lượng nếu chấp nhận thời gian suy luận gấp 3.")
H("6.5. Hạn chế", H2)
B(["Mỗi cấu hình chỉ chạy <b>một seed</b> và một split. Nhiều khác biệt (upsampling ~0.001–0.003, attention +0.007) nhỏ hơn "
   "hoặc tương đương dao động giữa các epoch cuối, nên chưa thể kết luận có ý nghĩa thống kê.",
   "Tập validation và test chỉ có 100 ảnh; một vài ảnh khó (như hàng 1 và 10 trong Hình 7) có thể thay đổi metric đáng kể.",
   "Thí nghiệm tham lam (chọn loss trước rồi mới chọn upsampling) không xét tương tác giữa các yếu tố; tham số của Focal và "
   "Tversky, cũng như ngưỡng 0.5, chưa được tinh chỉnh.",
   "Phần nâng cao train trên GPU khác (RTX A2000) so với thí nghiệm chính (T4), nên thời gian train không so sánh trực tiếp được; "
   "chưa đánh giá trên bộ dữ liệu ngoài Kvasir-SEG (ví dụ CVC-ClinicDB) để kiểm tra khả năng tổng quát."])

# =====================================================================
# 7. Kết luận
# =====================================================================
H("7. Kết luận và hướng phát triển")
P("Nhóm đã tự cài U-Net và thực hiện đầy đủ các thí nghiệm bắt buộc trên Kvasir-SEG. Cấu hình tốt nhất theo validation là "
  "<b>BCE + bilinear upsampling + full skip</b>, đạt test IoU 0.660, Dice 0.795 (0.806 với TTA). Các kết luận chính: "
  "(1) trên mức mất cân bằng vừa phải của Kvasir-SEG, BCE và BCE + Dice tốt nhất về Dice, còn Weighted BCE/Focal đổi precision "
  "lấy recall; (2) ba cách tăng mẫu tương đương về Dice, nhưng transposed conv và max-unpooling tạo checkerboard đo được, bilinear "
  "thì không; (3) skip connection quan trọng nhất với đường biên và polyp nhỏ; (4) encoder ResNet-34 tiền huấn luyện nâng test "
  "Dice lên 0.847 (0.853 với TTA), và lợi ích này đến từ trọng số ImageNet chứ không từ kiến trúc.")
P("Hướng phát triển: chạy lại mỗi cấu hình với 3–5 seed để có khoảng tin cậy; tinh chỉnh ngưỡng quyết định và tham số "
  "Focal/Tversky trên validation; kết hợp encoder tiền huấn luyện với attention gate hoặc U-Net++; thử hàm mất mát nhận biết "
  "biên; và đánh giá chéo trên CVC-ClinicDB để kiểm tra khả năng tổng quát.")

# =====================================================================
# Tài liệu tham khảo
# =====================================================================
H("Tài liệu tham khảo")
refs = [
    "O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional networks for biomedical image segmentation. <i>MICCAI</i>, 2015.",
    "J. Long, E. Shelhamer, T. Darrell. Fully convolutional networks for semantic segmentation. <i>CVPR</i>, 2015.",
    "D. Jha, P. H. Smedsrud, M. A. Riegler, et al. Kvasir-SEG: A segmented polyp dataset. <i>MultiMedia Modeling (MMM)</i>, 2020.",
    "A. Odena, V. Dumoulin, C. Olah. Deconvolution and checkerboard artifacts. <i>Distill</i>, 2016.",
    "V. Badrinarayanan, A. Kendall, R. Cipolla. SegNet: A deep convolutional encoder-decoder architecture for image segmentation. "
    "<i>IEEE TPAMI</i>, 39(12), 2017.",
    "F. Milletari, N. Navab, S.-A. Ahmadi. V-Net: Fully convolutional neural networks for volumetric medical image segmentation. "
    "<i>3DV</i>, 2016.",
    "T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. Focal loss for dense object detection. <i>ICCV</i>, 2017.",
    "S. S. M. Salehi, D. Erdogmus, A. Gholipour. Tversky loss function for image segmentation using 3D fully convolutional deep "
    "networks. <i>MLMI Workshop, MICCAI</i>, 2017.",
    "K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. <i>CVPR</i>, 2016.",
    "O. Oktay, J. Schlemper, L. Le Folgoc, et al. Attention U-Net: Learning where to look for the pancreas. <i>MIDL</i>, 2018.",
    "I. Loshchilov, F. Hutter. Decoupled weight decay regularization. <i>ICLR</i>, 2019.",
    "L. N. Smith, N. Topin. Super-convergence: Very fast training of neural networks using large learning rates. "
    "<i>Proc. SPIE 11006</i>, 2019.",
    "S. Ioffe, C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. "
    "<i>ICML</i>, 2015.",
    "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. ImageNet: A large-scale hierarchical image database. <i>CVPR</i>, 2009.",
    "J. Ma, J. Chen, M. Ng, et al. Loss odyssey in medical image segmentation. <i>Medical Image Analysis</i>, 71, 2021.",
    "G. Wang, W. Li, M. Aertsen, J. Deprest, S. Ourselin, T. Vercauteren. Aleatoric uncertainty estimation with test-time "
    "augmentation for medical image segmentation with convolutional neural networks. <i>Neurocomputing</i>, 338, 2019.",
    "P. Micikevicius, S. Narang, J. Alben, et al. Mixed precision training. <i>ICLR</i>, 2018.",
]
for i, r in enumerate(refs, 1):
    story.append(Paragraph(f"[{i}] {r}", REF))

# =====================================================================
# Phụ lục
# =====================================================================
story.append(PageBreak())
H("Phụ lục A. Bảng phân công công việc")
P("<i>(Nhóm điền tên, nhiệm vụ cụ thể và tỷ lệ đóng góp; tổng bằng 100%.)</i>")
pc = Table([[Paragraph("<b>Thành viên</b>", CELLC), Paragraph("<b>Mã học viên</b>", CELLC),
             Paragraph("<b>Nhiệm vụ</b>", CELLC), Paragraph("<b>Đóng góp</b>", CELLC)],
            ["", "", "", ""], ["", "", "", ""], ["", "", "", ""],
            [Paragraph("<b>Tổng</b>", CELLC), "", "", Paragraph("<b>100%</b>", CELLC)]],
           colWidths=[4 * cm, 2.8 * cm, 7.2 * cm, 2.3 * cm], rowHeights=[0.7 * cm] + [1.6 * cm] * 3 + [0.7 * cm])
pc.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTNAME", (0, 0), (-1, -1), "TNR"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5"))]))
story.append(pc)

H("Phụ lục B. Khai báo sử dụng công cụ AI")
P("<i>(Nhóm rà soát và bổ sung cho đúng thực tế.)</i>")
B(["<b>Claude (Anthropic), qua Claude Code:</b> cài đặt môi trường trên máy local; chỉnh notebook để chạy ngoài Colab "
   "(đường dẫn tương đối, số worker của DataLoader trên Windows, đọc lại split có sẵn); viết notebook phần nâng cao "
   "(ResNet-34 U-Net, Attention U-Net, so sánh và TTA); viết README, requirements.txt, script sinh nhật ký thí nghiệm, "
   "script sinh hình và bản nháp báo cáo này.",
   "Các bảng kết quả trong báo cáo được sinh tự động từ file kết quả của notebook (Project/*.csv, "
   "Project/runs/*/summary.json, experiment_log.csv); các con số trích trong phần diễn giải được đối chiếu với các file đó. "
   "Nhóm chịu trách nhiệm về mã nguồn và đã kiểm tra lại kết quả."])

story.append(PageBreak())
H("Phụ lục C. Tóm tắt nhật ký thí nghiệm")
P("Nhật ký đầy đủ (38 cột: thời điểm, môi trường, toàn bộ cấu hình, seed, metric, thời gian, đường dẫn checkpoint) nằm trong "
  "<i>experiment_log.csv</i>. Bảng dưới trích các cột chính; mọi run dùng seed 42, 40 epoch, batch 8, lr 1e-3.")
rows = [["#", "Run", "Hoàn thành", "Loss", "Up", "Skip", "Val Dice", "Best ep.", "Phút"]]
for run, r in log.iterrows():
    rows.append([int(r.stt), run.replace("_full", ""), r.hoan_thanh_luc, LBL[r.loss], r.up_mode, r.skip_mode,
                 f4(r.val_dice), int(r.best_epoch), f"{r.train_minutes:.1f}"])
table(rows, "Các lượt chạy chính thức (13 run). Run 1–10 chạy trên Colab Tesla T4, run 11–13 trên RTX A2000 Laptop.",
      col_widths=[0.8 * cm, 4.1 * cm, 2.8 * cm, 2.0 * cm, 1.8 * cm, 1.1 * cm, 1.4 * cm, 1.1 * cm, 1.1 * cm],
      align_left_cols=(1,), fs=8.6)
P("<b>Tái lập kết quả:</b> cài môi trường theo README.md và requirements.txt, đặt dữ liệu vào Project/DeepLearningAndApplications, "
  "rồi chạy lần lượt BTL_Nhom4_Detai5_Unet_YKhoa.ipynb và BTL_Nhom4_Detai5_NangCao.ipynb. Hình trong báo cáo được sinh bởi "
  "report/make_figures.py; bản PDF này được dựng bởi report/build_report.py.")

story.append(PageBreak())
H("Phụ lục D. Hình ảnh bổ sung")
figure(FIG / "fig_qual_adv.jpg", "10 ảnh test của phần nâng cao: ảnh gốc, mask thật, ResNet-34 tiền huấn luyện, Attention U-Net, "
       "ResNet-34 khởi tạo ngẫu nhiên và U-Net tự cài (mốc).", max_h=21.0 * cm)
figure(FIG / "fig_attention.png", "Hệ số attention α tại skip độ phân giải cao nhất (att1) của Attention U-Net trên 3 ảnh test.",
       width_frac=0.8)


# ---------- Header/footer ----------
def on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("TNR-I", 9)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.2 * cm, 1.2 * cm, "BTL Học sâu – Nhóm 4 – Đề tài 5: Phân đoạn ảnh y sinh với U-Net")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"Trang {doc.page - 1}")
    canvas.setStrokeColor(colors.HexColor("#BBBBBB")); canvas.setLineWidth(0.4)
    canvas.line(2.2 * cm, 1.55 * cm, A4[0] - 2.2 * cm, 1.55 * cm)
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.0 * cm,
                        bottomMargin=2.0 * cm, title="Phân đoạn ảnh y sinh với U-Net và so sánh các hàm mất mát",
                        author="Nhóm 4", subject="BTL Học sâu – Đề tài 5")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("Đã ghi", OUT)
