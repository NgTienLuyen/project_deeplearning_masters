# Chạy bên trong build_slides.py (exec) khi có cờ --short.
# Dựng 5 slide gộp, sắp 12 slide chính, chuyển phần còn lại thành phụ lục dự phòng sau trang cảm ơn.

TAG_MAIN = {1: "1 · TỔNG QUAN", 2: "2 · LIÊN QUAN", 3: "3 · PHƯƠNG PHÁP", 4: "4 · KẾT QUẢ", 5: "5–6 · THẢO LUẬN, KẾT LUẬN"}

# ---- ảnh 3 polyp xếp ngang ----
_src = PILImage.open(ASSETS / "samples.png")
_strip = PILImage.new("RGB", (3 * 256 + 2 * 10, 256), "white")
for _k in range(3):
    _strip.paste(_src.crop((0, _k * 266, 256, _k * 266 + 256)), (_k * 266, 0))
_strip.save(ASSETS / "samples_row.png")

# =====================================================================
# A. Bài toán + bốn câu hỏi nghiên cứu
# =====================================================================
sA = content("Bài toán và bốn câu hỏi nghiên cứu", TAG[1], "Vì sao phân đoạn polyp khó, và nhóm cần trả lời điều gì?",
             notes=("Bài toán: gán mỗi pixel là polyp hoặc nền. Ba khó khăn: kích thước rất khác nhau, biên mờ, mất cân "
                    "bằng lớp. Bốn câu hỏi: RQ1–RQ3 là yêu cầu bắt buộc trên U-Net tự cài, RQ4 là phần nâng cao."))
for k, (big, small) in enumerate([("1.000", "ảnh nội soi + mask"), ("15.4%", "diện tích là polyp"),
                                  ("20%", "ảnh polyp dưới 5%")]):
    stat_card(sA, 0.5 + k * 1.5, 1.1 + 0, 1.4, 1.05, big, small, big_size=20, small_size=11.5, fill=TINT,
              name=f"Số liệu {k+1}")
text(sA, 0.5, 2.3, 4.4, 1.6, [
    dict(text="Thách thức", size=15, bold=True, color=RED, space_after=2),
    dict(text="Polyp chiếm từ 0.5% tới 81% ảnh", size=13.5, bullet=True, space_after=1),
    dict(text="Biên mờ, màu gần giống niêm mạc", size=13.5, bullet=True, space_after=1),
    dict(text="Nền nhiều gấp 5.5 lần polyp; chỉ 1.000 ảnh", size=13.5, bullet=True)], name="Thách thức")
_, ph = fit_picture(sA, ASSETS / "samples_row.png", 5.1, 1.1, 4.4, 2.2, "Ảnh polyp", alt="Polyp nhỏ, vừa, lớn với viền mask")
for k, lab in enumerate(["nhỏ 2.5%", "vừa 12.2%", "lớn 42.0%"]):
    text(sA, 5.1 + k * 4.4 / 3, 1.1 + ph + 0.05, 4.4 / 3, 0.3, [dict(text="Polyp " + lab, size=12, color=GREY,
                                                                    align=PP_ALIGN.CENTER)])
for k, (rq, q, where) in enumerate(RQS):
    y = 3.95 + k * 0.73
    box(sA, 0.5, y, 9.0, 0.64, fill=PANEL if k < 3 else TINT, name=f"RQ {k+1}")
    badge(sA, 0.6, y + 0.08, rq, d=0.48, size=11, fill=RED if k < 3 else ORANGE)
    text(sA, 1.25, y, 6.15, 0.64, [dict(text=q, size=14, bold=True)], anchor=MSO_ANCHOR.MIDDLE)
    text(sA, 7.4, y, 1.95, 0.64, [dict(text=where, size=12.5, color=RED, align=PP_ALIGN.RIGHT)], anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# B. Phương pháp: loss, quy trình, nâng cao
# =====================================================================
sB = content("Hàm mất mát, quy trình và mô hình nâng cao", TAG[3], notes=(
    "Sáu hàm mất mát với tham số cố định, cùng thiết lập huấn luyện. Thí nghiệm theo trình tự A, B, C rồi chốt bằng "
    "val Dice. Phần nâng cao: ResNet-34 U-Net có bản khởi tạo ngẫu nhiên làm đối chứng, Attention U-Net và TTA."))
table(sB, 0.5, 1.05, 5.25, [1.4, 2.35, 1.5], [
    ["Hàm mất mát", "Ý tưởng", "Tham số"], ["BCE", "Trung bình theo pixel", "–"],
    ["Weighted BCE", "Tăng trọng số pixel polyp", "w+ = 5.48"], ["Dice", "Tối ưu độ chồng lấp", "ε = 1"],
    ["BCE + Dice", "Kết hợp pixel và vùng", "–"], ["Focal", "Giảm trọng số pixel dễ", "α = 0.75, γ = 2"],
    ["Tversky", "Phạt FN nặng hơn FP", "α = 0.3, β = 0.7"]], size=12, row_h=0.34, name="Bảng loss")
text(sB, 0.5, 3.55, 5.25, 0.9, [
    dict(runs=[B("Chung: "), N("AdamW lr 1e-3, OneCycleLR, 40 epoch, batch 8, 256×256, seed 42; "
                               "chọn mô hình bằng val Dice, test chạy 1 lần.")], size=13)], name="Thiết lập chung")
for k, (b_, h_, d_) in enumerate([("A", "6 hàm mất mát", "→ BCE"), ("B", "3 cách tăng mẫu", "→ bilinear"),
                                  ("C", "3 mức skip", "→ full"), ("✓", "Chốt theo val Dice", "→ test + TTA")]):
    y = 1.05 + k * 0.82
    box(sB, 5.95, y, 3.55, 0.72, fill=TINT if k == 3 else PANEL, name=f"Bước {b_}")
    badge(sB, 6.05, y + 0.15, b_, d=0.42, size=13)
    text(sB, 6.6, y, 2.85, 0.72, [dict(runs=[B(h_ + " "), (d_, dict(color=RED))], size=14)], anchor=MSO_ANCHOR.MIDDLE)
text(sB, 0.5, 4.55, 9.0, 0.3, [dict(text="Mô hình nâng cao (RQ4)", size=15, bold=True, color=ORANGE)])
for k, (h_, d_) in enumerate([("ResNet-34 U-Net", "Encoder ResNet-34 ImageNet, decoder tự viết; bản khởi tạo ngẫu nhiên làm đối chứng"),
                              ("Attention U-Net", "Attention gate trên 4 skip: skip = α·x; chỉ thêm 88K tham số"),
                              ("Test-time augm.", "Trung bình dự đoán ảnh gốc, lật ngang, lật dọc; suy luận ×3")]):
    x = 0.5 + k * 3.05
    box(sB, x, 4.92, 2.9, 1.9, fill=PANEL, name=f"Nâng cao {k+1}")
    text(sB, x + 0.14, 5.0, 2.62, 1.75, [dict(text=h_, size=14.5, bold=True, space_after=3),
                                         dict(text=d_, size=14.5, color=GREY)])

# =====================================================================
# C. RQ2 + RQ3
# =====================================================================
sC = content("RQ2–RQ3: tăng mẫu và skip connection", TAG[4],
             "Cách tăng mẫu nào tốt hơn? Bỏ skip connection thì mất gì, và mất ở đâu?", notes=(
                 "Trái: ba cách tăng mẫu cho Dice gần như bằng nhau; logit của transposed conv và unpool có lưới chu kỳ "
                 "2 pixel (đỉnh phổ 5.5 và 6.2 lần), bilinear thì không. Phải: bỏ skip làm biên giảm 0.047 và polyp nhỏ "
                 "giảm 3.6 điểm Dice; polyp lớn gần như không đổi."))
text(sC, 0.5, 1.05, 4.4, 0.32, [dict(text="RQ2 · Tăng mẫu (BCE, full skip)", size=15, bold=True, color=RED)])
table(sC, 0.5, 1.42, 4.4, [1.35, 0.95, 0.95, 1.15], [
    ["Cách", "Dice", "Biên", "Đỉnh 2 px"],
    ["Bilinear", f"{upc.loc['bilinear'].val_dice:.3f}", f"{upc.loc['bilinear'].val_boundary_accuracy:.3f}", f"{ck['Bilinear + conv']:.1f}"],
    ["Transposed", f"{upc.loc['transpose'].val_dice:.3f}", f"{upc.loc['transpose'].val_boundary_accuracy:.3f}", f"{ck['Transposed conv']:.1f}"],
    ["Unpool", f"{upc.loc['unpool'].val_dice:.3f}", f"{upc.loc['unpool'].val_boundary_accuracy:.3f}", f"{ck['Max-unpooling']:.1f}"]],
      size=12.5, row_h=0.34, hl_rows=(1,), name="Bảng tăng mẫu")
picture(sC, ASSETS / "checkerboard.png", 0.5, 2.95, w=4.4, name="Checkerboard",
        alt="Logit sau lọc thông cao: lưới chu kỳ 2 px ở transposed conv và unpool")
for k, lab in enumerate(["Transposed", "Bilinear", "Unpool"]):
    text(sC, 0.5 + k * 4.4 / 3, 4.42, 4.4 / 3, 0.28, [dict(text=lab, size=11.5, color=GREY, align=PP_ALIGN.CENTER)])
text(sC, 5.1, 1.05, 4.4, 0.32, [dict(text="RQ3 · Skip connection (BCE, bilinear)", size=15, bold=True, color=RED)])
table(sC, 5.1, 1.42, 4.4, [1.0, 1.0, 1.0, 1.4], [
    ["Skip", "Dice", "Biên", "Polyp nhỏ"],
    ["Full", f"{skc.loc['full'].val_dice:.3f}", f"{skc.loc['full'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['Full']:.3f}"],
    ["Half", f"{skc.loc['half'].val_dice:.3f}", f"{skc.loc['half'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['Half']:.3f}"],
    ["None", f"{skc.loc['none'].val_dice:.3f}", f"{skc.loc['none'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['None']:.3f}"]],
      size=12.5, row_h=0.34, hl_rows=(1,), name="Bảng skip")
ch = chart(sC, XL_CHART_TYPE.COLUMN_CLUSTERED, 5.05, 2.85, 4.5, 1.95, ["Polyp nhỏ", "Polyp vừa", "Polyp lớn"],
           [(k, [round(sb[b][k], 3) for b in ("Nhỏ", "Vừa", "Lớn")]) for k in ("Full", "Half", "None")], "Biểu đồ skip")
style_chart(ch, 0.75, 0.9, size=11)
takeaway(sC, 0.5, 4.95, 4.4, 1.9, [
    [B("Dice ngang nhau "), N("(chênh ≤ 0.003)")],
    [N("Transposed, unpool tạo "), B("lưới 2 px")],
    [N("Bilinear không có → "), B("được chọn")]], size=13.5, name="Rút ra RQ2")
takeaway(sC, 5.1, 4.95, 4.4, 1.9, [
    [N("Bỏ skip: "), B("biên −0.047")],
    [N("Polyp nhỏ: "), B("0.822 → 0.786")],
    [N("Polyp lớn gần như không đổi")]], size=13.5, name="Rút ra RQ3")

# =====================================================================
# D. RQ4 – phần nâng cao
# =====================================================================
sD = content("RQ4: ResNet-34 ImageNet vượt trội rõ rệt", TAG[4],
             "Tiền huấn luyện, attention gate và TTA cải thiện được bao nhiêu so với U-Net tự cài?", notes=(
                 "ResNet-34 tiền huấn luyện đạt test Dice 0.847, TTA 0.853. Bản khởi tạo ngẫu nhiên cùng kiến trúc chỉ hơn "
                 "mốc 0.001 trên val, nên lợi ích đến từ trọng số ImageNet: hội tụ từ epoch 2, tăng mạnh nhất ở polyp "
                 "sessile. Attention U-Net tăng 0.026 với 88 nghìn tham số; TTA tăng 0.005–0.010."))
ch = chart(sD, XL_CHART_TYPE.BAR_CLUSTERED, 0.35, 1.05, 5.3, 3.85, [n for _, n, _ in ADV],
           [("Test Dice", [round(advt.loc[r].test_dice, 3) for r, _, _ in ADV]),
            ("Test Dice + TTA", [round(advt.loc[r].test_tta_dice, 3) for r, _, _ in ADV])], "Biểu đồ RQ4")
style_chart(ch, 0.75, 0.88, size=12)
for sr in ch.plots[0].series:
    value_labels(sr, size=10)
for k, (big, small) in enumerate([
        ("+0.042 vs +0.001", "val Dice so với mốc: ImageNet vs khởi tạo ngẫu nhiên"),
        (f"Epoch {pre['first_epoch_val_dice_ge_0_80']} vs {u['first_epoch_val_dice_ge_0_80']}", "lần đầu đạt val Dice ≥ 0.80"),
        (f"{u['dice_sessile']:.3f} → {pre['dice_sessile']:.3f}", "Dice polyp sessile (19 ảnh test)")]):
    stat_card(sD, 5.8, 1.05 + k * 1.3, 3.7, 1.18, big, small, big_size=21, small_size=12.5,
              fill=TINT if k == 0 else PANEL, name=f"RQ4 số {k+1}")
takeaway(sD, 0.5, 5.05, 9.0, 1.8, [
    [B("Lợi ích đến từ trọng số ImageNet, "), N("không từ độ sâu: test Dice 0.847 (0.853 TTA), bỏ sót 3 → 1 ảnh.")],
    [B("Attention U-Net: "), N("+0.026 test Dice với chỉ +88K tham số; bản đồ α chưa khu trú vào polyp.")],
    [B("TTA: "), N("+0.005–0.010 cho 3/4 mô hình, đổi lại suy luận chậm gấp 3.")]], size=14)

# =====================================================================
# E. Thảo luận + kết luận
# =====================================================================
sE = content("Thảo luận, kết luận và hướng phát triển", TAG_MAIN[5], notes=(
    "Trả lời bốn câu hỏi. Vì sao: mất cân bằng vừa phải và ngưỡng 0.5 cố định; skip mang chi tiết độ phân giải cao; "
    "dữ liệu ít nên tiền huấn luyện quan trọng nhất. Hạn chế: một seed, tập test nhỏ."))
ANS_S = [("RQ1", "BCE tốt nhất (Dice 0.840); W-BCE, Focal đổi precision lấy recall"),
         ("RQ2", "Tăng mẫu ngang nhau về Dice; transposed, unpool gây bàn cờ"),
         ("RQ3", "Skip quyết định biên (−0.047) và polyp nhỏ (−3.6 điểm)"),
         ("RQ4", "ResNet-34 ImageNet: test Dice 0.847 (0.853 TTA) nhờ tiền huấn luyện")]
for k, (rq, a) in enumerate(ANS_S):
    y = 1.0 + k * 0.7
    box(sE, 0.5, y, 9.0, 0.62, fill=PANEL if k < 3 else TINT, name=f"Trả lời {rq}")
    badge(sE, 0.6, y + 0.08, rq, d=0.46, size=11, fill=RED if k < 3 else ORANGE)
    text(sE, 1.22, y, 8.15, 0.62, [dict(text=a, size=14.5)], anchor=MSO_ANCHOR.MIDDLE)
box(sE, 0.5, 3.9, 4.4, 2.95, fill=TINT, name="Vì sao")
text(sE, 0.68, 3.98, 4.05, 2.8, [
    dict(text="Vì sao có kết quả này?", size=15, bold=True, color=RED, space_after=4),
    dict(text="Mất cân bằng chỉ vừa phải (1:5.5), ngưỡng 0.5 cố định → W-BCE, Focal báo nhầm nhiều", size=14,
         bullet=True, space_after=4),
    dict(text="Thiếu skip, decoder dựng lại từ bản đồ 16×16 → mất biên, polyp nhỏ", size=14, bullet=True, space_after=3),
    dict(text="800 ảnh train: đặc trưng ImageNet quan trọng hơn kiến trúc", size=14, bullet=True)])
box(sE, 5.1, 3.9, 4.4, 2.95, fill=PANEL, name="Hạn chế và hướng phát triển")
text(sE, 5.28, 3.98, 4.05, 2.8, [
    dict(text="Hạn chế → hướng phát triển", size=15, bold=True, color=RED, space_after=4),
    dict(text="Một seed, test 100 ảnh → chạy 3–5 seed, báo cáo ± độ lệch", size=14, bullet=True, space_after=3),
    dict(text="Ngưỡng, tham số loss chưa tinh chỉnh → tối ưu trên val", size=14, bullet=True, space_after=3),
    dict(text="Kết hợp encoder tiền huấn luyện + attention; thử CVC-ClinicDB", size=14, bullet=True)])

# =====================================================================
# F. U-Net: vì sao chọn + dòng thời gian phát triển
# =====================================================================
sHist = content("U-Net: vì sao chọn và quá trình phát triển", TAG[2],
                "Từ FCN đến các biến thể hiện đại – đề tài kế thừa những gì?", notes=(
                    "FCN 2015 mở đầu dự đoán dày đặc. U-Net 2015 thêm decoder đối xứng và skip connection, thắng ISBI 2015 "
                    "với rất ít ảnh huấn luyện. Các cải tiến sau đi theo ba hướng: hàm mất mát (V-Net, Dice), skip và "
                    "attention (Attention U-Net, U-Net++), encoder mạnh hơn (ResUNet++, TransUNet). Riêng polyp có ResUNet++ "
                    "và PraNet thử trên Kvasir-SEG. nnU-Net 2021 cho thấy U-Net cấu hình tốt vẫn vượt nhiều kiến trúc mới. "
                    "Các ô có dấu tích là thành phần nhóm đã cài đặt hoặc dùng trong đề tài."))
NODES = [("2015", "FCN", "Long et al.", "Tích chập toàn phần, dự đoán từng pixel", False),
         ("2015", "U-Net", "Ronneberger et al.", "Encoder–decoder + skip; thắng ISBI 2015", True),
         ("2016", "V-Net · 3D U-Net", "Milletari; Çiçek et al.", "Mở rộng 3D; đề xuất Dice loss", True),
         ("2017", "SegNet", "Badrinarayanan et al.", "Max-unpooling theo chỉ số pooling", True),
         ("2018", "Attention U-Net", "Oktay et al.", "Attention gate lọc skip feature", True),
         ("2018", "U-Net++", "Zhou et al.", "Skip lồng nhau, thu hẹp khoảng cách ngữ nghĩa", False),
         ("2019–20", "ResUNet++ · PraNet", "Jha; Fan et al.", "Chuyên cho polyp, thử trên Kvasir-SEG", False),
         ("2021", "nnU-Net · TransUNet", "Isensee; Chen et al.", "Tự cấu hình; encoder Transformer", False)]
LINE_Y, CW = 2.62, 1.9
box(sHist, 0.5, LINE_Y - 0.02, 9.0, 0.04, fill=RGBColor(0xBF, 0xBF, 0xBF), shape=MSO_SHAPE.RECTANGLE, name="Trục thời gian")
for k, (yr, name, ref, desc, ours) in enumerate(NODES):
    cx = 1.45 + k * (8.55 - 1.45) / 7
    up = k % 2 == 0
    cy0 = 1.12 if up else 2.92
    c = box(sHist, cx - 0.11, LINE_Y - 0.11, 0.22, 0.22, fill=RED if ours else SILVER, shape=MSO_SHAPE.OVAL,
            name=f"Mốc {k+1}")
    box(sHist, cx - 0.01, (cy0 + 1.3) if up else LINE_Y + 0.11, 0.02,
        (LINE_Y - 0.11 - cy0 - 1.3) if up else (cy0 - LINE_Y - 0.11), fill=RGBColor(0xBF, 0xBF, 0xBF),
        shape=MSO_SHAPE.RECTANGLE, name=f"Nối {k+1}")
    box(sHist, cx - CW / 2, cy0, CW, 1.3, fill=TINT if ours else PANEL, name=f"Thẻ mốc {k+1}")
    text(sHist, cx - CW / 2 + 0.1, cy0 + 0.06, CW - 0.2, 1.2, [
        dict(text=yr + ("  ✓ nhóm dùng" if ours else ""), size=11, bold=True, color=RED, space_after=0),
        dict(text=name, size=12.5, bold=True, space_after=0),
        dict(text=ref, size=10, italic=True, color=MUTED, space_after=2),
        dict(text=desc, size=11, color=DARK)])
text(sHist, 0.5, 4.3, 9.0, 0.25, [dict(runs=[("✓ ", dict(bold=True, color=RED)),
                                             ("thành phần nhóm đã cài đặt hoặc sử dụng trong đề tài", dict(color=GREY))],
                                       size=11, align=PP_ALIGN.RIGHT)])
box(sHist, 0.5, 4.65, 5.45, 2.2, fill=TINT, name="Vì sao U-Net")
text(sHist, 0.68, 4.72, 5.1, 2.08, [
    dict(text="Vì sao chọn U-Net cho phân đoạn polyp?", size=14.5, bold=True, color=RED, space_after=3),
    dict(runs=[B("Skip connection "), N("giữ chi tiết độ phân giải cao → biên, polyp nhỏ")], size=12.5, bullet=True,
         space_after=2),
    dict(runs=[B("Học được từ ít ảnh "), N("nhờ augmentation – đề tài chỉ có 800 ảnh train")], size=12.5, bullet=True,
         space_after=2),
    dict(runs=[B("Tích chập toàn phần: "), N("ảnh kích thước bất kỳ, ~10 ms/ảnh")], size=12.5, bullet=True, space_after=2),
    dict(runs=[B("Vẫn là nền tảng: "), N("nnU-Net (2021) – U-Net cấu hình tốt vượt nhiều kiến trúc mới trên 23 bộ dữ liệu")],
         size=12.5, bullet=True)])
box(sHist, 6.1, 4.65, 3.4, 2.2, fill=PANEL, name="Dòng hàm mất mát")
text(sHist, 6.27, 4.72, 3.1, 2.08, [
    dict(text="Hàm mất mát và tăng mẫu", size=14.5, bold=True, color=RED, space_after=3),
    dict(runs=[B("Dice "), ("– Milletari 2016", dict(color=GREY))], size=12.5, bullet=True, space_after=2),
    dict(runs=[B("Focal "), ("– Lin 2017", dict(color=GREY))], size=12.5, bullet=True, space_after=2),
    dict(runs=[B("Tversky "), ("– Salehi 2017", dict(color=GREY))], size=12.5, bullet=True, space_after=2),
    dict(runs=[B("Checkerboard "), ("– Odena 2016", dict(color=GREY))], size=12.5, bullet=True)])

# =====================================================================
# G. Sơ đồ U-Net chi tiết (phong cách hình gốc, đúng cấu hình của nhóm)
# =====================================================================
sNet = content("Kiến trúc U-Net tự cài: chi tiết từng khối", TAG[3],
               "Mỗi khối làm gì, và các thí nghiệm của nhóm cắm vào đâu?", notes=(
                   "Mỗi thanh là một feature map: chiều cao tượng trưng độ phân giải, số phía trên là số kênh. Encoder: "
                   "hai Conv 3x3 + BN + ReLU rồi MaxPool, kênh nhân đôi từ 32 lên 512, độ phân giải giảm từ 256 xuống 16. "
                   "Decoder: UpSampler tăng gấp đôi, nối với skip cùng mức, hai Conv 3x3. Đầu ra Conv 1x1 cho 1 logit mỗi "
                   "pixel. Khác bài báo gốc (572x572, conv không padding, 64 đến 1024 kênh): nhóm dùng padding same, "
                   "BatchNorm và base 32. Ba điểm thí nghiệm: UpSampler (RQ2), cổng skip (RQ3), encoder và attention (RQ4)."))
C_CONV, C_UP, C_1x1 = RGBColor(0x2F, 0x3C, 0x7E), RGBColor(0x2E, 0x8B, 0x57), RGBColor(0x00, 0x80, 0x80)
ENC_FILL, OUT_FILL = RGBColor(0xD9, 0x6A, 0x6A), DARK
ROW_CY = [1.95, 3.05, 3.98, 4.82, 5.6]
ROW_H = [1.0, 0.8, 0.62, 0.48, 0.38]
RES = ["256×256", "128×128", "64×64", "32×32", "16×16"]
WID = {1: 0.05, 3: 0.06, 32: 0.1, 64: 0.13, 128: 0.16, 256: 0.19, 512: 0.23}
STEP = 0.42


def fmap(x, lvl, ch, fill, outline=False, label=True, name=""):
    w, h, cy = WID[ch], ROW_H[lvl], ROW_CY[lvl]
    sh = sNet.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(cy - h / 2), Inches(w), Inches(h))
    sh.name = name or f"Map {lvl}-{ch}"
    sh.shadow.inherit = False
    if outline:
        sh.fill.solid()
        sh.fill.fore_color.rgb = WHITE
        sh.line.color.rgb = SILVER
        sh.line.width = Pt(1.25)
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        sh.line.fill.background()
    if label:
        text(sNet, x - 0.25, cy - h / 2 - 0.22, w + 0.5, 0.2, [dict(text=str(ch), size=10, color=DARK,
                                                                    align=PP_ALIGN.CENTER)])
    return x, w


def harrow(x1, x2, lvl, color, dash=False):
    arrow(sNet, x1 + 0.02, ROW_CY[lvl], x2 - 0.02, ROW_CY[lvl], color=color, width=1.75, dash=dash)


CH = [32, 64, 128, 256, 512]
enc_last = []
x = 0.45
prev = None
for lvl in range(5):
    chans = ([3] if lvl == 0 else [CH[lvl - 1]]) + [CH[lvl], CH[lvl]]
    xs = []
    for j, ch in enumerate(chans):
        fill = OUT_FILL if (lvl == 0 and j == 0) else ENC_FILL
        # thanh đầu mỗi mức (sau MaxPool) không ghi nhãn để không chồng lên mũi tên xuống
        fmap(x, lvl, ch, fill, label=(lvl == 0 or j == 1 or (j == 2 and lvl < 4)), name=f"Encoder {lvl}-{j}")
        xs.append((x, WID[ch]))
        if j < 2:
            x += STEP
    for (a, wa), (b_, _) in zip(xs, xs[1:]):
        harrow(a + wa, b_, lvl, C_CONV)
    if prev is not None:   # MaxPool: mũi tên xuống từ thanh cuối mức trên
        px, pw, plvl = prev
        arrow(sNet, px + 0.05, ROW_CY[plvl] + ROW_H[plvl] / 2 + 0.01, px + 0.05, ROW_CY[lvl] - ROW_H[lvl] / 2 - 0.01,
              color=RED, width=2)
    text(sNet, xs[0][0] - 0.05, ROW_CY[lvl] + ROW_H[lvl] / 2 + 0.03, 0.75, 0.2,
         [dict(text=RES[lvl], size=9.5, color=GREY, align=PP_ALIGN.LEFT)])
    prev = (xs[-1][0], xs[-1][1], lvl)
    enc_last.append(xs[-1])

# Decoder: đi lên từ bottleneck
x = enc_last[4][0]
for lvl in (3, 2, 1, 0):
    c = CH[lvl]
    up_x = x
    fmap(up_x, lvl, c, ORANGE, label=False, name=f"Up {lvl}")
    cp_x = up_x + WID[c]
    fmap(cp_x, lvl, c, None, outline=True, label=False, name=f"Copy {lvl}")
    text(sNet, up_x - 0.25, ROW_CY[lvl] - ROW_H[lvl] / 2 - 0.22, 2 * WID[c] + 0.5, 0.2,
         [dict(text=f"{c}+{c}", size=10, color=DARK, align=PP_ALIGN.CENTER)])
    # UpSampler: mũi tên lên từ thanh cuối của mức dưới
    lower_cy = ROW_CY[lvl + 1] - ROW_H[lvl + 1] / 2
    arrow(sNet, up_x + 0.05, lower_cy - 0.01, up_x + 0.05, ROW_CY[lvl] + ROW_H[lvl] / 2 + 0.01, color=C_UP, width=2)
    # Skip: copy & concat
    ex, ew = enc_last[lvl]
    harrow(ex + ew, cp_x, lvl, SILVER, dash=True)
    a0, a1 = ex + ew, cp_x
    text(sNet, a0, ROW_CY[lvl] + (0.05 if lvl == 3 else -0.25), a1 - a0, 0.2,
         [dict(text=(f"cổng g{lvl + 1}" if lvl == 3 else f"copy + cổng g{lvl + 1}"), size=9.5, italic=True, color=GREY,
               align=PP_ALIGN.CENTER)])
    x = cp_x + WID[c] + 0.27
    harrow(cp_x + WID[c], x, lvl, C_CONV)
    fmap(x, lvl, c, ORANGE, name=f"Decoder {lvl}-1")
    x2 = x + STEP
    harrow(x + WID[c], x2, lvl, C_CONV)
    fmap(x2, lvl, c, ORANGE, label=(lvl == 0), name=f"Decoder {lvl}-2")   # nhãn trùng mũi tên lên → bỏ
    x = x2
out_x = x + WID[32] + 0.3
harrow(x + WID[32], out_x, 0, C_1x1)
fmap(out_x, 0, 1, OUT_FILL, name="Output")
text(sNet, out_x - 0.55, ROW_CY[0] + ROW_H[0] / 2 + 0.03, 0.8, 0.2,
     [dict(text="logit 256²", size=9.5, color=GREY, align=PP_ALIGN.RIGHT)])

box(sNet, 0.35, 3.75, 1.6, 2.2, fill=PANEL, name="Giải thích encoder")
text(sNet, 0.45, 3.81, 1.43, 2.1, [
    dict(text="Encoder: “cái gì”", size=11.5, bold=True, color=RED, space_after=2),
    dict(text="Kênh ×2, độ phân giải ÷2 mỗi mức: trường nhìn rộng dần, học ngữ cảnh", size=10.5, space_after=4),
    dict(text="Bottleneck 16×16", size=11.5, bold=True, color=DARK, space_after=1),
    dict(text="Giàu ngữ nghĩa, mất chi tiết vị trí", size=10.5)])
box(sNet, 6.2, 4.45, 3.35, 1.55, fill=TINT, name="Giải thích decoder")
text(sNet, 6.32, 4.5, 3.15, 1.45, [
    dict(text="Decoder: “ở đâu” – thí nghiệm cắm vào:", size=11.5, bold=True, color=RED, space_after=2),
    dict(runs=[("① ", dict(bold=True, color=C_UP)), N("UpSampler: transposed | bilinear | unpool (RQ2)")], size=10.5,
         space_after=1),
    dict(runs=[("② ", dict(bold=True, color=GREY)), N("Cổng skip g1…g4: full | half | none (RQ3)")], size=10.5,
         space_after=1),
    dict(runs=[("③ ", dict(bold=True, color=ORANGE)), N("Encoder ResNet-34; attention gate trên skip (RQ4)")],
         size=10.5)])
LEG = [(C_CONV, False, "Conv 3×3 + BN + ReLU"), (RED, False, "MaxPool 2×2"), (C_UP, False, "UpSampler ×2"),
       (SILVER, True, "Copy & concat (skip)"), (C_1x1, False, "Conv 1×1")]
for k, (col, dash, lab) in enumerate(LEG):
    lx = 0.4 + k * 1.86
    arrow(sNet, lx, 6.42, lx + 0.4, 6.42, color=col, width=2, dash=dash)
    text(sNet, lx + 0.47, 6.3, 1.38, 0.25, [dict(text=lab, size=10.5, color=DARK)])
text(sNet, 0.4, 6.62, 9.2, 0.22, [dict(text="Thanh = feature map (số kênh ở trên). Khác bài báo gốc (572², không padding, "
                                            "64→1024 kênh): nhóm dùng padding same, BatchNorm, base 32.",
                                       size=10, italic=True, color=MUTED)])

# =====================================================================
# Sắp xếp: 12 slide chính, sau đó phụ lục
# =====================================================================
def _title(sl):
    t = sl.shapes.title
    return t.text_frame.text if t is not None else ""


by_title = {_title(sl): sl for sl in prs.slides}
MAIN = [title_slide, sA, sHist, sNet, sB,
        by_title["RQ1: BCE cho Dice cao nhất trong 6 loss"], sC, by_title["Mô hình chính thức trên tập test"], sD,
        by_title["So sánh trực quan: khác biệt nằm ở ca khó"], sE, thanks_slide]
MAIN_TAGS = {id(by_title["Các hướng nghiên cứu trước"]): TAG[2], id(by_title["U-Net tự cài: encoder – decoder – skip"]): TAG[3]}
DROP = {id(cover_slide), id(by_title["Nội dung trình bày"])} | {id(sl) for sl in prs.slides if sl.slide_layout == L_DIVIDER}

part_to_sid = {prs.part.related_part(sid.rId): sid for sid in sldIdLst}
appendix = [sl for sl in prs.slides if id(sl) not in DROP and all(sl is not m for m in MAIN)]
for sl in prs.slides:
    if id(sl) in DROP:
        sid = part_to_sid[sl.part]
        sldIdLst.remove(sid)
        prs.part.drop_rel(sid.rId)
order = [part_to_sid[sl.part] for sl in MAIN + appendix]
for sid in list(sldIdLst):
    sldIdLst.remove(sid)
for sid in order:
    sldIdLst.append(sid)

# Phụ lục: đổi nhãn phần, đánh mã PL1, PL2…
for k, sl in enumerate(appendix, 1):
    for sh in sl.shapes:
        if sh.name == "Nhãn phần":
            r = sh.text_frame.paragraphs[0].runs[0]
            r.text = f"PHỤ LỤC · PL{k}"
print("Bản rút gọn:", len(MAIN), "slide chính +", len(appendix), "slide phụ lục")
