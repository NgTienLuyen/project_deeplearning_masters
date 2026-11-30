"""Dựng slide bảo vệ từ template HUST.  Chạy: py slides/build_slides.py

Cần chạy trước (một lần, cần checkpoint trong Project/runs):
    py report/make_figures.py
    py slides/make_slide_assets.py
    py slides/make_adv_analysis.py
"""
import copy
import json
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image as PILImage
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Project"
ASSETS = ROOT / "slides" / "assets"
FIG = ROOT / "report" / "figures"
TEMPLATE = ROOT / "HUST PPT Template 2021 ( Red 3X4).pptx"
import sys
SHORT = "--short" in sys.argv   # bản 12 slide chính + phụ lục dự phòng
import os
OUT = Path(os.environ.get("SLIDE_OUT") or ROOT / ("BTL_Nhom4_Detai5_Slide_12.pptx" if SHORT else "BTL_Nhom4_Detai5_Slide_v2.pptx"))

RED = RGBColor(0xC0, 0x00, 0x00)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x59, 0x59, 0x59)
MUTED = RGBColor(0x80, 0x80, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xFB, 0xEC, 0xEC)      # nền thẻ đỏ nhạt
PANEL = RGBColor(0xF3, 0xF3, 0xF3)     # nền thẻ xám nhạt
ORANGE = RGBColor(0xE5, 0x9F, 0x0D)    # màu dải cam của template
SILVER = RGBColor(0x7F, 0x7F, 0x7F)
SAND = RGBColor(0xC9, 0xB1, 0x8A)
SERIES = [RED, ORANGE, SILVER]
FONT = "Calibri"

# ---------------- số liệu ----------------
lc = pd.read_csv(PROJECT / "loss_comparison.csv").set_index("loss_name")
upc = pd.read_csv(PROJECT / "upsampling_comparison.csv").set_index("up_mode")
skc = pd.read_csv(PROJECT / "skip_ablation.csv").set_index("skip_mode")
advv = pd.read_csv(PROJECT / "advanced_comparison_val.csv").set_index("run_name")
advt = pd.read_csv(PROJECT / "advanced_comparison_test.csv").set_index("run_name")
final = json.loads((PROJECT / "final_test_metrics.json").read_text(encoding="utf-8"))
stats = json.loads((FIG / "stats.json").read_text(encoding="utf-8"))
ana = json.loads((ASSETS / "adv_analysis.json").read_text(encoding="utf-8"))["models"]
log = pd.read_csv(ROOT / "experiment_log.csv").set_index("run_name")
TTA_OFFICIAL = advt.loc["up_bilinear_bce_full"].test_tta_dice

prs = Presentation(str(TEMPLATE))
L_COVER = prs.slide_layouts[0]      # nền đỏ + logo HUST
L_DIVIDER = prs.slide_layouts[1]    # nền đỏ chấm bi, có tiêu đề
L_CONTENT = prs.slide_layouts[3]    # dải đỏ tiêu đề + logo chân trang
L_SIDE = prs.slide_layouts[6]       # khối HUST bên trái


# =====================================================================
# Tiện ích
# =====================================================================
def set_run(run, size, bold=False, color=DARK, italic=False):
    f = run.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color


def bulletize(p, indent=0.2):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•")


def text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None, space_after=4):
    """paras: list dict(text|runs, size, bold, color, align, bullet, italic, space_after)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, d in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = d.get("align", PP_ALIGN.LEFT)
        p.space_after = Pt(d.get("space_after", space_after))
        for t, opt in d.get("runs") or [(d["text"], {})]:
            r = p.add_run()
            r.text = t
            set_run(r, opt.get("size", d.get("size", 15)), opt.get("bold", d.get("bold", False)),
                    opt.get("color", d.get("color", DARK)), opt.get("italic", d.get("italic", False)))
        if d.get("bullet"):
            bulletize(p)
    return tb


def box(slide, x, y, w, h, fill=PANEL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def badge(slide, x, y, label, d=0.42, fill=RED, size=14):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name=f"Badge {label}")
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    set_run(r, size, True, WHITE)
    return c


def label_in(shape, lines, size=12, color=WHITE, bold=False):
    tf = shape.text_frame
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln
        set_run(r, size if i == 0 else size - 1.5, bold if i == 0 else False, color)


def arrow(slide, x1, y1, x2, y2, color=GREY, width=1.5, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    te = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
    te.set("type", "triangle")
    return c


def table(slide, x, y, w, col_w, rows, size=13, row_h=0.34, hl_rows=(), name=None, left_cols=(0,)):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    if name:
        shp.name = name
    tbl = shp.table
    for attr in ("bandRow", "firstRow"):
        tbl._tbl.tblPr.set(attr, "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = RED if i == 0 else TINT if i in hl_rows else (WHITE if i % 2 else PANEL)
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            set_run(r, size, i == 0 or i in hl_rows, WHITE if i == 0 else DARK)
    return shp


def style_chart(chart, vmin, vmax, colors=SERIES, legend=True, fmt="0.00", size=12, gap=60):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    va = chart.value_axis
    va.minimum_scale, va.maximum_scale = vmin, vmax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.font.color.rgb = GREY
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = DARK
    ca.format.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
    for i, s in enumerate(chart.plots[0].series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = colors[i % len(colors)]
        s.format.line.fill.background()
    chart.plots[0].gap_width = gap
    chart.plots[0].overlap = -5


def value_labels(series, fmt="0.000", size=10, color=DARK):
    dl = series.data_labels
    dl.show_value = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size)
    dl.font.name = FONT
    dl.font.color.rgb = color


def chart(slide, kind, x, y, w, h, categories, series, name):
    cd = CategoryChartData()
    cd.categories = categories
    for n, vals in series:
        cd.add_series(n, vals)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    return gf.chart


def picture(slide, path, x, y, w=None, h=None, name=None, alt=""):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def fit_picture(slide, path, x, y, w, h, name, alt=""):
    """Đặt ảnh vừa khung (giữ tỉ lệ), căn giữa theo chiều ngang."""
    W, H = PILImage.open(path).size
    s = min(w / W, h / H)
    pw, ph = W * s, H * s
    return picture(slide, path, x + (w - pw) / 2, y, pw, ph, name=name, alt=alt), ph


def add_slide_number(slide, layout):
    for sp in layout.placeholders:
        if "SLIDE_NUMBER" in str(sp.placeholder_format.type):
            slide.shapes._spTree.append(copy.deepcopy(sp._element))
            return


def content(title, tag, question=None, notes=""):
    """Slide nội dung: tiêu đề trên dải đỏ, nhãn phần góc phải, dòng câu hỏi in nghiêng."""
    s = prs.slides.add_slide(L_CONTENT)
    t = s.shapes.title
    t.width = Inches(6.95)
    t.left, t.top, t.height = Inches(0.26), Inches(0.09), Inches(0.49)
    r = t.text_frame.paragraphs[0].add_run()
    r.text = title
    r.font.name, r.font.size = FONT, Pt(22)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    add_slide_number(s, L_CONTENT)
    text(s, 7.0, 0.09, 2.75, 0.49, [dict(text=tag, size=10.5, bold=True, color=WHITE, align=PP_ALIGN.RIGHT)],
         anchor=MSO_ANCHOR.MIDDLE, name="Nhãn phần")
    if question:
        text(s, 0.5, 0.7, 9.0, 0.3, [dict(text=question, size=13, italic=True, color=GREY)], name="Câu hỏi")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def divider(title, subtitle, notes=""):
    s = prs.slides.add_slide(L_DIVIDER)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(1.0), Inches(2.0), Inches(8.0), Inches(1.7)
    tf = t.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    set_run(r, 32, True, WHITE)
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    text(s, 1.0, 3.9, 8.0, 1.0, [dict(text=subtitle, size=18, color=WHITE, align=PP_ALIGN.CENTER)],
         name="Nội dung phần")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(slide, x, y, w, h, items, size=15, name="Điều rút ra"):
    """Hộp hồng 'điều rút ra': items là list chuỗi hoặc list các runs [(text, {bold})]."""
    box(slide, x, y, w, h, fill=TINT, name=name)
    paras = []
    for it in items:
        runs = it if isinstance(it, list) else [(it, {})]
        paras.append(dict(runs=runs, size=size, bullet=True, space_after=4))
    text(slide, x + 0.18, y + 0.1, w - 0.36, h - 0.2, paras, anchor=MSO_ANCHOR.MIDDLE, name=name + " (chữ)")


def stat_card(slide, x, y, w, h, big, small, big_size=26, fill=PANEL, name=None, small_size=13):
    box(slide, x, y, w, h, fill=fill, name=name)
    text(slide, x + 0.15, y + 0.08, w - 0.3, h - 0.16,
         [dict(text=big, size=big_size, bold=True, color=RED, space_after=1),
          dict(text=small, size=small_size, color=DARK)], anchor=MSO_ANCHOR.MIDDLE)


def source(slide, y, txt, x=0.5, w=9.0, align=PP_ALIGN.CENTER):
    text(slide, x, y, w, 0.26, [dict(text=txt, size=11, italic=True, color=MUTED, align=align)], name="Nguồn hình")


def B(t):
    return (t, dict(bold=True))


def N(t):
    return (t, {})


# =====================================================================
# Chuẩn bị: giữ slide bìa (1), tiêu đề (3), cảm ơn (9) của template
# =====================================================================
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
keep = {0: "cover", 2: "title", 8: "thanks"}
for k, sid in enumerate(ids):
    if k not in keep:
        prs.part.drop_rel(sid.rId)
        sldIdLst.remove(sid)
cover_slide, title_slide, thanks_slide = prs.slides[0], prs.slides[1], prs.slides[2]
cover_id, title_id, thanks_id = list(sldIdLst)
for k, sl in enumerate((cover_slide, title_slide, thanks_slide), 1):
    sl.part.partname = PackURI(f"/ppt/slides/slide{900 + k}.xml")   # tên tạm, đánh số lại trước khi lưu
sldIdLst.remove(thanks_id)          # thêm lại vào đúng chỗ (trước phụ lục) ở cuối script

TAG = {1: "1 · TỔNG QUAN ĐỀ TÀI", 2: "2 · NGHIÊN CỨU LIÊN QUAN", 3: "3 · PHƯƠNG PHÁP",
       4: "4 · THỰC NGHIỆM, KẾT QUẢ", 5: "5 · THẢO LUẬN", 6: "6 · KẾT LUẬN", 0: "PHỤ LỤC"}

# ---- Slide tiêu đề ----
shapes = [sh for sh in title_slide.shapes if sh.has_text_frame]
t_title, t_sub = shapes[0], shapes[1]
t_title.left, t_title.top, t_title.width, t_title.height = Inches(0.45), Inches(2.45), Inches(7.6), Inches(1.3)
tf = t_title.text_frame
tf.clear()
tf.word_wrap = True
for i, line in enumerate(["Phân đoạn ảnh y sinh với U-Net", "và so sánh các hàm mất mát"]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    r = p.add_run()
    r.text = line
    set_run(r, 30, True, RED)
t_sub.left, t_sub.top, t_sub.width, t_sub.height = Inches(0.45), Inches(4.05), Inches(6.4), Inches(2.0)
tf = t_sub.text_frame
tf.clear()
tf.word_wrap = True
for i, (t, sz, b, c) in enumerate([("Bài tập lớn môn Học sâu · Đề tài 5", 18, True, RED),
                                   ("Nhóm 4", 17, False, DARK),
                                   ("Thực nghiệm trên bộ dữ liệu polyp đại tràng Kvasir-SEG", 15, False, GREY),
                                   ("Hà Nội, tháng 11 năm 2026", 15, False, GREY)]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(3)
    r = p.add_run()
    r.text = t
    set_run(r, sz, b, c)
title_slide.notes_slide.notes_text_frame.text = (
    "Giới thiệu nhóm và đề tài: tự cài U-Net phân đoạn polyp trên Kvasir-SEG, so sánh 6 hàm mất mát, "
    "3 cách tăng mẫu, ablation skip connection, và phần nâng cao với ResNet-34, Attention U-Net, TTA.")

# =====================================================================
# Mục lục
# =====================================================================
AGENDA = [("Tổng quan đề tài", "Bài toán, thách thức, bốn câu hỏi nghiên cứu và đóng góp"),
          ("Nghiên cứu liên quan", "Kiến trúc phân đoạn, hàm mất mát cho dữ liệu mất cân bằng, vị trí đề tài"),
          ("Phương pháp thực hiện", "Dữ liệu, U-Net tự cài, sáu hàm mất mát, mô hình nâng cao"),
          ("Cài đặt và kết quả thực nghiệm", "13 lượt chạy: RQ1–RQ3 trên U-Net tự cài, RQ4 phần nâng cao"),
          ("Thảo luận và phân tích", "Vì sao có kết quả này, phân tích lỗi, hạn chế"),
          ("Kết luận và hướng phát triển", "Trả lời bốn câu hỏi nghiên cứu, việc tiếp theo")]
s = content("Nội dung trình bày", "", notes="Bài trình bày gồm sáu phần; phụ lục ở cuối chứa hình và bảng đầy đủ.")
for k, (h_, d_) in enumerate(AGENDA):
    y = 0.95 + k * 0.98
    box(s, 0.5, y, 9.0, 0.88, fill=PANEL, name=f"Thẻ {k+1}")
    badge(s, 0.62, y + 0.13, str(k + 1), d=0.62, size=16)
    text(s, 1.42, y, 7.98, 0.88, [dict(text=h_, size=19, bold=True, color=RED, space_after=1),
                                 dict(text=d_, size=13, color=GREY)], anchor=MSO_ANCHOR.MIDDLE, name=f"Nội dung {k+1}")

# =====================================================================
# 1. Tổng quan
# =====================================================================
divider("1. Tổng quan đề tài", "Bài toán · thách thức · câu hỏi nghiên cứu · đóng góp")

s = content("Bài toán: phân đoạn polyp đại tràng", TAG[1], "Vì sao phân đoạn polyp khó, và khó ở đâu?", notes=(
    "Polyp là tiền thân của phần lớn ung thư đại trực tràng. Ba khó khăn: kích thước rất khác nhau, biên mờ, "
    "mất cân bằng lớp. 20% ảnh có polyp chiếm dưới 5% diện tích."))
for k, (big, small) in enumerate([("1.000", "ảnh nội soi + mask"), ("15.4%", "diện tích là polyp (TB)"),
                                  ("20%", "ảnh polyp dưới 5%")]):
    stat_card(s, 0.5 + k * 1.92, 1.1, 1.78, 1.2, big, small, fill=TINT, name=f"Số liệu {k+1}")
text(s, 0.5, 2.55, 5.6, 4.3, [
    dict(text="Bài toán", size=17, bold=True, color=RED, space_after=2),
    dict(text="Gán mỗi pixel của ảnh nội soi là polyp hoặc nền. Khoanh vùng tự động giúp bác sĩ không bỏ sót "
              "tổn thương — tiền thân của phần lớn ung thư đại trực tràng.", size=15, space_after=10),
    dict(text="Thách thức", size=17, bold=True, color=RED, space_after=2),
    dict(text="Kích thước polyp từ 0.5% tới 81% diện tích ảnh", size=15, bullet=True, space_after=3),
    dict(text="Biên mờ, màu gần giống niêm mạc xung quanh", size=15, bullet=True, space_after=3),
    dict(text="Mất cân bằng lớp: nền nhiều gấp 5.5 lần polyp", size=15, bullet=True, space_after=3),
    dict(text="Chỉ 1.000 ảnh có nhãn – ít cho học sâu", size=15, bullet=True)], name="Bài toán")
picture(s, ASSETS / "samples.png", 7.6, 1.1, h=5.7, name="Ảnh minh họa",
        alt="Ba ảnh Kvasir-SEG với viền mask thật: polyp nhỏ, vừa, lớn")
for k, (a, b_) in enumerate([("Polyp nhỏ", "2.5%"), ("Polyp vừa", "12.2%"), ("Polyp lớn", "42.0%")]):
    text(s, 6.3, 1.1 + k * 1.93 + 0.65, 1.2, 0.6, [dict(text=a, size=14, bold=True, align=PP_ALIGN.RIGHT, space_after=0),
                                                  dict(text=b_, size=13, color=GREY, align=PP_ALIGN.RIGHT)],
         name=f"Nhãn ảnh {k+1}")

RQS = [("RQ1", "Hàm mất mát nào phù hợp nhất khi nền chiếm 85% số pixel?", "Thí nghiệm A · 6 loss"),
       ("RQ2", "Cách tăng mẫu nào tốt hơn, có gây checkerboard không?", "Thí nghiệm B · 3 cách"),
       ("RQ3", "Skip connection đóng góp bao nhiêu, và ở đâu?", "Thí nghiệm C · 3 mức"),
       ("RQ4", "Tiền huấn luyện, attention gate, TTA cải thiện được bao nhiêu?", "Phần nâng cao")]
s = content("Bốn câu hỏi nghiên cứu và đóng góp", TAG[1], notes=(
    "RQ1–RQ3 trả lời yêu cầu bắt buộc trên U-Net tự cài; RQ4 là phần nâng cao. Mọi thí nghiệm cùng split, seed, "
    "optimizer và 40 epoch để so sánh công bằng."))
for k, (rq, q, where) in enumerate(RQS):
    y = 0.95 + k * 0.98
    box(s, 0.5, y, 9.0, 0.86, fill=PANEL if k < 3 else TINT, name=f"RQ thẻ {k+1}")
    badge(s, 0.62, y + 0.15, rq, d=0.56, size=12, fill=RED if k < 3 else ORANGE)
    text(s, 1.35, y, 5.9, 0.86, [dict(text=q, size=15, bold=True)], anchor=MSO_ANCHOR.MIDDLE)
    text(s, 7.3, y, 2.05, 0.86, [dict(text=where, size=13, color=RED, align=PP_ALIGN.RIGHT)], anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.5, 4.95, 9.0, 0.32, [dict(text="Đóng góp của nhóm", size=16, bold=True, color=RED)])
for k, (h_, d_) in enumerate([("U-Net tự cài", "3 kiểu tăng mẫu × 3 mức skip trong một lớp"),
                              ("13 lượt chạy công bằng", "cùng split, seed, 40 epoch; có nhật ký"),
                              ("Đo checkerboard", "bằng phổ tần của logit, không chỉ nhìn"),
                              ("Nâng cao có đối chứng", "ResNet-34 ImageNet vs khởi tạo ngẫu nhiên")]):
    x = 0.5 + k * 2.28
    box(s, x, 5.33, 2.15, 1.5, fill=PANEL, name=f"Đóng góp {k+1}")
    text(s, x + 0.12, 5.4, 1.92, 1.36, [dict(text=h_, size=14, bold=True, space_after=2),
                                       dict(text=d_, size=12.5, color=GREY)], anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 2. Nghiên cứu liên quan
# =====================================================================
divider("2. Nghiên cứu liên quan", "Kiến trúc phân đoạn · hàm mất mát · khoảng trống")
s = content("Các hướng nghiên cứu trước", TAG[2], "Đã có gì, và đề tài đứng ở đâu?", notes=(
    "Dòng kiến trúc: FCN, U-Net, SegNet, Attention U-Net. Dòng hàm mất mát: Dice, Focal, Tversky; Odena chỉ ra "
    "checkerboard của transposed conv. Khoảng trống: ít nghiên cứu đặt các lựa chọn này vào cùng một thí nghiệm "
    "có kiểm soát trên Kvasir-SEG."))


def ref_row(slide, y, label, cards):
    text(slide, 0.5, y, 9.0, 0.3, [dict(text=label, size=15, bold=True, color=RED)])
    w, gap = 2.1, 0.2
    for k, (name, ref, desc) in enumerate(cards):
        x = 0.5 + k * (w + gap)
        box(slide, x, y + 0.36, w, 1.62, fill=PANEL, name=f"Thẻ {name}")
        text(slide, x + 0.12, y + 0.44, w - 0.24, 1.48, [
            dict(text=name, size=15, bold=True, space_after=0),
            dict(text=ref, size=11.5, italic=True, color=MUTED, space_after=4),
            dict(text=desc, size=13, color=DARK)])


ref_row(s, 1.05, "Kiến trúc phân đoạn", [
    ("FCN", "Long et al., 2015", "Thay tầng FC bằng tích chập, dự đoán cho từng pixel"),
    ("U-Net", "Ronneberger et al., 2015", "Encoder–decoder đối xứng với skip connection"),
    ("SegNet", "Badrinarayanan et al., 2017", "Max-unpooling dùng lại chỉ số pooling"),
    ("Attention U-Net", "Oktay et al., 2018", "Attention gate lọc skip theo tín hiệu decoder")])
ref_row(s, 3.15, "Hàm mất mát và tăng mẫu", [
    ("Dice loss", "Milletari et al., 2016", "Tối ưu trực tiếp độ chồng lấp"),
    ("Focal loss", "Lin et al., 2017", "Giảm trọng số pixel dễ"),
    ("Tversky loss", "Salehi et al., 2017", "Cân chỉnh riêng FP, FN; β > α tăng recall"),
    ("Checkerboard", "Odena et al., 2016", "Transposed conv gây bàn cờ; nên resize + conv")])
takeaway(s, 0.5, 5.35, 9.0, 1.45, [
    [B("Khoảng trống: "), N("các lựa chọn trên thường được so sánh rời rạc, khác dữ liệu, khác ngân sách huấn luyện.")],
    [B("Đề tài: "), N("đặt chúng vào cùng một thí nghiệm có kiểm soát trên Kvasir-SEG (Jha et al., 2020) và thêm "
                     "ResNet-34 tiền huấn luyện (He et al., 2016) có đối chứng.")]], size=14)

# =====================================================================
# 3. Phương pháp
# =====================================================================
divider("3. Phương pháp thực hiện", "Dữ liệu · U-Net tự cài · sáu hàm mất mát · mô hình nâng cao")

s = content("Dữ liệu Kvasir-SEG và tiền xử lý", TAG[3], "Dữ liệu được chia và xử lý thế nào để so sánh công bằng?",
            notes=("1.000 ảnh, kích thước không đồng nhất. 196 ảnh sessile trùng với Kvasir-SEG nên không ghép thêm. "
                   "Chia 800/100/100 phân tầng theo 5 khoảng diện tích polyp, seed 42, lưu thành CSV."))
fit_picture(s, FIG / "fig_data.png", 0.5, 1.05, 9.0, 3.25, "Hình dữ liệu",
            alt="Phân bố diện tích polyp và phân bố tích lũy của ba tập")
source(s, 4.3, "Phân bố diện tích polyp (trái) và phân bố tích lũy của ba tập gần trùng nhau (phải)")
table(s, 0.5, 4.7, 4.3, [1.3, 0.9, 1.1, 1.0], [
    ["Tập", "Số ảnh", "Polyp TB", "Sessile"], ["Train", "800", "15.4%", "160"],
    ["Validation", "100", "15.6%", "17"], ["Test", "100", "14.9%", "19"]], size=13, row_h=0.36, name="Bảng chia tập")
box(s, 5.05, 4.7, 4.45, 2.1, fill=TINT, name="Tiền xử lý")
text(s, 5.22, 4.78, 4.15, 1.95, [
    dict(text="Tiền xử lý", size=15, bold=True, color=RED, space_after=3),
    dict(text="Resize 256×256: ảnh bilinear, mask nearest", size=13.5, bullet=True, space_after=2),
    dict(text="Mask JPEG → nhị phân với ngưỡng 127", size=13.5, bullet=True, space_after=2),
    dict(text="Train: lật, xoay 90°, sáng/tương phản ±15%", size=13.5, bullet=True, space_after=2),
    dict(text="196 ảnh sessile trùng → chỉ dùng làm nhãn phụ", size=13.5, bullet=True)])

s = content("U-Net tự cài: encoder – decoder – skip", TAG[3], notes=(
    "Encoder 4 mức, mỗi mức hai Conv 3x3 + BN + ReLU rồi MaxPool. Bottleneck 512 kênh ở 16x16. "
    "UpSampler có 3 chế độ; skip được tắt bằng hệ số cổng nên ba chế độ skip có cùng số tham số."))
BW, BH = 1.3, 0.55
levels = [("enc1", "32 × 256²"), ("enc2", "64 × 128²"), ("enc3", "128 × 64²"), ("enc4", "256 × 32²")]
decs = [("dec1", "32 × 256²"), ("dec2", "64 × 128²"), ("dec3", "128 × 64²"), ("dec4", "256 × 32²")]
ys = [1.55 + i * 0.95 for i in range(4)]
xe = [0.45 + i * 0.3 for i in range(4)]
xd = [4.75 - i * 0.3 for i in range(4)]
text(s, 0.45, 1.0, 2.4, 0.35, [dict(text="Ảnh vào 3 × 256²", size=13, color=GREY)])
text(s, 3.8, 1.0, 2.4, 0.35, [dict(text="Conv 1×1 → 1 logit/pixel", size=13, color=GREY, align=PP_ALIGN.RIGHT)])
for i in range(4):
    e = box(s, xe[i], ys[i], BW, BH, fill=RED, name=f"Encoder {i+1}")
    label_in(e, [levels[i][0], levels[i][1]], size=13, bold=True)
    d = box(s, xd[i], ys[i], BW, BH, fill=ORANGE, name=f"Decoder {i+1}")
    label_in(d, [decs[i][0], decs[i][1]], size=13, color=DARK, bold=True)
    arrow(s, xe[i] + BW, ys[i] + BH / 2, xd[i], ys[i] + BH / 2, color=MUTED, dash=True)
    text(s, xe[i] + BW + 0.05, ys[i] + BH / 2 - 0.28, xd[i] - xe[i] - BW - 0.1, 0.25,
         [dict(text=f"skip g{i+1}", size=12, color=GREY, align=PP_ALIGN.CENTER)])
    if i < 3:
        arrow(s, xe[i] + 0.35, ys[i] + BH, xe[i + 1] + 0.35, ys[i + 1], color=RED)
        arrow(s, xd[i + 1] + BW - 0.35, ys[i + 1], xd[i] + BW - 0.35, ys[i] + BH, color=ORANGE)
bx = (xe[3] + xd[3] + BW) / 2 - BW / 2
b = box(s, bx, 5.45, BW, BH, fill=DARK, name="Bottleneck")
label_in(b, ["bottleneck", "512 × 16²"], size=13, bold=True)
arrow(s, xe[3] + 0.35, ys[3] + BH, bx + 0.2, 5.45, color=RED)
arrow(s, bx + BW - 0.2, 5.45, xd[3] + BW - 0.35, ys[3] + BH, color=ORANGE)
text(s, 0.45, 6.25, 5.7, 0.5, [dict(runs=[("↓ MaxPool 2×2", dict(color=RED, bold=True)),
                                          ("    ↑ UpSampler ×2 + concat + DoubleConv", dict(color=ORANGE, bold=True))],
                                    size=13)])
box(s, 6.35, 1.0, 3.25, 2.75, fill=PANEL, name="Thẻ UpSampler")
text(s, 6.5, 1.1, 2.95, 2.6, [
    dict(text="UpSampler – 3 chế độ", size=16, bold=True, color=RED, space_after=6),
    dict(runs=[B("Transposed conv "), N("2×2, s2")], size=14, space_after=0),
    dict(text="7.76M tham số", size=12.5, color=GREY, space_after=6),
    dict(runs=[B("Bilinear "), N("+ Conv 3×3")], size=14, space_after=0),
    dict(text="8.63M tham số", size=12.5, color=GREY, space_after=6),
    dict(runs=[B("Max-unpool "), N("+ Conv 1×1")], size=14, space_after=0),
    dict(text="7.24M tham số", size=12.5, color=GREY)])
box(s, 6.35, 3.95, 3.25, 2.85, fill=PANEL, name="Thẻ skip")
text(s, 6.5, 4.05, 2.95, 2.7, [
    dict(text="Ablation skip (g4…g1)", size=16, bold=True, color=RED, space_after=6),
    dict(runs=[B("Full "), N("(1, 1, 1, 1)")], size=14, space_after=3),
    dict(runs=[B("Half "), N("(0, 0, 1, 1): giữ enc1, enc2")], size=14, space_after=3),
    dict(runs=[B("None "), N("(0, 0, 0, 0)")], size=14, space_after=8),
    dict(text="Cổng nhân vào skip trước khi concat: cùng kiến trúc, cùng số tham số.", size=12.5, color=GREY)])

s = content("Sáu hàm mất mát và quy trình thực nghiệm", TAG[3], notes=(
    "Sáu hàm mất mát với tham số cố định. Thí nghiệm theo trình tự: chọn loss, rồi upsampling, rồi skip; "
    "chốt mô hình bằng val Dice trước khi mở tập test."))
table(s, 0.5, 1.0, 5.45, [1.45, 2.45, 1.55], [
    ["Hàm mất mát", "Ý tưởng", "Tham số"], ["BCE", "Trung bình theo pixel", "–"],
    ["Weighted BCE", "Tăng trọng số pixel polyp", "w+ = 5.48"], ["Dice", "Tối ưu độ chồng lấp", "ε = 1"],
    ["BCE + Dice", "Kết hợp pixel và vùng", "–"], ["Focal", "Giảm trọng số pixel dễ", "α = 0.75, γ = 2"],
    ["Tversky", "Phạt FN nặng hơn FP", "α = 0.3, β = 0.7"]], size=13, row_h=0.42, name="Bảng loss")
box(s, 0.5, 4.15, 5.45, 2.65, fill=PANEL, name="Thiết lập chung")
text(s, 0.68, 4.25, 5.1, 2.5, [
    dict(text="Thiết lập chung cho mọi run", size=16, bold=True, color=RED, space_after=5),
    dict(text="AdamW, lr 1e-3, OneCycleLR, mixed precision", size=14, bullet=True, space_after=3),
    dict(text="40 epoch · batch 8 · ảnh 256×256 · seed 42", size=14, bullet=True, space_after=3),
    dict(text="Checkpoint tốt nhất theo val Dice", size=14, bullet=True, space_after=3),
    dict(text="Metric cộng TP/FP/FN trên toàn tập, ngưỡng 0.5", size=14, bullet=True, space_after=3),
    dict(text="Test chỉ chạy một lần, sau khi chốt mô hình", size=14, bullet=True)])
steps = [("0", "Sanity check", "Học thuộc 8 ảnh: Dice 0.991"), ("A", "6 hàm mất mát", "transposed, full skip → BCE"),
         ("B", "3 cách tăng mẫu", "với BCE → bilinear"), ("C", "3 mức skip", "với BCE + bilinear"),
         ("✓", "Chốt theo val Dice", "test 1 lần + TTA"), ("+", "Nâng cao (RQ4)", "ResNet-34, Attention, TTA")]
for k, (b_, h_, d_) in enumerate(steps):
    y = 1.0 + k * 0.97
    box(s, 6.25, y, 3.35, 0.82, fill=TINT if k in (0, 4) else PANEL, name=f"Bước {b_}")
    badge(s, 6.37, y + 0.2, b_, d=0.42, fill=RED if k != 5 else ORANGE, size=14)
    text(s, 6.93, y + 0.06, 2.62, 0.7, [dict(text=h_, size=15, bold=True, space_after=1),
                                       dict(text=d_, size=12.5, color=GREY)], anchor=MSO_ANCHOR.MIDDLE)

s = content("Mô hình nâng cao: ba hướng cải thiện", TAG[3], "Ngoài U-Net tự cài, có thể cải thiện ở encoder, skip hay lúc suy luận?",
            notes=("ResNet-34 U-Net thay encoder bằng ResNet-34 của torchvision, decoder tự viết. Bản khởi tạo ngẫu "
                   "nhiên là đối chứng để tách tác dụng của trọng số ImageNet. Attention gate trên 4 skip. "
                   "TTA trung bình dự đoán ảnh gốc, lật ngang, lật dọc."))
ADV_CARDS = [
    ("1", "ResNet-34 U-Net", "Thay encoder", [
        "Encoder: ResNet-34 torchvision (64 → 512 kênh)",
        "Decoder 5 mức tự viết: bilinear + DoubleConv",
        "Chuẩn hóa mean/std ImageNet trong forward",
        "Hai bản: ImageNet và khởi tạo ngẫu nhiên"], "25.3M tham số"),
    ("2", "Attention U-Net", "Lọc skip connection", [
        "U-Net tự cài + attention gate trên 4 skip",
        "α = σ(ψ · ReLU(Wx·x + Wg·g))",
        "Skip mới = α · x, α ∈ [0, 1] cho từng pixel",
        "Giữ nguyên loss, upsampling, ngân sách"], "8.72M (+88K)"),
    ("3", "Test-time augmentation", "Lúc suy luận", [
        "Dự đoán ảnh gốc, lật ngang, lật dọc",
        "Đảo phép lật rồi trung bình xác suất",
        "Không đổi trọng số mô hình",
        "Áp dụng cho cả 4 mô hình"], "Chi phí suy luận ×3")]
for k, (n_, h_, sub, bullets, foot) in enumerate(ADV_CARDS):
    x = 0.5 + k * 3.05
    box(s, x, 1.1, 2.85, 4.3, fill=PANEL, name=f"Nâng cao {n_}")
    badge(s, x + 0.15, 1.25, n_, d=0.5, fill=RED if k < 2 else ORANGE, size=16)
    text(s, x + 0.78, 1.22, 1.95, 0.6, [dict(text=h_, size=15.5, bold=True, space_after=0),
                                        dict(text=sub, size=12.5, color=RED)], anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.18, 2.0, 2.5, 2.8, [dict(text=b_, size=13.5, bullet=True, space_after=5) for b_ in bullets])
    text(s, x + 0.18, 4.85, 2.5, 0.4, [dict(text=foot, size=14, bold=True, color=GREY)])
takeaway(s, 0.5, 5.6, 9.0, 1.2, [
    [B("Thiết kế đối chứng: "), N("ResNet-34 khởi tạo ngẫu nhiên có cùng kiến trúc và số tham số với bản ImageNet, "
                                  "nên chênh lệch giữa hai bản là tác dụng thuần của tiền huấn luyện.")]], size=14)

# =====================================================================
# 4. Thực nghiệm
# =====================================================================
divider("4. Cài đặt và kết quả thực nghiệm", "13 lượt chạy · RQ1–RQ3 trên U-Net tự cài · RQ4 phần nâng cao")

s = content("Cài đặt thực nghiệm và khả năng tái lập", TAG[4], "Các lượt chạy được tổ chức và kiểm chứng thế nào?",
            notes=("10 run chính chạy trên Colab T4, 3 run nâng cao trên RTX A2000. Notebook chính chạy lại trên "
                   "máy local cho đúng test Dice 0.79547 như Colab."))
for k, (big, small) in enumerate([("13", "lượt chạy chính thức, có nhật ký CSV"),
                                  ("0.79547", "test Dice chạy lại local = Colab"),
                                  ("1 lần", "mở tập test, sau khi chốt mô hình")]):
    stat_card(s, 0.5 + k * 3.07, 1.1, 2.86, 1.25, big, small, fill=TINT if k == 1 else PANEL, name=f"Cài đặt {k+1}")
table(s, 0.5, 2.6, 9.0, [3.0, 1.6, 2.4, 2.0], [
    ["Thí nghiệm", "Số run mới", "GPU", "Phút / run"],
    ["A – 6 hàm mất mát", "6", "Colab Tesla T4", "7.6 – 7.7"],
    ["B – tăng mẫu (dùng lại BCE-transposed)", "2", "Colab Tesla T4", "7.4 – 9.3"],
    ["C – skip (dùng lại bilinear-full)", "2", "Colab Tesla T4", "9.1 – 9.3"],
    ["Nâng cao – ResNet-34 ×2, Attention", "3", "RTX A2000 Laptop", "14.3 – 17.3"]],
      size=13.5, row_h=0.42, name="Bảng cài đặt")
takeaway(s, 0.5, 4.9, 9.0, 1.9, [
    [B("Mã nguồn: "), N("PyTorch 2.5.1; notebook chính + notebook nâng cao; README, requirements.txt.")],
    [B("Công bằng: "), N("cùng split, seed 42, AdamW + OneCycleLR, 40 epoch cho mọi run.")],
    [B("Nhật ký: "), N("experiment_log.csv ghi thời điểm, cấu hình, metric, thời gian và checkpoint của từng run.")]],
         size=14)

# ---- RQ1 ----
s = content("RQ1: BCE cho Dice cao nhất trong 6 loss", TAG[4], "RQ1: hàm mất mát nào phù hợp nhất khi nền chiếm 85% số pixel?",
            notes=("BCE có Dice cao nhất 0.840, BCE + Dice gần bằng. Weighted BCE và Focal đổi precision lấy recall. "
                   "Tversky không tăng recall so với BCE."))
order = ["bce", "bce_dice", "dice", "focal", "weighted_bce", "tversky"]
LBL = {"bce": "BCE", "bce_dice": "BCE+Dice", "dice": "Dice", "focal": "Focal", "weighted_bce": "W-BCE", "tversky": "Tversky"}
ch = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.35, 1.05, 6.0, 4.1, [LBL[l] for l in order],
           [("Dice", [round(lc.loc[l].val_dice, 3) for l in order]),
            ("Precision", [round(lc.loc[l].val_precision, 3) for l in order]),
            ("Recall", [round(lc.loc[l].val_recall, 3) for l in order])], "Biểu đồ loss")
style_chart(ch, 0.6, 0.95, size=12)
value_labels(ch.plots[0].series[0], size=9, color=RED)
source(s, 5.12, "Validation · U-Net, transposed conv, full skip · 40 epoch, seed 42", x=0.5, w=5.8)
for k, (big, small) in enumerate([("0.840", "Dice cao nhất: BCE"), ("0.901 | 0.716", "W-BCE: recall | precision"),
                                  ("4–5×", "dao động cuối của W-BCE, Focal, Tversky so với BCE")]):
    stat_card(s, 6.55, 1.05 + k * 1.4, 2.95, 1.25, big, small, big_size=22, fill=TINT if k == 0 else PANEL,
              name=f"RQ1 số {k+1}")
takeaway(s, 0.5, 5.45, 9.0, 1.4, [
    [B("BCE (0.840) và BCE + Dice (0.837) dẫn đầu; "), N("Dice, Focal, W-BCE, Tversky kém 0.03–0.05.")],
    [N("W-BCE và Focal "), B("đổi precision lấy recall"), N("; Tversky (β > α) không tăng recall: 0.812 < 0.827.")]], size=14)

# ---- RQ2 ----
s = content("RQ2: Dice ngang nhau, chỉ bilinear không có bàn cờ", TAG[4],
            "RQ2: cách tăng mẫu nào tốt hơn, và có gây checkerboard artifact không?", notes=(
                "Ba cách tăng mẫu cho Dice gần như bằng nhau. Phổ tần của logit có đỉnh ở chu kỳ 2 pixel với transposed "
                "conv (5.5 lần) và unpool (6.2 lần); bilinear thì không. Hình là logit sau lọc thông cao."))
ck = stats["checkerboard_peak_ratio"]
_, ph = fit_picture(s, FIG / "fig_checkerboard.png", 0.5, 1.05, 5.6, 3.6, "Hình checkerboard",
                    alt="Logit và ảnh lọc thông cao của 3 cách tăng mẫu")
source(s, 1.05 + ph + 0.02, "Logit (trên) và lọc thông cao (dưới) trên cùng một ảnh val", x=0.5, w=5.6)
table(s, 6.3, 1.05, 3.2, [1.15, 0.65, 0.65, 0.75], [
    ["Cách", "Dice", "Biên", "Đỉnh 2px"],
    ["Bilinear", f"{upc.loc['bilinear'].val_dice:.3f}", f"{upc.loc['bilinear'].val_boundary_accuracy:.3f}", f"{ck['Bilinear + conv']:.1f}"],
    ["Transposed", f"{upc.loc['transpose'].val_dice:.3f}", f"{upc.loc['transpose'].val_boundary_accuracy:.3f}", f"{ck['Transposed conv']:.1f}"],
    ["Unpool", f"{upc.loc['unpool'].val_dice:.3f}", f"{upc.loc['unpool'].val_boundary_accuracy:.3f}", f"{ck['Max-unpooling']:.1f}"]],
      size=12.5, row_h=0.4, hl_rows=(1,), name="Bảng tăng mẫu")
stat_card(s, 6.3, 2.85, 3.2, 1.75, "5.5× | 6.2×", "đỉnh phổ chu kỳ 2 px của transposed | unpool (bilinear: 1.0×)",
          big_size=22, fill=TINT, name="RQ2 số")
takeaway(s, 0.5, 4.95, 9.0, 1.9, [
    [B("Dice chênh ≤ 0.003 "), N("— nhỏ hơn dao động giữa các epoch cuối (~0.0025); bilinear được chọn theo val Dice.")],
    [N("Transposed conv và unpool "), B("tạo lưới chu kỳ 2 px đo được"), N(" trên logit; bilinear thì không.")],
    [N("Bilinear: precision cao nhất (0.899) nhưng biên thấp hơn – mask gọn, “thận trọng” hơn.")]], size=14)

# ---- RQ3 ----
s = content("RQ3: skip quyết định biên và polyp nhỏ", TAG[4], "RQ3: bỏ dần skip connection thì mất gì, và mất ở đâu?",
            notes=("Bỏ skip làm Dice tổng giảm nhẹ 0.009, nhưng độ chính xác biên giảm 0.047 và polyp nhỏ giảm 3.6 "
                   "điểm. Polyp lớn gần như không đổi vì hình khối lớn đã có ở bottleneck."))
sb = stats["skip_by_size"]
ch = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.35, 1.05, 5.6, 3.85, ["Polyp nhỏ", "Polyp vừa", "Polyp lớn"],
           [(k, [round(sb[b][k], 3) for b in ("Nhỏ", "Vừa", "Lớn")]) for k in ("Full", "Half", "None")], "Biểu đồ skip")
style_chart(ch, 0.75, 0.9, size=12)
for sr in ch.plots[0].series:
    value_labels(sr, size=9)
source(s, 4.88, "Dice trung bình theo ảnh trên validation, chia theo tam phân vị diện tích polyp", x=0.5, w=5.4)
table(s, 6.15, 1.05, 3.35, [0.8, 0.85, 0.85, 0.85], [
    ["Skip", "Dice", "Biên", "Nhỏ"],
    ["Full", f"{skc.loc['full'].val_dice:.3f}", f"{skc.loc['full'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['Full']:.3f}"],
    ["Half", f"{skc.loc['half'].val_dice:.3f}", f"{skc.loc['half'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['Half']:.3f}"],
    ["None", f"{skc.loc['none'].val_dice:.3f}", f"{skc.loc['none'].val_boundary_accuracy:.3f}", f"{sb['Nhỏ']['None']:.3f}"]],
      size=13, row_h=0.4, hl_rows=(1,), name="Bảng skip")
stat_card(s, 6.15, 2.85, 3.35, 1.9, "−0.047 | −3.6", "biên | Dice polyp nhỏ (điểm) khi bỏ toàn bộ skip", big_size=24,
          fill=TINT, name="RQ3 số")
takeaway(s, 0.5, 5.25, 9.0, 1.6, [
    [N("Dice tổng chỉ giảm 0.009 vì bị polyp lớn chi phối – "), B("cần phân tích theo kích thước.")],
    [N("Half (giữ enc1, enc2) không mất biên; None mất biên rõ → "), B("thông tin độ phân giải cao đến từ skip nông.")]],
         size=14)

# ---- Test chính thức ----
s = content("Mô hình chính thức trên tập test", TAG[4], "Cấu hình chốt bằng validation hoạt động thế nào trên ảnh chưa thấy?",
            notes=("U-Net + BCE + bilinear + full skip: test Dice 0.795, TTA 0.806. Precision cao hơn recall rõ: lỗi chủ "
                   "yếu là bỏ sót. 51/100 ảnh đạt Dice từ 0.9."))
u = ana["unet"]
table(s, 0.5, 1.05, 5.6, [1.4, 0.84, 0.84, 0.84, 0.84, 0.84], [
    ["Tập", "IoU", "Dice", "Prec.", "Recall", "Biên"],
    ["Validation", "0.725", "0.841", "0.899", "0.789", "0.691"],
    ["Test", f"{final['iou']:.3f}", f"{final['dice']:.3f}", f"{final['precision']:.3f}", f"{final['recall']:.3f}",
     f"{final['boundary_accuracy']:.3f}"],
    ["Test + TTA", "0.675", f"{TTA_OFFICIAL:.3f}", "0.885", "0.740", "–"]], size=13.5, row_h=0.45, hl_rows=(2,),
      name="Bảng test")
for k, (big, small) in enumerate([(f"{final['dice']:.3f}", "test Dice (pixel-level)"),
                                  (f"+{TTA_OFFICIAL - final['dice']:.3f}", "Dice nhờ TTA"),
                                  (f"{u['good_dice_ge_0_9']}/100", "ảnh test đạt Dice ≥ 0.9"),
                                  (f"{u['empty_predictions']}", "ảnh dự đoán rỗng hoàn toàn")]):
    stat_card(s, 6.3 + (k % 2) * 1.62, 1.05 + (k // 2) * 1.2, 1.5, 1.08, big, small, big_size=20, small_size=11.5,
              fill=TINT if k == 0 else PANEL, name=f"Test số {k+1}")
fit_picture(s, ASSETS / "error_map.png", 0.5, 3.45, 5.6, 1.85, "Bản đồ lỗi nhỏ", alt="Bản đồ lỗi hai ca")
text(s, 6.3, 3.6, 3.2, 1.6, [dict(runs=[("■ TP ", dict(color=RGBColor(60, 170, 80), bold=True)),
                                        ("■ FP ", dict(color=RGBColor(220, 50, 50), bold=True)),
                                        ("■ FN", dict(color=RGBColor(50, 90, 230), bold=True))], size=14, space_after=4),
                             dict(text="Trên: polyp 2.6% – báo nhầm trên nếp niêm mạc", size=12.5, space_after=2),
                             dict(text="Dưới: polyp dẹt 37.3% – bỏ sót gần nửa", size=12.5)])
takeaway(s, 0.5, 5.45, 9.0, 1.4, [
    [N("Test Dice thấp hơn val 0.045; "), B("precision 0.867 > recall 0.735 → lỗi chủ yếu là bỏ sót.")],
    [N("TTA tăng Dice 0.010 chủ yếu nhờ precision, đổi lại suy luận chậm gấp 3.")]], size=14)

# ---- RQ4a ----
ADV = [("up_bilinear_bce_full", "U-Net tự cài", "unet"), ("adv_resnet34_scratch_bce_full", "ResNet-34 ngẫu nhiên", "resnet_scratch"),
       ("adv_attention_unet_bce_full", "Attention U-Net", "attention"),
       ("adv_resnet34_pretrained_bce_full", "ResNet-34 ImageNet", "resnet_pre")]
s = content("RQ4: ResNet-34 ImageNet tăng test Dice +0.052", TAG[4],
            "RQ4: tiền huấn luyện, attention gate và TTA cải thiện được bao nhiêu so với U-Net tự cài?", notes=(
                "ResNet-34 tiền huấn luyện đạt test Dice 0.847, TTA 0.853. Bản khởi tạo ngẫu nhiên cùng kiến trúc chỉ "
                "ngang mốc trên val, nên cải thiện đến từ trọng số ImageNet. Attention U-Net tăng nhẹ với chi phí nhỏ."))
ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.35, 1.05, 5.5, 4.25, [n for _, n, _ in ADV],
           [("Test Dice", [round(advt.loc[r].test_dice, 3) for r, _, _ in ADV]),
            ("Test Dice + TTA", [round(advt.loc[r].test_tta_dice, 3) for r, _, _ in ADV])], "Biểu đồ nâng cao")
style_chart(ch, 0.75, 0.88, size=12)
for sr in ch.plots[0].series:
    value_labels(sr, size=10)
table(s, 6.0, 1.05, 3.5, [1.5, 0.7, 0.65, 0.65], [
    ["Mô hình", "Tham số", "ms/ảnh", "Val Dice"]] + [
    [n, f"{advv.loc[r].parameters/1e6:.1f}M", f"{advt.loc[r].ms_per_image:.1f}", f"{advv.loc[r].val_dice:.3f}"]
    for r, n, _ in ADV], size=12, row_h=0.5, hl_rows=(4,), name="Bảng nâng cao")
stat_card(s, 6.0, 3.75, 3.5, 1.5, "+0.042 vs +0.001", "val Dice: ResNet-34 ImageNet vs khởi tạo ngẫu nhiên (cùng kiến trúc)",
          big_size=20, fill=TINT, name="RQ4 số")
takeaway(s, 0.5, 5.5, 9.0, 1.35, [
    [B("Cải thiện đến từ trọng số ImageNet, "), N("không phải từ encoder sâu hơn: test Dice 0.847 (0.853 với TTA).")],
    [N("Đổi lại: tham số gấp 2.9 lần, suy luận 11.0 so với 9.5 ms/ảnh.")]], size=14)

# ---- RQ4b ----
pre, scr, att = ana["resnet_pre"], ana["resnet_scratch"], ana["attention"]
s = content("Tiền huấn luyện: hội tụ sớm và ổn định hơn", TAG[4], "Trọng số ImageNet thay đổi quá trình học như thế nào?",
            notes=("ResNet-34 ImageNet đạt val Dice 0.80 ngay ở epoch 2, các mô hình khác phải tới epoch 23–26. "
                   "Sau 5 epoch: 0.817 so với 0.58. Dao động 5 epoch cuối thấp nhất."))
fit_picture(s, FIG / "fig_adv_curves.png", 0.4, 1.05, 5.3, 4.0, "Đường cong học nâng cao",
            alt="Val Dice theo epoch của 4 mô hình")
source(s, 5.05, "Val Dice theo epoch, cùng optimizer và lịch học", x=0.4, w=5.3)
for k, (big, small) in enumerate([
        (f"Epoch {pre['first_epoch_val_dice_ge_0_80']} vs {u['first_epoch_val_dice_ge_0_80']}",
         "lần đầu đạt val Dice ≥ 0.80: ImageNet vs U-Net tự cài"),
        (f"{pre['val_dice_epoch5']:.3f} vs {u['val_dice_epoch5']:.3f}", "val Dice sau 5 epoch"),
        (f"{pre['last5_std']:.4f}", "độ lệch chuẩn val Dice 5 epoch cuối – thấp nhất")]):
    stat_card(s, 5.9, 1.05 + k * 1.37, 3.6, 1.25, big, small, big_size=22, fill=TINT if k == 0 else PANEL,
              name=f"Hội tụ {k+1}")
takeaway(s, 0.5, 5.45, 9.0, 1.4, [
    [N("ResNet-34 khởi tạo ngẫu nhiên: epoch "), B(f"{scr['first_epoch_val_dice_ge_0_80']}"), N(", sau 5 epoch chỉ "),
     B(f"{scr['val_dice_epoch5']:.3f}"), N(" – giống U-Net tự cài.")],
    [B("Đặc trưng ImageNet "), N("là lợi thế khi chỉ có 800 ảnh train, không phải độ sâu của mạng.")]], size=14)

# ---- RQ4c ----
s = content("Lợi ích lớn nhất ở ca khó: polyp nhỏ, sessile", TAG[4],
            "Mô hình nâng cao cải thiện đều, hay tập trung ở nhóm ảnh nào?", notes=(
                "Dice trung bình theo ảnh trên test. Với polyp sessile (19 ảnh), ResNet-34 ImageNet đạt 0.887 so với "
                "0.679 của U-Net tự cài. Số ca bỏ sót giảm từ 3 xuống 1. Lưu ý mẫu nhỏ."))
groups = [("Nhỏ", "small"), ("Vừa", "medium"), ("Lớn", "large")]
ch = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.35, 1.05, 5.8, 4.0, ["Polyp nhỏ", "Polyp vừa", "Polyp lớn", "Sessile (19)"],
           [(n, [round(ana[k]["dice_by_size"][g], 3) for _, g in groups] + [round(ana[k]["dice_sessile"], 3)])
            for _, n, k in ADV], "Biểu đồ nhóm khó")
style_chart(ch, 0.6, 0.95, colors=[SILVER, SAND, ORANGE, RED], size=11, gap=50)
value_labels(ch.plots[0].series[3], size=9, color=RED)
source(s, 5.03, "Test · Dice trung bình theo ảnh · tam phân vị diện tích: <8%, 8–17%, >17%", x=0.4, w=5.8)
table(s, 6.3, 1.05, 3.2, [1.6, 0.8, 0.8], [["Mô hình", "Bỏ sót", "Dice ≥ 0.9"]] + [
    [n, f"{ana[k]['missed_dice_lt_0_1']}", f"{ana[k]['good_dice_ge_0_9']}"] for _, n, k in ADV],
      size=12.5, row_h=0.5, hl_rows=(4,), name="Bảng bỏ sót")
text(s, 6.3, 3.6, 3.2, 0.5, [dict(text="Bỏ sót: số ảnh Dice < 0.1 (trên 100 ảnh test)", size=11, italic=True, color=MUTED)])
stat_card(s, 6.3, 4.1, 3.2, 1.15, f"{u['dice_sessile']:.3f} → {pre['dice_sessile']:.3f}", "Dice polyp sessile", big_size=22,
          fill=TINT, name="Sessile số")
takeaway(s, 0.5, 5.45, 9.0, 1.4, [
    [N("ResNet-34 ImageNet tăng mạnh nhất ở "), B("polyp nhỏ (0.764 → 0.843) và sessile (+0.21)"),
     N(", số ca bỏ sót 3 → 1.")],
    [N("Thận trọng: nhóm sessile chỉ 19 ảnh; đây là phân tích bổ sung sau khi đã chốt mô hình.")]], size=14)

# ---- RQ4d ----
s = content("Attention gate và TTA: cải thiện nhỏ, chi phí thấp", TAG[4],
            "Attention gate có thật sự “nhìn đúng chỗ”, và TTA đáng giá đến đâu?", notes=(
                "Attention tăng test Dice 0.026 với 88 nghìn tham số. Bản đồ alpha ở skip nông giống bộ dò cạnh, chưa "
                "khu trú vào polyp. TTA tăng 0.005–0.010 cho ba mô hình, không giúp ResNet ngẫu nhiên."))
fit_picture(s, FIG / "fig_attention.png", 0.4, 1.05, 5.0, 3.95, "Bản đồ attention",
            alt="Hệ số attention ở skip độ phân giải cao nhất")
source(s, 5.0, "Hệ số α ở skip nông nhất (att1) trên 3 ảnh test", x=0.4, w=5.0)
table(s, 5.6, 1.05, 3.9, [1.75, 0.7, 0.75, 0.7], [["Mô hình", "Dice", "+ TTA", "Δ"]] + [
    [n, f"{advt.loc[r].test_dice:.3f}", f"{advt.loc[r].test_tta_dice:.3f}",
     f"{advt.loc[r].test_tta_dice - advt.loc[r].test_dice:+.3f}"] for r, n, _ in ADV],
      size=12.5, row_h=0.48, hl_rows=(3,), name="Bảng TTA")
stat_card(s, 5.6, 3.65, 3.9, 1.35, "+0.026 | +88K", "test Dice | tham số của Attention U-Net so với U-Net tự cài",
          big_size=22, fill=TINT, name="Attention số")
takeaway(s, 0.5, 5.4, 9.0, 1.45, [
    [N("Bản đồ α giống "), B("bộ dò cạnh/kết cấu"), N(" hơn là mặt nạ khu trú polyp – không khẳng định “nhìn đúng chỗ”.")],
    [B("TTA +0.005–0.010 "), N("cho 3/4 mô hình, cách rẻ nhất nếu chấp nhận suy luận chậm gấp 3.")]], size=14)

# ---- Trực quan ----
s = content("So sánh trực quan: khác biệt nằm ở ca khó", TAG[4], "Năm ảnh test lấy đều theo diện tích polyp, từ nhỏ tới lớn",
            notes=("Polyp vừa: mọi mô hình gần đúng. Polyp rất nhỏ: chỉ ResNet-34 ImageNet phát hiện, Tversky báo nhầm cả "
                   "khối. Polyp lớn, dẹt: chỉ ResNet-34 ImageNet khoanh được một vùng liền."))
IMG_W = 6.2
picture(s, ASSETS / "qualitative.png", 0.45, 1.55, w=IMG_W, name="Lưới trực quan",
        alt="Năm ảnh test: ảnh gốc, mask thật và dự đoán của 4 mô hình")
for k, lab in enumerate(["Ảnh", "Mask thật", "ResNet-34|ImageNet", "Attention|U-Net", "U-Net|chính thức", "Tversky|(kém nhất)"]):
    text(s, 0.45 + k * IMG_W / 6, 1.02, IMG_W / 6 - 0.04, 0.5,
         [dict(text=ln, size=12, bold=True, color=RED if k == 2 else DARK, align=PP_ALIGN.CENTER, space_after=0)
          for ln in lab.split("|")], anchor=MSO_ANCHOR.BOTTOM)
for k, (h_, d_) in enumerate([
        ("Hàng 1 – polyp 1.2%", "Chỉ ResNet-34 ImageNet phát hiện; U-Net chính thức bỏ sót, Tversky báo nhầm cả khối."),
        ("Hàng 2–4 – polyp vừa", "Các mô hình gần trùng mask thật; khác ở biên và đốm nhiễu."),
        ("Hàng 5 – polyp dẹt 63%", "Chỉ ResNet-34 ImageNet khoanh được vùng liền; mô hình khác ra mảng vụn.")]):
    y = 1.55 + k * 1.75
    box(s, 6.85, y, 2.75, 1.6, fill=TINT if k != 1 else PANEL, name=f"Nhận xét {k+1}")
    text(s, 6.98, y + 0.08, 2.5, 1.45, [dict(text=h_, size=14, bold=True, color=RED, space_after=3),
                                       dict(text=d_, size=13)], anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 5. Thảo luận
# =====================================================================
divider("5. Thảo luận và phân tích", "Vì sao có kết quả này · phân tích lỗi · hạn chế")

s = content("Vì sao có các kết quả này?", TAG[5], notes=(
    "Bốn giải thích: mức mất cân bằng vừa phải và ngưỡng 0.5 cố định; cơ chế sinh checkerboard; skip mang thông tin "
    "độ phân giải cao; tiền huấn luyện quan trọng hơn kiến trúc khi dữ liệu ít."))
WHY = [("1", "BCE thắng các loss “chuyên trị” mất cân bằng",
        "Mất cân bằng chỉ vừa phải (1:5.5). Ở ngưỡng 0.5 cố định, W-BCE và Focal đẩy xác suất lên nên báo nhầm nhiều. "
        "Dice/Tversky tính trên batch 8 ảnh nên gradient dao động theo thành phần batch."),
       ("2", "Checkerboard có nguồn gốc cơ chế",
        "Transposed conv dùng 4 bộ trọng số khác nhau cho mỗi khối 2×2; unpool để 3/4 vị trí bằng 0. "
        "Bilinear nội suy trơn trước khi tích chập nên không có chu kỳ 2 px."),
       ("3", "Skip mang chi tiết độ phân giải cao",
        "Thiếu skip, decoder dựng lại từ bản đồ 16×16: đủ cho hình khối polyp lớn, không đủ cho đường biên và polyp nhỏ."),
       ("4", "Tiền huấn luyện quan trọng hơn kiến trúc",
        "Chỉ 800 ảnh train: đặc trưng cạnh, kết cấu, màu học sẵn từ ImageNet giúp hội tụ từ epoch 2 và tổng quát tốt "
        "hơn, nhất là với polyp nhỏ, dẹt.")]
for k, (n_, h_, d_) in enumerate(WHY):
    x, y = 0.5 + (k % 2) * 4.6, 1.0 + (k // 2) * 2.95
    box(s, x, y, 4.4, 2.75, fill=PANEL if k < 3 else TINT, name=f"Giải thích {n_}")
    badge(s, x + 0.15, y + 0.17, n_, d=0.46, size=15)
    text(s, x + 0.75, y + 0.12, 3.5, 0.6, [dict(text=h_, size=15.5, bold=True)], anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, y + 0.85, 4.0, 1.8, [dict(text=d_, size=14, color=GREY)])

s = content("Phân tích lỗi và hạn chế", TAG[5], "Mô hình sai ở đâu, và kết luận đáng tin đến mức nào?", notes=(
    "Ba dạng lỗi: bỏ sót polyp nhỏ/dẹt, báo nhầm trên nếp gấp và phản xạ, lệch biên vài pixel. Hạn chế lớn nhất là "
    "một seed và tập val/test nhỏ."))
fit_picture(s, FIG / "fig_error_map.png", 0.4, 1.05, 4.6, 5.0, "Bản đồ lỗi 4 ảnh", alt="Bản đồ lỗi TP/FP/FN 4 ảnh test")
source(s, 6.1, "Mô hình chính thức · xanh lá TP · đỏ FP · xanh dương FN", x=0.4, w=4.6)
box(s, 5.2, 1.05, 4.3, 2.55, fill=TINT, name="Ba dạng lỗi")
text(s, 5.38, 1.13, 3.95, 2.4, [
    dict(text="Ba dạng lỗi chính", size=16, bold=True, color=RED, space_after=4),
    dict(text="Bỏ sót polyp rất nhỏ hoặc dẹt → recall 0.735", size=14, bullet=True, space_after=3),
    dict(text="Báo nhầm trên nếp gấp, bọt khí, phản xạ", size=14, bullet=True, space_after=3),
    dict(text="Lệch biên vài pixel → độ chính xác biên 0.67", size=14, bullet=True)])
box(s, 5.2, 3.75, 4.3, 3.05, fill=PANEL, name="Hạn chế")
text(s, 5.38, 3.83, 3.95, 2.9, [
    dict(text="Hạn chế", size=16, bold=True, color=RED, space_after=4),
    dict(text="Một seed: chênh < 0.005 Dice nằm trong nhiễu", size=14, bullet=True, space_after=3),
    dict(text="Val/test chỉ 100 ảnh; sessile 19 ảnh", size=14, bullet=True, space_after=3),
    dict(text="Thí nghiệm tham lam, chưa xét tương tác", size=14, bullet=True, space_after=3),
    dict(text="Ngưỡng 0.5 và tham số loss chưa tinh chỉnh; chưa thử dữ liệu ngoài", size=14, bullet=True)])

# =====================================================================
# 6. Kết luận
# =====================================================================
divider("6. Kết luận và hướng phát triển", "Trả lời bốn câu hỏi nghiên cứu · việc tiếp theo")

s = content("Kết luận: trả lời bốn câu hỏi nghiên cứu", TAG[6], notes=(
    "Trả lời lần lượt RQ1 đến RQ4. Thông điệp chính: với dữ liệu ít, trọng số tiền huấn luyện đóng góp nhiều nhất; "
    "trong U-Net tự cài, loss BCE và skip connection là hai yếu tố quan trọng."))
ANS = [("RQ1", "BCE (Dice 0.840) và BCE + Dice tốt nhất; W-BCE, Focal đổi precision lấy recall; Tversky không tăng recall."),
       ("RQ2", "Ba cách tăng mẫu ngang nhau về Dice (chênh ≤ 0.003); transposed conv và unpool tạo checkerboard 5.5–6.2×."),
       ("RQ3", "Bỏ skip: biên −0.047, polyp nhỏ −3.6 điểm; skip nông mang chi tiết độ phân giải cao."),
       ("RQ4", "ResNet-34 ImageNet: test Dice 0.847 (0.853 TTA), hội tụ từ epoch 2, sessile 0.679 → 0.887; "
               "Attention +0.026; TTA +0.005–0.010.")]
for k, (rq, a) in enumerate(ANS):
    y = 1.0 + k * 1.05
    box(s, 0.5, y, 9.0, 0.92, fill=PANEL if k < 3 else TINT, name=f"Trả lời {rq}")
    badge(s, 0.62, y + 0.17, rq, d=0.58, size=12, fill=RED if k < 3 else ORANGE)
    text(s, 1.38, y, 7.95, 0.92, [dict(text=a, size=14.5)], anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, 0.5, 5.3, 9.0, 1.55, [
    [B("Mô hình chính thức (chọn bằng val): "), N(f"U-Net + BCE + bilinear + full skip, test Dice {final['dice']:.3f} "
                                                 f"({TTA_OFFICIAL:.3f} với TTA).")],
    [B("Thông điệp chính: "), N("khi dữ liệu ít, trọng số tiền huấn luyện đóng góp nhiều hơn mọi thay đổi kiến trúc.")]],
         size=14.5)

s = content("Hướng phát triển", TAG[6], notes="Bốn hướng tiếp theo theo thứ tự ưu tiên.")
NEXT = [("1", "Kết luận chắc chắn hơn", "Chạy 3–5 seed cho mỗi cấu hình, báo cáo trung bình ± độ lệch và kiểm định."),
        ("2", "Tinh chỉnh trên validation", "Ngưỡng quyết định, tham số Focal/Tversky; thử loss nhận biết biên."),
        ("3", "Kết hợp điểm mạnh", "Encoder tiền huấn luyện + attention gate hoặc U-Net++; thêm augment màu sắc."),
        ("4", "Tổng quát hóa và ứng dụng", "Đánh giá chéo trên CVC-ClinicDB; demo Gradio cho ảnh nội soi.")]
for k, (n_, h_, d_) in enumerate(NEXT):
    y = 1.0 + k * 1.45
    box(s, 0.5, y, 9.0, 1.3, fill=PANEL, name=f"Hướng {n_}")
    badge(s, 0.68, y + 0.35, n_, d=0.6, size=17, fill=RED if k < 3 else ORANGE)
    text(s, 1.55, y, 7.8, 1.3, [dict(text=h_, size=17, bold=True, color=RED, space_after=2),
                                dict(text=d_, size=15)], anchor=MSO_ANCHOR.MIDDLE)

# ---- Cảm ơn ----
sldIdLst.append(thanks_id)
for sh in thanks_slide.shapes:
    if sh.has_text_frame and "THANK" in sh.text_frame.text:
        tf = sh.text_frame
        tf.clear()
        r = tf.paragraphs[0].add_run()
        r.text = "XIN CẢM ƠN!"
        set_run(r, 44, True, RED)
        sh.left, sh.width = Inches(4.3), Inches(5.2)
        p = tf.add_paragraph()
        r = p.add_run()
        r.text = "Hỏi & đáp · Phụ lục ở các trang sau"
        set_run(r, 18, False, GREY)
thanks_slide.notes_slide.notes_text_frame.text = "Cảm ơn thầy cô và mời đặt câu hỏi. Phụ lục dùng khi trả lời câu hỏi."

# =====================================================================
# Phụ lục
# =====================================================================
s = content("Phụ lục: đường cong học của 6 hàm mất mát", TAG[0], "Loss nào học ổn định, loss nào dao động?")
fit_picture(s, FIG / "fig_loss_curves.png", 0.5, 1.05, 9.0, 3.5, "Đường cong loss", alt="Val Dice và recall-precision theo epoch")
source(s, 4.45, "(a) Val Dice theo epoch; (b) recall − precision trên validation")
takeaway(s, 0.5, 4.85, 9.0, 1.95, [
    [N("W-BCE và Focal luôn nằm "), B("phía trên 0"), N(" ở hình (b): thiên về recall suốt quá trình học.")],
    [N("BCE và BCE + Dice hội tụ quanh 0 và ổn định nhất (độ lệch chuẩn 5 epoch cuối 0.0025–0.0045).")],
    [N("W-BCE, Focal, Tversky dao động 0.009–0.012 – gấp 4–5 lần BCE.")]], size=14)

s = content("Phụ lục: bảng đầy đủ thí nghiệm A", TAG[0], "Toàn bộ metric validation của 6 hàm mất mát")
rows = [["Loss", "IoU", "Dice", "Prec.", "Recall", "Biên", "Epoch"]]
for l in order:
    r = lc.loc[l]
    rows.append([LBL[l], f"{r.val_iou:.4f}", f"{r.val_dice:.4f}", f"{r.val_precision:.4f}", f"{r.val_recall:.4f}",
                 f"{r.val_boundary_accuracy:.4f}", int(log.loc[f'loss_{l}_full'].best_epoch)])
table(s, 0.5, 1.05, 5.5, [1.1, 0.75, 0.75, 0.75, 0.75, 0.75, 0.65], rows, size=12.5, row_h=0.45, hl_rows=(1,),
      name="Bảng loss đầy đủ")
fit_picture(s, FIG / "fig_loss_pr.png", 6.15, 1.05, 3.4, 3.2, "Precision-recall", alt="Vị trí 6 loss trên mặt phẳng precision–recall")
takeaway(s, 0.5, 4.5, 9.0, 2.3, [
    [N("W-BCE dùng w+ = 5.48 (tỷ lệ nền/polyp trên train); Focal α = 0.75, γ = 2; Tversky α = 0.3, β = 0.7.")],
    [N("Mọi run: U-Net transposed conv, full skip, 7.76M tham số, 7.6–7.7 phút trên T4.")],
    [N("Epoch là epoch có val Dice cao nhất (checkpoint được lưu).")]], size=14)

for half, rows_lbl, src_img, title, cap in [
        (0, "1–5", FIG / "fig_qual_main.jpg", "Phụ lục: 10 ảnh test – thí nghiệm chính",
         "Cột: ảnh, mask, up_bilinear_bce, loss_bce (transposed), up_unpool_bce, loss_tversky (kém nhất)"),
        (1, "1–5", FIG / "fig_qual_adv.jpg", "Phụ lục: 10 ảnh test – phần nâng cao",
         "Cột: ảnh, mask, ResNet-34 ImageNet, Attention U-Net, ResNet-34 ngẫu nhiên, U-Net tự cài")]:
    im = PILImage.open(src_img)
    parts = []
    for j in range(2):
        pth = ASSETS / f"{src_img.stem}_{j}.jpg"
        im.crop((0, j * im.height // 2, im.width, (j + 1) * im.height // 2)).save(pth, quality=90)
        parts.append(pth)
    for j, pth in enumerate(parts):
        s = content(f"{title} ({j + 1}/2)", TAG[0],
                    f"Hàng {1 + 5*j}–{5 + 5*j} trong 10 ảnh test cố định, lấy đều theo diện tích polyp từ nhỏ tới lớn")
        _, ph = fit_picture(s, pth, 0.5, 1.05, 9.0, 5.45, f"Ảnh trực quan {j+1}", alt=cap)
        source(s, 1.05 + ph + 0.05, cap)

s = content("Phụ lục: nhật ký 13 lượt chạy", TAG[0], "Trích experiment_log.csv – mọi run seed 42, 40 epoch, batch 8, lr 1e-3")
rows = [["#", "Run", "Ngày giờ", "GPU", "Val Dice", "Phút"]]
for run, r in log.iterrows():
    rows.append([int(r.stt), run.replace("_full", ""), r.hoan_thanh_luc, "T4" if "Colab" in r.moi_truong else "A2000",
                 f"{r.val_dice:.4f}", f"{r.train_minutes:.1f}"])
table(s, 0.5, 1.05, 9.0, [0.45, 3.45, 2.0, 0.95, 1.15, 1.0], rows, size=12, row_h=0.41, hl_rows=(7, 11),
      name="Bảng nhật ký", left_cols=(1,))

s = content("Phụ lục: phân tích bổ sung phần nâng cao", TAG[0], "Tập test · Dice trung bình theo ảnh (khác Dice pixel-level ở bảng chính)")
rows = [["Chỉ số", "U-Net tự cài", "ResNet ngẫu nhiên", "Attention", "ResNet ImageNet"]]
keys = [k for _, _, k in ADV]
for lab, f in [("Dice TB / trung vị", lambda m: f"{m['dice_mean']:.3f} / {m['dice_median']:.3f}"),
               ("Polyp nhỏ / vừa / lớn", lambda m: " / ".join(f"{m['dice_by_size'][g]:.2f}" for g in ("small", "medium", "large"))),
               ("Sessile / không sessile", lambda m: f"{m['dice_sessile']:.3f} / {m['dice_non_sessile']:.3f}"),
               ("Bỏ sót (Dice < 0.1)", lambda m: str(m["missed_dice_lt_0_1"])),
               ("Dự đoán rỗng", lambda m: str(m["empty_predictions"])),
               ("Ảnh Dice ≥ 0.9", lambda m: str(m["good_dice_ge_0_9"])),
               ("Dice TB với TTA", lambda m: f"{m['tta_dice_mean']:.3f}"),
               ("Epoch đạt val 0.80", lambda m: str(m["first_epoch_val_dice_ge_0_80"]))]:
    rows.append([lab] + [f(ana[k]) for k in keys])
table(s, 0.5, 1.05, 9.0, [2.3, 1.55, 1.75, 1.55, 1.85], rows, size=12.5, row_h=0.48, name="Bảng phân tích bổ sung")
source(s, 5.5, "Sinh bởi slides/make_adv_analysis.py từ checkpoint có sẵn; mô hình đã được chọn bằng validation trước đó.",
       align=PP_ALIGN.LEFT)

if SHORT:
    exec((Path(__file__).parent / "short_deck.py").read_text(encoding="utf-8"))

for k, sl in enumerate(prs.slides, 1):
    sl.part.partname = PackURI(f"/ppt/slides/slide{k}.xml")
prs.core_properties.title = "Phân đoạn ảnh y sinh với U-Net và so sánh các hàm mất mát"
prs.core_properties.author = "Nhóm 4"
prs.save(str(OUT))
print("Đã ghi", OUT, "-", len(prs.slides), "slide")
