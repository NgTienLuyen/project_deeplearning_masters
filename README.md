# BTL Học sâu – Nhóm 4 – Đề tài 5
## Phân đoạn ảnh y sinh với U-Net và so sánh các hàm mất mát (Kvasir-SEG)

Tự cài U-Net (không dùng thư viện segmentation dựng sẵn) để phân đoạn polyp trên Kvasir-SEG. Các thí nghiệm gồm: so sánh 6 hàm mất mát, 3 cách upsampling và ablation skip connection. Phần nâng cao so sánh thêm encoder ResNet-34 (tiền huấn luyện và khởi tạo ngẫu nhiên) và Attention U-Net.

- **Giảng viên hướng dẫn:** TS. Đặng Tuấn Linh
- **Nhóm 4:** Nguyễn Tiến Luyện (nhóm trưởng), Lattana Aphixay, Trần Thanh Lâm, Đỗ Tiến Dương. Xem [phân công](#7-phân-công-nhiệm-vụ).

---

**Sản phẩm nộp:**

| Sản phẩm | File |
|---|---|
| Báo cáo tiểu luận (PDF và Word) | `BTL_Nhom4_Detai5_TieuLuan.pdf`, `BTL_Nhom4_Detai5_TieuLuan.docx` |
| Slide bảo vệ (PowerPoint và PDF) | `BTL_Nhom4_Detai5_Slide.pptx`, `BTL_Nhom4_Detai5_Slide.pdf` |
| Notebook tái lập kết quả chính | `BTL_Nhom4_Detai5_Unet_YKhoa.ipynb` |
| Notebook phần nâng cao | `BTL_Nhom4_Detai5_NangCao.ipynb` |
| Nhật ký thí nghiệm | `experiment_log.csv` |
| Mô hình đã huấn luyện (13 checkpoint) | `Project/runs/*/best_model.pt` |
| Ứng dụng web demo (Streamlit, điểm cộng) | `demo/app.py` – chạy bằng `chay_demo.bat` |

## 1. Cấu trúc thư mục

```
BTL_Nhom4_Detai5_UNet_Polyp/
├── README.md, requirements.txt, LICENSE
├── BTL_Nhom4_Detai5_Unet_YKhoa.ipynb      ← NOTEBOOK CHÍNH (đã chạy, có output)
├── BTL_Nhom4_Detai5_NangCao.ipynb         ← notebook phần nâng cao (đã chạy, có output)
├── BTL_Nhom4_Detai5_TieuLuan.pdf / .docx  ← báo cáo tiểu luận
├── BTL_Nhom4_Detai5_Slide.pptx / .pdf     ← slide bảo vệ (19 slide chính + 20 slide phụ lục)
├── experiment_log.csv, make_experiment_log.py   ← nhật ký 13 lượt chạy + script sinh lại
├── chay_demo.bat                          ← bấm đúp để mở ứng dụng demo
├── demo/                                  ← ứng dụng Streamlit
│   ├── app.py, models.py (trích nguyên văn từ notebook)
│   └── samples/                           ← 8 ảnh test kèm mask để demo
├── report/
│   ├── make_figures.py                    ← hình kết quả dùng trong báo cáo
│   ├── make_extra_analysis.py             ← phân tích bổ sung: ngưỡng, phân bố xác suất, Dice theo ảnh
│   └── figures/                           ← hình và số liệu (stats.json, extra_stats.json)
├── slides/                                ← script sinh hình và phân tích cho slide, assets/
└── Project/
    ├── DeepLearningAndApplications/       ← kvasir-seg.zip, kvasir-sessile.zip (không có trên Git)
    ├── splits/                            ← train/val/test.csv (800/100/100), cố định
    ├── runs/<run_name>/                   ← config.json, history.csv, summary.json, best_model.pt
    ├── colab_original/                    ← bản sao kết quả gốc từ Colab
    └── *.csv, *.json, *.png               ← bảng và hình kết quả do notebook sinh ra
```

> **Bản trên GitHub:** checkpoint `*.pt` được lưu bằng **Git LFS** – cần `git lfs install` trước khi clone
> (hoặc `git lfs pull` sau khi clone). Dữ liệu Kvasir-SEG **không** được đẩy lên Git; khi chạy, notebook tự tải
> từ Google Drive của môn học (mục 3), hoặc bạn đặt hai file zip vào `Project/DeepLearningAndApplications/`.

## 2. Cài đặt môi trường

Yêu cầu: Python 3.11 và GPU NVIDIA (driver hỗ trợ CUDA 12.4) để train trong thời gian hợp lý. Không có GPU thì vẫn chạy được trên CPU, nhưng train rất chậm. Phần đánh giá dùng checkpoint có sẵn thì CPU vẫn ổn.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Kiểm tra GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> Wheel `torch 2.5.1+cu124` nặng khoảng 2,5 GB. Nếu pip tải bị treo, tải file `.whl` trực tiếp từ `https://download.pytorch.org/whl/cu124/` rồi chạy `pip install <file.whl>`.

**Trên Google Colab:** chỉ cần mở notebook và chạy toàn bộ. Notebook tự mount Drive, tự tải dữ liệu bằng `gdown` và lưu kết quả vào `MyDrive/BTL_Nhom4_Detai5/outputs_full`.

## 3. Dữ liệu

Nguồn: [Google Drive của môn học](https://drive.google.com/drive/folders/1sOktLOcja2te-raBPpVAExvNjEeU5ypI), gồm 1000 ảnh Kvasir-SEG cùng mask, và 196 ảnh thuộc tập con polyp *sessile*.

Đặt hai file zip vào `Project/DeepLearningAndApplications/`:

```
Project/DeepLearningAndApplications/kvasir-seg.zip
Project/DeepLearningAndApplications/kvasir-sessile.zip
```

Notebook tự giải nén vào `extracted/`. Nếu không thấy dữ liệu, notebook thử tải bằng `gdown`.

Split cố định 800/100/100 được lưu sẵn ở `Project/splits/`. Split này được phân tầng theo 5 khoảng (quintile) tỉ lệ diện tích polyp, seed 42. Notebook luôn đọc lại split này thay vì chia lại, nên kết quả khớp với các run đã train.

Muốn đặt `Project/` ở chỗ khác thì đặt biến môi trường `BTL_PROJECT_ROOT` trỏ tới thư mục đó trước khi mở Jupyter.

## 4. Chạy thí nghiệm

Mở notebook bằng Jupyter hoặc VS Code, chọn kernel `.venv` rồi **Run All**. Thư mục làm việc phải là thư mục chứa notebook.

### 4.1. Notebook chính: `BTL_Nhom4_Detai5_Unet_YKhoa.ipynb`

Thứ tự thực hiện:

1. Kiểm tra và phân tích dữ liệu, sau đó chia tập.
2. Overfit check trên 8 ảnh.
3. So sánh 6 loss: BCE, Weighted BCE, Dice, BCE+Dice, Focal, Tversky. Upsampling dùng transposed conv.
4. So sánh upsampling với `BEST_LOSS = "bce"`: transpose, bilinear+conv, max-unpooling.
5. Ablation skip connection với `BEST_UP_MODE = "bilinear"`: full, half, none.
6. Chọn mô hình theo **val Dice** (kết quả: `up_bilinear_bce_full`).
7. Đánh giá trên test, trực quan hóa 10 ảnh, error map, rồi chạy TTA.

Mỗi khối được bật hoặc tắt bằng cờ `RUN_*` ở đầu cell tương ứng.

### 4.2. Notebook nâng cao: `BTL_Nhom4_Detai5_NangCao.ipynb`

Notebook này dùng chung pipeline với notebook chính, gồm dữ liệu, split, loss, metric và `run_experiment`. Nó train 3 mô hình với BCE, upsampling bilinear và 40 epoch:

| Run | Mô tả |
|---|---|
| `adv_resnet34_pretrained_bce_full` | Encoder ResNet-34 (torchvision), trọng số ImageNet |
| `adv_resnet34_scratch_bce_full` | Cùng kiến trúc nhưng khởi tạo ngẫu nhiên (đối chứng) |
| `adv_attention_unet_bce_full` | U-Net tự cài + attention gate trên 4 skip |

Sau khi train, notebook so sánh các mô hình trên val, sau đó trên test (có và không có TTA, đo cả thời gian suy luận), rồi trực quan hóa 10 ảnh và bản đồ attention. Cờ `ADV_SMOKE = True` chạy thử nhanh với 2 epoch.

Lần đầu chạy, torchvision sẽ tải trọng số ResNet-34 (khoảng 83 MB) về `~/.cache/torch`.

### 4.3. Dùng lại kết quả hay train lại

`run_experiment` **bỏ qua việc train** nếu `Project/runs/<run_name>/summary.json` đã tồn tại. Khi đó nó chỉ nạp kết quả và checkpoint. Vì vậy Run All trên thư mục đã có `runs/` sẽ tái tạo toàn bộ bảng và hình trong vài phút.

Muốn train lại từ đầu, xóa thư mục `Project/runs/<run_name>` tương ứng hoặc gọi `run_experiment(config, force=True)`.

Thời gian tham khảo cho 1 run 40 epoch:
- Khoảng 7–9 phút trên Colab Tesla T4.
- Khoảng 14–17 phút cho mô hình nâng cao trên RTX A2000 Laptop.

Trên Windows, notebook đặt `NUM_WORKERS = 0` vì DataLoader nhiều worker không pickle được Dataset định nghĩa trong notebook.

### 4.4. Chạy headless (không mở giao diện)

```powershell
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output out.ipynb BTL_Nhom4_Detai5_NangCao.ipynb
```

Lệnh trên cần cài thêm `nbconvert`. Cách khác là chạy bằng `nbclient` trong Python.

### 4.5. Ứng dụng demo web (Streamlit)

Ứng dụng dùng trực tiếp các checkpoint trong `Project/runs/`, không cần train lại.

```powershell
py -m streamlit run demo/app.py
```

Trên Windows có thể bấm đúp `chay_demo.bat`. Trình duyệt mở tại http://localhost:8501.

Ứng dụng có bốn tab:
- **Phân đoạn**: chọn mô hình, ngưỡng và bật/tắt TTA ở thanh bên. Chọn một trong 8 ảnh test mẫu có sẵn trong `demo/samples/` (mỗi ảnh có mask thật nên app tính được Dice/IoU), hoặc tải ảnh nội soi của bạn lên. Kết quả gồm lớp phủ vùng polyp, bản đồ xác suất, bản đồ lỗi TP/FP/FN và thời gian suy luận.
- **So sánh mô hình**: chạy nhiều mô hình trên cùng một ảnh và xếp hạng theo Dice.
- **Kết quả thực nghiệm**: các bảng kết quả đọc từ file CSV trong `Project/`.
- **Giới thiệu**: mô tả ngắn quy trình xử lý và các mô hình.

`demo/models.py` được trích nguyên văn từ hai notebook, nên kiến trúc khớp đúng checkpoint.

### 4.6. Sinh lại hình và phân tích cho báo cáo, slide

Các script này chỉ dùng checkpoint và file kết quả có sẵn, không train lại (cần dữ liệu Kvasir-SEG ở mục 3):

```powershell
py report/make_figures.py          # hình kết quả chính -> report/figures/
py report/make_extra_analysis.py   # ngưỡng quyết định, phân bố xác suất, Dice theo ảnh -> report/figures/
py slides/make_adv_analysis.py     # số liệu phần nâng cao -> slides/assets/adv_analysis.json
py slides/make_slide_assets.py     # hình gọn cho slide -> slides/assets/
```

## 5. Nhật ký thí nghiệm

`experiment_log.csv` có một dòng cho mỗi run, tổng cộng 13 run. Mỗi dòng gồm:
- Nhóm thí nghiệm, notebook, môi trường chạy và thời điểm hoàn thành.
- Toàn bộ siêu tham số: kiến trúc, loss, upsampling, skip, lr, epoch, batch, seed…
- Epoch tốt nhất và các metric trên val.
- Số tham số và thời gian train.
- Metric test nếu có, kèm ghi chú.

Sinh lại file sau khi có run mới:

```powershell
py make_experiment_log.py
```

## 6. Kết quả chính

Tất cả các run dùng chung split, seed 42 và 40 epoch. Mô hình được chọn theo val Dice. Test set chỉ dùng để báo cáo.

**Mô hình chính thức (U-Net tự cài, BCE, bilinear, skip đầy đủ):**

| | IoU | Dice | Precision | Recall | Boundary acc. |
|---|---|---|---|---|---|
| Val | 0.725 | 0.841 | 0.899 | 0.789 | 0.691 |
| Test | 0.660 | 0.795 | 0.867 | 0.735 | 0.675 |
| Test + TTA | 0.675 | 0.806 | | | |

**Phần nâng cao (test):**

| Mô hình | Val Dice | Test Dice | Test Dice + TTA | Tham số | ms/ảnh |
|---|---|---|---|---|---|
| ResNet-34 U-Net (ImageNet) | **0.883** | **0.847** | **0.853** | 25,3 triệu | 11,0 |
| Attention U-Net | 0.848 | 0.821 | 0.828 | 8,7 triệu | 10,4 |
| ResNet-34 U-Net (ngẫu nhiên) | 0.842 | 0.814 | 0.813 | 25,3 triệu | 12,6 |
| U-Net tự cài (mốc) | 0.841 | 0.795 | 0.806 | 8,6 triệu | 9,5 |

Khi chạy lại notebook chính trên máy local, test Dice đạt 0.79547, trùng tới từng chữ số với kết quả trên Colab.

## 7. Phân công nhiệm vụ

Mỗi thành viên phụ trách khoảng 25% khối lượng và đều trực tiếp lập trình (chi tiết ở Phụ lục A của báo cáo và slide 18).

| Thành viên | MSHV | Lập trình | Thực nghiệm, báo cáo, slide | Đóng góp |
|---|---|---|---|---|
| Nguyễn Tiến Luyện (nhóm trưởng) | 20262090M | U-Net (encoder, bottleneck, decoder), 3 cách upsampling, 3 chế độ skip; kiểm tra kích thước tensor, tích hợp mã nguồn chung | RQ2 (upsampling), RQ3 (skip connection); viết và trình bày kiến trúc U-Net và kết quả hai thí nghiệm | 25% |
| Lattana Aphixay | 20262696M | Xử lý ảnh–mask, chia tập, Dataset, augmentation, DataLoader; metric, đánh giá mô hình, TTA, đo tốc độ suy luận | Thống kê dữ liệu, đánh giá mô hình chính thức, hình so sánh 10 ảnh, bản đồ lỗi, bảng có/không TTA; viết và trình bày dữ liệu, độ đo, đánh giá | 25% |
| Trần Thanh Lâm | 20262440M | 6 hàm mất mát, vòng lặp huấn luyện, optimizer/scheduler, checkpoint và log; kiểm tra gradient, overfit trên tập nhỏ | RQ1 (so sánh 6 loss): đường cong học, bảng kết quả, precision–recall, độ ổn định; viết và trình bày hàm mất mát, quy trình huấn luyện | 25% |
| Đỗ Tiến Dương | 20262449M | ResNet-34 U-Net (ImageNet và khởi tạo ngẫu nhiên), AttentionGate, Attention U-Net, trực quan hóa attention | RQ4 (ba cấu hình nâng cao so với U-Net cơ bản, tác dụng của tiền huấn luyện và attention); viết và trình bày mô hình nâng cao, hạn chế, hướng phát triển | 25% |

Cả nhóm dùng chung dữ liệu, split, seed, hàm huấn luyện và độ đo; nhóm trưởng tích hợp các phần vào mã nguồn chung. Thời lượng thuyết trình chia đều khoảng 1/4 mỗi người. Kiểm tra chéo theo vòng: Luyện → Lâm → Dương → Lattana → Luyện (mỗi người kiểm tra phần của người tiếp theo). Mức 25% là tỷ trọng dự kiến khi phân công.

## 8. Khai báo sử dụng công cụ AI

- **Claude (Anthropic), qua Claude Code** đã hỗ trợ các việc sau:
  - Cài môi trường trên máy local.
  - Sửa notebook để chạy được ngoài Colab: đường dẫn, `NUM_WORKERS` trên Windows, đọc lại split có sẵn.
  - Viết notebook nâng cao: ResNet-34 U-Net, Attention U-Net, so sánh và TTA.
  - Viết README, `requirements.txt`, script sinh nhật ký thí nghiệm và các script sinh hình, phân tích bổ sung.
  - Dựng slide, viết ứng dụng demo Streamlit và soạn bản nháp báo cáo tiểu luận.
- Toàn bộ kết quả số trong báo cáo và slide đều lấy từ các file trong `Project/` do notebook sinh ra. Nhóm đã đọc, kiểm tra và chỉnh sửa lại toàn bộ (xem Phụ lục B của báo cáo).
