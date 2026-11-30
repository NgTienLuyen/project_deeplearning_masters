"""Ghi kịch bản thuyết trình vào phần Notes của BTL_Nhom4_Detai5_Slide_12.pptx (chỉ sửa Notes).

Chạy: py slides/write_notes.py [đường_dẫn_pptx]
Mỗi slide được nhận diện bằng tiêu đề (không phụ thuộc số thứ tự), nên vẫn đúng nếu đổi chỗ slide.
"""
import shutil
import sys
from datetime import datetime
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
DECK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "BTL_Nhom4_Detai5_Slide_12.pptx"

# Khóa = một đoạn chữ đặc trưng nằm trong tiêu đề (hoặc chữ đầu tiên) của slide.
NOTES = {
# ------------------------------------------------------------------ SLIDE CHÍNH
"Phân đoạn ảnh y sinh với U-Net": """[≈ 40 giây]
Kính thưa thầy cô và các bạn.
Em xin đại diện Nhóm 4 trình bày đề tài số 5: “Phân đoạn ảnh y sinh với U-Net và so sánh các hàm mất mát”. Bài toán cụ thể nhóm lựa chọn là phân đoạn polyp đại tràng trên bộ dữ liệu nội soi Kvasir-SEG.
Bài trình bày gồm bốn phần: tổng quan và nghiên cứu liên quan; phương pháp thực hiện; cài đặt và kết quả thực nghiệm; cuối cùng là thảo luận, kết luận và hướng phát triển.
Toàn bộ số liệu trong bài được lấy trực tiếp từ nhật ký 13 lượt huấn luyện mà nhóm đã lưu lại, và có thể tái lập từ mã nguồn đã nộp.""",

"1. Tổng quan đề tài": """[≈ 5 giây – chuyển mục]
Trước hết, em xin đi vào phần thứ nhất: tổng quan đề tài và các nghiên cứu liên quan.""",

"Tổng quan nghiên cứu và đặt vấn đề": """[≈ 1 phút 30 giây]
Polyp đại tràng là tổn thương tiền thân của phần lớn các ca ung thư đại trực tràng. Nếu polyp được phát hiện và khoanh vùng chính xác trong quá trình nội soi, bác sĩ có thể can thiệp cắt bỏ sớm. Vì vậy, bài toán đặt ra là phân đoạn ngữ nghĩa nhị phân: với mỗi pixel của ảnh nội soi, mô hình phải xác định pixel đó thuộc polyp hay thuộc nền.
Bộ dữ liệu Kvasir-SEG gồm 1.000 ảnh nội soi kèm mask do chuyên gia gán nhãn. Bài toán này khó ở ba điểm.
Thứ nhất, kích thước polyp biến thiên rất lớn, từ khoảng 0,5% đến 81% diện tích ảnh, như ba ví dụ phía trên; trong đó 20% số ảnh có polyp chiếm dưới 5% diện tích.
Thứ hai, đường biên polyp thường mờ, màu sắc gần với niêm mạc xung quanh.
Thứ ba là mất cân bằng lớp: trung bình polyp chỉ chiếm 15,4% số pixel, tức là nền nhiều gấp khoảng 5,5 lần.
Từ đó, nhóm đặt ra bốn câu hỏi nghiên cứu.
RQ1: hàm mất mát nào phù hợp nhất trong bối cảnh mất cân bằng lớp?
RQ2: cách tăng mẫu nào trong decoder tốt hơn, và có gây hiện tượng checkerboard hay không?
RQ3: skip connection đóng góp bao nhiêu, và đóng góp ở đâu?
Ba câu hỏi này tương ứng với yêu cầu bắt buộc của đề tài. RQ4 thuộc phần nâng cao: tiền huấn luyện, attention gate và test-time augmentation cải thiện được bao nhiêu so với U-Net tự cài.""",

"Nghiên cứu liên quan và sự phát triển": """[≈ 1 phút 30 giây]
Để trả lời các câu hỏi đó, nhóm khảo sát quá trình phát triển của các kiến trúc phân đoạn ảnh.
Năm 2015, FCN của Long và cộng sự lần đầu thay các tầng kết nối đầy đủ bằng tích chập, cho phép dự đoán dày đặc cho từng pixel. Cùng năm, Ronneberger và cộng sự đề xuất U-Net: kiến trúc encoder–decoder đối xứng, với skip connection nối trực tiếp đặc trưng độ phân giải cao từ encoder sang decoder. U-Net đã giành chiến thắng tại thử thách ISBI 2015 và trở thành kiến trúc chuẩn cho ảnh y sinh.
Các cải tiến sau đó có thể nhóm thành ba hướng.
Hướng thứ nhất là hàm mất mát: V-Net năm 2016 đề xuất Dice loss; năm 2017 có thêm Focal loss và Tversky loss để xử lý mất cân bằng lớp.
Hướng thứ hai là cải tiến đường truyền thông tin giữa encoder và decoder: SegNet dùng max-unpooling theo chỉ số pooling; Attention U-Net năm 2018 thêm cổng chú ý lên skip; U-Net++ dùng skip lồng nhau.
Hướng thứ ba là encoder mạnh hơn: ResUNet++ và PraNet được thiết kế riêng cho polyp và đánh giá trên chính Kvasir-SEG; TransUNet đưa Transformer vào encoder. Đáng chú ý, nnU-Net năm 2021 cho thấy một U-Net được cấu hình tốt vẫn vượt nhiều kiến trúc mới trên 23 bộ dữ liệu.
Các ô có dấu tích là những thành phần nhóm đã trực tiếp cài đặt hoặc sử dụng trong đề tài.
Nhóm chọn U-Net vì ba lý do: skip connection giữ được chi tiết biên, rất quan trọng với polyp nhỏ; mô hình học được với ít dữ liệu nhờ tăng cường; và đây là kiến trúc nền tảng, rất phù hợp để thực hiện các thí nghiệm có kiểm soát. Ngoài ra, nghiên cứu của Odena và cộng sự năm 2016 chỉ ra transposed convolution có thể gây hiện tượng bàn cờ – đây chính là cơ sở cho câu hỏi RQ2.""",

"2. Phương pháp thực hiện": """[≈ 5 giây – chuyển mục]
Tiếp theo, em xin trình bày phần thứ hai: phương pháp thực hiện, gồm dữ liệu, kiến trúc U-Net nhóm tự cài đặt, các hàm mất mát và các mô hình nâng cao.""",

"Dữ liệu Kvasir-SEG và tiền xử lý": """[≈ 1 phút]
Về dữ liệu, ảnh gốc trong Kvasir-SEG có kích thước không đồng nhất. Nhóm đưa toàn bộ về 256×256: ảnh được nội suy bilinear, còn mask dùng nội suy láng giềng gần nhất để giữ nguyên nhãn nhị phân. Do mask được lưu ở định dạng JPEG nên có nhiễu nén, nhóm nhị phân hóa mask với ngưỡng 127.
Dữ liệu được chia thành 800 ảnh huấn luyện, 100 ảnh validation và 100 ảnh test, phân tầng theo năm khoảng diện tích polyp với seed cố định 42. Biểu đồ bên phải cho thấy phân bố tích lũy của ba tập gần như trùng nhau, nghĩa là cả ba tập đều có đủ polyp nhỏ, vừa và lớn. Phép chia được lưu thành file CSV để mọi thí nghiệm dùng đúng cùng một tập dữ liệu.
Tăng cường dữ liệu chỉ áp dụng trên tập huấn luyện, gồm lật ngang, lật dọc, xoay bội số 90 độ, và thay đổi độ sáng, độ tương phản trong khoảng ±15%.
Một lưu ý về dữ liệu: gói 196 ảnh polyp dạng sessile đi kèm thực chất trùng với ảnh trong Kvasir-SEG. Vì vậy nhóm không gộp thêm, nhằm tránh rò rỉ dữ liệu giữa các tập, mà chỉ dùng như một nhãn phụ để phân tích kết quả.""",

"Kiến trúc U-Net tự cài": """[≈ 2 phút]
Đây là kiến trúc U-Net mà nhóm tự cài đặt hoàn toàn bằng PyTorch, không dùng thư viện phân đoạn dựng sẵn. Mỗi thanh trên sơ đồ là một feature map: con số phía trên là số kênh, kích thước ghi phía dưới là độ phân giải không gian.
Nhánh bên trái là encoder – có thể hiểu là nhánh trả lời câu hỏi “trong ảnh có cái gì”. Mỗi mức gồm hai lớp tích chập 3×3, mỗi lớp theo sau bởi BatchNorm và ReLU, rồi đến max-pooling 2×2. Qua mỗi mức, số kênh tăng gấp đôi, từ 32 lên 512, trong khi độ phân giải giảm một nửa, từ 256 xuống 16. Nhờ đó trường tiếp nhận rộng dần và mạng học được ngữ cảnh. Tại bottleneck 16×16, đặc trưng giàu ngữ nghĩa nhưng đã mất nhiều thông tin vị trí.
Nhánh bên phải là decoder – trả lời câu hỏi “vật thể nằm ở đâu”. Ở mỗi mức, khối UpSampler tăng độ phân giải gấp đôi, sau đó ghép nối với feature map cùng mức từ encoder qua skip connection, rồi đi qua hai lớp tích chập. Cuối cùng, một lớp tích chập 1×1 cho ra một giá trị logit cho mỗi pixel.
Sơ đồ cũng chỉ ra ba vị trí nhóm can thiệp để làm thí nghiệm.
Thứ nhất là khối UpSampler, với ba lựa chọn: transposed convolution, nội suy bilinear kèm tích chập, và max-unpooling – tương ứng với RQ2.
Thứ hai là các cổng g1 đến g4 trên skip connection, cho phép giữ đủ, giữ một nửa, hoặc bỏ hoàn toàn skip – tương ứng với RQ3. Cách cài bằng cổng nhân này giữ nguyên kiến trúc và số tham số, nên mọi khác biệt chỉ đến từ thông tin skip.
Thứ ba là thay encoder bằng ResNet-34 hoặc thêm attention gate trên skip – tương ứng với RQ4.
So với bài báo gốc dùng ảnh 572×572, tích chập không padding và số kênh từ 64 đến 1.024, nhóm dùng padding “same”, bổ sung BatchNorm và số kênh cơ sở 32, phù hợp với ảnh 256×256 và tài nguyên GPU hiện có.""",

"Hàm mất mát, quy trình và mô hình nâng cao": """[≈ 1 phút 30 giây]
Về hàm mất mát, nhóm so sánh sáu hàm như trong bảng.
BCE là entropy chéo nhị phân lấy trung bình trên mọi pixel, nên dễ bị lớp nền chi phối. Weighted BCE tăng trọng số cho pixel polyp với hệ số 5,48 – chính là tỷ lệ nền trên polyp đo được trên tập huấn luyện. Dice loss tối ưu trực tiếp độ chồng lấp giữa vùng dự đoán và vùng thật. BCE + Dice kết hợp tín hiệu theo pixel và theo vùng. Focal loss giảm trọng số của các pixel dễ phân loại. Còn Tversky loss, với β bằng 0,7 lớn hơn α bằng 0,3, phạt bỏ sót nặng hơn báo nhầm, với kỳ vọng tăng recall.
Mọi lượt chạy dùng chung một thiết lập: tối ưu AdamW với learning rate 10 mũ trừ 3, lịch học OneCycle, 40 epoch, batch 8, ảnh 256×256 và seed 42.
Quy trình thực nghiệm được thiết kế theo từng bước, mỗi bước chỉ thay đổi một yếu tố. Thí nghiệm A so sánh sáu hàm mất mát và chọn ra BCE. Thí nghiệm B so sánh ba cách tăng mẫu với BCE và chọn bilinear. Thí nghiệm C thực hiện ablation skip connection. Mô hình chính thức được chốt hoàn toàn dựa trên Dice của tập validation; tập test chỉ được mở một lần duy nhất sau đó, nhằm tránh rò rỉ thông tin từ test vào quá trình lựa chọn mô hình.
Ở phần nâng cao, nhóm thử ba hướng: thay encoder bằng ResNet-34 tiền huấn luyện trên ImageNet, kèm một bản khởi tạo ngẫu nhiên cùng kiến trúc để làm đối chứng; Attention U-Net với cổng chú ý trên bốn skip, chỉ thêm khoảng 88 nghìn tham số; và test-time augmentation – lấy trung bình dự đoán trên ảnh gốc, ảnh lật ngang và ảnh lật dọc.""",

"3. Cài đặt và kết quả thực nghiệm": """[≈ 5 giây – chuyển mục]
Sau đây, em xin chuyển sang phần thứ ba: cài đặt và kết quả thực nghiệm.""",

"Cài đặt thực nghiệm": """[≈ 45 giây]
Tổng cộng nhóm thực hiện 13 lượt huấn luyện chính thức. Mười lượt thuộc thí nghiệm A, B, C chạy trên Google Colab với GPU Tesla T4, mỗi lượt khoảng 7 đến 9 phút. Ba lượt của phần nâng cao chạy trên GPU RTX A2000, mỗi lượt khoảng 14 đến 17 phút. Ở thí nghiệm B và C, nhóm tái sử dụng lượt chạy có cấu hình trùng với bước trước thay vì huấn luyện lại.
Để bảo đảm so sánh công bằng, mọi lượt chạy dùng cùng phép chia dữ liệu, cùng seed, cùng optimizer và cùng ngân sách 40 epoch. Mỗi lượt đều được ghi vào nhật ký thí nghiệm, gồm thời điểm, cấu hình, các độ đo và checkpoint.
Về khả năng tái lập, nhóm đã chạy lại toàn bộ notebook chính trên một máy khác và thu được test Dice 0,79547 – trùng khớp hoàn toàn với kết quả trên Colab.""",

"RQ1: BCE cho Dice cao nhất": """[≈ 1 phút 15 giây]
Kết quả của RQ1 được đánh giá trên tập validation.
BCE đạt Dice cao nhất là 0,840; BCE + Dice gần tương đương với 0,837. Bốn hàm còn lại thấp hơn từ 0,03 đến 0,05.
Điểm đáng chú ý là sự đánh đổi giữa precision và recall. Weighted BCE đạt recall cao nhất là 0,901, nhưng precision thấp nhất, chỉ 0,716; Focal loss cũng có xu hướng tương tự. Nói cách khác, hai hàm này giúp mô hình bỏ sót ít hơn nhưng lại báo nhầm nhiều hơn.
Ngược lại với kỳ vọng lý thuyết, Tversky loss dù được cấu hình để ưu tiên recall nhưng chỉ đạt recall 0,812, thấp hơn cả BCE là 0,827.
Ngoài ra, ba hàm Weighted BCE, Focal và Tversky dao động mạnh hơn BCE khoảng 4 đến 5 lần ở các epoch cuối, cho thấy quá trình huấn luyện kém ổn định hơn.
Như vậy, câu trả lời cho RQ1 là: trên Kvasir-SEG, BCE và BCE + Dice là lựa chọn tốt nhất xét theo Dice. Nguyên nhân của kết quả này sẽ được nhóm phân tích ở phần thảo luận.""",

"RQ2–RQ3: tăng mẫu và skip connection": """[≈ 1 phút 45 giây]
Slide này trả lời đồng thời RQ2 và RQ3.
Với RQ2, ba cách tăng mẫu cho Dice gần như bằng nhau, chênh lệch không quá 0,003 – nhỏ hơn cả mức dao động tự nhiên giữa các epoch cuối của cùng một lượt chạy. Tuy nhiên, khi phân tích phổ tần số của bản đồ logit đầu ra, nhóm nhận thấy transposed convolution và max-unpooling tạo ra đỉnh năng lượng ở chu kỳ 2 pixel, lần lượt gấp 5,5 và 6,2 lần mức nền xung quanh, trong khi bilinear chỉ khoảng 1,0 – tức là không có đỉnh. Ba ảnh phía dưới là logit sau khi lọc thông cao: có thể thấy rõ hoa văn lưới bàn cờ ở transposed và unpool, còn bilinear thì trơn. Đây là bằng chứng định lượng cho hiện tượng checkerboard, và là lý do nhóm chọn bilinear kết hợp tích chập.
Với RQ3, khi bỏ dần skip connection, Dice tổng chỉ giảm nhẹ, từ 0,841 xuống 0,832. Nhưng khi phân tích sâu hơn, tác động tập trung đúng vào hai nơi cần thông tin độ phân giải cao: độ chính xác vùng biên giảm 0,047 khi bỏ toàn bộ skip, và Dice của nhóm polyp nhỏ giảm từ 0,822 xuống 0,786. Trong khi đó, polyp lớn gần như không bị ảnh hưởng, vì hình dạng khối lớn đã được mã hóa đủ tại bottleneck.
Điều này cho thấy chỉ nhìn vào một con số Dice tổng là chưa đủ – cần phân tích theo nhóm kích thước và theo vùng biên.""",

"Mô hình chính thức trên tập test": """[≈ 1 phút 15 giây]
Từ ba thí nghiệm trên, mô hình chính thức được chốt theo validation là U-Net với hàm mất mát BCE, tăng mẫu bilinear và đầy đủ skip connection.
Trên tập test – chỉ được mở sau khi đã chốt mô hình – mô hình đạt IoU 0,660 và Dice 0,795, thấp hơn validation khoảng 0,045, phản ánh khoảng cách tổng quát hóa ở mức hợp lý với một tập dữ liệu nhỏ.
Precision đạt 0,867 trong khi recall chỉ 0,735. Điều này có nghĩa là khi mô hình đã khoanh vùng thì khá chính xác, nhưng lỗi chủ yếu là bỏ sót.
Bản đồ lỗi minh họa hai dạng điển hình: màu xanh lá là dự đoán đúng, màu đỏ là báo nhầm, màu xanh dương là bỏ sót. Ở ảnh trên, với polyp nhỏ chiếm 2,6% diện tích, mô hình định vị đúng nhưng báo nhầm thêm trên nếp niêm mạc. Ở ảnh dưới, với polyp dẹt chiếm 37,3%, mô hình bỏ sót gần một nửa tổn thương.
Test-time augmentation giúp tăng Dice thêm 0,010, lên 0,806, chủ yếu nhờ tăng precision, đổi lại thời gian suy luận tăng gấp ba. Trên 100 ảnh test, có 51 ảnh đạt Dice từ 0,9 trở lên.""",

"5. Kết luận và hướng phát triển": """[≈ 5 giây – chuyển mục]
Tiếp theo, em xin chuyển sang phần cuối: kết quả phần nâng cao, thảo luận, kết luận và hướng phát triển. Trước hết là kết quả phần nâng cao, trả lời câu hỏi RQ4.""",

"RQ4: ResNet-34 ImageNet vượt trội": """[≈ 1 phút 45 giây]
Đây là kết quả của phần nâng cao, trả lời RQ4. Biểu đồ bên trái so sánh test Dice của bốn mô hình, có và không có TTA.
ResNet-34 tiền huấn luyện trên ImageNet đạt test Dice 0,847, cao hơn U-Net tự cài 0,052; khi kết hợp TTA đạt 0,853 – kết quả cao nhất trong toàn bộ nghiên cứu.
Câu hỏi đặt ra là: sự cải thiện này đến từ kiến trúc sâu hơn, hay từ trọng số tiền huấn luyện? Để tách bạch hai yếu tố, nhóm huấn luyện thêm một ResNet-34 cùng kiến trúc, cùng số tham số, nhưng khởi tạo ngẫu nhiên. Kết quả trên validation: bản ImageNet tăng 0,042 so với mốc, còn bản khởi tạo ngẫu nhiên chỉ tăng 0,001. Như vậy, gần như toàn bộ lợi ích đến từ trọng số tiền huấn luyện. Điều này còn thể hiện ở tốc độ hội tụ: bản ImageNet đạt val Dice 0,80 ngay từ epoch thứ 2, trong khi U-Net tự cài phải đến epoch thứ 25.
Lợi ích rõ nhất nằm ở các ca khó. Với polyp dạng sessile – loại polyp dẹt, khó phát hiện – Dice trung bình tăng từ 0,679 lên 0,887, và số ảnh bị bỏ sót hoàn toàn giảm từ 3 xuống 1. Tuy nhiên, nhóm sessile trong tập test chỉ có 19 ảnh, nên con số này mang tính tham khảo.
Hai kỹ thuật còn lại cho cải thiện nhỏ hơn: Attention U-Net tăng 0,026 test Dice với chỉ khoảng 88 nghìn tham số bổ sung; còn TTA tăng từ 0,005 đến 0,010 cho ba trong bốn mô hình.""",

"So sánh trực quan": """[≈ 1 phút]
Để minh họa trực quan, nhóm chọn năm ảnh test được lấy đều theo diện tích polyp, từ nhỏ đến lớn. Các cột lần lượt là ảnh gốc, mask thật và dự đoán của bốn mô hình: ResNet-34 ImageNet, Attention U-Net, U-Net chính thức, và Tversky – cấu hình có Dice thấp nhất.
Ở các hàng 2 đến 4, với polyp kích thước vừa, mọi mô hình đều cho kết quả gần trùng với mask thật; khác biệt chỉ nằm ở đường biên và một vài đốm nhiễu.
Khác biệt thực sự xuất hiện ở hai đầu phân bố. Hàng 1 là một polyp rất nhỏ, chỉ chiếm 1,2% ảnh: chỉ ResNet-34 ImageNet phát hiện được, U-Net chính thức bỏ sót hoàn toàn, còn Tversky báo nhầm cả một vùng lớn. Hàng 5 là polyp dẹt chiếm 63% ảnh – ca khó nhất: chỉ ResNet-34 ImageNet khoanh được một vùng liền khối, các mô hình khác chỉ cho các mảng rời rạc.
Quan sát trực quan này nhất quán với các số liệu định lượng ở slide trước.""",

"Thảo luận, kết luận và hướng phát triển": """[≈ 2 phút]
Tổng hợp lại, nhóm xin trả lời bốn câu hỏi nghiên cứu.
RQ1: BCE cho Dice tốt nhất, đạt 0,840; Weighted BCE và Focal đánh đổi precision để lấy recall.
RQ2: ba cách tăng mẫu tương đương về Dice, nhưng transposed convolution và max-unpooling gây hiện tượng bàn cờ đo được.
RQ3: skip connection quyết định chất lượng vùng biên và khả năng phát hiện polyp nhỏ.
RQ4: ResNet-34 tiền huấn luyện đạt test Dice 0,847, và 0,853 khi kết hợp TTA; lợi ích đến từ trọng số tiền huấn luyện.
Nhóm lý giải các kết quả này như sau. Thứ nhất, mức mất cân bằng trên Kvasir-SEG chỉ ở mức vừa phải, khoảng 1 trên 5,5, nên BCE vẫn nhận đủ tín hiệu từ pixel polyp; trong khi với ngưỡng quyết định cố định 0,5, Weighted BCE và Focal đẩy xác suất lên cao nên báo nhầm nhiều hơn. Thứ hai, khi thiếu skip connection, decoder phải khôi phục chi tiết chỉ từ bản đồ 16×16 – đủ cho polyp lớn, nhưng không đủ cho đường biên và polyp nhỏ. Thứ ba, với chỉ 800 ảnh huấn luyện, đặc trưng học sẵn từ ImageNet quan trọng hơn bất kỳ thay đổi kiến trúc nào.
Bên cạnh đó, nghiên cứu còn một số hạn chế: mỗi cấu hình mới chạy với một seed và tập test chỉ có 100 ảnh, nên các chênh lệch nhỏ hơn khoảng 0,005 Dice có thể nằm trong nhiễu; ngưỡng quyết định và tham số của các hàm mất mát chưa được tinh chỉnh.
Hướng phát triển tiếp theo gồm: chạy 3 đến 5 seed để có khoảng tin cậy; tinh chỉnh ngưỡng và tham số trên validation; kết hợp encoder tiền huấn luyện với attention gate; và đánh giá chéo trên bộ dữ liệu CVC-ClinicDB để kiểm tra khả năng tổng quát hóa.""",

"XIN CẢM ƠN": """[≈ 15 giây]
Phần trình bày của nhóm em đến đây là kết thúc. Em xin chân thành cảm ơn thầy cô và các bạn đã chú ý lắng nghe.
Nhóm rất mong nhận được câu hỏi và góp ý. Các bảng số liệu và hình ảnh chi tiết được đặt trong phần phụ lục phía sau để nhóm tham chiếu khi trả lời.""",

# ------------------------------------------------------------------ PHỤ LỤC (dùng khi trả lời câu hỏi)
"Mô hình nâng cao: ba hướng cải thiện": """[Phụ lục – dùng khi được hỏi về cách cài đặt phần nâng cao]
Câu hỏi có thể gặp: “ResNet-34 được nối với decoder như thế nào?”
Trả lời: Nhóm lấy phần stem và bốn khối layer1 đến layer4 của ResNet-34 trong torchvision làm encoder, cho ra các feature map 64, 64, 128, 256 và 512 kênh ở độ phân giải 1/2 đến 1/32. Decoder năm mức do nhóm tự viết, dùng UpSampler bilinear và khối DoubleConv như U-Net gốc. Ảnh đầu vào được chuẩn hóa theo trung bình và độ lệch chuẩn của ImageNet ngay trong hàm forward để khớp với trọng số tiền huấn luyện.
Attention gate: hệ số α bằng sigmoid của ψ nhân ReLU của tổng Wx·x và Wg·g, trong đó x là skip feature, g là tín hiệu từ decoder; skip mới bằng α nhân x. Bản khởi tạo ngẫu nhiên có cùng kiến trúc và số tham số, nên chênh lệch giữa hai bản chính là tác dụng thuần của tiền huấn luyện.""",

"Cài đặt thực nghiệm và khả năng tái lập": """[Phụ lục – dùng khi được hỏi về tính tái lập, tính công bằng]
Câu hỏi có thể gặp: “Làm sao bảo đảm so sánh giữa các cấu hình là công bằng?”
Trả lời: Mọi lượt chạy dùng chung một file chia dữ liệu, cùng seed 42, cùng optimizer AdamW và lịch học OneCycle, cùng 40 epoch. Checkpoint được chọn theo val Dice tốt nhất. Mọi lượt đều ghi vào experiment_log.csv. Nhóm đã chạy lại notebook chính trên máy khác và thu được đúng test Dice 0,79547 như trên Colab.""",

"RQ2: Dice ngang nhau": """[Phụ lục – dùng khi được hỏi cách đo checkerboard]
Câu hỏi có thể gặp: “Nhóm đo hiện tượng bàn cờ như thế nào?”
Trả lời: Nhóm lấy logit của 100 ảnh validation, lọc thông cao bằng toán tử Laplace để loại thành phần trơn, rồi tính phổ công suất bằng biến đổi Fourier. Sau đó so năng lượng tại tần số Nyquist – ứng với chu kỳ 2 pixel – với năng lượng ở các tần số lân cận. Tỷ số xấp xỉ 1 nghĩa là không có dao động tuần hoàn; transposed conv cho 5,5 và unpool cho 6,2.
Nếu được hỏi “vì sao mask cuối không thấy rõ bàn cờ”: vì ở vùng nền logit rất âm, sau khi lấy ngưỡng 0,5 artifact bị che, chỉ lộ ra thành đốm lấm tấm ở vùng xác suất gần ngưỡng.""",

"RQ3: skip quyết định biên": """[Phụ lục – dùng khi được hỏi chi tiết ablation skip]
Chế độ “half” giữ hai skip có độ phân giải cao nhất là enc1 và enc2; “none” bỏ toàn bộ. Skip được tắt bằng cách nhân với 0 trước khi ghép nối, nên ba chế độ có cùng kiến trúc và số tham số.
Độ chính xác vùng biên được tính trên dải rộng ±2 pixel quanh đường biên của mask thật.
Điểm đáng chú ý: “half” không làm giảm độ chính xác biên, còn “none” thì giảm rõ – chứng tỏ thông tin biên chủ yếu đến từ các skip nông, độ phân giải cao.""",

"RQ4: ResNet-34 ImageNet tăng test Dice": """[Phụ lục – dùng khi được hỏi về chi phí của ResNet-34]
Câu hỏi có thể gặp: “Cải thiện có đáng với chi phí không?”
Trả lời: ResNet-34 U-Net có 25,3 triệu tham số, gấp khoảng 2,9 lần U-Net tự cài; thời gian suy luận 11,0 so với 9,5 mili giây mỗi ảnh trên GPU – vẫn đủ nhanh cho ứng dụng thời gian thực. Đổi lại, test Dice tăng 0,052.""",

"Tiền huấn luyện: hội tụ sớm": """[Phụ lục – dùng khi được hỏi về quá trình học]
Bản ImageNet đạt val Dice 0,817 chỉ sau 5 epoch, trong khi U-Net tự cài là 0,576 và ResNet-34 khởi tạo ngẫu nhiên là 0,499. Độ lệch chuẩn val Dice ở 5 epoch cuối của bản ImageNet chỉ 0,0007 – ổn định nhất trong các mô hình. Bản khởi tạo ngẫu nhiên hội tụ giống U-Net tự cài, khẳng định lợi thế đến từ đặc trưng ImageNet chứ không phải độ sâu của mạng.""",

"Lợi ích lớn nhất ở ca khó": """[Phụ lục – dùng khi được hỏi về phân tích theo nhóm ảnh]
Lưu ý khi trả lời: các con số ở slide này là Dice trung bình theo từng ảnh, khác với Dice tính gộp theo pixel ở bảng chính, nên giá trị có thể chênh lệch.
Polyp được chia ba nhóm theo tam phân vị diện tích: dưới 8%, từ 8 đến 17%, và trên 17%. “Bỏ sót” là số ảnh có Dice dưới 0,1. Đây là phân tích bổ sung, thực hiện sau khi mô hình đã được chọn bằng validation, nên không ảnh hưởng đến tính khách quan của việc chọn mô hình.""",

"Attention gate và TTA": """[Phụ lục – dùng khi được hỏi attention có “nhìn đúng chỗ” không]
Trả lời thẳng thắn: bản đồ hệ số α ở skip nông nhất trông giống một bộ dò cạnh và kết cấu hơn là một mặt nạ khu trú vào polyp, và có giá trị cao ở vùng viền đen của ảnh. Vì vậy nhóm không khẳng định attention giúp mô hình “nhìn đúng chỗ”; mức tăng 0,026 có thể đến từ khả năng điều chỉnh độ mạnh của skip theo dữ liệu.
TTA cải thiện 0,005 đến 0,010 cho ba mô hình, riêng ResNet-34 khởi tạo ngẫu nhiên giảm nhẹ 0,001.""",

"Vì sao có các kết quả này": """[Phụ lục – dùng khi được hỏi sâu về nguyên nhân]
Về checkerboard: transposed convolution với kernel 2 và stride 2 dùng bốn bộ trọng số khác nhau cho bốn vị trí trong mỗi khối 2×2 đầu ra, nên dễ sinh dao động chu kỳ 2 pixel; max-unpooling đặt 3/4 vị trí bằng 0 trước khi tích chập. Bilinear nội suy trơn rồi mới tích chập nên không có chu kỳ này.
Về Dice và Tversky: hai hàm này được tính trên cả batch 8 ảnh, nên gradient phụ thuộc vào thành phần của batch – batch có polyp lớn sẽ chi phối – khiến huấn luyện dao động và recall của Tversky không tăng như lý thuyết.""",

"Phân tích lỗi và hạn chế": """[Phụ lục – dùng khi được hỏi về lỗi và độ tin cậy của kết luận]
Ba dạng lỗi chính của mô hình chính thức: bỏ sót polyp rất nhỏ hoặc dẹt, làm recall chỉ đạt 0,735; báo nhầm trên nếp gấp niêm mạc, bọt khí và vùng phản xạ ánh sáng; và lệch biên vài pixel, làm độ chính xác vùng biên chỉ khoảng 0,67.
Về độ tin cậy: mỗi cấu hình chạy một seed, tập validation và test chỉ 100 ảnh, nên các chênh lệch dưới khoảng 0,005 Dice không nên coi là có ý nghĩa thống kê. Thí nghiệm theo trình tự tham lam cũng chưa xét tương tác giữa các yếu tố.""",

"Kết luận: trả lời bốn câu hỏi": """[Phụ lục – bản đầy đủ của phần kết luận]
Thông điệp chính của nghiên cứu: khi dữ liệu huấn luyện ít, trọng số tiền huấn luyện đóng góp nhiều hơn mọi thay đổi về kiến trúc; còn trong U-Net tự cài, hàm mất mát BCE và skip connection là hai yếu tố quan trọng nhất.""",

"Hướng phát triển": """[Phụ lục – hướng phát triển chi tiết]
Bốn hướng theo thứ tự ưu tiên: chạy nhiều seed và kiểm định thống kê; tinh chỉnh ngưỡng quyết định và tham số Focal, Tversky trên validation, thử hàm mất mát nhận biết biên; kết hợp encoder tiền huấn luyện với attention gate hoặc U-Net++; đánh giá chéo trên CVC-ClinicDB và xây dựng bản demo Gradio cho ảnh nội soi.""",

"đường cong học của 6 hàm mất mát": """[Phụ lục – dùng khi được hỏi về độ ổn định của các hàm mất mát]
Hình (a) là val Dice theo epoch; hình (b) là hiệu recall trừ precision. Weighted BCE và Focal luôn nằm phía trên 0, tức là thiên về recall trong suốt quá trình học. BCE và BCE + Dice hội tụ quanh 0 và ổn định nhất.""",

"bảng đầy đủ thí nghiệm A": """[Phụ lục – bảng đầy đủ thí nghiệm A]
Mọi lượt chạy trong thí nghiệm A dùng U-Net với transposed convolution và đầy đủ skip, 7,76 triệu tham số. Cột “Epoch” là epoch có val Dice cao nhất, tại đó checkpoint được lưu.""",

"thí nghiệm chính (1/2)": """[Phụ lục – trực quan 10 ảnh, thí nghiệm chính]
Các cột: ảnh, mask thật, U-Net bilinear BCE, U-Net transposed BCE, U-Net unpool BCE và Tversky – ba cấu hình tốt nhất và một cấu hình kém nhất theo validation. Ảnh được lấy đều theo diện tích polyp, từ nhỏ đến lớn.""",

"thí nghiệm chính (2/2)": """[Phụ lục – trực quan 10 ảnh, thí nghiệm chính (tiếp)]
Ở các ảnh polyp lớn, mask của transposed và unpool có nhiều đốm lấm tấm ở biên hơn bilinear – phù hợp với phân tích hiện tượng bàn cờ. Ảnh cuối là ca khó nhất, mọi cấu hình U-Net tự cài đều thất bại.""",

"phần nâng cao (1/2)": """[Phụ lục – trực quan 10 ảnh, phần nâng cao]
Các cột: ảnh, mask thật, ResNet-34 ImageNet, Attention U-Net, ResNet-34 khởi tạo ngẫu nhiên và U-Net tự cài.""",

"phần nâng cao (2/2)": """[Phụ lục – trực quan 10 ảnh, phần nâng cao (tiếp)]
ResNet-34 ImageNet là mô hình duy nhất khoanh được vùng liền khối ở ca polyp lớn, dẹt cuối cùng.""",

"nhật ký 13 lượt chạy": """[Phụ lục – dùng khi được hỏi về nhật ký thí nghiệm]
Đây là trích đoạn file experiment_log.csv. File đầy đủ có 38 cột, gồm thời điểm, môi trường, toàn bộ cấu hình, seed, các độ đo, thời gian huấn luyện và đường dẫn checkpoint của từng lượt chạy.""",

"phân tích bổ sung phần nâng cao": """[Phụ lục – bảng phân tích bổ sung]
Các số liệu ở đây được tính lại từ checkpoint có sẵn, không huấn luyện thêm, và là Dice trung bình theo ảnh trên tập test. Mô hình đã được chọn bằng validation trước khi thực hiện phân tích này.""",
}


def slide_key_text(slide):
    t = slide.shapes.title
    if t is not None and t.has_text_frame and t.text_frame.text.strip():
        return t.text_frame.text
    texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    return " ".join(texts)


prs = Presentation(str(DECK))
used, missing = set(), []
for i, s in enumerate(prs.slides, 1):
    key_text = " ".join(slide_key_text(s).split())
    match = [k for k in NOTES if k in key_text]
    if not match:
        missing.append((i, key_text[:60]))
        continue
    k = max(match, key=len)      # khóa dài nhất = khớp cụ thể nhất
    s.notes_slide.notes_text_frame.text = NOTES[k]
    used.add(k)
    print(f"{i:2d} ← {k}")

print("Slide chưa có kịch bản:", missing)
print("Khóa không dùng tới:", [k for k in NOTES if k not in used])

backup_dir = ROOT / "slides" / "backup"
backup_dir.mkdir(parents=True, exist_ok=True)
backup = backup_dir / f"{DECK.stem}_truoc_khi_ghi_note_{datetime.now():%Y%m%d_%H%M}.pptx"
shutil.copy2(DECK, backup)
try:
    prs.save(str(DECK))
    print("Đã ghi note vào", DECK, "| bản sao lưu:", backup)
except PermissionError:
    alt = DECK.with_name(DECK.stem + "_co_note.pptx")
    prs.save(str(alt))
    print("File đang mở trong PowerPoint → đã lưu sang", alt, "| bản sao lưu:", backup)
