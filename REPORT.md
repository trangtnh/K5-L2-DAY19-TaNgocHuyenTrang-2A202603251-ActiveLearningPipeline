# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline` và toàn bộ các vòng `round0`, `round1`, `round2`, với cấu hình `epochs=50`, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** Tổng cộng **30 ảnh** (`R04`: 10 ảnh, `R05`: 10 ảnh, `R06`: 10 ảnh; trong đó có 4 ảnh không có vật đạt tiêu chí gồm `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`) và **97 box** hợp lệ: `car`: **79**, `truck`: **6**, `pedestrian`: **12**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để lấy mẫu phân tầng trải đều theo 7 đoạn ghi trong `data/pool/images/` (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2 ảnh), đồng thời ràng buộc hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train khởi đầu có độ đa dạng bối cảnh, góc nhìn và ánh sáng thay vì dồn vào một đoạn đường duy nhất. Tổng số box sau khi gán 20 ảnh vòng 0 là 39 (`car`: 31, `truck`: 3, `pedestrian`: 5; 4 ảnh trống vật đạt chuẩn).
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ nhất quán `docs/GUIDELINE.md` cho cả bộ test và các vòng train, không đặt thêm quy ước riêng ngoài guideline; với các trường hợp xe pickup có lắp thêm giá/khung chở hàng cao (như `d19_220.jpg` trong tập test) áp dụng đúng mục "Pickup hay truck?" để phân loại `truck`, còn pickup thùng chuẩn gán `car`.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.707 | 0.806 | 0.814 | 0.810 | 0.902 | 0.487 | 0.733 |
| round0 | 20 | 0.741 | 0.880 | 0.835 | 0.857 | 0.946 | 0.500 | 0.775 |
| round1 | 35 | 0.766 | 0.880 | 0.835 | 0.857 | 0.929 | 0.653 | 0.717 |
| round2 | 50 | 0.762 | 0.848 | 0.866 | 0.857 | 0.950 | 0.577 | 0.760 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 58 / 1 / 0 / 9 / 8 | `d19_119.jpg` (`uncertainty = 0.9443`), `d19_051.jpg` (`0.9068`), `d19_086.jpg` (`0.8918`): trong `d19_119.jpg` có rơ-moóc khung lưới tối màu ngược sáng nằm ngay giữa khung hình (vật không được gán nhưng dễ giống đuôi xe) và cụm xe bán tải chuyên dụng bị xe con che khuất một phần ở bên trái, khiến model phân vân cả về sự tồn tại của vật lẫn ranh giới `car`/`truck`. |
| round2 | 15 / 15 | 43 / 0 / 0 / 5 / 1 | `d19_088.jpg` (`uncertainty = 0.7672`), `d19_012.jpg` (`0.6823`), `d19_237.jpg` (`0.6413`): `d19_088.jpg` chứa nhiều xe ở xa gần ngưỡng kích thước 16 px, dãy xe đỗ nối tiếp nhau bên phải dưới bóng cây và một người đi bộ đứng sát cột đèn trong vùng tương phản sáng–tối mạnh; ngoài ra model cũng chọn `d19_048.jpg` và `d19_061.jpg` với 0 box (`uncertainty = 0.5000`), sau khi soát đều là ảnh không có vật đạt chuẩn. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau khi fine-tune từ `baseline` (0 ảnh) đến `round2` (50 ảnh), các chỉ số tổng thể đều tăng rõ rệt: `mAP50` tăng từ **0.707** lên **0.762** (+0.055; đạt đỉnh **0.766** ở `round1`), `Precision` tăng từ **0.806** lên **0.848** (đạt **0.880** ở `round0` và `round1`), `Recall` tăng đều từ **0.814** lên **0.866** (+0.052), và `F1` tăng từ **0.810** lên **0.857**. Xét từng lớp giữa `baseline` và `round2`: `car` tăng từ **0.902** lên **0.950** (+0.048), `truck` tăng từ **0.487** lên **0.577** (+0.090; từng đạt **0.653** ở `round1`), `pedestrian` tăng từ **0.733** lên **0.760** (+0.027; đạt **0.775** ở `round0`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (tăng +0.090 từ 0.487 lên 0.577 ở `round2`, và +0.166 tại `round1`) vì `baseline` COCO có rất nhiều nhận nhầm ở lớp này (`tp=5, fp=10, precision=0.333`), khi học theo định nghĩa của bài lab thì lượng FP giảm mạnh còn 1–2 box. Tuy nhiên AP50 của `truck` vẫn biến động mạnh giữa `round1` (0.653) và `round2` (0.577) do tập test chỉ có 6 box `truck` (chỉ cần thay đổi 1 dự đoán đúng/sai đã làm AP50 đổi lớn) và tập train `round2` không bổ sung thêm mẫu `truck` nào (0 box `truck` trong 15 ảnh `round2`).
  - **Cải thiện ít nhất / khó ổn định nhất:** `pedestrian` (chỉ tăng +0.027 từ 0.733 lên 0.760, và tụt xuống 0.717 ở `round1`). Nguyên nhân là số mẫu `pedestrian` trong dữ liệu train rất ít (5 box ở `round0`, 2 box ở `round1`, 5 box ở `round2` — tổng 12 box trên 50 ảnh), kích thước người thường nhỏ/hẹp và dễ lẫn với bối cảnh tối hoặc người đi xe đạp bị loại trừ theo guideline.
- **Lỗi theo ID ảnh (trên `round2`, với `car`: FN=3, FP=11; `truck`: FN=4, FP=2; `pedestrian`: FN=6, FP=2):**
  - **Ví dụ bỏ sót (FN):** `d19_266.jpg` — trong GT có 4 box `pedestrian`, nhưng model `round2` bỏ sót 2 người tại `(278, 144, 298, 188)` và `(312, 139, 322, 169)` (không có dự đoán `pedestrian` khớp IoU ≥ 0.50). *Giả thuyết:* Người thứ nhất đang cúi người lấy đồ sát cốp sau xe hatchback mở nắp nên dáng người bị che và chồng lấp trực tiếp vào box xe; người thứ hai mặc đồ tối, bề ngang rất hẹp (10 px) và đứng trước hàng cây rậm tối màu nên độ tương phản thấp, model không tách được khỏi nền và nhóm người kế bên. (Ngoài ra, trên `d19_220.jpg`, GT `truck` tại `(151, 136, 239, 185)` cũng bị tính FN của `truck` vì model dự đoán thành `car` với `conf=0.8682`.)
  - **Ví dụ nhận nhầm (FP):** `d19_253.jpg` — model `round2` dự đoán nhầm 1 `pedestrian` ở rìa phải tại `(439.5, 122.6, 465.2, 178.7)` với độ tin cậy `conf = 0.4153` (hiển thị trên `preview.jpg`). *Giả thuyết:* Đây là người đang ngồi đạp xe đạp; theo `docs/GUIDELINE.md`, người đang đạp xe bị bỏ hẳn nên không có GT, nhưng đặc trưng dáng người vẫn giống lớp `person` của COCO trong khi tập train 50 ảnh chưa đủ mẫu âm (hard negative) về người đi xe đạp để đầu phát hiện học cách loại bỏ. (Tương tự, trên `d19_024.jpg`, model dự đoán thêm `car` `conf = 0.5764` tại `(114.9, 147.3, 145.1, 169.5)` ngay trên phần đầu cabin của chính chiếc `truck` đã được gán nhãn.)
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh vòng 0 được chọn ngẫu nhiên phân tầng đều trên 7 đoạn ghi (mỗi ảnh trung bình ~1.95 box, có 4 ảnh trống vật đạt chuẩn), giúp model làm quen bối cảnh chung.
  - Ngược lại, 15 ảnh vòng 1 và 15 ảnh vòng 2 do model chọn theo điểm bất định tập trung mạnh vào các đoạn đường đông phương tiện và tình huống phức tạp (`R07`, `R08`, `R03` chiếm đa số; riêng vòng 1 có trung bình ~4.53 box/ảnh, gấp hơn 2 lần vòng 0), chứa nhiều xe đỗ chồng nhau, xe ngược sáng, rơ-moóc, hoặc các ca biên `car`/`truck` và ngưỡng 16 px. Điều này thể hiện rõ ở số lượng box phải thêm mới/xóa trong `round1.edits.json` (thêm 9, xóa 8 box pre-label).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng ảnh test nhỏ (30 ảnh, chỉ thuộc 3 đoạn ghi `R04`, `R05`, `R06`) và mất cân bằng lớp rõ rệt (`car`: 79 box, trong khi `pedestrian`: 12 box và `truck`: chỉ 6 box). Vì `truck` và `pedestrian` có mẫu test quá ít, chỉ cần 1–2 box thay đổi trạng thái TP/FP/FN là `AP50` của lớp đó và `mAP50` chung dao động mạnh (như `AP50 truck` từ 0.653 ở `round1` xuống 0.577 ở `round2` làm `mAP50` giảm nhẹ từ 0.766 xuống 0.762 dù `Recall` chung tăng từ 0.835 lên 0.866). Do đó không thể dùng chênh lệch vài phần nghìn `mAP50` giữa `round1` và `round2` để kết luận tuyệt đối về chất lượng tổng quát ngoài 3 đoạn ghi này.
- **Điểm dừng và hướng làm tiếp nếu có thêm hai giờ:** Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning bắt buộc theo kế hoạch bài lab và quỹ thời gian làm bài, đồng thời đường cong hiệu năng bắt đầu có dấu hiệu bão hòa nhẹ trên bộ test nhỏ (`F1` giữ ở `0.857`, `mAP50` dao động quanh `0.762–0.766`). Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` trên danh sách `selections/round3.txt` đã sinh và ưu tiên bổ sung mẫu cho hai lớp thiểu số (`truck` và `pedestrian`, gồm cả ca khó như người đi xe đạp để giảm FP); (2) rà soát lại các ca ranh giới `car`/`truck` (pickup lắp khung chở hàng) và dãy xe xa quanh ngưỡng 16 px để tăng độ nhất quán nhãn; (3) thử nghiệm riêng (tách khỏi chuỗi so sánh chuẩn) với cấu hình mở khóa thêm tầng backbone hoặc tăng độ phân giải ảnh để cải thiện nhận diện vật nhỏ.
