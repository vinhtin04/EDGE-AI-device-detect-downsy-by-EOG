# Thiết Bị Edge-AI Cảnh Báo Buồn Ngủ Dựa Trên Tín Hiệu EOG Cho Lái Xe Đường Dài

Hệ thống giám sát thời gian thực sử dụng tín hiệu điện nhãn đồ (EOG) kết hợp công nghệ Trí tuệ nhân tạo tại biên (Edge-AI) nhằm phát hiện sớm trạng thái buồn ngủ, mất tập trung của tài xế, giúp giảm thiểu tai nạn giao thông.

## 📌 Thành viên thực hiện
* **Nguyễn Duy Hải Long** - Phụ trách chính Phần cứng, Kiểm thử, Thiết kế cơ khí.
* **Ngô Quang Vinh** - Phụ trách chính Phần mềm, Mô hình AI, Thuật toán.
* **Giảng viên hướng dẫn:** TS. Đào Việt Hùng & TS. Hàn Huy Dũng.
* *Đơn vị công tác:* Trường Điện - Điện tử, Đại học Bách Khoa Hà Nội.

---

## 🛠️ Kiến Trúc Hệ Thống

Hệ thống được thiết kế theo cấu trúc module gọn nhẹ đeo trên người bao gồm:
* **Kính gọng chuyên dụng:** Tích hợp các điện cực bề mặt Ag/AgCl tại các vị trí xung quanh hốc mắt để thu nhận tín hiệu điện mắt (EOG) sinh lý.
* **Mạch điều khiển trung tâm (Đeo trước ngực):** Trái tim của hệ thống là vi điều khiển **ESP32** thực hiện thu thập dữ liệu thô, lọc số nhiễu theo thời gian thực và chạy trực tiếp mô hình **Edge-AI (1D-CNN)**. Hệ thống sẽ phát tín hiệu cảnh báo bằng còi báo và LED tại chỗ ngay khi phát hiện trạng thái nhắm mắt kéo dài vượt ngưỡng an toàn.

---

## ⚙️ Thông Số Kỹ Thuật & Phần Cứng

* **Vi xử lý biên:** ESP32 Dual-Core 32-bit Xtensa LX6.
* **Khối tiền xử lý tương tự (AFE):** IC chuyên dụng **AD8232**.
    * *Hiệu chỉnh đặc biệt:* Tần số cắt bộ lọc thông cao chặn DC được hạ từ 5 Hz xuống **0.1 Hz** (thay tụ đầu vào từ 22µF xuống **10µF**) giúp bảo toàn thành phần DC (baseline) để phân biệt trạng thái nhắm mắt kéo dài và nháy mắt sinh lý.
    * *Thời gian quá độ:* Giảm từ 22.7 giây xuống **1.59 giây**, giúp khôi phục đường nền tức thời sau nhiễu động học.
* **Quản lý năng lượng:** * Nguồn cấp: 2 pin Li-Po 3.7V mắc nối tiếp (Danh định 7.4V) phối hợp mạch sạc và mạch bảo vệ pin.
    * Ổn áp: Sử dụng IC LDO **MCP1700** ổn áp trực tiếp từ pin xuống 3.3V cấp cho khối EOG để tối ưu dòng rò và tiết kiệm không gian.
    * Công suất tiêu thụ trung bình: **380 mW** (Chế độ giám sát liên tục).
    * Thời gian hoạt động liên tục: **35 đến 42 giờ** sau một lần sạc đầy.
* **Kích thước vật lý bo mạch:** Footprint siêu tinh gọn $55 \times 65 \times 25$ mm.

---

## 🧠 Giải Pháp Phần Mềm & Mô Hình AI

### 1. Luồng Tiền Xử Lý Tín Hiệu (Data Preprocessing)
Tín hiệu thô $S_{raw}(n)$ từ hốc mắt qua các bước rời rạc:
* **Lọc số thông dải:** Bộ lọc kỹ thuật số Butterworth băng thông hẹp từ **0.001 Hz đến 30 Hz** nhằm triệt tiêu nhiễu lưới điện 50Hz và nhiễu cơ mặt (EMG).
* **Chuẩn hóa Z-score:** Đưa chuỗi dữ liệu về phân phối chuẩn ($\mu=0, \sigma=1$), loại bỏ sự bất đồng nhất biên độ sinh học giữa các tài xế.
* **Phân tách song song 2 Kênh (Dual-Channel):**
    * *Kênh 1 (Morphological Channel):* Giữ trọn cấu trúc hình thái biên độ nguyên bản.
    * *Kênh 2 (Temporal Gradient Channel):* Sử dụng bộ lọc đạo hàm bậc một để trích xuất vận tốc và xu hướng biến thiên tức thời.
* **Cửa sổ trượt (Sliding Window):** Kích thước cửa sổ 200 mẫu (Window size = 200), độ gối chồng 90% (Overlap = 90%) đảm bảo phản hồi real-time.

### 2. Kiến Trúc Mạng Lai 1D-CNN lai Thuật Toán Ngưỡng (Hybrid Framework)
* **Quy mô mạng:** Siêu mỏng nhẹ chỉ chứa **6,947 tham số**.
* **ResBlock 1:** Conv1D ($f=16, k=3$) + ReLU + BatchNorm + MaxPooling.
* **ResBlock 2:** Conv1D ($f=16, k=5$) + ReLU + BatchNorm + MaxPooling nhằm mở rộng trường thụ cảm ngữ cảnh.
* **Dense & Softmax:** Đầu ra phân loại 3 trạng thái: `Flat` (bình thường), `Rising` (sườn lên - bắt đầu nhắm mắt), `Falling` (sườn xuống - bắt đầu mở mắt).
* **Cơ chế Hậu Xử Lý Quyết Định Lai (Hybrid Fallback):**
    * Khi mô hình 1D-CNN đạt độ tự tin cao ($\ge 60\%$), kết quả phân lớp được áp dụng trực tiếp.
    * Khi rơi vào vùng cận biên có độ tự tin thấp ($< 60\%$), hệ thống bọc lót bằng thuật toán phân ngưỡng đạo hàm thích nghi bổ trợ (Adaptive Threshold) theo tỷ lệ hỗn hợp **70% AI : 30% Ngưỡng** để triệt tiêu báo động giả do xe xóc hoặc đảo mắt.
* **Thuật toán an toàn cách ly dữ liệu:** Tự động giám sát biên độ/tần số; nếu điện cực lỏng hoặc rơi, hệ thống cô lập dòng dữ liệu lỗi, tạm dừng suy luận AI và phát tín hiệu cảnh báo ngắt kết nối phần cứng.

---

## 📈 Kết Quả Thực Nghiệm & Kiểm Thử

Mô hình được huấn luyện trên bộ dữ liệu thực nghiệm độc lập (In-lab dataset) gồm **3,212 cửa sổ mẫu** thu thập từ 10 tình nguyện viên kết hợp **600 bộ dữ liệu nhiễu vehicular** thu thập trực tiếp trên xe thực tế.

* **Độ chính xác toàn cục (Accuracy):** Đạt **91%**.
* **Độ nhạy trung bình (Recall):** Đạt **90.8%** (hạn chế tối đa bỏ sót pha buồn ngủ nguy hiểm).
* **Chỉ số AUC (Diện tích dưới đường cong ROC):** `Rising` (0.99), `Falling` (0.99), `Flat` (0.97).
* **Kiểm thử thực địa xuyên đêm (Quốc lộ 5):** Thiết bị đeo công thái học (gọng kính công nghiệp nhẹ) duy trì khả năng nhận diện nhắm mắt kéo dài bền bỉ trong cabin xe chạy thực tế ở điều kiện rung lắc mạnh và thiếu sáng ban đêm.

---

## Các giải thưởng dự án này đạt được
* Giải nhất miến bắc cuộc thi VDEC-2025 (Cuộc thi sáng tạo và thiết kế kỹ thuât Việt Nam năm 2025)
* Giải khuyến khích cuộc thi VDEC-2025 (Cuộc thi sáng tạo và thiết kế kỹ thuât Việt Nam năm 2025)
* Giải ba cấp trường cuộc thị sinh viên nghiên cứu khoa học Đại học Bách Khoa Hà Nội năm 2026
* Giải nhì cấp đại học cuộc thị sinh viên nghiên cứu khoa học Đại học Bách Khoa Hà Nội năm 2026
* Giải nhất hội đồng bảo vệ tốt nghiệp Đại học Bách Khoa Hà Nội năm 2026

## Video
* Video giới thiệu đề tài và sản phầm: https://youtu.be/0Er4bYOPb20
* Videl quá trình phát triển: https://youtu.be/pdW0SxDvU3A
