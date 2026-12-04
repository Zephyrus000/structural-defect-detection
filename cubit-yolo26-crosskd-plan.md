# Plan triển khai CUBIT-Det với YOLO26 và CrossKD

Fine-tune một Teacher YOLO26l tăng cường, distill xuống Student CUPID để chạy trên edge. Ngân sách gồm một run Teacher và một run Student chính. Dùng validation để quyết định tinh chỉnh. [Handoff kỹ thuật và lệnh vận hành](cubit-yolo26-crosskd-handoff.md)

- [x] **1. Nối YOLO26 vào `sdd detect`.** Đã khóa Ultralytics 8.4.225, xác nhận splits và letterbox. Smoke qua CLI chạy một epoch, ghi checkpoint, validation và các test Faster R-CNN hiện có pass.
- [x] **2. Dựng Teacher.** Đã nạp 1.080 tensor từ YOLO26l vào các block tương thích. Có gradient qua DSEM, GFIM và DFEM, stride 8/16/32. Probe FP32 1088×1920 đã qua.
- [x] **3. Dựng Student.** CUPID + Lite-ASPP nối neck và hai nhánh head YOLO26n. Ba lưới khớp Teacher. CLI predict chạy với Student best khi Teacher checkpoint đã được gỡ khỏi dữ liệu test.
- [x] **4. Gắn hai loss KD.** Test kiểm tra gradient về Student và adapter, Teacher đóng băng, box loss bằng 0 khi foreground rỗng. Probe GPU 1088×1920 tính cả hai loss, backward hữu hạn và có 0 optimizer step.
- [x] **5. Tích hợp lịch train.** Smoke đã đi qua supervised → Feature KD → CrossKD. Resume sau pha Feature KD cho checkpoint Student và adapter khớp từng tensor với run liên tục.
- [ ] **6. Fine-tune Teacher.** Run nền `cubit-y26l-teacher` dùng AMP BF16, micro-batch 1, 2 workers, tối đa 100 epoch và patience 50 tính theo validation mAP50–95. [Trạng thái run](artifacts/detection/cubit-y26l-teacher/state.json) · [Log train](artifacts/detection/cubit-y26l-teacher/train.log)
- [ ] **7. Train Student KD.** Dùng Teacher best đã đóng băng. Theo dõi từng pha và khôi phục khi gián đoạn. Đánh dấu xong khi run kết thúc, có history, checkpoint best/last và log.
- [ ] **8. Xác minh cuối.** Đánh giá Student độc lập trên 1.105 ảnh test và đo latency batch 1 trên edge. Lưu metrics từng lớp, FP, phần cứng, input, precision và đường dẫn kết quả.

**Phụ thuộc.** Bước 2 và 3 cùng phụ thuộc bước 1. Bước 6 có thể bắt đầu ngay sau khi bước 2 qua probe. Trong lúc Teacher train, tiếp tục bước 3–5 trên CPU. Bước 7 cần cả bước 5 và 6. Bước 8 dùng Student best từ bước 7.

**Theo dõi.** Người thực hiện cập nhật ô tương ứng sau khi có bằng chứng. Ghi run ID, checkpoint và bước tiếp theo vào mục “Trạng thái bàn giao” trong handoff.
