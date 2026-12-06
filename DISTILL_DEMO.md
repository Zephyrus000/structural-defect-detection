# Train CNN student bằng hai teacher để demo

Hướng dẫn này dùng hai checkpoint nhóm đã gửi và bộ ROI 512×512 đã chuẩn bị. Student học ba lớp `crack`, `spalling` và `moisture`. Chạy các lệnh PowerShell từ thư mục gốc của repo trên máy nhận. Bản demo mặc định chạy **5 epoch**. Hybrid teacher có thể là checkpoint tốt nhất đã lưu ở thời điểm gửi, kể cả khi run Hybrid còn đang chạy.

## 1. Đặt dữ liệu và checkpoint vào repo

Dùng bản repo có [config KD ba lớp](configs/experiments/cubit_cnn_depthwise_3class_roi_multi_teacher_kd.yaml) và [script tạo cache](scripts/cache_yolo_teacher.py). Nhận file `cubit_kd_demo_data.tar`, đặt ở thư mục gốc và giải nén.

```powershell
tar.exe -xf .\cubit_kd_demo_data.tar
if ($LASTEXITCODE -ne 0) { throw 'Giải nén bộ ROI thất bại.' }
New-Item -ItemType Directory -Force .cache/kd_demo/teachers | Out-Null
```

Đổi tên hai file `best.pt` đã nhận và đặt vào đúng đường dẫn sau.

| Checkpoint | Vị trí trên máy nhận |
|---|---|
| Hybrid CNN–SwinT ba lớp | `.cache/kd_demo/teachers/hybrid_best.pt` |
| YOLO11n-seg ba lớp | `.cache/kd_demo/teachers/yolo11n_seg_best.pt` |

Manifest chung nằm ở `.cache/cubit_kd_demo_bundle/manifest.csv`. Đường dẫn trong manifest tính từ thư mục gốc của repo. Gói dữ liệu chứa sẵn ảnh 512×512, mask, valid mask và ba manifest mà loader đọc theo từng lớp.

| Lớp | Manifest mà loader đọc | Train | Validation |
|---|---|---:|---:|
| `crack` | `.cache/cubit_seg_roi_512/dataset/manifest_3class.csv` | 10.812 | 1.221 |
| `spalling` | `.cache/cubit_spalling_roi_512_ready/manifest_3class.csv` | 7.067 | 1.105 |
| `moisture` | `.cache/cubit_moisture_roi_512_ready/manifest_3class.csv` | 516 | 55 |

Có sẵn 204 ROI `moisture` test. Gói này bỏ qua bước tải dataset gốc, cắt ROI và tạo mask bằng SAM.

## 2. Chuẩn bị Python trên máy nhận

Nếu máy đã có môi trường Python 3.14, PyTorch CUDA và Ultralytics tương thích với checkpoint, dùng môi trường đó. Nếu cần dựng mới, dùng bộ phiên bản đã chạy trên RTX 3060 của nhóm.

```powershell
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
& $python -m pip install -e . -c requirements.txt
& $python -m pip install ultralytics==8.4.225
& $python -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported(including_emulation=False))"
```

Lệnh cuối in tên GPU và khả năng chạy BF16 trực tiếp. Chọn profile GPU trước khi train.

## 3. Tạo config riêng cho demo

Tạo một config kế thừa thiết lập multi-teacher của repo. Đường dẫn cache và đầu ra trỏ vào thư mục demo trên máy nhận.

```powershell
$python = '.\.venv\Scripts\python.exe'
$cfg = 'configs/experiments/cubit_student_kd_demo.local.yaml'
$run = 'cnn_depthwise_kd_demo'
$cacheBatch = 8
@'
base: cubit_cnn_depthwise_3class_roi_multi_teacher_kd.yaml
training:
  epochs: 5
  early_stop_patience: 0
  distillation:
    teacher_checkpoint: .cache/kd_demo/teachers/hybrid_best.pt
    yolo:
      checkpoint: .cache/kd_demo/teachers/yolo11n_seg_best.pt
      cache_dir: .cache/kd_demo/yolo_roi_cache
output:
  root: .cache/kd_demo/runs
'@ | Set-Content -LiteralPath $cfg -Encoding utf8
```

Với GTX 1650 hoặc GPU báo `False` ở kiểm tra BF16, thêm block dưới vào cuối config trước lượt chạy đầu. Student tích lũy gradient để giữ batch hiệu dụng 8. Khả năng vừa 512×512 với khoảng 2 GB VRAM khả dụng cần xác nhận trên chính máy nhận.

```powershell
@'
runtime:
  micro_batch: 1
  amp_dtype: float16
'@ | Add-Content -LiteralPath $cfg -Encoding utf8
$cacheBatch = 1
```

## 4. Tạo cache YOLO và train student

Giữ hai checkpoint teacher cố định trong suốt lượt demo. Nếu đã có cache từ đúng YOLO checkpoint và đúng manifest train, trainer sẽ kiểm tra hash trước khi dùng lại.

```powershell
if (-not (Test-Path -LiteralPath .cache/kd_demo/yolo_roi_cache/index.json)) {
    & $python -u scripts/cache_yolo_teacher.py --config $cfg --device 0 --batch $cacheBatch
    if ($LASTEXITCODE -ne 0) { throw 'Tạo cache YOLO thất bại.' }
}
& $python -u -m structural_defect_detection train --config $cfg --run-id $run
if ($LASTEXITCODE -ne 0) { throw 'Train student thất bại. Xem state.json trong thư mục run.' }
```

Sau khi tạo cache, `index.json` phải có ba lớp theo thứ tự `crack`, `spalling`, `moisture`. Nếu GPU thiếu VRAM riêng ở bước tạo cache, chạy lại lệnh cache với `--device cpu --batch 1`. Khi đổi YOLO checkpoint, đổi `cache_dir` sang một thư mục mới để tạo cache tương ứng.

## 5. Lấy checkpoint và kết quả để demo

Thư mục run là `.cache/kd_demo/runs/cnn_depthwise_kd_demo`.

- `checkpoints/best.pt` là checkpoint student theo **macro Dice validation**. Trainer cập nhật file này khi đã chạy xong một epoch và điểm validation cải thiện.
- `resolved.yaml` đi cùng checkpoint để load đúng kiến trúc và cấu hình.
- `best_validation_metrics.json` ghi Dice, precision, recall và accuracy từng lớp. Điểm `moisture` đo độ khớp với nhãn giả tham chiếu.
- `history.json` ghi `distillation`, `yolo_distillation` và `yolo_supervised_pixels` trong mục `training` của mỗi epoch.

Để xuất mask cho ảnh demo, đặt các crop theo bbox vào `demo/roi` rồi chạy lệnh sau.

```powershell
$dir = ".cache/kd_demo/runs/$run"
& $python -m structural_defect_detection predict --config "$dir/resolved.yaml" --checkpoint "$dir/checkpoints/best.pt" --input demo/roi --output "$dir/demo_predictions"
```

Nếu lượt train bị gián đoạn sau khi có `last.pt`, tiếp tục cùng cấu hình và cache.

```powershell
$dir = ".cache/kd_demo/runs/$run"
& $python -u -m structural_defect_detection train --config "$dir/resolved.yaml" --run-id $run --resume "$dir/checkpoints/last.pt"
```
