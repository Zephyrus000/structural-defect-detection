# Backend inference

Triển khai `handoff.md`: nhận một ảnh, trả bbox, loại, confidence của từng khuyết tật và mask vết nứt.

## Cài đặt

```powershell
pip install -r requirements.txt            # torch, numpy, Pillow, PyYAML của repo
pip install -r backend/requirements.txt    # ultralytics, opencv, fastapi, uvicorn
pip install -e .                           # chỉ cần cho preset demo_960_fast (CNN)
```

## Checkpoint

Chép các file người phụ trách model bàn giao vào `backend/models/` (thư mục này bị git bỏ qua):

| File trong `backend/models/` | Nguồn trong handoff |
|---|---|
| `detector/best.pt` | `.cache/cubit-det-yolo11n-960-bf16/weights/best.pt` |
| `yolo-seg/best.pt` | `.cache/cubit-yolo11n-teacher/runs/yolo11n-seg-cubit-native-lowres-61-100/weights/best.pt` |
| `cnn/best.pt` | `.cache/runs_3060/cubit-student-multi-teacher-20261202-190803/checkpoints/best.pt` |
| `cnn/resolved.yaml` | `.cache/runs_3060/cubit-student-multi-teacher-20261202-190803/resolved.yaml` |

Đổi đường dẫn, GPU (`device`), giới hạn upload và CORS trong `backend/config.yaml`. Đặt biến `SDD_BACKEND_CONFIG` để dùng file cấu hình khác.

## Chạy

```powershell
uvicorn inspect_api.app:app --app-dir backend --host 0.0.0.0 --port 8000
```

Server nạp model và chạy làm nóng một lần khi khởi động. Kiểm tra `GET /api/v1/health`: `ready: true` là sẵn sàng. Nếu thiếu checkpoint hoặc thư viện, server vẫn chạy, trả `503` và ghi lý do trong `errors`.

Mở [Inspect media](http://localhost:8000/uav/#inspect) để chọn ảnh JPEG/PNG hoặc video MP4/WebM, chọn preset và xem bbox cùng lớp phủ vết nứt. FastAPI phục vụ webapp và API trên cùng địa chỉ. Các tab Live inspection và Building analysis dùng dữ liệu mô phỏng UAV.

Video phát trong trình duyệt. Khi chạy kiểm tra, trình duyệt gửi một khung JPEG mỗi giây qua API ảnh. Với clip dài hơn 60 giây, web lấy tối đa 60 khung cách đều. Khung lớn được thu nhỏ theo tỷ lệ để cạnh dài tối đa 1920 px. Chọn một mục trong **Inspected frame** để tua video đến mốc đó và xem kết quả trên khung tĩnh tương ứng.

```powershell
curl.exe -F "image=@anh.jpg" -F "preset=demo_960_quality" http://localhost:8000/api/v1/inspect
```

| Endpoint | Mô tả |
|---|---|
| `POST /api/v1/inspect` | `image` (JPEG/PNG), `preset` tùy chọn: `demo_960_quality` (mặc định), `demo_960_fast`, `demo_fhd_quality` |
| `GET /api/v1/health` | Trạng thái model theo từng preset |
| `GET /api/v1/results/{id}/image` | Ảnh đã chỉnh EXIF mà detector nhận |
| `GET /api/v1/results/{id}/crack-mask.png` | Mask 8-bit, 0 nền, 255 vết nứt |

Response và mã lỗi (`413`, `415`, `422`, `503`) theo đúng mục "Hợp đồng API" trong handoff. Kết quả gần nhất (`results_kept`) giữ trong bộ nhớ, nên URL ảnh và mask hết hạn khi có nhiều request mới hoặc server khởi động lại.

## Test

```powershell
pytest backend/tests
```

Test dùng detector và segmenter giả nên không cần checkpoint. Chúng kiểm tra cách pad ROI, letterbox, ghép mask, chia batch 8 ROI, xoay EXIF và các mã lỗi của API.
