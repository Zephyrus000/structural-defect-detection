# Kiểm thử inference với cấu hình Raspberry Pi 3

Chạy các lệnh PowerShell từ thư mục gốc của repo. Cấu hình Compose mô phỏng ngân sách tài nguyên của Pi 3B/3B+ chạy hệ điều hành 64-bit. Container dùng Debian 13 (Trixie), Python 3.14, PyTorch CPU, hạn mức 4 CPU, 768 MiB RAM và tắt swap. Mức 768 MiB chừa chỗ cho hệ điều hành trên Pi có 1 GB RAM. Đặt `$env:SDD_PI_MEMORY = '1g'` để thử hạn mức khác.

Mặc định `linux/amd64` chạy trực tiếp trên Docker Desktop x86-64. Chọn `linux/arm64` để kiểm tra tương thích ARM64 trên máy ARM64 hoặc Docker Engine chạy được lệnh ARM64 qua QEMU. Hạn mức CPU là quota của host. Đo latency và FPS đại diện trên Pi thật. Container chạy inference CPU và GPU VideoCore IV của Pi nằm ngoài phạm vi kiểm thử.

## Build và kiểm tra môi trường

```powershell
$env:SDD_PI_ARCH = 'amd64'
New-Item -ItemType Directory -Force .cache/pi3-predictions | Out-Null
docker compose -f compose.pi3.yaml build pi3
docker compose -f compose.pi3.yaml run --rm pi3
```

Để dùng ARM64, trước tiên kiểm tra Docker Engine chạy được Python ARM64. Khi lệnh in `aarch64`, đổi kiến trúc rồi build và chạy lại cùng service.

```powershell
docker run --rm --platform linux/arm64 python:3.14-slim python -c 'import platform; print(platform.machine())'
$env:SDD_PI_ARCH = 'arm64'
docker compose -f compose.pi3.yaml build pi3
docker compose -f compose.pi3.yaml run --rm pi3
```

Nếu Python trả về `exec format error` trên Docker Engine x86-64, đặt lại `$env:SDD_PI_ARCH = 'amd64'` để tiếp tục kiểm thử với giới hạn CPU và RAM. Để chỉ build image ARM64 trên máy đó, dùng một builder riêng có trình giả lập đóng gói trong BuildKit. Tạo builder một lần rồi dùng lại. [Docker đa kiến trúc](https://docs.docker.com/build/building/multi-platform/) · [BuildKit](https://github.com/moby/buildkit/blob/master/docs/multi-platform.md)

```powershell
docker buildx create --name sdd-pi3-arm-build --driver docker-container
docker buildx build --builder sdd-pi3-arm-build --platform linux/arm64 --load --tag sdd-pi3:arm64 --file Dockerfile.pi3 .
```

## Chạy checkpoint

Thay hai biến bên dưới bằng thư mục chứa `resolved.yaml` và `checkpoints/best.pt` của run, cùng đường dẫn ảnh cần test. Dùng đường dẫn tương đối với repo, phân cách bằng `/`. Compose gắn repo chỉ đọc tại `/workspace` và ghi kết quả từ `/predictions` về `.cache/pi3-predictions` trên host.

```powershell
$sddRun = 'artifacts/my-run'
$sddInput = 'data/sample.jpg'
docker compose -f compose.pi3.yaml run --rm pi3 predict `
  --config "$sddRun/resolved.yaml" --checkpoint "$sddRun/checkpoints/best.pt" `
  --input "$sddInput" --output /predictions/segmentation `
  --set runtime.device=cpu --set runtime.amp=false --set runtime.gpu_tiles=false `
  --set runtime.micro_batch=1 --set runtime.threads=4
```

Với checkpoint bounding box do `sdd detect train` tạo, dùng `pi3 detect predict` và bỏ hai override `runtime.gpu_tiles` và `runtime.micro_batch`.
