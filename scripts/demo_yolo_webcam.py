"""Serve a local browser webcam demo for the YOLO11n detector."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL.JpegImagePlugin import JpegImageFile
from ultralytics import YOLO

DEFAULT_MODEL = Path("artifacts/detection/cubit-det-yolo11n-960-bf16/weights/best.pt")
MAX_FRAME_BYTES = 2 * 1024**2
MAX_FRAME_SIDE = 1280

PAGE = """<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLO11n · Webcam</title>
<style>
  :root { color-scheme: dark; font: 1rem system-ui, sans-serif; background: #14171d;
          color: #f1f4f8; }
  main { max-width: 960px; margin: 36px auto; padding: 0 20px; }
  h1 { margin: 0 0 16px; font-size: 1.5rem; }
  .controls { display: flex; gap: 8px; flex-wrap: wrap; }
  button { padding: 8px 14px; border: 1px solid #778292; border-radius: 6px;
           color: inherit; background: #252d38; font: inherit; }
  button:enabled { cursor: pointer; }
  button:disabled { opacity: .55; }
  #start:enabled { background: #133c62; border-color: #537ea7; }
  #status { min-height: 1.5em; font-variant-numeric: tabular-nums; }
  canvas { display: block; max-width: 100%; height: auto; background: #0b0d11;
           border-radius: 8px; }
</style>
<main>
  <h1>YOLO11n · Webcam</h1>
  <div class="controls">
    <button id="start">Bật webcam</button>
    <button id="stop" disabled>Dừng</button>
  </div>
  <p id="status">Camera đang tắt.</p>
  <video id="camera" autoplay muted playsinline hidden></video>
  <canvas id="preview" width="640" height="480" aria-label="Khung hình có bounding box"></canvas>
</main>
<script>
  const camera = document.getElementById('camera');
  const preview = document.getElementById('preview');
  const display = preview.getContext('2d');
  const capture = document.createElement('canvas');
  const captureContext = capture.getContext('2d');
  const status = document.getElementById('status');
  const start = document.getElementById('start');
  const stop = document.getElementById('stop');
  let active = null;

  function stopCamera() {
    active?.abort();
    active = null;
    camera.srcObject?.getTracks().forEach(track => track.stop());
    camera.srcObject = null;
    display.clearRect(0, 0, preview.width, preview.height);
    start.disabled = false;
    stop.disabled = true;
    status.textContent = 'Camera đang tắt.';
  }

  start.onclick = async () => {
    const session = new AbortController();
    active = session;
    start.disabled = true;
    stop.disabled = false;
    status.textContent = 'Đang mở camera…';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false, video: { width: { ideal: 960 }, height: { ideal: 540 } },
      });
      if (session.signal.aborted) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      camera.srcObject = stream;
      stream.getVideoTracks()[0].addEventListener('ended', () => {
        if (active === session) stopCamera();
      }, { once: true });
      await camera.play();
      const scale = Math.min(1, 960 / Math.max(camera.videoWidth, camera.videoHeight));
      capture.width = Math.round(camera.videoWidth * scale);
      capture.height = Math.round(camera.videoHeight * scale);
      let averageMs = null;
      let lastFrameAt = performance.now();
      while (!session.signal.aborted) {
        await new Promise(resolve => requestAnimationFrame(resolve));
        if (session.signal.aborted) break;
        captureContext.drawImage(camera, 0, 0, capture.width, capture.height);
        const jpeg = await new Promise(resolve => capture.toBlob(resolve, 'image/jpeg', 0.85));
        const response = await fetch('/predict', { method: 'POST', body: jpeg, signal: session.signal });
        if (!response.ok) throw new Error(`Inference HTTP ${response.status}`);
        const image = await createImageBitmap(await response.blob());
        if (session.signal.aborted) { image.close(); break; }
        if (preview.width !== image.width || preview.height !== image.height) {
          preview.width = image.width;
          preview.height = image.height;
        }
        display.drawImage(image, 0, 0);
        image.close();
        const now = performance.now();
        const elapsed = now - lastFrameAt;
        lastFrameAt = now;
        averageMs = averageMs === null ? elapsed : averageMs * 0.85 + elapsed * 0.15;
        const inferenceMs = Number(response.headers.get('X-Inference-Ms'));
        const regions = response.headers.get('X-Detections');
        status.textContent = `${(1000 / averageMs).toFixed(1)} FPS · Inference ${inferenceMs.toFixed(0)} ms · ${regions} vùng`;
      }
    } catch (error) {
      if (active === session) {
        stopCamera();
        status.textContent = `Lỗi camera hoặc inference (${error.message}).`;
      }
    }
  };

  stop.onclick = stopCamera;
  window.addEventListener('pagehide', stopCamera);
</script>
</html>
""".encode()


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port: int, model: Path, imgsz: int, conf: float):
        super().__init__(("0.0.0.0", port), DemoHandler)
        self.model = YOLO(model)
        self.imgsz = imgsz
        self.conf = conf
        self.inference_lock = Lock()


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer

    def respond(self, content_type: str, body: bytes, headers: dict[str, str] | None = None):
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
        except BrokenPipeError, ConnectionResetError:
            return

    def do_GET(self):
        if self.path == "/":
            self.respond("text/html; charset=utf-8", PAGE)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "image/jpeg":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if not 0 < size <= MAX_FRAME_BYTES:
            self.send_error(413)
            return

        try:
            self.connection.settimeout(5)
            with JpegImageFile(BytesIO(self.rfile.read(size))) as image:
                if max(image.size) > MAX_FRAME_SIDE:
                    self.send_error(413)
                    return
                frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        except OSError, SyntaxError, ValueError:
            self.send_error(400, "Invalid JPEG frame")
            return

        with self.server.inference_lock:
            result = self.server.model.predict(
                frame,
                device="cpu",
                imgsz=self.server.imgsz,
                conf=self.server.conf,
                rect=False,
                verbose=False,
            )[0]
        ok, annotated = cv2.imencode(".jpg", result.plot(), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            self.send_error(500, "Unable to encode prediction")
            return
        self.respond(
            "image/jpeg",
            annotated.tobytes(),
            {
                "X-Inference-Ms": f"{result.speed['inference']:.2f}",
                "X-Detections": str(len(result.boxes)),
            },
        )

    def log_request(self, code="-", size="-"):
        if self.command != "POST" or code != 200:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    if args.imgsz < 32 or not 0 <= args.conf <= 1:
        parser.error("Use imgsz >= 32 and 0 <= conf <= 1")

    with DemoServer(args.port, args.model, args.imgsz, args.conf) as server:
        print(f"YOLO webcam demo: http://localhost:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
