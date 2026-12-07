import {applyInspectionSettings, resolveInspectionAssets} from './settings.js?v=settings-1';

const frameEdge = 960;
const fallbackFramePollMs = 16;
const frameTimeoutMs = 60000;
const colors = {crack: '#ffbe5c', spalling: '#ff839a', moisture: '#7fb2ff'};

function cameraError(error) {
  switch (error.name) {
    case 'NotAllowedError': return 'Camera access was denied. Allow it in your browser and try again.';
    case 'NotFoundError': return 'No camera was found on this device.';
    case 'NotReadableError': return 'Could not read the camera. Close other apps using it and try again.';
    default: return 'Could not start the camera.';
  }
}

async function prepareMask(url, width, height, signal) {
  if (!url) return null;
  const response = await fetch(url, {signal});
  if (!response.ok) throw new Error('Could not load the crack mask.');
  const image = await createImageBitmap(await response.blob());
  const mask = document.createElement('canvas');
  mask.width = width;
  mask.height = height;
  const context = mask.getContext('2d', {willReadFrequently: true});
  try {
    if (image.width !== width || image.height !== height) {
      throw new Error('The crack mask does not match the captured frame.');
    }
    context.drawImage(image, 0, 0);
  } finally {
    image.close();
  }
  const pixels = context.getImageData(0, 0, width, height);
  for (let offset = 0; offset < pixels.data.length; offset += 4) {
    pixels.data[offset + 3] = Math.round(pixels.data[offset] * 0.55);
    pixels.data[offset] = 255;
    pixels.data[offset + 1] = 190;
    pixels.data[offset + 2] = 92;
  }
  context.putImageData(pixels, 0, 0);
  return mask;
}

function drawAnalyzedFrame(canvas, {frame, detections, mask}, showBoxes, showMask) {
  canvas.width = frame.width;
  canvas.height = frame.height;
  const context = canvas.getContext('2d');
  context.drawImage(frame, 0, 0);
  if (showMask && mask) context.drawImage(mask, 0, 0);
  if (!showBoxes) return;

  const fontSize = Math.max(12, Math.round(frame.width / 56));
  context.lineWidth = Math.max(2, frame.width / 420);
  context.font = `bold ${fontSize}px system-ui`;
  context.textBaseline = 'top';
  for (const {bbox_xyxy: [left, top, right, bottom], label, confidence} of detections) {
    const text = `${label} · ${(confidence * 100).toFixed(1)}%`;
    const labelWidth = context.measureText(text).width + 10;
    const labelLeft = Math.max(0, Math.min(left, frame.width - labelWidth));
    const labelTop = Math.max(0, top - fontSize - 6);
    const color = Object.hasOwn(colors, label) ? colors[label] : colors.crack;
    context.strokeStyle = color;
    context.fillStyle = color;
    context.strokeRect(left, top, right - left, bottom - top);
    context.fillRect(labelLeft, labelTop, labelWidth, fontSize + 6);
    context.fillStyle = '#10141d';
    context.fillText(text, labelLeft + 5, labelTop + 3);
  }
}

export function mountLiveCamera(screen, onCapture, getSettings = () => ({origin: location.origin, confidence: ''})) {
  const byId = id => screen.querySelector(`#camera-${id}`);
  const start = byId('start');
  const stop = byId('stop');
  const save = byId('save');
  const fps = byId('fps');
  const processingFps = byId('processing-fps');
  const status = byId('status');
  const video = byId('preview');
  const previewEmpty = byId('preview-empty');
  const result = byId('result');
  const summary = byId('summary');
  const list = byId('detections');
  const boxes = screen.querySelector('#toggle-boxes');
  const masks = screen.querySelector('#toggle-masks');
  const capture = document.createElement('canvas');
  const captureContext = capture.getContext('2d');
  const useVideoFrames = typeof video.requestVideoFrameCallback === 'function';
  let session;
  let latest;
  let nextFrame;
  let lastFrameId;
  let processingFpsTimer;
  let processedFrames = 0;
  let lastLabels = '';
  let clearSince;

  function showStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle('is-error', error);
  }

  function clearResult() {
    latest?.frame.close();
    latest = undefined;
    lastLabels = '';
    clearSince = undefined;
    result.width = 0;
    result.hidden = true;
    previewEmpty.hidden = false;
    save.disabled = true;
    summary.textContent = 'Waiting for the camera.';
    list.replaceChildren();
  }

  function stopCamera(message, error = false) {
    if (!session) return;
    const current = session;
    session = undefined;
    if (nextFrame !== undefined) {
      if (useVideoFrames) video.cancelVideoFrameCallback(nextFrame);
      else clearTimeout(nextFrame);
      nextFrame = undefined;
    }
    clearInterval(processingFpsTimer);
    current.abort();
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    video.hidden = true;
    previewEmpty.hidden = false;
    capture.width = 0;
    start.disabled = false;
    stop.disabled = true;
    fps.textContent = '—';
    processingFps.textContent = '—';
    showStatus(message, error);
  }

  function redraw() {
    if (latest) {
      drawAnalyzedFrame(result, latest, boxes.getAttribute('aria-pressed') === 'true', masks.getAttribute('aria-pressed') === 'true');
    }
  }

  async function saveCapture() {
    if (!latest?.detections.length || latest.saved) return;
    const current = latest;
    current.saved = true;
    save.disabled = true;
    const snapshot = document.createElement('canvas');
    drawAnalyzedFrame(snapshot, current, true, true);
    try {
      const image = await new Promise(resolve => snapshot.toBlob(resolve, 'image/jpeg', 0.86));
      if (!image) throw new Error('Could not save the captured frame.');
      await onCapture({
        id: current.id,
        image,
        capturedAt: current.capturedAt,
        detections: current.detections.map(({label, confidence}) => ({label, confidence})),
      });
    } catch (error) {
      current.saved = false;
      if (current === latest) {
        save.disabled = false;
        showStatus(error.message, true);
      }
    }
  }

  function renderFrame(frame, mask, data, capturedAt) {
    latest?.frame.close();
    latest = {frame, mask, detections: data.detections, capturedAt, id: data.request_id, saved: false};
    redraw();
    result.hidden = false;
    const count = data.detections.length;
    save.disabled = count === 0;
    summary.textContent = `${count === 0 ? 'No defects' : `${count} ${count === 1 ? 'defect' : 'defects'}`} · ${Math.round(data.timing_ms.total)} ms`;
    list.replaceChildren(...data.detections.map(({label, confidence}) => {
      const item = document.createElement('li');
      const score = document.createElement('strong');
      score.textContent = `${(confidence * 100).toFixed(1)}%`;
      item.append(label, score);
      return item;
    }));
    processedFrames += 1;

    if (!count) {
      clearSince ??= capturedAt;
      if (capturedAt - clearSince >= 1000) lastLabels = '';
      return;
    }
    clearSince = undefined;
    const labels = [...new Set(data.detections.map(({label}) => label))].sort().join(',');
    if (labels !== lastLabels) {
      lastLabels = labels;
      void saveCapture();
    }
  }

  async function inspectFrame(current) {
    const capturedAt = Date.now();
    const scale = Math.min(1, frameEdge / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    capture.width = width;
    capture.height = height;
    captureContext.drawImage(video, 0, 0, width, height);
    const image = await new Promise(resolve => capture.toBlob(resolve, 'image/jpeg', 0.9));
    current.signal.throwIfAborted();
    if (!image) throw new Error('Could not capture a frame from the camera.');

    const body = new FormData();
    body.set('image', image, 'camera-frame.jpg');
    body.set('include_image', 'false');
    const signal = AbortSignal.any([current.signal, AbortSignal.timeout(frameTimeoutMs)]);
    const endpoint = applyInspectionSettings(body, screen.dataset.endpoint, getSettings());
    const response = await fetch(endpoint, {method: 'POST', body, signal});
    if (!response.ok) {
      const problem = await response.json().catch(() => null);
      signal.throwIfAborted();
      throw new Error(problem?.error?.message ?? `Camera inspection failed (HTTP ${response.status}).`);
    }
    const data = resolveInspectionAssets(await response.json(), endpoint);
    if (data.image.width !== width || data.image.height !== height) {
      throw new Error('The inspection result does not match the captured frame.');
    }
    const mask = await prepareMask(data.crack_mask?.url, width, height, signal);
    signal.throwIfAborted();
    const frame = await createImageBitmap(image);
    try {
      signal.throwIfAborted();
      renderFrame(frame, mask, data, capturedAt);
    } catch (error) {
      frame.close();
      throw error;
    }
  }

  function scheduleFrame(current) {
    nextFrame = useVideoFrames
      ? video.requestVideoFrameCallback(() => inspectNext(current))
      : setTimeout(() => inspectNext(current), fallbackFramePollMs);
  }

  async function inspectNext(current) {
    if (current !== session) return;
    nextFrame = undefined;
    const frameId = useVideoFrames ? undefined : video.getVideoPlaybackQuality?.().totalVideoFrames || video.currentTime;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || (!useVideoFrames && frameId === lastFrameId)) {
      scheduleFrame(current);
      return;
    }
    lastFrameId = frameId;
    try {
      await inspectFrame(current);
    } catch (error) {
      if (current !== session) return;
      let message = error.message;
      if (error.name === 'TimeoutError') message = 'Camera inspection timed out. Try again.';
      if (error instanceof TypeError) message = 'Could not reach the inspection API. Check that the server is running.';
      stopCamera(message, true);
      return;
    }
    // Arm the next callback only once this frame has finished, so slow inference drops frames instead of queuing them.
    if (current === session) scheduleFrame(current);
  }

  async function startCamera() {
    if (session) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      showStatus('Camera access requires localhost or HTTPS.', true);
      return;
    }
    const current = new AbortController();
    session = current;
    clearResult();
    start.disabled = true;
    stop.disabled = false;
    showStatus('Opening camera…');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {width: {ideal: 1280}, height: {ideal: 720}},
      });
      if (current !== session) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      for (const track of stream.getVideoTracks()) {
        track.addEventListener('ended', () => stopCamera('The camera disconnected.', true), {signal: current.signal});
      }
      video.srcObject = stream;
      await video.play();
      if (current !== session) return;
      const frameRate = stream.getVideoTracks()[0]?.getSettings().frameRate;
      if (Number.isFinite(frameRate) && frameRate > 0) {
        fps.textContent = String(Math.round(frameRate * 100) / 100);
      }
      video.hidden = false;
      previewEmpty.hidden = true;
      lastFrameId = undefined;
      processedFrames = 0;
      let measuredAt = performance.now();
      processingFpsTimer = setInterval(() => {
        const now = performance.now();
        processingFps.textContent = (processedFrames * 1000 / (now - measuredAt)).toFixed(1);
        processedFrames = 0;
        measuredAt = now;
      }, 1000);
      showStatus('Inspecting camera frames…');
      scheduleFrame(current);
    } catch (error) {
      if (current === session) stopCamera(cameraError(error), true);
    }
  }

  function leaveCamera() {
    stopCamera('Start the camera and allow access when prompted.');
    clearResult();
  }

  start.addEventListener('click', startCamera);
  stop.addEventListener('click', () => stopCamera('Camera stopped.'));
  save.addEventListener('click', saveCapture);
  for (const button of [boxes, masks]) {
    button.addEventListener('click', () => {
      button.setAttribute('aria-pressed', button.getAttribute('aria-pressed') !== 'true');
      redraw();
    });
  }
  window.addEventListener('hashchange', () => {
    if (screen.hidden) leaveCamera();
  });
  window.addEventListener('pagehide', leaveCamera);
}
