/** Bind image submission and browser-side video sampling to an inspection form. */
export function mountPhotoInspection(form, {
  maxFrames = Number(form.dataset.maxFrames ?? 60),
  maxFrameEdge = Number(form.dataset.maxFrameEdge ?? 1920),
} = {}) {

  const byId = id => document.getElementById(id);
  const svg = tag => document.createElementNS('http://www.w3.org/2000/svg', tag);
  const input = byId('inspect-image');
  const presetPicker = byId('inspect-preset');
  const submit = form.querySelector('button[type="submit"]');
  const cancel = byId('inspect-cancel');
  const player = byId('inspect-video');
  const framePicker = byId('inspect-frame');
  const frameControl = byId('inspect-frame-control');
  const result = byId('inspect-result');
  const status = byId('inspect-status');
  const stage = byId('inspect-photo-stage');
  const source = byId('inspect-source');
  const overlay = byId('inspect-overlay');
  const boxes = byId('inspect-boxes');
  const mask = byId('inspect-mask');
  const maskToggle = result.querySelector('[aria-controls="inspect-mask"]');
  const detections = byId('inspect-detections');
  const labels = {crack: 'Crack', spalling: 'Spalling', moisture: 'Moisture'};
  const frames = [];
  let activeRequest;
  let videoUrl;
  let selectedFrame;
  let healthRequest;

  async function readPresetAvailability() {
    try {
      const healthUrl = new URL('health', form.action);
      const response = await fetch(healthUrl, {cache: 'no-store', signal: AbortSignal.timeout(2500)});
      if (!response.ok && response.status !== 503) return;
      const health = await response.json();
      const presets = health?.presets;
      if (typeof health?.ready !== 'boolean' || !presets || typeof presets !== 'object' || Array.isArray(presets)) return;
      if (Object.values(presets).some(ready => typeof ready !== 'boolean')) return;

      const options = Array.from(presetPicker.options);
      for (const option of options) option.disabled = presets[option.value] === false;
      const selected = presetPicker.selectedOptions[0];
      if (!selected || selected.disabled) {
        const fallback = options.find(option => presets[option.value] === true) ?? options.find(option => !option.disabled);
        if (fallback) presetPicker.value = fallback.value;
      }
      return options.some(option => !option.disabled);
    } catch {
      // Inspection can still work with older or custom endpoints without model health data.
    }
  }

  function refreshPresets() {
    healthRequest ??= readPresetAvailability().finally(() => { healthRequest = undefined; });
    return healthRequest;
  }

  function showStatus(message, isError = false) {
    status.hidden = !message;
    status.textContent = message;
    status.classList.toggle('is-error', isError);
  }

  function clearResult() {
    activeRequest?.abort();
    activeRequest = undefined;
    submit.disabled = false;
    cancel.hidden = true;
    result.hidden = true;
    frameControl.hidden = true;
    framePicker.replaceChildren();
    selectedFrame = undefined;
    source.replaceChildren();
    mask.replaceChildren();
    boxes.replaceChildren();
    detections.replaceChildren();
    for (const frame of frames) {
      URL.revokeObjectURL(frame.imageUrl);
      if (frame.maskUrl) URL.revokeObjectURL(frame.maskUrl);
    }
    frames.length = 0;
    showStatus('');
  }

  async function loadPhotoAsset(asset, alt, width, height) {
    const image = new Image();
    image.alt = alt;
    image.src = asset.url;
    try {
      await image.decode();
    } catch {
      throw new Error('Could not load the result images. Run the inspection again.');
    }
    if (image.naturalWidth !== width || image.naturalHeight !== height) {
      throw new Error('The result images do not match the inspected frame dimensions.');
    }
    return image;
  }

  function renderResult(data, photo, crackMask, title) {
    const {width, height} = data.image;
    byId('inspect-photo-title').textContent = title;
    stage.style.setProperty('--photo-ratio', width / height);
    overlay.setAttribute('viewBox', `0 0 ${width} ${height}`);
    source.replaceChildren(photo);
    mask.replaceChildren(...(crackMask ? [crackMask] : []));
    maskToggle.disabled = !crackMask;
    boxes.replaceChildren();
    detections.replaceChildren();

    for (const detection of data.detections) {
      const label = labels[detection.label] ?? detection.label;
      const description = `${label} · ${(detection.confidence * 100).toFixed(1)}%`;
      const item = document.createElement('li');
      if (detection.defect_id) {
        const link = document.createElement('a');
        link.href = `#defects/${encodeURIComponent(detection.defect_id)}`;
        link.textContent = description;
        link.setAttribute('aria-label', `Review saved defect: ${description}`);
        item.append(link);
      } else {
        item.textContent = description;
      }
      detections.append(item);

      const [left, top, right, bottom] = detection.bbox_xyxy;
      const box = svg('rect');
      box.dataset.label = detection.label;
      box.setAttribute('x', left);
      box.setAttribute('y', top);
      box.setAttribute('width', right - left);
      box.setAttribute('height', bottom - top);
      box.setAttribute('vector-effect', 'non-scaling-stroke');
      const title = svg('title');
      title.textContent = description;
      box.append(title);
      boxes.append(box);
    }

    const name = Array.from(presetPicker.options).find(option => option.value === data.preset)?.label ?? data.preset;
    const original = data.source_image;
    const resized = original && (original.width !== width || original.height !== height);
    const sourceSize = resized ? ` (submitted ${original.width} × ${original.height})` : '';
    byId('inspect-details').textContent = `${name} · ${width} × ${height} processed${sourceSize} · ${data.timing_ms.total} ms on server`;
    result.hidden = false;
  }

  async function inspectImage(image, preset, signal) {
    const body = new FormData();
    body.set('image', image, image.name ?? 'video-frame.jpg');
    body.set('preset', preset);
    const response = await fetch(form.action, {method: 'POST', body, signal});
    if (!response.ok) {
      const problem = await response.json().catch(() => null);
      throw new Error(problem?.error?.message ?? `Inspection failed (HTTP ${response.status}).`);
    }
    return response.json();
  }

  function waitForVideo(video, event, signal, start) {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
      const ready = () => finish();
      const failed = () => finish(new Error('This video could not be decoded. Try an MP4 or WebM file.'));
      const aborted = () => finish(signal.reason);
      const timeout = setTimeout(failed, 20000);
      function finish(error) {
        clearTimeout(timeout);
        video.removeEventListener(event, ready);
        video.removeEventListener('error', failed);
        signal.removeEventListener('abort', aborted);
        if (error) reject(error);
        else resolve();
      }
      video.addEventListener(event, ready);
      video.addEventListener('error', failed);
      signal.addEventListener('abort', aborted, {once: true});
      start();
    });
  }

  function releaseVideo(video) {
    video.removeAttribute('src');
    video.load();
  }

  function frameTime(time) {
    const minutes = Math.floor(time / 60);
    const seconds = Math.floor(time % 60);
    const tenths = Math.floor(time * 10) % 10;
    return `${minutes}:${String(seconds).padStart(2, '0')}${tenths ? `.${tenths}` : ''}`;
  }

  async function displayVideoFrame(frame) {
    selectedFrame = frame;
    result.hidden = true;
    const {width, height} = frame.data.image;
    const title = `Frame at ${frameTime(frame.time)}`;
    try {
      const [photo, crackMask] = await Promise.all([
        loadPhotoAsset({url: frame.imageUrl}, title, width, height),
        frame.maskUrl && loadPhotoAsset({url: frame.maskUrl}, '', width, height),
      ]);
      if (selectedFrame === frame) renderResult(frame.data, photo, crackMask, title);
    } catch (error) {
      if (selectedFrame === frame) showStatus(error.message, true);
    }
  }

  async function fetchFrameAsset(asset, description, signal) {
    const response = await fetch(asset.url, {signal});
    if (!response.ok) throw new Error(`Could not load the ${description} for this frame.`);
    return response.blob();
  }

  async function inspectVideo(url, preset, signal) {
    const decoder = document.createElement('video');
    decoder.preload = 'auto';
    try {
      await waitForVideo(decoder, 'loadeddata', signal, () => { decoder.src = url; });
      const {duration, videoWidth, videoHeight} = decoder;
      if (!Number.isFinite(duration) || duration <= 0 || !videoWidth || !videoHeight) {
        throw new Error('This file has no seekable video timeline.');
      }
      const count = Math.min(maxFrames, Math.ceil(duration));
      const step = Math.max(1, duration / count);
      const scale = Math.min(1, maxFrameEdge / Math.max(videoWidth, videoHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(videoWidth * scale));
      canvas.height = Math.max(1, Math.round(videoHeight * scale));
      const context = canvas.getContext('2d');

      for (let index = 0; index < count; index += 1) {
        const time = index * step;
        showStatus(`Inspecting frame ${index + 1} of ${count}…`);
        if (index > 0) await waitForVideo(decoder, 'seeked', signal, () => { decoder.currentTime = time; });
        context.drawImage(decoder, 0, 0, canvas.width, canvas.height);
        const image = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9));
        if (!image) throw new Error('Could not read the current frame.');
        const data = await inspectImage(image, preset, signal);
        const [processed, crackMask] = await Promise.all([
          fetchFrameAsset(data.image, 'processed photo', signal),
          data.crack_mask && fetchFrameAsset(data.crack_mask, 'crack mask', signal),
        ]);
        signal.throwIfAborted();
        const frame = {time, data, imageUrl: URL.createObjectURL(processed), maskUrl: crackMask && URL.createObjectURL(crackMask)};
        frames.push(frame);
        const found = data.detections.length;
        framePicker.add(new Option(`${frameTime(time)} · ${found} ${found === 1 ? 'defect' : 'defects'}`, index));
        frameControl.hidden = false;
        if (index === 0) await displayVideoFrame(frame);
        signal.throwIfAborted();
      }
      const withDefects = frames.filter(frame => frame.data.detections.length > 0).length;
      showStatus(`${count} ${count === 1 ? 'frame' : 'frames'} inspected. Defects detected in ${withDefects}.`);
    } finally {
      releaseVideo(decoder);
    }
  }

  form.addEventListener('change', () => {
    clearResult();
  });
  input.addEventListener('change', () => {
    releaseVideo(player);
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const file = input.files[0];
    const isVideo = file && (['video/mp4', 'video/webm'].includes(file.type) || /\.(mp4|webm)$/i.test(file.name));
    videoUrl = isVideo ? URL.createObjectURL(file) : undefined;
    byId('inspect-video-panel').hidden = !videoUrl;
    if (videoUrl) player.src = videoUrl;
  });
  framePicker.addEventListener('change', () => {
    const frame = frames[framePicker.selectedIndex];
    if (!frame) return;
    player.pause();
    player.currentTime = frame.time;
    displayVideoFrame(frame);
  });
  cancel.addEventListener('click', () => activeRequest?.abort());
  presetPicker.addEventListener('focus', refreshPresets);
  window.addEventListener('hashchange', () => {
    if (byId('inspect-screen').hidden) player.pause();
    else refreshPresets();
  });
  if (!byId('inspect-screen').hidden) refreshPresets();

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const file = input.files[0];
    if (!file) return;
    clearResult();
    const request = new AbortController();
    activeRequest = request;
    submit.disabled = true;
    cancel.hidden = !videoUrl;
    showStatus(videoUrl ? 'Reading video…' : 'Inspecting photo…');

    try {
      const hasPreset = await refreshPresets();
      if (activeRequest !== request) return;
      request.signal.throwIfAborted();
      if (hasPreset === false) throw new Error('No model presets are ready. Try again when the inference service has started.');
      const preset = presetPicker.value;
      if (videoUrl) {
        await inspectVideo(videoUrl, preset, request.signal);
        return;
      }
      const data = await inspectImage(file, preset, request.signal);
      const {width, height} = data.image;
      const [photo, crackMask] = await Promise.all([
        loadPhotoAsset(data.image, 'Photo inspected by the model', width, height),
        data.crack_mask && loadPhotoAsset(data.crack_mask, '', width, height),
      ]);
      if (activeRequest === request) {
        renderResult(data, photo, crackMask, 'Inspected photo');
        const count = data.detections.length;
        showStatus(count ? `${count} ${count === 1 ? 'defect' : 'defects'} detected.` : 'No defects detected at the current threshold.');
      }
    } catch (error) {
      if (activeRequest === request) {
        if (request.signal.aborted) showStatus('Inspection cancelled.');
        else showStatus(error instanceof TypeError ? 'Could not reach the inspection API.' : error.message, true);
      }
    } finally {
      if (activeRequest === request) {
        activeRequest = undefined;
        submit.disabled = false;
        cancel.hidden = true;
      }
    }
  });

  for (const toggle of result.querySelectorAll('button[aria-controls]')) {
    toggle.addEventListener('click', () => {
      const layer = byId(toggle.getAttribute('aria-controls'));
      layer.hidden = !layer.hidden;
      toggle.setAttribute('aria-pressed', !layer.hidden);
    });
  }
}
