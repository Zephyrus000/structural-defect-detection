const endpoint = '/api/v1/defects';
const statuses = {pending: 'Pending review', confirmed: 'Confirmed', rejected: 'Rejected'};
const maskStatuses = {available: 'Crack mask available', empty: 'No crack pixels found', box_only: 'Bounding box only'};
const labels = {crack: 'Crack', spalling: 'Spalling', moisture: 'Moisture'};
const dateFormat = new Intl.DateTimeFormat(undefined, {dateStyle: 'medium', timeStyle: 'short'});
const get = id => document.getElementById(id);
const requestUrl = id => `${endpoint}/${encodeURIComponent(id)}`;

async function fetchRecord(url, options) {
  const response = await fetch(url, options);
  if (response.ok) return response.json();
  const problem = await response.json().catch(() => null);
  throw new Error(problem?.error?.message ?? `Request failed (HTTP ${response.status}).`);
}

function updateStatus(element, status) {
  element.textContent = statuses[status];
  element.dataset.status = status;
}

function previewGeometry(record, showCrop) {
  const {width, height} = record.image;
  const [left, top, right, bottom] = showCrop ? record.detection.crop_xyxy : [0, 0, width, height];
  return [left, top, right - left, bottom - top];
}

/** Review durable model results independently of the flight simulation. */
export function mountSavedDefects() {
  const list = get('saved-defect-list');
  const historyStatus = get('saved-history-status');
  const more = get('saved-defects-more');
  const detail = get('saved-defect-detail');
  const detailStatus = get('saved-detail-status');
  const review = get('saved-review-form');
  const fieldset = review.querySelector('fieldset');
  const statusField = get('saved-review-status');
  const noteField = get('saved-review-note');
  const saveStatus = get('saved-review-message');
  const preview = get('saved-defect-image');
  const source = get('saved-defect-source');
  const mask = get('saved-defect-mask');
  const box = get('saved-defect-box');
  const cropButton = get('saved-defect-crop');
  const maskButton = get('saved-defect-mask-toggle');
  const rows = new Map();
  let historyRequest;
  let detailRequest;
  let cursor;
  let record;
  let activeId;
  let isOpen = false;

  function setMessage(element, message, isError = false) {
    element.hidden = !message;
    element.textContent = message;
    element.classList.toggle('is-error', isError);
  }

  function appendRecord(item) {
    const row = document.createElement('li');
    const link = document.createElement('a');
    const title = document.createElement('strong');
    const status = document.createElement('span');
    const date = document.createElement('time');
    link.href = `#defects/${encodeURIComponent(item.id)}`;
    title.textContent = labels[item.detection.label] ?? item.detection.label;
    status.className = 'review-status';
    updateStatus(status, item.status);
    date.dateTime = item.created_at;
    date.textContent = dateFormat.format(new Date(item.created_at));
    if (item.id === activeId) link.setAttribute('aria-current', 'true');
    link.append(title, status, date);
    row.append(link);
    list.append(row);
    rows.set(item.id, {link, status});
  }

  async function loadHistory(before) {
    historyRequest?.abort();
    historyRequest = new AbortController();
    const {signal} = historyRequest;
    more.disabled = true;
    setMessage(historyStatus, 'Loading saved defects…');
    try {
      const query = new URLSearchParams({limit: 30});
      if (before) query.set('before', before);
      const page = await fetchRecord(`${endpoint}?${query}`, {signal});
      signal.throwIfAborted();
      for (const item of page.defects) appendRecord(item);
      if (record && rows.has(record.id)) updateStatus(rows.get(record.id).status, record.status);
      cursor = page.next_cursor;
      more.hidden = !cursor;
      setMessage(historyStatus, rows.size ? '' : 'No defects saved yet. Run a media inspection to add results.');
    } catch (error) {
      if (!signal.aborted) setMessage(historyStatus, `Could not load saved defects. ${error.message}`, true);
    } finally {
      if (!signal.aborted) more.disabled = false;
    }
  }

  function displayPreview(showCrop) {
    const bounds = previewGeometry(record, showCrop);
    preview.setAttribute('viewBox', bounds.join(' '));
    preview.style.aspectRatio = `${bounds[2]} / ${bounds[3]}`;
    cropButton.setAttribute('aria-pressed', String(showCrop));
  }

  function displayRecord(item) {
    const {detection, image} = item;
    const crackMask = detection.mask_status === 'available' ? item.crack_mask : null;
    record = item;
    const label = labels[detection.label] ?? detection.label;
    get('saved-defect-label').textContent = label;
    get('saved-defect-id').textContent = item.id;
    updateStatus(get('saved-defect-status'), item.status);
    get('saved-defect-confidence').textContent = `${(detection.confidence * 100).toFixed(1)}%`;
    get('saved-defect-segmentation').textContent = maskStatuses[detection.mask_status];
    get('saved-defect-preset').textContent = item.preset;
    get('saved-defect-image-size').textContent = `${image.width} × ${image.height}`;
    preview.setAttribute('aria-label', `Inspection photo with ${label.toLowerCase()} overlay`);
    source.setAttribute('href', image.url);
    for (const layer of [source, mask]) {
      layer.setAttribute('width', image.width);
      layer.setAttribute('height', image.height);
    }
    if (crackMask) mask.setAttribute('href', crackMask.url);
    else mask.removeAttribute('href');
    mask.toggleAttribute('hidden', !crackMask);
    maskButton.disabled = !crackMask;
    maskButton.setAttribute('aria-pressed', String(Boolean(crackMask)));
    const [left, top, right, bottom] = detection.bbox_xyxy;
    box.setAttribute('x', left);
    box.setAttribute('y', top);
    box.setAttribute('width', right - left);
    box.setAttribute('height', bottom - top);
    box.dataset.label = detection.label;
    cropButton.disabled = !detection.crop_xyxy;
    displayPreview(Boolean(detection.crop_xyxy));
    statusField.value = item.status;
    noteField.value = item.note ?? '';
    fieldset.disabled = false;
    detail.hidden = false;
  }

  async function loadDetail(id) {
    detailRequest?.abort();
    detailRequest = new AbortController();
    const {signal} = detailRequest;
    record = undefined;
    detail.hidden = true;
    setMessage(saveStatus, '');
    setMessage(detailStatus, id ? 'Loading defect…' : 'Select a defect to review its photo and model output.');
    if (!id) return;
    try {
      const item = await fetchRecord(requestUrl(id), {signal});
      signal.throwIfAborted();
      displayRecord(item);
      setMessage(detailStatus, '');
    } catch (error) {
      if (!signal.aborted) setMessage(detailStatus, `Could not load this defect. ${error.message}`, true);
    }
  }

  function syncRoute() {
    const [screen, id] = window.location.hash.slice(1).split('/');
    if (screen !== 'defects') {
      historyRequest?.abort();
      detailRequest?.abort();
      activeId = undefined;
      isOpen = false;
      return;
    }
    rows.get(activeId)?.link.removeAttribute('aria-current');
    activeId = id;
    rows.get(activeId)?.link.setAttribute('aria-current', 'true');
    loadDetail(activeId);
    if (!isOpen) {
      isOpen = true;
      rows.clear();
      list.replaceChildren();
      more.hidden = true;
      loadHistory();
    }
  }

  more.addEventListener('click', () => loadHistory(cursor));
  cropButton.addEventListener('click', () => displayPreview(cropButton.getAttribute('aria-pressed') !== 'true'));
  maskButton.addEventListener('click', () => {
    const visible = maskButton.getAttribute('aria-pressed') !== 'true';
    mask.toggleAttribute('hidden', !visible);
    maskButton.setAttribute('aria-pressed', String(visible));
  });
  review.addEventListener('submit', async event => {
    event.preventDefault();
    if (!record || fieldset.disabled) return;
    const submission = record;
    fieldset.disabled = true;
    setMessage(saveStatus, 'Saving review…');
    try {
      const updated = await fetchRecord(requestUrl(submission.id), {
        method: 'PATCH',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({status: statusField.value, note: noteField.value}),
      });
      if (rows.has(updated.id)) updateStatus(rows.get(updated.id).status, updated.status);
      if (isOpen && record === submission) {
        record = updated;
        updateStatus(get('saved-defect-status'), updated.status);
        noteField.value = updated.note ?? '';
        fieldset.disabled = false;
        setMessage(saveStatus, 'Review saved.');
      }
    } catch (error) {
      if (isOpen && record === submission) {
        fieldset.disabled = false;
        setMessage(saveStatus, `Could not save review. ${error.message}`, true);
      }
    }
  });

  window.addEventListener('hashchange', syncRoute);
  syncRoute();
}
