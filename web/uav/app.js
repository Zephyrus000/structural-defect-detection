'use strict';

const CAPTURE_SOURCE = 'assets/drone-feed.webp';
const CAPTURE_WIDTH = 1672;
const CAPTURE_HEIGHT = 941;
const TENSILE_MASK = [
  'M954 323 L965 334 978 330 989 348 991 363 998 380 996 392 1003 401 1013 399 1009 411 1015 422 1019 433 1017 446 1023 461 1017 476 1017 488 1004 506 1004 518 1009 530 1008 541 1018 560 1017 579 1027 596 1025 612 1030 627',
  'M1007 401 L1018 389 1015 370 1026 349 1030 339',
  'M1018 425 L1030 426 1044 424 1054 427 1066 419 1078 414 1095 417 1108 418 1122 425 1142 423',
  'M1022 468 L1037 472 1050 493 1064 496 1074 512 1086 516 1091 529 1101 539 1102 557 1112 582 1103 599 1099 617',
].join(' ');

const FIXTURES = [
  {id: 'DF-004', type: 'Tensile crack', confidence: 97.8, tone: 'amber', location: 'East · Column C3', box: [941, 308, 211, 335], crop: [795, 284, 500, 375], mask: TENSILE_MASK},
  {id: 'DF-003', type: 'Concrete spalling', confidence: 94.2, tone: 'rose', location: 'East · Column C1', box: [486, 676, 124, 63], crop: [426, 608, 240, 180], mask: 'M497 708 L511 688 525 687 535 692 544 687 558 690 570 694 580 693 592 705 598 716 588 726 569 725 557 720 546 724 528 719 515 719 507 713 Z', area: true},
  {id: 'DF-002', type: 'Corrosion', confidence: 91.6, tone: 'amber', location: 'East · Beam B4', box: [1381, 388, 96, 125], crop: [1327, 367, 199, 149], mask: 'M1401 407 L1410 401 1425 407 1434 403 1443 410 1454 413 1463 429 1465 446 1458 460 1448 467 1443 479 1431 483 1426 503 1418 501 1416 479 1407 470 1406 456 1399 447 Z', area: true},
  {id: 'DF-001', type: 'Surface crack', confidence: 86.3, tone: 'amber', location: 'East · Column C3', box: [1085, 157, 96, 52], crop: [1032, 122, 176, 132], mask: 'M1092 182 L1100 180 1108 182 1115 178 1125 183 1135 180 1143 185 1152 184 1161 193 1172 194'},
].map(defect => ({...defect, image: CAPTURE_SOURCE}));

const get = id => document.getElementById(id);
const score = confidence => `${confidence.toFixed(1)}%`;
const reviewUrl = id => `#analysis/${id}`;
const currentPrediction = FIXTURES[0];
const reviewed = new Set();
const saving = new Set();
const saveErrors = new Set();
const store = createReviewStore();
let detections = FIXTURES;
let selected = null;
let activeScreen = null;
let focusSelection = false;
let playing = true;
let elapsedSeconds = 134;
let scan;

function updateSvgIcon(button, name) {
  button.querySelector('use').setAttribute('href', `#i-${name}`);
}

function updateMask(group, defect) {
  const layers = defect.area ? ['mask-fill'] : ['mask-halo', 'mask-line'];
  group.replaceChildren(...layers.map(className => {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('class', className);
    path.setAttribute('d', defect.mask);
    return path;
  }));
}

function renderPrediction(defect) {
  const [x, y, width, height] = defect.box;
  Object.assign(get('camera-box').style, {
    left: `${x / CAPTURE_WIDTH * 100}%`,
    top: `${y / CAPTURE_HEIGHT * 100}%`,
    width: `${width / CAPTURE_WIDTH * 100}%`,
    height: `${height / CAPTURE_HEIGHT * 100}%`,
  });
  get('camera-box-label').textContent = `${defect.type} · ${score(defect.confidence)}`;
  get('prediction-id').textContent = defect.id;
  get('prediction-type').textContent = defect.type;
  get('prediction-confidence').textContent = score(defect.confidence);
  const meter = get('prediction-meter');
  meter.style.setProperty('--confidence', score(defect.confidence));
  meter.setAttribute('aria-valuenow', defect.confidence);
  get('open-current-review').href = reviewUrl(defect.id);
  updateMask(get('live-mask-shape'), defect);
}

function renderHistory() {
  const rows = detections.map(defect => {
    const row = document.createElement('tr');
    row.classList.toggle('is-current', defect.id === currentPrediction.id);
    const id = document.createElement('a');
    id.href = reviewUrl(defect.id);
    id.textContent = defect.id;
    id.setAttribute('aria-label', `Review ${defect.id}, ${defect.type}`);
    row.insertCell().append(id);
    const type = document.createElement('span');
    type.className = 'history-type';
    type.dataset.tone = defect.tone;
    const dot = document.createElement('span');
    dot.className = 'status-dot';
    type.append(dot, defect.type);
    row.insertCell().append(type);
    row.insertCell().textContent = score(defect.confidence);
    return row;
  });
  get('history-rows').replaceChildren(...rows);
  get('record-count').textContent = detections.length;
  get('scan-count').textContent = `${detections.length} detections`;
}

function renderReviewIndex() {
  const links = detections.map(defect => {
    const link = document.createElement('a');
    link.href = reviewUrl(defect.id);
    link.textContent = defect.id;
    link.setAttribute('aria-label', `${defect.id}, ${defect.type}`);
    return link;
  });
  get('review-index').replaceChildren(...links);
}

function renderReviewState() {
  if (!selected) return;
  const isRejected = reviewed.has(selected.id);
  const isSaving = saving.has(selected.id);
  const failed = saveErrors.has(selected.id);
  const status = get('review-status');
  status.textContent = isRejected ? 'Rejected' : 'Pending review';
  status.classList.toggle('is-rejected', isRejected);
  const button = get('reject-defect');
  button.disabled = isRejected || isSaving;
  button.querySelector('span').textContent = isRejected ? 'Rejection saved' : isSaving ? 'Saving rejection' : 'Reject detection';
  updateSvgIcon(button, isRejected ? 'check' : 'close');
  const note = get('review-note');
  note.classList.toggle('is-error', failed);
  note.textContent = failed ? 'Could not save the review locally. Try again.' : isRejected ? 'Label saved for model review.' : 'Flags the detection for model review.';
  scan?.setRejected(reviewed);
}

function renderReview() {
  get('review-content').hidden = !selected;
  get('review-empty').hidden = Boolean(selected);
  get('close-review').hidden = !selected;
  scan?.setSelected(selected?.id ?? null);
  for (const link of get('review-index').querySelectorAll('a')) {
    if (selected && link.hash === reviewUrl(selected.id)) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
  }
  if (!selected) return;

  get('review-id').textContent = selected.id;
  get('review-type').textContent = selected.type;
  get('review-confidence').textContent = score(selected.confidence);
  get('review-location').textContent = selected.location;
  const capture = get('review-capture');
  capture.setAttribute('viewBox', selected.crop.join(' '));
  capture.setAttribute('aria-label', `Camera capture of ${selected.type.toLowerCase()}, ${selected.id}`);
  capture.querySelector('image').setAttribute('href', selected.image);
  const color = selected.tone === 'rose' ? 'var(--rose)' : 'var(--amber)';
  get('review-overlays').style.setProperty('--detection-color', color);
  const [x, y, width, height] = selected.box;
  const box = get('review-box');
  box.setAttribute('x', x);
  box.setAttribute('y', y);
  box.setAttribute('width', width);
  box.setAttribute('height', height);
  updateMask(get('review-mask-shape'), selected);
  renderReviewState();
}

function openInspectionScreen() {
  const [route, id] = window.location.hash.slice(1).split('/');
  const target = ['analysis', 'inspect'].includes(route) ? route : 'live';
  const didSwitch = activeScreen !== target;
  selected = target === 'analysis' ? detections.find(defect => defect.id === id) ?? null : null;
  activeScreen = target;
  for (const link of document.querySelectorAll('[data-screen]')) {
    get(`${link.dataset.screen}-screen`).hidden = link.dataset.screen !== target;
    if (link.dataset.screen === target) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  get('simulation-badge').hidden = target === 'inspect';
  get('simulation-footer').hidden = target === 'inspect';
  document.title = `AeroInspect — ${get(`${target}-title`).textContent}`;

  if (target === 'analysis' && !scan) {
    scan = createBuildingScan({
      canvas: get('scan-canvas'),
      pinLayer: get('scan-pins'),
      defects: FIXTURES,
      onSelect: defectId => {
        focusSelection = true;
        const next = reviewUrl(defectId);
        if (window.location.hash === next) openInspectionScreen();
        else window.location.hash = next;
      },
    });
  }
  renderReview();

  if (focusSelection && selected) {
    get('review-title').focus({preventScroll: true});
    if (matchMedia('(max-width: 850px)').matches) {
      get('review-title').scrollIntoView({block: 'start'});
    }
  } else if (didSwitch && window.location.hash) {
    get(`${target}-title`).focus({preventScroll: true});
    window.scrollTo(0, 0);
  }
  focusSelection = false;
}

function wireToggle(id, onToggle) {
  const button = get(id);
  button.addEventListener('click', () => {
    const enabled = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', enabled);
    onToggle(enabled);
  });
}

function updateTimer() {
  elapsedSeconds += 1;
  const minutes = Math.floor(elapsedSeconds / 60);
  const time = [Math.floor(minutes / 60), minutes % 60, elapsedSeconds % 60];
  get('feed-timer').textContent = time.map(value => String(value).padStart(2, '0')).join(':');
}

function updatePlayback() {
  playing = !playing;
  const button = get('toggle-play');
  const label = playing ? 'Pause simulation' : 'Resume simulation';
  button.setAttribute('aria-label', label);
  button.title = label;
  updateSvgIcon(button, playing ? 'pause' : 'play');
  get('feed-status-text').textContent = playing ? 'Live' : 'Paused';
  get('feed-status').classList.toggle('is-paused', !playing);
  document.querySelector('.camera-stage').classList.toggle('is-paused', !playing);
}

function updateFullscreenButton() {
  const button = get('camera-fullscreen');
  const expanded = document.fullscreenElement || get('camera-panel').classList.contains('is-expanded');
  const label = expanded ? 'Exit expanded camera' : 'Expand camera';
  button.title = label;
  button.setAttribute('aria-label', label);
  updateSvgIcon(button, expanded ? 'minimize' : 'maximize');
}

async function toggleFullscreen() {
  const panel = get('camera-panel');
  if (document.fullscreenElement) {
    await document.exitFullscreen();
  } else if (panel.classList.contains('is-expanded')) {
    panel.classList.remove('is-expanded');
  } else {
    try {
      await panel.requestFullscreen();
    } catch {
      panel.classList.add('is-expanded');
    }
  }
  updateFullscreenButton();
}

async function rejectSelectedDefect() {
  if (!selected || reviewed.has(selected.id) || saving.has(selected.id)) return;
  const id = selected.id;
  saving.add(id);
  saveErrors.delete(id);
  renderReviewState();
  try {
    await store.reject(id);
    reviewed.add(id);
    get('announcement').textContent = `Rejection saved for ${id}.`;
  } catch {
    saveErrors.add(id);
    get('announcement').textContent = `Could not save the rejection for ${id}.`;
  } finally {
    saving.delete(id);
    renderReviewState();
  }
}

async function loadStoredDetections() {
  try {
    await store.seedDetections(FIXTURES);
    detections = (await store.listDetections()).sort((first, second) => second.id.localeCompare(first.id));
    for (const id of await store.listRejected()) reviewed.add(id);
    renderHistory();
    renderReviewIndex();
    renderReview();
  } catch {
    get('announcement').textContent = 'Local storage is unavailable. Sample detections are displayed.';
  }
}

document.querySelector('.skip-link').addEventListener('click', event => {
  event.preventDefault();
  get(`${activeScreen}-title`).focus();
});
window.addEventListener('hashchange', openInspectionScreen);
get('toggle-play').addEventListener('click', updatePlayback);
get('camera-fullscreen').addEventListener('click', toggleFullscreen);
document.addEventListener('fullscreenchange', updateFullscreenButton);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && get('camera-panel').classList.contains('is-expanded')) {
    get('camera-panel').classList.remove('is-expanded');
    updateFullscreenButton();
    get('camera-fullscreen').focus();
  }
});
get('close-review').addEventListener('click', () => {
  window.location.hash = 'analysis';
  get('scan-canvas').focus();
});
get('reject-defect').addEventListener('click', rejectSelectedDefect);
wireToggle('toggle-boxes', enabled => { get('camera-scene').dataset.boxes = enabled; });
wireToggle('toggle-masks', enabled => { get('camera-scene').dataset.masks = enabled; });
wireToggle('toggle-pins', enabled => { scan?.setPinsVisible(enabled); });
wireToggle('toggle-review-mask', enabled => { get('review-overlays').style.visibility = enabled ? 'visible' : 'hidden'; });

for (const button of document.querySelectorAll('[data-layer]')) {
  button.addEventListener('click', () => {
    for (const option of document.querySelectorAll('[data-layer]')) {
      option.setAttribute('aria-pressed', option === button);
    }
    scan?.setLayer(button.dataset.layer);
  });
}

for (const button of document.querySelectorAll('[data-scan-action]')) {
  button.addEventListener('click', () => {
    if (button.dataset.scanAction === 'reset') scan?.reset();
    else scan?.zoom(button.dataset.scanAction === 'zoom-in' ? 1.18 : 1 / 1.18);
  });
}

window.setInterval(() => {
  if (playing) updateTimer();
}, 1000);

renderPrediction(currentPrediction);
renderHistory();
renderReviewIndex();
openInspectionScreen();
loadStoredDetections();
