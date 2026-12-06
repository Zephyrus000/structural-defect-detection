import {createBuildingScan} from './scan-view.js';

const get = id => document.getElementById(id);
const score = confidence => `${confidence.toFixed(1)}%`;
const reviewUrl = id => `#analysis/${id}`;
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

function wireToggle(id, onToggle) {
  const button = get(id);
  button.addEventListener('click', () => {
    const enabled = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', enabled);
    onToggle(enabled);
  });
}

/** Own flight simulation, route changes, and persisted defect-review state. */
export class InspectionDashboard {
  constructor({capture, fixtures, store, initialElapsedSeconds = 134}) {
    this.capture = capture;
    this.fixtures = fixtures;
    this.store = store;
    this.currentPrediction = fixtures[0];
    this.detections = fixtures;
    this.selected = null;
    this.reviewed = new Set();
    this.saving = new Set();
    this.saveErrors = new Set();
    this.activeScreen = null;
    this.focusSelection = false;
    this.playing = true;
    this.elapsedSeconds = initialElapsedSeconds;
    this.scan = undefined;
  }

  /** Bind the page controls and render the simulation's initial state. */
  start() {
    document.querySelector('.skip-link').addEventListener('click', event => {
      event.preventDefault();
      get(`${this.activeScreen}-title`).focus();
    });
    window.addEventListener('hashchange', () => this.openInspectionScreen());
    get('toggle-play').addEventListener('click', () => this.updatePlayback());
    get('camera-fullscreen').addEventListener('click', () => this.toggleFullscreen());
    document.addEventListener('fullscreenchange', () => this.updateFullscreenButton());
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && get('camera-panel').classList.contains('is-expanded')) {
        get('camera-panel').classList.remove('is-expanded');
        this.updateFullscreenButton();
        get('camera-fullscreen').focus();
      }
    });
    get('close-review').addEventListener('click', () => {
      window.location.hash = 'analysis';
      get('scan-canvas').focus();
    });
    get('reject-defect').addEventListener('click', () => this.rejectSelectedDefect());
    wireToggle('toggle-boxes', enabled => { get('camera-scene').dataset.boxes = enabled; });
    wireToggle('toggle-masks', enabled => { get('camera-scene').dataset.masks = enabled; });
    wireToggle('toggle-pins', enabled => { this.scan?.setPinsVisible(enabled); });
    wireToggle('toggle-review-mask', enabled => { get('review-overlays').style.visibility = enabled ? 'visible' : 'hidden'; });

    for (const button of document.querySelectorAll('[data-layer]')) {
      button.addEventListener('click', () => {
        for (const option of document.querySelectorAll('[data-layer]')) {
          option.setAttribute('aria-pressed', option === button);
        }
        this.scan?.setLayer(button.dataset.layer);
      });
    }

    for (const button of document.querySelectorAll('[data-scan-action]')) {
      button.addEventListener('click', () => {
        if (button.dataset.scanAction === 'reset') this.scan?.reset();
        else this.scan?.zoom(button.dataset.scanAction === 'zoom-in' ? 1.18 : 1 / 1.18);
      });
    }

    window.setInterval(() => {
      if (this.playing) this.updateTimer();
    }, 1000);

    this.renderPrediction(this.currentPrediction);
    this.renderHistory();
    this.renderReviewIndex();
    this.openInspectionScreen();
    this.loadStoredDetections();
  }

  renderPrediction(defect) {
    const [x, y, width, height] = defect.box;
    Object.assign(get('camera-box').style, {
      left: `${x / this.capture.width * 100}%`,
      top: `${y / this.capture.height * 100}%`,
      width: `${width / this.capture.width * 100}%`,
      height: `${height / this.capture.height * 100}%`,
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

  renderHistory() {
    const rows = this.detections.map(defect => {
      const row = document.createElement('tr');
      row.classList.toggle('is-current', defect.id === this.currentPrediction.id);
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
    get('record-count').textContent = this.detections.length;
    get('scan-count').textContent = `${this.detections.length} detections`;
  }

  renderReviewIndex() {
    const links = this.detections.map(defect => {
      const link = document.createElement('a');
      link.href = reviewUrl(defect.id);
      link.textContent = defect.id;
      link.setAttribute('aria-label', `${defect.id}, ${defect.type}`);
      return link;
    });
    get('review-index').replaceChildren(...links);
  }

  renderReviewState() {
    if (!this.selected) return;
    const isRejected = this.reviewed.has(this.selected.id);
    const isSaving = this.saving.has(this.selected.id);
    const failed = this.saveErrors.has(this.selected.id);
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
    this.scan?.setRejected(this.reviewed);
  }

  renderReview() {
    get('review-content').hidden = !this.selected;
    get('review-empty').hidden = Boolean(this.selected);
    get('close-review').hidden = !this.selected;
    this.scan?.setSelected(this.selected?.id ?? null);
    for (const link of get('review-index').querySelectorAll('a')) {
      if (this.selected && link.hash === reviewUrl(this.selected.id)) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    if (!this.selected) return;

    get('review-id').textContent = this.selected.id;
    get('review-type').textContent = this.selected.type;
    get('review-confidence').textContent = score(this.selected.confidence);
    get('review-location').textContent = this.selected.location;
    const capture = get('review-capture');
    capture.setAttribute('viewBox', this.selected.crop.join(' '));
    capture.setAttribute('aria-label', `Camera capture of ${this.selected.type.toLowerCase()}, ${this.selected.id}`);
    capture.querySelector('image').setAttribute('href', this.selected.image);
    const color = this.selected.tone === 'rose' ? 'var(--rose)' : 'var(--amber)';
    get('review-overlays').style.setProperty('--detection-color', color);
    const [x, y, width, height] = this.selected.box;
    const box = get('review-box');
    box.setAttribute('x', x);
    box.setAttribute('y', y);
    box.setAttribute('width', width);
    box.setAttribute('height', height);
    updateMask(get('review-mask-shape'), this.selected);
    this.renderReviewState();
  }

  openInspectionScreen() {
    const [route, id] = window.location.hash.slice(1).split('/');
    const target = ['analysis', 'inspect', 'defects'].includes(route) ? route : 'live';
    const didSwitch = this.activeScreen !== target;
    this.selected = target === 'analysis' ? this.detections.find(defect => defect.id === id) ?? null : null;
    this.activeScreen = target;
    for (const link of document.querySelectorAll('[data-screen]')) {
      get(`${link.dataset.screen}-screen`).hidden = link.dataset.screen !== target;
      if (link.dataset.screen === target) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    const isSimulation = target === 'live' || target === 'analysis';
    get('simulation-badge').hidden = !isSimulation;
    get('simulation-footer').hidden = !isSimulation;
    document.title = `AeroInspect — ${get(`${target}-title`).textContent}`;

    if (target === 'analysis' && !this.scan) {
      this.scan = createBuildingScan({
        canvas: get('scan-canvas'),
        pinLayer: get('scan-pins'),
        defects: this.fixtures,
        onSelect: defectId => {
          this.focusSelection = true;
          const next = reviewUrl(defectId);
          if (window.location.hash === next) this.openInspectionScreen();
          else window.location.hash = next;
        },
      });
    }
    this.renderReview();

    if (this.focusSelection && this.selected) {
      get('review-title').focus({preventScroll: true});
      if (matchMedia('(max-width: 850px)').matches) {
        get('review-title').scrollIntoView({block: 'start'});
      }
    } else if (didSwitch && window.location.hash) {
      get(`${target}-title`).focus({preventScroll: true});
      window.scrollTo(0, 0);
    }
    this.focusSelection = false;
  }

  updateTimer() {
    this.elapsedSeconds += 1;
    const minutes = Math.floor(this.elapsedSeconds / 60);
    const time = [Math.floor(minutes / 60), minutes % 60, this.elapsedSeconds % 60];
    get('feed-timer').textContent = time.map(value => String(value).padStart(2, '0')).join(':');
  }

  updatePlayback() {
    this.playing = !this.playing;
    const button = get('toggle-play');
    const label = this.playing ? 'Pause simulation' : 'Resume simulation';
    button.setAttribute('aria-label', label);
    button.title = label;
    updateSvgIcon(button, this.playing ? 'pause' : 'play');
    get('feed-status-text').textContent = this.playing ? 'Live' : 'Paused';
    get('feed-status').classList.toggle('is-paused', !this.playing);
    document.querySelector('.camera-stage').classList.toggle('is-paused', !this.playing);
  }

  updateFullscreenButton() {
    const button = get('camera-fullscreen');
    const expanded = document.fullscreenElement || get('camera-panel').classList.contains('is-expanded');
    const label = expanded ? 'Exit expanded camera' : 'Expand camera';
    button.title = label;
    button.setAttribute('aria-label', label);
    updateSvgIcon(button, expanded ? 'minimize' : 'maximize');
  }

  async toggleFullscreen() {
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
    this.updateFullscreenButton();
  }

  async rejectSelectedDefect() {
    if (!this.selected || this.reviewed.has(this.selected.id) || this.saving.has(this.selected.id)) return;
    const id = this.selected.id;
    this.saving.add(id);
    this.saveErrors.delete(id);
    this.renderReviewState();
    try {
      await this.store.reject(id);
      this.reviewed.add(id);
      get('announcement').textContent = `Rejection saved for ${id}.`;
    } catch {
      this.saveErrors.add(id);
      get('announcement').textContent = `Could not save the rejection for ${id}.`;
    } finally {
      this.saving.delete(id);
      this.renderReviewState();
    }
  }

  async loadStoredDetections() {
    try {
      await this.store.seedDetections(this.fixtures);
      this.detections = (await this.store.listDetections()).sort((first, second) => second.id.localeCompare(first.id));
      for (const id of await this.store.listRejected()) this.reviewed.add(id);
      this.renderHistory();
      this.renderReviewIndex();
      this.renderReview();
    } catch {
      get('announcement').textContent = 'Local storage is unavailable. Sample detections are displayed.';
    }
  }
}
