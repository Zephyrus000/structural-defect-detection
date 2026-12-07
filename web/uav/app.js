import {captureLimit} from './review-store.js?v=webcam-1';

const get = id => document.getElementById(id);

/** Route the inspection views and display captures from this browser. */
export class InspectionDashboard {
  constructor({store}) {
    this.store = store;
    this.captures = [];
    this.imageUrls = [];
    this.activeScreen = null;
  }

  start() {
    document.querySelector('.skip-link').addEventListener('click', event => {
      event.preventDefault();
      get(`${this.activeScreen}-title`).focus();
    });
    window.addEventListener('hashchange', () => this.openInspectionScreen());
    this.openInspectionScreen();
    this.loadStoredDetections();
  }

  openInspectionScreen() {
    const route = window.location.hash.slice(1).split('/')[0];
    const target = ['analysis', 'inspect', 'settings'].includes(route) ? route : 'live';
    const didSwitch = this.activeScreen !== target;
    this.activeScreen = target;
    for (const link of document.querySelectorAll('[data-screen]')) {
      const active = link.dataset.screen === target;
      get(`${link.dataset.screen}-screen`).hidden = !active;
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    const title = get(`${target}-title`);
    document.title = `AeroInspect — ${title.textContent}`;
    if (didSwitch && window.location.hash) {
      title.focus({preventScroll: true});
      window.scrollTo(0, 0);
    }
  }

  renderHistory() {
    const container = get('capture-list');
    container.replaceChildren();
    for (const url of this.imageUrls) URL.revokeObjectURL(url);
    this.imageUrls = [];

    for (const capture of this.captures) {
      const card = document.createElement('li');
      const url = URL.createObjectURL(capture.image);
      this.imageUrls.push(url);
      const link = document.createElement('a');
      link.href = url;
      const image = document.createElement('img');
      image.src = url;
      image.alt = 'Inspected frame with defect overlays';
      image.loading = 'lazy';
      link.append(image);

      const detail = document.createElement('div');
      detail.className = 'capture-detail';
      const time = document.createElement('time');
      time.dateTime = new Date(capture.capturedAt).toISOString();
      time.textContent = new Date(capture.capturedAt).toLocaleString();
      const detections = document.createElement('ul');
      detections.className = 'defect-list';
      for (const {label, confidence} of capture.detections) {
        const item = document.createElement('li');
        const score = document.createElement('strong');
        score.textContent = `${(confidence * 100).toFixed(1)}%`;
        item.append(label, score);
        detections.append(item);
      }
      detail.append(time, detections);
      card.append(link, detail);
      container.append(card);
    }

    get('capture-count').textContent = this.captures.length;
    const empty = get('capture-empty');
    empty.hidden = this.captures.length > 0;
    empty.textContent = 'No defect captures yet. Start the camera in Live inspection.';
  }

  async loadStoredDetections() {
    try {
      const records = await this.store.listCaptures();
      const byId = new Map([...records, ...this.captures].map(record => [record.id, record]));
      this.captures = [...byId.values()].sort((a, b) => b.capturedAt - a.capturedAt).slice(0, captureLimit);
    } catch {
      this.showStorageError();
    }
    this.renderHistory();
  }

  async recordCapture(capture) {
    this.captures = [capture, ...this.captures].slice(0, captureLimit);
    this.renderHistory();
    try {
      await this.store.saveCapture(capture);
    } catch {
      this.showStorageError();
    }
  }

  showStorageError() {
    const status = get('capture-status');
    status.textContent = 'Local storage is unavailable. New captures are kept until this page closes.';
    status.hidden = false;
  }
}
