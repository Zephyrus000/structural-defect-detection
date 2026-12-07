const storageKey = 'aeroinspect-settings';
const profiles = {pi3: 'Pi 3', pi4: 'Pi 4', pi5: 'Pi 5', local: 'Local'};
const models = {demo_960_fast: '960 · Fast', demo_960_quality: '960 · Quality', demo_fhd_quality: 'Full HD · Quality'};

function backendOrigin(value) {
  const url = new URL(value.trim() || location.origin);
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.pathname !== '/' || url.search || url.hash) {
    throw new Error('Enter a backend origin such as http://127.0.0.1:8000.');
  }
  return url.origin;
}

export function applyInspectionSettings(body, endpoint, settings) {
  if (settings.preset) body.set('preset', settings.preset);
  if (settings.confidence !== '') body.set('confidence', settings.confidence);
  return new URL(endpoint, settings.origin).href;
}

export function resolveInspectionAssets(data, endpoint) {
  for (const asset of [data.image, data.crack_mask]) {
    if (asset?.url) asset.url = new URL(asset.url, endpoint).href;
  }
  return data;
}

export function mountSettings(form) {
  const {profile, backend, preset, confidence} = form.elements;
  const status = document.getElementById('settings-status');
  const save = form.querySelector('button[type="submit"]');
  let settings = {origin: location.origin, preset: '', confidence: ''};
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (saved && Object.hasOwn(profiles, saved.profile)) {
      settings = {...saved, origin: backendOrigin(saved.origin)};
      profile.value = settings.profile;
      backend.value = settings.origin;
      confidence.value = settings.confidence;
    }
  } catch {
    // The current origin still works when browser storage is unavailable.
  }

  let pending;
  function show(message, error = false) {
    status.textContent = message;
    status.classList.toggle('is-error', error);
  }

  async function checkBackend() {
    pending?.abort();
    const request = new AbortController();
    pending = request;
    const preferred = preset.disabled && preset.options.length === 1 ? settings.preset : preset.value;
    save.disabled = true;
    preset.disabled = true;
    show('Checking backend…');
    try {
      const origin = backendOrigin(backend.value);
      const response = await fetch(new URL('/api/v1/health', origin), {
        signal: AbortSignal.any([request.signal, AbortSignal.timeout(5000)]),
      });
      const health = await response.json();
      if (request !== pending) return;
      if (!Object.hasOwn(profiles, health.runtime_profile)) throw new Error('This backend does not report a runtime profile.');
      if (!profile.value) profile.value = health.runtime_profile;
      if (profile.value !== health.runtime_profile) {
        throw new Error(`This backend reports ${profiles[health.runtime_profile]}. Enter the URL for ${profiles[profile.value]}.`);
      }
      const defaultPreset = new Option('Backend default', '');
      defaultPreset.disabled = health.presets?.[health.default_preset] !== true;
      preset.replaceChildren(defaultPreset);
      for (const [value, label] of Object.entries(models)) {
        if (health.presets?.[value] === true) preset.add(new Option(label, value));
      }
      const available = [...preset.options].filter(option => !option.disabled);
      if (!available.length) throw new Error('No inspection model is ready on this backend.');
      preset.value = available.some(option => option.value === preferred) ? preferred : available[0].value;
      confidence.min = String(health.min_confidence);
      confidence.placeholder = String(health.min_confidence);
      preset.disabled = false;
      save.disabled = false;
      show(`${profiles[health.runtime_profile]} connected. Detector minimum confidence is ${health.min_confidence}.`);
      return origin;
    } catch (error) {
      if (request === pending) {
        show(['TypeError', 'TimeoutError'].includes(error.name) ? 'Could not connect to the inspection backend.' : error.message, true);
      }
    }
  }

  for (const control of [profile, backend]) control.addEventListener('change', checkBackend);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const origin = await checkBackend();
    if (!origin || !form.reportValidity()) return;
    settings = {profile: profile.value, origin, preset: preset.value, confidence: confidence.value};
    try {
      localStorage.setItem(storageKey, JSON.stringify(settings));
      show('Saved for Live inspection and Inspect media.');
    } catch {
      show('Applied for this page. Browser storage is unavailable.', true);
    }
  });
  void checkBackend();
  return () => settings;
}
