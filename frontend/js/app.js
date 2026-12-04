/* RedLine shared frontend helpers: API client, formatting, nav, toasts, typeahead. */

const API = '/api';

async function apiGet(path, params = {}) {
  const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ''));
  const res = await fetch(`${API}${path}${qs.toString() ? '?' + qs : ''}`);
  if (!res.ok) {
    let msg = 'Something went wrong. Please try again.';
    try { const j = await res.json(); msg = j.message || j.detail || msg; } catch (_) { /* keep default */ }
    throw new Error(msg);
  }
  return res.json();
}

async function apiPost(path, body) {
  const res = await fetch(`${API}${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = 'Could not save that. Please try again.';
    try { const j = await res.json(); msg = j.message || j.detail || msg; } catch (_) { /* keep default */ }
    throw new Error(msg);
  }
  return res.json();
}

/* ---------- route dropdown ----------
   Fills a <select> with the 14 routes. If the API is down (a cold start on a
   serverless host can take ~30 s) it shows a retry option instead of leaving
   "Loading routes…" on screen forever. */
async function fillRouteSelect(sel, { placeholder = 'Choose a route', onLoaded } = {}) {
  try {
    const routes = await apiGet('/routes');
    sel.innerHTML = `<option value="">${esc(placeholder)}</option>` + routes.map((r) =>
      `<option value="${esc(r.route_id)}">${esc(r.route_number)} — ${esc(r.name)}</option>`).join('');
    sel.onchange = null;
    if (onLoaded) await onLoaded(routes);
    return routes;
  } catch (err) {
    sel.innerHTML = '<option value="">Routes unavailable — click here to retry</option>';
    sel.onchange = async () => {
      sel.onchange = null;
      sel.innerHTML = '<option value="">Loading routes…</option>';
      toast('Retrying…');
      await fillRouteSelect(sel, { placeholder, onLoaded });
    };
    toast(err.message, true);
    return null;
  }
}

/* ---------- formatting ---------- */
function delayClass(min) { return min <= 2 ? 'on-time' : (min <= 7 ? 'minor' : 'major'); }
function delayLabel(min) { return min <= 2 ? 'On time' : (min <= 7 ? 'Minor delay' : 'Major delay'); }
function crowdClass(c) { return c === 'Empty' ? 'empty' : c === 'Moderate' ? 'moderate' : 'packed'; }
function fmtDelay(v) { return (v > 0 ? '+' : '') + Math.round(v); }
function esc(s) { return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function nowHHMM(offsetMin = 0) {
  const d = new Date(Date.now() + offsetMin * 60000);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

/* ---------- toast ---------- */
function toast(message, isError = false) {
  let el = document.querySelector('.toast');
  if (!el) { el = document.createElement('div'); el.className = 'toast'; document.body.appendChild(el); }
  el.innerHTML = `<span class="dot"></span>${esc(message)}`;
  el.classList.toggle('error', isError);
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 3800);
}

/* ---------- nav ---------- */
function initNav(active) {
  document.querySelectorAll('.nav-links a').forEach((a) => {
    if (a.getAttribute('href') === active) a.classList.add('active');
  });
  const btn = document.querySelector('.nav-toggle');
  if (btn) btn.addEventListener('click', () => document.querySelector('.nav-links').classList.toggle('open'));
}

/* ---------- stop typeahead bound to a route ---------- */
function bindStopSearch(input, listEl, routeId, onPick) {
  // routeId may be a string or a getter function (so it can change without rebinding)
  let timer, items = [], active = -1;
  const currentRoute = () => (typeof routeId === 'function' ? routeId() : routeId);

  async function search(q) {
    const rid = currentRoute();
    if (!rid) { items = []; render(); return; }
    try { items = await apiGet('/stops', { q, route_id: rid, limit: 8 }); }
    catch (_) { items = []; }
    active = -1; render();
  }

  function render() {
    if (!items.length) { listEl.classList.remove('open'); listEl.innerHTML = ''; return; }
    listEl.innerHTML = items.map((s, i) =>
      `<button type="button" data-i="${i}">${esc(s.name)}<span class="area">${esc(s.area || '')}</span></button>`).join('');
    listEl.classList.add('open');
    listEl.querySelectorAll('button').forEach((b) => {
      b.addEventListener('mousedown', (e) => { e.preventDefault(); pick(items[+b.dataset.i]); });
    });
  }

  function pick(stop) {
    input.value = stop.name;
    input.dataset.stopId = stop.stop_id;
    listEl.classList.remove('open');
    if (onPick) onPick(stop);
  }

  input.addEventListener('input', () => {
    input.dataset.stopId = '';
    clearTimeout(timer);
    timer = setTimeout(() => search(input.value.trim()), 180);
  });
  input.addEventListener('focus', () => search(input.value.trim()));
  input.addEventListener('blur', () => setTimeout(() => listEl.classList.remove('open'), 150));
  input.addEventListener('keydown', (e) => {
    if (!listEl.classList.contains('open')) return;
    const btns = listEl.querySelectorAll('button');
    if (e.key === 'ArrowDown') { active = Math.min(active + 1, btns.length - 1); e.preventDefault(); }
    if (e.key === 'ArrowUp') { active = Math.max(active - 1, 0); e.preventDefault(); }
    if (e.key === 'Enter' && active >= 0) { e.preventDefault(); pick(items[active]); return; }
    btns.forEach((b, i) => b.classList.toggle('active', i === active));
  });
}

/* ---------- small helpers ---------- */
function skeletonRows(n, h = 18) {
  return Array.from({ length: n }, () => `<div class="skeleton mb-8" style="height:${h}px"></div>`).join('');
}
function statusPill(min) {
  return `<span class="status-pill"><span class="dot" style="background:${min <= 2 ? '#fff' : min <= 7 ? '#FF6B6B' : '#E10600'}"></span>${delayLabel(min)}</span>`;
}
