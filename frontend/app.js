/* LabelAssist frontend - plain JS, no build step.
 *
 * "Action" = one discrete user gesture (click, drag-release, button, key command).
 * The count is logged with the time per image in /api/worklog and is used to compare manual vs assisted.
 */
const $ = (s) => document.querySelector(s);
const api = {
  async j(method, url, body, form) {
    const opt = { method };
    if (form) opt.body = form;
    else if (body !== undefined) { opt.headers = { 'Content-Type': 'application/json' }; opt.body = JSON.stringify(body); }
    const r = await fetch(url, opt);
    if (!r.ok) {
      let m = await r.text();
      try { m = JSON.parse(m).detail || m; } catch (e) { /* keep text */ }
      throw new Error(typeof m === 'string' ? m : JSON.stringify(m));
    }
    return r.status === 204 ? null : r.json();
  },
  get: (u) => api.j('GET', u),
  post: (u, b) => api.j('POST', u, b === undefined ? {} : b),
  put: (u, b) => api.j('PUT', u, b),
  del: (u) => api.j('DELETE', u),
};

const S = {
  projects: [], project: null,
  images: [], classes: [], img: null, bitmap: null, anns: [],
  tool: 'box', cls: null, selected: null,
  view: { s: 1, ox: 0, oy: 0 },
  drag: null, pan: null, space: false,
  poly: [],                 // polygon being drawn
  pending: null,            // smart-click state {points, polygon, bbox}
  t0: 0, actions: 0,
};

const cv = $('#cv'), ctx = cv.getContext('2d');
const classColor = (id, alpha = 1) => `hsl(${(id * 67) % 360} 80% 60% / ${alpha})`;
const act = (n = 1) => { S.actions += n; updateHud(); };

function toast(msg) {
  const t = $('#toast'); t.textContent = msg; t.style.display = 'block';
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.style.display = 'none'), 3500);
}
const guard = (fn) => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message); console.error(e); } };

/* ------------------------------------------------------------ data loading */
const store = { get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
                set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } } };
async function loadProjects() {
  S.projects = await api.get('api/projects');
  const sel = $('#project'); sel.innerHTML = '';
  for (const p of S.projects) {
    const o = document.createElement('option');
    o.value = p.id; o.textContent = `${p.name} (${p.n_images})`; sel.appendChild(o);
  }
  if (!S.projects.find((p) => p.id === S.project)) {
    const saved = +store.get('labelassist.project');
    S.project = (S.projects.find((p) => p.id === saved) || S.projects[0] || {}).id ?? null;
  }
  sel.value = S.project;
}
async function switchProject(id) {
  S.project = id; store.set('labelassist.project', id);
  S.img = null; S.bitmap = null; S.anns = []; S.cls = null;
  $('#project').value = id;
  $('#exp_coco').href = `api/export?project_id=${id}&format=coco`;
  $('#exp_yolo').href = `api/export?project_id=${id}&format=yolo`;
  $('#exp_log').href = `api/worklog.csv?project_id=${id}`;
  await loadClasses(); await loadImages();
  if (S.images.length) await openImage(S.images[0].id); else { renderAnns(); draw(); updateHud(); }
}
async function loadImages() { S.images = await api.get(`api/images?project_id=${S.project}`); renderImages(); }
async function loadClasses() {
  S.classes = await api.get(`api/classes?project_id=${S.project}`);
  if (!S.classes.find((c) => c.id === S.cls)) S.cls = S.classes.length ? S.classes[0].id : null;
  renderClasses();
}
async function openImage(id) {
  const meta = S.images.find((i) => i.id === id);
  if (!meta) return;
  S.img = meta; S.selected = null; S.poly = []; S.pending = null; S.drag = null;
  S.bitmap = await createImageBitmap(await (await fetch(`api/images/${id}/file`)).blob());
  S.anns = await api.get(`api/images/${id}/annotations`);
  S.t0 = performance.now(); S.actions = 0;
  fit(); renderImages(); renderAnns(); draw(); updateHud();
}

/* ------------------------------------------------------------ rendering: side panels */
function renderImages() {
  const ul = $('#imagelist'); ul.innerHTML = '';
  for (const im of S.images) {
    const li = document.createElement('li');
    if (S.img && S.img.id === im.id) li.className = 'sel';
    li.innerHTML = `<span class="grow">${esc(im.original_name)}</span><span class="badge">${im.n_accepted}${im.n_proposed ? ' +' + im.n_proposed : ''}</span>`;
    li.onclick = guard(() => openImage(im.id));
    ul.appendChild(li);
  }
}
function renderClasses() {
  const ul = $('#classlist'); ul.innerHTML = '';
  S.classes.forEach((c, i) => {
    const li = document.createElement('li');
    if (c.id === S.cls) li.className = 'sel';
    li.innerHTML = `<span class="dot" style="background:${classColor(c.id)}"></span><span class="grow">${i < 9 ? i + 1 + '. ' : ''}${esc(c.name)}${c.prompt ? ` <small class="hint">“${esc(c.prompt)}”</small>` : ''}</span><button class="x edit" title="describe this label for the AI">✎</button><button class="x" title="delete class">✕</button>`;
    li.onclick = () => { S.cls = c.id; renderClasses(); };
    li.querySelector('.edit').onclick = guard(async (e) => {
      e.stopPropagation();
      const v = prompt(`How should the AI find "${c.name}"? Describe it in plain words (empty = use the label name):`, c.prompt || '');
      if (v === null) return;
      await api.put(`api/classes/${c.id}`, { prompt: v }); await loadClasses();
    });
    li.querySelector('.x').onclick = guard(async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete class "${c.name}" and all its annotations?`)) return;
      await api.del(`api/classes/${c.id}`); await loadClasses(); await loadImages();
      if (S.img) { S.anns = await api.get(`api/images/${S.img.id}/annotations`); renderAnns(); draw(); }
    });
    ul.appendChild(li);
  });
}
function renderAnns() {
  const ul = $('#annlist'); ul.innerHTML = '';
  for (const a of S.anns) {
    const c = S.classes.find((x) => x.id === a.class_id);
    const li = document.createElement('li');
    if (a.id === S.selected) li.className = 'sel';
    li.innerHTML = `<span class="dot" style="background:${classColor(a.class_id)}"></span>
      <span class="grow">${esc(c ? c.name : '?')}</span>
      <span class="tag ${a.source}">${a.source}${a.score != null ? ' ' + a.score.toFixed(2) : ''}</span>
      ${a.status === 'proposed' ? '<span class="tag proposed">proposed</span><button class="x ok" title="accept">✓</button>' : ''}
      <button class="x del" title="delete">✕</button>`;
    li.onclick = () => { S.selected = a.id; renderAnns(); draw(); };
    const ok = li.querySelector('.ok');
    if (ok) ok.onclick = guard(async (e) => { e.stopPropagation(); await updateAnn(a.id, { status: 'accepted' }); act(); });
    li.querySelector('.del').onclick = guard(async (e) => { e.stopPropagation(); await deleteAnn(a.id); act(); });
    ul.appendChild(li);
  }
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function updateHud() {
  $('#actions').textContent = `${S.actions} action${S.actions === 1 ? '' : 's'}`;
  const manual = $('#mode').value === 'manual';
  $('#prelabel').disabled = manual || !S.img;
  document.querySelector('[data-tool=smart]').disabled = manual;
  if (manual && S.tool === 'smart') setTool('box');
  const hints = {
    select: 'Click to select · drag to move · drag corner handles to resize boxes · Del removes · A accepts',
    box: 'Drag to draw a box with the selected class',
    polygon: 'Click vertices · click the first vertex or press Enter to close · Esc cancels',
    smart: 'AI: left-click = object, right-click / Shift+click = not object · Enter commits the mask · Esc cancels',
  };
  $('#hint').textContent = hints[S.tool] + ' · wheel = zoom · Space+drag = pan';
}
setInterval(() => {
  if (!S.img) return;
  const s = Math.floor((performance.now() - S.t0) / 1000);
  $('#timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}, 500);

/* ------------------------------------------------------------ canvas */
function resize() { cv.width = cv.clientWidth; cv.height = cv.clientHeight; fit(); draw(); }
function fit() {
  if (!S.bitmap) return;
  const s = Math.min(cv.width / S.bitmap.width, cv.height / S.bitmap.height) * 0.95;
  S.view = { s, ox: (cv.width - S.bitmap.width * s) / 2, oy: (cv.height - S.bitmap.height * s) / 2 };
}
const toScreen = (x, y) => [x * S.view.s + S.view.ox, y * S.view.s + S.view.oy];
const toImg = (sx, sy) => [(sx - S.view.ox) / S.view.s, (sy - S.view.oy) / S.view.s];
function evPos(e) { const r = cv.getBoundingClientRect(); return toImg(e.clientX - r.left, e.clientY - r.top); }

function pathPoly(poly) {
  ctx.beginPath();
  poly.forEach(([x, y], i) => { const [sx, sy] = toScreen(x, y); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); });
  ctx.closePath();
}
function boxHandles(a) { const [x, y, w, h] = a.bbox; return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]; }

function draw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.bitmap) return;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(S.bitmap, S.view.ox, S.view.oy, S.bitmap.width * S.view.s, S.bitmap.height * S.view.s);
  ctx.font = '12px system-ui';
  for (const a of S.anns) {
    const col = classColor(a.class_id), sel = a.id === S.selected;
    ctx.lineWidth = sel ? 3 : 2; ctx.strokeStyle = col; ctx.fillStyle = classColor(a.class_id, 0.3);
    ctx.setLineDash(a.status === 'proposed' ? [6, 4] : []);
    if (a.polygon) { pathPoly(a.polygon); ctx.fill(); ctx.stroke(); }
    const [x, y, w, h] = a.bbox, [sx, sy] = toScreen(x, y);
    if (!a.polygon || sel) ctx.strokeRect(sx, sy, w * S.view.s, h * S.view.s);
    ctx.setLineDash([]);
    const c = S.classes.find((k) => k.id === a.class_id);
    const label = (c ? c.name : '?') + (a.score != null ? ` ${a.score.toFixed(2)}` : '');
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = col; ctx.fillRect(sx, sy - 16, tw, 16);
    ctx.fillStyle = '#000'; ctx.fillText(label, sx + 4, sy - 4);
    if (sel && !a.polygon) for (const [hx, hy] of boxHandles(a)) { const [px, py] = toScreen(hx, hy); ctx.fillStyle = '#fff'; ctx.fillRect(px - 4, py - 4, 8, 8); }
  }
  // in-progress shapes
  if (S.drag && S.drag.type === 'box') {
    const [a, b] = [toScreen(S.drag.x0, S.drag.y0), toScreen(S.drag.x1, S.drag.y1)];
    ctx.strokeStyle = '#fff'; ctx.setLineDash([4, 3]); ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.setLineDash([]);
  }
  if (S.poly.length) {
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath();
    S.poly.forEach(([x, y], i) => { const [sx, sy] = toScreen(x, y); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); });
    ctx.stroke();
    for (const [x, y] of S.poly) { const [sx, sy] = toScreen(x, y); ctx.fillStyle = '#fff'; ctx.fillRect(sx - 3, sy - 3, 6, 6); }
  }
  if (S.pending) {
    if (S.pending.polygon) { ctx.fillStyle = '#a06bff55'; ctx.strokeStyle = '#a06bff'; ctx.lineWidth = 2; pathPoly(S.pending.polygon); ctx.fill(); ctx.stroke(); }
    for (const p of S.pending.points) {
      const [sx, sy] = toScreen(p.x, p.y);
      ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 7); ctx.fillStyle = p.label ? '#2ecc71' : '#e74c3c'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }
}

/* ------------------------------------------------------------ annotation operations */
async function createAnn(a) {
  if (S.cls == null) { toast('Add or select a class first'); return null; }
  const r = await api.post(`api/images/${S.img.id}/annotations`, { class_id: S.cls, ...a });
  S.anns.push(r); S.selected = r.id; renderAnns(); draw(); refreshCounts();
  return r;
}
async function updateAnn(id, patch) {
  const r = await api.put(`api/annotations/${id}`, patch);
  S.anns = S.anns.map((a) => (a.id === id ? r : a)); renderAnns(); draw(); refreshCounts();
}
async function deleteAnn(id) {
  await api.del(`api/annotations/${id}`);
  S.anns = S.anns.filter((a) => a.id !== id); if (S.selected === id) S.selected = null;
  renderAnns(); draw(); refreshCounts();
}
async function refreshCounts() { S.images = await api.get(`api/images?project_id=${S.project}`); S.img = S.images.find((i) => i.id === S.img.id) || S.img; renderImages(); }

function hit(x, y) {
  for (let i = S.anns.length - 1; i >= 0; i--) {
    const a = S.anns[i];
    if (a.polygon ? pointInPoly(x, y, a.polygon) : (x >= a.bbox[0] && x <= a.bbox[0] + a.bbox[2] && y >= a.bbox[1] && y <= a.bbox[1] + a.bbox[3])) return a;
  }
  return null;
}
function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function handleAt(a, x, y) {
  if (!a || a.polygon) return -1;
  return boxHandles(a).findIndex(([hx, hy]) => Math.hypot((hx - x) * S.view.s, (hy - y) * S.view.s) < 9);
}

/* ------------------------------------------------------------ AI actions */
const smartClick = guard(async (x, y, label) => {
  if (S.cls == null) return toast('Add or select a class first');
  if (!S.pending) S.pending = { points: [], polygon: null, bbox: null };
  S.pending.points.push({ x, y, label }); act(); draw();
  const r = await api.post(`api/images/${S.img.id}/segment`, { points: S.pending.points });
  S.pending.polygon = r.polygon; S.pending.bbox = r.bbox; draw();
  $('#hint').textContent = `mask ready (${r.latency_ms} ms) · click to refine · Enter to commit · Esc to cancel`;
});
const commitSmart = guard(async () => {
  if (!S.pending || !S.pending.polygon) return;
  await createAnn({ bbox: S.pending.bbox, polygon: S.pending.polygon, source: 'sam' });
  S.pending = null; act(); updateHud(); draw();
});
const prelabel = guard(async () => {
  if (!S.img) return;
  const detector = $('#detector').value;
  if (detector === 'open_vocab' && !S.classes.length) return toast('Add your labels first - the AI looks for your label names');
  $('#prelabel').disabled = true; $('#prelabel').textContent = 'Detecting…';
  let r;
  try {
    r = await api.post(`api/images/${S.img.id}/prelabel`, { detector, score_thresh: +$('#thr').value, create_missing: S.classes.length === 0 });
  } finally { $('#prelabel').textContent = 'Auto pre-label (N)'; updateHud(); }
  act();
  await loadClasses();
  S.anns = await api.get(`api/images/${S.img.id}/annotations`); renderAnns(); draw(); refreshCounts();
  const sk = Object.entries(r.skipped_labels).map(([k, v]) => `${k}×${v}`).join(', ');
  toast(`${r.created.length} proposals in ${(r.latency_ms / 1000).toFixed(1)} s` + (sk ? ` · ignored (no such label): ${sk}` : ''));
});
const acceptAll = guard(async () => {
  if (!S.img) return;
  await api.post(`api/images/${S.img.id}/accept_all`); act();
  S.anns = await api.get(`api/images/${S.img.id}/annotations`); renderAnns(); draw(); refreshCounts();
});
const done = guard(async () => {
  if (!S.img) return;
  const seconds = (performance.now() - S.t0) / 1000;
  const n = S.anns.filter((a) => a.status === 'accepted').length;
  await api.post('api/worklog', { image_id: S.img.id, annotator: $('#annotator').value || 'anon', mode: $('#mode').value, seconds, n_actions: S.actions, n_annotations: n });
  const i = S.images.findIndex((x) => x.id === S.img.id);
  const next = S.images[i + 1];
  toast(`logged ${seconds.toFixed(1)} s, ${S.actions} actions`);
  if (next) await openImage(next.id);
});

/* ------------------------------------------------------------ mouse */
cv.addEventListener('contextmenu', (e) => e.preventDefault());
cv.addEventListener('mousedown', (e) => {
  if (!S.img) return;
  const [x, y] = evPos(e);
  if (e.button === 1 || (e.button === 0 && S.space)) { S.pan = { sx: e.clientX, sy: e.clientY, ox: S.view.ox, oy: S.view.oy }; return; }
  if (S.tool === 'box' && e.button === 0) { S.drag = { type: 'box', x0: x, y0: y, x1: x, y1: y }; }
  else if (S.tool === 'polygon' && e.button === 0) {
    if (S.poly.length >= 3) {
      const [fx, fy] = toScreen(...S.poly[0]), [sx, sy] = toScreen(x, y);
      if (Math.hypot(fx - sx, fy - sy) < 10) { act(); return commitPolygon(); }
    }
    S.poly.push([x, y]); act(); draw();
  }
  else if (S.tool === 'smart' && (e.button === 0 || e.button === 2)) { smartClick(x, y, e.button === 2 || e.shiftKey ? 0 : 1); }
  else if (S.tool === 'select' && e.button === 0) {
    const cur = S.anns.find((a) => a.id === S.selected);
    const h = handleAt(cur, x, y);
    if (h >= 0) { S.drag = { type: 'resize', ann: cur, h, orig: [...cur.bbox], moved: false }; return; }
    const a = hit(x, y);
    S.selected = a ? a.id : null; renderAnns();
    if (a) S.drag = { type: 'move', ann: a, sx: x, sy: y, bbox: [...a.bbox], poly: a.polygon ? a.polygon.map((p) => [...p]) : null, moved: false };
    draw();
  }
});
window.addEventListener('mousemove', (e) => {
  if (S.pan) { S.view.ox = S.pan.ox + e.clientX - S.pan.sx; S.view.oy = S.pan.oy + e.clientY - S.pan.sy; draw(); return; }
  if (!S.drag) return;
  const [x, y] = evPos(e), d = S.drag;
  if (d.type === 'box') { d.x1 = x; d.y1 = y; }
  else if (d.type === 'move') {
    const dx = x - d.sx, dy = y - d.sy; d.moved = true;
    d.ann.bbox = [d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2], d.bbox[3]];
    if (d.poly) d.ann.polygon = d.poly.map(([px, py]) => [px + dx, py + dy]);
  } else if (d.type === 'resize') {
    d.moved = true;
    const [bx, by, bw, bh] = d.orig, corners = [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]];
    const [ox, oy] = corners[(d.h + 2) % 4];
    d.ann.bbox = [Math.min(x, ox), Math.min(y, oy), Math.abs(x - ox), Math.abs(y - oy)];
  }
  draw();
});
window.addEventListener('mouseup', guard(async () => {
  if (S.pan) { S.pan = null; return; }
  const d = S.drag; if (!d) return;
  S.drag = null;
  if (d.type === 'box') {
    const x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1), w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
    if (w * S.view.s > 5 && h * S.view.s > 5) { await createAnn({ bbox: [x, y, w, h], source: 'manual' }); act(); }
    else draw();
  } else if (d.moved) {
    await updateAnn(d.ann.id, d.type === 'move' && d.ann.polygon ? { bbox: d.ann.bbox, polygon: d.ann.polygon } : { bbox: d.ann.bbox }); act();
  }
}));
cv.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = e.deltaY < 0 ? 1.15 : 1 / 1.15, [ix, iy] = toImg(mx, my);
  S.view.s *= k; S.view.ox = mx - ix * S.view.s; S.view.oy = my - iy * S.view.s; draw();
}, { passive: false });

const commitPolygon = guard(async () => {
  if (S.poly.length < 3) return;
  const poly = S.poly; S.poly = [];
  const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
  await createAnn({ bbox: [Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)], polygon: poly, source: 'manual' });
});

/* ------------------------------------------------------------ keyboard */
function setTool(t) {
  if (t === 'smart' && $('#mode').value === 'manual') return toast('Smart click is disabled in Manual mode');
  S.tool = t; S.poly = []; S.pending = null; S.drag = null;
  document.querySelectorAll('#toolbar [data-tool]').forEach((b) => b.classList.toggle('active', b.dataset.tool === t));
  cv.style.cursor = t === 'select' ? 'default' : 'crosshair';
  updateHud(); draw();
}
window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName) && e.key !== 'Escape') return;
  if (e.code === 'Space') { S.space = true; e.preventDefault(); return; }
  const k = e.key;
  if (k >= '1' && k <= '9' && S.classes[+k - 1]) { S.cls = S.classes[+k - 1].id; renderClasses(); if (S.selected) { updateAnn(S.selected, { class_id: S.cls }).then(() => act()).catch((x) => toast(x.message)); } }
  else if (k === 'b') setTool('box'); else if (k === 'p') setTool('polygon'); else if (k === 's') setTool('smart'); else if (k === 'v') setTool('select');
  else if (k === 'f') { fit(); draw(); }
  else if (k === 'n') prelabel();
  else if (k === 'A') acceptAll();
  else if (k === 'a' && S.selected) updateAnn(S.selected, { status: 'accepted' }).then(() => act()).catch((x) => toast(x.message));
  else if ((k === 'Delete' || k === 'Backspace') && S.selected) deleteAnn(S.selected).then(() => act()).catch((x) => toast(x.message));
  else if (k === 'Enter') {
    if (S.tool === 'polygon' && S.poly.length >= 3) { act(); commitPolygon(); }
    else if (S.tool === 'smart' && S.pending) commitSmart();
    else done();
  }
  else if (k === 'Escape') { S.poly = []; S.pending = null; S.drag = null; updateHud(); draw(); }
});
window.addEventListener('keyup', (e) => { if (e.code === 'Space') S.space = false; });

/* ------------------------------------------------------------ wiring */
$('#upload').onchange = guard(async (e) => {
  const form = new FormData();
  for (const f of e.target.files) form.append('files', f);
  const r = await api.j('POST', `api/images?project_id=${S.project}`, undefined, form);
  e.target.value = '';
  if (r.errors.length) toast(`${r.errors.length} file(s) skipped: ${r.errors[0].error}`);
  await loadImages(); await loadProjects();
  if (!S.img && r.created.length) await openImage(r.created[0].id);
});
$('#classform').onsubmit = guard(async (e) => {
  e.preventDefault();
  const name = $('#classname').value.trim(); if (!name) return;
  const c = await api.post('api/classes', { project_id: S.project, name, prompt: $('#classprompt').value.trim() || null });
  $('#classname').value = ''; $('#classprompt').value = '';
  S.cls = c.id; await loadClasses();
});
$('#thr').oninput = () => ($('#thr_out').textContent = (+$('#thr').value).toFixed(2));
const setThr = (v) => { $('#thr').value = v; $('#thr').oninput(); };
$('#detector').onchange = () => {
  const ov = $('#detector').value === 'open_vocab';
  $('#det_hint').textContent = ov ? 'Finds your label names in any image, no training needed.'
                                  : 'Faster R-CNN fine-tuned on labels exported from this tool (scripts/finetune_detector.py).';
  setThr(ov ? 0.3 : 0.5);
};
$('#project').onchange = guard(() => switchProject(+$('#project').value));
$('#newproject').onclick = guard(async () => {
  const name = (prompt('Name of the new project (e.g. "street scenes", "x-rays", "invoices"):') || '').trim();
  if (!name) return;
  const p = await api.post('api/projects', { name });
  await loadProjects(); await switchProject(p.id);
  toast('Project created - add your labels on the left, then upload images');
});
$('#delproject').onclick = guard(async () => {
  const p = S.projects.find((x) => x.id === S.project); if (!p) return;
  if (!confirm(`Delete project "${p.name}" with all its images, labels and annotations?`)) return;
  await api.del(`api/projects/${p.id}`); S.project = null;
  await loadProjects();
  if (S.project != null) await switchProject(S.project);
});
$('#prelabel').onclick = prelabel;
$('#acceptall').onclick = acceptAll;
$('#done').onclick = done;
$('#fit').onclick = () => { fit(); draw(); };
$('#mode').onchange = updateHud;
document.querySelectorAll('#toolbar [data-tool]').forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
window.addEventListener('resize', resize);

async function pollHealth() {
  try {
    const h = await api.get('api/health'), m = h.models;
    $('#modelstate').textContent = `SAM: ${m.segmenter} · detector: ${m.open_vocab}${m.custom_available ? ' (+ custom: ' + m.detector + ')' : ''}${m.device ? ' · ' + m.device : ''}`;
    $('#detector').querySelector('[value=custom]').disabled = !m.custom_available;
  } catch (e) { $('#modelstate').textContent = 'server unreachable'; }
}

(async () => {
  resize(); setTool('box');
  await loadProjects();
  if (S.project != null) await switchProject(S.project);
  pollHealth(); setInterval(pollHealth, 5000);
})();
