// CAMoE — interactive routing laboratory.
//
// The task is two-dimensional, so the plane itself is the interface: click
// anywhere and see which expert each of the three gates routes that point to,
// what it predicts, whether it is right, and what the routing cost.
//
// Three models, same experts, different gates:
//   channel  the gate sees the channel-quality scalar
//   blind    the gate does not
//   decoy    the gate sees a random scalar instead - the control that shows
//            whether the channel input is doing work, or whether any extra
//            input would have produced the same behaviour

'use strict';

const ARMS = ['channel', 'blind', 'decoy'];
const ARM_LABEL = {channel: 'Channel-aware', blind: 'Blind', decoy: 'Decoy (control)'};
const ARM_SUB = {
  channel: 'gate sees channel quality',
  blind: 'gate sees only the point',
  decoy: 'gate sees a random scalar',
};
const ROUTE_COLOURS = ['#58a6ff', '#3fb950', '#d29922', '#f0883e', '#8b949e'];
const N_ROUTES = 5, LOCAL_IDX = 4, EXTENT = 5.2;

const C = {
  sessions: {}, manifest: null, stored: null,
  // about 1 sigma from cluster 0's centre, i.e. a typical training point rather
  // than the extrapolation the previous default (2.1, 2.1) landed in at 4.2 sigma
  query: [3.4, 0.4], channel: 0.5, mapRes: 56,
  maps: {}, lastPoint: {}, sweep: null,
};

const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));

function setStatus(m, k) { const e = $('#status'); e.textContent = m; e.className = k || ''; }
function progress(f, m) {
  const b = $('#progress');
  if (f === null) { b.style.display = 'none'; return; }
  b.style.display = 'block';
  $('#progress-fill').style.width = `${Math.round(100 * f)}%`;
  $('#progress-text').textContent = m || '';
}
function toast(m, k) {
  const e = $('#toast'); e.textContent = m; e.className = 'toast show ' + (k || '');
  clearTimeout(e._t); e._t = setTimeout(() => { e.className = 'toast'; }, 4200);
}

const routeName = i => i === LOCAL_IDX ? 'local fallback' : `expert ${i}`;

// ------------------------------------------------------------- inference ---
/** Run one arm on a batch of points at a fixed channel quality. */
async function runArm(arm, X, channel, noiseSeed) {
  const s = C.sessions[arm];
  const n = X.length / 2;
  const ch = new Float32Array(n).fill(channel);
  const feeds = {
    features: new ort.Tensor('float32', X, [n, 2]),
    channel_quality: new ort.Tensor('float32', ch, [n, 1]),
  };
  if (s.inputNames.includes('decoy_noise')) {
    // The decoy gate's extra input is noise by construction. Feeding a seeded
    // sequence instead of Math.random keeps a result reproducible for a given
    // seed, which the live/stored distinction depends on.
    const u = CamoeTask.rng32(noiseSeed === undefined ? 12345 : noiseSeed);
    const dn = new Float32Array(n);
    for (let i = 0; i < n; i++) dn[i] = u() * 2 - 1;
    feeds.decoy_noise = new ort.Tensor('float32', dn, [n, 1]);
  }
  const t0 = performance.now();
  const out = await s.run(feeds);
  const ms = performance.now() - t0;
  return {logits: out.logits.data, soft: out.soft_weights.data,
          comm: out.comm_cost.data, n, ms};
}

function argmaxRow(arr, off, len) {
  let bi = 0, bv = -Infinity;
  for (let i = 0; i < len; i++) { const v = arr[off + i]; if (v > bv) { bv = v; bi = i; } }
  return bi;
}

// ================================================================= plane ===
function drawPlane(canvas, routeMap, opts) {
  const {query, showCentres = true, res = C.mapRes} = opts || {};
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (routeMap) {
    const img = ctx.createImageData(res, res);
    for (let i = 0; i < res * res; i++) {
      const c = ROUTE_COLOURS[routeMap[i]] || '#444';
      const r = parseInt(c.slice(1, 3), 16), g = parseInt(c.slice(3, 5), 16),
            b = parseInt(c.slice(5, 7), 16);
      img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b;
      img.data[4 * i + 3] = 150;
    }
    const off = document.createElement('canvas');
    off.width = res; off.height = res;
    off.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, W, H);
  }

  const toPx = (x, y) => [(x + EXTENT) / (2 * EXTENT) * W, (EXTENT - y) / (2 * EXTENT) * H];

  // axes
  ctx.strokeStyle = 'rgba(230,237,243,.18)'; ctx.lineWidth = 1;
  const [ox, oy] = toPx(0, 0);
  ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, H);
  ctx.moveTo(0, oy); ctx.lineTo(W, oy); ctx.stroke();

  if (showCentres) {
    CamoeTask.CENTRES.forEach(([cx, cy], k) => {
      const [px, py] = toPx(cx, cy);
      // one standard deviation of the training cloud
      ctx.strokeStyle = 'rgba(230,237,243,.30)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(px, py, CamoeTask.SPREAD / (2 * EXTENT) * W, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(230,237,243,.75)';
      ctx.beginPath(); ctx.arc(px, py, 3, 0, 2 * Math.PI); ctx.fill();
      ctx.font = '11px ui-sans-serif, system-ui';
      ctx.fillText(`cluster ${k}`, px + 7, py - 6);
    });
  }

  if (query) {
    const [px, py] = toPx(query[0], query[1]);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(px - 12, py); ctx.lineTo(px + 12, py);
    ctx.moveTo(px, py - 12); ctx.lineTo(px, py + 12); ctx.stroke();
  }
}

function planeFromEvent(canvas, e) {
  const r = canvas.getBoundingClientRect();
  const x = -EXTENT + 2 * EXTENT * (e.clientX - r.left) / r.width;
  const y = EXTENT - 2 * EXTENT * (e.clientY - r.top) / r.height;
  return [Math.max(-EXTENT, Math.min(EXTENT, x)), Math.max(-EXTENT, Math.min(EXTENT, y))];
}

// ============================================================== workflows ===

/** Recompute the routing maps for all three arms at the current channel. */
async function refreshMaps(quiet) {
  const res = C.mapRes;
  const X = CamoeTask.grid(res, EXTENT);
  if (!quiet) progress(0.1, 'evaluating the gate across the plane…');
  for (let i = 0; i < ARMS.length; i++) {
    const arm = ARMS[i];
    if (!quiet) progress(0.1 + 0.3 * i, `${ARM_LABEL[arm]}: ${res * res} points…`);
    const r = await runArm(arm, X, C.channel);
    const m = new Uint8Array(res * res);
    for (let p = 0; p < res * res; p++) m[p] = argmaxRow(r.soft, p * N_ROUTES, N_ROUTES);
    C.maps[arm] = m;
  }
  ARMS.forEach(arm => {
    drawPlane($(`#plane-${arm}`), C.maps[arm], {query: C.query});
  });
  drawPlane($('#plane-main'), C.maps[$('#main-arm').value], {query: C.query});
  renderMapLegend();
  if (!quiet) progress(null);
}

function renderMapLegend() {
  const share = {};
  for (const arm of ARMS) {
    const m = C.maps[arm];
    if (!m) continue;
    let local = 0;
    for (const v of m) if (v === LOCAL_IDX) local++;
    share[arm] = local / m.length;
  }
  const legend = ROUTE_COLOURS.map((c, i) =>
    `<span><i style="background:${c}"></i>${routeName(i)}</span>`).join('') +
    `<span class="dim">· plane sampled at ${C.mapRes}×${C.mapRes} = ${C.mapRes ** 2} points per model</span>`;
  $('#map-legend').innerHTML = legend;
  $('#map-legend-2').innerHTML = legend;
  $('#local-share').innerHTML = ARMS.map(a =>
    `<div class="cmp-row"><span class="cmp-name">${ARM_LABEL[a]}</span>` +
    `<span class="cmp-track"><span class="cmp-fill" style="width:${(100 * (share[a] || 0)).toFixed(1)}%;` +
    `background:${ROUTE_COLOURS[LOCAL_IDX]}"></span></span>` +
    `<span class="cmp-val">${(100 * (share[a] || 0)).toFixed(1)}%</span></div>`).join('');
}

/** Run the single query point through all three models. */
async function runQuery() {
  const btn = $('#btn-query');
  btn.disabled = true;
  try {
    const X = new Float32Array(C.query);
    const truth = CamoeTask.trueLabel(C.query[0], C.query[1]);
    const sig = CamoeTask.sigmaFromCentre(C.query[0], C.query[1]);
    const out = {};
    for (const arm of ARMS) {
      const r = await runArm(arm, X, C.channel);
      const route = argmaxRow(r.soft, 0, N_ROUTES);
      const pred = argmaxRow(r.logits, 0, 8);
      out[arm] = {route, pred, comm: r.comm[0], ms: r.ms,
                  soft: Array.from(r.soft.slice(0, N_ROUTES))};
      C.lastPoint[arm] = out[arm];
    }
    renderQuery(out, truth, sig);
    drawPlane($('#plane-main'), C.maps[$('#main-arm').value], {query: C.query});
    ARMS.forEach(a => drawPlane($(`#plane-${a}`), C.maps[a], {query: C.query}));
    const agree = ARMS.filter(a => out[a].pred === truth.label).length;
    toast(`Routed through 3 gates · ${agree}/3 got class ${truth.label} right · ` +
          `channel-aware went to ${routeName(out.channel.route)}`, agree ? 'ok' : '');
  } catch (e) {
    toast('Query failed: ' + e.message, 'bad');
    $('#query-error').textContent = 'The query did not complete: ' + e.message;
    $('#query-error').style.display = 'block';
  } finally {
    btn.disabled = false;
  }
}

function renderQuery(out, truth, sig) {
  $('#query-error').style.display = 'none';
  $('#query-pos').textContent =
    `point (${C.query[0].toFixed(2)}, ${C.query[1].toFixed(2)}) · channel quality ` +
    `${C.channel.toFixed(2)} · true class ${truth.label} (cluster ${truth.cluster}, ` +
    `sub-class ${truth.sub}) · ${sig.toFixed(1)}σ from the cluster centre`;

  $('#oos-warning').style.display = sig > 3 ? 'block' : 'none';
  if (sig > 3) {
    $('#oos-warning').textContent =
      `This point is ${sig.toFixed(1)} standard deviations from the nearest cluster centre. ` +
      `The models were trained on points drawn at about 1σ, so essentially no training data ` +
      `exists here. The routes and predictions below are extrapolation, not performance.`;
  }

  $('#arm-cards').innerHTML = ARMS.map(a => {
    const o = out[a];
    const correct = o.pred === truth.label;
    const mx = Math.max(...o.soft);
    return `<div class="arm-card">
      <div class="arm-head">
        <span class="arm-name">${ARM_LABEL[a]}</span>
        <span class="arm-sub">${ARM_SUB[a]}</span>
      </div>
      <div class="arm-route" style="border-left-color:${ROUTE_COLOURS[o.route]}">
        routed to <strong>${routeName(o.route)}</strong>
        ${o.route === LOCAL_IDX ? '<span class="pill stored" style="margin-left:6px">no transmission</span>'
                                : '<span class="pill live" style="margin-left:6px">remote</span>'}
      </div>
      <div class="gate-bars">
        ${o.soft.map((p, i) => `<div class="gate-col" title="${routeName(i)}: ${(100*p).toFixed(2)}%">
            <div class="gate-fill" style="height:${(100 * p / (mx || 1)).toFixed(1)}%;
                 background:${ROUTE_COLOURS[i]}"></div>
            <span class="gate-lab">${i === LOCAL_IDX ? 'L' : i}</span>
          </div>`).join('')}
      </div>
      <div class="gate-note">gate probability per route · highest ${(100 * mx).toFixed(1)}%</div>
      <table class="arm-table">
        <tr><th>predicted class</th><td>${o.pred}</td></tr>
        <tr><th>true class</th><td>${truth.label}</td></tr>
        <tr><th>correct</th><td class="${correct ? 'ok' : 'no'}">${correct ? 'yes' : 'no'}</td></tr>
        <tr><th>communication cost</th><td>${o.comm.toFixed(4)}</td></tr>
      </table>
    </div>`;
  }).join('');

  const costs = ARMS.map(a => out[a].comm);
  $('#cost-note').textContent =
    `Cost is (1 − channel quality) × 1.0 when the gate picks a remote expert, and exactly 0 ` +
    `when it picks the local fallback. At channel quality ${C.channel.toFixed(2)} a remote ` +
    `route costs ${(1 - C.channel).toFixed(2)}. Here: ` +
    ARMS.map((a, i) => `${ARM_LABEL[a]} ${costs[i].toFixed(3)}`).join(', ') + '.';
}

/** Batch experiment: sample from the training distribution and score all arms. */
async function runBatch() {
  const btn = $('#btn-batch');
  btn.disabled = true;
  try {
    const n = +$('#batch-n').value, seed = +$('#batch-seed').value;
    const ch = C.channel;
    progress(0.05, `sampling ${n} points…`);
    await new Promise(r => setTimeout(r, 0));
    const s = CamoeTask.sample(n, seed);
    const res = {};
    for (let i = 0; i < ARMS.length; i++) {
      const arm = ARMS[i];
      progress(0.1 + 0.28 * i, `${ARM_LABEL[arm]}: ${n} points…`);
      await new Promise(r => setTimeout(r, 0));
      const r = await runArm(arm, s.X, ch, seed);
      const hit = new Uint8Array(n);
      let localCount = 0;
      for (let p = 0; p < n; p++) {
        hit[p] = argmaxRow(r.logits, p * 8, 8) === s.y[p] ? 1 : 0;
        if (argmaxRow(r.soft, p * N_ROUTES, N_ROUTES) === LOCAL_IDX) localCount++;
      }
      let acc = 0, cost = 0;
      for (let p = 0; p < n; p++) { acc += hit[p]; cost += r.comm[p]; }
      res[arm] = {acc: acc / n, cost: cost / n, localShare: localCount / n,
                  hit, ms: r.ms};
    }
    progress(0.95, 'bootstrapping…');
    renderBatch(res, n, seed, ch);
    progress(null);
    toast(`Scored ${n} points per model at channel ${ch.toFixed(2)}`, 'ok');
  } catch (e) {
    progress(null);
    toast('Batch failed: ' + e.message, 'bad');
  } finally {
    btn.disabled = false;
  }
}

function bootstrapCI(hit, resamples, seed) {
  const n = hit.length, u = CamoeTask.rng32(seed);
  const means = new Float64Array(resamples);
  for (let b = 0; b < resamples; b++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += hit[(u() * n) | 0];
    means[b] = s / n;
  }
  means.sort();
  return [means[Math.floor(0.025 * resamples)], means[Math.floor(0.975 * resamples)]];
}

function renderBatch(res, n, seed, ch) {
  const B = 400;
  const ci = {};
  ARMS.forEach((a, i) => { ci[a] = bootstrapCI(res[a].hit, B, seed + 97 * i); });

  // paired contrast: channel - decoy, the project's pre-registered comparison
  const d = new Float64Array(n);
  for (let i = 0; i < n; i++) d[i] = res.channel.hit[i] - res.decoy.hit[i];
  const u = CamoeTask.rng32(seed + 555);
  const bs = new Float64Array(B);
  for (let b = 0; b < B; b++) {
    let s = 0; for (let i = 0; i < n; i++) s += d[(u() * n) | 0];
    bs[b] = s / n;
  }
  bs.sort();
  const lo = bs[Math.floor(0.025 * B)] * 100, hi = bs[Math.floor(0.975 * B)] * 100;
  const pt = (res.channel.acc - res.decoy.acc) * 100;

  $('#batch-table').innerHTML =
    '<tr><th>Model</th><th>Accuracy</th><th>95% CI</th><th>Mean comm. cost</th>' +
    '<th>Routed local</th></tr>' +
    ARMS.map(a => `<tr><td>${ARM_LABEL[a]}</td>` +
      `<td>${(100 * res[a].acc).toFixed(2)}%</td>` +
      `<td>[${(100 * ci[a][0]).toFixed(2)}, ${(100 * ci[a][1]).toFixed(2)}]</td>` +
      `<td>${res[a].cost.toFixed(4)}</td>` +
      `<td>${(100 * res[a].localShare).toFixed(1)}%</td></tr>`).join('');

  const excl = lo > 0 || hi < 0;
  $('#batch-contrast').className = 'check';
  $('#batch-contrast').innerHTML =
    `<strong>channel − decoy on this sample: ${pt >= 0 ? '+' : ''}${pt.toFixed(2)} points</strong>, ` +
    `95% CI [${lo >= 0 ? '+' : ''}${lo.toFixed(2)}, ${hi >= 0 ? '+' : ''}${hi.toFixed(2)}] ` +
    `<span class="${excl ? 'tag-res' : 'tag-unres'}">${excl ? 'excludes zero' : 'includes zero'}</span>. ` +
    `<br><span class="dim">This is one draw of ${n} points at a single channel quality ` +
    `(${ch.toFixed(2)}), from single-seed checkpoints. It is not the project's result — ` +
    `that one is pre-registered over 60 training seeds and appears on the Stored tab. ` +
    `Reading this interval as the project's finding would be reading a sample of one.</span>`;

  $('#batch-caption').textContent =
    `${n} points drawn from the training distribution (seed ${seed}), scored at channel ` +
    `quality ${ch.toFixed(2)}. Bootstrap: ${B} resamples.`;
}

/** Sweep channel quality and plot accuracy and cost for all three arms. */
async function runSweep() {
  const btn = $('#btn-sweep');
  btn.disabled = true;
  try {
    const n = +$('#sweep-n').value, seed = +$('#sweep-seed').value;
    const steps = 11;
    const s = CamoeTask.sample(n, seed);
    const out = {};
    ARMS.forEach(a => { out[a] = {ch: [], acc: [], cost: [], local: []}; });
    for (let t = 0; t < steps; t++) {
      const ch = t / (steps - 1);
      progress(t / steps, `channel quality ${ch.toFixed(2)}…`);
      await new Promise(r => setTimeout(r, 0));
      for (const arm of ARMS) {
        const r = await runArm(arm, s.X, ch, seed);
        let acc = 0, cost = 0, loc = 0;
        for (let p = 0; p < n; p++) {
          if (argmaxRow(r.logits, p * 8, 8) === s.y[p]) acc++;
          cost += r.comm[p];
          if (argmaxRow(r.soft, p * N_ROUTES, N_ROUTES) === LOCAL_IDX) loc++;
        }
        out[arm].ch.push(ch); out[arm].acc.push(acc / n);
        out[arm].cost.push(cost / n); out[arm].local.push(loc / n);
      }
    }
    C.sweep = {out, n, seed};
    drawSweep(out, n, seed);
    progress(null);
    toast(`Swept 11 channel values × ${n} points × 3 models`, 'ok');
  } catch (e) {
    progress(null);
    toast('Sweep failed: ' + e.message, 'bad');
  } finally {
    btn.disabled = false;
  }
}

function lineChart(canvas, series, opts) {
  const {yLabel, yMin = null, yMax = null, pct = false} = opts || {};
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 56, padR = 14, padT = 14, padB = 40;
  ctx.clearRect(0, 0, W, H);
  const all = series.flatMap(s => s.y);
  let lo = yMin === null ? Math.min(...all) : yMin;
  let hi = yMax === null ? Math.max(...all) : yMax;
  if (hi - lo < 1e-9) { hi = lo + 1; }
  const pad = 0.08 * (hi - lo); lo -= pad; hi += pad;
  const px = x => padL + x * (W - padL - padR);
  const py = v => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);

  ctx.strokeStyle = 'rgba(230,237,243,.14)'; ctx.lineWidth = 1;
  ctx.fillStyle = '#8b949e'; ctx.font = '11px ui-sans-serif, system-ui';
  for (let i = 0; i <= 4; i++) {
    const v = lo + i * (hi - lo) / 4, y = py(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(pct ? (100 * v).toFixed(0) + '%' : v.toFixed(2), padL - 7, y + 4);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 5; i++) {
    const x = px(i / 5);
    ctx.fillText((i / 5).toFixed(1), x, H - padB + 16);
  }
  ctx.fillText('channel quality  (1 = good link)', (padL + W - padR) / 2, H - 8);
  ctx.save(); ctx.translate(14, (padT + H - padB) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0); ctx.restore();

  series.forEach(s => {
    ctx.strokeStyle = s.colour; ctx.lineWidth = 2;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    s.x.forEach((xv, i) => { const X = px(xv), Y = py(s.y[i]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
    ctx.stroke(); ctx.setLineDash([]);
    s.x.forEach((xv, i) => {
      ctx.fillStyle = s.colour;
      ctx.beginPath(); ctx.arc(px(xv), py(s.y[i]), 2.5, 0, 2 * Math.PI); ctx.fill();
    });
  });
}

function drawSweep(out, n, seed) {
  const col = {channel: '#58a6ff', blind: '#3fb950', decoy: '#f0883e'};
  lineChart($('#chart-acc'), ARMS.map(a => ({x: out[a].ch, y: out[a].acc, colour: col[a]})),
            {yLabel: 'accuracy', pct: true});
  lineChart($('#chart-cost'), ARMS.map(a => ({x: out[a].ch, y: out[a].cost, colour: col[a]})),
            {yLabel: 'mean communication cost', yMin: 0});
  lineChart($('#chart-local'), ARMS.map(a => ({x: out[a].ch, y: out[a].local, colour: col[a]})),
            {yLabel: 'share routed to local', pct: true, yMin: 0, yMax: 1});
  $('#sweep-legend').innerHTML = ARMS.map(a =>
    `<span><i style="background:${col[a]}"></i>${ARM_LABEL[a]}</span>`).join('');
  $('#sweep-caption').textContent =
    `${n} points (seed ${seed}) scored at each of 11 channel-quality values, for each of the ` +
    `three models — ${(33 * n).toLocaleString()} forward passes in total, run in this browser.`;

  const c0 = out.channel.local[0], c1 = out.channel.local[10];
  const b0 = out.blind.local[0], b1 = out.blind.local[10];
  $('#sweep-read').innerHTML =
    `<strong>What the third chart shows.</strong> As the link degrades (right to left), the ` +
    `channel-aware gate moves work to the local fallback: ${(100 * c1).toFixed(1)}% local on a ` +
    `perfect link, ${(100 * c0).toFixed(1)}% on a dead one. The blind gate cannot — it never ` +
    `sees the channel — so its share is flat at ${(100 * b0).toFixed(1)}% / ${(100 * b1).toFixed(1)}%. ` +
    `That difference is the mechanism the project claims, and the cost chart is its consequence.`;
}

// --------------------------------------------------------------- stored ---
function renderStored() {
  const m = C.manifest;
  if (!m) return;
  $('#stored-table').innerHTML =
    '<tr><th>Model</th><th>Recorded accuracy</th><th>Recorded comm. cost</th>' +
    '<th>Weights SHA-256/16</th></tr>' +
    m.models.map(md => {
      const ev = md.recorded_eval || {};
      const acc = ev.accuracy ? ev.accuracy.reduce((a, b) => a + b, 0) / ev.accuracy.length : null;
      const cost = ev.comm_cost ? ev.comm_cost.reduce((a, b) => a + b, 0) / ev.comm_cost.length : null;
      const arm = md.onnx_file.includes('channel') ? 'channel'
                : md.onnx_file.includes('blind') ? 'blind' : 'decoy';
      return `<tr><td>${ARM_LABEL[arm]}</td>` +
        `<td>${acc !== null ? (100 * acc).toFixed(2) + '%' : '—'}</td>` +
        `<td>${cost !== null ? cost.toFixed(4) : '—'}</td>` +
        `<td class="mono">${md.source_weights_sha256_16 || '—'}</td></tr>`;
    }).join('');
}

// ----------------------------------------------------------------- boot ---
function bindUI() {
  $$('.tab').forEach(t => t.addEventListener('click', () => {
    $$('.tab').forEach(x => x.classList.remove('on'));
    $$('.panel-tab').forEach(x => x.classList.remove('on'));
    t.classList.add('on');
    $('#' + t.dataset.panel).classList.add('on');
  }));

  const main = $('#plane-main');
  let dragging = false;
  const place = async e => {
    C.query = planeFromEvent(main, e);
    drawPlane(main, C.maps[$('#main-arm').value], {query: C.query});
    await runQuery();
  };
  main.addEventListener('mousedown', e => { dragging = true; place(e); });
  main.addEventListener('mousemove', e => {
    if (!dragging) return;
    C.query = planeFromEvent(main, e);
    drawPlane(main, C.maps[$('#main-arm').value], {query: C.query});
  });
  window.addEventListener('mouseup', async e => {
    if (!dragging) return; dragging = false; await runQuery();
  });
  main.addEventListener('click', place);

  $('#channel').addEventListener('input', e => {
    C.channel = +e.target.value;
    $('#channel-v').textContent = C.channel.toFixed(2);
  });
  $('#channel').addEventListener('change', async () => {
    await refreshMaps();
    await runQuery();
  });

  $('#main-arm').addEventListener('change', () => {
    drawPlane($('#plane-main'), C.maps[$('#main-arm').value], {query: C.query});
  });

  [['batch-n', 'batch-n-v', v => v], ['batch-seed', 'batch-seed-v', v => v],
   ['sweep-n', 'sweep-n-v', v => v], ['sweep-seed', 'sweep-seed-v', v => v]]
    .forEach(([id, out, fmt]) => {
      const el = $('#' + id);
      if (el) el.addEventListener('input', e => { $('#' + out).textContent = fmt(e.target.value); });
    });

  $('#btn-query').addEventListener('click', runQuery);
  $('#btn-batch').addEventListener('click', runBatch);
  $('#btn-sweep').addEventListener('click', runSweep);
  $('#btn-random-point').addEventListener('click', async () => {
    const s = CamoeTask.sample(1, Math.floor(Math.random() * 1e6));
    C.query = [s.X[0], s.X[1]];
    await runQuery();
  });
  $('#btn-reset-point').addEventListener('click', async () => {
    C.query = [CamoeTask.CENTRES[0][0] + 0.4, CamoeTask.CENTRES[0][1] + 0.4];
    $('#channel').value = 0.5; C.channel = 0.5; $('#channel-v').textContent = '0.50';
    await refreshMaps();
    await runQuery();
    toast('Reset to a typical point in cluster 0, channel quality 0.50');
  });
}

async function boot() {
  try {
    setStatus('checking the runtime…');
    await OrtBoot.boot({
      extraAssets: ['onnx_manifest.json', 'camoe_channel_seed0.onnx',
                    'camoe_blind_seed0.onnx', 'camoe_decoy_seed0.onnx'],
      onProgress: m => setStatus(m),
    });
    C.manifest = await fetch('onnx_manifest.json', {cache: 'no-store'}).then(r => r.json());

    setStatus('loading 3 models…');
    const files = {channel: 'camoe_channel_seed0.onnx', blind: 'camoe_blind_seed0.onnx',
                   decoy: 'camoe_decoy_seed0.onnx'};
    for (const a of ARMS) {
      C.sessions[a] = await ort.InferenceSession.create(files[a]);
      setStatus(`loading models… ${ARMS.indexOf(a) + 1}/3`);
    }

    bindUI();
    renderStored();
    setStatus('ready — 3 models in this browser, onnxruntime-web 1.20.1 (vendored). ' +
              'Click anywhere on the plane.', 'ok');
    await refreshMaps();
    await runQuery();
  } catch (e) {
    console.error(e);
    setStatus('could not start: ' + e.message, 'err');
    $$('button').forEach(b => b.disabled = true);
  }
}

boot();
