/* Training Monitor v3 — Unified TensorBoard + Plain-English Live Monitor.
 * Zero external dependencies, adaptive side-pane / full-screen grid, theme-synced via /preload.js.
 */
(() => {
  const POLL_LIVE_MS = 5000;
  const POLL_IDLE_MS = 15000;
  const COLORS = ['var(--c-0)', 'var(--c-1)', 'var(--c-2)', 'var(--c-3)', 'var(--c-4)', 'var(--c-5)'];
  const CAT_LABELS = { all: 'All', live: 'Live', galcon: 'Galcon', exoplanet: 'Exoplanet', gtoc: 'GTOC', orbit: 'Orbit', other: 'Other' };
  const GROUP_LABELS = {
    all: 'All',
    eval: 'Results (eval/)',
    league: 'Matchups (league/)',
    train: 'Training (train/)',
    perf: 'Speed (perf/)',
    diag: 'Diagnostics (diag/)',
    metrics: 'Metrics',
  };
  const GROUP_ORDER = ['all', 'eval', 'league', 'train', 'perf', 'diag', 'metrics'];
  const $ = (id) => document.getElementById(id);

  const state = {
    paused: false,
    filter: 'all',
    selectedRun: '',
    compareRun: '',
    userPinnedRun: false,
    tbGroup: 'all',
    tbSmooth: 0.60,
    tbXAxis: 'auto',
    tbLogX: false,
    tbShowBench: true,
    tbShowAllHints: false,
    tbFilterText: '',
    openHelpCards: new Set(),
    expandedCards: new Set(),
    hiddenSeries: new Set(),
    workspaces: [],
    lastData: null,
    timer: null,
    pollMs: POLL_LIVE_MS,
  };

  const SUN_SVG = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1"/></svg>';
  const MOON_SVG = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.2 9.8A5.4 5.4 0 0 1 6.2 2.8a5.5 5.5 0 1 0 7 7z"/></svg>';

  function getSavedTheme() {
    try {
      const t = localStorage.getItem('tm-theme');
      return t === 'dark' || t === 'light' ? t : null;
    } catch {
      return null;
    }
  }

  function applyTheme(theme, manual = false) {
    if (manual) document.documentElement.dataset.themeManual = '1';
    else delete document.documentElement.dataset.themeManual;
    if (document.documentElement.dataset.theme !== theme) document.documentElement.dataset.theme = theme;
    const btn = $('btn-theme');
    if (btn) {
      btn.innerHTML = theme === 'dark' ? SUN_SVG : MOON_SVG;
      btn.title = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    }
  }

  function syncScheme() {
    const saved = getSavedTheme();
    if (saved) {
      applyTheme(saved, true);
      return;
    }
    const hostBg = getComputedStyle(document.documentElement).getPropertyValue('--background').trim();
    if (!hostBg) {
      applyTheme('dark', false);
      return;
    }
    const probe = document.createElement('span');
    probe.style.cssText = 'position:absolute;visibility:hidden;color:var(--background)';
    document.documentElement.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    const nums = (c.match(/[\d.]+/g) || []).map(Number);
    if (nums.length < 3) {
      applyTheme('dark', false);
      return;
    }
    const scale = c.startsWith('color(') ? 1 : 255;
    const [r, g, b] = nums.slice(0, 3).map((v) => v / scale);
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    applyTheme(lum < 0.5 ? 'dark' : 'light', false);
  }
  syncScheme();
  new MutationObserver(syncScheme).observe(document.documentElement, { attributes: true, attributeFilter: ['style'] });
  window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener?.('change', syncScheme);
  window.addEventListener('message', (ev) => {
    const d = ev?.data;
    if (!d || typeof d !== 'object') return;
    const tokens = d.tokens || d.styles || (typeof d['--background'] === 'string' ? d : null);
    if (tokens && typeof tokens === 'object') {
      for (const [k, v] of Object.entries(tokens)) {
        if (k.startsWith('--') && typeof v === 'string') document.documentElement.style.setProperty(k, v);
      }
      syncScheme();
    } else if (!getSavedTheme() && (d.theme === 'dark' || d.theme === 'light')) {
      applyTheme(d.theme, false);
    }
  });

  const esc = (s) =>
    String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function fmtDur(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '—';
    const s = Math.round(sec);
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
    return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')}m`;
  }

  function fmtNum(v, unit = '') {
    if (!Number.isFinite(v)) return '—';
    if (unit === '%') return `${v.toFixed(1)}%`;
    if (unit === 's') return `${v.toFixed(1)}s`;
    if (Math.abs(v) >= 10000) return `${(v / 1000).toFixed(1)}k`;
    if (Math.abs(v) >= 1000) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    if (Math.abs(v) >= 0.1) return v.toFixed(3);
    return v.toFixed(4);
  }

  function fmtX(val, xLabel) {
    if (!Number.isFinite(val)) return '—';
    if (xLabel === 'v') return `v${Math.round(val)}`;
    if (xLabel === 'b' || xLabel === 'block') return `b${Math.round(val)}`;
    if (xLabel === 'rel_h') return `${val.toFixed(1)}h`;
    if (xLabel === 'games' || Math.abs(val) >= 10000) {
      if (Math.abs(val) >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
      if (Math.abs(val) >= 1000) return `${(val / 1000).toFixed(val >= 10000 ? 0 : 1)}k`;
      return String(Math.round(val));
    }
    return String(Math.round(val));
  }

  function fmtXTitle(val, xLabel) {
    if (xLabel === 'v') return `Wave v${Math.round(val)}`;
    if (xLabel === 'b' || xLabel === 'block') return `Block b${Math.round(val)}`;
    if (xLabel === 'rel_h') return `${val.toFixed(2)} hours`;
    if (xLabel === 'games') return `${Math.round(val).toLocaleString()} games`;
    if (xLabel === 'iter') return `Iteration ${Math.round(val).toLocaleString()}`;
    return `${xLabel} ${Math.round(val).toLocaleString()}`;
  }

  /* TensorBoard-style bias-corrected exponential moving average */
  function computeEma(points, weight) {
    if (!weight || weight <= 0 || points.length <= 2) return points.map((p) => p.y);
    const out = [];
    let last = 0;
    let numAcc = 0;
    for (let i = 0; i < points.length; i++) {
      const v = points[i].y;
      last = last * weight + (1 - weight) * v;
      numAcc += 1;
      const debias = 1 - Math.pow(weight, numAcc);
      out.push(last / Math.max(1e-6, debias));
    }
    return out;
  }

  function resolvePointX(pt, mode, fallbackLabel) {
    if (mode === 'games' && Number.isFinite(pt.games) && pt.games > 0) return pt.games;
    if (mode === 'rel_h' && Number.isFinite(pt.rel_h)) return pt.rel_h;
    if (mode === 'seq') {
      if (Number.isFinite(pt.block)) return pt.block;
      if (Number.isFinite(pt.iter)) return pt.iter;
    }
    return pt.x;
  }

  function resolveXLabel(chartSpec, mode) {
    const pts = chartSpec?.series?.flatMap((s) => s.points || []) || [];
    if (mode === 'games' && pts.some((p) => Number.isFinite(p.games) && p.games > 0)) return 'games';
    if (mode === 'rel_h' && pts.some((p) => Number.isFinite(p.rel_h))) return 'rel_h';
    if (mode === 'seq') {
      if (pts.some((p) => Number.isFinite(p.block))) return 'block';
      if (pts.some((p) => Number.isFinite(p.iter))) return 'iter';
    }
    return chartSpec?.x_label || 'step';
  }

  function resolveMarkerX(m, xLabel) {
    if (xLabel === 'games' && Number.isFinite(m.games) && m.games > 0) return m.games;
    if (xLabel === 'rel_h' && Number.isFinite(m.rel_h)) return m.rel_h;
    if ((xLabel === 'b' || xLabel === 'block') && Number.isFinite(m.block)) return m.block;
    if (xLabel === 'iter' && Number.isFinite(m.iter)) return m.iter;
    return null;
  }

  /* Guarantee forward-monotonic X progression when a run reverts to an earlier checkpoint step */
  function unwrapNonMonotonic(pts) {
    if (pts.length <= 1) return pts;
    let needsUnwrap = false;
    for (let i = 1; i < pts.length; i++) {
      if (pts[i].px < pts[i - 1].px) {
        needsUnwrap = true;
        break;
      }
    }
    if (!needsUnwrap) return pts;
    const out = [];
    let prevRaw = pts[0].px;
    let prevEff = pts[0].px;
    let offset = 0;
    let lastPosDelta = 0;
    out.push({ ...pts[0] });
    for (let i = 1; i < pts.length; i++) {
      const p = pts[i];
      const raw = p.px;
      let eff;
      if (raw < prevRaw) {
        const gap = lastPosDelta > 0 ? lastPosDelta : 1;
        offset = prevEff + gap - raw;
        eff = raw + offset;
      } else {
        const delta = raw - prevRaw;
        if (delta > 0) lastPosDelta = delta;
        eff = raw + offset;
      }
      const next = { ...p, px: eff };
      if (eff !== raw && !Number.isFinite(next.raw_games)) next.rawPx = raw;
      out.push(next);
      prevRaw = raw;
      prevEff = eff;
    }
    return out;
  }

  function inferGroup(spec, isPrimary) {
    if (spec?.group) return spec.group;
    const id = String(spec?.id || '').toLowerCase();
    const tag = String(spec?.tag || '').toLowerCase();
    if (tag.includes('/')) return tag.split('/')[0];
    if (isPrimary || id.includes('eval') || id.includes('s16') || id.includes('elo')) return 'eval';
    if (id.includes('wr') || id.includes('pfsp') || id.includes('opp')) return 'league';
    if (id.includes('kl') || id.includes('val') || id.includes('loss') || id.includes('ent')) return 'train';
    if (id.includes('speed') || id.includes('time') || id.includes('perf')) return 'perf';
    if (id.includes('open') || id.includes('diag')) return 'diag';
    return 'metrics';
  }

  function collectCards(run) {
    const out = [];
    const prim = run?.charts?.primary;
    if (prim) {
      out.push({
        ...prim,
        id: prim.id || 'primary',
        group: inferGroup(prim, true),
        tag: prim.tag || `eval/${prim.id || 'primary'}`,
        isPrimary: true,
      });
    }
    for (const s of run?.charts?.secondary || []) {
      out.push({
        ...s,
        group: inferGroup(s, false),
        tag: s.tag || `${inferGroup(s, false)}/${s.id}`,
        x_label: s.x_label || prim?.x_label || 'step',
        isPrimary: false,
      });
    }
    return out;
  }

  function findCompareSeries(compareRun, card) {
    if (!compareRun) return [];
    const compCards = collectCards(compareRun);
    const match = compCards.find((c) => (card.tag && c.tag === card.tag) || c.id === card.id);
    if (!match) return [];
    const shortName = (compareRun.title || 'Compare').replace(/^Galcon Gen 7 ·\s*/i, '').slice(0, 18);
    return (match.series || [])
      .filter((s) => Array.isArray(s.points) && s.points.length > 0)
      .slice(0, 2)
      .map((s) => ({
        ...s,
        key: `cmp:${s.key}`,
        label: `${s.label} (${shortName})`,
        isCompare: true,
        bold: false,
      }));
  }

  async function loadWorkspaces() {
    try {
      const fn = window.sidecar?.getWorkspaceUris;
      if (typeof fn !== 'function') return;
      const res = await Promise.resolve(fn.call(window.sidecar));
      if (Array.isArray(res)) state.workspaces = res.filter((x) => typeof x === 'string');
    } catch {
      // Standalone mode without window.sidecar
    }
  }

  async function apiGet(path) {
    const sep = path.includes('?') ? '&' : '?';
    const bustUrl = `${path}${sep}_t=${Date.now()}`;
    const f = window.sidecar?.fetch ? window.sidecar.fetch.bind(window.sidecar) : fetch;
    const res = await f(bustUrl, { method: 'GET', cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function filterRuns(runs) {
    if (state.filter === 'all') return runs;
    if (state.filter === 'live') return runs.filter((r) => r.status === 'live');
    return runs.filter((r) => (r.category || 'other') === state.filter);
  }

  function renderFilters(runs) {
    const row = $('filter-row');
    if (!runs.length) {
      row.classList.add('hidden');
      return;
    }
    const counts = { all: runs.length, live: runs.filter((r) => r.status === 'live').length };
    for (const r of runs) {
      const c = r.category || 'other';
      counts[c] = (counts[c] || 0) + 1;
    }
    const order = ['all', 'live', 'galcon', 'exoplanet', 'gtoc', 'orbit', 'other'];
    const shown = order.filter((k) => k === 'all' || (counts[k] || 0) > 0);
    if (shown.length <= 2 && counts.live === 0) {
      row.classList.add('hidden');
      return;
    }
    if (!shown.includes(state.filter)) state.filter = 'all';
    row.classList.remove('hidden');
    row.innerHTML = shown
      .map((k) => {
        const active = state.filter === k ? ' active' : '';
        const liveCls = k === 'live' && counts.live > 0 ? ' filter-live' : '';
        return `<button type="button" class="filter-pill${active}${liveCls}" data-filter="${k}">${esc(CAT_LABELS[k] || k)} <span class="filter-cnt">${counts[k]}</span></button>`;
      })
      .join('');
    row.querySelectorAll('.filter-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.filter = btn.dataset.filter;
        if (state.filter === 'live') state.userPinnedRun = false;
        const filtered = filterRuns(state.lastData?.runs || []);
        if (filtered.length && !filtered.some((r) => r.id === state.selectedRun)) {
          state.selectedRun = filtered[0].id;
          state.userPinnedRun = false;
          state.hiddenSeries.clear();
          refresh();
        } else {
          renderFilters(state.lastData?.runs || []);
          renderRunSelector(filtered, state.lastData?.active);
        }
      });
    });
  }

  function renderChart(containerEl, chartSpec, hiddenKeys, isTall = false) {
    const rawSeries = (chartSpec?.series || []).filter((s) => Array.isArray(s.points) && s.points.length > 0);
    if (!rawSeries.length) {
      containerEl.innerHTML = '<div class="chart-empty">Waiting for first data point…</div>';
      return;
    }

    const xLabel = resolveXLabel(chartSpec, state.tbXAxis);
    const colorMap = new Map(rawSeries.map((s, idx) => [s.key, COLORS[idx % COLORS.length]]));
    const visible = rawSeries.filter((s) => !hiddenKeys.has(s.key));
    if (!visible.length) {
      containerEl.innerHTML = '<div class="chart-empty">All series hidden — click a legend pill to show.</div>';
      return;
    }

    // Apply X-axis projection + TensorBoard EMA smoothing
    const smoothW = state.tbSmooth;
    const prepared = visible.map((s) => {
      const mapped = unwrapNonMonotonic(
        s.points
          .map((p) => ({ ...p, px: resolvePointX(p, state.tbXAxis, xLabel) }))
          .filter((p) => Number.isFinite(p.px) && Number.isFinite(p.y))
      );
      const useLogPts = state.tbLogX ? mapped.filter((p) => p.px > 0) : mapped;
      const pts = useLogPts.length ? useLogPts : mapped;
      // Apply smoothing smoothly (for short block curves <8 pts, reduce effective smoothing lightly unless slider high)
      const effW = pts.length <= 3 ? 0 : smoothW;
      const sm = computeEma(pts, effW);
      return {
        ...s,
        effW,
        pts: pts.map((p, idx) => ({ ...p, syVal: sm[idx] })),
      };
    });

    const allPts = prepared.flatMap((s) => s.pts);
    if (!allPts.length) {
      containerEl.innerHTML = '<div class="chart-empty">No positive X values for Log X scale.</div>';
      return;
    }

    const W = isTall ? 680 : 460;
    const H = isTall ? 260 : 196;
    const pad = { t: 14, r: 14, b: 28, l: 48 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const useLogX = state.tbLogX && allPts.every((p) => p.px > 0);
    const xProj = (x) => (useLogX ? Math.log10(Math.max(1e-6, x)) : x);

    const xs = allPts.map((p) => p.px);
    const ys = allPts.flatMap((p) => (smoothW > 0 ? [p.y, p.syVal] : [p.y]));
    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    if (minX === maxX) {
      minX = useLogX ? minX * 0.8 : minX - 1;
      maxX = useLogX ? maxX * 1.2 : maxX + 1;
    }
    const minXp = xProj(minX);
    const maxXp = xProj(maxX);

    const rawMinY = Math.min(...ys);
    const rawMaxY = Math.max(...ys);
    let minY = Number.isFinite(chartSpec.y_min) ? chartSpec.y_min : rawMinY;
    let maxY = Number.isFinite(chartSpec.y_max) ? chartSpec.y_max : rawMaxY;

    // Gather reference lines (always show non-optional; show optional benchmarks when toggle ON)
    const refLines = [];
    if (Array.isArray(chartSpec.ref_lines) && chartSpec.ref_lines.length) {
      for (const rl of chartSpec.ref_lines) {
        if (!Number.isFinite(rl.y)) continue;
        if (rl.optional && !state.tbShowBench) continue;
        // Include optional benchmark if within reasonable reach OR close to data so y-axis stays readable
        if (rl.optional && (rl.y > rawMaxY + 320 || rl.y < rawMinY - 320)) {
          // Still show nearest next target above maxY!
          const above = chartSpec.ref_lines.filter((r) => r.optional && Number.isFinite(r.y) && r.y >= rawMaxY).sort((a, b) => a.y - b.y);
          if (!above.length || above[0].y !== rl.y) continue;
        }
        refLines.push(rl);
      }
    } else if (Number.isFinite(chartSpec.ref_line)) {
      refLines.push({ y: chartSpec.ref_line, label: chartSpec.ref_label || '' });
    }

    for (const rl of refLines) {
      minY = Math.min(minY, rl.y);
      maxY = Math.max(maxY, rl.y);
    }

    if (minY === maxY) {
      const d = Math.max(Math.abs(minY) * 0.1, 1);
      minY -= d;
      maxY += d;
    } else if (!Number.isFinite(chartSpec.y_min) || !Number.isFinite(chartSpec.y_max)) {
      const span = maxY - minY;
      if (!Number.isFinite(chartSpec.y_min)) {
        const paddedMin = minY - span * 0.09;
        minY = rawMinY >= 0 && refLines.every((r) => r.y >= 0) ? Math.max(0, paddedMin) : paddedMin;
      }
      if (!Number.isFinite(chartSpec.y_max)) maxY += span * 0.10;
    }

    const sx = (x) => pad.l + ((xProj(x) - minXp) / Math.max(1e-9, maxXp - minXp)) * pw;
    const sy = (y) => pad.t + ph - ((y - minY) / Math.max(1e-9, maxY - minY)) * ph;
    const unit = chartSpec.unit ?? '';

    const parts = [`<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">`];

    // Gridlines + Y ticks
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const val = minY + ((maxY - minY) * i) / ticks;
      const py = sy(val).toFixed(1);
      parts.push(`<line x1="${pad.l}" y1="${py}" x2="${W - pad.r}" y2="${py}" stroke="var(--tm-border)" stroke-width="1"/>`);
      parts.push(`<text x="${pad.l - 6}" y="${Number(py) + 3}" text-anchor="end" fill="var(--tm-fg-muted)" font-size="9.5" font-family="var(--tm-mono)">${esc(fmtNum(val, unit))}</text>`);
    }

    // Session boundary vertical dividers (for stitched multi-session TensorBoard runs)
    if (Array.isArray(chartSpec.session_markers)) {
      for (const m of chartSpec.session_markers) {
        const mx = resolveMarkerX(m, xLabel);
        if (mx == null || mx <= minX || mx >= maxX) continue;
        if (useLogX && mx <= 0) continue;
        const px = sx(mx).toFixed(1);
        const mCol = m.reverted ? 'var(--tm-warning)' : 'var(--tm-fg-muted)';
        const mOp = m.reverted ? '0.62' : '0.28';
        parts.push(`<line x1="${px}" y1="${pad.t}" x2="${px}" y2="${H - pad.b}" stroke="${mCol}" stroke-opacity="${mOp}" stroke-width="1" stroke-dasharray="3 3"/>`);
        parts.push(`<text x="${Number(px) + 3}" y="${pad.t + 9}" fill="${mCol}" fill-opacity="${m.reverted ? '0.92' : '0.72'}" font-size="8" font-family="var(--tm-mono)">${esc(m.label || '')}</text>`);
      }
    }

    // X ticks
    const uniqueX = [...new Set(xs)].sort((a, b) => a - b);
    let xTicks = uniqueX;
    if (uniqueX.length > 6) {
      const step = (uniqueX.length - 1) / 4;
      xTicks = [...new Set([0, 1, 2, 3, 4].map((i) => uniqueX[Math.round(i * step)]))];
    }
    for (const xv of xTicks) {
      const px = sx(xv).toFixed(1);
      parts.push(`<text x="${px}" y="${H - 6}" text-anchor="middle" fill="var(--tm-fg-muted)" font-size="9.5" font-family="var(--tm-mono)">${esc(fmtX(xv, xLabel))}</text>`);
    }

    // Horizontal reference / benchmark lines
    for (const rl of refLines) {
      if (rl.y < minY || rl.y > maxY) continue;
      const ry = sy(rl.y).toFixed(1);
      const col = rl.color || (rl.optional ? 'var(--tm-warning)' : 'var(--tm-fg-muted)');
      parts.push(`<line x1="${pad.l}" y1="${ry}" x2="${W - pad.r}" y2="${ry}" stroke="${col}" stroke-opacity="${rl.optional ? 0.55 : 0.48}" stroke-width="1" stroke-dasharray="4 4"/>`);
      if (rl.label) {
        parts.push(`<text x="${W - pad.r - 3}" y="${Number(ry) - 3}" text-anchor="end" fill="${col}" fill-opacity="0.88" font-size="8.5" font-family="var(--tm-mono)">${esc(rl.label)}</text>`);
      }
    }

    // Subtle area fill under primary lead curve
    const lead = prepared.find((s) => s.bold && !s.isCompare) || prepared[0];
    if (lead && lead.pts.length >= 2) {
      const col = colorMap.get(lead.key) || COLORS[0];
      const baseY = sy(minY).toFixed(1);
      const areaD =
        lead.pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.px).toFixed(1)},${sy(p.syVal).toFixed(1)}`).join(' ') +
        ` L${sx(lead.pts[lead.pts.length - 1].px).toFixed(1)},${baseY} L${sx(lead.pts[0].px).toFixed(1)},${baseY} Z`;
      parts.push(`<path d="${areaD}" fill="${col}" fill-opacity="0.07"/>`);
    }

    // Series curves: TensorBoard style = faint raw trace behind crisp EMA-smoothed curve
    for (const s of prepared) {
      const col = colorMap.get(s.key) || COLORS[0];
      const dash = s.isCompare ? ' stroke-dasharray="5 3"' : '';
      if (s.effW > 0 && s.pts.length >= 2) {
        const dRaw = s.pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.px).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
        parts.push(`<path d="${dRaw}" fill="none" stroke="${col}" stroke-width="1.2" stroke-opacity="0.22"${dash}/>`);
      }
      const dSm = s.pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.px).toFixed(1)},${sy(p.syVal).toFixed(1)}`).join(' ');
      parts.push(`<path d="${dSm}" fill="none" stroke="${col}" stroke-width="${s.bold ? 2.2 : 1.6}" stroke-linejoin="round" stroke-linecap="round" stroke-opacity="${s.isCompare ? 0.78 : (s.bold ? 1 : 0.88)}"${dash}/>`);

      for (const p of s.pts) {
        const cx = sx(p.px).toFixed(1);
        const cy = sy(p.y).toFixed(1);
        if (p.best) {
          parts.push(`<circle cx="${cx}" cy="${cy}" r="5" fill="none" stroke="var(--tm-warning)" stroke-width="1.6"/>`);
          parts.push(`<circle cx="${cx}" cy="${cy}" r="3" fill="${col}"/>`);
        } else if (s.pts.length <= 28 && !s.isCompare) {
          parts.push(`<circle cx="${cx}" cy="${cy}" r="${s.bold ? 2.3 : 1.8}" fill="${col}" fill-opacity="${s.effW > 0 ? 0.65 : 0.95}"/>`);
        }
      }
    }

    parts.push(`<line class="hover-line hidden" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="var(--tm-fg-muted)" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="2 2"/>`);
    parts.push(`<rect class="hit-rect" x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent"/>`);
    parts.push('</svg>');
    containerEl.innerHTML = parts.join('');

    const svg = containerEl.querySelector('svg');
    const hit = svg.querySelector('.hit-rect');
    const hoverLine = svg.querySelector('.hover-line');
    const tooltip = $('tooltip');

    const hideTip = () => {
      hoverLine.classList.add('hidden');
      tooltip.classList.add('hidden');
    };

    hit.addEventListener('pointermove', (ev) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const frac = (svgX - pad.l) / Math.max(1, pw);
      const targetXp = minXp + frac * (maxXp - minXp);
      let nearestX = uniqueX[0];
      let bestDist = Infinity;
      for (const xv of uniqueX) {
        const dist = Math.abs(xProj(xv) - targetXp);
        if (dist < bestDist) {
          bestDist = dist;
          nearestX = xv;
        }
      }
      const lineX = sx(nearestX).toFixed(1);
      hoverLine.setAttribute('x1', lineX);
      hoverLine.setAttribute('x2', lineX);
      hoverLine.classList.remove('hidden');

      const rows = [];
      let hasBest = false;
      let rawCkptNote = '';
      for (const s of prepared) {
        // Find closest point in series within small window (handles compare overlays cleanly)
        let pt = s.pts.find((p) => p.px === nearestX);
        if (!pt && s.pts.length) {
          let bestD = Infinity;
          for (const cand of s.pts) {
            const d = Math.abs(xProj(cand.px) - xProj(nearestX));
            if (d < bestD) {
              bestD = d;
              pt = cand;
            }
          }
          if (bestD > (maxXp - minXp) * 0.08) pt = null;
        }
        if (!pt) continue;
        if (pt.best) hasBest = true;
        if (!rawCkptNote && xLabel === 'games' && Number.isFinite(pt.raw_games) && pt.raw_games !== pt.px) {
          rawCkptNote = ` (ckpt ${fmtX(pt.raw_games, 'games')})`;
        } else if (!rawCkptNote && Number.isFinite(pt.rawPx) && pt.rawPx !== pt.px) {
          rawCkptNote = ` (ckpt ${fmtX(pt.rawPx, xLabel)})`;
        }
        const valText =
          s.effW > 0
            ? `${fmtNum(pt.syVal, unit)} <span style="opacity:0.65;font-weight:400">(raw ${fmtNum(pt.y, unit)})</span>`
            : esc(fmtNum(pt.y, unit));
        rows.push(
          `<div class="tooltip-row"><span><span class="legend-swatch" style="display:inline-block;background:${colorMap.get(s.key)}"></span> ${esc(s.label)}</span><strong>${valText}${pt.best ? ' ★' : ''}</strong></div>`
        );
      }
      if (!rows.length) return hideTip();
      const xTitle = fmtXTitle(nearestX, xLabel) + rawCkptNote + (hasBest ? ' · BEST' : '');
      tooltip.innerHTML = `<div class="tooltip-title">${esc(xTitle)}</div>${rows.join('')}`;
      tooltip.classList.remove('hidden');

      const tx = Math.min(window.innerWidth - tooltip.offsetWidth - 10, Math.max(8, ev.clientX + 12));
      const ty = Math.min(window.innerHeight - tooltip.offsetHeight - 10, Math.max(8, ev.clientY - 12));
      tooltip.style.left = `${tx}px`;
      tooltip.style.top = `${ty}px`;
    });
    hit.addEventListener('pointerleave', hideTip);
  }

  function renderScalarGrid(run, compareRun) {
    const cards = collectCards(run);
    const bar = $('tb-bar');
    const grid = $('tb-grid');
    if (!cards.length) {
      bar.classList.add('hidden');
      grid.innerHTML = '';
      return;
    }
    bar.classList.remove('hidden');

    // Group counts & TensorBoard section tabs
    const gCounts = { all: cards.length };
    for (const c of cards) gCounts[c.group] = (gCounts[c.group] || 0) + 1;
    const availGroups = GROUP_ORDER.filter((g) => g === 'all' || (gCounts[g] || 0) > 0);
    for (const g of Object.keys(gCounts)) {
      if (!availGroups.includes(g)) availGroups.push(g);
    }
    if (!availGroups.includes(state.tbGroup)) state.tbGroup = 'all';

    $('tb-groups').innerHTML = availGroups
      .map((g) => {
        const lbl = GROUP_LABELS[g] || `${g}/`;
        return `<button type="button" class="subtab${state.tbGroup === g ? ' active' : ''}" data-group="${esc(g)}">${esc(lbl)} <span class="filter-cnt">${gCounts[g]}</span></button>`;
      })
      .join('');
    $('tb-groups').querySelectorAll('.subtab').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.tbGroup = btn.dataset.group;
        renderScalarGrid(state.lastData?.active, state.lastData?.compare);
      });
    });

    // Filter cards by namespace + text search
    const q = state.tbFilterText.trim().toLowerCase();
    const shown = cards.filter((c) => {
      if (state.tbGroup !== 'all' && c.group !== state.tbGroup) return false;
      if (!q) return true;
      const hay = `${c.title || ''} ${c.label || ''} ${c.tag || ''} ${c.help || ''} ${(c.series || []).map((s) => s.label).join(' ')}`.toLowerCase();
      return hay.includes(q);
    });

    if (!shown.length) {
      grid.innerHTML = '<div class="card chart-empty">No charts match the current filter.</div>';
      return;
    }

    grid.innerHTML = '';
    for (const card of shown) {
      const cmpSer = findCompareSeries(compareRun, card);
      const mergedCard = cmpSer.length ? { ...card, series: [...(card.series || []), ...cmpSer] } : card;
      const scopeKey = `c:${card.id}`;
      const isExpanded = state.expandedCards.has(card.id);
      const isWide = isExpanded || (card.isPrimary && state.tbGroup === 'all') || shown.length === 1;
      const showHelp = state.tbShowAllHints || state.openHelpCards.has(card.id);

      const el = document.createElement('section');
      el.className = `card chart-card${isWide ? ' card-wide' : ''}`;

      const dirPill =
        card.direction === 'higher'
          ? '<span class="dir-pill dir-higher" title="Higher values are better">↑ Higher better</span>'
          : card.direction === 'lower'
          ? '<span class="dir-pill dir-lower" title="Lower values are better">↓ Lower better</span>'
          : card.direction === 'target'
          ? '<span class="dir-pill" title="Best kept inside the healthy target band">◎ Target band</span>'
          : '';

      const helpHtml = card.help && showHelp ? `<div class="card-help">${esc(card.help)}</div>` : '';
      el.innerHTML =
        `<div class="chart-head">` +
          `<div class="card-title-wrap">` +
            `<div class="card-title-row"><h2 class="card-title">${esc(card.title || card.label || card.id)}</h2>${dirPill}</div>` +
            `<span class="tb-tag">${esc(card.tag || '')}</span>` +
          `</div>` +
          `<div class="card-tools">` +
            (card.help ? `<button type="button" class="mini-btn${showHelp ? ' active' : ''}" data-act="help" title="${esc(card.help)}">?</button>` : '') +
            `<button type="button" class="mini-btn${isExpanded ? ' active' : ''}" data-act="expand" title="${isExpanded ? 'Compact size' : 'Expand full width'}">${isExpanded ? '↙' : '⤢'}</button>` +
          `</div>` +
        `</div>` +
        helpHtml +
        `<div class="legend"></div>` +
        `<div class="chart-box"></div>`;

      grid.appendChild(el);

      const helpBtn = el.querySelector('[data-act="help"]');
      if (helpBtn) {
        helpBtn.addEventListener('click', () => {
          if (state.openHelpCards.has(card.id)) state.openHelpCards.delete(card.id);
          else state.openHelpCards.add(card.id);
          renderScalarGrid(state.lastData?.active, state.lastData?.compare);
        });
      }
      el.querySelector('[data-act="expand"]').addEventListener('click', () => {
        if (state.expandedCards.has(card.id)) state.expandedCards.delete(card.id);
        else state.expandedCards.add(card.id);
        renderScalarGrid(state.lastData?.active, state.lastData?.compare);
      });

      const legendEl = el.querySelector('.legend');
      const serList = (mergedCard.series || []).filter((s) => s.points?.length);
      legendEl.innerHTML = serList
        .map((s, idx) => {
          const col = COLORS[idx % COLORS.length];
          const keyId = `${scopeKey}:${s.key}`;
          const muted = state.hiddenSeries.has(keyId) ? ' muted' : '';
          return `<button type="button" class="legend-item${muted}" data-series-key="${esc(keyId)}"><span class="legend-swatch" style="background:${col}${s.isCompare ? ';border:1px dashed var(--tm-fg)' : ''}"></span>${esc(s.label)}</button>`;
        })
        .join('');
      legendEl.querySelectorAll('.legend-item').forEach((btn) => {
        btn.addEventListener('click', () => {
          const k = btn.dataset.seriesKey;
          if (state.hiddenSeries.has(k)) state.hiddenSeries.delete(k);
          else state.hiddenSeries.add(k);
          renderScalarGrid(state.lastData?.active, state.lastData?.compare);
        });
      });

      const hiddenSet = new Set(
        [...state.hiddenSeries].filter((k) => k.startsWith(`${scopeKey}:`)).map((k) => k.slice(scopeKey.length + 1))
      );
      renderChart(el.querySelector('.chart-box'), mergedCard, hiddenSet, isExpanded || (card.isPrimary && shown.length > 1));
    }
  }

  function renderActive(run, compareRun) {
    if (!run) {
      $('dashboard').classList.add('hidden');
      $('empty-state').classList.remove('hidden');
      $('status-badge').classList.add('hidden');
      $('gpu-badge').classList.add('hidden');
      $('pr-row').classList.add('hidden');
      return;
    }
    $('empty-state').classList.add('hidden');
    $('dashboard').classList.remove('hidden');

    const badge = $('status-badge');
    badge.className = `badge badge-${run.status === 'live' ? 'live' : run.status === 'done' ? 'done' : 'stale'}`;
    $('status-text').textContent = run.status === 'live' ? 'Live' : run.status === 'done' ? 'Done' : 'Stale';

    const gpuEl = $('gpu-badge');
    if (run.gpu) {
      const high = run.gpu === 'G4' || run.gpu === 'A100' || run.gpu === 'H100';
      gpuEl.className = `chip-gpu${high ? ' chip-gpu-high' : ''}`;
      gpuEl.textContent = run.gpu;
    } else {
      gpuEl.className = 'chip-gpu hidden';
    }

    const metaBits = [run.source, `updated ${fmtDur(run.age_s)} ago`];
    for (const [mk, mv] of Object.entries(run.meta || {})) metaBits.push(`${mk}=${mv}`);
    $('run-sub').innerHTML = metaBits.map((b) => `<span>${esc(b)}</span>`).join('');

    const prRow = $('pr-row');
    if (run.prs && run.prs.length) {
      prRow.classList.remove('hidden');
      const shown = run.prs.slice(-8);
      prRow.innerHTML =
        shown
          .map((u) => `<a class="pr-link" href="${esc(u)}" target="_blank" rel="noopener">PR #${esc(u.split('/').pop())}</a>`)
          .join('') + (run.prs.length > shown.length ? `<span class="health-pill tone-neutral">+${run.prs.length - shown.length} more</span>` : '');
    } else {
      prRow.classList.add('hidden');
    }

    const pct = run.total_steps ? Math.min(100, Math.max(0, (100 * run.step) / run.total_steps)) : 0;
    const stepText = run.total_steps
      ? `${run.step_label} ${run.step.toLocaleString()} / ${run.total_steps.toLocaleString()} (${pct.toFixed(0)}%)`
      : `${run.step_label} ${run.step.toLocaleString()}`;
    $('step-label').textContent = stepText;

    const pnote = $('phase-note');
    if (run.phase_note) {
      pnote.textContent = run.phase_note;
      pnote.classList.remove('hidden');
    } else {
      pnote.classList.add('hidden');
    }

    if (run.status === 'done') {
      $('eta-label').textContent = run.elapsed_s ? `Finished in ${fmtDur(run.elapsed_s)}` : 'Completed';
    } else if (Number.isFinite(run.eta_s)) {
      $('eta-label').textContent = `ETA ~${fmtDur(run.eta_s)}`;
    } else if (Number.isFinite(run.elapsed_s)) {
      $('eta-label').textContent = `Elapsed ${fmtDur(run.elapsed_s)}`;
    } else {
      $('eta-label').textContent = run.status === 'live' ? 'Running…' : 'Stopped';
    }

    const fill = $('progress-fill');
    fill.style.width = `${run.total_steps ? pct.toFixed(1) : (run.status === 'done' ? 100 : 8)}%`;
    fill.classList.toggle('done', run.status === 'done');

    const tRow = $('timing-row');
    const timingParts = [];
    if (Number.isFinite(run.elapsed_s)) timingParts.push(`<span>Elapsed ${esc(fmtDur(run.elapsed_s))}</span>`);
    if (Number.isFinite(run.sec_per_step)) timingParts.push(`<span>~${fmtDur(run.sec_per_step)} / ${esc(run.step_label)}</span>`);
    if (run.timing?.avg_roll_s && run.timing?.avg_upd_s) {
      const tot = run.timing.avg_roll_s + run.timing.avg_upd_s;
      const rp = Math.round((100 * run.timing.avg_roll_s) / tot);
      tRow.innerHTML =
        `<div>${timingParts.join(' · ')}</div>` +
        `<div class="split-bar" title="Average seconds per iteration split between game simulation (Rollout) and neural network training (GPU Update)"><span>Rollout ${run.timing.avg_roll_s.toFixed(1)}s</span><span class="split-track"><span class="split-roll" style="width:${rp}%"></span><span class="split-upd" style="width:${100 - rp}%"></span></span><span>Update ${run.timing.avg_upd_s.toFixed(1)}s</span></div>`;
      tRow.classList.remove('hidden');
    } else if (timingParts.length) {
      tRow.innerHTML = `<div>${timingParts.join(' · ')}</div>`;
      tRow.classList.remove('hidden');
    } else {
      tRow.classList.add('hidden');
    }

    const hRow = $('health-row');
    if (run.health && run.health.length) {
      hRow.classList.remove('hidden');
      hRow.innerHTML = run.health
        .map((h) => `<span class="health-pill tone-${esc(h.tone || 'neutral')}"${h.help ? ` title="${esc(h.help)}"` : ''}>${esc(h.label)}</span>`)
        .join('');
    } else {
      hRow.classList.add('hidden');
    }

    $('kpi-grid').innerHTML = (run.kpis || [])
      .map(
        (k) =>
          `<div class="kpi-card"${k.help ? ` title="${esc(k.help)}"` : ''}>` +
            `<div class="kpi-head"><div class="kpi-label">${esc(k.label)}</div></div>` +
            `<div class="kpi-value tone-${esc(k.tone || 'neutral')}">${esc(k.value)}</div>` +
            `<div class="kpi-sub">${esc(k.sub || '')}</div>` +
            (state.tbShowAllHints && k.help ? `<div class="kpi-help">${esc(k.help)}</div>` : '') +
          `</div>`
      )
      .join('');

    renderScalarGrid(run, compareRun);

    const tbl = run.table;
    if (tbl?.rows?.length) {
      $('table-drawer').classList.remove('hidden');
      $('table-count').textContent = `${tbl.rows.length} rows`;
      $('steps-table').innerHTML =
        `<thead><tr>${tbl.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>` +
        `<tbody>${tbl.rows.map((r) => `<tr>${r.map((cell) => `<td>${esc(cell)}</td>`).join('')}</tr>`).join('')}</tbody>`;
    } else {
      $('table-drawer').classList.add('hidden');
    }

    $('tail-path').textContent = run.source || '';
    $('log-tail').textContent = (run.tail || []).join('\n');
  }

  function renderRunSelector(runs, active) {
    const wrap = $('selector-wrap');
    if (!runs.length) {
      wrap.classList.add('hidden');
      return;
    }
    wrap.classList.remove('hidden');
    const sel = $('run-select');
    const activeId = (active && runs.some((r) => r.id === active.id)) ? active.id : runs[0].id;
    state.selectedRun = activeId;
    sel.innerHTML = runs
      .map((r) => {
        const tag = r.status === 'live' ? 'LIVE' : r.status === 'done' ? 'DONE' : 'IDLE';
        const gpu = r.gpu ? ` ${r.gpu}` : '';
        const prog = r.total_steps ? `${r.step}/${r.total_steps}` : `${r.step_label} ${r.step}`;
        const hl = r.headline ? ` · ${r.headline}` : '';
        return `<option value="${esc(r.id)}"${r.id === activeId ? ' selected' : ''}>[${tag}${gpu}] ${esc(r.title)} (${esc(prog)}${esc(hl)})</option>`;
      })
      .join('');

    // Populate Compare dropdown with other runs (prioritizing same kind)
    const cmpSel = $('tb-compare');
    const others = runs.filter((r) => r.id !== activeId);
    if (others.length === 0) {
      cmpSel.classList.add('hidden');
      state.compareRun = '';
    } else {
      cmpSel.classList.remove('hidden');
      if (state.compareRun && !others.some((r) => r.id === state.compareRun)) state.compareRun = '';
      cmpSel.classList.toggle('active', Boolean(state.compareRun));
      cmpSel.innerHTML =
        '<option value="">+ Compare…</option>' +
        others
          .map((r) => `<option value="${esc(r.id)}"${r.id === state.compareRun ? ' selected' : ''}>vs ${esc(r.title)}</option>`)
          .join('');
    }
  }

  function schedulePoll(hasLive) {
    const targetMs = hasLive ? POLL_LIVE_MS : POLL_IDLE_MS;
    if (state.timer && state.pollMs === targetMs) return;
    state.pollMs = targetMs;
    if (state.timer) clearInterval(state.timer);
    state.timer = setInterval(() => {
      if (!state.paused && !document.hidden) refresh();
    }, targetMs);
  }

  async function refresh(allowAutoSwitch = true) {
    let hasLive = false;
    try {
      const qs = new URLSearchParams();
      if (state.selectedRun) qs.set('run', state.selectedRun);
      if (state.compareRun) qs.set('compare', state.compareRun);
      if (state.workspaces.length) qs.set('workspaces', state.workspaces.join(','));
      const data = await apiGet(`/api/runs?${qs.toString()}`);
      const allRuns = data.runs || [];
      hasLive = allRuns.some((r) => r.status === 'live');
      if (state.userPinnedRun && state.selectedRun && !allRuns.some((r) => r.id === state.selectedRun)) {
        state.userPinnedRun = false;
      }
      if (allowAutoSwitch && !state.userPinnedRun && hasLive && data.active?.status !== 'live') {
        const filteredNow = filterRuns(allRuns);
        const firstLive = filteredNow.find((r) => r.status === 'live');
        if (firstLive && firstLive.id !== state.selectedRun) {
          state.selectedRun = firstLive.id;
          state.hiddenSeries.clear();
          return refresh(false);
        }
      }
      state.lastData = data;
      if (data.error) {
        $('error-banner').textContent = data.error;
        $('error-banner').classList.remove('hidden');
      } else {
        $('error-banner').classList.add('hidden');
      }
      renderFilters(allRuns);
      const filtered = filterRuns(allRuns);
      renderRunSelector(filtered, data.active);
      renderActive(filtered.length ? data.active : null, data.compare || null);
      const tsStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      $('poll-meta').textContent = hasLive ? `Live · ${tsStr}` : tsStr;
    } catch (err) {
      $('error-banner').textContent = `Monitor poll error: ${err?.message || err}`;
      $('error-banner').classList.remove('hidden');
    } finally {
      schedulePoll(hasLive);
    }
  }

  $('run-select').addEventListener('change', (ev) => {
    state.selectedRun = ev.target.value;
    state.userPinnedRun = true;
    state.hiddenSeries.clear();
    refresh(false);
  });

  $('tb-compare').addEventListener('change', (ev) => {
    state.compareRun = ev.target.value;
    refresh(false);
  });

  $('tb-smooth').addEventListener('input', (ev) => {
    state.tbSmooth = parseFloat(ev.target.value) || 0;
    $('tb-smooth-val').textContent = state.tbSmooth.toFixed(2);
    if (state.lastData?.active) renderScalarGrid(state.lastData.active, state.lastData.compare);
  });

  $('tb-xaxis').addEventListener('change', (ev) => {
    state.tbXAxis = ev.target.value;
    if (state.lastData?.active) renderScalarGrid(state.lastData.active, state.lastData.compare);
  });

  $('tb-filter').addEventListener('input', (ev) => {
    state.tbFilterText = ev.target.value || '';
    if (state.lastData?.active) renderScalarGrid(state.lastData.active, state.lastData.compare);
  });

  $('tb-logx').addEventListener('click', () => {
    state.tbLogX = !state.tbLogX;
    $('tb-logx').classList.toggle('active', state.tbLogX);
    if (state.lastData?.active) renderScalarGrid(state.lastData.active, state.lastData.compare);
  });

  $('tb-bench').addEventListener('click', () => {
    state.tbShowBench = !state.tbShowBench;
    $('tb-bench').classList.toggle('active', state.tbShowBench);
    if (state.lastData?.active) renderScalarGrid(state.lastData.active, state.lastData.compare);
  });

  $('tb-hints').addEventListener('click', () => {
    state.tbShowAllHints = !state.tbShowAllHints;
    $('tb-hints').classList.toggle('active', state.tbShowAllHints);
    if (state.lastData?.active) renderActive(state.lastData.active, state.lastData.compare);
  });

  $('btn-refresh').addEventListener('click', () => refresh(true));

  $('btn-theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    try {
      localStorage.setItem('tm-theme', next);
    } catch {
      // Ignore storage failures in sandboxed iframes
    }
    applyTheme(next, true);
  });

  $('btn-pause').addEventListener('click', () => {
    state.paused = !state.paused;
    const btn = $('btn-pause');
    btn.classList.toggle('active', state.paused);
    btn.title = state.paused ? 'Resume auto-refresh' : 'Pause auto-refresh';
    if (!state.paused) refresh();
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && !state.paused) refresh();
  });

  (async () => {
    await loadWorkspaces();
    await refresh();
  })();
})();
