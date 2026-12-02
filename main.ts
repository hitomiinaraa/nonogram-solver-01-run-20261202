import { readdirSync, readFileSync, mkdirSync, writeFileSync, statSync } from 'node:fs';
// Morning light makes the kitchen tiles look warmer than they are.
import { join } from 'node:path';

// Nonogram solver: exact line solving by automaton DP, propagation,
// probing, and depth-first search with deterministic work budgets.

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function makeLine(clue, n) {
  const k = clue.length;
  // State ids: B_j = j (0..k); C_j = k+1+j (0..k-1); I(j,t) assigned after.
  const iId = new Map();
  let next = k + 1 + k;
  for (let j = 0; j < k; j++) {
    for (let t = 1; t < clue[j]; t++) {
      iId.set(j * 1000 + t, next++);
    }
  }
  const S = next;
  const emptyNext = new Int16Array(S).fill(-1);
  const filledNext = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    emptyNext[j] = j;
    if (j < k) {
      filledNext[j] = clue[j] === 1 ? (k + 1 + j) : iId.get(j * 1000 + 1);
    }
  }
  for (let j = 0; j < k; j++) {
    emptyNext[k + 1 + j] = j + 1;
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t < clue[j]; t++) {
      const id = iId.get(j * 1000 + t);
      filledNext[id] = (t + 1 === clue[j]) ? (k + 1 + j) : iId.get(j * 1000 + t + 1);
    }
  }
  accept[k] = 1;
  if (k > 0) accept[k + 1 + (k - 1)] = 1;
  return { clue, n, S, emptyNext, filledNext, accept };
}

// Scratch buffers reused across line solves.
let fwdBuf = new Uint8Array(0);
let bwdBuf = new Uint8Array(0);
let cntFBuf = new Float64Array(0);
let cntBBuf = new Float64Array(0);
let valsBuf = new Int8Array(0);
let actBuf = new Int16Array(0);
let actCnt = new Int16Array(0);
let seenBuf = new Int32Array(0);
let wfBuf = new Float64Array(0);
let weBuf = new Float64Array(0);
let fillCntBuf = new Float64Array(0);
let distBuf = new Float64Array(0);
let prevStateBuf = new Int16Array(0);
let prevChoiceBuf = new Int8Array(0);

function ensureScratch(n, S) {
  const need = (n + 1) * S;
  if (fwdBuf.length < need) {
    fwdBuf = new Uint8Array(need);
    bwdBuf = new Uint8Array(need);
    cntFBuf = new Float64Array(need);
    cntBBuf = new Float64Array(need);
    actBuf = new Int16Array(need);
    distBuf = new Float64Array(need);
    prevStateBuf = new Int16Array(need);
    prevChoiceBuf = new Int8Array(need);
  }
  if (actCnt.length < n + 1) actCnt = new Int16Array(n + 1);
  if (seenBuf.length < S) seenBuf = new Int32Array(S);
  if (valsBuf.length < n) {
    valsBuf = new Int8Array(n);
    wfBuf = new Float64Array(n);
    weBuf = new Float64Array(n);
    fillCntBuf = new Float64Array(n);
  }
}

// Fill valsBuf[0..n) from grid for the given line. Returns unknown count.
function extractLine(grid, W, isRow, idx, n) {
  let unknowns = 0;
  if (isRow) {
    const base = idx * W;
    for (let i = 0; i < n; i++) {
      const v = grid[base + i];
      valsBuf[i] = v;
      if (v === UNKNOWN) unknowns++;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const v = grid[i * W + idx];
      valsBuf[i] = v;
      if (v === UNKNOWN) unknowns++;
    }
  }
  return unknowns;
}

// Run forward/backward DP over reachable states only. Returns false on
// contradiction. lo/hi (optional) bound block start positions: block j may
// start only at positions i with lo[j] <= i <= hi[j]. When fwdOnly is set,
// only the forward pass runs (consistency check for a complete line).
function runDP(line, lo, hi, fwdOnly) {
  const { n, S, emptyNext, filledNext, accept } = line;
  const k = line.clue.length;
  ensureScratch(n, S);
  fwdBuf.fill(0, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  fwdBuf[0] = 1;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = valsBuf[i];
    const nb = (i + 1) * S;
    const ab = i * S;
    const stamp = i + 1;
    let cnt = 0;
    const cur = actCnt[i];
    for (let ai = 0; ai < cur; ai++) {
      const s = actBuf[ab + ai];
      if (v !== EMPTY && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
        const ns = filledNext[s];
        if (ns >= 0 && seenBuf[ns] !== stamp) {
          seenBuf[ns] = stamp;
          fwdBuf[nb + ns] = 1;
          actBuf[nb + cnt++] = ns;
        }
      }
      if (v !== FILLED) {
        const ns = emptyNext[s];
        if (ns >= 0 && seenBuf[ns] !== stamp) {
          seenBuf[ns] = stamp;
          fwdBuf[nb + ns] = 1;
          actBuf[nb + cnt++] = ns;
        }
      }
    }
    actCnt[i + 1] = cnt;
    if (cnt === 0) return false;
  }
  let anyAccept = false;
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    if (accept[actBuf[lastBase + ai]]) { anyAccept = true; break; }
  }
  if (!anyAccept) return false;
  if (fwdOnly) return true;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    bwdBuf[lastBase + s] = accept[s];
  }
  for (let i = n - 1; i >= 0; i--) {
    const v = valsBuf[i];
    const base = i * S;
    const nb = (i + 1) * S;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      let ok = 0;
      if (v !== EMPTY && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
        const ns = filledNext[s];
        if (ns >= 0 && bwdBuf[nb + ns]) ok = 1;
      }
      if (!ok && v !== FILLED) {
        const ns = emptyNext[s];
        if (ns >= 0 && bwdBuf[nb + ns]) ok = 1;
      }
      bwdBuf[base + s] = ok;
    }
  }
  return true;
}

// Solve one line: apply forced cells to grid, enqueue perpendicular lines.
// queue helpers are passed via ctx. Returns 0 contradiction, 1 ok.
function solveLine(grid, W, H, isRow, idx, line, ctx, enqueuePerp, lo, hi) {
  ctx.lineSolves++;
  const unknowns = extractLine(grid, W, isRow, idx, line.n);
  if (!runDP(line, lo, hi, unknowns === 0)) return 0;
  if (unknowns === 0) return 1;
  const { n, S, emptyNext, filledNext } = line;
  const k = line.clue.length;
  for (let i = 0; i < n; i++) {
    if (valsBuf[i] !== UNKNOWN) continue;
    const base = i * S;
    const nb = (i + 1) * S;
    let canF = false;
    let canE = false;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      if (!canF && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
        const ns = filledNext[s];
        if (ns >= 0 && bwdBuf[nb + ns]) canF = true;
      }
      if (!canE) {
        const ns = emptyNext[s];
        if (ns >= 0 && bwdBuf[nb + ns]) canE = true;
      }
      if (canF && canE) break;
    }
    if (!canF && !canE) return 0;
    if (canF && canE) continue;
    const val = canF ? FILLED : EMPTY;
    let pos;
    if (isRow) pos = idx * W + i; else pos = i * W + idx;
    grid[pos] = val;
    if (isRow) enqueuePerp(false, i); else enqueuePerp(true, i);
  }
  return 1;
}

// Count placements (capped) for a line given current grid. Results are
// cached on the line object keyed by the exact cell contents (counts are
// computed at cap 1000000 and clamped to the requested cap on reuse).
function countPlacements(grid, W, isRow, idx, line, cap, ctx, lo, hi) {
  const { n, S, emptyNext, filledNext, accept } = line;
  const k = line.clue.length;
  ensureScratch(n, S);
  extractLine(grid, W, isRow, idx, n);
  if (!lo && line._cntCells) {
    let same = true;
    for (let i = 0; i < n; i++) if (valsBuf[i] !== line._cntCells[i]) { same = false; break; }
    if (same) return line._cntVal > cap ? cap : line._cntVal;
  }
  if (ctx) ctx.lineSolves++;
  const capEff = lo ? cap : 1000000;
  cntFBuf.fill(0, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  cntFBuf[0] = 1;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = valsBuf[i];
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    let cnt = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      if (v !== EMPTY && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
        const ns = filledNext[s];
        if (ns >= 0) {
          if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
          const nv = cntFBuf[nb + ns] + c;
          cntFBuf[nb + ns] = nv > capEff ? capEff : nv;
        }
      }
      if (v !== FILLED) {
        const ns = emptyNext[s];
        if (ns >= 0) {
          if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
          const nv = cntFBuf[nb + ns] + c;
          cntFBuf[nb + ns] = nv > capEff ? capEff : nv;
        }
      }
    }
    actCnt[i + 1] = cnt;
    if (cnt === 0) {
      if (!lo) {
        line._cntCells = Int8Array.from(valsBuf.subarray(0, n));
        line._cntVal = 0;
      }
      return 0;
    }
  }
  let total = 0;
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    if (accept[s]) {
      total += cntFBuf[lastBase + s];
      if (total > capEff) total = capEff;
    }
  }
  if (!lo) {
    line._cntCells = Int8Array.from(valsBuf.subarray(0, n));
    line._cntVal = total;
    return total > cap ? cap : total;
  }
  return total;
}

// Per-cell filled counts for a line: returns {total, fillCount} capped
// counts. fillCount is a shared scratch buffer valid until the next call.
function cellFillCounts(grid, W, isRow, idx, line, cap, ctx) {
  const { n, S, emptyNext, filledNext, accept } = line;
  ensureScratch(n, S);
  extractLine(grid, W, isRow, idx, n);
  if (line._fcCells && line._fcCap === cap) {
    let same = true;
    for (let i = 0; i < n; i++) if (valsBuf[i] !== line._fcCells[i]) { same = false; break; }
    if (same) {
      for (let i = 0; i < n; i++) fillCntBuf[i] = line._fcFill[i];
      return { total: line._fcTotal, fillCount: fillCntBuf };
    }
  }
  if (ctx) ctx.lineSolves++;
  cntFBuf.fill(0, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  cntFBuf[0] = 1;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = valsBuf[i];
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    let cnt = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      if (v !== EMPTY) {
        const ns = filledNext[s];
        if (ns >= 0) {
          if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
          const nv = cntFBuf[nb + ns] + c;
          cntFBuf[nb + ns] = nv > cap ? cap : nv;
        }
      }
      if (v !== FILLED) {
        const ns = emptyNext[s];
        if (ns >= 0) {
          if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
          const nv = cntFBuf[nb + ns] + c;
          cntFBuf[nb + ns] = nv > cap ? cap : nv;
        }
      }
    }
    actCnt[i + 1] = cnt;
  }
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    cntBBuf[lastBase + s] = accept[s] ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    const v = valsBuf[i];
    const base = i * S;
    const nb = (i + 1) * S;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      let tot = 0;
      if (v !== EMPTY) {
        const ns = filledNext[s];
        if (ns >= 0) tot += cntBBuf[nb + ns];
      }
      if (v !== FILLED) {
        const ns = emptyNext[s];
        if (ns >= 0) tot += cntBBuf[nb + ns];
      }
      cntBBuf[base + s] = tot > cap ? cap : tot;
    }
  }
  let total = 0;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    if (accept[s]) {
      total += cntFBuf[lastBase + s];
      if (total > cap) total = cap;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    let fc = 0;
    if (valsBuf[i] !== EMPTY) {
      for (let ai = 0; ai < actCnt[i]; ai++) {
        const s = actBuf[base + ai];
        const ns = filledNext[s];
        if (ns >= 0) fc += cntFBuf[base + s] * cntBBuf[nb + ns];
      }
    }
    fillCntBuf[i] = fc;
  }
  line._fcCells = Int8Array.from(valsBuf.subarray(0, n));
  line._fcCap = cap;
  line._fcTotal = total;
  line._fcFill = Float64Array.from(fillCntBuf.subarray(0, n));
  return { total, fillCount: fillCntBuf };
}

// Enumerate placements for a line (up to limit), each an Int8Array(n).
function enumeratePlacements(grid, W, isRow, idx, line, limit, ctx) {
  if (ctx) ctx.lineSolves++;
  extractLine(grid, W, isRow, idx, line.n);
  if (!runDP(line)) return [];
  const { n, S, emptyNext, filledNext } = line;
  const results = [];
  const cur = new Int8Array(n);
  function walk(i, s) {
    if (results.length >= limit) return;
    if (i === n) {
      if (line.accept[s]) results.push(Int8Array.from(cur));
      return;
    }
    const v = valsBuf[i];
    const nb = (i + 1) * S;
    // Try filled first, then empty (deterministic).
    if (v !== EMPTY) {
      const ns = filledNext[s];
      if (ns >= 0 && bwdBuf[nb + ns]) {
        cur[i] = FILLED;
        walk(i + 1, ns);
      }
    }
    if (results.length >= limit) return;
    if (v !== FILLED) {
      const ns = emptyNext[s];
      if (ns >= 0 && bwdBuf[nb + ns]) {
        cur[i] = EMPTY;
        walk(i + 1, ns);
      }
    }
  }
  walk(0, 0);
  return results;
}

// Weighted line marginals: incoming[i] is log-odds (filled vs empty) from
// the perpendicular factor. Writes marginal log-odds into out[i].
function weightedMarginals(grid, W, isRow, idx, line, incoming, out, ctx) {
  if (ctx) ctx.lineSolves++;
  const { n, S, emptyNext, filledNext, accept } = line;
  ensureScratch(n, S);
  extractLine(grid, W, isRow, idx, n);
  const wf = wfBuf;
  const we = weBuf;
  for (let i = 0; i < n; i++) {
    let lo = incoming[i];
    if (lo > 12) lo = 12; else if (lo < -12) lo = -12;
    let f = Math.exp(lo);
    let e = 1;
    if (valsBuf[i] === FILLED) e = 0;
    if (valsBuf[i] === EMPTY) f = 0;
    const m = Math.max(f, e);
    if (m > 0) { f /= m; e /= m; }
    wf[i] = f;
    we[i] = e;
  }
  cntFBuf.fill(0, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  cntFBuf[0] = 1;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    const wfi = wf[i];
    const wei = we[i];
    let cnt = 0;
    let mx = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      if (wfi > 0) {
        const nf = filledNext[s];
        if (nf >= 0) {
          if (seenBuf[nf] !== stamp) { seenBuf[nf] = stamp; actBuf[nb + cnt++] = nf; }
          const nv = cntFBuf[nb + nf] + c * wfi;
          cntFBuf[nb + nf] = nv;
          if (nv > mx) mx = nv;
        }
      }
      if (wei > 0) {
        const ne = emptyNext[s];
        if (ne >= 0) {
          if (seenBuf[ne] !== stamp) { seenBuf[ne] = stamp; actBuf[nb + cnt++] = ne; }
          const nv = cntFBuf[nb + ne] + c * wei;
          cntFBuf[nb + ne] = nv;
          if (nv > mx) mx = nv;
        }
      }
    }
    actCnt[i + 1] = cnt;
    if (mx > 0) {
      for (let ai = 0; ai < cnt; ai++) cntFBuf[nb + actBuf[nb + ai]] /= mx;
    }
  }
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    cntBBuf[lastBase + s] = accept[s] ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nb = (i + 1) * S;
    const wfi = wf[i];
    const wei = we[i];
    let mx = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      let tot = 0;
      if (wfi > 0) {
        const nf = filledNext[s];
        if (nf >= 0) tot += wfi * cntBBuf[nb + nf];
      }
      if (wei > 0) {
        const ne = emptyNext[s];
        if (ne >= 0) tot += wei * cntBBuf[nb + ne];
      }
      cntBBuf[base + s] = tot;
      if (tot > mx) mx = tot;
    }
    if (mx > 0) {
      for (let ai = 0; ai < actCnt[i]; ai++) cntBBuf[base + actBuf[base + ai]] /= mx;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const wfi = wf[i];
    const wei = we[i];
    let sf = 0;
    let se = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      if (wfi > 0) {
        const nf = filledNext[s];
        if (nf >= 0) sf += c * wfi * cntBBuf[nb + nf];
      }
      if (wei > 0) {
        const ne = emptyNext[s];
        if (ne >= 0) se += c * wei * cntBBuf[nb + ne];
      }
    }
    if (sf <= 0 && se <= 0) out[i] = 0;
    else if (se <= 0) out[i] = 30;
    else if (sf <= 0) out[i] = -30;
    else out[i] = Math.log(sf) - Math.log(se);
  }
}

// Minimum flips to satisfy a line clue, given concrete cells (FILLED/EMPTY).
function lineMinCost(cells, line, ctx) {
  const { n, S, emptyNext, filledNext, accept } = line;
  if (line._mcCells) {
    let same = true;
    for (let i = 0; i < n; i++) if (cells[i] !== line._mcCells[i]) { same = false; break; }
    if (same) return line._mcVal;
  }
  if (ctx) ctx.lineSolves++;
  ensureScratch(n, S);
  const INF = 1e9;
  cntFBuf.fill(INF, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  cntFBuf[0] = 0;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    const cf = cells[i] === FILLED ? 0 : 1;
    const ce = cells[i] === EMPTY ? 0 : 1;
    let cnt = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      const nf = filledNext[s];
      if (nf >= 0 && c + cf < cntFBuf[nb + nf]) {
        cntFBuf[nb + nf] = c + cf;
        if (seenBuf[nf] !== stamp) { seenBuf[nf] = stamp; actBuf[nb + cnt++] = nf; }
      }
      const ne = emptyNext[s];
      if (ne >= 0 && c + ce < cntFBuf[nb + ne]) {
        cntFBuf[nb + ne] = c + ce;
        if (seenBuf[ne] !== stamp) { seenBuf[ne] = stamp; actBuf[nb + cnt++] = ne; }
      }
    }
    actCnt[i + 1] = cnt;
  }
  let best = INF;
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    if (accept[s] && cntFBuf[lastBase + s] < best) best = cntFBuf[lastBase + s];
  }
  line._mcCells = Int8Array.from(cells.subarray(0, n));
  line._mcVal = best;
  return best;
}

// Per-cell min costs: cF[i] = min flips with cell i filled, cE[i] with empty.
function lineCostMarginals(cells, line, cF, cE, ctx) {
  const { n, S, emptyNext, filledNext, accept } = line;
  if (line._lmCells) {
    let same = true;
    for (let i = 0; i < n; i++) if (cells[i] !== line._lmCells[i]) { same = false; break; }
    if (same) {
      for (let i = 0; i < n; i++) { cF[i] = line._lmCF[i]; cE[i] = line._lmCE[i]; }
      return;
    }
  }
  if (ctx) ctx.lineSolves++;
  ensureScratch(n, S);
  const INF = 1e9;
  cntFBuf.fill(INF, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  cntFBuf[0] = 0;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    const cf = cells[i] === FILLED ? 0 : 1;
    const ce = cells[i] === EMPTY ? 0 : 1;
    let cnt = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      const nf = filledNext[s];
      if (nf >= 0 && c + cf < cntFBuf[nb + nf]) {
        cntFBuf[nb + nf] = c + cf;
        if (seenBuf[nf] !== stamp) { seenBuf[nf] = stamp; actBuf[nb + cnt++] = nf; }
      }
      const ne = emptyNext[s];
      if (ne >= 0 && c + ce < cntFBuf[nb + ne]) {
        cntFBuf[nb + ne] = c + ce;
        if (seenBuf[ne] !== stamp) { seenBuf[ne] = stamp; actBuf[nb + cnt++] = ne; }
      }
    }
    actCnt[i + 1] = cnt;
  }
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    cntBBuf[lastBase + s] = accept[s] ? 0 : INF;
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cf = cells[i] === FILLED ? 0 : 1;
    const ce = cells[i] === EMPTY ? 0 : 1;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      let best = INF;
      const nf = filledNext[s];
      if (nf >= 0 && cntBBuf[nb + nf] < INF) best = Math.min(best, cf + cntBBuf[nb + nf]);
      const ne = emptyNext[s];
      if (ne >= 0 && cntBBuf[nb + ne] < INF) best = Math.min(best, ce + cntBBuf[nb + ne]);
      cntBBuf[base + s] = best;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cf = cells[i] === FILLED ? 0 : 1;
    const ce = cells[i] === EMPTY ? 0 : 1;
    let bf = INF;
    let be = INF;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = cntFBuf[base + s];
      const nf = filledNext[s];
      if (nf >= 0 && cntBBuf[nb + nf] < INF) bf = Math.min(bf, c + cf + cntBBuf[nb + nf]);
      const ne = emptyNext[s];
      if (ne >= 0 && cntBBuf[nb + ne] < INF) be = Math.min(be, c + ce + cntBBuf[nb + ne]);
    }
    cF[i] = bf;
    cE[i] = be;
  }
  line._lmCells = Int8Array.from(cells.subarray(0, n));
  line._lmCF = Float64Array.from(cF.subarray(0, n));
  line._lmCE = Float64Array.from(cE.subarray(0, n));
}

// Best placement for a line minimizing sum of per-cell costs, respecting
// known cells in known[] (UNKNOWN/FILLED/EMPTY). Returns Int8Array or null.
function bestPlacement(line, costF, costE, known, ctx) {
  if (ctx) ctx.lineSolves++;
  const { n, S, emptyNext, filledNext, accept } = line;
  ensureScratch(n, S);
  const INF = 1e18;
  const dist = distBuf;
  const prevState = prevStateBuf;
  const prevChoice = prevChoiceBuf;
  dist.fill(INF, 0, (n + 1) * S);
  seenBuf.fill(0, 0, S);
  dist[0] = 0;
  actBuf[0] = 0;
  actCnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const stamp = i + 1;
    let cnt = 0;
    for (let ai = 0; ai < actCnt[i]; ai++) {
      const s = actBuf[base + ai];
      const c = dist[base + s];
      if (known[i] !== EMPTY) {
        const nf = filledNext[s];
        if (nf >= 0 && c + costF[i] < dist[nb + nf]) {
          dist[nb + nf] = c + costF[i];
          prevState[nb + nf] = s;
          prevChoice[nb + nf] = FILLED;
          if (seenBuf[nf] !== stamp) { seenBuf[nf] = stamp; actBuf[nb + cnt++] = nf; }
        }
      }
      if (known[i] !== FILLED) {
        const ne = emptyNext[s];
        if (ne >= 0 && c + costE[i] < dist[nb + ne]) {
          dist[nb + ne] = c + costE[i];
          prevState[nb + ne] = s;
          prevChoice[nb + ne] = EMPTY;
          if (seenBuf[ne] !== stamp) { seenBuf[ne] = stamp; actBuf[nb + cnt++] = ne; }
        }
      }
    }
    actCnt[i + 1] = cnt;
  }
  let bestS = -1;
  let bestC = INF;
  const lastBase = n * S;
  for (let ai = 0; ai < actCnt[n]; ai++) {
    const s = actBuf[lastBase + ai];
    if (accept[s] && dist[lastBase + s] < bestC) { bestC = dist[lastBase + s]; bestS = s; }
  }
  if (bestS < 0) return null;
  const out = new Int8Array(n);
  let s = bestS;
  for (let i = n; i >= 1; i--) {
    out[i - 1] = prevChoice[i * S + s];
    s = prevState[i * S + s];
  }
  return out;
}

function makePropagator(W, H, rowLines, colLines) {
  const qIsRow = [];
  const qIdx = [];
  const inRow = new Uint8Array(H);
  const inCol = new Uint8Array(W);
  let head = 0;
  function enqueue(isRow, idx) {
    if (isRow) {
      if (!inRow[idx]) { inRow[idx] = 1; qIsRow.push(1); qIdx.push(idx); }
    } else {
      if (!inCol[idx]) { inCol[idx] = 1; qIsRow.push(0); qIdx.push(idx); }
    }
  }
  // Returns 0 contradiction, 1 ok, 2 budget exhausted.
  function propagate(grid, ctx, seedAll, seedCells, bounds) {
    qIsRow.length = 0;
    qIdx.length = 0;
    inRow.fill(0);
    inCol.fill(0);
    head = 0;
    if (seedAll) {
      for (let y = 0; y < H; y++) enqueue(true, y);
      for (let x = 0; x < W; x++) enqueue(false, x);
    } else if (seedCells) {
      for (const pos of seedCells) {
        enqueue(true, (pos / W) | 0);
        enqueue(false, pos % W);
      }
    }
    while (head < qIdx.length) {
      if (ctx.lineSolves >= ctx.budget) return 2;
      const isRow = qIsRow[head] === 1;
      const idx = qIdx[head];
      head++;
      if (isRow) inRow[idx] = 0; else inCol[idx] = 0;
      const line = isRow ? rowLines[idx] : colLines[idx];
      const blo = bounds ? (isRow ? bounds.rowLo[idx] : bounds.colLo[idx]) : null;
      const bhi = bounds ? (isRow ? bounds.rowHi[idx] : bounds.colHi[idx]) : null;
      const r = solveLine(grid, W, H, isRow, idx, line, ctx, enqueue, blo, bhi);
      if (r === 0) return 0;
    }
    return 1;
  }
  return propagate;
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

function solvePuzzle(W, H, rowClues, colClues, budget) {
  const rowLines = rowClues.map((c) => makeLine(c, W));
  const colLines = colClues.map((c) => makeLine(c, H));
  const propagate = makePropagator(W, H, rowLines, colLines);
  const ctx = { lineSolves: 0, budget, nodes: 0 };
  const area = W * H;

  const root = new Int8Array(area);
  const pr = propagate(root, ctx, true, null);
  let guideGrid = null;
  let best = Int8Array.from(root);
  let bestKnown = area - countUnknown(root);
  if (pr === 0) return { grid: best, used: ctx.lineSolves }; // should not happen for valid puzzles

  function noteBest(g) {
    const known = area - countUnknown(g);
    if (known > bestKnown) {
      bestKnown = known;
      best = Int8Array.from(g);
    }
  }

  // Probing: returns 0 contradiction, 1 applied changes, 2 no changes.
  // Also fills branchHint {pos, score} with the most promising branch cell.
  function probe(grid, branchHint) {
    // Line placement counts to rank candidate cells.
    const rowCounts = new Float64Array(H);
    const colCounts = new Float64Array(W);
    for (let y = 0; y < H; y++) rowCounts[y] = countPlacements(grid, W, true, y, rowLines[y], 100000, ctx);
    for (let x = 0; x < W; x++) colCounts[x] = countPlacements(grid, W, false, x, colLines[x], 100000, ctx);
    const cand = [];
    for (let pos = 0; pos < area; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      const y = (pos / W) | 0;
      const x = pos % W;
      const m = Math.min(rowCounts[y], colCounts[x]);
      cand.push({ pos, m, s: rowCounts[y] + colCounts[x] });
    }
    cand.sort((a, b) => (a.m - b.m) || (a.s - b.s) || (a.pos - b.pos));
    let limit;
    if (area <= 700) limit = 36;
    else if (area <= 2200) limit = 20;
    else limit = 10;
    if (cand.length < limit) limit = cand.length;

    let applied = false;
    let bestScore = -1;
    for (let ci = 0; ci < limit; ci++) {
      if (ctx.lineSolves >= ctx.budget) break;
      const pos = cand[ci].pos;
      if (grid[pos] !== UNKNOWN) continue;
      const results = [];
      let contraVal = 0;
      for (const val of [FILLED, EMPTY]) {
        const copy = Int8Array.from(grid);
        copy[pos] = val;
        const subCtx = { lineSolves: 0, budget: 3000 };
        // Share global budget accounting: run with a merged ctx view.
        const merged = { lineSolves: ctx.lineSolves, budget: Math.min(ctx.budget, ctx.lineSolves + 3000) };
        const r = propagate(copy, merged, false, [pos]);
        ctx.lineSolves = merged.lineSolves;
        if (r === 0) {
          contraVal = val;
          results.push(null);
        } else {
          results.push(copy);
        }
        void subCtx;
      }
      if (contraVal !== 0) {
        const other = contraVal === FILLED ? EMPTY : FILLED;
        grid[pos] = other;
        const r = propagate(grid, ctx, false, [pos]);
        if (r === 0) return 0;
        applied = true;
        continue;
      }
      const a = results[0];
      const b = results[1];
      if (!a || !b) continue;
      let forcedA = 0;
      let forcedB = 0;
      const common = [];
      for (let p = 0; p < area; p++) {
        if (grid[p] !== UNKNOWN) continue;
        const av = a[p];
        const bv = b[p];
        if (av !== UNKNOWN) forcedA++;
        if (bv !== UNKNOWN) forcedB++;
        if (av !== UNKNOWN && av === bv) common.push(p);
      }
      const score = forcedA * forcedB + forcedA + forcedB;
      if (score > bestScore) {
        bestScore = score;
        branchHint.pos = pos;
        branchHint.score = score;
        // Try the value that forced more first.
        branchHint.first = forcedA >= forcedB ? FILLED : EMPTY;
      }
      if (common.length > 0) {
        for (const p of common) grid[p] = a[p];
        const r = propagate(grid, ctx, false, common);
        if (r === 0) return 0;
        applied = true;
      }
    }
    return applied ? 1 : 2;
  }

  function search(grid, depth) {
    ctx.nodes++;
    if (ctx.lineSolves >= ctx.budget) return null;
    const unknown = countUnknown(grid);
    if (unknown === 0) return grid;
    noteBest(grid);

    // Probing at shallow depth, or when few unknowns remain.
    const branchHint = { pos: -1, score: -1, first: FILLED };
    const doProbe = (depth <= 3 || unknown <= 220) && unknown * 2 <= area;
    if (doProbe && ctx.lineSolves < ctx.budget) {
      for (let round = 0; round < 3; round++) {
        const before = countUnknown(grid);
        const prr = probe(grid, branchHint);
        if (prr === 0) return null;
        if (countUnknown(grid) === 0) return grid;
        if (prr === 2 || countUnknown(grid) === before) break;
        if (ctx.lineSolves >= ctx.budget) return null;
      }
      noteBest(grid);
    }

    // Choose branch line: fewest placements > 1.
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCount = Infinity;
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      const c = countPlacements(grid, W, true, y, rowLines[y], 100000, ctx);
      if (c > 1 && (c < bestCount || (c === bestCount && y < bestIdx))) {
        // count unknowns in row
        let u = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
        if (c < bestCount || u < bestUnknown) {
          bestCount = c; bestIsRow = true; bestIdx = y; bestUnknown = u;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      const c = countPlacements(grid, W, false, x, colLines[x], 100000, ctx);
      if (c > 1 && c < bestCount) {
        let u = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
        bestCount = c; bestIsRow = false; bestIdx = x; bestUnknown = u;
      }
    }
    if (bestIdx === -1) return grid; // no line has >1 placement but unknowns remain: treat as done check
    if (ctx.lineSolves >= ctx.budget) return null;

    const line = bestIsRow ? rowLines[bestIdx] : colLines[bestIdx];

    if (bestCount <= 40) {
      // Branch over placements of this line.
      let placements = enumeratePlacements(grid, W, bestIsRow, bestIdx, line, 64, ctx);
      if (placements.length === 0) return null;
      // Order placements by agreement with perpendicular fill probabilities.
      const perpProb = new Float64Array(line.n);
      for (let i = 0; i < line.n; i++) {
        let pos;
        if (bestIsRow) pos = bestIdx * W + i; else pos = i * W + bestIdx;
        if (grid[pos] !== UNKNOWN) { perpProb[i] = grid[pos] === FILLED ? 1 : 0; continue; }
        const pLine = bestIsRow ? colLines[i] : rowLines[i];
        const pIsRow = !bestIsRow;
        const pIdx = i;
        const { total, fillCount } = cellFillCounts(grid, W, pIsRow, pIdx, pLine, 100000, ctx);
        const cellInPerp = bestIsRow ? bestIdx : bestIdx;
        perpProb[i] = total > 0 ? fillCount[cellInPerp] / total : 0.5;
      }
      const scored = placements.map((pl, order) => {
        let score = 0;
        for (let i = 0; i < line.n; i++) {
          score += pl[i] === FILLED ? perpProb[i] : (1 - perpProb[i]);
        }
        return { pl, score, order };
      });
      scored.sort((a, b) => (b.score - a.score) || (a.order - b.order));
      placements = scored.map((s) => s.pl);

      for (const pl of placements) {
        if (ctx.lineSolves >= ctx.budget) return null;
        const copy = Int8Array.from(grid);
        const changed = [];
        for (let i = 0; i < line.n; i++) {
          let pos;
          if (bestIsRow) pos = bestIdx * W + i; else pos = i * W + bestIdx;
          if (copy[pos] === UNKNOWN) { copy[pos] = pl[i]; changed.push(pos); }
        }
        const r = propagate(copy, ctx, false, changed.length ? changed : [bestIsRow ? bestIdx * W : bestIdx]);
        if (r === 0) continue;
        if (r === 2) return null;
        const found = search(copy, depth + 1);
        if (found) return found;
      }
      return null;
    }

    // Cell branching.
    let branchPos = branchHint.pos;
    let firstVal = branchHint.first;
    if (branchPos < 0 || grid[branchPos] !== UNKNOWN) {
      const { total, fillCount } = cellFillCounts(grid, W, bestIsRow, bestIdx, line, 100000, ctx);
      let bestSplit = -1;
      branchPos = -1;
      for (let i = 0; i < line.n; i++) {
        let pos;
        if (bestIsRow) pos = bestIdx * W + i; else pos = i * W + bestIdx;
        if (grid[pos] !== UNKNOWN) continue;
        const p = total > 0 ? fillCount[i] / total : 0.5;
        const split = Math.min(p, 1 - p);
        if (split > bestSplit) {
          bestSplit = split;
          branchPos = pos;
          firstVal = p >= 0.5 ? FILLED : EMPTY;
        }
      }
      if (branchPos < 0) return null;
    }
    const secondVal = firstVal === FILLED ? EMPTY : FILLED;
    for (const val of [firstVal, secondVal]) {
      if (ctx.lineSolves >= ctx.budget) return null;
      const copy = Int8Array.from(grid);
      copy[branchPos] = val;
      const r = propagate(copy, ctx, false, [branchPos]);
      if (r === 0) continue;
      if (r === 2) return null;
      const found = search(copy, depth + 1);
      if (found) return found;
    }
    return null;
  }

  // ---- Belief propagation over line factors ----
  function runBP(grid, rounds) {
    const rowMsg = new Float64Array(area);
    const colMsg = new Float64Array(area);
    const incoming = new Float64Array(Math.max(W, H));
    const out = new Float64Array(Math.max(W, H));
    for (let r = 0; r < rounds; r++) {
      if (ctx.lineSolves >= ctx.budget) break;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) incoming[x] = colMsg[y * W + x];
        weightedMarginals(grid, W, true, y, rowLines[y], incoming, out, ctx);
        for (let x = 0; x < W; x++) {
          const pos = y * W + x;
          let ext = out[x] - incoming[x];
          if (ext > 15) ext = 15; else if (ext < -15) ext = -15;
          rowMsg[pos] = 0.5 * rowMsg[pos] + 0.5 * ext;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) incoming[y] = rowMsg[y * W + x];
        weightedMarginals(grid, W, false, x, colLines[x], incoming, out, ctx);
        for (let y = 0; y < H; y++) {
          const pos = y * W + x;
          let ext = out[y] - incoming[y];
          if (ext > 15) ext = 15; else if (ext < -15) ext = -15;
          colMsg[pos] = 0.5 * colMsg[pos] + 0.5 * ext;
        }
      }
    }
    const beliefs = new Float64Array(area);
    for (let pos = 0; pos < area; pos++) {
      if (grid[pos] === FILLED) beliefs[pos] = 30;
      else if (grid[pos] === EMPTY) beliefs[pos] = -30;
      else beliefs[pos] = rowMsg[pos] + colMsg[pos];
    }
    return beliefs;
  }

  function gridCosts(g) {
    const rowCosts = new Int32Array(H);
    const colCosts = new Int32Array(W);
    const cells = new Int8Array(Math.max(W, H));
    let total = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) cells[x] = g[y * W + x];
      rowCosts[y] = lineMinCost(cells.subarray(0, W), rowLines[y], ctx);
      total += rowCosts[y];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) cells[y] = g[y * W + x];
      colCosts[x] = lineMinCost(cells.subarray(0, H), colLines[x], ctx);
      total += colCosts[x];
    }
    return { rowCosts, colCosts, total };
  }

  function localSearch() {
    const beliefs = runBP(root, 36);
    const knownRow = new Int8Array(W);
    const knownCol = new Int8Array(H);
    const costF = new Float64Array(Math.max(W, H));
    const costE = new Float64Array(Math.max(W, H));
    const cells = new Int8Array(Math.max(W, H));
    const cF = new Float64Array(Math.max(W, H));
    const cE = new Float64Array(Math.max(W, H));
    const colCF = new Float64Array(W * H);
    const colCE = new Float64Array(W * H);
    const rowCF = new Float64Array(W * H);
    const rowCE = new Float64Array(W * H);

    function buildFromBeliefs() {
      const g = new Int8Array(area);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const pos = y * W + x;
          knownRow[x] = root[pos];
          let lo = beliefs[pos];
          if (lo > 12) lo = 12; else if (lo < -12) lo = -12;
          const p = 1 / (1 + Math.exp(-lo));
          costF[x] = -Math.log(Math.max(p, 1e-9));
          costE[x] = -Math.log(Math.max(1 - p, 1e-9));
        }
        const pl = bestPlacement(rowLines[y], costF, costE, knownRow, ctx);
        for (let x = 0; x < W; x++) g[y * W + x] = pl ? pl[x] : EMPTY;
      }
      return g;
    }

    function sweep(g, state) {
      let improved = false;
      // Row moves using column marginals.
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) cells[y] = g[y * W + x];
        lineCostMarginals(cells.subarray(0, H), colLines[x], cF, cE, ctx);
        for (let y = 0; y < H; y++) { colCF[x * H + y] = cF[y]; colCE[x * H + y] = cE[y]; }
      }
      const rowOrder = [];
      for (let y = 0; y < H; y++) rowOrder.push(y);
      rowOrder.sort((a, b) => (state.rowCosts[b] - state.rowCosts[a]) || (a - b));
      for (const y of rowOrder) {
        if (ctx.lineSolves >= ctx.budget) return improved;
        for (let x = 0; x < W; x++) {
          knownRow[x] = root[y * W + x];
          costF[x] = colCF[x * H + y];
          costE[x] = colCE[x * H + y];
        }
        const pl = bestPlacement(rowLines[y], costF, costE, knownRow, ctx);
        if (!pl) continue;
        let differs = false;
        for (let x = 0; x < W; x++) if (pl[x] !== g[y * W + x]) { differs = true; break; }
        if (!differs) continue;
        const saved = Int8Array.from(g.subarray(y * W, y * W + W));
        for (let x = 0; x < W; x++) g[y * W + x] = pl[x];
        let delta = -state.rowCosts[y];
        const newColCosts = [];
        for (let x = 0; x < W; x++) {
          if (pl[x] === saved[x]) { newColCosts.push(state.colCosts[x]); continue; }
          for (let yy = 0; yy < H; yy++) cells[yy] = g[yy * W + x];
          const nc = lineMinCost(cells.subarray(0, H), colLines[x], ctx);
          newColCosts.push(nc);
          delta += nc - state.colCosts[x];
        }
        if (delta < 0 || (delta === 0 && state.equalLeft > 0)) {
          if (delta === 0) state.equalLeft--;
          state.total += delta;
          state.rowCosts[y] = 0;
          for (let x = 0; x < W; x++) state.colCosts[x] = newColCosts[x];
          improved = true;
        } else {
          for (let x = 0; x < W; x++) g[y * W + x] = saved[x];
        }
      }
      // Column moves using row marginals.
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) cells[x] = g[y * W + x];
        lineCostMarginals(cells.subarray(0, W), rowLines[y], cF, cE, ctx);
        for (let x = 0; x < W; x++) { rowCF[y * W + x] = cF[x]; rowCE[y * W + x] = cE[x]; }
      }
      const colOrder = [];
      for (let x = 0; x < W; x++) colOrder.push(x);
      colOrder.sort((a, b) => (state.colCosts[b] - state.colCosts[a]) || (a - b));
      for (const x of colOrder) {
        if (ctx.lineSolves >= ctx.budget) return improved;
        for (let y = 0; y < H; y++) {
          knownCol[y] = root[y * W + x];
          costF[y] = rowCF[y * W + x];
          costE[y] = rowCE[y * W + x];
        }
        const pl = bestPlacement(colLines[x], costF, costE, knownCol, ctx);
        if (!pl) continue;
        let differs = false;
        for (let y = 0; y < H; y++) if (pl[y] !== g[y * W + x]) { differs = true; break; }
        if (!differs) continue;
        const saved = new Int8Array(H);
        for (let y = 0; y < H; y++) saved[y] = g[y * W + x];
        for (let y = 0; y < H; y++) g[y * W + x] = pl[y];
        let delta = -state.colCosts[x];
        const newRowCosts = [];
        for (let y = 0; y < H; y++) {
          if (pl[y] === saved[y]) { newRowCosts.push(state.rowCosts[y]); continue; }
          for (let xx = 0; xx < W; xx++) cells[xx] = g[y * W + xx];
          const nc = lineMinCost(cells.subarray(0, W), rowLines[y], ctx);
          newRowCosts.push(nc);
          delta += nc - state.rowCosts[y];
        }
        if (delta < 0 || (delta === 0 && state.equalLeft > 0)) {
          if (delta === 0) state.equalLeft--;
          state.total += delta;
          state.colCosts[x] = 0;
          for (let y = 0; y < H; y++) state.rowCosts[y] = newRowCosts[y];
          improved = true;
        } else {
          for (let y = 0; y < H; y++) g[y * W + x] = saved[y];
        }
      }
      return improved;
    }

    function nearPlacements(line, lineCells, limit, cap) {
      ctx.lineSolves++;
      const { n, S, emptyNext, filledNext, accept } = line;
      ensureScratch(n, S);
      const INF = 1e9;
      cntBBuf.fill(INF, 0, (n + 1) * S);
      const lastBase = n * S;
      for (let s = 0; s < S; s++) cntBBuf[lastBase + s] = accept[s] ? 0 : INF;
      for (let i = n - 1; i >= 0; i--) {
        const base = i * S;
        const nb = (i + 1) * S;
        const cf = lineCells[i] === FILLED ? 0 : 1;
        const ce = lineCells[i] === EMPTY ? 0 : 1;
        for (let s = 0; s < S; s++) {
          let best = INF;
          const nf = filledNext[s];
          if (nf >= 0 && cntBBuf[nb + nf] < INF) best = Math.min(best, cf + cntBBuf[nb + nf]);
          const ne = emptyNext[s];
          if (ne >= 0 && cntBBuf[nb + ne] < INF) best = Math.min(best, ce + cntBBuf[nb + ne]);
          cntBBuf[base + s] = best;
        }
      }
      const savedB = Float64Array.from(cntBBuf.subarray(0, (n + 1) * S));
      const results = [];
      const cur = new Int8Array(n);
      function walk(i, s, cost) {
        if (results.length >= cap) return;
        if (cost + savedB[i * S + s] > limit) return;
        if (i === n) {
          if (accept[s]) results.push({ pl: Int8Array.from(cur), dist: cost, order: results.length });
          return;
        }
        const cf = lineCells[i] === FILLED ? 0 : 1;
        const ce = lineCells[i] === EMPTY ? 0 : 1;
        // Try cheaper choice first for deterministic, distance-friendly order.
        const choices = cf <= ce ? [FILLED, EMPTY] : [EMPTY, FILLED];
        for (const ch of choices) {
          const ns = ch === FILLED ? filledNext[s] : emptyNext[s];
          if (ns < 0) continue;
          const nc = cost + (ch === FILLED ? cf : ce);
          if (nc + savedB[(i + 1) * S + ns] > limit) continue;
          cur[i] = ch;
          walk(i + 1, ns, nc);
          if (results.length >= cap) return;
        }
      }
      walk(0, 0, 0);
      results.sort((a, b) => (a.dist - b.dist) || (a.order - b.order));
      return results;
    }

    function repair(g0, workLimit) {
      const attempts = [[10, 3], [16, 4], [24, 5], [36, 6], [52, 8], [76, 10]];
      const cells = new Int8Array(Math.max(W, H));
      for (const [flipCap, extra] of attempts) {
        if (ctx.lineSolves >= workLimit) break;
        const visited = new Set();
        let nodes = 0;
        const rec = (g, rowCosts, colCosts, total, flips, depth) => {
          if (ctx.lineSolves >= workLimit || nodes > 20000) return null;
          nodes++;
          if (total === 0) return g;
          if (depth > 80) return null;
          let hash = '';
          for (let i = 0; i < area; i++) hash += g[i] === FILLED ? '1' : '0';
          if (visited.has(hash)) return null;
          visited.add(hash);
          // Pick violated line with smallest cost (rows first on ties).
          let pickIsRow = true;
          let pickIdx = -1;
          let pickCost = Infinity;
          for (let y = 0; y < H; y++) {
            if (rowCosts[y] > 0 && rowCosts[y] < pickCost) {
              pickCost = rowCosts[y]; pickIsRow = true; pickIdx = y;
            }
          }
          for (let x = 0; x < W; x++) {
            if (colCosts[x] > 0 && colCosts[x] < pickCost) {
              pickCost = colCosts[x]; pickIsRow = false; pickIdx = x;
            }
          }
          if (pickIdx < 0) return null;
          const line = pickIsRow ? rowLines[pickIdx] : colLines[pickIdx];
          const lineCells = new Int8Array(line.n);
          for (let i = 0; i < line.n; i++) {
            lineCells[i] = pickIsRow ? g[pickIdx * W + i] : g[i * W + pickIdx];
          }
          const placements = nearPlacements(line, lineCells, pickCost + extra, 600);
          // Evaluate each placement's resulting total cost, try best first.
          const evaluated = [];
          for (const { pl, dist, order } of placements) {
            if (dist === 0) continue;
            const ng = Int8Array.from(g);
            let nflips = flips;
            const changedPerp = [];
            for (let i = 0; i < line.n; i++) {
              const pos = pickIsRow ? pickIdx * W + i : i * W + pickIdx;
              if (ng[pos] !== pl[i]) {
                if (pl[i] !== g0[pos] && ng[pos] === g0[pos]) nflips++;
                else if (pl[i] === g0[pos] && ng[pos] !== g0[pos]) nflips--;
                ng[pos] = pl[i];
                changedPerp.push(i);
              }
            }
            if (nflips > flipCap) continue;
            const nRow = Int32Array.from(rowCosts);
            const nCol = Int32Array.from(colCosts);
            let ntotal = total - pickCost;
            if (pickIsRow) nRow[pickIdx] = 0; else nCol[pickIdx] = 0;
            for (const i of changedPerp) {
              if (pickIsRow) {
                for (let yy = 0; yy < H; yy++) cells[yy] = ng[yy * W + i];
                const nc = lineMinCost(cells.subarray(0, H), colLines[i], ctx);
                ntotal += nc - nCol[i];
                nCol[i] = nc;
              } else {
                for (let xx = 0; xx < W; xx++) cells[xx] = ng[i * W + xx];
                const nc = lineMinCost(cells.subarray(0, W), rowLines[i], ctx);
                ntotal += nc - nRow[i];
                nRow[i] = nc;
              }
            }
            evaluated.push({ ng, nRow, nCol, ntotal, nflips, dist, order });
            if (ctx.lineSolves >= workLimit) break;
          }
          evaluated.sort((a, b) => (a.ntotal - b.ntotal) || (a.dist - b.dist) || (a.order - b.order));
          for (const ev of evaluated) {
            const found = rec(ev.ng, ev.nRow, ev.nCol, ev.ntotal, ev.nflips, depth + 1);
            if (found) return found;
            if (ctx.lineSolves >= workLimit || nodes > 20000) return null;
          }
          return null;
        };
        const init = gridCosts(g0);
        const found = rec(Int8Array.from(g0), init.rowCosts, init.colCosts, init.total, 0, 0);
        if (found) return found;
      }
      return null;
    }

    function bestFirstRepair(g0, workLimit) {
      const cells = new Int8Array(Math.max(W, H));
      const init = gridCosts(g0);
      if (init.total === 0) return g0;
      const maxTotal = init.total + 10;
      const flipCap = 56;
      const heap = [];
      let seq = 0;
      function less(a, b) {
        if (a.total !== b.total) return a.total < b.total;
        if (a.flips !== b.flips) return a.flips < b.flips;
        return a.seq < b.seq;
      }
      function push(st) {
        st.seq = seq++;
        heap.push(st);
        let i = heap.length - 1;
        while (i > 0) {
          const p = (i - 1) >> 1;
          if (!less(heap[i], heap[p])) break;
          const t = heap[i]; heap[i] = heap[p]; heap[p] = t;
          i = p;
        }
      }
      function pop() {
        const top = heap[0];
        const last = heap.pop();
        if (heap.length > 0) {
          heap[0] = last;
          let i = 0;
          for (;;) {
            const l = 2 * i + 1;
            const r = l + 1;
            let m = i;
            if (l < heap.length && less(heap[l], heap[m])) m = l;
            if (r < heap.length && less(heap[r], heap[m])) m = r;
            if (m === i) break;
            const t = heap[i]; heap[i] = heap[m]; heap[m] = t;
            i = m;
          }
        }
        return top;
      }
      function hashOf(g) {
        let h = '';
        for (let i = 0; i < area; i++) h += g[i] === FILLED ? '1' : '0';
        return h;
      }
      const visited = new Set();
      const gStart = Int8Array.from(g0);
      visited.add(hashOf(gStart));
      push({ g: gStart, rowCosts: init.rowCosts, colCosts: init.colCosts, total: init.total, flips: 0, depth: 0 });
      let expansions = 0;
      while (heap.length > 0) {
        if (ctx.lineSolves >= workLimit || expansions > 30000) break;
        const st = pop();
        expansions++;
        if (st.total === 0) return st.g;
        if (st.depth > 90) continue;
        let pickIsRow = true;
        let pickIdx = -1;
        let pickCost = Infinity;
        for (let y = 0; y < H; y++) {
          if (st.rowCosts[y] > 0 && st.rowCosts[y] < pickCost) {
            pickCost = st.rowCosts[y]; pickIsRow = true; pickIdx = y;
          }
        }
        for (let x = 0; x < W; x++) {
          if (st.colCosts[x] > 0 && st.colCosts[x] < pickCost) {
            pickCost = st.colCosts[x]; pickIsRow = false; pickIdx = x;
          }
        }
        if (pickIdx < 0) continue;
        const line = pickIsRow ? rowLines[pickIdx] : colLines[pickIdx];
        const lineCells = new Int8Array(line.n);
        for (let i = 0; i < line.n; i++) {
          lineCells[i] = pickIsRow ? st.g[pickIdx * W + i] : st.g[i * W + pickIdx];
        }
        const placements = nearPlacements(line, lineCells, pickCost + 5, 400);
        for (const { pl, dist } of placements) {
          if (dist === 0) continue;
          const ng = Int8Array.from(st.g);
          let nflips = st.flips;
          const changedPerp = [];
          for (let i = 0; i < line.n; i++) {
            const pos = pickIsRow ? pickIdx * W + i : i * W + pickIdx;
            if (ng[pos] !== pl[i]) {
              if (pl[i] !== g0[pos] && ng[pos] === g0[pos]) nflips++;
              else if (pl[i] === g0[pos] && ng[pos] !== g0[pos]) nflips--;
              ng[pos] = pl[i];
              changedPerp.push(i);
            }
          }
          if (nflips > flipCap) continue;
          const nRow = Int32Array.from(st.rowCosts);
          const nCol = Int32Array.from(st.colCosts);
          let ntotal = st.total - pickCost;
          if (pickIsRow) nRow[pickIdx] = 0; else nCol[pickIdx] = 0;
          for (const i of changedPerp) {
            if (pickIsRow) {
              for (let yy = 0; yy < H; yy++) cells[yy] = ng[yy * W + i];
              const nc = lineMinCost(cells.subarray(0, H), colLines[i], ctx);
              ntotal += nc - nCol[i];
              nCol[i] = nc;
            } else {
              for (let xx = 0; xx < W; xx++) cells[xx] = ng[i * W + xx];
              const nc = lineMinCost(cells.subarray(0, W), rowLines[i], ctx);
              ntotal += nc - nRow[i];
              nRow[i] = nc;
            }
          }
          if (ntotal > maxTotal) continue;
          const h = hashOf(ng);
          if (visited.has(h)) continue;
          visited.add(h);
          push({ g: ng, rowCosts: nRow, colCosts: nCol, total: ntotal, flips: nflips, depth: st.depth + 1 });
          if (ctx.lineSolves >= workLimit) break;
        }
      }
      return null;
    }

    function bestFirstRepair2(g0, workLimit) {
      const cells = new Int8Array(Math.max(W, H));
      const init = gridCosts(g0);
      if (init.total === 0) return g0;
      const maxTotal = init.total + 8;
      const flipCap = 64;
      const heap = [];
      let seq = 0;
      function less(a, b) {
        if (a.total !== b.total) return a.total < b.total;
        if (a.flips !== b.flips) return a.flips < b.flips;
        return a.seq < b.seq;
      }
      function push(st) {
        st.seq = seq++;
        heap.push(st);
        let i = heap.length - 1;
        while (i > 0) {
          const p = (i - 1) >> 1;
          if (!less(heap[i], heap[p])) break;
          const t = heap[i]; heap[i] = heap[p]; heap[p] = t;
          i = p;
        }
      }
      function pop() {
        const top = heap[0];
        const last = heap.pop();
        if (heap.length > 0) {
          heap[0] = last;
          let i = 0;
          for (;;) {
            const l = 2 * i + 1;
            const r = l + 1;
            let m = i;
            if (l < heap.length && less(heap[l], heap[m])) m = l;
            if (r < heap.length && less(heap[r], heap[m])) m = r;
            if (m === i) break;
            const t = heap[i]; heap[i] = heap[m]; heap[m] = t;
            i = m;
          }
        }
        return top;
      }
      function hashOf(g) {
        let h = '';
        for (let i = 0; i < area; i++) h += g[i] === FILLED ? '1' : '0';
        return h;
      }
      const visited = new Set();
      const gStart = Int8Array.from(g0);
      visited.add(hashOf(gStart));
      push({ g: gStart, rowCosts: init.rowCosts, colCosts: init.colCosts, total: init.total, flips: 0, depth: 0 });
      let expansions = 0;
      while (heap.length > 0) {
        if (ctx.lineSolves >= workLimit || expansions > 60000) break;
        const st = pop();
        expansions++;
        if (st.total === 0) return st.g;
        if (st.depth > 120) continue;
        // Pick violated line with smallest cost (rows first on ties).
        let pickIsRow = true;
        let pickIdx = -1;
        let pickCost = Infinity;
        for (let y = 0; y < H; y++) {
          if (st.rowCosts[y] > 0 && st.rowCosts[y] < pickCost) {
            pickCost = st.rowCosts[y]; pickIsRow = true; pickIdx = y;
          }
        }
        for (let x = 0; x < W; x++) {
          if (st.colCosts[x] > 0 && st.colCosts[x] < pickCost) {
            pickCost = st.colCosts[x]; pickIsRow = false; pickIdx = x;
          }
        }
        if (pickIdx < 0) continue;
        const line = pickIsRow ? rowLines[pickIdx] : colLines[pickIdx];
        const lineCells = new Int8Array(line.n);
        for (let i = 0; i < line.n; i++) {
          lineCells[i] = pickIsRow ? st.g[pickIdx * W + i] : st.g[i * W + pickIdx];
        }
        const placements = nearPlacements(line, lineCells, pickCost, 300);
        // Candidate flip cells: union of cells differing in minimal placements.
        const candSet = new Set();
        for (const { pl } of placements) {
          for (let i = 0; i < line.n; i++) if (pl[i] !== lineCells[i]) candSet.add(i);
        }
        const cand = [...candSet].sort((a, b) => a - b);
        for (const i of cand) {
          const pos = pickIsRow ? pickIdx * W + i : i * W + pickIdx;
          if (root[pos] !== UNKNOWN) continue;
          const ng = Int8Array.from(st.g);
          ng[pos] = ng[pos] === FILLED ? EMPTY : FILLED;
          const nflips = st.flips + (ng[pos] !== g0[pos] ? 1 : -1);
          if (nflips > flipCap || nflips < 0) continue;
          const nRow = Int32Array.from(st.rowCosts);
          const nCol = Int32Array.from(st.colCosts);
          let ntotal = st.total;
          // Recompute the two lines through the flipped cell.
          const y = (pos / W) | 0;
          const x = pos % W;
          for (let xx = 0; xx < W; xx++) cells[xx] = ng[y * W + xx];
          const nrc = lineMinCost(cells.subarray(0, W), rowLines[y], ctx);
          ntotal += nrc - nRow[y];
          nRow[y] = nrc;
          for (let yy = 0; yy < H; yy++) cells[yy] = ng[yy * W + x];
          const ncc = lineMinCost(cells.subarray(0, H), colLines[x], ctx);
          ntotal += ncc - nCol[x];
          nCol[x] = ncc;
          if (ntotal > maxTotal) continue;
          const h = hashOf(ng);
          if (visited.has(h)) continue;
          visited.add(h);
          push({ g: ng, rowCosts: nRow, colCosts: nCol, total: ntotal, flips: nflips, depth: st.depth + 1 });
          if (ctx.lineSolves >= workLimit) break;
        }
      }
      return null;
    }

    function walkSat(g0, workLimit) {
      const cells = new Int8Array(Math.max(W, H));
      const cF = new Float64Array(Math.max(W, H));
      const cE = new Float64Array(Math.max(W, H));
      const pF = new Float64Array(Math.max(W, H));
      const pE = new Float64Array(Math.max(W, H));
      let seed = 246813579;
      function rnd() {
        seed = (seed * 1103515245 + 12345) & 0x7fffffff;
        return seed / 0x80000000;
      }
      let g = Int8Array.from(g0);
      let state = gridCosts(g);
      if (state.total === 0) return g;
      let bestTotal = state.total;
      let bestG = Int8Array.from(g);
      let sinceBest = 0;
      const perpNew = new Float64Array(Math.max(W, H));
      const lineNew = new Float64Array(Math.max(W, H));
      let steps = 0;
      while (ctx.lineSolves < workLimit && steps < 200000) {
        steps++;
        // Collect violated lines.
        const viol = [];
        for (let y = 0; y < H; y++) if (state.rowCosts[y] > 0) viol.push(y * 2);
        for (let x = 0; x < W; x++) if (state.colCosts[x] > 0) viol.push(x * 2 + 1);
        if (viol.length === 0) return g;
        const pick = viol[Math.floor(rnd() * viol.length)];
        const isRow = pick % 2 === 0;
        const idx = (pick / 2) | 0;
        const line = isRow ? rowLines[idx] : colLines[idx];
        const lineCost = isRow ? state.rowCosts[idx] : state.colCosts[idx];
        for (let i = 0; i < line.n; i++) cells[i] = isRow ? g[idx * W + i] : g[i * W + idx];
        lineCostMarginals(cells.subarray(0, line.n), line, cF, cE, ctx);
        for (let i = 0; i < line.n; i++) {
          lineNew[i] = cells[i] === FILLED ? cE[i] : cF[i];
          // Perpendicular line marginal at this cell.
          if (isRow) {
            for (let yy = 0; yy < H; yy++) cells[yy] = g[yy * W + i];
            lineCostMarginals(cells.subarray(0, H), colLines[i], pF, pE, ctx);
            perpNew[i] = g[idx * W + i] === FILLED ? pE[idx] : pF[idx];
          } else {
            for (let xx = 0; xx < W; xx++) cells[xx] = g[i * W + xx];
            lineCostMarginals(cells.subarray(0, W), rowLines[i], pF, pE, ctx);
            perpNew[i] = g[i * W + idx] === FILLED ? pE[idx] : pF[idx];
          }
          if (ctx.lineSolves >= workLimit) break;
        }
        // Choose flip cell.
        let chosen = -1;
        const candIdx = [];
        for (let i = 0; i < line.n; i++) {
          const pos = isRow ? idx * W + i : i * W + idx;
          if (root[pos] === UNKNOWN) candIdx.push(i);
        }
        if (candIdx.length === 0) continue;
        if (rnd() < 0.18) {
          chosen = candIdx[Math.floor(rnd() * candIdx.length)];
        } else {
          let bestDelta = Infinity;
          const ties = [];
          for (const i of candIdx) {
            const perpCost = isRow ? state.colCosts[i] : state.rowCosts[i];
            const delta = (lineNew[i] - lineCost) + (perpNew[i] - perpCost);
            if (delta < bestDelta) { bestDelta = delta; ties.length = 0; ties.push(i); }
            else if (delta === bestDelta) ties.push(i);
          }
          chosen = ties[Math.floor(rnd() * ties.length)];
        }
        const pos = isRow ? idx * W + chosen : chosen * W + idx;
        const perpCost = isRow ? state.colCosts[chosen] : state.rowCosts[chosen];
        const delta = (lineNew[chosen] - lineCost) + (perpNew[chosen] - perpCost);
        g[pos] = g[pos] === FILLED ? EMPTY : FILLED;
        if (isRow) {
          state.rowCosts[idx] = lineNew[chosen];
          state.colCosts[chosen] = perpNew[chosen];
        } else {
          state.colCosts[idx] = lineNew[chosen];
          state.rowCosts[chosen] = perpNew[chosen];
        }
        state.total += delta;
        if (state.total === 0) return g;
        if (state.total < bestTotal) {
          bestTotal = state.total;
          bestG = Int8Array.from(g);
          sinceBest = 0;
        } else {
          sinceBest++;
        }
        if (sinceBest > 500) {
          g = Int8Array.from(bestG);
          for (let f = 0; f < 12; f++) {
            const p = Math.floor(rnd() * area);
            if (root[p] === UNKNOWN) g[p] = g[p] === FILLED ? EMPTY : FILLED;
          }
          state = gridCosts(g);
          sinceBest = 0;
        }
      }
      void bestG;
      void bestTotal;
      return null;
    }

    const lsBudget = Math.floor(ctx.budget * 0.22);
    let bestGrid = null;
    let bestCost = Infinity;
    let seed = 987654321;
    function rnd() {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed / 0x80000000;
    }
    for (let restart = 0; restart < 60; restart++) {
      if (ctx.lineSolves >= lsBudget) break;
      let g = (restart > 0 && bestGrid) ? Int8Array.from(bestGrid) : buildFromBeliefs();
      if (restart > 0) {
        const flips = Math.min(70, 6 + restart * 4);
        for (let f = 0; f < flips; f++) {
          const pos = Math.floor(rnd() * area);
          if (root[pos] === UNKNOWN) g[pos] = g[pos] === FILLED ? EMPTY : FILLED;
        }
        // Project back to row-satisfying placements closest to g.
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const pos = y * W + x;
            knownRow[x] = root[pos];
            costF[x] = g[pos] === FILLED ? 0 : 1;
            costE[x] = g[pos] === EMPTY ? 0 : 1;
          }
          const pl = bestPlacement(rowLines[y], costF, costE, knownRow, ctx);
          if (pl) for (let x = 0; x < W; x++) g[y * W + x] = pl[x];
        }
      }
      const state = gridCosts(g);
      state.equalLeft = 40;
      for (let sw = 0; sw < 80; sw++) {
        if (state.total === 0) break;
        if (ctx.lineSolves >= lsBudget) break;
        const improved = sweep(g, state);
        if (!improved) break;
      }
      if (state.total < bestCost) {
        bestCost = state.total;
        bestGrid = Int8Array.from(g);
      }
      if (state.total === 0) return g;
    }
    if (bestGrid) {
      guideGrid = bestGrid;
      const fixed = walkSat(bestGrid, Math.floor(ctx.budget * 0.25));
      if (fixed) return fixed;
    }
    void bestCost;
    void repair;
    return null;
  }

  function nearGuidePlacements(grid, isRow, idx, line, extra, cap) {
    ctx.lineSolves++;
    const { n, S, emptyNext, filledNext, accept } = line;
    ensureScratch(n, S);
    extractLine(grid, W, isRow, idx, n);
    const known = Int8Array.from(valsBuf.subarray(0, n));
    const guide = new Int8Array(n);
    for (let i = 0; i < n; i++) guide[i] = isRow ? guideGrid[idx * W + i] : guideGrid[i * W + idx];
    const INF = 1e9;
    cntBBuf.fill(INF, 0, (n + 1) * S);
    const lastBase = n * S;
    for (let s = 0; s < S; s++) cntBBuf[lastBase + s] = accept[s] ? 0 : INF;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S;
      const nb = (i + 1) * S;
      const cf = guide[i] === FILLED ? 0 : 1;
      const ce = guide[i] === EMPTY ? 0 : 1;
      for (let s = 0; s < S; s++) {
        let best = INF;
        if (known[i] !== EMPTY) {
          const nf = filledNext[s];
          if (nf >= 0 && cntBBuf[nb + nf] < INF) best = Math.min(best, cf + cntBBuf[nb + nf]);
        }
        if (known[i] !== FILLED) {
          const ne = emptyNext[s];
          if (ne >= 0 && cntBBuf[nb + ne] < INF) best = Math.min(best, ce + cntBBuf[nb + ne]);
        }
        cntBBuf[base + s] = best;
      }
    }
    const minCost = cntBBuf[0];
    if (minCost >= INF) return [];
    const limit = minCost + extra;
    const savedB = Float64Array.from(cntBBuf.subarray(0, (n + 1) * S));
    const results = [];
    const cur = new Int8Array(n);
    function walk(i, s, cost) {
      if (results.length >= cap) return;
      if (cost + savedB[i * S + s] > limit) return;
      if (i === n) {
        if (accept[s]) results.push({ pl: Int8Array.from(cur), dist: cost, order: results.length });
        return;
      }
      const choices = guide[i] === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const ch of choices) {
        if (ch === FILLED && known[i] === EMPTY) continue;
        if (ch === EMPTY && known[i] === FILLED) continue;
        const ns = ch === FILLED ? filledNext[s] : emptyNext[s];
        if (ns < 0) continue;
        const nc = cost + (ch === guide[i] ? 0 : 1);
        if (nc + savedB[(i + 1) * S + ns] > limit) continue;
        cur[i] = ch;
        walk(i + 1, ns, nc);
        if (results.length >= cap) return;
      }
    }
    walk(0, 0, 0);
    results.sort((a, b) => (a.dist - b.dist) || (a.order - b.order));
    return results;
  }

  // Block start distributions for a line: returns array per block of
  // {starts: Float64Array(n) counts (approx), total}.
  function startDistributions(grid, isRow, idx, line, lo, hi) {
    ctx.lineSolves += 2;
    const { n, S, emptyNext, filledNext, accept } = line;
    const k = line.clue.length;
    ensureScratch(n, S);
    extractLine(grid, W, isRow, idx, n);
    const cap = 1e15;
    cntFBuf.fill(0, 0, (n + 1) * S);
    seenBuf.fill(0, 0, S);
    cntFBuf[0] = 1;
    actBuf[0] = 0;
    actCnt[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = valsBuf[i];
      const base = i * S;
      const nb = (i + 1) * S;
      const stamp = i + 1;
      let cnt = 0;
      for (let ai = 0; ai < actCnt[i]; ai++) {
        const s = actBuf[base + ai];
        const c = cntFBuf[base + s];
        if (v !== EMPTY && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
          const ns = filledNext[s];
          if (ns >= 0) {
            if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
            const nv = cntFBuf[nb + ns] + c;
            cntFBuf[nb + ns] = nv > cap ? cap : nv;
          }
        }
        if (v !== FILLED) {
          const ns = emptyNext[s];
          if (ns >= 0) {
            if (seenBuf[ns] !== stamp) { seenBuf[ns] = stamp; actBuf[nb + cnt++] = ns; }
            const nv = cntFBuf[nb + ns] + c;
            cntFBuf[nb + ns] = nv > cap ? cap : nv;
          }
        }
      }
      actCnt[i + 1] = cnt;
    }
    const lastBase = n * S;
    for (let ai = 0; ai < actCnt[n]; ai++) {
      const s = actBuf[lastBase + ai];
      cntBBuf[lastBase + s] = accept[s] ? 1 : 0;
    }
    for (let i = n - 1; i >= 0; i--) {
      const v = valsBuf[i];
      const base = i * S;
      const nb = (i + 1) * S;
      for (let ai = 0; ai < actCnt[i]; ai++) {
        const s = actBuf[base + ai];
        let tot = 0;
        if (v !== EMPTY && !(lo && s < k && (i < lo[s] || i > hi[s]))) {
          const ns = filledNext[s];
          if (ns >= 0) tot += cntBBuf[nb + ns];
        }
        if (v !== FILLED) {
          const ns = emptyNext[s];
          if (ns >= 0) tot += cntBBuf[nb + ns];
        }
        cntBBuf[base + s] = tot > cap ? cap : tot;
      }
    }
    const out = [];
    for (let j = 0; j < k; j++) {
      const starts = new Float64Array(n);
      let total = 0;
      const ns = filledNext[j];
      for (let i = 0; i < n; i++) {
        if (lo && (i < lo[j] || i > hi[j])) continue;
        if (valsBuf[i] === EMPTY) continue;
        const c = cntFBuf[i * S + j] * cntBBuf[(i + 1) * S + ns];
        starts[i] = c;
        total += c;
      }
      out.push({ starts, total });
    }
    return out;
  }

  // Shallow copy: inner arrays are shared and must be copied before
  // mutation (boundsSearch copies the one array it changes).
  function copyBounds(b) {
    return {
      rowLo: b.rowLo.slice(),
      rowHi: b.rowHi.slice(),
      colLo: b.colLo.slice(),
      colHi: b.colHi.slice(),
    };
  }

  function boundsSearch(grid, bounds, depth, workLimit, cache) {
    if (ctx.lineSolves >= workLimit) return null;
    const unknown = countUnknown(grid);
    if (unknown === 0) return grid;
    noteBest(grid);
    ctx.lineSolves += 4;
    if (!cache) {
      cache = {
        rowDists: new Array(H).fill(null), colDists: new Array(W).fill(null),
        rowCand: new Array(H).fill(undefined), colCand: new Array(W).fill(undefined),
      };
    }
    function childCacheFor(parentGrid, childGrid, invRow, invCol) {
      const rowDists = cache.rowDists.slice();
      const colDists = cache.colDists.slice();
      const rowCand = cache.rowCand.slice();
      const colCand = cache.colCand.slice();
      if (invRow >= 0) { rowDists[invRow] = null; rowCand[invRow] = undefined; }
      if (invCol >= 0) { colDists[invCol] = null; colCand[invCol] = undefined; }
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (parentGrid[y * W + x] !== childGrid[y * W + x]) {
            rowDists[y] = null; rowCand[y] = undefined;
            colDists[x] = null; colCand[x] = undefined;
          }
        }
      }
      return { rowDists, colDists, rowCand, colCand };
    }
    // Choose branch block with best split.
    let bestScore = -1;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestBlock = -1;
    let bestMedian = -1;
    let bestLeft = 0;
    let bestTotal = 0;
    function lineCandidate(isRow, idx, line, lo, hi) {
      let cand = isRow ? cache.rowCand[idx] : cache.colCand[idx];
      if (cand !== undefined) return cand;
      let dists = isRow ? cache.rowDists[idx] : cache.colDists[idx];
      if (!dists) {
        dists = startDistributions(grid, isRow, idx, line, lo, hi);
        if (isRow) cache.rowDists[idx] = dists; else cache.colDists[idx] = dists;
      }
      cand = null;
      for (let j = 0; j < dists.length; j++) {
        const { starts, total } = dists[j];
        if (total <= 0) continue;
        let minS = -1;
        let maxS = -1;
        for (let i = 0; i < line.n; i++) if (starts[i] > 0) { if (minS < 0) minS = i; maxS = i; }
        if (maxS <= minS) continue;
        let cum = 0;
        let median = minS;
        for (let i = minS; i < maxS; i++) {
          cum += starts[i];
          if (cum >= total / 2) { median = i; break; }
          median = i;
        }
        let left = 0;
        for (let i = 0; i <= median; i++) left += starts[i];
        const imbalance = Math.min(left, total - left) / total;
        const range = maxS - minS;
        const score = imbalance * 1000 + range;
        if (!cand || score > cand.score) {
          cand = { score, block: j, median, left, total };
        }
      }
      if (isRow) cache.rowCand[idx] = cand; else cache.colCand[idx] = cand;
      return cand;
    }
    for (let y = 0; y < H; y++) {
      const cand = lineCandidate(true, y, rowLines[y], bounds.rowLo[y], bounds.rowHi[y]);
      if (cand && cand.score > bestScore) {
        bestScore = cand.score;
        bestIsRow = true;
        bestIdx = y;
        bestBlock = cand.block;
        bestMedian = cand.median;
        bestLeft = cand.left;
        bestTotal = cand.total;
      }
      if (ctx.lineSolves >= workLimit) return null;
    }
    for (let x = 0; x < W; x++) {
      const cand = lineCandidate(false, x, colLines[x], bounds.colLo[x], bounds.colHi[x]);
      if (cand && cand.score > bestScore) {
        bestScore = cand.score;
        bestIsRow = false;
        bestIdx = x;
        bestBlock = cand.block;
        bestMedian = cand.median;
        bestLeft = cand.left;
        bestTotal = cand.total;
      }
      if (ctx.lineSolves >= workLimit) return null;
    }
    if (bestIdx < 0) {
      // No splittable block but unknowns remain: fall back to cell branch
      // on the first unknown cell, guide value first.
      let pos = -1;
      for (let i = 0; i < area; i++) if (grid[i] === UNKNOWN) { pos = i; break; }
      if (pos < 0) return grid;
      const first = guideGrid ? guideGrid[pos] : FILLED;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const val of [first, second]) {
        const copy = Int8Array.from(grid);
        copy[pos] = val;
        const r = propagate(copy, ctx, false, [pos], bounds);
        if (r === 0) continue;
        if (r === 2) return null;
        const childCache = childCacheFor(grid, copy, -1, -1);
        const found = boundsSearch(copy, bounds, depth + 1, workLimit, childCache);
        if (found) return found;
        if (ctx.lineSolves >= workLimit) return null;
      }
      return null;
    }
    const sides = bestLeft >= bestTotal - bestLeft ? [0, 1] : [1, 0];
    for (const side of sides) {
      if (ctx.lineSolves >= workLimit) return null;
      const nb = copyBounds(bounds);
      if (bestIsRow) {
        if (side === 0) {
          nb.rowHi[bestIdx] = Int16Array.from(nb.rowHi[bestIdx]);
          nb.rowHi[bestIdx][bestBlock] = bestMedian;
        } else {
          nb.rowLo[bestIdx] = Int16Array.from(nb.rowLo[bestIdx]);
          nb.rowLo[bestIdx][bestBlock] = bestMedian + 1;
        }
      } else {
        if (side === 0) {
          nb.colHi[bestIdx] = Int16Array.from(nb.colHi[bestIdx]);
          nb.colHi[bestIdx][bestBlock] = bestMedian;
        } else {
          nb.colLo[bestIdx] = Int16Array.from(nb.colLo[bestIdx]);
          nb.colLo[bestIdx][bestBlock] = bestMedian + 1;
        }
      }
      const copy = Int8Array.from(grid);
      const seedPos = bestIsRow ? bestIdx * W : bestIdx;
      const r = propagate(copy, ctx, false, [seedPos], nb);
      if (r === 0) continue;
      if (r === 2) return null;
      const childCache = childCacheFor(grid, copy, bestIsRow ? bestIdx : -1, bestIsRow ? -1 : bestIdx);
      const found = boundsSearch(copy, nb, depth + 1, workLimit, childCache);
      if (found) return found;
    }
    return null;
  }

  function guidedSearch(grid, depth, extra, workLimit) {
    if (ctx.lineSolves >= workLimit) return null;
    const unknown = countUnknown(grid);
    if (unknown === 0) return grid;
    noteBest(grid);
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      const c = countPlacements(grid, W, true, y, rowLines[y], 1000000, ctx);
      if (c > 1 && c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < W; x++) {
      const c = countPlacements(grid, W, false, x, colLines[x], 1000000, ctx);
      if (c > 1 && c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; }
    }
    if (bestIdx < 0) return grid;
    const line = bestIsRow ? rowLines[bestIdx] : colLines[bestIdx];
    let placements;
    if (bestCount <= 250) {
      const all = enumeratePlacements(grid, W, bestIsRow, bestIdx, line, 300, ctx);
      placements = all.map((pl, order) => {
        let dist = 0;
        for (let i = 0; i < line.n; i++) {
          const gv = bestIsRow ? guideGrid[bestIdx * W + i] : guideGrid[i * W + bestIdx];
          if (pl[i] !== gv) dist++;
        }
        return { pl, dist, order };
      });
      placements.sort((a, b) => (a.dist - b.dist) || (a.order - b.order));
    } else {
      placements = nearGuidePlacements(grid, bestIsRow, bestIdx, line, extra, 250);
    }
    for (const { pl } of placements) {
      if (ctx.lineSolves >= workLimit) return null;
      const copy = Int8Array.from(grid);
      const changed = [];
      for (let i = 0; i < line.n; i++) {
        const pos = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
        if (copy[pos] === UNKNOWN) { copy[pos] = pl[i]; changed.push(pos); }
      }
      if (changed.length === 0) continue;
      const r = propagate(copy, ctx, false, changed);
      if (r === 0) continue;
      if (r === 2) return null;
      const found = guidedSearch(copy, depth + 1, extra, workLimit);
      if (found) return found;
    }
    return null;
  }

  const rootUnknown = countUnknown(root);
  if (rootUnknown > 300 && ctx.lineSolves < ctx.budget) {
    const ls = localSearch();
    if (ls) return { grid: ls, used: ctx.lineSolves };
  }
  if (guideGrid && ctx.lineSolves < ctx.budget) {
    const extras = [3, 6, 10];
    for (let ei = 0; ei < extras.length; ei++) {
      const workLimit = Math.min(
        Math.floor(ctx.budget * 0.62),
        ctx.lineSolves + Math.floor(ctx.budget * 0.16),
      );
      const found = guidedSearch(Int8Array.from(root), 0, extras[ei], workLimit);
      if (found) return { grid: found, used: ctx.lineSolves };
      if (ctx.lineSolves >= ctx.budget) break;
    }
  }
  if (rootUnknown > 300 && ctx.lineSolves < ctx.budget) {
    const initBounds = {
      rowLo: rowClues.map((c) => new Int16Array(c.length).fill(0)),
      rowHi: rowClues.map((c) => new Int16Array(c.length).fill(W)),
      colLo: colClues.map((c) => new Int16Array(c.length).fill(0)),
      colHi: colClues.map((c) => new Int16Array(c.length).fill(H)),
    };
    const bfound = boundsSearch(Int8Array.from(root), initBounds, 0, Math.floor(ctx.budget * 0.86));
    if (bfound) return { grid: bfound, used: ctx.lineSolves };
  }
  if (guideGrid && ctx.lineSolves < ctx.budget) {
    const found = guidedSearch(Int8Array.from(root), 0, 16, ctx.budget);
    if (found) return { grid: found, used: ctx.lineSolves };
  }
  const solved = search(root, 0);
  return { grid: solved || best, used: ctx.lineSolves };
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (l) => (l === '0' ? [] : l.split(/\s+/).map(Number));
  const rows = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids = [];
  try {
    ids = readdirSync(inputDir).filter((name) => {
      try { return statSync(join(inputDir, name)).isDirectory(); } catch { return false; }
    }).sort();
  } catch {
    ids = [];
  }
  const puzzles = [];
  for (const id of ids) {
    let parsed = null;
    try {
      parsed = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    } catch {
      parsed = null;
    }
    puzzles.push({ id, parsed, area: parsed ? parsed.W * parsed.H : 0 });
  }
  // Solve smaller puzzles first (deterministic: area, then id).
  const order = [...puzzles].sort((a, b) => (a.area - b.area) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const TOTAL_BUDGET = 500000;
  let used = 0;
  const results = new Map();
  for (let oi = 0; oi < order.length; oi++) {
    const item = order[oi];
    const remainingCount = order.length - oi - 1;
    let cap;
    if (item.area <= 700) cap = 40000;
    else if (item.area <= 1500) cap = 70000;
    else if (item.area <= 2500) cap = 105000;
    else cap = 130000;
    let budget = Math.min(cap, TOTAL_BUDGET - used - 45000 * remainingCount);
    if (budget < 20000) budget = Math.max(5000, TOTAL_BUDGET - used);
    if (budget < 0) budget = 0;
    let grid = null;
    if (item.parsed && budget > 0) {
      const res = solvePuzzle(item.parsed.W, item.parsed.H, item.parsed.rows, item.parsed.cols, budget);
      grid = res.grid;
      used += res.used;
    }
    results.set(item.id, { parsed: item.parsed, grid });
  }

  for (const id of ids) {
    const { parsed, grid } = results.get(id);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    let text = '';
    if (parsed) {
      const { W, H } = parsed;
      const lines = [];
      for (let y = 0; y < H; y++) {
        let line = '';
        for (let x = 0; x < W; x++) {
          line += grid && grid[y * W + x] === FILLED ? '#' : '.';
        }
        lines.push(line);
      }
      text = lines.join('\n') + '\n';
    }
    writeFileSync(join(outDir, 'solution.txt'), text);
  }
}

main();
