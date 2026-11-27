// Dedicated Web Worker: 16-bit counting back-to-front depth sorter for full-scene 3DGS + HD tiles.
const chunks = new Map();

let cap = 0;
let depths = new Float32Array(0);
let validIdx = new Uint32Array(0);
const counts = new Int32Array(65536);
const offsets = new Int32Array(65536);

function ensureCap(n) {
  if (n <= cap) return;
  cap = Math.max(n, Math.ceil(cap * 1.5), 1048576);
  depths = new Float32Array(cap);
  validIdx = new Uint32Array(cap);
}

function sortRangeList(posDz, ranges, r0, r1, r2, r3, pv, useFrustum, globalCanopyCut, maxDist) {
  let totalPossible = 0;
  for (let s = 0; s < ranges.length; s++) {
    totalPossible += ranges[s][1] - ranges[s][0];
  }
  ensureCap(totalPossible);

  let m = 0;
  let minD = 1e30;
  let maxD = 0.0;

  const pv0 = pv ? pv[0] : 0, pv4 = pv ? pv[4] : 0, pv8 = pv ? pv[8] : 0, pv12 = pv ? pv[12] : 0;
  const pv1 = pv ? pv[1] : 0, pv5 = pv ? pv[5] : 0, pv9 = pv ? pv[9] : 0, pv13 = pv ? pv[13] : 0;
  const pv3 = pv ? pv[3] : 0, pv7 = pv ? pv[7] : 0, pv11 = pv ? pv[11] : 0, pv15 = pv ? pv[15] : 1;

  for (let s = 0; s < ranges.length; s++) {
    const lo = ranges[s][0];
    const hi = ranges[s][1];
    for (let i = lo; i < hi; i++) {
      const base = i << 2;
      if (posDz[base + 3] > globalCanopyCut) continue;
      const x = posDz[base];
      const y = posDz[base + 1];
      const z = posDz[base + 2];
      const d = -(r0 * x + r1 * y + r2 * z + r3);
      if (d <= 0.12 || d >= maxDist) continue;

      if (useFrustum) {
        const cw = pv3 * x + pv7 * y + pv11 * z + pv15;
        const lim = 1.65 * cw + 4.0;
        const cx = pv0 * x + pv4 * y + pv8 * z + pv12;
        if (cx < -lim || cx > lim) continue;
        const cy = pv1 * x + pv5 * y + pv9 * z + pv13;
        if (cy < -lim || cy > lim) continue;
      }

      depths[m] = d;
      validIdx[m] = i;
      m++;
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }
  }

  if (m === 0) {
    return new Uint32Array(0);
  }

  counts.fill(0);
  const inv = 65534.0 / Math.max(maxD - minD, 1e-3);
  for (let k = 0; k < m; k++) {
    const b = 65534 - (((depths[k] - minD) * inv) | 0);
    counts[b]++;
  }

  offsets[0] = 0;
  for (let b = 0; b < 65535; b++) {
    offsets[b + 1] = offsets[b] + counts[b];
  }

  const out = new Uint32Array(m);
  for (let k = 0; k < m; k++) {
    const b = 65534 - (((depths[k] - minD) * inv) | 0);
    out[offsets[b]++] = validIdx[k];
  }
  return out;
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'register') {
    chunks.set(msg.key, {
      count: msg.posDz.length >>> 2,
      posDz: msg.posDz,
      tileRanges: msg.tileRanges || null,
    });
    self.postMessage({ type: 'registered', key: msg.key });
    return;
  }

  if (msg.type === 'sort') {
    const [r0, r1, r2, r3] = msg.viewRow2;
    const pv = msg.projView || null;
    const globalCanopyCut = msg.globalCanopyCut ?? 1e9;
    const defaultMaxDist = msg.maxDist || 1800.0;
    const results = [];
    const transfers = [];

    for (const job of msg.jobs) {
      const entry = chunks.get(job.key);
      if (!entry) continue;
      let ranges;
      if (entry.tileRanges && job.excludeTiles && job.excludeTiles.length > 0) {
        const ex = new Set(job.excludeTiles);
        ranges = [];
        for (let t = 0; t < entry.tileRanges.length; t++) {
          if (!ex.has(t)) {
            const rg = entry.tileRanges[t];
            if (rg[1] > rg[0]) ranges.push(rg);
          }
        }
      } else {
        ranges = [[0, entry.count]];
      }
      const jobMaxDist = job.maxDist || defaultMaxDist;
      const useFrustum = Boolean(pv) && job.frustum !== false;
      const jobCanopyCut = job.ignoreCanopy ? 1e9 : globalCanopyCut;
      const sorted = sortRangeList(
        entry.posDz, ranges, r0, r1, r2, r3, pv, useFrustum, jobCanopyCut, jobMaxDist
      );
      results.push({ key: job.key, indices: sorted, count: sorted.length });
      transfers.push(sorted.buffer);
    }

    self.postMessage({ type: 'sorted', seq: msg.seq, results }, transfers);
  }
};
