const PhotoPreproc = (() => {
  const WORK = 320;

  function toGray(rgba, w, h) {
    const scale = Math.min(1, WORK / Math.max(w, h));
    const W = Math.max(1, Math.round(w * scale)), H = Math.max(1, Math.round(h * scale));
    const sum = new Float64Array(W * H), cnt = new Uint32Array(W * H);
    for (let y = 0; y < h; y++) {
      const ty = Math.min(H - 1, Math.floor(y * H / h));
      for (let x = 0; x < w; x++) {
        const tx = Math.min(W - 1, Math.floor(x * W / w));
        const i = (y * w + x) * 4, t = ty * W + tx;
        sum[t] += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
        cnt[t]++;
      }
    }
    const g = new Float32Array(W * H);
    for (let i = 0; i < g.length; i++) g[i] = sum[i] / cnt[i];
    return { g, W, H, scale: W / w };
  }

  function filter1d(src, W, H, r, horizontal, isMax) {
    const out = new Float32Array(W * H);
    const n = horizontal ? W : H, m = horizontal ? H : W;
    for (let j = 0; j < m; j++) {
      for (let i = 0; i < n; i++) {
        let best = isMax ? -Infinity : Infinity;
        const a = Math.max(0, i - r), b = Math.min(n - 1, i + r);
        for (let k = a; k <= b; k++) {
          const v = horizontal ? src[j * W + k] : src[k * W + j];
          if (isMax ? v > best : v < best) best = v;
        }
        out[horizontal ? j * W + i : i * W + j] = best;
      }
    }
    return out;
  }

  function rankFilter(src, W, H, r, isMax) {
    return filter1d(filter1d(src, W, H, r, true, isMax), W, H, r, false, isMax);
  }

  function boxBlur(src, W, H, r) {
    let a = src;
    for (const horizontal of [true, false]) {
      const out = new Float32Array(W * H);
      const n = horizontal ? W : H, m = horizontal ? H : W;
      for (let j = 0; j < m; j++) {
        let s = 0, c = 0;
        const at = k => horizontal ? a[j * W + k] : a[k * W + j];
        for (let k = 0; k <= Math.min(n - 1, r); k++) { s += at(k); c++; }
        for (let i = 0; i < n; i++) {
          out[horizontal ? j * W + i : i * W + j] = s / c;
          const add = i + r + 1, rem = i - r;
          if (add < n) { s += at(add); c++; }
          if (rem >= 0) { s -= at(rem); c--; }
        }
      }
      a = out;
    }
    return a;
  }

  function otsu(values, mask) {
    const hist = new Float64Array(256);
    let total = 0;
    for (let i = 0; i < values.length; i++) {
      if (mask && !mask[i]) continue;
      hist[Math.max(0, Math.min(255, Math.round(values[i] * 255)))]++;
      total++;
    }
    let sumAll = 0;
    for (let i = 0; i < 256; i++) sumAll += i * hist[i];
    let wB = 0, sumB = 0, best = 0, th = 0;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (!wB) continue;
      const wF = total - wB;
      if (!wF) break;
      sumB += t * hist[t];
      const mB = sumB / wB, mF = (sumAll - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > best) { best = between; th = t; }
    }
    return th / 255;
  }

  function components(bin, W, H) {
    const lab = new Int32Array(W * H).fill(-1);
    const comps = [];
    const stack = new Int32Array(W * H);
    for (let s = 0; s < W * H; s++) {
      if (!bin[s] || lab[s] >= 0) continue;
      const c = { id: comps.length, area: 0, x0: W, y0: H, x1: -1, y1: -1, sx: 0, sy: 0, border: false };
      let sp = 0;
      stack[sp++] = s;
      lab[s] = c.id;
      while (sp) {
        const p = stack[--sp], x = p % W, y = (p - x) / W;
        c.area++; c.sx += x; c.sy += y;
        if (x < c.x0) c.x0 = x; if (x > c.x1) c.x1 = x;
        if (y < c.y0) c.y0 = y; if (y > c.y1) c.y1 = y;
        if (x === 0 || y === 0 || x === W - 1 || y === H - 1) c.border = true;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
          const q = ny * W + nx;
          if (bin[q] && lab[q] < 0) { lab[q] = c.id; stack[sp++] = q; }
        }
      }
      c.cx = c.sx / c.area; c.cy = c.sy / c.area;
      c.w = c.x1 - c.x0 + 1; c.h = c.y1 - c.y0 + 1;
      comps.push(c);
    }
    return { lab, comps };
  }

  function strokeWidth(bin, W, H, x0, y0, x1, y1) {
    let area = 0, edge = 0;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const i = y * W + x;
      if (!bin[i]) continue;
      area++;
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1 || !bin[i - 1] || !bin[i + 1] || !bin[i - W] || !bin[i + W]) edge++;
    }
    return edge ? 2 * area / edge : 1;
  }

  function process(rgba, w, h, opts = {}) {
    const { g, W, H, scale } = toGray(rgba, w, h);
    let invert = opts.invert;
    if (invert === undefined || invert === 'auto') {
      const sorted = Float32Array.from(g).sort();
      invert = sorted[sorted.length >> 1] < 90;
    }
    const src = invert ? g.map(v => 255 - v) : g;

    const r = Math.max(4, Math.round(Math.max(W, H) / 22));
    const bg = boxBlur(rankFilter(rankFilter(src, W, H, r, true), W, H, r, false), W, H, r);
    const rel = new Float32Array(W * H);
    for (let i = 0; i < rel.length; i++) rel[i] = Math.max(0, Math.min(1, (bg[i] - src[i]) / Math.max(bg[i], 25)));

    const t = Math.max(0.2, Math.min(0.6, otsu(rel) * 0.9));
    const bin = new Uint8Array(W * H);
    for (let i = 0; i < bin.length; i++) bin[i] = rel[i] >= t ? 1 : 0;

    const joinR = Math.max(1, Math.round(Math.max(W, H) / 160));
    const binJ = rankFilter(Float32Array.from(bin), W, H, joinR, true);
    const { lab, comps } = components(binJ, W, H);
    const fx = (opts.focus ? opts.focus[0] : 0.5) * W, fy = (opts.focus ? opts.focus[1] : 0.5) * H;
    const diag = Math.hypot(W, H);
    const minArea = W * H * 0.0004;
    const cands = comps.filter(c => {
      if (c.area < minArea) return false;
      if (c.border && c.area > W * H * 0.02) return false;
      if (c.border && !opts.focus) return false;
      if (c.w > W * 0.5 && c.h < c.w * 0.08) return false;
      if (c.h > H * 0.5 && c.w < c.h * 0.08) return false;
      if (c.area > W * H * 0.25) return false;
      return true;
    });
    if (!cands.length) return { found: false, invert, threshold: t };

    for (const c of cands) {
      const d = Math.hypot(c.cx - fx, c.cy - fy) / diag;
      const fill = c.area / (c.w * c.h);
      c.score = Math.sqrt(c.area) * Math.pow(Math.max(0.05, 1 - 2.2 * d), 2) * (fill > 0.7 ? 0.3 : 1);
    }
    cands.sort((a, b) => b.score - a.score);
    const main = cands[0];
    const chosen = new Set([main.id]);
    let box = { x0: main.x0, y0: main.y0, x1: main.x1, y1: main.y1 };
    for (let pass = 0; pass < 2; pass++) {
      const bw = box.x1 - box.x0 + 1, bh = box.y1 - box.y0 + 1, m = 0.5 * Math.max(bw, bh);
      for (const c of cands) {
        if (chosen.has(c.id) || c.area < main.area * 0.03) continue;
        if (c.x1 < box.x0 - m || c.x0 > box.x1 + m || c.y1 < box.y0 - m || c.y0 > box.y1 + m) continue;
        const nx0 = Math.min(box.x0, c.x0), nx1 = Math.max(box.x1, c.x1), ny0 = Math.min(box.y0, c.y0), ny1 = Math.max(box.y1, c.y1);
        if (Math.max(nx1 - nx0, ny1 - ny0) > 1.9 * Math.max(bw, bh)) continue;
        chosen.add(c.id);
        box = { x0: nx0, y0: ny0, x1: nx1, y1: ny1 };
      }
    }

    const pad = 2;
    const X0 = Math.max(0, box.x0 - pad), Y0 = Math.max(0, box.y0 - pad);
    const X1 = Math.min(W - 1, box.x1 + pad), Y1 = Math.min(H - 1, box.y1 + pad);
    const cw = X1 - X0 + 1, ch = Y1 - Y0 + 1;
    const keep = new Uint8Array(W * H);
    for (let y = Y0; y <= Y1; y++) for (let x = X0; x <= X1; x++) {
      const i = y * W + x;
      if (bin[i] && lab[i] >= 0 && chosen.has(lab[i])) keep[i] = 1;
    }
    const near = rankFilter(Float32Array.from(keep), W, H, 1, true);

    let peak = 0;
    for (let i = 0; i < keep.length; i++) if (keep[i] && rel[i] > peak) peak = rel[i];
    const lo = t * 0.5, hi = Math.max(lo + 0.05, Math.min(peak, t + (peak - t) * 0.5));
    const crop = new Float32Array(cw * ch);
    const cbin = new Uint8Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const i = (y + Y0) * W + (x + X0);
      if (!near[i]) continue;
      crop[y * cw + x] = Math.max(0, Math.min(1, (rel[i] - lo) / (hi - lo)));
      cbin[y * cw + x] = keep[i];
    }

    const L = Math.max(cw, ch);
    const sw = strokeWidth(cbin, cw, ch, 0, 0, cw - 1, ch - 1);
    const target = 2.4 * L / 20;
    let soft = crop;
    if (sw < target * 0.8) {
      const rad = Math.min(Math.round(L / 12), Math.max(1, Math.round((target - sw) / 2)));
      soft = boxBlur(rankFilter(crop, cw, ch, rad, true), cw, ch, Math.max(1, Math.round(rad / 2)));
    } else if (sw > target * 1.6) {
      const rad = Math.max(1, Math.round((sw - target) / 3));
      soft = rankFilter(crop, cw, ch, rad, false);
    }

    const k = 20 / L, dw = cw * k, dh = ch * k;
    const ox = (28 - dw) / 2, oy = (28 - dh) / 2;
    const n = Math.max(2, Math.min(8, Math.ceil(1 / k)));
    const bil = (x, y) => {
      if (x < 0 || y < 0 || x > cw - 1 || y > ch - 1) return 0;
      const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(cw - 1, x0 + 1), y1 = Math.min(ch - 1, y0 + 1);
      const fx = x - x0, fy = y - y0;
      return (soft[y0 * cw + x0] * (1 - fx) + soft[y0 * cw + x1] * fx) * (1 - fy) + (soft[y1 * cw + x0] * (1 - fx) + soft[y1 * cw + x1] * fx) * fy;
    };
    const img = new Float32Array(784);
    for (let ty = 0; ty < 28; ty++) for (let tx = 0; tx < 28; tx++) {
      let acc = 0;
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        acc += bil((tx + (i + 0.5) / n - ox) / k - 0.5, (ty + (j + 0.5) / n - oy) / k - 0.5);
      }
      img[ty * 28 + tx] = acc / (n * n);
    }

    let s = 0, mx = 0, my = 0;
    for (let i = 0; i < 784; i++) { s += img[i]; mx += img[i] * (i % 28); my += img[i] * Math.floor(i / 28); }
    const dx = s ? Math.round(14 - mx / s) : 0, dy = s ? Math.round(14 - my / s) : 0;
    const sorted = Array.from(img).filter(v => v > 0.02).sort((a, b) => a - b);
    const top = sorted.length ? sorted[Math.floor(sorted.length * 0.9)] : 1;
    const gain = top > 0 ? 1 / top : 1;
    const out = new Uint8Array(784);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
      const sx = x - dx, sy = y - dy;
      if (sx < 0 || sy < 0 || sx > 27 || sy > 27) continue;
      out[y * 28 + x] = Math.round(255 * Math.min(1, img[sy * 28 + sx] * gain));
    }

    return {
      found: true,
      pixels: out,
      invert,
      threshold: t,
      strokeWidth: sw,
      box: { x: X0 / scale, y: Y0 / scale, w: cw / scale, h: ch / scale }
    };
  }

  return { process };
})();

if (typeof module !== 'undefined') module.exports = PhotoPreproc;
