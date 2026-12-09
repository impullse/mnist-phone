function decodeB64(s, Type) {
  const bin = atob(s);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Type(bytes.buffer);
}

function requantize(acc, mult, shift) {
  const a = BigInt(acc);
  let leftShift = shift > 0 ? shift : 0;
  let rightShift = shift > 0 ? 0 : -shift;
  const x = a * (1n << BigInt(leftShift));
  const ab = x * BigInt(mult);
  const nudge = ab >= 0n ? (1n << 30n) : (1n - (1n << 30n));
  let high = (ab + nudge) / (1n << 31n);
  let v = Number(high);
  if (rightShift > 0) {
    const mask = (1 << rightShift) - 1;
    const remainder = v & mask;
    let threshold = mask >> 1;
    if (v < 0) threshold += 1;
    v = (v >> rightShift) + (remainder > threshold ? 1 : 0);
  }
  return v;
}

class CnnInt8 {
  constructor(model) {
    this.m = model;
    for (const name of ['conv1', 'conv2', 'fc']) {
      const l = model[name];
      l.W = decodeB64(l.w, Int8Array);
      l.B = decodeB64(l.b, Int32Array);
    }
  }

  conv(input, H, W, C, layer) {
    const [OC, KH, KW, IC] = layer.wshape;
    const out = new Int8Array(H * W * OC);
    const inOffset = 128;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        for (let oc = 0; oc < OC; oc++) {
          let acc = 0;
          for (let ky = 0; ky < KH; ky++) {
            const iy = y + ky - 1;
            if (iy < 0 || iy >= H) continue;
            for (let kx = 0; kx < KW; kx++) {
              const ix = x + kx - 1;
              if (ix < 0 || ix >= W) continue;
              const inBase = (iy * W + ix) * C;
              const wBase = ((oc * KH + ky) * KW + kx) * IC;
              for (let ic = 0; ic < IC; ic++) {
                acc += (input[inBase + ic] + inOffset) * layer.W[wBase + ic];
              }
            }
          }
          acc += layer.B[oc];
          let v = requantize(acc, layer.mult[oc], layer.shift[oc]) + layer.ozp;
          if (v < -128) v = -128;
          if (v > 127) v = 127;
          out[(y * W + x) * OC + oc] = v;
        }
      }
    }
    return out;
  }

  maxpool(input, H, W, C) {
    const OH = H / 2, OW = W / 2;
    const out = new Int8Array(OH * OW * C);
    for (let y = 0; y < OH; y++) {
      for (let x = 0; x < OW; x++) {
        for (let c = 0; c < C; c++) {
          let best = -128;
          for (let dy = 0; dy < 2; dy++) {
            for (let dx = 0; dx < 2; dx++) {
              const v = input[((y * 2 + dy) * W + (x * 2 + dx)) * C + c];
              if (v > best) best = v;
            }
          }
          out[(y * OW + x) * C + c] = best;
        }
      }
    }
    return out;
  }

  dense(input, layer) {
    const [N, K] = layer.wshape;
    const out = new Int8Array(N);
    for (let n = 0; n < N; n++) {
      let acc = 0;
      for (let k = 0; k < K; k++) {
        acc += (input[k] + 128) * layer.W[n * K + k];
      }
      acc += layer.B[n];
      let v = requantize(acc, layer.mult[n], layer.shift[n]) + layer.ozp;
      if (v < -128) v = -128;
      if (v > 127) v = 127;
      out[n] = v;
    }
    return out;
  }

  run(pixels) {
    const x = new Int8Array(784);
    for (let i = 0; i < 784; i++) x[i] = pixels[i] - 128;
    const c1 = this.conv(x, 28, 28, 1, this.m.conv1);
    const p1 = this.maxpool(c1, 28, 28, 16);
    const c2 = this.conv(p1, 14, 14, 16, this.m.conv2);
    const p2 = this.maxpool(c2, 14, 14, 32);
    const logits = this.dense(p2, this.m.fc);
    const scale = this.m.fc.oscale, zp = this.m.fc.ozp;
    let maxv = -Infinity;
    const real = [];
    for (let i = 0; i < 10; i++) { real.push((logits[i] - zp) * scale); if (real[i] > maxv) maxv = real[i]; }
    let sum = 0;
    const e = real.map(v => { const t = Math.exp(v - maxv); sum += t; return t; });
    const probs = e.map(v => Math.round(v / sum * 256) / 256);
    let best = 0;
    for (let i = 1; i < 10; i++) if (logits[i] > logits[best]) best = i;
    return { logits, probs, best };
  }
}

if (typeof module !== 'undefined') module.exports = { CnnInt8 };
