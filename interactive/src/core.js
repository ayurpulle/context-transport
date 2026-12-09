// Runs the organisms in the browser: state update, Jacobian transport, Fisher-metric effects.
// The numbers are checked against the Python implementation by scripts/check_interactive.mjs.
const CT = (() => {
  const N_OUT = 6;

  function solve(a, b) {
    // Gaussian elimination with partial pivoting; a is n x n (array of rows), b has length n.
    const n = b.length;
    const m = a.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
      [m[c], m[p]] = [m[p], m[c]];
      for (let r = c + 1; r < n; r++) {
        const f = m[r][c] / m[c][c];
        for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = m[r][n];
      for (let k = r + 1; k < n; k++) s -= m[r][k] * x[k];
      x[r] = s / m[r][r];
    }
    return x;
  }

  class Model {
    constructor(spec) {
      Object.assign(this, spec);
      const { d, r } = spec;
      // wb[k][j]: readout of basis vector j at output k.
      this.wb = Array.from({ length: N_OUT }, (_, k) =>
        Array.from({ length: r }, (_, j) => {
          let s = 0;
          for (let i = 0; i < d; i++) s += spec.out_w[k * d + i] * spec.basis[i * r + j];
          return s;
        }));
    }
    apply(tok, x) {
      const { d, w } = this, off = tok * d * d, y = new Array(d);
      for (let i = 0; i < d; i++) {
        let s = 0;
        for (let j = 0; j < d; j++) s += w[off + i * d + j] * x[j];
        y[i] = s;
      }
      return y;
    }
    step(h, tok) {
      const y = this.apply(tok, h);
      if (!this.tanh) return y;
      return y.map((v, i) => Math.tanh(v + this.b[tok * this.d + i]));
    }
    // Jacobian of the step, applied to u; hNext is the state after the step.
    transport(hNext, tok, u) {
      const y = this.apply(tok, u);
      return this.tanh ? y.map((v, i) => (1 - hNext[i] * hNext[i]) * v) : y;
    }
    readout(x, bias) {
      const { d, out_w, out_b } = this, z = new Array(N_OUT);
      for (let k = 0; k < N_OUT; k++) {
        let s = bias ? out_b[k] : 0;
        for (let i = 0; i < d; i++) s += out_w[k * d + i] * x[i];
        z[k] = s;
      }
      return z;
    }
    probs(h) {
      const z = this.readout(h, true), m = Math.max(...z);
      const e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / s);
    }
    // Effect of adding a small vector u at state h: its squared Fisher norm (twice the KL per unit scale squared)
    // and the first-order change in each output probability.
    effect(h, u) {
      const p = this.probs(h), z = this.readout(u, false);
      const mean = p.reduce((a, pk, k) => a + pk * z[k], 0);
      const strength = p.reduce((a, pk, k) => a + pk * z[k] * z[k], 0) - mean * mean;
      return { strength, dp: p.map((pk, k) => pk * (z[k] - mean)) };
    }
    // Natural gradient toward output `target`, restricted to the test subspace D, at unit Fisher norm.
    fit(h, target) {
      const { d, r, wb, basis } = this, p = this.probs(h);
      const pw = Array.from({ length: r }, (_, j) => p.reduce((a, pk, k) => a + pk * wb[k][j], 0));
      const a = Array.from({ length: r }, (_, i) => Array.from({ length: r }, (_, j) =>
        p.reduce((s, pk, k) => s + pk * wb[k][i] * wb[k][j], 0) - pw[i] * pw[j]));
      const g = Array.from({ length: r }, (_, j) => wb[target][j] - pw[j]);
      const c = solve(a, g);
      let norm2 = 0;
      for (let i = 0; i < r; i++) for (let j = 0; j < r; j++) norm2 += c[i] * a[i][j] * c[j];
      const scale = 1 / Math.sqrt(norm2), v = new Array(d).fill(0);
      for (let i = 0; i < d; i++) for (let j = 0; j < r; j++) v[i] += basis[i * r + j] * c[j] * scale;
      return v;
    }
  }

  const matMul = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
  const matVec = (a, x) => a.map((row) => row.reduce((s, v, k) => s + v * x[k], 0));
  const transpose = (a) => a[0].map((_, j) => a.map((row) => row[j]));
  const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const cosine = (a, b) => {
    const dot = a.reduce((s, v, i) => s + v * b[i], 0);
    const na = Math.hypot(...a), nb = Math.hypot(...b);
    return na > 0 && nb > 0 ? dot / (na * nb) : 0;
  };

  // One walk: the network state, the cube's true orientation, and a steering vector in two versions.
  class Walk {
    constructor(task, model) {
      this.task = task;
      this.model = model;
      this.reset();
    }
    dirIndex(vec) {
      return this.task.normals.findIndex((n) => n[0] === vec[0] && n[1] === vec[1] && n[2] === vec[2]);
    }
    reset() {
      this.h = this.model.h0.slice();
      this.rot = IDENTITY;
      this.steps = 0;
      this.history = [];
      this.refit();
    }
    get answer() { return this.dirIndex(matVec(this.rot, [0, 0, 1])); }
    get arrow() { return this.dirIndex(matVec(this.rot, [1, 0, 0])); }
    // Fit a fresh vector at the current state, aimed where the painted arrow points now.
    refit() {
      this.target = this.arrow;
      this.fitRot = this.rot;
      this.v = this.model.fit(this.h, this.target);
      this.u = this.v.slice();
      this.dp0 = this.model.effect(this.h, this.v).dp;
      this.sinceFit = 0;
      this.history = [this.measure()];
    }
    press(tok) {
      this.h = this.model.step(this.h, tok);
      this.u = this.model.transport(this.h, tok, this.u);
      this.rot = matMul(this.task.generators[tok], this.rot);
      this.steps += 1;
      this.sinceFit += 1;
      this.history.push(this.measure());
    }
    measure() {
      const rel = matMul(this.rot, transpose(this.fitRot));
      // The original effect, carried by the cube's rotation since the vector was fitted.
      const expected = new Array(N_OUT).fill(0);
      this.task.normals.forEach((n, y) => { expected[this.dirIndex(matVec(rel, n))] = this.dp0[y]; });
      const p = this.model.probs(this.h);
      const carried = this.model.effect(this.h, this.u), unchanged = this.model.effect(this.h, this.v);
      const argmax = (a) => a.indexOf(Math.max(...a));
      return {
        p, answer: this.answer, says: argmax(p), target: this.target,
        shouldPush: this.dirIndex(matVec(rel, this.task.normals[this.target])),
        carried: { ...carried, pushes: argmax(carried.dp), match: cosine(carried.dp, expected) },
        unchanged: { ...unchanged, pushes: argmax(unchanged.dp), match: cosine(unchanged.dp, expected) },
      };
    }
  }

  return { Model, Walk, solve, IDENTITY, matMul, matVec, transpose };
})();
if (typeof module !== "undefined") module.exports = CT;
