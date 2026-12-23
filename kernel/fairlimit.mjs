// Surface fair with a distance limit.
//
// fair.mjs relaxes the control net toward its neighbors, so a round form
// shrinks, and by more the fewer control points carry it. Here the surface
// itself is what is smoothed: it is sampled at its Greville parameters, and the
// samples are pulled toward the surface whose third derivative is small. Third
// derivatives are cheap on a round form and expensive on a wobble, so a bump
// goes and the form stays. Derivatives are taken by the true parameter spacing,
// not by point index, so the same amount means the same thing at any point
// count.
//
// The result is a displacement added to the control points. Weights never
// change, and the boundary rows and columns never move. A closed direction is
// smoothed across its seam.
//
// `limit` is the farthest any sampled point of the surface may travel, in model
// units. Past it the smoothing length is shortened until the move fits.

import { findSpan, basisFuns } from './basis.mjs';

// The smoothing length at amount 1, as a fraction of the parameter domain. With
// no limit in the way, a half cylinder of radius 50 moves 0.7 to 1.2 mm at 8 to
// 40 points a side, and a bump a fifth of the domain wide loses 80%. A closed
// direction carries a whole turn where an open one carries about half, so it is
// smoothed at half the length.
export const FAIR_LIMIT_LENGTH = 0.15;
const FAIR_LIMIT_STEPS = 14;
const FAIR_SAMPLES_PER_SPAN = 6;
const FAIR_PASSES = 3;

const grevilles = (U, p, n) => Array.from({ length: n }, (_, i) => {
  let s = 0;
  for (let k = i + 1; k <= i + p; k++) s += U[k];
  return s / p;
});

// The default limit for a surface of this size: about 1% of its diagonal, on
// the 1-2-5 scale.
export function fairLimitDefault(srf) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const row of srf.ctrlNet) for (const p of row) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], p[c]); hi[c] = Math.max(hi[c], p[c]); }
  const want = 0.01 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(want > 0) || !Number.isFinite(want)) return 1;
  const ten = 10 ** Math.floor(Math.log10(want)), m = want / ten;
  return Number((ten * (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10)).toPrecision(1));
}

// Cholesky of a symmetric matrix, skipping each row's leading zeros.
function factor(A) {
  const n = A.length, L = A.map((r) => Float64Array.from(r)), first = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let f = 0;
    while (f < i && L[i][f] === 0) f++;
    first[i] = f;
    for (let j = f; j <= i; j++) {
      let s = L[i][j];
      for (let k = Math.max(f, first[j]); k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (!(s > 0)) return null; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
  }
  return (b) => {
    const x = Float64Array.from(b);
    for (let i = 0; i < n; i++) { let s = x[i]; for (let k = first[i]; k < i; k++) s -= L[i][k] * x[k]; x[i] = s / L[i][i]; }
    for (let i = n - 1; i >= 0; i--) { x[i] /= L[i][i]; for (let k = first[i]; k < i; k++) x[k] -= L[i][k] * x[i]; }
    return x;
  };
}

// The third-derivative rows over samples t (0..1): each is [[index, weight]].
// On a closed run the stencil wraps, the last sample being the first.
function thirdRows(t, closed) {
  const n = t.length, m = closed ? n - 1 : n, rows = [];
  for (let i = 0; closed ? i < m : i + 3 < n; i++) {
    const id = [], x = [];
    for (let k = 0; k < 4; k++) { const q = i + k; id.push(closed ? q % m : q); x.push(closed ? t[q % m] + Math.floor(q / m) : t[q]); }
    let ok = true;
    const w = x.map((xa, a) => { let d = 1; for (let b = 0; b < 4; b++) if (b !== a) d *= xa - x[b]; if (Math.abs(d) < 1e-15) ok = false; return 6 / d; });
    if (ok) rows.push({ id, w, h: (x[3] - x[0]) / 3 });
  }
  return rows;
}

// The smoother along one direction at length `len`: takes a line of samples,
// returns it with both ends held.
function lineSmoother(t, closed, len) {
  const n = t.length, m = closed ? n - 1 : n;
  if (n < 4 || (closed && m < 4)) return null;
  const rows = thirdRows(t, closed);
  if (!rows.length) return null;
  const mu = len ** 6, A = Array.from({ length: m }, () => new Float64Array(m)), mass = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const a = i > 0 ? t[i] - t[i - 1] : closed ? t[n - 1] - t[n - 2] : 0, b = i + 1 < n ? t[i + 1] - t[i] : 0;
    mass[i] = Math.max(1e-12, (a + b) / 2);
    A[i][i] = mass[i];
  }
  for (const { id, w, h } of rows) for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) A[id[a]][id[b]] += mu * h * w[a] * w[b];
  // Free samples: everything but the held ends (a closed run's one seam).
  const lo = 1, hi = closed ? m : m - 1, F = hi - lo;
  const solve = factor(Array.from({ length: F }, (_, i) => A[i + lo].subarray(lo, hi)));
  if (!solve) return null;
  return (line) => {
    const b = new Float64Array(F);
    const out = Float64Array.from(line);
    // The first pass holds the ends; each later pass smooths what the passes
    // before it left out and adds that back, so what a form loses at one pass
    // is lost to the power of FAIR_PASSES while a wobble is still removed.
    for (let i = 0; i < F; i++) b[i] = mass[i + lo] * line[i + lo] - A[i + lo][0] * line[0] - (closed ? 0 : A[i + lo][m - 1] * line[m - 1]);
    let x = solve(b);
    for (let i = 0; i < F; i++) out[i + lo] = x[i];
    for (let pass = 1; pass < FAIR_PASSES; pass++) {
      for (let i = 0; i < F; i++) b[i] = mass[i + lo] * (line[i + lo] - out[i + lo]);
      x = solve(b);
      for (let i = 0; i < F; i++) out[i + lo] += x[i];
    }
    return out;
  };
}

// Dense solve with row pivoting, for the small collocation matrices.
function invert(M) {
  const n = M.length, A = M.map((r, i) => { const o = new Float64Array(2 * n); o.set(r); o[n + i] = 1; return o; });
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-12) return null;
    [A[c], A[p]] = [A[p], A[c]];
    const d = A[c][c];
    for (let k = c; k < 2 * n; k++) A[c][k] /= d;
    for (let r = 0; r < n; r++) { const f = A[r][c]; if (r === c || f === 0) continue; for (let k = c; k < 2 * n; k++) A[r][k] -= f * A[c][k]; }
  }
  return A.map((r) => r.slice(n));
}

const basisRows = (ts, n, p, U) => ts.map((t) => { const s = findSpan(n - 1, p, t, U); return { s: s - p, N: basisFuns(s, t, p, U) }; });

// Sample points along one direction for measuring the move.
function checkParams(U, p, n) {
  const out = [];
  for (let k = p; k < n; k++) if (U[k + 1] > U[k]) for (let a = 0; a < FAIR_SAMPLES_PER_SPAN; a++) out.push(U[k] + ((U[k + 1] - U[k]) * a) / FAIR_SAMPLES_PER_SPAN);
  out.push(U[n]);
  return out;
}

// fairWithinLimit(srf, amount, limit) -> { srf, moved, limited }
// `amount` 0..1 sets the smoothing length. `moved` is the farthest a sampled
// point traveled at its own parameter, so never less than the true distance;
// `limited` says the limit shortened the smoothing. A surface with fewer than
// four points both ways has no third derivative and is returned as given, as is
// one whose samples cannot be interpolated (`moved` null).
export function fairWithinLimit(srf, amount, limit) {
  const a = Math.max(0, Math.min(1, Number(amount) || 0));
  const net = srf.ctrlNet, nu = net.length, nv = net[0].length, { degU: p, degV: q, knotsU: U, knotsV: V } = srf;
  const still = (moved = 0) => ({ srf, moved, limited: false });
  if (a === 0 || !(limit > 0) || nu < 3 || nv < 3 || (nu < 4 && nv < 4)) return still();
  const gu = grevilles(U, p, nu), gv = grevilles(V, q, nv);
  const Bu = basisRows(gu, nu, p, U), Bv = basisRows(gv, nv, q, V);
  // Fields over the control points are flat, three numbers a point, and the
  // sums below are plain loops: this runs some ten thousand times a call.
  const stride = nv * 3, weights = new Float64Array(nu * nv), own = new Float64Array(nu * stride), out3 = new Float64Array(3);
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const P = net[i][j];
    weights[i * nv + j] = P[3] ?? 1;
    for (let c = 0; c < 3; c++) own[i * stride + j * 3 + c] = P[c];
  }
  // The field's value at one parameter pair, left in out3.
  const evalInto = (ru, rv, field) => {
    let x = 0, y = 0, z = 0, w = 0;
    for (let i = 0; i <= p; i++) for (let j = 0; j <= q; j++) {
      const at = (ru.s + i) * nv + rv.s + j, f = ru.N[i] * rv.N[j] * weights[at];
      x += f * field[at * 3]; y += f * field[at * 3 + 1]; z += f * field[at * 3 + 2]; w += f;
    }
    out3[0] = x / w; out3[1] = y / w; out3[2] = z / w;
  };
  const Q = Bu.map((ru) => Bv.map((rv) => { evalInto(ru, rv, own); return [out3[0], out3[1], out3[2]]; }));
  let size = 0;
  for (const row of Q) for (const P of row) size = Math.max(size, Math.hypot(P[0] - Q[0][0][0], P[1] - Q[0][0][1], P[2] - Q[0][0][2]));
  const same = (A, B) => Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]) <= 1e-7 * size;
  const closedU = Q[0].every((P, j) => same(P, Q[nu - 1][j])), closedV = Q.every((row) => same(row[0], row[nv - 1]));
  const unit = (g) => { const lo = g[0], d = g[g.length - 1] - lo; return g.map((t) => (t - lo) / d); };
  const tu = unit(gu), tv = unit(gv);
  const dense = (rows, n) => rows.map(({ s, N }) => { const r = new Float64Array(n); N.forEach((v, k) => { r[s + k] = v; }); return r; });
  const Iu = invert(dense(Bu, nu)), Iv = invert(dense(Bv, nv));
  if (!Iu || !Iv) return still(null);

  // The control displacement whose surface moves by `goal` (flat, one entry per
  // Greville pair). The unweighted inverse is exact for equal weights and a
  // strong preconditioner otherwise.
  const displacementFor = (goal) => {
    const d = new Float64Array(nu * stride), res = new Float64Array(nu * stride), half = new Float64Array(nu * stride);
    for (let round = 0; round < 8; round++) {
      let worst = 0;
      for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
        const o = i * stride + j * 3;
        evalInto(Bu[i], Bv[j], d);
        const x = goal[o] - out3[0], y = goal[o + 1] - out3[1], z = goal[o + 2] - out3[2];
        res[o] = x; res[o + 1] = y; res[o + 2] = z;
        worst = Math.max(worst, x * x + y * y + z * z);
      }
      if (Math.sqrt(worst) <= 1e-9 * size) break;
      half.fill(0);
      for (let i = 0; i < nu; i++) for (let k = 0; k < nu; k++) { const f = Iu[i][k]; if (f !== 0) for (let m = 0; m < stride; m++) half[i * stride + m] += f * res[k * stride + m]; }
      for (let i = 1; i < nu - 1; i++) for (let j = 1; j < nv - 1; j++) for (let k = 0; k < nv; k++) {
        const f = Iv[j][k], o = i * stride + j * 3, h = i * stride + k * 3;
        d[o] += f * half[h]; d[o + 1] += f * half[h + 1]; d[o + 2] += f * half[h + 2];
      }
    }
    return d;
  };
  const along = (grid, fu) => {
    if (!fu) return grid;
    const out = grid.map((r) => r.map((P) => [...P]));
    for (let j = 1; j < nv - 1; j++) for (let c = 0; c < 3; c++) { const l = fu(grid.map((r) => r[j][c])); for (let i = 1; i < nu - 1; i++) out[i][j][c] = l[i]; }
    return out;
  };
  const across = (grid, fv) => {
    if (!fv) return grid;
    return grid.map((r, i) => { if (i === 0 || i === nu - 1) return r; const o = r.map((P) => [...P]); for (let c = 0; c < 3; c++) { const l = fv(r.map((P) => P[c])); for (let j = 1; j < nv - 1; j++) o[j][c] = l[j]; } return o; });
  };
  const Cu = basisRows(checkParams(U, p, nu), nu, p, U), Cv = basisRows(checkParams(V, q, nv), nv, q, V);
  const attempt = (len) => {
    const fu = lineSmoother(tu, closedU, closedU ? len / 2 : len), fv = lineSmoother(tv, closedV, closedV ? len / 2 : len);
    if (!fu && !fv) return null;
    // Both orders, averaged, so neither direction is favored at the rim.
    const A = across(along(Q, fu), fv), B = along(across(Q, fv), fu);
    const goal = new Float64Array(nu * stride);
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) for (let c = 0; c < 3; c++) goal[i * stride + j * 3 + c] = (A[i][j][c] + B[i][j][c]) / 2 - Q[i][j][c];
    const d = displacementFor(goal);
    let moved = 0;
    for (const ru of Cu) for (const rv of Cv) { evalInto(ru, rv, d); moved = Math.max(moved, Math.hypot(out3[0], out3[1], out3[2])); }
    return Number.isFinite(moved) ? { d, moved } : null;
  };
  const full = FAIR_LIMIT_LENGTH * a;
  let best = attempt(full);
  if (!best) return still(null);
  const limited = best.moved > limit;
  if (limited) {
    let lo = 0, hi = full; best = null;
    for (let k = 0; k < FAIR_LIMIT_STEPS; k++) {
      const mid = k === 0 ? full / 2 : (lo + hi) / 2, r = attempt(mid);
      if (r && r.moved <= limit) { lo = mid; best = r; if (r.moved > 0.98 * limit) break; } else hi = mid;
    }
    if (!best) return { srf, moved: 0, limited: true };
  }
  const ctrlNet = net.map((row, i) => row.map((P, j) => { const o = i * stride + j * 3; return [P[0] + best.d[o], P[1] + best.d[o + 1], P[2] + best.d[o + 2], P[3]]; }));
  return { srf: { ...srf, ctrlNet }, moved: best.moved, limited };
}
