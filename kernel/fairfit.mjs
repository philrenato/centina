// Fairing: a penalized least-squares cubic B-spline through hand-captured
// samples. It minimizes  sum |C(u_k) - p_k|^2  +  lam * sum |third difference
// of the control points|^2, with both end points pinned. The third difference
// approximates the change of curvature, so arcs and S-bends keep their shape
// while the sensors' wobble (curvature that comes and goes) is ironed out.
// Several rows sampled at the same moments, fitted with the same parameters,
// share one linear operator, so a surface built from them stays exact.
// A closed stroke is fitted as one periodic spline (wrapped differences), so
// its seam is as smooth as the rest of it, and it passes through the seam point.
import { findSpan, basisFuns } from './basis.mjs';
import { curvePoint } from './curve.mjs';
import { insertKnot } from './knots.mjs';

// A non-rational curve on an unclamped knot vector, clamped to its own domain
// [U[p], U[m]]: each end knot raised to multiplicity p by insertion, then the
// knots and points outside cut away. The shape is unchanged.
function clampToDomain(crv) {
  const p = crv.degree, a = crv.knots[p], b = crv.knots[crv.ctrlPts.length];
  const mult = (U, u) => U.filter((k) => Math.abs(k - u) < 1e-12).length;
  let c = crv;
  if (mult(c.knots, a) < p) c = insertKnot(c, a, p - mult(c.knots, a));
  if (mult(c.knots, b) < p) c = insertKnot(c, b, p - mult(c.knots, b));
  const r = c.knots.findIndex((k) => Math.abs(k - a) < 1e-12);
  const t = c.knots.findIndex((k) => Math.abs(k - b) < 1e-12);
  return { degree: p, knots: [a, ...c.knots.slice(r, t + p), b], ctrlPts: c.ctrlPts.slice(r - 1, t) };
}

// Uniform clamped cubic knots for m control points.
export function uniformKnots(m, p = 3) {
  const inner = m - p - 1, U = [];
  for (let i = 0; i <= p; i++) U.push(0);
  for (let i = 1; i <= inner; i++) U.push(i / (inner + 1));
  for (let i = 0; i <= p; i++) U.push(1);
  return U;
}

// Fairing 0..10 to the penalty weight, scaled so the same setting behaves the
// same for a short stroke and a long one, sparse samples or dense.
// Above 4 the strength climbs gently (10 acts as 6 would on the steady
// curve), so the top of the slider smooths harder without pulling large shapes
// off the hand.
export function fairLambda(fair, n, m) {
  if (!(fair > 0)) return 0;
  const f = fair <= 4 ? fair : 4 + (fair - 4) / 3;
  return (n / m) * 0.004 * Math.pow(2.6, f);
}

// A sensible control-point count for a span of length L (hand millimeters).
export function fairCount(L, n) {
  return Math.max(6, Math.min(48, Math.round(L / 40) + 4, n));
}

// Dense Cholesky of a symmetric positive (semi)definite matrix; returns solve(b).
function cholesky(A, size) {
  const L = Array.from({ length: size }, () => new Float64Array(size));
  for (let i = 0; i < size; i++) for (let j = 0; j <= i; j++) {
    let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
  }
  return b => { const y = new Float64Array(size), x = new Float64Array(size);
    for (let i = 0; i < size; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
    for (let i = size - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < size; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
    return x; };
}

// Builds the solver for n samples at params ubar onto m control points.
// Returns fit(rows) -> one control-point list per row (each row: n points),
// all on the returned knot vector.
export function fairSolver(ubar, m, lam, p = 3) {
  const n = ubar.length, U = uniformKnots(m, p), nn = m - 1;
  const rowsN = ubar.map(u => { const s = findSpan(nn, p, u, U); return { s, N: basisFuns(s, u, p, U) }; });
  // Normal matrix A = N^T N + lam D^T D over the free (interior) control points.
  const A = Array.from({ length: m }, () => new Float64Array(m));
  for (const { s, N } of rowsN) for (let a = 0; a <= p; a++) for (let b = 0; b <= p; b++) A[s - p + a][s - p + b] += N[a] * N[b];
  if (lam > 0) { const d = [-1, 3, -3, 1];
    for (let i = 0; i + 3 < m; i++) for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) A[i + a][i + b] += lam * d[a] * d[b]; }
  const free = m - 2;
  const inner = Array.from({ length: free }, (_, i) => A[i + 1].subarray(1, m - 1));
  const solve = cholesky(inner, free);
  const fit = pts => {
    const P0 = pts[0], P1 = pts[n - 1], out = [[P0[0], P0[1], P0[2], 1]];
    const cols = [0, 1, 2].map(c => { const rhs = new Float64Array(m);
      rowsN.forEach(({ s, N }, k) => { for (let a = 0; a <= p; a++) rhs[s - p + a] += N[a] * pts[k][c]; });
      const b = new Float64Array(free); for (let i = 0; i < free; i++) b[i] = rhs[i + 1] - A[i + 1][0] * P0[c] - A[i + 1][m - 1] * P1[c];
      return solve(b); });
    for (let i = 0; i < free; i++) out.push([cols[0][i], cols[1][i], cols[2][i], 1]);
    out.push([P1[0], P1[1], P1[2], 1]);
    return out;
  };
  return { knots: U, fit };
}

// The largest distance between a sample and the curve at the sample's own
// parameter (an upper bound on how far the curve left the samples).
export function maxDeviation(crv, pts, ubar, scaleU = 1) {
  let m = 0;
  for (let k = 0; k < pts.length; k++) { const q = curvePoint(crv, ubar[k] * scaleU), p = pts[k];
    m = Math.max(m, Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2])); }
  return m;
}

// Fairing that may not move a shape: while the fit leaves the samples by more
// than maxDev, the penalty is halved; with no penalty left, control points are
// added. `fit(m, lam)` returns { crv, dev }.
function bounded(fit, m0, lam0, maxDev, mMax) {
  let m = m0, lam = lam0, r = fit(m, lam);
  if (!(maxDev > 0)) return r;
  for (let it = 0; r.dev > maxDev && it < 40; it++) {
    if (lam > 1e-6) lam /= 2;
    else if (m < mMax) { lam = 0; m = Math.min(mMax, Math.ceil(m * 1.5)); }
    else break;
    r = fit(m, lam);
  }
  return r;
}

const chord = pts => { const d = [0];
  for (let i = 1; i < pts.length; i++) d.push(d[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]));
  return d; };

// One stroke: chord-length parameters, then the faired cubic. opts.scale
// turns model millimeters back into hand millimeters for the control-point
// count; opts.maxDev bounds how far fairing may pull the curve off the samples.
export function fairCurve(pts, fair, opts = {}) {
  const n = pts.length; if (n < 4) return null;
  const d = chord(pts), Ltot = d[n - 1]; if (!(Ltot > 0)) return null;
  const ubar = d.map(x => x / Ltot), m0 = fairCount(Ltot / (opts.scale || 1), n);
  const fit = (m, lam) => { const { knots, fit } = fairSolver(ubar, m, lam);
    const crv = { degree: 3, knots, ctrlPts: fit(pts) };
    return { crv, dev: opts.maxDev > 0 ? maxDeviation(crv, pts, ubar) : 0 }; };
  return bounded(fit, m0, fairLambda(fair, n, m0), opts.maxDev, Math.min(n, 96)).crv;
}

// A closed stroke (pts[0] equals pts[n-1], the seam): a uniform periodic cubic
// on m control points, least squares with the wrapped third-difference penalty,
// constrained to pass through the seam point. Returned clamped, as Unreason
// builds a closed control-net curve: { crv, cage } with cage the m points.
export function fairCurveClosed(pts, fair, opts = {}) {
  const n = pts.length; if (n < 8) return null;
  const d = chord(pts), Ltot = d[n - 1]; if (!(Ltot > 0)) return null;
  const seam = pts[0], P = pts.slice(0, -1), ns = P.length, ubar = d.slice(0, -1).map(x => x / Ltot);
  const maxM = Math.max(6, Math.floor(ns / 2));
  const m0 = Math.min(maxM, fairCount(Ltot / (opts.scale || 1), ns));
  const fit = (m, lam) => {
    const U = Array.from({ length: m + 7 }, (_, i) => i - 3), nn = m + 2;
    const basis = u => { const s = findSpan(nn, 3, u, U), N = basisFuns(s, u, 3, U); return N.map((v, a) => [(s - 3 + a) % m, v]); };
    const A0 = Array.from({ length: m }, () => new Float64Array(m)), b0 = [0, 1, 2].map(() => new Float64Array(m));
    for (let k = 0; k < ns; k++) { const row = basis(ubar[k] * m);
      for (const [i, a] of row) { for (const [j, b] of row) A0[i][j] += a * b; for (let c = 0; c < 3; c++) b0[c][i] += a * P[k][c]; } }
    if (lam > 0) { const dd = [-1, 3, -3, 1];
      for (let i = 0; i < m; i++) for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) A0[(i + a) % m][(i + b) % m] += lam * dd[a] * dd[b]; }
    // The seam: sum c_j P_j = seam. Solve it for the heaviest P_k and keep the rest free.
    const cvec = new Float64Array(m); for (const [i, a] of basis(0)) cvec[i] += a;
    let ks = 0; for (let i = 1; i < m; i++) if (cvec[i] > cvec[ks]) ks = i;
    const freeIdx = [...Array(m).keys()].filter(i => i !== ks), F = m - 1;
    // P = T x + o: T is the identity on the free points; row ks is -c_j / c_ks.
    const Trow = j => { const r = new Float64Array(F); if (j !== ks) r[freeIdx.indexOf(j)] = 1; else freeIdx.forEach((i, q) => { r[q] = -cvec[i] / cvec[ks]; }); return r; };
    const T = Array.from({ length: m }, (_, j) => Trow(j));
    const AT = A0.map(row => { const out = new Float64Array(F); for (let j = 0; j < m; j++) if (row[j]) for (let q = 0; q < F; q++) out[q] += row[j] * T[j][q]; return out; });
    const A = Array.from({ length: F }, (_, a) => { const r = new Float64Array(F); for (let i = 0; i < m; i++) if (T[i][a]) for (let b = 0; b < F; b++) r[b] += T[i][a] * AT[i][b]; return r; });
    const solve = cholesky(A, F);
    const cols = [0, 1, 2].map(c => { const o = seam[c] / cvec[ks];
      const rhs = new Float64Array(F);
      for (let i = 0; i < m; i++) { const v = b0[c][i] - A0[i][ks] * o; if (v) for (let q = 0; q < F; q++) rhs[q] += T[i][q] * v; }
      const x = solve(rhs);
      return Array.from({ length: m }, (_, j) => { let s = j === ks ? o : 0; for (let q = 0; q < F; q++) s += T[j][q] * x[q]; return s; }); });
    const cage = Array.from({ length: m }, (_, j) => [cols[0][j], cols[1][j], cols[2][j]]);
    const Q = [...cage, cage[0], cage[1], cage[2]].map(([x, y, z]) => [x, y, z, 1]);
    const crv = clampToDomain({ degree: 3, knots: U.slice(), ctrlPts: Q });
    crv.ctrlPts[0] = [seam[0], seam[1], seam[2], 1];
    crv.ctrlPts[crv.ctrlPts.length - 1] = [seam[0], seam[1], seam[2], 1];
    return { crv, cage, dev: opts.maxDev > 0 ? maxDeviation(crv, P, ubar, m) : 0 };
  };
  const r = bounded(fit, m0, fairLambda(fair, ns, m0), opts.maxDev, maxM);
  return { crv: r.crv, cage: r.cage };
}
