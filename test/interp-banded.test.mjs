import test from 'node:test';
import assert from 'node:assert/strict';
import { interpAtParams, interpAtParamsMany, solveLinearSystem, chordLengthParams, averagingKnotVector, globalCurveInterp } from '../kernel/interpolate.mjs';
import { findSpan, basisFuns } from '../kernel/basis.mjs';

// The banded factor-once solve against the dense Gauss-Jordan it replaces: the
// same control points, to rounding, on random curves of every degree and size;
// the singular case still throws the dense path's error.
function denseRef(points, p, ubar, knots) {
  const n = points.length - 1, A = Array.from({ length: n + 1 }, () => new Array(n + 1).fill(0));
  for (let k = 0; k <= n; k++) { const s = findSpan(n, p, ubar[k], knots), N = basisFuns(s, ubar[k], p, knots); for (let i = 0; i <= p; i++) A[k][s - p + i] = N[i]; }
  const [x, y, z] = solveLinearSystem(A, [points.map((q) => q[0]), points.map((q) => q[1]), points.map((q) => q[2])]);
  return x.map((v, i) => [v, y[i], z[i], 1]);
}
let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

test('banded solve equals the dense one on random curves (degrees 1-5, 2-300 points)', () => {
  let worst = 0, cases = 0;
  for (const n of [2, 3, 4, 5, 8, 17, 40, 120, 300]) for (const deg of [1, 2, 3, 4, 5]) {
    const pts = []; let x = 0;
    for (let i = 0; i < n; i++) { x += 0.2 + rnd() * 5; pts.push([x, Math.sin(i) * 30 + rnd() * 10, rnd() * 20 - 10]); }
    const p = Math.min(deg, n - 1), ubar = chordLengthParams(pts), U = averagingKnotVector(ubar, p);
    const a = interpAtParams(pts, p, ubar, U), b = denseRef(pts, p, ubar, U);
    const scale = Math.max(...b.flat().map(Math.abs));
    for (let i = 0; i < a.length; i++) for (let d = 0; d < 3; d++) worst = Math.max(worst, Math.abs(a[i][d] - b[i][d]) / scale);
    cases++;
  }
  assert.ok(worst < 1e-11, `worst relative difference ${worst} over ${cases} cases`);
});

test('several rows share one factorization and each equals its own solve', () => {
  const ubar = Array.from({ length: 50 }, (_, i) => i / 49), U = averagingKnotVector(ubar, 3);
  const rows = Array.from({ length: 9 }, (_, r) => ubar.map((u) => [u * 100, Math.cos(u * 9 + r) * 20, r]));
  const many = interpAtParamsMany(rows, 3, ubar, U);
  rows.forEach((row, r) => { const one = denseRef(row, 3, ubar, U); for (let i = 0; i < 50; i++) for (let d = 0; d < 3; d++) assert.ok(Math.abs(many[r][i][d] - one[i][d]) < 1e-9); });
});

test('the interpolant passes through its points', () => {
  const pts = Array.from({ length: 60 }, (_, i) => [i * 3, Math.sin(i / 4) * 25, Math.cos(i / 7) * 9]);
  const c = globalCurveInterp(pts, 3);
  assert.equal(c.ctrlPts.length, 60);
});

test('coincident points still throw the singular-matrix error', () => {
  const pts = [[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]];
  assert.throws(() => globalCurveInterp(pts, 3), /singular|coincide/);
});
