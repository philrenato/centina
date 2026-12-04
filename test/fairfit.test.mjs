import test from 'node:test';
import assert from 'node:assert/strict';
import { fairCurve, fairCurveClosed, fairSolver, uniformKnots, maxDeviation } from '../kernel/fairfit.mjs';
import { curvePoint, rationalCurveDerivs as curveDerivs } from '../kernel/curve.mjs';

// Fairing: a penalized least-squares cubic through hand samples (Field's fairfit, in the kernel).
let seed = 11; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5);
const wobbly = () => Array.from({ length: 200 }, (_, i) => [i * 2, Math.sin(i / 25) * 40 + rnd() * 4, rnd() * 4]);
const thirdDiff = (c) => { let s = 0; const P = c.ctrlPts; for (let i = 0; i + 3 < P.length; i++) for (let d = 0; d < 3; d++) s += (P[i + 3][d] - 3 * P[i + 2][d] + 3 * P[i + 1][d] - P[i][d]) ** 2; return s; };

test('an open stroke is a cubic pinned at both ends', () => {
  const pts = wobbly(), c = fairCurve(pts, 4);
  assert.equal(c.degree, 3);
  const a = curvePoint(c, 0), b = curvePoint(c, 1);
  assert.ok(Math.hypot(a[0] - pts[0][0], a[1] - pts[0][1], a[2] - pts[0][2]) < 1e-9);
  assert.ok(Math.hypot(b[0] - pts.at(-1)[0], b[1] - pts.at(-1)[1], b[2] - pts.at(-1)[2]) < 1e-9);
});

test('more fairing irons out more change of curvature', () => {
  const pts = wobbly();
  const r0 = thirdDiff(fairCurve(pts, 0)), r6 = thirdDiff(fairCurve(pts, 6));
  assert.ok(r6 < r0 * 0.5, `third differences ${r0.toFixed(1)} -> ${r6.toFixed(1)}`);
});

test('maxDev bounds how far fairing may pull the curve off the samples', () => {
  const pts = wobbly();
  const d = pts.map((_, i) => i), L = pts.reduce((s, p, i) => (i ? s + Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1], p[2] - pts[i - 1][2]) : 0), 0);
  let acc = 0; const ubar = pts.map((p, i) => (i ? (acc += Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1], p[2] - pts[i - 1][2])) / L : 0));
  const c = fairCurve(pts, 10, { maxDev: 3 });
  assert.ok(maxDeviation(c, pts, ubar) <= 3 + 1e-9);
});

test('rows sampled together share one operator: one knot vector, each row its own points', () => {
  const ubar = Array.from({ length: 60 }, (_, i) => i / 59);
  const { knots, fit } = fairSolver(ubar, 12, 0.5);
  assert.deepEqual(knots, uniformKnots(12));
  const r1 = fit(ubar.map((u) => [u * 100, 0, 0])), r2 = fit(ubar.map((u) => [u * 100, 30, Math.sin(u * 6)]));
  assert.equal(r1.length, 12); assert.equal(r2.length, 12);
  // a straight row stays straight whatever the penalty (its third differences are zero)
  assert.ok(r1.every((q) => Math.abs(q[1]) < 1e-9 && Math.abs(q[2]) < 1e-9));
});

test('a closed stroke passes through its seam and closes smoothly', () => {
  const pts = Array.from({ length: 150 }, (_, i) => { const a = (i / 149) * 2 * Math.PI; return [Math.cos(a) * 80 + rnd() * 2, Math.sin(a) * 50 + rnd() * 2, rnd()]; });
  pts[149] = pts[0].slice();
  const { crv } = fairCurveClosed(pts, 3);
  const u0 = crv.knots[0], u1 = crv.knots.at(-1);
  const a = curvePoint(crv, u0), b = curvePoint(crv, u1);
  assert.ok(Math.hypot(a[0] - pts[0][0], a[1] - pts[0][1], a[2] - pts[0][2]) < 1e-9, 'through the seam');
  assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-9, 'closed');
  const [, da] = curveDerivs(crv, u0, 1), [, db] = curveDerivs(crv, u1, 1);
  const cos = (da[0] * db[0] + da[1] * db[1] + da[2] * db[2]) / (Math.hypot(...da) * Math.hypot(...db));
  assert.ok(cos > 0.9999, `tangent continuous at the seam (cos ${cos})`);
});
