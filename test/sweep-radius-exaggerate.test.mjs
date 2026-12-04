// Exaggerate on a pipe's radius breakpoints: r' = mean + k * (r - mean),
// and the swept tube measures those radii at the breakpoints.
import test from 'node:test';
import assert from 'node:assert/strict';
import { exaggerateRadiusPoints, sweep1Rigid, radiusAtT } from '../kernel/sweep.mjs';
import { makeCircle } from '../kernel/primitives.mjs';

const drawn = [{ t: 0, radius: 4 }, { t: 0.25, radius: 6 }, { t: 0.5, radius: 10 }, { t: 0.75, radius: 6 }, { t: 1, radius: 4 }];
const mean = 6;

test('k = 1 returns the points as given, bit for bit, in a new array', () => {
  const out = exaggerateRadiusPoints(drawn, 1);
  assert.deepEqual(out, drawn);
  assert.notEqual(out, drawn);
  assert.notEqual(out[0], drawn[0]);
});

test('k = 0 is uniform at the mean of the breakpoint radii', () => {
  for (const p of exaggerateRadiusPoints(drawn, 0)) assert.equal(p.radius, mean);
});

test('k = 2 doubles each distance from the mean; t never moves', () => {
  const out = exaggerateRadiusPoints(drawn, 2);
  out.forEach((p, i) => {
    assert.equal(p.t, drawn[i].t);
    assert.ok(Math.abs((p.radius - mean) - 2 * (drawn[i].radius - mean)) < 1e-12, `${p.radius}`);
  });
});

test('a pinch driven past zero is held at a twentieth of the mean', () => {
  const out = exaggerateRadiusPoints(drawn, 3); // 4 -> 6 + 3 * -2 = 0
  assert.equal(out[0].radius, mean * 0.05);
  assert.equal(out[2].radius, mean + 3 * 4);
  assert.ok(out.every((p) => p.radius > 0));
});

test('the input is never written, and odd k reads safely', () => {
  const before = JSON.stringify(drawn);
  exaggerateRadiusPoints(drawn, 2.5);
  exaggerateRadiusPoints(drawn, 0);
  assert.equal(JSON.stringify(drawn), before);
  assert.deepEqual(exaggerateRadiusPoints(drawn, NaN), drawn);
  for (const p of exaggerateRadiusPoints(drawn, -1)) assert.equal(p.radius, mean);
  assert.equal(exaggerateRadiusPoints(null, 2), null);
  assert.deepEqual(exaggerateRadiusPoints([], 2), []);
});

test('the swept tube measures the exaggerated radius at every breakpoint', () => {
  // A straight degree-1 rail along +Z through five stations, one per breakpoint.
  const rail = { degree: 1, knots: [0, 0, 1, 2, 3, 4, 4], ctrlPts: [0, 25, 50, 75, 100].map((z) => [0, 0, z, 1]) };
  const base = 5;
  const section = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], base);
  for (const k of [0, 1, 2]) {
    const pts = exaggerateRadiusPoints(drawn, k);
    const srf = sweep1Rigid(rail, section, { radiusPoints: pts, baseRadius: base });
    // ctrlNet[0][j] is the section's first control point carried to station j.
    srf.ctrlNet[0].forEach((cp, j) => {
      const w = cp[3];
      const r = Math.hypot(cp[0] / w, cp[1] / w);
      assert.ok(Math.abs(r - radiusAtT(pts, j / 4)) < 1e-9, `k=${k} station ${j}: ${r} vs ${radiusAtT(pts, j / 4)}`);
    });
  }
});
