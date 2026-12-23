import test from 'node:test';
import assert from 'node:assert/strict';
import { fairWithinLimit, fairLimitDefault } from '../kernel/fairlimit.mjs';
import { fairControlNet } from '../kernel/fair.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import { makeLine, revolve, makeArc } from '../kernel/primitives.mjs';
import { refineSurface } from '../kernel/noise.mjs';

const knots = (n) => { const k = [0, 0, 0, 0]; for (let i = 1; i < n - 3; i++) k.push(i / (n - 3)); return k.concat([1, 1, 1, 1]); };
// A half cylinder, R50 x 100, with an optional bump of the given height.
function arch(n, bump = 0) {
  const U = knots(n), g = (i) => (U[i + 1] + U[i + 2] + U[i + 3]) / 3, net = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let j = 0; j < n; j++) { const a = Math.PI * g(i), b = bump * Math.exp(-((g(i) - 0.5) ** 2 + (g(j) - 0.5) ** 2) / 0.0064); row.push([50 * Math.cos(a), 100 * g(j), 50 * Math.sin(a) + b, 1]); }
    net.push(row);
  }
  return { degU: 3, degV: 3, knotsU: U, knotsV: U, ctrlNet: net };
}
const apart = (a, b) => {
  let w = 0;
  const [u0, u1] = [a.knotsU[0], a.knotsU.at(-1)], [v0, v1] = [a.knotsV[0], a.knotsV.at(-1)];
  for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40; j++) { const p = surfacePoint(a, u0 + (u1 - u0) * i / 40, v0 + (v1 - v0) * j / 40), q = surfacePoint(b, u0 + (u1 - u0) * i / 40, v0 + (v1 - v0) * j / 40); w = Math.max(w, Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])); }
  return w;
};

test('a clean half cylinder stays within the limit at every point count', () => {
  for (const n of [8, 12, 20]) for (const amount of [0.25, 0.5, 1]) for (const limit of [0.1, 0.5, 2]) {
    const r = fairWithinLimit(arch(n), amount, limit), d = apart(arch(n), r.srf);
    assert.ok(d <= limit * 1.02, `${n} points, amount ${amount}, limit ${limit}: moved ${d}`);
    assert.ok(Math.abs(d - r.moved) <= 0.03 * limit + 1e-6, `${n} points: reported ${r.moved}, measured ${d}`);
  }
});

test('the same amount moves a form about the same at any point count', () => {
  const at = (fn) => [8, 12, 20].map((n) => apart(arch(n), fn(arch(n))));
  const now = at((s) => fairWithinLimit(s, 1, 50).srf), net = at((s) => fairControlNet(s, 1));
  assert.ok(Math.max(...now) / Math.min(...now) < 1.7, `${now}`);
  assert.ok(Math.max(...net) / Math.min(...net) > 4, `the net relaxation differs by ${net}`);
});

test('a 2 mm bump goes', () => {
  for (const n of [20, 32]) {
    const left = apart(fairWithinLimit(arch(n, 2), 1, 3).srf, fairWithinLimit(arch(n), 1, 3).srf) / apart(arch(n, 2), arch(n));
    assert.ok(left < 0.25, `${n} points: ${(left * 100).toFixed(0)}% left`);
  }
});

test('the rim never moves, weights never change, amount 0 is the surface itself', () => {
  const s = arch(12, 2), r = fairWithinLimit(s, 1, 2).srf;
  for (let k = 0; k < 12; k++) { assert.deepEqual(r.ctrlNet[0][k], s.ctrlNet[0][k]); assert.deepEqual(r.ctrlNet[11][k], s.ctrlNet[11][k]); assert.deepEqual(r.ctrlNet[k][0], s.ctrlNet[k][0]); assert.deepEqual(r.ctrlNet[k][11], s.ctrlNet[k][11]); }
  assert.ok(r.ctrlNet.flat().every((p) => p[3] === 1));
  assert.equal(fairWithinLimit(s, 0, 2).srf, s);
});

test('exact round forms keep their shape: a tube, a sphere', () => {
  const tube = refineSurface(revolve(makeLine([10, 0, 0], [10, 0, 40]), [0, 0, 0], [0, 0, 1], 0, Math.PI * 2), 2);
  const ball = revolve(makeArc([0, 0, 0], [1, 0, 0], [0, 0, 1], 10, -Math.PI / 2, Math.PI, 2), [0, 0, 0], [0, 0, 1], 0, Math.PI * 2);
  for (const [name, s] of [['tube', tube], ['ball', ball]]) {
    const r = fairWithinLimit(s, 0.5, 1);
    assert.notEqual(r.moved, null, name);
    assert.ok(apart(s, r.srf) < 0.25, `${name} moved ${apart(s, r.srf)}`);
  }
});

test('a rational, closed tube loses a dent, seam included', () => {
  const tube = refineSurface(revolve(makeLine([10, 0, 0], [10, 0, 40]), [0, 0, 0], [0, 0, 1], 0, Math.PI * 2), 3);
  const m = tube.ctrlNet.length >> 1, dent = { ...tube, ctrlNet: tube.ctrlNet.map((row, i) => row.map((p, j) => (i === m && j === 5 ? [p[0] * 0.9, p[1] * 0.9, p[2], p[3]] : [...p]))) };
  const before = apart(dent, tube), after = apart(fairWithinLimit(dent, 1, 2).srf, tube);
  assert.ok(after < before * 0.6, `${before} -> ${after}`);
});

test('the default limit is a round number near 1% of the size', () => {
  assert.equal(fairLimitDefault(arch(12)), 1);
  const small = arch(12); small.ctrlNet = small.ctrlNet.map((r) => r.map((p) => [p[0] / 10, p[1] / 10, p[2] / 10, 1]));
  assert.equal(fairLimitDefault(small), 0.1);
});
