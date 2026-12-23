// A face that wraps a whole period and has a hole across the seam: the hole is
// cut into the outer loop (or the seam moves clear of it), losing no area, and
// the two sides of the seam still describe one edge.
import test from 'node:test';
import assert from 'node:assert/strict';
import { surfacePoint, surfaceClosure } from '../kernel/surface.mjs';
import { cutSeamHoles } from '../kernel/surfaceknots.mjs';
import { signedArea2D, trimLoopsValid } from '../kernel/trim.mjs';
import { makeArc, revolve } from '../kernel/primitives.mjs';

const TAU = 2 * Math.PI;
const line = { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[5, 0, 0, 1], [5, 0, 20, 1]] };
const cylinder = () => revolve(line, [0, 0, 0], [0, 0, 1], 0, TAU);
const torus = () => revolve(makeArc([10, 0, 0], [1, 0, 0], [0, 0, 1], 3, 0, TAU, 4), [0, 0, 0], [0, 0, 1], 0, TAU);
const domain = (s) => [s.knotsU[0], s.knotsU.at(-1), s.knotsV[0], s.knotsV.at(-1)];
// A revolve is closed in v; transposing the net gives the same shape closed in u.
const transpose = (s) => ({ degU: s.degV, degV: s.degU, knotsU: s.knotsV, knotsV: s.knotsU, ctrlNet: s.ctrlNet[0].map((_, j) => s.ctrlNet.map((row) => row[j])) });
// Loops are written as (around, across) fractions and mapped to (u,v). Swapping
// the two coordinates mirrors a loop, so it is reversed to keep its winding.
const place = (s, axis, pts) => {
  const d = domain(s), [a0, a1] = [d[axis * 2], d[axis * 2 + 1]], [b0, b1] = [d[2 - axis * 2], d[3 - axis * 2]];
  const out = pts.map(([f, g]) => { const q = [0, 0]; q[axis] = a0 + (a1 - a0) * f; q[1 - axis] = b0 + (b1 - b0) * g; return q; });
  return axis ? out.reverse() : out;
};
const band = (s, axis, lower = () => 0, upper = () => 1, n = 32) => {
  const pts = [];
  for (let i = 0; i <= n; i++) pts.push([i / n, lower(i / n)]);
  // sampled along the seam too, as an imported loop is
  for (let i = 1; i < n; i++) pts.push([1, lower(1) + ((upper(1) - lower(1)) * i) / n]);
  for (let i = 0; i <= n; i++) pts.push([1 - i / n, upper(1 - i / n)]);
  for (let i = 1; i < n; i++) pts.push([0, upper(0) + ((lower(0) - upper(0)) * i) / n]);
  return place(s, axis, pts);
};
// clockwise, centered at the fractions (f, g)
const circle = (s, axis, f, g, r = 0.1, n = 64) => place(s, axis, Array.from({ length: n }, (_, i) => {
  const a = -(i / n) * TAU;
  return [f + r * Math.cos(a), g + r * Math.sin(a)];
}));
const area = (outer, holes) => Math.abs(signedArea2D(outer)) - holes.reduce((a, h) => a + Math.abs(signedArea2D(h)), 0);
// the intervals a loop runs along the seam side p[axis] = x
const sideRuns = (loop, axis, x) => loop.flatMap((a, i) => {
  const b = loop[(i + 1) % loop.length], o = 1 - axis;
  return Math.abs(a[axis] - x) < 1e-9 && Math.abs(b[axis] - x) < 1e-9 ? [[Math.min(a[o], b[o]), Math.max(a[o], b[o])]] : [];
}).sort((p, q) => p[0] - q[0]);
const inside = (s, loops) => {
  const [u0, u1, v0, v1] = domain(s);
  return loops.flat().every(([u, v]) => u >= u0 - 1e-9 && u <= u1 + 1e-9 && v >= v0 - 1e-9 && v <= v1 + 1e-9);
};

function checkCut(srf, axis, outer, holes) {
  const c = surfaceClosure(srf);
  const before = area(outer, holes);
  const got = cutSeamHoles(srf, outer, holes, [c.closedU, c.closedV]);
  assert.ok(got);
  assert.ok(Math.abs(area(got.outer, got.holes) - before) <= 1e-9 * before, `area ${area(got.outer, got.holes)} vs ${before}`);
  const valid = trimLoopsValid([got.outer, ...got.holes]);
  assert.ok(valid.ok, valid.reason);
  assert.ok(inside(got.srf, [got.outer, ...got.holes]));
  const d = domain(got.srf), x = d[axis * 2], y = d[axis * 2 + 1];
  const lo = sideRuns(got.outer, axis, x), hi = sideRuns(got.outer, axis, y);
  assert.ok(lo.length);
  // the two sides cover the same stretches, however they are sampled
  const joined = (runs) => runs.reduce((out, [a, b]) => {
    if (out.length && a - out.at(-1)[1] < 1e-9) out.at(-1)[1] = b;
    else out.push([a, b]);
    return out;
  }, []);
  const l = joined(lo), h = joined(hi);
  assert.equal(l.length, h.length);
  l.forEach((run, i) => run.forEach((t, k) => {
    assert.ok(Math.abs(t - h[i][k]) < 1e-9);
    const a = surfacePoint(got.srf, ...(axis ? [t, x] : [x, t])), b = surfacePoint(got.srf, ...(axis ? [t, y] : [y, t]));
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-9);
  }));
  return got;
}

// A rim off the domain's side: the boundary is the face's own, and the seam stays.
const rimmed = (s, axis) => band(s, axis, () => 0.02, () => 0.98);

for (const [axis, make] of [[1, cylinder], [0, () => transpose(cylinder())]]) {
  const dir = 'uv'[axis];
  test(`closed in ${dir}: a whole band moves its seam clear and the hole stays a hole`, () => {
    const s = make();
    const c = surfaceClosure(s);
    const before = area(band(s, axis), [circle(s, axis, 0, 0.5)]);
    const got = cutSeamHoles(s, band(s, axis), [circle(s, axis, 0, 0.5)], [c.closedU, c.closedV]);
    assert.notEqual(got.srf, s);
    assert.equal(got.holes.length, 1);
    assert.ok(Math.abs(area(got.outer, got.holes) - before) <= 1e-9 * before);
    assert.ok(trimLoopsValid([got.outer, ...got.holes]).ok);
    const d = domain(got.srf);
    for (const p of got.holes[0]) assert.ok(p[axis] > d[axis * 2] && p[axis] < d[axis * 2 + 1]);
  });
  test(`closed in ${dir}: one hole across the seam becomes a notch on each side`, () => {
    const s = make();
    const got = checkCut(s, axis, rimmed(s, axis), [circle(s, axis, 0, 0.5)]);
    assert.equal(got.holes.length, 0);
    assert.equal(got.srf, s);
  });
  test(`closed in ${dir}: a hole written one period away, and one clear of the seam`, () => {
    const s = make();
    assert.equal(checkCut(s, axis, rimmed(s, axis), [circle(s, axis, 1, 0.3), circle(s, axis, 0.5, 0.5)]).holes.length, 1);
  });
  test(`closed in ${dir}: two holes across the seam are cut in order`, () => {
    const s = make();
    assert.equal(checkCut(s, axis, rimmed(s, axis), [circle(s, axis, 0.02, 0.7), circle(s, axis, -0.03, 0.25)]).holes.length, 0);
  });
  test(`closed in ${dir}: a band with wavy rims keeps them`, () => {
    const s = make(), wave = (f) => 0.05 * Math.cos(TAU * f);
    checkCut(s, axis, band(s, axis, (f) => 0.1 + wave(f), (f) => 0.9 + wave(f), 64), [circle(s, axis, 0, 0.5)]);
  });
}

// A whole torus has no boundary of its own, so both seams move clear instead.
test('a torus hole over the corner of both seams', () => {
  const s = torus();
  const c = surfaceClosure(s);
  const before = area(band(s, 1), [circle(s, 1, 0, 0)]);
  const got = cutSeamHoles(s, band(s, 1), [circle(s, 1, 0, 0)], [c.closedU, c.closedV]);
  assert.equal(got.holes.length, 1);
  assert.ok(Math.abs(area(got.outer, got.holes) - before) <= 1e-9 * before);
  assert.ok(trimLoopsValid([got.outer, ...got.holes]).ok);
  const [u0, u1, v0, v1] = domain(got.srf);
  for (const [u, v] of got.holes[0]) assert.ok(u > u0 && u < u1 && v > v0 && v < v1);
});
test('holes that leave no free stretch around a torus are cut as notches', () => {
  const s = torus();
  const holes = [0, 0.2, 0.4, 0.6, 0.8].map((f, i) => circle(s, 1, f, 0.3 + 0.1 * (i % 2), 0.12));
  assert.equal(checkCut(s, 1, band(s, 1), holes).holes.length, 4);
});
test('a hole that reaches a rim is refused', () => {
  const s = cylinder();
  assert.equal(cutSeamHoles(s, band(s, 1), [circle(s, 1, 0, 0.02)], [false, true]), null);
});
test('an outer loop that does not wrap the period is refused', () => {
  const s = cylinder();
  assert.equal(cutSeamHoles(s, place(s, 1, [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]), [circle(s, 1, 0, 0.5)], [false, true]), null);
});
