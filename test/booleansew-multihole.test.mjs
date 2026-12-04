import test from 'node:test';
import assert from 'node:assert';
import { fragmentUVLoops, sewFragments } from '../kernel/booleansew.mjs';
import { polylineSelfIntersects, pointInUVPolygon } from '../kernel/trim.mjs';

// A fragment with any number of holes is split into simple faces that tile it
// exactly: no loop visits a point twice or crosses itself, every point of the
// region lies in exactly one piece and no point outside it lies in any, every
// original boundary edge is used once in its own direction, and every new edge
// is used twice, once each way, with the same two points on both sides.

function quadSurface(p00, p10, p11, p01) {
  const w = (p) => [p[0], p[1], p[2], 1];
  return { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[w(p00), w(p01)], [w(p10), w(p11)]] };
}
const FLAT = quadSurface([0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]);

const area = (loop) => {
  let a = 0;
  for (let i = 0; i < loop.length; i++) { const p = loop[i], q = loop[(i + 1) % loop.length]; a += p[0] * q[1] - q[0] * p[1]; }
  return a / 2;
};
// A hole is wound against the outer loop (clockwise under a counter-clockwise outer).
const circle = (cu, cv, r, n = 24) => Array.from({ length: n }, (_, k) => {
  const t = -2 * Math.PI * k / n;
  return [cu + r * Math.cos(t), cv + r * Math.sin(t)];
});
const square = (u0, v0, u1, v1) => [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];
const RECT = [[0, 0], [1, 0], [1, 1], [0, 1]];
// The same rectangle with its sides sampled, as a refined domain boundary arrives.
const denseRect = (n = 8) => {
  const out = [];
  for (let k = 0; k < n; k++) out.push([k / n, 0]);
  for (let k = 0; k < n; k++) out.push([1, k / n]);
  for (let k = 0; k < n; k++) out.push([1 - k / n, 1]);
  for (let k = 0; k < n; k++) out.push([0, 1 - k / n]);
  return out;
};

const key = (p) => `${p[0]},${p[1]}`;
function checkTiling(outer, holes, loops, label, N = 97) {
  // Simple loops.
  for (const [i, loop] of loops.entries()) {
    assert.ok(loop.length >= 3, `${label}: piece ${i} has ${loop.length} corners`);
    assert.equal(new Set(loop.map(key)).size, loop.length, `${label}: piece ${i} visits a point twice`);
    assert.ok(!polylineSelfIntersects(loop), `${label}: piece ${i} crosses itself`);
    assert.ok(area(loop) > 0, `${label}: piece ${i} is wound as the outer loop is`);
  }
  // Area: the pieces sum to the outer less the holes.
  const expected = Math.abs(area(outer)) - holes.reduce((a, h) => a + Math.abs(area(h)), 0);
  const total = loops.reduce((a, l) => a + Math.abs(area(l)), 0);
  assert.ok(Math.abs(total - expected) < 1e-12, `${label}: pieces' area ${total} vs ${expected}`);
  // Coverage: on a lattice offset from every boundary, each point of the
  // region lies in exactly one piece and each point outside it in none.
  for (let a = 0; a < N; a++) {
    for (let b = 0; b < N; b++) {
      const u = (a + 0.37) / N, v = (b + 0.59) / N;
      const inRegion = pointInUVPolygon(outer, u, v) === 'inside' && holes.every((h) => pointInUVPolygon(h, u, v) === 'outside');
      const states = loops.map((l) => pointInUVPolygon(l, u, v));
      if (states.some((s) => s !== 'inside' && s !== 'outside')) continue; // on a bridge
      const count = states.filter((s) => s === 'inside').length;
      assert.equal(count, inRegion ? 1 : 0, `${label}: (${u.toFixed(4)}, ${v.toFixed(4)}) lies in ${count} pieces, region ${inRegion}`);
    }
  }
  // Edges: originals once, forward; every other edge twice, once each way.
  const use = new Map();
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const k = `${key(loop[i])}>${key(loop[(i + 1) % loop.length])}`;
      use.set(k, (use.get(k) || 0) + 1);
    }
  }
  const original = new Set();
  const outerSign = Math.sign(area(outer));
  for (const l of [outer, ...holes.map((h) => (Math.sign(area(h)) === outerSign ? h.slice().reverse() : h))]) {
    for (let i = 0; i < l.length; i++) original.add(`${key(l[i])}>${key(l[(i + 1) % l.length])}`);
  }
  for (const k of original) assert.equal(use.get(k), 1, `${label}: original edge ${k} used ${use.get(k) || 0} times`);
  let cuts = 0;
  for (const [k, n] of use) {
    if (original.has(k)) continue;
    const [a, b] = k.split('>');
    assert.equal(n, 1, `${label}: cut edge ${k} used ${n} times one way`);
    assert.equal(use.get(`${b}>${a}`), 1, `${label}: cut edge ${k} has no partner with identical points the other way`);
    cuts++;
  }
  assert.equal(cuts, 4 * holes.length, `${label}: two bridges per hole, each used both ways`);
}

const CASES = {
  'two holes side by side': [RECT, [circle(0.3, 0.5, 0.12), circle(0.7, 0.5, 0.12)]],
  'two holes, one above the other': [RECT, [square(0.4, 0.15, 0.6, 0.35), square(0.4, 0.65, 0.6, 0.85)]],
  'two holes staggered so their u and v ranges both overlap': [RECT, [circle(0.4, 0.4, 0.1), circle(0.55, 0.55, 0.1)]],
  'three holes in a row, as two screw holes and a port': [denseRect(), [circle(0.2, 0.5, 0.03), circle(0.5, 0.5, 0.1), circle(0.8, 0.5, 0.03)]],
  'three holes staggered diagonally': [RECT, [circle(0.25, 0.25, 0.1), circle(0.4, 0.4, 0.1), circle(0.55, 0.55, 0.1)]],
  'five holes, two against the outer edge': [RECT, [
    square(0.002, 0.4, 0.1, 0.6), circle(0.3, 0.3, 0.08), circle(0.45, 0.42, 0.06),
    circle(0.7, 0.7, 0.15), square(0.85, 0.05, 0.99, 0.2)]],
  'five holes in a cross, the middle one enclosed by the others': [RECT, [
    circle(0.5, 0.5, 0.08), circle(0.5, 0.25, 0.08), circle(0.5, 0.75, 0.08), circle(0.25, 0.5, 0.08), circle(0.75, 0.5, 0.08)]],
  'five holes in an L-shaped outer': [[[0, 0], [1, 0], [1, 0.4], [0.4, 0.4], [0.4, 1], [0, 1]], [
    circle(0.2, 0.2, 0.08), circle(0.2, 0.6, 0.08), circle(0.2, 0.85, 0.06), circle(0.6, 0.2, 0.08), circle(0.85, 0.2, 0.08)]],
};

for (const [label, [outer, holes]] of Object.entries(CASES)) {
  test(`${holes.length} holes: ${label}`, () => {
    const res = fragmentUVLoops(FLAT, { outer, holes });
    assert.ok(res.ok, res.reason);
    checkTiling(outer, holes, res.uvLoops, label);
  });
}

test('a hole wound the same way as the outer loop bounds the same region', () => {
  const holes = [circle(0.3, 0.5, 0.12).reverse(), circle(0.7, 0.5, 0.12)];
  const res = fragmentUVLoops(FLAT, { outer: RECT, holes });
  assert.ok(res.ok, res.reason);
  checkTiling(RECT, holes, res.uvLoops, 'mixed winding');
});

test('many random disjoint holes tile, or refuse by name — never a wrong tiling', () => {
  let seed = 12345;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  let built = 0;
  for (let trial = 0; trial < 40; trial++) {
    const holes = [];
    const discs = [];
    const want = 2 + (trial % 6);
    for (let tries = 0; holes.length < want && tries < 400; tries++) {
      const r = 0.02 + 0.1 * rand();
      const c = [r + 0.003 + (1 - 2 * r - 0.006) * rand(), r + 0.003 + (1 - 2 * r - 0.006) * rand()];
      if (discs.some(([d, s]) => Math.hypot(d[0] - c[0], d[1] - c[1]) < r + s + 0.004)) continue;
      discs.push([c, r]);
      holes.push(circle(c[0], c[1], r, 8 + Math.floor(rand() * 20)));
    }
    const res = fragmentUVLoops(FLAT, { outer: RECT, holes });
    if (!res.ok) {
      assert.match(res.reason, /holes? /, `trial ${trial}: a refusal names the holes`);
      continue;
    }
    checkTiling(RECT, holes, res.uvLoops, `trial ${trial}`, 41);
    built++;
  }
  assert.equal(built, 40, 'every random configuration of disjoint holes splits');
});

// The end-to-end form: a 10 x 10 x 2 slab with three square through-holes, as
// six-plus-twelve flat faces sharing edges only by position. Top and bottom
// each carry three holes; the sew must close it with every edge paired and
// the Euler characteristic of a genus-3 solid, 2 - 2*3.
test('a slab with three through-holes sews into one closed solid', () => {
  const L = 10, T = 2;
  const holes = [[2, 2, 3.5, 3.5], [4.5, 3, 5.5, 7], [6.5, 6.5, 8, 8]];
  const c = (x, y, z) => [x, y, z];
  const faces = [];
  const toUV = (h, flip) => {
    const [x0, y0, x1, y1] = h.map((v) => v / L);
    return flip ? square(x0, y0, x1, y1).reverse() : square(x0, y0, x1, y1);
  };
  faces.push({ srf: quadSurface(c(0, 0, 0), c(L, 0, 0), c(L, L, 0), c(0, L, 0)), outer: RECT, holes: holes.map((h) => toUV(h)) });
  faces.push({ srf: quadSurface(c(0, 0, T), c(L, 0, T), c(L, L, T), c(0, L, T)), outer: RECT, holes: holes.map((h) => toUV(h)) });
  faces.push({ srf: quadSurface(c(0, 0, 0), c(L, 0, 0), c(L, 0, T), c(0, 0, T)), outer: RECT });
  faces.push({ srf: quadSurface(c(0, L, 0), c(L, L, 0), c(L, L, T), c(0, L, T)), outer: RECT });
  faces.push({ srf: quadSurface(c(0, 0, 0), c(0, L, 0), c(0, L, T), c(0, 0, T)), outer: RECT });
  faces.push({ srf: quadSurface(c(L, 0, 0), c(L, L, 0), c(L, L, T), c(L, 0, T)), outer: RECT });
  for (const [x0, y0, x1, y1] of holes) {
    faces.push({ srf: quadSurface(c(x0, y0, 0), c(x1, y0, 0), c(x1, y0, T), c(x0, y0, T)), outer: RECT });
    faces.push({ srf: quadSurface(c(x0, y1, 0), c(x1, y1, 0), c(x1, y1, T), c(x0, y1, T)), outer: RECT });
    faces.push({ srf: quadSurface(c(x0, y0, 0), c(x0, y1, 0), c(x0, y1, T), c(x0, y0, T)), outer: RECT });
    faces.push({ srf: quadSurface(c(x1, y0, 0), c(x1, y1, 0), c(x1, y1, T), c(x1, y0, T)), outer: RECT });
  }
  const res = sewFragments(faces);
  assert.ok(res.ok, `${res.verdict}: ${res.reason}`);
  assert.equal(res.stats.nakedEdges ?? res.stats.nakedEdgeCount, 0, 'no naked edges');
  assert.equal(res.stats.chi, 2 - 2 * holes.length, 'a closed genus-3 shell');
});
