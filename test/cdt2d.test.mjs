import test from 'node:test';
import assert from 'node:assert/strict';
import { CDT2D, orient2dSign } from '../kernel/cdt2d.mjs';
import { pointInUVPolygon } from '../kernel/trim.mjs';

function lcg(seed) { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

function checkValid(cdt) {
  const { V, N, X, Y } = cdt;
  for (let t = 0; t < cdt.nt; t++) {
    const a = V[3 * t], b = V[3 * t + 1], c = V[3 * t + 2];
    assert.equal(orient2dSign(X[a], Y[a], X[b], Y[b], X[c], Y[c]), 1, `triangle ${t} is not counterclockwise`);
    for (let i = 0; i < 3; i++) {
      const n = N[3 * t + i];
      if (n < 0) continue;
      const p = V[3 * t + i], q = V[3 * t + (i + 1) % 3];
      let found = false;
      for (let j = 0; j < 3; j++) if (N[3 * n + j] === t && V[3 * n + j] === q && V[3 * n + (j + 1) % 3] === p) found = true;
      assert.ok(found, `neighbor ${n} of ${t} does not point back across the same edge`);
    }
  }
}

test('orient2dSign: exact on inputs where the naive determinant rounds to the wrong sign', () => {
  // Points on the line y = x, perturbed by one ULP: the float determinant of
  // such near-collinear triples is dominated by rounding.
  const a = 0.5, b = 12, c = 24;
  assert.equal(orient2dSign(a, a, b, b, c, c), 0);
  const up = c + c * Number.EPSILON;
  assert.equal(orient2dSign(a, a, b, b, c, up), 1);
  assert.equal(orient2dSign(a, a, b, b, up, c), -1);
});

test('CDT2D: a random point set triangulates validly and is Delaunay', () => {
  const rnd = lcg(7);
  const cdt = new CDT2D(16);
  cdt.initBox(0, 0, 1, 1);
  for (let i = 0; i < 500; i++) cdt.insertPoint(rnd(), rnd());
  checkValid(cdt);
  const { V, N } = cdt;
  for (let t = 0; t < cdt.nt; t++) for (let i = 0; i < 3; i++) {
    const n = N[3 * t + i];
    if (n < 0) continue;
    let j = 0; while (N[3 * n + j] !== t) j++;
    const d = V[3 * n + (j + 2) % 3];
    assert.equal(cdt.inCircle(V[3 * t], V[3 * t + 1], V[3 * t + 2], d), 0, 'a vertex lies inside a circumcircle');
  }
});

test('CDT2D: constrained segments are recovered, and inside is the polygon minus its hole', () => {
  const rnd = lcg(11);
  const outer = [], hole = [];
  for (let i = 0; i < 40; i++) { const a = 2 * Math.PI * i / 40; outer.push([0.5 + 0.45 * Math.cos(a), 0.5 + 0.3 * Math.sin(a)]); }
  for (let i = 0; i < 17; i++) { const a = -2 * Math.PI * i / 17; hole.push([0.4 + 0.1 * Math.cos(a), 0.55 + 0.08 * Math.sin(a)]); }
  const cdt = new CDT2D(16);
  cdt.initBox(0, 0, 1, 1);
  // Scattered points first, so the boundary segments are not edges yet.
  for (let i = 0; i < 300; i++) cdt.insertPoint(rnd(), rnd());
  const ids = (loop) => loop.map(([x, y]) => cdt.insertPoint(x, y));
  const oi = ids(outer), hi = ids(hole);
  for (const l of [oi, hi]) for (let i = 0; i < l.length; i++) assert.ok(cdt.insertSegment(l[i], l[(i + 1) % l.length]));
  cdt.classify();
  cdt.delaunayAll();
  checkValid(cdt);
  for (const l of [oi, hi]) for (let i = 0; i < l.length; i++) {
    const e = cdt.findEdge(l[i], l[(i + 1) % l.length]) || cdt.findEdge(l[(i + 1) % l.length], l[i]);
    assert.ok(e && cdt.C[3 * e.t + e.i], `segment ${i} is not a constrained edge`);
  }
  let area = 0;
  for (let t = 0; t < cdt.nt; t++) {
    const k = 3 * t, a = cdt.V[k], b = cdt.V[k + 1], c = cdt.V[k + 2];
    const cx = (cdt.X[a] + cdt.X[b] + cdt.X[c]) / 3, cy = (cdt.Y[a] + cdt.Y[b] + cdt.Y[c]) / 3;
    const inPoly = pointInUVPolygon(outer, cx, cy) === 'inside' && pointInUVPolygon(hole, cx, cy) === 'outside';
    assert.equal(!!cdt.inside[t], inPoly, `triangle ${t} classified wrongly`);
    if (cdt.inside[t]) area += 0.5 * ((cdt.X[b] - cdt.X[a]) * (cdt.Y[c] - cdt.Y[a]) - (cdt.X[c] - cdt.X[a]) * (cdt.Y[b] - cdt.Y[a]));
  }
  const shoelace = (l) => { let s = 0; for (let i = 0; i < l.length; i++) { const p = l[i], q = l[(i + 1) % l.length]; s += p[0] * q[1] - q[0] * p[1]; } return s / 2; };
  assert.ok(Math.abs(area - (shoelace(outer) + shoelace(hole))) < 1e-12, `inside area ${area}`);
});

test('CDT2D: collinear points on a constraint split it instead of crossing it', () => {
  const cdt = new CDT2D(16);
  cdt.initBox(0, 0, 4, 1);
  const pts = [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [4, 1], [0, 1]].map(([x, y]) => cdt.insertPoint(x, y));
  assert.ok(cdt.insertSegment(pts[0], pts[4]));
  for (let i = 0; i < 4; i++) assert.ok(cdt.findEdge(pts[i], pts[i + 1]) || cdt.findEdge(pts[i + 1], pts[i]));
  checkValid(cdt);
});
