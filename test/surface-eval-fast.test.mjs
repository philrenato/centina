// The surface and curve evaluators against the book's formulas written out
// plainly, to the last bit, and the closest-point search's kept seed grid
// against a net edited in place.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { findSpan } from '../kernel/basis.mjs';
import { surfacePoint, surfacePointAndPartials, surfacePointGrid, closestPointOnSurface } from '../kernel/surface.mjs';
import { curvePoint } from '../kernel/curve.mjs';

// A2.3 as printed: the whole ndu matrix, then the derivative rows.
function plainDers(i, u, p, U) {
  const ndu = Array.from({ length: p + 1 }, () => new Array(p + 1).fill(0)), left = [], right = [];
  ndu[0][0] = 1;
  for (let j = 1; j <= p; j++) {
    left[j] = u - U[i + 1 - j]; right[j] = U[i + j] - u;
    let saved = 0;
    for (let r = 0; r < j; r++) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const t = ndu[r][j - 1] / ndu[j][r];
      ndu[r][j] = saved + right[r + 1] * t;
      saved = left[j - r] * t;
    }
    ndu[j][j] = saved;
  }
  const d = [];
  for (let r = 0; r <= p; r++) {
    let s = 0;
    if (r >= 1) s = (1 / ndu[p][r - 1]) * ndu[r - 1][p - 1];
    if (r <= p - 1) s += (-1 / ndu[p][r]) * ndu[r][p - 1];
    d.push(s * p);
  }
  return [ndu.map((row) => row[p]), d];
}
function plainEval(s, u, v) {
  const a = findSpan(s.ctrlNet.length - 1, s.degU, u, s.knotsU), b = findSpan(s.ctrlNet[0].length - 1, s.degV, v, s.knotsV);
  const [Nu, Du] = plainDers(a, u, s.degU, s.knotsU), [Nv, Dv] = plainDers(b, v, s.degV, s.knotsV);
  const S = [0, 0, 0, 0], Su = [0, 0, 0, 0], Sv = [0, 0, 0, 0], T = [0, 0, 0, 0];
  const at = (k, l) => { const [x, y, z, w] = s.ctrlNet[a - s.degU + k][b - s.degV + l]; return [x * w, y * w, z * w, w]; };
  for (let l = 0; l <= s.degV; l++) {
    const t = [0, 0, 0, 0];
    for (let k = 0; k <= s.degU; k++) at(k, l).forEach((c, i) => { t[i] += Nu[k] * c; });
    t.forEach((c, i) => { T[i] += Nv[l] * c; });
  }
  for (let k = 0; k <= s.degU; k++) for (let l = 0; l <= s.degV; l++) at(k, l).forEach((c, i) => { S[i] += Nu[k] * Nv[l] * c; Su[i] += Du[k] * Nv[l] * c; Sv[i] += Nu[k] * Dv[l] * c; });
  const P = [0, 1, 2].map((i) => S[i] / S[3]);
  return { alone: [0, 1, 2].map((i) => T[i] / T[3]), point: P, su: P.map((x, i) => (Su[i] - Su[3] * x) / S[3]), sv: P.map((x, i) => (Sv[i] - Sv[3] * x) / S[3]) };
}
let seed = 3;
const R = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
const net = (nu, nv, rational) => Array.from({ length: nu }, (_, i) => Array.from({ length: nv }, (_, j) => [i + R() / 2, j + R() / 2, R() * 3, rational ? 0.2 + R() * 2 : 1]));
const SURFACES = {
  'clamped cubic': { degU: 3, degV: 3, knotsU: [0, 0, 0, 0, 1, 2, 3, 3, 3, 3], knotsV: [0, 0, 0, 0, 1, 1, 2, 2, 2, 2], ctrlNet: net(6, 6, false) },
  'rational, repeated knots': { degU: 2, degV: 4, knotsU: [0, 0, 0, 1, 1, 2, 2, 2], knotsV: [0, 0, 0, 0, 0, 1, 1, 3, 3, 3, 3, 3], ctrlNet: net(5, 7, true) },
  'unclamped': { degU: 3, degV: 1, knotsU: [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6], knotsV: [0, 0, 1, 2, 2], ctrlNet: net(6, 3, true) },
  'degree 17': { degU: 17, degV: 2, knotsU: [...Array(18).fill(0), ...Array(18).fill(1)], knotsV: [0, 0, 0, 1, 1, 1], ctrlNet: net(18, 3, true) },
};

test('point, partials and grid are the plain formulas, bit for bit', () => {
  for (const [name, s] of Object.entries(SURFACES)) {
    const lo = [s.knotsU[s.degU], s.knotsV[s.degV]], hi = [s.knotsU.at(-1 - s.degU), s.knotsV.at(-1 - s.degV)];
    const us = [lo[0], hi[0], 1], vs = [lo[1], hi[1], 1];
    for (let i = 0; i < 40; i++) { us.push(lo[0] + (hi[0] - lo[0]) * R()); vs.push(lo[1] + (hi[1] - lo[1]) * R()); }
    const grid = surfacePointGrid(s, us, vs);
    us.forEach((u, a) => vs.forEach((v, b) => {
      const want = plainEval(s, u, v), o = (a * vs.length + b) * 3;
      assert.deepEqual(surfacePoint(s, u, v), want.alone, `${name}: point at ${u}, ${v}`);
      assert.deepEqual([...grid.subarray(o, o + 3)], want.alone, `${name}: grid at ${u}, ${v}`);
      const { point, su, sv } = surfacePointAndPartials(s, u, v);
      assert.deepEqual({ point, su, sv }, { point: want.point, su: want.su, sv: want.sv }, `${name}: partials at ${u}, ${v}`);
    }));
  }
});

test('a curve point reads only its own span of control points', () => {
  const ctrlPts = Array.from({ length: 50 }, (_, i) => [i, i % 3, 0, 1]);
  const crv = { degree: 3, knots: [0, 0, 0, ...Array.from({ length: 48 }, (_, i) => i), 47, 47, 47], ctrlPts };
  let reads = 0;
  const counted = { ...crv, ctrlPts: new Proxy(ctrlPts, { get: (t, k) => { if (/^\d+$/.test(String(k))) reads++; return t[k]; } }) };
  assert.deepEqual(curvePoint(counted, 20.3), curvePoint(crv, 20.3));
  assert.ok(reads <= 8, `${reads} control points read for a cubic`);
});

test('closest point follows a control point, a weight and a knot changed in place', () => {
  const s = structuredClone(SURFACES['rational, repeated knots']);
  const ask = (t) => closestPointOnSurface(s, t);
  const fresh = (t) => closestPointOnSurface(structuredClone(s), t);
  const target = [2, 3, 5];
  assert.deepEqual(ask(target), fresh(target));
  s.ctrlNet[2][3][2] += 4; assert.deepEqual(ask(target), fresh(target), 'a moved point');
  s.ctrlNet[1][4][3] = 9; assert.deepEqual(ask(target), fresh(target), 'a changed weight');
  s.knotsV[7] = 2; assert.deepEqual(ask(target), fresh(target), 'a moved knot');
  assert.deepEqual(closestPointOnSurface(s, target, { gridU: 5, gridV: 7 }), closestPointOnSurface(structuredClone(s), target, { gridU: 5, gridV: 7 }), 'another grid');
});
