import test from 'node:test';
import assert from 'node:assert/strict';
import { cutAndFlattenGores, cutAndFlattenNurbsSurface } from '../kernel/seam.mjs';
import { flattenLSCM, flatteningDistortion, injectiveLayout, layoutOutlineCrossings } from '../kernel/flatten.mjs';

const knots = (n, p) => { const k = Array(p + 1).fill(0); for (let i = 1; i < n - p; i++) k.push(i / (n - p)); return k.concat(Array(p + 1).fill(1)); };
function ramp(turns, n = 40) {
  const net = [];
  for (let i = 0; i < n; i++) { const a = 2 * Math.PI * turns * i / (n - 1); net.push([20, 50].map((r) => [r * Math.cos(a), r * Math.sin(a), 15 * turns * i / (n - 1), 1])); }
  return { degU: 3, degV: 1, knotsU: knots(n, 3), knotsV: [0, 0, 1, 1], ctrlNet: net };
}
function spike(h, n = 25) {
  const U = knots(n, 3), g = (i) => (U[i + 1] + U[i + 2] + U[i + 3]) / 3 * 100 - 50;
  return { degU: 3, degV: 3, knotsU: U, knotsV: U, ctrlNet: Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => [g(i), g(j), h * Math.exp(-(g(i) ** 2 + g(j) ** 2) / 50), 1])) };
}
function sheet(nu, nv, f) {
  const positions = [], faces = [], id = (i, j) => i * (nv + 1) + j;
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) positions.push(f(i / nu, j / nv));
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
  return { positions, faces };
}

test('a ramp of more than one turn reports its crossings, with no triangle reversed', () => {
  const clear = cutAndFlattenNurbsSurface(ramp(0.8), { uRes: 60, vRes: 8 }), over = cutAndFlattenNurbsSurface(ramp(1.4), { uRes: 60, vRes: 8 });
  assert.equal(clear.crossings.length, 0);
  assert.ok(over.crossings.length > 0);
  assert.equal(over.distortion.flippedTriangles, 0);
  assert.ok(over.distortion.edge.maxRelErr < 0.02, 'the pattern is true, not squeezed clear');
});

test('cuts clear it', () => {
  for (const turns of [1.1, 1.4, 2.2]) {
    const clear = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].find((cuts) => !cutAndFlattenGores(ramp(turns), { uRes: 60, vRes: 8, cuts }).crossings.length);
    assert.ok(clear, `${turns} turns: no count up to 12 clears it`);
  }
});

test('a deep spike unrolls with no reversed triangle', () => {
  const r = cutAndFlattenNurbsSurface(spike(80), { uRes: 40, vRes: 40 });
  assert.ok(r.unfolded > 0, 'the conformal layout reversed some');
  assert.equal(r.distortion.flippedTriangles, 0);
  assert.equal(r.crossings.length, 0);
});

test('25 mm ripples and a 160 degree cap', () => {
  const ripple = sheet(40, 40, (u, v) => [100 * u, 100 * v, 25 * Math.sin(18 * u) * Math.cos(14 * v)]);
  const cap = sheet(14, 14, (u, v) => { const x = 2 * u - 1, y = 2 * v - 1, m = Math.max(Math.abs(x), Math.abs(y)), l = Math.hypot(x, y) || 1, a = m * 160 * Math.PI / 180; return [50 * Math.sin(a) * x / l, 50 * Math.sin(a) * y / l, 50 * Math.cos(a)]; });
  for (const [name, m] of [['ripple', ripple], ['cap', cap]]) {
    const was = flattenLSCM(m, {}).distortion.flippedTriangles, r = injectiveLayout(m.positions, m.faces);
    assert.ok(was > 0, `${name}: LSCM reverses ${was}`);
    assert.equal(flatteningDistortion(m.positions, m.faces, r.uv).flippedTriangles, 0, name);
    assert.equal(layoutOutlineCrossings(m.faces, r.uv).length, 0, name);
  }
});

test('on a surface that unrolls exactly the injective layout is an isometry', () => {
  const m = sheet(30, 10, (u, v) => [20 * Math.cos(3 * u), 20 * Math.sin(3 * u), 30 * v]);
  const r = injectiveLayout(m.positions, m.faces, { tolerance: 1e-9 });
  assert.ok(flatteningDistortion(m.positions, m.faces, r.uv).edge.maxRelErr < 2e-3);
});

test('a layout that reverses nothing is left exactly as it was', () => {
  const s = spike(15), r = cutAndFlattenNurbsSurface(s, { uRes: 24, vRes: 24 });
  assert.equal(r.unfolded, undefined);
  assert.deepEqual(r.uv, flattenLSCM({ positions: r.positions, faces: r.faces }, {}).uv);
});
