import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyPointInSolid, windingNumberByRay } from '../kernel/classify.mjs';
import { windingNumber } from '../kernel/infill.mjs';

// A sphere of radius 30, n x m, with `missing` triangles left out of its middle.
function ball(n, m, missing) {
  const P = [], T = [], weld = (i) => (i < n ? 0 : i >= m * n ? m * n : i);
  for (let i = 0; i <= m; i++) for (let j = 0; j < n; j++) { const a = Math.PI * i / m, b = 2 * Math.PI * j / n; P.push([30 * Math.sin(a) * Math.cos(b), 30 * Math.sin(a) * Math.sin(b), 30 * Math.cos(a)]); }
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) { const a = i * n + j, b = i * n + (j + 1) % n; if (i > 0) T.push([a, a + n, b]); if (i < m - 1) T.push([b, a + n, b + n]); }
  const keep = T.map((t) => t.map(weld)).filter((_, i) => i <= 7000 || i > 7000 + missing);
  return { mesh: { positions: new Float64Array(P.flat()), indices: new Uint32Array(keep.flat()) }, tris: keep.map((t) => t.map((i) => P[i])) };
}
const points = Array.from({ length: 400 }, (_, i) => { const a = i * 2.399963, z = 1 - 2 * (i + 0.5) / 400, r = Math.sqrt(1 - z * z), R = i % 2 ? 20 : 40; return [R * r * Math.cos(a) + 0.01, R * r * Math.sin(a) + 0.02, R * z]; });

test('one ray and the rim give the sum over every triangle', () => {
  for (const missing of [0, 9, 200, 2000]) {
    const { mesh, tris } = ball(120, 60, missing);
    for (const p of points.slice(0, 120)) assert.ok(Math.abs(windingNumberByRay(tris, p) - windingNumber(mesh, p)) < 1e-9, `${missing} missing`);
  }
});

test('a sphere with 200 triangles missing sorts every point, and says where rays disagreed', () => {
  const { tris } = ball(120, 60, 200);
  const r = points.map((p) => classifyPointInSolid(tris, p));
  assert.equal(r.filter((x) => x.region === null).length, 0);
  r.forEach((x, i) => assert.equal(x.region, i % 2 ? 'inside' : 'outside'));
  assert.ok(r.some((x) => x.by === 'winding'));
});

test('a closed mesh never needs it', () => {
  const { tris } = ball(120, 60, 0);
  for (const p of points) assert.equal(classifyPointInSolid(tris, p).by, undefined);
});

test('a point in the mouth of a large hole still gets no answer', () => {
  const { tris } = ball(120, 60, 0), cup = tris.filter((t) => (t[0][2] + t[1][2] + t[2][2]) / 3 < 0);
  assert.equal(classifyPointInSolid(cup, [0.01, 0.02, -2]).region, null);
});

test('a soup wound inward reads the same', () => {
  const { tris } = ball(120, 60, 200), inward = tris.map(([a, b, c]) => [a, c, b]);
  points.forEach((p, i) => assert.equal(classifyPointInSolid(inward, p).region, i % 2 ? 'inside' : 'outside'));
});
