// Solids read again from their own faces: a cut's edges stay the ones its two faces
// share, every closed solid meshes watertight from them, and an egg can be shelled.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { solidBoolean, bodyVolume, outlineBody, sewSolid } from '../kernel/solidbool.mjs';
import { outlineSolid } from '../kernel/solidcut.mjs';
import { shellFaces } from '../kernel/solidshell.mjs';
import { solidToBrepRecord } from '../kernel/breprecord.mjs';
import { tessellateBrep } from '../kernel/brepmesh.mjs';
import { revolve, makeCircle, extrude } from '../kernel/primitives.mjs';
import { surfacePoint, closestPointOnSurface } from '../kernel/surface.mjs';
import { trivialTrimLoop } from '../kernel/trim.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';

const PI = Math.PI, X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1], H = Math.SQRT1_2;
const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
const solid = (faces, n = 24) => ({ faces, triangles: faces.flatMap((f) => tessellateTrimmedSurface(f.srf, f.trimLoop ?? trivialTrimLoop(f.srf), n, n, f.trimHoles ?? []).map((t) => t.map((v) => v.position))) });
const again = (r) => solid(r.fragments.map((f) => ({ srf: f.srf, trimLoop: f.outer, trimHoles: f.holes })));
const ring = (n) => Array.from({ length: n }, (_, i) => [0.5 + 0.5 * Math.cos(2 * i * PI / n), 0.5 + 0.5 * Math.sin(2 * i * PI / n)]);
const rod = (c, r, h) => { const at = (i, j, t) => [c[0] + r * i, c[1] + r * j, c[2] + t], cap = (t) => ({ srf: quad(at(-1, -1, t), at(1, -1, t), at(1, 1, t), at(-1, 1, t)), trimLoop: ring(512) }); return solid([cap(0), cap(h), { srf: extrude(makeCircle(c, X, Y, r), Z, h) }]); };
const box = ([a, b, c], [d, e, f]) => solid([quad([a, b, c], [d, b, c], [d, e, c], [a, e, c]), quad([a, b, f], [d, b, f], [d, e, f], [a, e, f]), quad([a, b, c], [d, b, c], [d, b, f], [a, b, f]), quad([a, e, c], [d, e, c], [d, e, f], [a, e, f]), quad([a, b, c], [a, e, c], [a, e, f], [a, b, f]), quad([d, b, c], [d, e, c], [d, e, f], [d, b, f])].map((srf) => ({ srf })), 1);
// A ball, stretched on each axis.
const egg = (a, b, c) => {
  const arc = { degree: 2, knots: [0, 0, 0, 1, 1, 2, 2, 2], ctrlPts: [[0, 0, -1, 1], [1, 0, -1, H], [1, 0, 0, 1], [1, 0, 1, H], [0, 0, 1, 1]] }, s = revolve(arc, [0, 0, 0], Z, 0, 2 * PI);
  return solid([{ srf: { ...s, ctrlNet: s.ctrlNet.map((r) => r.map((p) => [p[0] * a, p[1] * b, p[2] * c, p[3]])) } }]);
};
// A finger ring about Y, its tube round Z.
const torus = (R, r) => { const s = revolve({ ...makeCircle([R, 0, 0], X, Z, r) }, [0, 0, 0], Z, 0, 2 * PI); return solid([{ srf: { ...s, ctrlNet: s.ctrlNet.map((row) => row.map((p) => [p[0], -p[2], p[1], p[3]])) } }], 48); };

function meshed(s, chord, want, tol) {
  const o = outlineBody(s); assert.ok(o.ok, o.reason);
  const m = tessellateBrep(o.body, { chord, angle: 12, closest: true }), at = (i) => Array.from(m.positions.slice(3 * m.vertexPosition[i], 3 * m.vertexPosition[i] + 3));
  let v = 0;
  for (let i = 0; i < m.triangles.length; i += 3) { const [a, b, c] = [0, 1, 2].map((k) => at(m.triangles[i + k])); v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6; }
  const r = m.report; assert.equal(r.nakedEdges + r.nonManifoldEdges + r.misorientedEdges + r.refusedFaces.length, 0); assert.ok(r.triangles > 0 && r.faces.every((f) => f.triangles > 0), 'a face came out empty');
  assert.ok(Math.abs(v / want - 1) < tol, `${v}, not ${want}`);
}

test('a ball meshes whole at every chord', () => { for (const c of [0.2, 0.1, 0.05, 0.02]) meshed(egg(30, 20, 9), c, 4 / 3 * PI * 5400, 0.03); });
test('a box, a cylinder and a hollow ball mesh watertight from their shared edges', () => {
  meshed(box([0, 0, 0], [4, 3, 2]), 0.01, 24, 1e-9); meshed(rod([0, 0, 0], 5, 10), 0.005, PI * 250, 2e-3);
  const d = solidBoolean(egg(10, 10, 10), egg(8, 8, 8), 'difference'); assert.ok(d.ok, d.reason);
  meshed(again(d), 0.02, 4 / 3 * PI * 488, 0.01);
});

test('a ring, its bezel and its seat: each cut keeps the edges of the one before', () => {
  const a = solidBoolean(torus(10, 1.6), rod([0, 0, 10.3], 5, 4), 'union'); assert.ok(a.ok, a.reason);
  const s = again(a), o = outlineSolid(s), count = (l) => l.reduce((n, x) => n + x.length, 0); assert.equal(o.naked.length, 0);
  // Its flat faces and its torus part between the samples, so none may be added to either.
  for (const f of o.faces) { const g = s.faces[f.index], had = count([g.trimLoop, ...(g.trimHoles || [])]); assert.ok(count(f.loops) - had < 20, `face ${f.index}: ${had} points became ${count(f.loops)}`); }
  const b = solidBoolean(s, rod([0, 0, 12.3], 4, 5), 'difference'); assert.ok(b.ok, b.reason);
  const t = again(b), sewn = sewSolid(t); assert.ok(sewn.ok, sewn.reason); assert.ok(Math.abs(sewn.volume / b.volume - 1) < 1e-5);
  meshed(t, 0.01, b.volume, 0.01);
  const rec = solidToBrepRecord(b.solid, { tolerance: 1e-3 }); assert.ok(rec.ok, rec.reason);
});

test('half an egg takes a wall right to its tips', () => {
  const half = solidBoolean(egg(30, 20, 9), box([-40, -30, 0], [40, 30, 20]), 'difference'); assert.ok(half.ok, half.reason);
  const s = again(half), lid = s.faces.findIndex((f) => f.srf.degU === 1);
  const r = shellFaces(s, [lid], 1.4); assert.ok(r.ok, r.reason);
  const inner = r.faces.find((f) => f.role === 'inner'), outer = r.faces.find((f) => f.role === 'outer');
  for (let k = 0; k < inner.outer.length; k += 7) { const p = surfacePoint(inner.srf, ...inner.outer[k]); if (p[2] < -0.5) assert.ok(Math.abs(closestPointOnSurface(outer.srf, p).distance - 1.4) < 2e-3); }
  assert.ok(Math.abs(bodyVolume(again({ fragments: r.faces })).volume / r.volume - 1) < 1e-4);
});

test('a block cut by a slanted block: every flat face has only its corners', () => {
  const a = -12.4 * PI / 180, c = Math.cos(a), s = Math.sin(a), put = (p) => [c * p[0] + s * p[2], p[1], c * p[2] - s * p[0] + 3, ...p.slice(3)], b = box([-20, -5, 0], [130, 45, 30]);
  const tool = { faces: b.faces.map((f) => ({ srf: { ...f.srf, ctrlNet: f.srf.ctrlNet.map((r) => r.map(put)) } })), triangles: b.triangles.map((t) => t.map(put)) };
  const r = solidBoolean(box([0, 0, 0], [100, 40, 25]), tool, 'difference'); assert.ok(r.ok, r.reason);
  assert.deepEqual(r.fragments.map((f) => f.outer.length), [4, 4, 4, 4, 4, 4]);
  assert.ok(Math.abs(r.volume - 40 * (300 + 5000 * Math.tan(12.4 * PI / 180))) < 1e-3, `${r.volume}`);
});

test('a rim whose two faces each carry two close points: each goes to its own mate', () => {
  // A cylinder under a cone whose rim is fitted a quarter of a micron short, as a round's is.
  const line = (pts) => revolve({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: pts.map(([r, z]) => [r, 0, z, 1]) }, [0, 0, 0], Z, 0, 2 * PI);
  const wall = line([[8, 0], [8, 10]]), cone = line([[8 - 2.5e-4, 10], [5, 14]]);
  const at = [...Array.from({ length: 64 }, (_, i) => i / 16), 0.8 + 2e-5].sort((a, b) => a - b), far = at.filter((v) => v !== 0.8 + 2e-5);
  at.push(0.8); at.sort((a, b) => a - b);
  const band = (srf, low, high) => ({ srf, trimLoop: [...low.map((v) => [0, v]), [0, 4], ...[...high, 4].reverse().map((v) => [1, v])].reverse() });
  const cap = (z, srf, u) => ({ srf: quad([-9, -9, z], [9, -9, z], [9, 9, z], [-9, 9, z]), trimLoop: far.map((v) => { const p = surfacePoint(srf, u, v); return [(p[0] + 9) / 18, (p[1] + 9) / 18]; }) });
  const r = solidBoolean(solid([band(wall, far, at), band(cone, at, far), cap(0, wall, 0), cap(14, cone, 1)]), box([-20, -20, 2], [20, 20, 4]), 'difference');
  assert.ok(r.ok, r.reason);
});
