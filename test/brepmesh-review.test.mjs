// An edge is cut by how far the curve stands off each chord, not by how far its
// parameter runs ahead along it; and coarsening a cut never tightens the angle.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tessellateBrep, tessellateBrepToBudget } from '../kernel/brepmesh.mjs';
import { boxBody, cylinderBody, sphereBody } from './brepmesh-fixtures.mjs';

test('a straight edge with an uneven parameter is one chord', () => {
  const plain = tessellateBrep(boxBody()).report;
  const b = boxBody(), e = b.edges[0], a = e.start, z = e.end;
  const mid = a.map((x, i) => x + (z[i] - x) * 0.9);
  e.curve = { degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrlPts: [[...a, 1], [...mid, 1], [...z, 1]] };
  const r = tessellateBrep(b).report;
  assert.equal(r.edgeSamples[0], plain.edgeSamples[0]);
  assert.equal(r.triangles, plain.triangles);
  assert.equal(r.nakedEdges, 0);
});

test('a round edge is still cut to the chord', () => {
  for (const chord of [1e-2, 1e-3]) {
    const r = tessellateBrep(cylinderBody(), { chord }).report;
    assert.ok(r.maxChord <= chord * 1.0001, `maxChord ${r.maxChord} over ${chord}`);
    assert.equal(r.nakedEdges, 0);
  }
});

test('coarsening to a budget never asks for a finer angle than given', () => {
  const b = sphereBody(), full = tessellateBrep(b, { angle: 80, chord: 1 }).report;
  const m = tessellateBrepToBudget(b, full.triangles - 1, { angle: 80, chord: 1 });
  assert.ok(m.report.angle >= 80, `angle ${m.report.angle}`);
});

test('a loop of one open edge bounds nothing and is refused, and nothing measured reads as null', () => {
  const b = boxBody();
  b.faces.forEach((f) => { f.loops[0].trims = f.loops[0].trims.slice(0, 1); });
  const r = tessellateBrep(b).report;
  assert.equal(r.triangles, 0);
  assert.equal(r.refusedFaces.length, b.faces.length);
  assert.match(r.refusedFaces[0].reason, /enclose no area|fewer than three/);
  assert.equal(r.maxChord, null);
  assert.equal(r.maxAngleDeg, null);
});
