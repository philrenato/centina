// Render meshes in an exported .3dm: every Brep face carries the mesh the app
// tessellates it with, so a viewer that cannot mesh a Brep still draws the file.
// The expected extent of each face is read from its own boundary edges (the
// record's edge curves, sampled densely), not from the mesh under test.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument } from '../io3dm.mjs';
import { curvePoint } from '../kernel/curve.mjs';
import { boxBody, cylinderBody } from './brepmesh-fixtures.mjs';
import { tessellateBrep } from '../kernel/brepmesh.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const VENDOR = path.join(HERE, '..', 'vendor', 'rhino3dm');
const rhino = await require(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });

function asRecord(b) {
  return {
    ok: true, surfaces: b.surfaces,
    edges: b.edges.map((e) => ({ ...e, closed: Math.hypot(e.start[0] - e.end[0], e.start[1] - e.end[1], e.start[2] - e.end[2]) < 1e-9 })),
    faces: b.faces.map((f) => ({
      surfaceIndex: f.surfaceIndex,
      loops: f.loops.map((l) => ({
        loopType: l.loopType,
        trims: l.trims.map((t) => {
          if (!t.singular) return t;
          const S = b.surfaces[f.surfaceIndex];
          const a = curvePoint(t.curve, t.curve.knots[0]), c = curvePoint(t.curve, t.curve.knots[t.curve.knots.length - 1]);
          const iso = Math.abs(a[0] - c[0]) < 1e-12 ? (Math.abs(a[0] - S.knotsU[0]) < 1e-12 ? 3 : 5) : (Math.abs(a[1] - S.knotsV[0]) < 1e-12 ? 4 : 6);
          return { ...t, iso };
        }),
      })),
    })),
  };
}
const LAYERS = [{ id: 0, name: 'Default', color: { r: 0, g: 0, b: 0 }, parentId: null }];

// The extent of each face from its boundary edges.
function faceBoxes(body) {
  const first = (c) => c.knots[0], last = (c) => c.knots[c.knots.length - 1];
  return body.faces.map((f) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const l of f.loops) for (const t of l.trims) {
      if (t.singular) continue;
      const c = body.edges[t.edgeIndex].curve;
      for (let i = 0; i <= 400; i++) {
        const p = curvePoint(c, first(c) + (last(c) - first(c)) * i / 400);
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
      }
    }
    return { lo, hi };
  });
}
function meshBox(m) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const v = m.vertices();
  for (let i = 0; i < v.count; i++) { const p = v.get(i); for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); } }
  return { lo, hi };
}
const RENDER = rhino.MeshType.Render;
function write(objects, extra = {}) {
  const { bytes, skipped } = exportDocument(rhino, { tolerance: 0.001, layers: LAYERS, objects, ...extra }, { tessellateBrep });
  assert.equal(skipped.length, 0, JSON.stringify(skipped));
  const geo = rhino.File3dm.fromByteArray(bytes).objects().get(0).geometry();
  return { bytes, geo };
}
function checkFaces(geo, boxes, label) {
  const faces = geo.faces();
  assert.equal(faces.count, boxes.length, `${label}: face count`);
  for (let i = 0; i < faces.count; i++) {
    const m = faces.get(i).getMesh(RENDER);
    assert.ok(m && m.faces().count > 0, `${label}: face ${i} has a render mesh`);
    const b = meshBox(m);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(b.lo[k] - boxes[i].lo[k]) < 1e-3 && Math.abs(b.hi[k] - boxes[i].hi[k]) < 1e-3,
        `${label}: face ${i} axis ${k} mesh [${b.lo[k]}, ${b.hi[k]}] vs face [${boxes[i].lo[k]}, ${boxes[i].hi[k]}]`);
    }
  }
}

for (const [name, mk] of [['box', () => boxBody()], ['cylinder', () => cylinderBody()]]) {
  test(`${name}: every face carries a render mesh matching its extent; off writes none`, () => {
    const body = mk();
    const obj = { kind: 'brep', layerId: 0, name, record: asRecord(body) };
    const on = write([obj]);
    checkFaces(on.geo, faceBoxes(body), name);
    const off = write([obj], { renderMeshes: false });
    for (let i = 0; i < off.geo.faces().count; i++) {
      const m = off.geo.faces().get(i).getMesh(RENDER);
      assert.ok(!m || m.faces().count === 0, `${name}: face ${i} has no mesh when off`);
    }
    assert.ok(on.bytes.length > off.bytes.length, `${name}: meshes add bytes (${off.bytes.length} -> ${on.bytes.length})`);
  });
}

test('trimmed plate with a hole: the one face carries a mesh that avoids the hole', () => {
  const PLANE = {
    degU: 1, degV: 1, knotsU: [-10, -10, 10, 10], knotsV: [-10, -10, 10, 10],
    ctrlNet: [[[-10, -10, 0, 1], [-10, 10, 0, 1]], [[10, -10, 0, 1], [10, 10, 0, 1]]],
  };
  const ring = (r, n) => Array.from({ length: n }, (_, i) => [r * Math.cos(i / n * Math.PI * 2), r * Math.sin(i / n * Math.PI * 2)]);
  const obj = { kind: 'trimmedsurface', layerId: 0, name: 'plate', ...PLANE, trimLoop: ring(8, 64), trimHoles: [ring(3, 48).reverse()] };
  const on = write([obj]);
  const m = on.geo.faces().get(0).getMesh(RENDER);
  assert.ok(m && m.faces().count > 0);
  const b = meshBox(m);
  for (let k = 0; k < 2; k++) assert.ok(Math.abs(b.lo[k] + 8) < 1e-3 && Math.abs(b.hi[k] - 8) < 1e-3, `plate extent axis ${k}: [${b.lo[k]}, ${b.hi[k]}]`);
  // Total triangle area is the annulus's, so the hole is not covered.
  const v = m.vertices(), f = m.faces();
  let area = 0;
  for (let i = 0; i < f.count; i++) {
    const t = f.get(i), p = [0, 1, 2].map((k) => v.get(t[k]));
    area += Math.abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])) / 2;
  }
  const want = Math.PI * (64 - 9);
  assert.ok(Math.abs(area - want) / want < 0.02, `mesh area ${area} vs annulus ${want}`);
  const off = write([obj], { renderMeshes: false });
  const mo = off.geo.faces().get(0).getMesh(RENDER);
  assert.ok(!mo || mo.faces().count === 0, 'off writes none');
});

test('a file in inches carries its meshes in inches', () => {
  const body = boxBody();
  const { geo } = write([{ kind: 'brep', layerId: 0, name: 'b', record: asRecord(body) }], { units: 'inches' });
  const m = geo.faces().get(0).getMesh(RENDER);
  const bx = meshBox(m);
  const edge = Math.max(...bx.hi.map((h, k) => h - bx.lo[k]));
  assert.ok(edge < 4 / 25.4 + 1e-6 && edge > 0.05, `largest face extent ${edge} in inches`);
});
