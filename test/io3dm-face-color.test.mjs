// A face of its own color, through .3dm: written per face where it differs from
// what the object shows, read back on that face, and held by version 7 files.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
import { exportDocument, importDocument } from '../io3dm.mjs';

const require = createRequire(import.meta.url);
const rhino = await require(path.join(import.meta.dirname, '../vendor/rhino3dm/rhino3dm.cjs'))();

// faces in order: bottom, top, front, right, back, left
const C = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]];
const FACES = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
const line = (a, b) => ({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...a, 1], [...b, 1]] });
function boxRecord(colors = {}) {
  const edges = [], keys = [], surfaces = [], faces = [];
  FACES.forEach((f, fi) => {
    const [a, b, c, d] = f.map((i) => C[i]);
    surfaces.push({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
    const uv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    const trims = f.map((v, k) => {
      const w = f[(k + 1) % 4], key = `${Math.min(v, w)}-${Math.max(v, w)}`;
      let ei = keys.indexOf(key);
      const reversed = ei >= 0;
      if (ei < 0) { ei = keys.push(key) - 1; edges.push({ curve: line(C[v], C[w]), start: C[v], end: C[w] }); }
      return { edgeIndex: ei, reversed, curve: line([...uv[k], 0], [...uv[(k + 1) % 4], 0]) };
    });
    faces.push({ surfaceIndex: fi, loops: [{ loopType: 'outer', trims }], ...(colors[fi] ? { color: colors[fi] } : {}) });
  });
  return { ok: true, surfaces, edges, faces };
}
const write = (obj) => {
  const { bytes, skipped } = exportDocument(rhino, { tolerance: 0.001, renderMeshes: false, objects: [{ kind: 'brep', layerId: 0, name: 'Box', ...obj }] });
  assert.deepEqual(skipped, []);
  return bytes;
};
const fileColors = (bytes) => {
  const faces = rhino.File3dm.fromByteArray(bytes).objects().get(0).geometry().faces();
  return [...Array(faces.count).keys()].map((i) => faces.get(i).perFaceColor);
};

test('a two-color box keeps both colors through .3dm', () => {
  const bytes = write({ record: boxRecord({ 1: '#ff0000' }), material: { color: '#2060c0' } });
  assert.deepEqual(fileColors(bytes), [null, { r: 255, g: 0, b: 0, a: 255 }, null, null, null, null]);
  const back = importDocument(rhino, bytes);
  assert.equal(back.objects.length, 6);
  assert.deepEqual(back.objects.map((o) => o.faceColor ?? null), [null, '#ff0000', null, null, null, null]);
  assert.equal(back.objects[0].material.color, '#2060c0');
  assert.equal(back.objects[0].kept.inked, true);
});

test('a face of the color the object shows carries none', () => {
  const bytes = write({ record: boxRecord({ 1: '#ff0000', 2: '#00ff00' }), material: { color: '#ff0000' } });
  assert.deepEqual(fileColors(bytes).map((c) => c && c.g), [null, null, 255, null, null, null]);
});

test('the colors survive the kept copy, moved', () => {
  const [first] = importDocument(rhino, write({ record: boxRecord({ 1: '#ff0000' }) })).objects;
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, objects: [{ kind: 'kept', layerId: 0, geo: first.kept.geo, mm: first.kept.mm, xform: [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0] }] });
  assert.equal(fileColors(bytes)[1].r, 255);
});

test('a file without per-face colors reads with no color field on any face', () => {
  const back = importDocument(rhino, write({ record: boxRecord() }));
  assert.equal(back.objects.length, 6);
  for (const o of back.objects) { assert.ok(!('faceColor' in o)); assert.ok(!o.kept?.inked); }
});

test('a refused join writes the face color on the loose face', () => {
  const loose = { kind: 'trimmedsurface', degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: boxRecord().surfaces[1].ctrlNet, trimLoop: [[0, 0], [1, 0], [1, 1], [0, 1]], faceColor: '#ff0000' };
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, renderMeshes: false, objects: [{ kind: 'brep', record: null, fallback: [loose] }] });
  assert.equal(fileColors(bytes)[0].r, 255);
});
