// A .3dm goes out in the unit the document chose, and comes back the same size.
//
// The model is millimetres. A file written in inches must hold the numbers an
// inch model holds (25.4 mm is 1 in the file) and declare inches, so Rhino opens
// it at the size it was drawn; read back, every kind returns to the same
// millimetres. Each test carries a control: the raw number in the file, read with
// rhino3dm directly, not only our own reader agreeing with our own writer.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { makeCircle } from '../kernel/primitives.mjs';
import { exportDocument, importDocument } from '../io3dm.mjs';

// The build the app ships: the npm package cannot author a SubD.
const VENDOR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });
const LAYER = { id: 0, name: 'Default', color: { r: 138, g: 141, b: 144 }, parentId: null, visible: true, locked: false };
const CUBE_V = [[0, 0, 0], [50.8, 0, 0], [50.8, 50.8, 0], [0, 50.8, 0], [0, 0, 25.4], [50.8, 0, 25.4], [50.8, 50.8, 25.4], [0, 50.8, 25.4]];
const CUBE_F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
// A trimmed plane, written as a Brep: a 25.4 mm square holding a disc of radius 12.7 mm.
const PLANE = { degU: 1, degV: 1, knotsU: [-12.7, -12.7, 12.7, 12.7], knotsV: [-12.7, -12.7, 12.7, 12.7],
  ctrlNet: [[[-12.7, -12.7, 0, 1], [-12.7, 12.7, 0, 1]], [[12.7, -12.7, 0, 1], [12.7, 12.7, 0, 1]]] };
const DISC = Array.from({ length: 64 }, (_, i) => [12.7 * Math.cos(i / 32 * Math.PI), 12.7 * Math.sin(i / 32 * Math.PI)]);
const objects = () => [
  { kind: 'point', layerId: 0, name: 'P', point: [25.4, 50.8, -12.7] },
  { kind: 'curve', layerId: 0, name: 'C', ...makeCircle([10, 20, 0], [1, 0, 0], [0, 1, 0], 25.4) },
  { kind: 'mesh', layerId: 0, name: 'M', vertices: CUBE_V, faces: CUBE_F },
  { kind: 'subd', layerId: 0, name: 'S', vertices: CUBE_V, faces: CUBE_F },
  { kind: 'trimmedsurface', layerId: 0, name: 'B', ...PLANE, trimLoop: DISC, trimHoles: [] },
];
const near = (a, b, label, rel = 1e-9) => assert.ok(Math.abs(a - b) <= rel * Math.max(1, Math.abs(b)), `${label}: ${a} vs ${b}`);
const F32 = 1e-6;   // a Rhino mesh keeps its vertices in single precision
const box = (geo) => { const b = geo.getBoundingBox(true); return [b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]]; };

test('a document set to inches writes inches, and every kind comes back the same size', () => {
  const { bytes, skipped } = exportDocument(rhino, { tolerance: 0.0254, layers: [LAYER], objects: objects(), units: 'inches' });
  assert.equal(skipped.length, 0, 'nothing was skipped');
  const doc = rhino.File3dm.fromByteArray(bytes);
  assert.equal(doc.settings().modelUnitSystem, rhino.UnitSystem.Inches, 'the file declares inches');
  near(doc.settings().modelAbsoluteTolerance, 0.001, 'the tolerance is in inches');
  const raw = {}; for (let i = 0; i < doc.objects().count; i++) { const o = doc.objects().get(i); raw[o.attributes().name] = o.geometry(); }
  // Control: the numbers in the file are inches.
  assert.deepEqual(raw.P.location.map((v) => +v.toFixed(9)), [1, 2, -0.5], 'the point is written in inches');
  box(raw.M).forEach((v, i) => near(v, [0, 0, 0, 2, 2, 1][i], `mesh box ${i} in inches`, F32));
  box(raw.S).forEach((v, i) => near(v, [0, 0, 0, 2, 2, 1][i], `SubD box ${i} in inches`));
  box(raw.B).forEach((v, i) => near(v, [-0.5, -0.5, 0, 0.5, 0.5, 0][i], `trimmed Brep box ${i} in inches`, 1e-6));
  near(raw.C.radius != null ? raw.C.radius : box(raw.C)[3] - box(raw.C)[0], raw.C.radius != null ? 1 : 2, 'the circle is one inch across its radius');
  // Read back: millimetres again.
  const back = importDocument(rhino, bytes);
  assert.equal(back.units, 'inches');
  const by = Object.fromEntries(back.objects.map((o) => [o.name, o]));
  by.P.point.forEach((v, i) => near(v, [25.4, 50.8, -12.7][i], `point ${i}`));
  by.M.vertices.flat().forEach((v, i) => near(v, CUBE_V.flat()[i], `mesh vertex ${i}`, F32));
  near(back.tolerance, 0.0254, 'the tolerance comes back in millimetres');
});

test('with no unit chosen, or one rhino3dm does not know, the file is millimetres as before', () => {
  for (const units of [undefined, 'furlongs']) {
    const { bytes } = exportDocument(rhino, { tolerance: 0.001, layers: [LAYER], objects: objects().slice(0, 1), units });
    const doc = rhino.File3dm.fromByteArray(bytes);
    assert.equal(doc.settings().modelUnitSystem, rhino.UnitSystem.Millimeters, `units ${units}: millimetres`);
    assert.deepEqual(doc.objects().get(0).geometry().location.map((v) => +v.toFixed(9)), [25.4, 50.8, -12.7], `units ${units}: numbers untouched`);
  }
});
