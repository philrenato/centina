// A .3dm keeps the saved views and the layer print settings a student set in Rhino.
//
// Each test reads the raw file with rhino3dm directly as its control, so a pass
// means Rhino would see the same numbers, not only that our reader agrees with
// our writer.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument, importDocument } from '../io3dm.mjs';

const VENDOR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });
const LAYER = { id: 0, name: 'Default', color: { r: 138, g: 141, b: 144 }, parentId: null, visible: true, locked: false };
const near = (a, b, e = 1e-6) => Math.abs(a - b) <= e;
const VIEWS = [
  { name: 'Hero', kind: 'persp', position: [1000, -2000, 500], direction: [-0.4, 0.8, -0.2], up: [0, 0, 1], fov: 40 },
  { name: 'Plan', kind: 'parallel', position: [10, 20, 3000], direction: [0, 0, -1], up: [0, 1, 0], height: 800 },
];

test('named views are written to the file and read back', () => {
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, layers: [LAYER], objects: [], namedViews: VIEWS });
  const raw = rhino.File3dm.fromByteArray(bytes).namedViews();
  assert.equal(raw.count, 2, 'Rhino lists both under NamedView');
  assert.equal(raw.get(0).name, 'Hero');
  assert.ok(near(raw.get(0).getViewport().cameraLocation[1], -2000));
  const back = importDocument(rhino, bytes).namedViews;
  assert.equal(back.length, 2);
  const [h, p] = back;
  assert.equal(h.kind, 'persp'); assert.equal(p.kind, 'parallel');
  assert.ok(near(h.fov, 40, 1e-4));
  assert.ok(near(p.height, 800, 1e-4));
  for (let i = 0; i < 3; i++) { assert.ok(near(h.position[i], VIEWS[0].position[i])); assert.ok(near(h.direction[i], VIEWS[0].direction[i])); assert.ok(near(p.up[i], VIEWS[1].up[i])); }
});

test('named views follow the file unit', () => {
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, layers: [LAYER], objects: [], namedViews: VIEWS, units: 'inches' });
  const raw = rhino.File3dm.fromByteArray(bytes).namedViews().get(0).getViewport();
  assert.ok(near(raw.cameraLocation[0], 1000 / 25.4, 1e-4), 'inches in the file');
  const back = importDocument(rhino, bytes).namedViews[0];
  assert.ok(near(back.position[0], 1000, 1e-3), 'millimetres in the app');
});

test('a layer keeps print colour, print width and linetype through a round trip', () => {
  const layer = { ...LAYER, plotColor: { r: 10, g: 200, b: 30, a: 255 }, plotWeight: 0.35, linetypeIndex: -1 };
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, layers: [layer], objects: [] });
  const raw = rhino.File3dm.fromByteArray(bytes).layers().get(0);
  assert.deepEqual(raw.plotColor, { r: 10, g: 200, b: 30, a: 255 });
  assert.ok(near(raw.plotWeight, 0.35));
  const back = importDocument(rhino, bytes).layers[0];
  assert.deepEqual(back.plotColor, layer.plotColor);
  assert.ok(near(back.plotWeight, 0.35));
  assert.equal(back.linetypeIndex, -1);
});
