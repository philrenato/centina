// A creased SubD keeps its creases through .3dm write and read. Needs the
// vendored rhino3dm build: the released one cannot author a SubD or read its
// edge tags (see vendor/rhino3dm/rebuild.sh).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { subdToRhino, subdCageFromRhino, exportDocument, importDocument } from '../io3dm.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const VENDOR = path.join(HERE, '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });

const V = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
const F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
const key = (a, b) => (a < b ? `${a}_${b}` : `${b}_${a}`);

function roundTrip(creases) {
  const { subd, reason } = subdToRhino(rhino, { vertices: V, faces: F, creases });
  assert.ok(subd, reason);
  const doc = new rhino.File3dm();
  doc.objects().add(subd, null);
  return rhino.File3dm.fromByteArray(doc.toByteArray()).objects().get(0).geometry();
}

test('a full crease and a sharp edge are read back from a written SubD', () => {
  const { cage, creasesLost } = subdCageFromRhino(rhino, roundTrip([[4, 5, -1], [5, 6, 2]]));
  assert.equal(creasesLost, false);
  assert.equal(cage.vertices.length, 8);
  assert.equal(cage.faces.length, 6);
  assert.deepEqual(Object.keys(cage.creases).sort(), [key(4, 5), key(5, 6)].sort());
  assert.equal(cage.creases[key(4, 5)], 3, 'a full crease is the cage top level');
  assert.equal(cage.creases[key(5, 6)], 2, 'a sharp edge keeps its sharpness');
  for (const f of cage.faces) assert.ok(f.every((i) => i >= 0 && i < 8));
});

test('an uncreased SubD reads back with no creases', () => {
  const { cage } = subdCageFromRhino(rhino, roundTrip([]));
  assert.deepEqual(cage.creases, {});
});

test('a creased SubD survives export and import of a whole document', () => {
  const bytes = exportDocument(rhino, { objects: [{ kind: 'subd', name: 'box', vertices: V, faces: F, creases: [[0, 1, -1], [4, 5, -1], [0, 4, -1]] }] }).bytes;
  const o = importDocument(rhino, new Uint8Array(bytes)).objects.find((x) => x.kind === 'subd');
  assert.ok(o, 'the SubD comes back as a SubD');
  assert.equal(o.creasesLost, false);
  assert.equal(Object.keys(o.cage.creases).length, 3);
});

test('the checked-in fixture carries its creases', () => {
  const o = importDocument(rhino, new Uint8Array(fs.readFileSync(path.join(HERE, 'fixtures', 'subd_creased_cube.3dm')))).objects[0];
  assert.equal(o.kind, 'subd');
  assert.equal(Object.keys(o.cage.creases).length, 2);
});
