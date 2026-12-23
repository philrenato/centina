// A rigid Array leaves as ONE block definition and one placement per copy.
//
// The payload kind { kind:'block', name, layerId, members:[leaf payloads in world
// position], placements:[16 row-major numbers in mm] } is written as one Rhino
// instance definition (base point at the origin) and one InstanceReference per
// placement. Reading the file back expands each reference, so every part must sit
// where a baked copy of the same placement would.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument, importDocument } from '../io3dm.mjs';

const VENDOR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });

const trans = (x, y, z) => [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1];
// a quarter turn about +Z through (10, 0, 0): p -> c + Rz(p - c)
const quarterAbout = (cx, cy) => [0, -1, 0, cx + cy, 1, 0, 0, cy - cx, 0, 0, 1, 0, 0, 0, 0, 1];
const apply = (m, p) => [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]);

const members = [
  { kind: 'point', layerId: 0, name: 'bolt', point: [5, 0, 0] },
  { kind: 'point', layerId: 0, name: 'nut', point: [0, 7, 3] },
];
const placements = [trans(100, 0, 0), trans(0, 200, 50), quarterAbout(10, 0)];
const layers = [{ id: 0, name: 'Default', color: { r: 0, g: 0, b: 0 } }];

function roundTrip(units) {
  const { bytes, skipped } = exportDocument(rhino, { layers, units, objects: [{ kind: 'block', layerId: 0, name: 'Array 1', members, placements }] });
  assert.equal(skipped.length, 0, JSON.stringify(skipped));
  const doc = rhino.File3dm.fromByteArray(bytes);
  const back = importDocument(rhino, bytes);
  return { doc, back };
}
const wanted = () => placements.flatMap((m) => members.map((mb) => apply(m, mb.point).map((v) => +v.toFixed(6)).join(',')))
  .sort();
const got = (back) => back.objects.filter((o) => o.kind === 'point').map((o) => o.point.map((v) => +v.toFixed(6)).join(',')).sort();

for (const units of ['millimeters', 'inches']) {
  test(`one definition, three references, no loose members, every part placed (${units})`, () => {
    const { doc, back } = roundTrip(units);
    assert.equal(doc.instanceDefinitions().count, 1, 'one definition');
    let refs = 0, loose = 0;
    const objs = doc.objects();
    for (let i = 0; i < objs.count; i++) {
      const ob = objs.get(i);
      if (ob.attributes().mode === rhino.ObjectMode.InstanceDefinitionObject) continue;
      const g = ob.geometry();
      if (g instanceof rhino.InstanceReference) refs++; else loose++;
    }
    assert.equal(refs, 3, 'one reference per placement');
    assert.equal(loose, 0, 'no loose member copies');
    assert.deepEqual(got(back), wanted(), 'every part where the baked copy would be');
    assert.equal(back.skipped.length, 0);
  });
}
