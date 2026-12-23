// An object's look travels in a .3dm as a Rhino render material.
//
// The writer adds one physically based material per distinct look, points each
// object at it (material from object), and keeps the app's own spec as user text.
// Controls read the raw file with rhino3dm, so this is not only our reader
// agreeing with our writer; and a material authored the way Rhino would (no
// user text, PBR or legacy) must also be read.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument, importDocument } from '../io3dm.mjs';

const VENDOR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });
const LAYER = { id: 0, name: 'Default', color: { r: 138, g: 141, b: 144 }, parentId: null, visible: true, locked: false };
const GLASS = { name: 'Frosted Glass', color: '#f6f8f9', metallic: 0, roughness: 0.32, ior: 1.5, transmission: 1, clearcoat: 0, clearcoatRoughness: 0 };
const GOLD = { name: null, color: '#c89b3c', metallic: 1, roughness: 0.2, ior: 1.5, transmission: 0, clearcoat: 0.5, clearcoatRoughness: 0.1 };
const near = (a, b, label) => assert.ok(Math.abs(a - b) < 1e-6, `${label}: ${a} vs ${b}`);

test('each look is written once as a PBR material, objects point at it, and it reads back exactly', () => {
  const { bytes } = exportDocument(rhino, { tolerance: 0.001, layers: [LAYER], objects: [
    { kind: 'point', layerId: 0, name: 'A', point: [0, 0, 0], material: GLASS },
    { kind: 'point', layerId: 0, name: 'B', point: [1, 0, 0], material: GOLD },
    { kind: 'point', layerId: 0, name: 'C', point: [2, 0, 0], material: { ...GOLD } },
    { kind: 'point', layerId: 0, name: 'D', point: [3, 0, 0] },
  ] });
  const doc = rhino.File3dm.fromByteArray(bytes);
  assert.equal(doc.materials().count, 2, 'two looks, two materials (B and C share one)');
  const byName = {}; for (let i = 0; i < doc.objects().count; i++) { const o = doc.objects().get(i); byName[o.attributes().name] = o.attributes(); }
  const MS = rhino.ObjectMaterialSource;
  assert.equal(byName.A.materialSource, MS.MaterialFromObject, 'A takes its own material');
  assert.equal(byName.B.materialIndex, byName.C.materialIndex, 'B and C share it');
  assert.notEqual(byName.D.materialSource, MS.MaterialFromObject, 'D, given no look, keeps its layer\'s');
  // Control: the raw material, as Rhino sees it.
  const glass = doc.materials().get(byName.A.materialIndex), pb = glass.physicallyBased();
  assert.equal(glass.name, 'Frosted Glass');
  assert.ok(pb.supported, 'it is a physically based material');
  near(pb.opacity, 0, 'glass is see-through'); near(pb.opacityIOR, 1.5, 'its IOR'); near(pb.roughness, 0.32, 'its roughness');
  near(pb.baseColor.r, 0xf6 / 255, 'its base colour');
  const gold = doc.materials().get(byName.B.materialIndex).physicallyBased();
  near(gold.metallic, 1, 'gold is metal'); near(gold.clearcoat, 0.5, 'with its coat');
  // Our reader.
  const back = importDocument(rhino, bytes);
  const m = Object.fromEntries(back.objects.map((o) => [o.name, o.material || null]));
  assert.deepEqual(m.A, GLASS); assert.deepEqual(m.B, GOLD); assert.equal(m.D, null);
});

test('a material written by Rhino (no user text) is read from its PBR half, or its legacy colours, or the layer', () => {
  const doc = new rhino.File3dm();
  const L = new rhino.Layer(); L.name = 'Metal';
  const lm = new rhino.Material(); lm.name = 'Brushed'; lm.diffuseColor = { r: 200, g: 200, b: 210, a: 255 }; lm.toPhysicallyBased();
  const lpb = lm.physicallyBased(); lpb.baseColor = { r: 0.8, g: 0.8, b: 0.82, a: 1 }; lpb.metallic = 1; lpb.roughness = 0.4;
  L.renderMaterialIndex = doc.materials().add(lm);
  doc.layers().add(L);
  const legacy = new rhino.Material(); legacy.name = 'Old plastic'; legacy.diffuseColor = { r: 255, g: 0, b: 0, a: 255 }; legacy.transparency = 0.25;
  const li = doc.materials().add(legacy);
  const MS = rhino.ObjectMaterialSource;
  const a1 = new rhino.ObjectAttributes(); a1.name = 'own'; a1.materialIndex = li; a1.materialSource = MS.MaterialFromObject; a1.layerIndex = 0;
  const a2 = new rhino.ObjectAttributes(); a2.name = 'bylayer'; a2.materialSource = MS.MaterialFromLayer; a2.layerIndex = 0;
  doc.objects().addPoint([0, 0, 0], a1); doc.objects().addPoint([1, 0, 0], a2);
  const back = importDocument(rhino, doc.toByteArray());
  const m = Object.fromEntries(back.objects.map((o) => [o.name, o.material || null]));
  assert.ok(m.own, 'the object\'s own legacy material is read');
  assert.equal(m.own.color, '#ff0000'); near(m.own.transmission, 0.25, 'its transparency');
  assert.ok(m.bylayer, 'the layer\'s PBR material is read for an object that takes the layer\'s');
  assert.equal(m.bylayer.name, 'Brushed'); near(m.bylayer.metallic, 1, 'metal'); near(m.bylayer.roughness, 0.4, 'roughness');
  assert.equal(m.bylayer.color, '#ccccd1');
});
