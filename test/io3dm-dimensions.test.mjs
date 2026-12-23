// Linear dimensions through .3dm: an aligned ON_DimLinear written by
// exportDocument reads back through importDocument with its defining points,
// plane, text override and measured value, and Rhino's own measurement of the
// written object equals the distance between the two points.
//
// Loads the vendored rhino3dm: the dimension authoring bindings are in
// vendor/rhino3dm/annotation_authoring.patch, not in the npm package.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument, importDocument } from '../io3dm.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const VENDOR = path.join(HERE, '..', 'vendor', 'rhino3dm');
const rhino = await require(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });

const LAYER = { id: 0, name: 'Default', color: { r: 138, g: 141, b: 144 }, parentId: null, visible: true, locked: false };
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const near = (a, b, tol = 1e-6) => a.every((v, i) => Math.abs(v - b[i]) <= tol);
const unit = (v) => { const l = Math.hypot(...v); return v.map((c) => c / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// A dimension whose points lie in a plane built from the measured direction and
// a normal; `line` sits off the measured segment, along the plane's y.
function makeDim(p0, p1, normal, offset, text) {
  const xaxis = unit([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
  // `normal` is a hint: the plane's normal is its component perpendicular to x.
  const n = unit(normal);
  const k = n[0] * xaxis[0] + n[1] * xaxis[1] + n[2] * xaxis[2];
  const z = unit(n.map((c, i) => c - k * xaxis[i]));
  const yaxis = cross(z, xaxis);
  const mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2];
  const line = mid.map((c, i) => c + yaxis[i] * offset);
  return { kind: 'dimension', layerId: 0, name: 'd', color: null,
    dim: { style: 'aligned', plane: { origin: p0, xaxis, yaxis }, p0, p1, line, text, value: 0 } };
}

const CASES = [
  ['flat', makeDim([0, 0, 0], [40, 0, 0], [0, 0, 1], 12, null)],
  ['tilted', makeDim([5, -3, 2], [31, 17, 29], [1, -2, 3], 9, null)],
  ['override', makeDim([-10, 4, 0], [10, 4, 0], [0, 0, 1], -6, '40 mm nominal')],
];

test('dimensions round trip: points, plane, text, value', () => {
  const { bytes, skipped } = exportDocument(rhino, { layers: [LAYER], objects: CASES.map((c) => c[1]) });
  assert.deepEqual(skipped, []);
  const back = importDocument(rhino, bytes);
  assert.equal(back.skipped.length, 0);
  const dims = back.objects.filter((o) => o.kind === 'dimension');
  assert.equal(dims.length, CASES.length);
  CASES.forEach(([label, src], i) => {
    const got = dims[i].dim;
    assert.equal(got.style, 'aligned', label);
    assert.ok(near(got.p0, src.dim.p0), `${label} p0 ${got.p0}`);
    assert.ok(near(got.p1, src.dim.p1), `${label} p1 ${got.p1}`);
    assert.ok(near(got.line, src.dim.line), `${label} line ${got.line}`);
    assert.ok(near(got.plane.xaxis, src.dim.plane.xaxis), `${label} xaxis ${got.plane.xaxis}`);
    assert.ok(near(got.plane.yaxis, src.dim.plane.yaxis), `${label} yaxis ${got.plane.yaxis}`);
    assert.ok(near(got.plane.origin, src.dim.p0), `${label} origin`);
    assert.equal(got.text, src.dim.text, label);
    assert.ok(Math.abs(got.value - dist(src.dim.p0, src.dim.p1)) < 1e-6, `${label} value ${got.value}`);
    assert.equal(dims[i].name, 'd');
    assert.equal(dims[i].layerId, 0);
  });
});

test("Rhino's own measurement of the written dimension is |p1 - p0|", () => {
  const { bytes } = exportDocument(rhino, { layers: [LAYER], objects: [CASES[1][1]] });
  const doc = rhino.File3dm.fromByteArray(bytes);
  const geo = doc.objects().get(0).geometry();
  assert.equal(geo.constructor.name, 'DimLinear');
  assert.equal(geo.annotationType, rhino.AnnotationTypes.Aligned);
  assert.ok(Math.abs(geo.measurement - dist(CASES[1][1].dim.p0, CASES[1][1].dim.p1)) < 1e-9);
  // The style it points at is stored in the file, not left to a system default.
  const styleId = geo.dimensionStyleId;
  let found = false;
  for (let i = 0; i < doc.dimstyles().count; i++) if (doc.dimstyles().get(i).id === styleId) found = true;
  assert.ok(found, 'dimension style is in the file');
});

test('a dimension in an inch file reads back in millimetres, tagged inches', () => {
  // A file authored in inches by a writer other than exportDocument: the
  // numbers in it are inches, and the reader converts them as it does every kind.
  const doc = new rhino.File3dm();
  doc.settings().modelUnitSystem = rhino.UnitSystem.Inches;
  doc.layers().add(Object.assign(new rhino.Layer(), { name: 'L' }));
  const attrs = new rhino.ObjectAttributes();
  attrs.layerIndex = 0;
  const id = doc.objects().addLinearDimension([0, 0, 0], [3, 4, 0], [1, 3, 0], [0, 0, 1], '', 0.25, attrs);
  assert.ok(id && !/^0{8}-/.test(id));
  const back = importDocument(rhino, doc.toByteArray());
  assert.equal(back.units, 'inches');
  const d = back.objects.find((o) => o.kind === 'dimension').dim;
  assert.ok(near(d.p1, [76.2, 101.6, 0]));
  assert.ok(Math.abs(d.value - 127) < 1e-9);
  assert.equal(d.text, null);
});

test('a document set to inches writes the dimension in inches and reads it back the same size', () => {
  const src = CASES[1][1];
  const { bytes, skipped } = exportDocument(rhino, { layers: [LAYER], objects: [src], units: 'inches' });
  assert.equal(skipped.length, 0);
  const doc = rhino.File3dm.fromByteArray(bytes);
  const raw = doc.objects().get(0).geometry();
  // Control: Rhino measures the written dimension in inches.
  assert.ok(Math.abs(raw.measurement - dist(src.dim.p0, src.dim.p1) / 25.4) < 1e-9, `measured ${raw.measurement} in`);
  const d = importDocument(rhino, bytes).objects.find((o) => o.kind === 'dimension').dim;
  assert.ok(near(d.p0, src.dim.p0, 1e-9) && near(d.p1, src.dim.p1, 1e-9) && near(d.line, src.dim.line, 1e-9));
  assert.ok(Math.abs(d.value - dist(src.dim.p0, src.dim.p1)) < 1e-9);
});
