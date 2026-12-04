// A .3dm's unit system is converted to millimetres on import (the app is millimetre-only): an inch file arrives 25.4x
// larger in numbers, a millimetre file and a file with no unit system arrive unchanged, and the result names the unit
// and the factor so the conversion can be said.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import rhino3dmFactory from 'rhino3dm';
import { importDocument } from '../io3dm.mjs';

const rhino = await rhino3dmFactory();

function fileIn(unit) {
  const doc = new rhino.File3dm();
  if (unit) doc.settings().modelUnitSystem = rhino.UnitSystem[unit];
  doc.settings().modelAbsoluteTolerance = 0.001;
  doc.objects().add(new rhino.LineCurve([0, 0, 0], [1, 0, 0]), null);
  doc.objects().add(new rhino.Sphere([0, 0, 0], 2).toBrep(), null);
  doc.objects().add(new rhino.Point([3, 0, 0]), null);
  return doc.toByteArray();
}
const maxAbs = (pts) => Math.max(...pts.flat().map(Math.abs));
const curvePts = (o) => (o.ctrlPts || []).map((p) => p.slice(0, 3));

for (const [unit, k] of [['Inches', 25.4], ['Feet', 304.8], ['Centimeters', 10], ['Millimeters', 1], [null, 1]]) {
  test(`${unit || 'no unit system'}: geometry arrives in millimetres (x${k})`, () => {
    const r = importDocument(rhino, fileIn(unit));
    assert.equal(r.mmPerUnit, k);
    if (unit) assert.equal(r.units, unit.toLowerCase());
    assert.ok(Math.abs(r.tolerance - 0.001 * k) < 1e-12, `tolerance ${r.tolerance}`);
    const crv = r.objects.find((o) => o.kind === 'curve');
    const pt = r.objects.find((o) => o.kind === 'point');
    assert.ok(crv && pt, JSON.stringify(r.objects.map((o) => o.kind)));
    assert.ok(Math.abs(maxAbs(curvePts(crv)) - 1 * k) < 1e-9 * k, `line end ${maxAbs(curvePts(crv))}`);
    const p = Array.isArray(pt.point) ? pt.point : [pt.point.x, pt.point.y, pt.point.z];
    assert.ok(Math.abs(p[0] - 3 * k) < 1e-9 * k, `point ${p}`);
    const srf = r.objects.filter((o) => o.kind === 'surface');
    assert.ok(srf.length > 0, 'the sphere arrives');
  });
}
