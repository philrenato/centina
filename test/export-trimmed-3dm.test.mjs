// Exporting a trimmed face as a trimmed B-rep — the delivery end of the
// write path (fitted curves, pcurves, authoring bindings); this is what an
// Export .3dm produces.
//
// Writing the uncut base surface instead would be a plausible-looking wrong
// answer, and the reason to open a boolean in Rhino is to check whether it
// is right.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { exportDocument, trimmedSurfaceToRhinoBrep } from '../io3dm.mjs';
import { extrude, makeCircle } from '../kernel/primitives.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const VENDOR = path.join(HERE, '..', 'vendor', 'rhino3dm');
const rhino = await require(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });

// A bilinear plane over [-10,10]^2 in this kernel's own representation, so
// (u,v) IS (x,y) and a trim loop's parameters are readable by eye.
const PLANE = {
  degU: 1, degV: 1,
  knotsU: [-10, -10, 10, 10], knotsV: [-10, -10, 10, 10],
  ctrlNet: [[[-10, -10, 0, 1], [-10, 10, 0, 1]], [[10, -10, 0, 1], [10, 10, 0, 1]]],
};
const ring = (r, n, cx = 0, cy = 0) => Array.from({ length: n }, (_, i) => {
  const t = (i / n) * Math.PI * 2;
  return [cx + r * Math.cos(t), cy + r * Math.sin(t)];
});

test('fixture check: the plane maps (u,v) straight onto (x,y)', () => {
  // Everything below reads trim parameters as if they were coordinates, which
  // is only true if this holds. Asserted against the surface's own domain and
  // an evaluated point — not against ON_Brep's bounding box, which is loose:
  // [-6, 6] for a radius-5 trim on a 20x20 plane, matching neither the trim
  // nor the surface.
  const built = trimmedSurfaceToRhinoBrep(rhino, { ...PLANE, trimLoop: ring(5, 64), trimHoles: [] }, 0.001);
  assert.ok(built && built.brep, `refused: ${built && built.log}`);
  const srf = built.brep.faces().get(0).underlyingSurface();
  assert.deepEqual(srf.domain(0), [-10, 10]);
  assert.deepEqual(srf.domain(1), [-10, 10]);
  const p = srf.pointAt(3, -4);
  assert.ok(Math.hypot(p[0] - 3, p[1] + 4, p[2]) < 1e-9,
    `(u,v)=(3,-4) must evaluate to (3,-4,0), got ${JSON.stringify(p)}`);
});

test('a trimmed face becomes a valid B-rep, judged by OpenNURBS', () => {
  const built = trimmedSurfaceToRhinoBrep(rhino, { ...PLANE, trimLoop: ring(5, 64), trimHoles: [] }, 0.001);
  assert.ok(built.brep, `refused: ${built.log}`);
  assert.equal(built.log, '', 'valid with an empty log');
  assert.equal(built.brep.faces().count, 1);
  assert.equal(built.brep.faces().get(0).loops.count, 1);
});

test('and a face with a hole keeps both loops', () => {
  const built = trimmedSurfaceToRhinoBrep(rhino, {
    ...PLANE, trimLoop: ring(8, 64), trimHoles: [ring(3, 48).reverse()],
  }, 0.001);
  assert.ok(built.brep, `refused: ${built.log}`);
  assert.equal(built.brep.faces().get(0).loops.count, 2, 'outer plus hole');
});

test('the whole-document export carries it — through exportDocument, not the helper', () => {
  // The helper test covers the conversion; this checks that the payload kind is
  // wired, which is the part an Export button depends on.
  const { bytes, skipped } = exportDocument(rhino, {
    tolerance: 0.001,
    layers: [{ id: 0, name: 'Default', color: { r: 0, g: 0, b: 0 }, parentId: null }],
    objects: [{ kind: 'trimmedsurface', layerId: 0, name: 'disc', ...PLANE, trimLoop: ring(5, 64), trimHoles: [] }],
  });
  assert.equal(skipped.length, 0, `nothing may be skipped: ${JSON.stringify(skipped)}`);
  const back = rhino.File3dm.fromByteArray(bytes);
  assert.equal(back.objects().count, 1);
  const geo = back.objects().get(0).geometry();
  assert.equal(geo.constructor.name, 'Brep', 'it must arrive as a Brep, not a Surface');
  assert.equal(geo.faces().get(0).loops.count, 1);
  const [valid] = geo.isValidWithLog;
  assert.equal(valid, true, 'and still valid after the round trip');
});

test('an unbuildable trim is named, not silently dropped', () => {
  // Two points cannot bound a region. The export must say so by name rather
  // than leave a face silently missing.
  const { skipped } = exportDocument(rhino, {
    tolerance: 0.001, layers: [],
    objects: [{ kind: 'trimmedsurface', layerId: null, name: 'degenerate', ...PLANE, trimLoop: [[0, 0], [1, 1]], trimHoles: [] }],
  });
  assert.equal(skipped.length, 1);
  assert.match(skipped[0].kind, /trimmed surface/);
});

// A face that goes all round a closed surface, its boundary in the runs a
// fitter gives: round one rim, up the seam, back round the other, down the seam.
const line = (a, b) => ({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...a, 1], [...b, 1]] });
const backwards = (c) => ({ ...c, knots: c.knots.map((k) => c.knots[0] + c.knots.at(-1) - k).reverse(), ctrlPts: [...c.ctrlPts].reverse() });
const R = 8, rim = (z, r = R) => { const c = makeCircle([0, 0, z], [1, 0, 0], [0, 1, 0], r); return { degree: c.degree, knots: c.knots, ctrlPts: c.ctrlPts }; };
function allRound(srf, v0, v1, lower, upper) {
  const [u0, u1] = [srf.knotsU[0], srf.knotsU.at(-1)];
  const at = (c) => c.ctrlPts[0].slice(0, 3);
  const runs = [
    { pcurve: line([u0, v0, 0], [u1, v0, 0]), edge: lower },
    { pcurve: line([u1, v0, 0], [u1, v1, 0]), edge: line(at(lower), at(upper)) },
    { pcurve: line([u1, v1, 0], [u0, v1, 0]), edge: backwards(upper) },
    { pcurve: line([u0, v1, 0], [u0, v0, 0]), edge: line(at(upper), at(lower)) },
  ];
  return { ...srf, trimLoop: [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], trimHoles: [], trimLoopFit: { runs } };
}

test('a loose wall all round a closed surface has one seam edge', () => {
  const srf = extrude(makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], R), [0, 0, 1], 10);
  const [a, b] = [srf.knotsV[0], srf.knotsV.at(-1)];
  const built = trimmedSurfaceToRhinoBrep(rhino, allRound(srf, a + 0.2 * (b - a), a + 0.8 * (b - a), rim(2), rim(8)), 0.001);
  assert.ok(built.brep, `refused: ${built.log}`);
  assert.equal(built.brep.edges().count, 3, 'two rims and the seam');
  assert.equal(built.brep.vertices().count, 2);
});

test('a loose face with an apex writes it as a singular trim', () => {
  // A cone: the extruded circle with its far row collapsed to the apex.
  const wall = extrude(makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], R), [0, 0, 1], 12);
  const srf = { ...wall, ctrlNet: wall.ctrlNet.map(([p, q]) => [p, [0, 0, 12, q[3]]]) };
  const [a, b] = [srf.knotsV[0], srf.knotsV.at(-1)];
  const apex = { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[0, 0, 12, 1], [0, 0, 12, 1]] };
  const face = allRound(srf, a, b, rim(0), apex);
  face.trimLoopFit.runs[1].edge = line([R, 0, 0], [0, 0, 12]);
  face.trimLoopFit.runs[3].edge = line([0, 0, 12], [R, 0, 0]);
  const built = trimmedSurfaceToRhinoBrep(rhino, face, 0.001);
  assert.ok(built.brep, `refused: ${built.log}`);
  assert.equal(built.brep.edges().count, 2, 'the rim and the seam, no edge at the apex');
  assert.equal(built.brep.faces().get(0).loops.get(0).trims.count, 4);
});
