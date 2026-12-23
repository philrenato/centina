// A filleted box in a .3dm is one closed solid with one Brep face per face of the model, a render mesh on every
// face, and the model's volume. The fixture holds the faces the Fillet command builds on a 20 mm box (radius 3):
// none, five edges, all twelve. They are sewn, flattened and written the way the app does it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';
import * as BREPREC from '../kernel/breprecord.mjs';
import { closeFaces } from '../kernel/solidbool.mjs';
import { outlineSolid } from '../kernel/solidcut.mjs';
import { tessellateBrep } from '../kernel/brepmesh.mjs';
import { closestPointOnSurface, surfacePointAndPartials } from '../kernel/surface.mjs';
import { curvePoint } from '../kernel/curve.mjs';
import { representativeInteriorPoint } from '../kernel/facesplit.mjs';
import { trivialTrimLoop } from '../kernel/trim.mjs';
import { exportDocument, exchangeBodyFromRhinoBrep } from '../io3dm.mjs';

const VENDOR = new URL('../vendor/rhino3dm/', import.meta.url).pathname;
const rhino = await createRequire(import.meta.url)(VENDOR + 'rhino3dm.cjs')({ locateFile: (p) => VENDOR + p });
const SOLIDS = JSON.parse(zlib.gunzipSync(fs.readFileSync(new URL('./fixtures/filleted_box_faces.json.gz', import.meta.url))));
const TOL = 0.001;

// The solid sewn, and its volume on its trimmed surfaces. Every solid here is convex about the origin, so a face
// looks away from it.
function sew(faces) {
  const sense = faces.map((f) => {
    const [u, v] = representativeInteriorPoint(f.trimLoop ?? trivialTrimLoop(f.srf), f.trimHoles ?? []);
    const { point: p, su: a, sv: b } = surfacePointAndPartials(f.srf, u, v);
    return Math.sign((a[1] * b[2] - a[2] * b[1]) * p[0] + (a[2] * b[0] - a[0] * b[2]) * p[1] + (a[0] * b[1] - a[1] * b[0]) * p[2]);
  });
  const res = closeFaces(faces.map((f, i) => ({ srf: f.srf, sense: sense[i] })), outlineSolid({ faces }));
  assert.ok(res.ok, res.reason);
  return res;
}

function recordOf(faces) {
  const sewn = sew(faces);
  const record = BREPREC.solidToBrepRecord(sewn.solid, { tolerance: TOL });
  assert.ok(record.ok, record.reason);
  const joined = BREPREC.mergeRecordFacesBySource(record, sewn.loopOwner, { tolerance: TOL });
  const runs = BREPREC.mergeRecordEdgeRuns(joined.record, { tolerance: TOL });
  return { record: runs.record, kept: joined.kept, volume: sewn.volume };
}

// The faces of a reopened Brep, each trim its edge laid back onto the face, in millimeters.
function reopenedFaces(brep, mmPer) {
  const { body } = exchangeBodyFromRhinoBrep(brep, { tolerance: TOL / mmPer });
  const surfaces = body.surfaces.map((s) => ({ ...s, ctrlNet: s.ctrlNet.map((row) => row.map(([x, y, z, w]) => [x * mmPer, y * mmPer, z * mmPer, w])) }));
  return body.faces.map((f) => {
    const srf = surfaces[f.surfaceIndex];
    const loops = f.loops.map((l) => l.trims.filter((t) => !t.singular).flatMap((t) => {
      const c = body.edges[t.edgeIndex].curve, a = c.knots[c.degree], z = c.knots[c.knots.length - 1 - c.degree];
      return Array.from({ length: 128 }, (_, i) => {
        const s = t.reversed ? z - (z - a) * (i / 128) : a + (z - a) * (i / 128);
        const r = closestPointOnSurface(srf, curvePoint(c, s).map((x) => x * mmPer));
        return [r.u, r.v];
      });
    }));
    return { srf, trimLoop: loops[0], trimHoles: loops.slice(1) };
  });
}

const CASES = [
  { name: 'a plain box', solid: 'plain', edges: 12, vertices: 8, units: 'millimeters' },
  // Where two rounds miter, the model's trim is a polyline of chords in (u, v) and the file's edge is a curve
  // through its points, so the two volumes agree only to the chords' sag.
  { name: 'a box with five edges filleted', solid: 'partial', units: 'millimeters', volumeWithin: 2e-5 },
  { name: 'a box with all edges filleted', solid: 'all', edges: 48, vertices: 24, units: 'millimeters' },
  { name: 'a box with all edges filleted, in inches', solid: 'all', edges: 48, vertices: 24, units: 'inches' },
];

for (const c of CASES) {
  test(`3dm export of ${c.name}: the model's faces, each with a mesh, one closed solid`, () => {
    const faces = SOLIDS[c.solid];
    const { record, kept, volume } = recordOf(faces);
    assert.deepEqual(kept, [], 'every face cut in pieces by the sew is one face again');
    const { bytes, skipped, unmeshed } = exportDocument(rhino, { units: c.units, tolerance: TOL, layers: [], objects: [{ kind: 'brep', name: c.solid, record }] }, { tessellateBrep });
    assert.deepEqual(skipped, []);
    const doc = rhino.File3dm.fromByteArray(bytes);
    assert.equal(doc.objects().count, 1);
    const brep = doc.objects().get(0).geometry();
    assert.equal(brep.faces().count, faces.length, 'Brep faces');
    assert.deepEqual(unmeshed, []);
    for (let i = 0; i < brep.faces().count; i++) {
      const m = brep.faces().get(i).getMesh(rhino.MeshType.Render);
      assert.ok(m && m.faces().count > 0, `face ${i} has a render mesh`);
    }
    assert.equal(brep.isSolid, true);
    const uses = new Array(brep.edges().count).fill(0);
    for (let i = 0; i < brep.faces().count; i++) {
      const loops = brep.faces().get(i).loops;
      for (let l = 0; l < loops.count; l++) {
        const trims = loops.get(l).trims;
        for (let t = 0; t < trims.count; t++) if (trims.get(t).edgeIndex >= 0) uses[trims.get(t).edgeIndex]++;
      }
    }
    assert.ok(uses.every((n) => n === 2), 'no naked edge');
    if (c.edges) assert.deepEqual([brep.edges().count, brep.vertices().count], [c.edges, c.vertices], 'edges, vertices');
    const mmPer = c.units === 'inches' ? 25.4 : 1;
    const back = sew(reopenedFaces(brep, mmPer)).volume;
    assert.ok(Math.abs(back - volume) <= volume * (c.volumeWithin ?? 1e-6), `volume ${back} against ${volume}`);
  });
}
