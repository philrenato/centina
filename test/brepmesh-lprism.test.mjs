// A creased closed wall (an L polyline extruded) with two L caps: every face
// meshes, the mesh lies on the solid, and the faces meet by shared vertices.
// An edge knot sitting on a crease must not get a second crease sample beside it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { brepRecordToRhino, exchangeBodyFromRhinoBrep } from '../io3dm.mjs';
import { tessellateBrep, brepMeshTopology } from '../kernel/brepmesh.mjs';
import { lPrismBody, lSegmentedPrismBody } from './brepmesh-fixtures.mjs';
import { chordAngleBound } from './brepmesh-gates.mjs';

const require = createRequire(import.meta.url);
const rhino = await require('../vendor/rhino3dm/rhino3dm.cjs')();
const OPTS = { chord: 1.7, angle: 20, maxFaceVertices: 20000, maxEdgeSamples: 2000 };

function check(body, label) {
  const m = tessellateBrep(body, OPTS);
  assert.deepEqual(m.report.refusedFaces, [], `${label}: refused`);
  const perFace = new Array(body.faces.length).fill(0);
  for (const f of m.triangleFace) perFace[f]++;
  assert.ok(perFace.every((n) => n > 0), `${label}: a face has no triangles ${perFace}`);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.positions.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], m.positions[i + k]); hi[k] = Math.max(hi[k], m.positions[i + k]); }
  const want = [[0, 0, 0], [120, 120, 90]];
  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(lo[k] - want[0][k]) <= OPTS.chord && Math.abs(hi[k] - want[1][k]) <= OPTS.chord, `${label}: bbox axis ${k} ${lo[k]}..${hi[k]}`);
  }
  const topo = brepMeshTopology(m);
  assert.equal(topo.nakedEdges, 0, `${label}: naked edges`);
  assert.equal(topo.misorientedEdges, 0, `${label}: misoriented edges`);
  assert.equal(topo.components.length, 1, `${label}: components`);
  const b = chordAngleBound(body, m);
  assert.ok(b.maxChord <= OPTS.chord * (1 + 1e-6), `${label}: chord ${b.maxChord}`);
}

function throughRhino(b) {
  const rec = {
    ok: true, surfaces: b.surfaces,
    edges: b.edges.map((e) => ({ ...e, closed: Math.hypot(e.start[0] - e.end[0], e.start[1] - e.end[1], e.start[2] - e.end[2]) < 1e-9 })),
    faces: b.faces.map((f) => ({ surfaceIndex: f.surfaceIndex, loops: f.loops.map((l) => ({ loopType: l.loopType, trims: l.trims })) })),
  };
  const r = brepRecordToRhino(rhino, rec, 1e-6);
  assert.ok(r && r.brep, r && r.log);
  const faces = r.brep.faces();
  for (let i = 0; i < faces.count; i++) if (b.faces[i].reversed) faces.get(i).orientationIsReversed = true;
  const back = exchangeBodyFromRhinoBrep(r.brep, { tolerance: 1e-6 });
  assert.ok(back.body, back.reason);
  return back.body;
}

for (const [name, make] of [['one seam edge, straight wall', lPrismBody], ['segment edges, cubic wall', lSegmentedPrismBody]]) {
  test(`L prism (${name}): wall and both caps mesh, closed and on the solid`, () => { check(make(), 'exact'); });
  // Read back from OpenNURBS there are no pcurves: every trim is projected onto
  // its surface, and an edge that starts on the wall's seam must run on the
  // side it leaves toward.
  test(`L prism (${name}) read back through OpenNURBS meshes the same`, () => { check(throughRhino(make()), 'rhino'); });
}
