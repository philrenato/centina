// brepmesh on Breps read through rhino3dm, which exposes topology but no 2-D
// pcurves: every trim is projected from its shared 3-D edge. The exact
// fixtures go through OpenNURBS's own Brep validator on the way, which makes
// them an independently checked input.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { brepRecordToRhino, exchangeBodyFromRhinoBrep } from '../io3dm.mjs';
import { tessellateBrep, brepMeshTopology } from '../kernel/brepmesh.mjs';
import { solveTolerance } from '../kernel/exactbounds.mjs';
import { validateExchangeBody } from '../kernel/exchange.mjs';
import { curvePoint } from '../kernel/curve.mjs';
import { closedFixtures } from './brepmesh-fixtures.mjs';
import { chordAngleBound, countLeaks } from './brepmesh-gates.mjs';

const require = createRequire(import.meta.url);
const rhino = await require('../vendor/rhino3dm/rhino3dm.cjs')();

// An exchange body as the record brepRecordToRhino writes: closed edges
// flagged, singular trims given their ON iso side (W 3, S 4, E 5, N 6).
function asRecord(b) {
  return {
    ok: true,
    surfaces: b.surfaces,
    edges: b.edges.map((e) => ({ ...e, closed: Math.hypot(e.start[0] - e.end[0], e.start[1] - e.end[1], e.start[2] - e.end[2]) < 1e-9 })),
    faces: b.faces.map((f) => ({
      surfaceIndex: f.surfaceIndex,
      loops: f.loops.map((l) => ({
        loopType: l.loopType,
        trims: l.trims.map((t) => {
          if (!t.singular) return t;
          const S = b.surfaces[f.surfaceIndex];
          const a = curvePoint(t.curve, t.curve.knots[0]), c = curvePoint(t.curve, t.curve.knots[t.curve.knots.length - 1]);
          const iso = Math.abs(a[0] - c[0]) < 1e-12 ? (Math.abs(a[0] - S.knotsU[0]) < 1e-12 ? 3 : 5) : (Math.abs(a[1] - S.knotsV[0]) < 1e-12 ? 4 : 6);
          return { ...t, iso };
        }),
      })),
    })),
  };
}

function throughRhino(body) {
  const r = brepRecordToRhino(rhino, asRecord(body), 1e-6);
  assert.ok(r && r.brep, `OpenNURBS refused the fixture: ${r && r.log}`);
  const faces = r.brep.faces();
  for (let i = 0; i < faces.count; i++) if (body.faces[i].reversed) faces.get(i).orientationIsReversed = true;
  const back = exchangeBodyFromRhinoBrep(r.brep, { tolerance: 1e-6 });
  assert.ok(back.body, back.reason);
  assert.deepEqual(validateExchangeBody(back.body), []);
  return back.body;
}

test('3dm: every exact fixture is a valid OpenNURBS Brep, and comes back with its topology and orientation', () => {
  for (const fx of closedFixtures()) {
    const back = throughRhino(fx.body);
    assert.equal(back.faces.length, fx.body.faces.length, fx.name);
    assert.equal(back.edges.length, fx.body.edges.length, fx.name);
    assert.deepEqual(back.faces.map((f) => f.reversed), fx.body.faces.map((f) => f.reversed), `${fx.name}: orientation`);
    assert.ok(back.faces.every((f) => f.loops.every((l) => l.trims.every((t) => t.curve === null))), 'the record carries no pcurves');
  }
});

test('3dm G1/G2/G3: projected trims (no pcurves) still give closed, bounded, leak-free meshes', () => {
  for (const fx of closedFixtures()) {
    const body = throughRhino(fx.body);
    const m = tessellateBrep(body);
    const topo = brepMeshTopology(m);
    assert.deepEqual(m.report.refusedFaces, [], fx.name);
    assert.equal(topo.nakedEdges, 0, `${fx.name}: naked`);
    assert.equal(topo.misorientedEdges, 0, `${fx.name}: misoriented`);
    assert.equal(topo.components.length, 1, fx.name);
    assert.equal(topo.components[0].euler, 2 - 2 * fx.genus, `${fx.name}: Euler`);
    const tol = solveTolerance(body);
    const b = chordAngleBound(body, m);
    assert.ok(b.maxChord <= tol.chord * (1 + 1e-6), `${fx.name}: chord ${b.maxChord} > ${tol.chord}`);
    assert.ok(b.maxAngle <= tol.angle * (1 + 1e-6), `${fx.name}: angle ${b.maxAngle}`);
    assert.equal(countLeaks(m, fx.interior, 100000), 0, `${fx.name}: leaks`);
  }
});

test('3dm: a periodic torus saved by Rhino 8 tessellates closed (genus 1), within its chord', () => {
  const file = rhino.File3dm.fromByteArray(new Uint8Array(readFileSync(new URL('./fixtures/periodic_torus_rhino8.3dm', import.meta.url))));
  const tol = file.settings().modelAbsoluteTolerance;
  const objs = file.objects();
  let n = 0;
  for (let i = 0; i < objs.count; i++) {
    const g = objs.get(i).geometry();
    if (g.constructor.name !== 'Brep') continue;
    const r = exchangeBodyFromRhinoBrep(g, { tolerance: tol });
    assert.ok(r.body, r.reason);
    const m = tessellateBrep(r.body);
    const topo = brepMeshTopology(m);
    assert.equal(topo.nakedEdges, 0);
    assert.equal(topo.components[0].euler, 0);
    const b = chordAngleBound(r.body, m);
    assert.ok(b.maxChord <= solveTolerance(r.body).chord * (1 + 1e-6), `chord ${b.maxChord}`);
    n++;
  }
  assert.equal(n, 1);
});
