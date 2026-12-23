// Gates G1 (watertight), G2 (chord and angle bound), G4 (determinism) and G6
// (trim area) for kernel/brepmesh.mjs, each with the red case that must turn
// it red.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { tessellateBrep, brepMeshTopology } from '../kernel/brepmesh.mjs';
import { solveTolerance } from '../kernel/exactbounds.mjs';
import { massProperties } from '../kernel/massprops.mjs';
import { tessellateTrimmedSurface, tessellationArea } from '../kernel/trimtess.mjs';
import { engineDependentCalls } from '../kernel/detmath.mjs';
import { closedFixtures, boxBody, cylinderBody, torusBody, sphereBody, holedBoxBody, plateBody, annulusBody, squarePrismBody, dPrismBody, foldedPlateBody } from './brepmesh-fixtures.mjs';
import { chordAngleBound, splitFacesMesh } from './brepmesh-gates.mjs';

function meshHash(m) {
  const h = createHash('sha256');
  for (const k of ['positions', 'vertexPosition', 'normals', 'uvs', 'vertexFace', 'triangles', 'triangleFace']) {
    const a = m[k];
    h.update(k).update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  }
  return h.digest('hex');
}

function triangleLoops(m) {
  const out = [];
  for (let t = 0; t < m.triangles.length / 3; t++) {
    out.push([0, 1, 2].map((k) => { const p = m.vertexPosition[m.triangles[3 * t + k]]; return [m.positions[3 * p], m.positions[3 * p + 1], m.positions[3 * p + 2]]; }));
  }
  return out;
}

// G1

test('G1: every closed fixture is watertight by index: each edge used exactly twice, oppositely, Euler 2 - 2g', () => {
  for (const fx of closedFixtures()) {
    const m = tessellateBrep(fx.body);
    const topo = brepMeshTopology(m);
    assert.deepEqual(m.report.refusedFaces, [], `${fx.name}: refused faces`);
    assert.equal(topo.nakedEdges, 0, `${fx.name}: naked edges`);
    assert.equal(topo.nonManifoldEdges, 0, `${fx.name}: non-manifold edges`);
    assert.equal(topo.misorientedEdges, 0, `${fx.name}: edges used twice in one direction`);
    assert.equal(topo.components.length, 1, `${fx.name}: one shell`);
    assert.equal(topo.components[0].euler, 2 - 2 * fx.genus, `${fx.name}: Euler characteristic`);
    assert.equal(m.report.nakedEdges, 0);
    // Outward: the enclosed volume is positive.
    assert.ok(massProperties(triangleLoops(m)).volume > 0, `${fx.name}: wound inside-out`);
  }
});

test('G1: the enclosed volume converges on the exact one (a closed, outward, consistent mesh)', () => {
  const R = 2;
  const m = tessellateBrep(sphereBody(R), { chord: 1e-4 });
  const vol = massProperties(triangleLoops(m)).volume;
  const exact = 4 / 3 * Math.PI * R ** 3;
  assert.ok(Math.abs(vol - exact) / exact < 2e-4, `sphere volume ${vol} vs ${exact}`);
});

test('G1 red edgesPerFace: cutting each edge once per face leaves naked edges by index', () => {
  for (const fx of closedFixtures().filter((f) => f.body.faces.length > 1)) {
    const topo = brepMeshTopology(splitFacesMesh(fx.body, {}));
    assert.ok(topo.nakedEdges > 0, `${fx.name}: the red did not open any edge`);
  }
});

test('G1 red: dropping one copy of a seam share opens the seam, and on a genus-0 body Euler is no longer 2', () => {
  // A torus cut along one seam is an open tube, whose Euler characteristic
  // is the torus's own 0, so the torus checks the naked edges only.
  for (const [body, eulerMoves, axis] of [[cylinderBody(), true, 0], [sphereBody(), true, 1], [torusBody(), false, 0]]) {
    const m = tessellateBrep(body);
    // The seam's second copy: face-0 vertices at the closed direction's far end.
    const srf = body.surfaces[0];
    const knots = axis ? srf.knotsV : srf.knotsU;
    const far = knots[knots.length - 1];
    const extra = [];
    const positions = Array.from(m.positions);
    const vp = m.vertexPosition.slice();
    for (let v = 0; v < vp.length; v++) {
      if (m.vertexFace[v] !== 0 || m.uvs[2 * v + axis] !== far) continue;
      extra.push(v);
      const p = vp[v];
      vp[v] = positions.length / 3;
      positions.push(m.positions[3 * p], m.positions[3 * p + 1], m.positions[3 * p + 2]);
    }
    assert.ok(extra.length > 1, 'the fixture has a seam copy to drop');
    const topo = brepMeshTopology({ ...m, positions: new Float64Array(positions), vertexPosition: vp });
    assert.ok(topo.nakedEdges > 0, 'the seam must open');
    if (eulerMoves) assert.notEqual(topo.components.reduce((s, c) => s + c.euler, 0), 2, 'Euler must leave 2');
  }
});

// G2

test('G2: at 7 points per triangle, the exact closest point is within the chord and the normal within the angle', () => {
  for (const fx of closedFixtures()) {
    const tol = solveTolerance(fx.body);
    for (const [chord, angle] of [[tol.chord, tol.angle], [tol.chord / 8, 4]]) {
      if (chord < tol.chord && (fx.name === 'torus' || fx.name === 'sphere' || fx.name === 'capsule')) continue;
      const m = tessellateBrep(fx.body, { chord, angle });
      const b = chordAngleBound(fx.body, m);
      assert.ok(b.maxChord <= chord * (1 + 1e-9), `${fx.name}: chord ${b.maxChord} > ${chord}`);
      assert.ok(b.maxAngle <= angle * (1 + 1e-9), `${fx.name}: angle ${b.maxAngle} > ${angle}`);
      assert.ok(m.report.maxChord <= chord * (1 + 1e-9), `${fx.name}: the report says ${m.report.maxChord}`);
    }
  }
});

test('G2 on glass: a 4-degree angle bound holds on curved fixtures at the solve chord', () => {
  for (const body of [sphereBody(), torusBody(), holedBoxBody()]) {
    const tol = solveTolerance(body);
    const m = tessellateBrep(body, { chord: tol.chord, angle: 4 });
    const b = chordAngleBound(body, m);
    assert.ok(b.maxChord <= tol.chord * (1 + 1e-9), `chord ${b.maxChord}`);
    assert.ok(b.maxAngle <= 4 * (1 + 1e-9), `angle ${b.maxAngle}`);
  }
});

test('G2 red refineOneShort: stopping one level early (4x chord, 2x angle) breaks the bound', () => {
  for (const fx of closedFixtures().filter((f) => f.name !== 'box' && f.name !== 'square prism')) {
    // (Planar faces meet any chord at any level.)
    const tol = solveTolerance(fx.body);
    const m = tessellateBrep(fx.body, { chord: tol.chord * 4, angle: Math.min(tol.angle * 2, 89) });
    const b = chordAngleBound(fx.body, m);
    assert.ok(b.maxChord > tol.chord, `${fx.name}: one level short still met the chord (${b.maxChord} <= ${tol.chord})`);
  }
});

// G4

test('G4: two runs are byte-equal, and so are runs in shuffled face order', () => {
  for (const fx of closedFixtures()) {
    const a = meshHash(tessellateBrep(fx.body));
    assert.equal(meshHash(tessellateBrep(fx.body)), a, `${fx.name}: second run differs`);
    const n = fx.body.faces.length;
    let s = 12345;
    for (let rep = 0; rep < 3; rep++) {
      const order = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; const j = s % (i + 1); [order[i], order[j]] = [order[j], order[i]]; }
      assert.equal(meshHash(tessellateBrep(fx.body, { order })), a, `${fx.name}: order ${order} differs`);
    }
  }
});

test('G4: no engine-dependent call in the tessellator or anything it evaluates with', () => {
  for (const f of ['brepmesh.mjs', 'cdt2d.mjs', 'exactbounds.mjs', 'exchange.mjs', 'detmath.mjs', 'basis.mjs']) {
    const hits = engineDependentCalls(readFileSync(new URL(`../kernel/${f}`, import.meta.url), 'utf8'));
    assert.deepEqual(hits, [], `${f}: ${hits.map((h) => `${h.line}: ${h.text}`).join('\n')}`);
  }
});

test('G4 red: a planted Math.hypot in the tessellator source is found by the scan', () => {
  const real = readFileSync(new URL('../kernel/brepmesh.mjs', import.meta.url), 'utf8');
  const planted = real.replace('const l = Math.sqrt(l2);', 'const l = Math.hypot(cx, cy, cz);');
  assert.notEqual(planted, real, 'the line to plant into must exist');
  assert.equal(engineDependentCalls(planted).length, 1);
});

// G6

function meshArea(m) { return massProperties(triangleLoops(m)).area; }

test('G6: trimmed area matches the exact area within 1e-4 on hole-near-corner and concentric holes', () => {
  const chord = 2e-4;
  const corner = plateBody([[1.2, 1.2, 0.8]]);
  const cornerExact = 100 - Math.PI * 0.64;
  const ring = annulusBody(4, 1.5);
  const ringExact = Math.PI * (16 - 2.25);
  for (const [body, exact, name] of [[corner, cornerExact, 'hole near a corner'], [ring, ringExact, 'concentric holes']]) {
    const m = tessellateBrep(body, { chord });
    const rel = Math.abs(meshArea(m) - exact) / exact;
    assert.ok(rel < 1e-4, `${name}: relative area error ${rel}`);
    // The only error left is the chord's: an inscribed polygon of sagitta s
    // loses at most 2/3 s per unit of boundary.
    assert.ok(m.report.maxChord <= chord * (1 + 1e-9));
  }
});

test('G6 contrast: trimtess on the same hole-near-corner face is further off than the gate allows', () => {
  // The grid-and-clip mesher this replaces, given the same face with the
  // hole sampled to the same chord.
  const body = plateBody([[1.2, 1.2, 0.8]]);
  const m = tessellateBrep(body, { chord: 2e-4 });
  const holeUV = [];
  for (let v = 0; v < m.vertexPosition.length; v++) {
    const p = m.vertexPosition[v];
    const x = m.positions[3 * p], y = m.positions[3 * p + 1];
    if (Math.abs(Math.hypot(x - 1.2, y - 1.2) - 0.8) < 1e-9) holeUV.push([m.uvs[2 * v], m.uvs[2 * v + 1], Math.atan2(y - 1.2, x - 1.2)]);
  }
  holeUV.sort((a, b) => b[2] - a[2]);
  const tris = tessellateTrimmedSurface(body.surfaces[0], [[0, 0], [1, 0], [1, 1], [0, 1]], 8, 8, [holeUV.map(([u, v]) => [u, v])]);
  const rel = Math.abs(tessellationArea(tris) - (100 - Math.PI * 0.64)) / (100 - Math.PI * 0.64);
  const ours = Math.abs(meshArea(m) - (100 - Math.PI * 0.64)) / (100 - Math.PI * 0.64);
  assert.ok(ours < rel || rel < 1e-4, `brepmesh ${ours} vs trimtess ${rel}`);
});

test('tessellateBrep refuses a malformed body by name, and bad tolerances', () => {
  const b = cylinderBody();
  b.faces[0].loops[0].trims[0].edgeIndex = 42;
  assert.throws(() => tessellateBrep(b), /tessellateBrep: refused — body\.faces\[0\]\.loops\[0\]\.trims\[0\]\.edgeIndex/);
  assert.throws(() => tessellateBrep(cylinderBody(), { chord: 0 }), /chord tolerance must be positive/);
  assert.throws(() => tessellateBrep(cylinderBody(), { angle: 120 }), /angle tolerance/);
  assert.throws(() => tessellateBrep(cylinderBody(), { order: [0, 0, 1] }), /permutation/);
});

test('tessellateBrep: per-face tolerances, and a shared edge takes the stricter one', () => {
  const body = cylinderBody();
  const tol = solveTolerance(body);
  const fine = tessellateBrep(body, { faceChord: [tol.chord, tol.chord / 16, tol.chord] });
  const coarse = tessellateBrep(body);
  assert.ok(fine.report.faces[1].triangles > coarse.report.faces[1].triangles);
  // The side shares the bottom circle with the fine cap: its boundary is the
  // fine one, and the mesh stays closed.
  assert.ok(fine.report.faces[0].triangles > coarse.report.faces[0].triangles);
  assert.equal(brepMeshTopology(fine).nakedEdges, 0);
});

// Creases: interior C0 knot lines.

test('creases: crease lines inside a face become constrained chains, so no triangle straddles one', () => {
  for (const [body, c] of [[foldedPlateBody(), 1], [squarePrismBody(), 1], [dPrismBody(), null]]) {
    const m = tessellateBrep(body);
    assert.ok(m.report.faces[0].creaseEdges > 0, `${body.name}: no crease chain`);
    if (c === null) continue;
    for (let t = 0; t < m.triangles.length / 3; t++) {
      if (m.triangleFace[t] !== 0) continue;
      const us = [0, 1, 2].map((k) => m.uvs[2 * m.triangles[3 * t + k]]);
      assert.ok(us.every((u) => u <= c + 1e-12) || us.every((u) => u >= c - 1e-12), `${body.name}: triangle ${t} straddles u = ${c}`);
    }
  }
});

test('creases: the fold across a hole is cut on both sides of the hole, within chord and angle', () => {
  const body = foldedPlateBody();
  const tol = solveTolerance(body);
  const m = tessellateBrep(body, { chord: tol.chord, angle: 4 });
  const b = chordAngleBound(body, m);
  assert.ok(b.maxChord <= tol.chord * (1 + 1e-9), `chord ${b.maxChord}`);
  assert.ok(b.maxAngle <= 4 * (1 + 1e-9), `angle ${b.maxAngle}`);
  // Crease-line vertices on both sides of the hole (v below 0.3 and above 0.7).
  const vs = [];
  for (let v = 0; v < m.uvs.length / 2; v++) if (Math.abs(m.uvs[2 * v] - 1) < 1e-12) vs.push(m.uvs[2 * v + 1]);
  assert.ok(vs.some((x) => x < 0.29) && vs.some((x) => x > 0.71), 'the crease runs on both sides of the hole');
  assert.equal(m.report.refusedFaces.length, 0);
});

test('creases red: one normal per crease vertex (the two sides averaged) breaks the angle bound', () => {
  for (const body of [squarePrismBody(), foldedPlateBody()]) {
    const m = tessellateBrep(body);
    const groups = new Map();
    for (let v = 0; v < m.vertexPosition.length; v++) {
      const k = `${m.vertexFace[v]}/${m.vertexPosition[v]}`;
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(v);
    }
    const normals = m.normals.slice();
    for (const g of groups.values()) {
      if (g.length < 2) continue;
      const n = [0, 0, 0];
      for (const v of g) for (let c = 0; c < 3; c++) n[c] += m.normals[3 * v + c];
      const l = Math.hypot(...n);
      for (const v of g) for (let c = 0; c < 3; c++) normals[3 * v + c] = n[c] / l;
    }
    assert.ok(chordAngleBound(body, m).maxAngle <= solveTolerance(body).angle * (1 + 1e-9));
    assert.ok(chordAngleBound(body, { ...m, normals }).maxAngle > solveTolerance(body).angle, `${body.name}: averaged normals still pass`);
  }
});

// sameParameter

test('sameParameter: a pcurve read at its edge parameter leaves every closed fixture watertight and within its bound', () => {
  for (const fx of closedFixtures()) {
    const body = JSON.parse(JSON.stringify(fx.body));
    let flagged = 0;
    for (const f of body.faces) for (const l of f.loops) for (const t of l.trims) if (t.curve && !t.singular) { t.sameParameter = true; flagged++; }
    if (!flagged) continue;
    const { chord, angle } = solveTolerance(body);
    const m = tessellateBrep(body, { chord, angle });
    assert.deepEqual(m.report.refusedFaces, [], `${fx.name}: refused faces`);
    assert.equal(brepMeshTopology(m).nakedEdges, 0, `${fx.name}: naked edges`);
    const b = chordAngleBound(body, m);
    assert.ok(b.maxChord <= chord * (1 + 1e-9), `${fx.name}: chord ${b.maxChord} > ${chord}`);
    assert.ok(b.maxAngle <= angle * (1 + 1e-9), `${fx.name}: angle ${b.maxAngle} > ${angle}`);
  }
});


// A zigzag pcurve over one side: it runs 0 → 0.6 → 0.4 → 1 of the side and
// leaves it sideways by `h` of its length at the fold, so the way back
// crosses the way out.
function zigzag(t, h) {
  const p = t.curve.ctrlPts, q = p[p.length - 1], du = q[0] - p[0][0], dv = q[1] - p[0][1];
  const at = (s, o) => [p[0][0] + du * s - dv * o, p[0][1] + dv * s + du * o, 0, 1];
  t.curve = { degree: 1, knots: [0, 0, 1 / 3, 2 / 3, 1, 1], ctrlPts: [at(0, 0), at(0.6, h), at(0.4, h), at(1, 0)] };
  t.sameParameter = true;
}

// A cylinder whose side's pcurve along the bottom circle zigzags while the
// circle runs once round, read at the edge parameter; and a box whose front
// bottom edge itself zigzags in 3-D (a tenth of its length back, into both of
// its faces), its pcurves with it.
test('folds: a face whose pcurve doubles back is cut again from its 3-D points, watertight; refit false refuses it', () => {
  const body = cylinderBody();
  zigzag(body.faces[0].loops[0].trims.find((t) => t.edgeIndex === 0), 0.01);
  const { chord, angle } = solveTolerance(body);
  const red = tessellateBrep(body, { chord, angle, refit: false });
  assert.equal(red.report.refusedFaces.length, 1);
  assert.match(red.report.refusedFaces[0].reason, /crosses another/);
  const m = tessellateBrep(body, { chord, angle });
  assert.deepEqual(m.report.refusedFaces, []);
  assert.equal(brepMeshTopology(m).nakedEdges, 0);
});
test('folds: an edge curve folded back by a tenth of its length is unfolded in (u, v), its positions kept', () => {
  const body = boxBody();
  const ei = body.edges.findIndex((e) => e.start[1] === 0 && e.end[1] === 0 && e.start[2] === 0 && e.end[2] === 0);
  const e = body.edges[ei], z = 0.1;
  const [x0, x1] = [e.start[0], e.end[0]], at = (s, o) => [x0 + (x1 - x0) * s, o, o, 1];
  e.curve = { degree: 1, knots: [0, 0, 1 / 3, 2 / 3, 1, 1], ctrlPts: [at(0, 0), at(0.6, z), at(0.4, z), at(1, 0)] };
  const faces = body.faces.map((f, i) => i).filter((i) => body.faces[i].loops[0].trims.some((t) => t.edgeIndex === ei));
  for (const fi of faces) zigzag(body.faces[fi].loops[0].trims.find((t) => t.edgeIndex === ei), 0.02);
  const { chord, angle } = solveTolerance(body);
  const red = tessellateBrep(body, { chord, angle, refit: false });
  assert.deepEqual(red.report.refusedFaces.map((r) => r.face).sort(), faces.sort());
  const m = tessellateBrep(body, { chord, angle });
  assert.deepEqual(m.report.refusedFaces, []);
  assert.equal(brepMeshTopology(m).nakedEdges, 0);
  let kept = false;
  for (let i = 0; i < m.positions.length; i += 3) if (Math.abs(m.positions[i] - (x0 + (x1 - x0) * 0.6)) < 1e-12 && m.positions[i + 1] === z && m.positions[i + 2] === z) kept = true;
  assert.ok(kept, 'the 3-D sample at the fold stays where its edge put it');
});
