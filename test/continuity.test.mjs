import test from 'node:test';
import assert from 'node:assert/strict';
import { continuityGrade, continuityStations, gradeContinuityEdge, continuityCounts, continuityLine, measureContinuityStation, seamDirection, seamSides, uvInLoops } from '../kernel/continuity.mjs';
import { surfaceDerivs2 } from '../kernel/curvature.mjs';
import { closestPointOnSurface } from '../kernel/surface.mjs';
import { revolve } from '../kernel/primitives.mjs';

const THR = { tangentDeg: 0.5, curvatureRel: 0.05, gapTol: 0.05 };

test('grade follows the two readings', () => {
  assert.equal(continuityGrade(90, 0, THR), 'G0');
  assert.equal(continuityGrade(0.1, 1, THR), 'G1');
  assert.equal(continuityGrade(0.1, 0.01, THR), 'G2');
  assert.equal(continuityGrade(0.1, null, THR), 'G1');
  assert.equal(continuityGrade(null, null, THR), 'G0');
});

test('stations sit strictly inside the edge, at least 16', () => {
  const st = continuityStations([[0, 0, 0], [10, 0, 0]]);
  assert.equal(st.length, 16);
  assert.ok(st[0].point[0] > 0 && st[15].point[0] < 10);
  assert.deepEqual(continuityStations([[0, 0, 0]]), []);
});

test('an edge with nothing measurable has no grade, never a number', () => {
  const g = gradeContinuityEdge([{ gap: null, breakDeg: null, curvatureRel: null }], THR);
  assert.equal(g.grade, null);
  assert.equal(g.breakDegMax, null);
  assert.equal(g.stations, 0);
});

test('grade is the worst station; faces apart are not a seam', () => {
  const ok = gradeContinuityEdge([{ gap: 0, breakDeg: 0, curvatureRel: 0 }, { gap: 0, breakDeg: 0.2, curvatureRel: 0.4 }], THR);
  assert.equal(ok.grade, 'G1');
  assert.equal(ok.curvRelMax, 0.4);
  assert.equal(gradeContinuityEdge([{ gap: 3, breakDeg: 0, curvatureRel: 0 }], THR).grade, null);
});

test('counts and the status line', () => {
  const edges = [{ grade: 'G2' }, { grade: 'G1', breakDegMax: 0.1 }, { grade: 'G0', breakDegMax: 90 }, { open: true }];
  assert.deepEqual(continuityCounts(edges), { G2: 1, G1: 1, G0: 1, open: 1, unmeasured: 0 });
  const line = continuityLine(edges);
  assert.match(line, /^GCon — 4 edges: 1 G2 · 1 G1 · 1 G0 · 1 open/);
  assert.ok(line.length <= 71);
});

const plane = (z, flip) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1],
  ctrlNet: [[[0, 0, z, 1], [0, 1, z, 1]], [[1, 0, z, 1], [1, 1, z, 1]]] });

test('two planes meeting at a right angle break by 90 degrees; coplanar ones by 0', () => {
  const A = { srf: plane(0), inside: [0.5, 0.5, 0] };
  const wall = { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1],
    ctrlNet: [[[1, 0, 0, 1], [1, 1, 0, 1]], [[1, 0, 1, 1], [1, 1, 1, 1]]] };
  const B = { srf: wall, inside: [1, 0.5, 0.5] };
  const st = continuityStations([[1, 0, 0], [1, 1, 0]])[3];
  const ev = { project: (s, p) => closestPointOnSurface(s, p), derivs2: surfaceDerivs2 };
  const m = measureContinuityStation(A, B, st, ev, 1);
  assert.ok(Math.abs(m.breakDeg - 90) < 1e-6, String(m.breakDeg));
  assert.ok(m.gap < 1e-9);
  const flat = { srf: { ...plane(0), ctrlNet: [[[1, 0, 0, 1], [1, 1, 0, 1]], [[2, 0, 0, 1], [2, 1, 0, 1]]] }, inside: [1.5, 0.5, 0] };
  const m2 = measureContinuityStation(A, flat, st, ev, 1);
  assert.ok(m2.breakDeg < 1e-6 && m2.curvatureRel === 0, JSON.stringify(m2));
});

const EV = { project: (s, p) => closestPointOnSurface(s, p), derivs2: surfaceDerivs2 };
const worstOf = (A, B, pts) => gradeContinuityEdge(continuityStations(pts).map((s) => measureContinuityStation(A, B, s, EV, 0.02)), THR);
// A cylinder of radius 10, u round the axis and v up it.
const cylinder = () => {
  const s = revolve({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[10, 0, 0, 1], [10, 0, 20, 1]] }, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  return { degU: s.degV, degV: s.degU, knotsU: s.knotsV, knotsV: s.knotsU, ctrlNet: s.ctrlNet[0].map((_, j) => s.ctrlNet.map((row) => row[j])) };
};
const faceOf = (srf, loops) => ({ srf, reach: 0.05, steps: [0.02, 0.08, 0.32],
  domain: [srf.knotsU[0], srf.knotsU.at(-1), srf.knotsV[0], srf.knotsV.at(-1)],
  contains: loops ? (u, v) => {
    const u0 = srf.knotsU[0], w = srf.knotsU.at(-1) - u0;
    return uvInLoops(u0 + ((((u - u0) % w) + w) % w), v, loops);
  } : null });

test('a closed surface\'s seam is one interior edge, smooth to G2', () => {
  const face = faceOf(cylinder());
  const line = [[10, 0, 0], [10, 0, 20]];
  assert.equal(seamDirection(face, continuityStations(line), EV, THR.gapTol), 'u');
  const [A, B] = seamSides(face, 'u', EV);
  const g = worstOf(A, B, line);
  assert.equal(g.grade, 'G2', JSON.stringify(g));
});

test('a rim, and a slot side lying on the seam, are not seams', () => {
  const srf = cylinder(), [u0, u1, v0, v1] = faceOf(srf).domain;
  const rim = Array.from({ length: 33 }, (_, i) => [10 * Math.cos((i / 32) * Math.PI), 10 * Math.sin((i / 32) * Math.PI), 0]);
  assert.equal(seamDirection(faceOf(srf), continuityStations(rim), EV, THR.gapTol), null);
  // With a region to ask: a step along the rim stays in the face, and says nothing.
  const whole = [[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]];
  assert.equal(seamDirection(faceOf(srf, whole), continuityStations(rim), EV, THR.gapTol), null);
  // A slot cut over v in (0.4, 0.6) that stops at the seam: the face is on one side of it only.
  const at = (t) => u0 + t * (u1 - u0), up = (t) => v0 + t * (v1 - v0);
  const slotted = faceOf(srf, [[[at(0), up(0)], [at(1), up(0)], [at(1), up(1)], [at(0), up(1)], [at(0), up(0.6)], [at(0.1), up(0.6)], [at(0.1), up(0.4)], [at(0), up(0.4)]]]);
  assert.equal(seamDirection(slotted, continuityStations([[10, 0, 8], [10, 0, 12]]), EV, THR.gapTol), null);
  assert.equal(seamDirection(slotted, continuityStations([[10, 0, 0], [10, 0, 8]]), EV, THR.gapTol), 'u');
});

test('the side of a trimmed face comes from its region, not its centroid: a patch in its hole is smooth', () => {
  const srf = cylinder(), [u0, u1, v0, v1] = faceOf(srf).domain;
  const uc = u0 + 0.3 * (u1 - u0), vc = (v0 + v1) / 2;
  const hole = Array.from({ length: 128 }, (_, i) => [uc + 0.05 * (u1 - u0) * Math.cos((i / 64) * Math.PI), vc + 0.1 * (v1 - v0) * Math.sin((i / 64) * Math.PI)]);
  const outline = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
  const band = faceOf(srf, [outline, hole]), patch = faceOf(srf, [hole]);
  const pts = [...hole, hole[0]].map(([u, v]) => surfaceDerivs2(srf, u, v).S);
  // The centroids a reader without the region would aim at: the cylinder's middle, and the hole's.
  band.inside = [0, 0, 10];
  patch.inside = [0, 1, 2].map((k) => pts.reduce((a, p) => a + p[k], 0) / pts.length);
  const g = worstOf(band, patch, pts);
  assert.equal(g.grade, 'G2', JSON.stringify(g));
});
