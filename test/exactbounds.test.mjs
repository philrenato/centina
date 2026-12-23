import test from 'node:test';
import assert from 'node:assert/strict';
import { solveTolerance, bodyBounds, faceBounds, distanceToBox, viewChordTolerances, stillChordScale } from '../kernel/exactbounds.mjs';
import { tessellateBrep } from '../kernel/brepmesh.mjs';
import { extrude, makeCircle } from '../kernel/primitives.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import { closedFixtures, makeBodyBuilder, pline } from './brepmesh-fixtures.mjs';

function facePoints(body, chord) {
  const m = tessellateBrep(body, { chord });
  const per = body.faces.map(() => []);
  for (let v = 0; v < m.vertexPosition.length; v++) {
    const p = m.vertexPosition[v];
    per[m.vertexFace[v]].push([m.positions[3 * p], m.positions[3 * p + 1], m.positions[3 * p + 2]]);
  }
  return per;
}

test('exactbounds: the solve cut is 1/2000 of the control-net diagonal at 15 degrees', () => {
  const body = closedFixtures()[0].body; // 4 x 3 x 2 box
  const t = solveTolerance(body);
  assert.equal(t.angle, 15);
  assert.ok(Math.abs(t.chord - Math.sqrt(29) / 2000) < 1e-15);
  assert.deepEqual(Array.from(bodyBounds(body)), [0, 0, 0, 4, 3, 2]);
});

test('exactbounds: every face box contains its face (sampled densely), on every fixture', () => {
  for (const fx of closedFixtures()) {
    const boxes = faceBounds(fx.body);
    const pts = facePoints(fx.body, solveTolerance(fx.body).chord / 4);
    pts.forEach((list, f) => {
      for (const p of list) assert.ok(distanceToBox(p, boxes, 6 * f) <= 1e-9, `${fx.name} face ${f}: point outside its box`);
    });
  }
});

test('exactbounds: a face trimmed to part of its surface gets a tighter, still exact box', () => {
  // One quadrant-and-a-bit window of a cylinder side.
  const B = makeBodyBuilder('window');
  const srf = extrude(makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], 1), [0, 0, 1], 2);
  const si = B.surface(srf);
  const corners = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
  const edges = corners.map((c, i) => {
    const d = corners[(i + 1) % 4];
    return B.edge(isoPolyline(srf, c, d));
  });
  B.face(si, [corners.map((c, i) => ({ edge: edges[i], pc: pline(c, corners[(i + 1) % 4]) }))], (P) => [P[0], P[1], 0]);
  const body = B.body;
  const box = faceBounds(body);
  const full = bodyBounds(body);
  const vol = (b, o = 0) => (b[o + 3] - b[o]) * (b[o + 4] - b[o + 1]) * (b[o + 5] - b[o + 2]);
  assert.ok(vol(box) < vol(full) * 0.6, `face box ${vol(box)} vs net box ${vol(full)}`);
  for (const p of facePoints(body, 1e-4)[0]) assert.ok(distanceToBox(p, box) <= 1e-9, 'a face point is outside its box');
});

// The 3-D edge along the iso line from (u, v) corner a to b, as a 64-segment
// polyline through surface points: within the face's chord of the surface,
// and inside the control-net hull like the face itself.
function isoPolyline(srf, a, b) {
  const pts = [];
  for (let i = 0; i <= 64; i++) { const t = i / 64; pts.push(surfacePoint(srf, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); }
  const knots = [0, 0];
  for (let i = 1; i < 64; i++) knots.push(i / 64);
  knots.push(1, 1);
  return { degree: 1, knots, ctrlPts: pts.map((p) => [p[0], p[1], p[2], 1]) };
}

test('exactbounds: the view chord is never coarser than the pixel rule anywhere on the face, nor than the floor', () => {
  for (const fx of closedFixtures()) {
    const eye = [9, -7, 5], focalPx = 1200, px = 0.5;
    const floor = solveTolerance(fx.body).chord;
    const c = viewChordTolerances(fx.body, { eye, focalPx }, { px });
    const pts = facePoints(fx.body, floor / 4);
    pts.forEach((list, f) => {
      assert.ok(c[f] <= floor);
      for (const p of list) {
        const d = Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]);
        assert.ok(c[f] <= px * d / focalPx * (1 + 1e-12), `${fx.name} face ${f}: ${c[f]} coarser than ${px * d / focalPx}`);
      }
    });
  }
});

test('exactbounds: a face outside the frustum, or the eye inside its box, keeps the floor; orthographic is uniform', () => {
  const body = closedFixtures()[0].body; // box [0,4]x[0,3]x[0,2]
  const floor = solveTolerance(body).chord;
  // Only x >= 3.5 is inside the frustum, so every face that ends short of it is out of frame.
  const c = viewChordTolerances(body, { eye: [20, 1.5, 1], focalPx: 1e6, frustum: [[1, 0, 0, -3.5]] });
  const boxes = faceBounds(body);
  for (let f = 0; f < 6; f++) {
    if (boxes[6 * f + 3] < 3.5) assert.equal(c[f], floor, `face ${f} is out of frame`);
    else assert.ok(c[f] < floor, `face ${f} is in frame`);
  }
  // An eye on the bottom face is inside that face's (flat) box: no distance
  // to scale by, so the floor.
  const onBottom = viewChordTolerances(body, { eye: [2, 1.5, 0], focalPx: 1000 });
  for (let f = 0; f < 6; f++) {
    if (boxes[6 * f + 5] === 0) assert.equal(onBottom[f], floor, 'the face the eye sits on');
    else assert.ok(onBottom[f] < floor);
  }
  const ortho = viewChordTolerances(body, { worldPerPx: 1e-5 }, { px: 0.5 });
  assert.ok(Array.from(ortho).every((x) => x === 5e-6));
  assert.throws(() => viewChordTolerances(body, { eye: [0, 0, 9] }), /focalPx/);
  assert.equal(stillChordScale(1080, 4320), 0.25);
});
