// Surface flattening (LSCM) — kernel/flatten.mjs
//
// The whole discipline of this file: a flattener is only as trustworthy as
// the number it reports about its own error, so nothing here checks the
// flattener against itself. The developable cases are checked against an
// analytically known unrolled shape derived from the cylinder's/cone's own
// equations (a rectangle; an annular sector with a computed apex), and the
// doubly-curved cases are checked for distortion that is nonzero, correctly
// ordered, and tracks how curved the input is.

import test from 'node:test';
import assert from 'node:assert';
import { makeLine, makeArc, revolve, extrude } from '../kernel/primitives.mjs';
import {
  flattenLSCM, flattenNurbsSurface, flatteningDistortion, weldTriangulation,
  buildMeshTopology, validateFlattenMesh, triangleLocalFrame,
  solveSparseLeastSquares, isDevelopable, nurbsSurfaceArea, dropDegenerateFaces,
  principalStrains, grainStrains,
} from '../kernel/flatten.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';

const DEG = Math.PI / 180;

// Fixtures
// Deliberately not trivial and not symmetric where symmetry would hide a
// bug: every patch below is a partial revolve (so it is a real open
// strip, not a closed tube whose seam would mask an orientation error), at
// an odd sweep angle, with a non-square tessellation grid.

const CYL_R = 40, CYL_H = 55, CYL_SWEEP = 200 * DEG;
function cylinderPatch() {
  // A vertical line revolved 200 degrees: a developable surface
  // (zero Gaussian curvature everywhere). Its tessellation is a prism
  // strip — each quad's four points are coplanar, because the two vertical
  // edges are parallel — so the polyhedron is exactly developable too, not
  // merely approximately so.
  return revolve(makeLine([CYL_R, 0, 0], [CYL_R, 0, CYL_H]), [0, 0, 0], [0, 0, 1], 0, CYL_SWEEP);
}

const CONE_R1 = 40, CONE_R2 = 16, CONE_H = 50, CONE_SWEEP = 170 * DEG;
function conePatch() {
  // A slanted line revolved 170 degrees: a cone frustum, also developable.
  // Its tessellation is exactly developable for the same reason — every
  // quad lies in the plane through the cone's apex and its two rim points.
  return revolve(makeLine([CONE_R1, 0, 0], [CONE_R2, 0, CONE_H]), [0, 0, 0], [0, 0, 1], 0, CONE_SWEEP);
}

const SPHERE_R = 60;
function spherePatch(phi0Deg, phi1Deg, sweepDeg) {
  // A meridian arc revolved: a real sphere patch, nonzero Gaussian
  // curvature everywhere (K = 1/R^2). Poles are deliberately avoided so
  // the tessellation has no degenerate triangles of its own.
  const prof = makeArc([0, 0, 0], [1, 0, 0], [0, 0, 1], SPHERE_R, phi0Deg * DEG, (phi1Deg - phi0Deg) * DEG, 2);
  return revolve(prof, [0, 0, 0], [0, 0, 1], 0, sweepDeg * DEG);
}

// Sort a ring of vertices by their true (unwrapped) revolve angle.
function ringAt(result, z) {
  const ang = (p) => { let a = Math.atan2(p[1], p[0]); if (a < -1e-9) a += 2 * Math.PI; return a; };
  return result.positions
    .map((p, i) => ({ i, p }))
    .filter((o) => Math.abs(o.p[2] - z) < 1e-9)
    .sort((a, b) => ang(a.p) - ang(b.p));
}
function uvDist(result, a, b) {
  return Math.hypot(result.uv[a][0] - result.uv[b][0], result.uv[a][1] - result.uv[b][1]);
}

// Developable exactness anchor: cylinder

test('Developable exactness anchor — a cylinder patch flattens with distortion at numerical-noise level', () => {
  const r = flattenNurbsSurface(cylinderPatch(), { uRes: 10, vRes: 14 });
  const d = r.distortion;

  // The input's own discrete Gaussian curvature is zero, so by Theorema
  // Egregium an exact unrolling exists — this is what makes a tight
  // assertion legitimate here and illegitimate on a curved patch.
  assert.ok(d.intrinsic.maxAbsInteriorAngleDefect < 1e-12,
    `cylinder should be developable; max interior angle defect was ${d.intrinsic.maxAbsInteriorAngleDefect}`);
  assert.strictEqual(r.developable, true);

  // Every 3D edge length must survive the flattening. Tolerance stated
  // explicitly: 1e-8 relative and 1e-6 mm absolute, on a patch whose edges
  // run 5-20mm. Measured at ~2e-11 relative, so this has three orders of
  // headroom and is still tight enough to fail on any real defect.
  assert.ok(d.edge.maxRelErr < 1e-8, `edge maxRelErr ${d.edge.maxRelErr}`);
  assert.ok(d.edge.maxAbsErr < 1e-6, `edge maxAbsErr ${d.edge.maxAbsErr} mm`);
  assert.ok(d.angle.maxDeg < 1e-6, `angle maxDeg ${d.angle.maxDeg}`);
  assert.ok(Math.abs(d.area.totalRatio - 1) < 1e-9, `area ratio ${d.area.totalRatio}`);
  assert.strictEqual(d.flippedTriangles, 0);
});

test('Developable ground truth — the flattened cylinder patch is the analytically predicted rectangle', () => {
  const r = flattenNurbsSurface(cylinderPatch(), { uRes: 10, vRes: 14 });
  const bottom = ringAt(r, 0), top = ringAt(r, CYL_H);
  assert.ok(bottom.length >= 8 && bottom.length === top.length, 'fixture should give two matching rings');

  // Confirm the fixture is a cylinder before using cylinder maths
  // on it (never trust a fixture's label).
  for (const p of r.positions) {
    assert.ok(Math.abs(Math.hypot(p[0], p[1]) - CYL_R) < 1e-9, 'every vertex must lie on the cylinder');
  }

  // Ground truth, from the cylinder's own equation, not from the flattener:
  // unrolling a prism strip lays its polygonal cross-section out straight,
  // so the unrolled width is the sum of the cross-section's chords,
  // 2R*sin(dTheta/2) per step; the unrolled height is exactly the cylinder's
  // own height.
  const ang = (p) => { let a = Math.atan2(p[1], p[0]); if (a < -1e-9) a += 2 * Math.PI; return a; };
  let analyticWidth = 0;
  for (let i = 1; i < bottom.length; i++) {
    analyticWidth += 2 * CYL_R * Math.sin((ang(bottom[i].p) - ang(bottom[i - 1].p)) / 2);
  }
  const measuredWidth = uvDist(r, bottom[0].i, bottom[bottom.length - 1].i);
  assert.ok(Math.abs(measuredWidth - analyticWidth) < 1e-7,
    `unrolled width: analytic ${analyticWidth}, measured ${measuredWidth}`);

  assert.ok(Math.abs(uvDist(r, bottom[0].i, top[0].i) - CYL_H) < 1e-7, 'unrolled height at one end');
  assert.ok(Math.abs(uvDist(r, bottom[bottom.length - 1].i, top[top.length - 1].i) - CYL_H) < 1e-7,
    'unrolled height at the other end');

  // ...and it is a rectangle, not merely the right size: the
  // corner between the unrolled cross-section and the unrolled ruling is a
  // right angle.
  const o = r.uv[bottom[0].i];
  const v1 = [r.uv[bottom[bottom.length - 1].i][0] - o[0], r.uv[bottom[bottom.length - 1].i][1] - o[1]];
  const v2 = [r.uv[top[0].i][0] - o[0], r.uv[top[0].i][1] - o[1]];
  const cosA = (v1[0] * v2[0] + v1[1] * v2[1]) / (Math.hypot(...v1) * Math.hypot(...v2));
  assert.ok(Math.abs(Math.acos(cosA) / DEG - 90) < 1e-6, `corner angle ${Math.acos(cosA) / DEG} deg`);
});

// Developable exactness anchor: cone

test('Developable ground truth — a cone frustum flattens to the analytically predicted annular sector', () => {
  const r = flattenNurbsSurface(conePatch(), { uRes: 8, vRes: 12 });
  assert.strictEqual(r.developable, true);
  assert.ok(r.distortion.edge.maxRelErr < 1e-8, `cone edge maxRelErr ${r.distortion.edge.maxRelErr}`);
  assert.strictEqual(r.distortion.flippedTriangles, 0);

  // Ground truth from the cone's own geometry: the apex sits where the
  // radius reaches zero, and unrolling preserves the straight-line ruling
  // from apex to rim, so in the flattened plane every rim point must lie
  // at exactly that analytic slant distance from one common apex.
  const zApex = CONE_H * CONE_R1 / (CONE_R1 - CONE_R2);
  const slant1 = Math.hypot(CONE_R1, zApex);
  const slant2 = Math.hypot(CONE_R2, zApex - CONE_H);

  const bot = ringAt(r, 0), top = ringAt(r, CONE_H);
  assert.ok(bot.length >= 8 && bot.length === top.length, 'fixture should give two matching rings');

  // Extend each ruling to where the apex must be, and check they all agree.
  const apexes = bot.map((o, k) => {
    const b = r.uv[o.i], t = r.uv[top[k].i];
    const dx = t[0] - b[0], dy = t[1] - b[1];
    const L = Math.hypot(dx, dy);
    return [b[0] + dx / L * slant1, b[1] + dy / L * slant1];
  });
  let spread = 0;
  for (let i = 1; i < apexes.length; i++) {
    spread = Math.max(spread, Math.hypot(apexes[i][0] - apexes[0][0], apexes[i][1] - apexes[0][1]));
  }
  assert.ok(spread < 1e-6, `unrolled rulings must converge to one apex; spread ${spread} mm`);

  const A = apexes[0];
  for (const o of bot) {
    const d = Math.hypot(r.uv[o.i][0] - A[0], r.uv[o.i][1] - A[1]);
    assert.ok(Math.abs(d - slant1) < 1e-6, `outer rim radius ${d}, analytic ${slant1}`);
  }
  for (const o of top) {
    const d = Math.hypot(r.uv[o.i][0] - A[0], r.uv[o.i][1] - A[1]);
    assert.ok(Math.abs(d - slant2) < 1e-6, `inner rim radius ${d}, analytic ${slant2}`);
  }
});

test('a flat plane is exact (smoke test, not a fixture)', () => {
  const plane = extrude(makeLine([0, 0, 0], [37, 0, 0]), [0, 1, 0], 23);
  const r = flattenNurbsSurface(plane, { uRes: 5, vRes: 7 });
  assert.strictEqual(r.developable, true);
  assert.ok(r.distortion.edge.maxAbsErr < 1e-9, `plane edge maxAbsErr ${r.distortion.edge.maxAbsErr}`);
  assert.ok(r.distortion.angle.maxDeg < 1e-8, `plane angle maxDeg ${r.distortion.angle.maxDeg}`);
});

// Doubly curved: distortion must be real, and must track reality

test('Theorema Egregium — a doubly-curved sphere patch reports nonzero distortion, and says why', () => {
  const r = flattenNurbsSurface(spherePatch(10, 80, 140), { uRes: 10, vRes: 10 });
  const d = r.distortion;

  assert.strictEqual(r.developable, false);
  assert.ok(d.intrinsic.maxAbsInteriorAngleDefect > 1e-3,
    `a sphere patch must have real Gaussian curvature; defect ${d.intrinsic.maxAbsInteriorAngleDefect}`);
  assert.match(r.note, /Theorema Egregium/);

  // A distortion metric that is always tiny is decorative. On this patch
  // the flattening costs real material: assert real magnitudes,
  // not just "greater than zero".
  assert.ok(d.area.maxRelErr > 0.05, `area maxRelErr ${d.area.maxRelErr} should be a real, visible cost`);
  assert.ok(d.edge.maxRelErr > 0.02, `edge maxRelErr ${d.edge.maxRelErr}`);
  assert.ok(d.angle.maxDeg > 0.5, `angle maxDeg ${d.angle.maxDeg}`);
  assert.ok(d.edge.maxAbsErr > 0.1, `edge maxAbsErr ${d.edge.maxAbsErr} mm — a real, cuttable error`);
});

test('the reported distortion tracks reality — a larger patch of the same sphere distorts more, on every metric', () => {
  const small = flattenNurbsSurface(spherePatch(35, 50, 40), { uRes: 10, vRes: 10 });
  const large = flattenNurbsSurface(spherePatch(10, 80, 140), { uRes: 10, vRes: 10 });

  const s = small.distortion, l = large.distortion;
  assert.ok(l.intrinsic.maxAbsInteriorAngleDefect > 2 * s.intrinsic.maxAbsInteriorAngleDefect,
    `curvature: ${s.intrinsic.maxAbsInteriorAngleDefect} -> ${l.intrinsic.maxAbsInteriorAngleDefect}`);
  assert.ok(l.angle.rmsDeg > 2 * s.angle.rmsDeg, `angle rmsDeg: ${s.angle.rmsDeg} -> ${l.angle.rmsDeg}`);
  assert.ok(l.area.rmsRelErr > 2 * s.area.rmsRelErr, `area rmsRelErr: ${s.area.rmsRelErr} -> ${l.area.rmsRelErr}`);
  assert.ok(l.edge.rmsRelErr > 2 * s.edge.rmsRelErr, `edge rmsRelErr: ${s.edge.rmsRelErr} -> ${l.edge.rmsRelErr}`);

  // ...and the small patch, while curved, is not reported as
  // developable either. No silent rounding of a real cost down to zero.
  assert.strictEqual(small.developable, false);
  assert.ok(s.area.rmsRelErr > 1e-4, `small patch area rmsRelErr ${s.area.rmsRelErr}`);
});

test('Conformality — LSCM preserves angles better than it preserves areas or lengths', () => {
  // This is the property that proves the implementation is LSCM and not
  // something else: it minimizes the conformal (angle) energy, so on a
  // curved patch the angle error must come out materially
  // smaller than the area and length errors it never optimized.
  for (const patch of [spherePatch(35, 50, 40), spherePatch(10, 80, 140)]) {
    const d = flattenNurbsSurface(patch, { uRes: 10, vRes: 10 }).distortion;
    assert.ok(d.angle.rmsRel < 0.5 * d.area.rmsRelErr,
      `angle rmsRel ${d.angle.rmsRel} should be well under area rmsRelErr ${d.area.rmsRelErr}`);
    assert.ok(d.angle.rmsRel < 0.7 * d.edge.rmsRelErr,
      `angle rmsRel ${d.angle.rmsRel} should be under edge rmsRelErr ${d.edge.rmsRelErr}`);
    assert.ok(d.angle.rmsRel > 0, 'angle distortion is still real, not zero');
  }
});

test('every returned coordinate and every reported number is finite', () => {
  for (const r of [
    flattenNurbsSurface(cylinderPatch(), { uRes: 10, vRes: 14 }),
    flattenNurbsSurface(conePatch(), { uRes: 8, vRes: 12 }),
    flattenNurbsSurface(spherePatch(10, 80, 140), { uRes: 10, vRes: 10 }),
  ]) {
    for (const [u, v] of r.uv) {
      assert.ok(Number.isFinite(u) && Number.isFinite(v), 'uv must be finite');
    }
    const walk = (o, path) => {
      for (const [k, v] of Object.entries(o)) {
        if (typeof v === 'number') assert.ok(Number.isFinite(v), `${path}.${k} = ${v}`);
        else if (v && typeof v === 'object' && !Array.isArray(v)) walk(v, `${path}.${k}`);
      }
    };
    walk(r.distortion, 'distortion');
    assert.ok(Number.isFinite(r.scaleApplied) && r.scaleApplied > 0);
    assert.ok(Number.isFinite(r.solver.residual));
  }
});

// Refusals

test('refuses a degenerate triangle by name (zero area)', () => {
  assert.throws(
    () => flattenLSCM({ positions: [[0, 0, 0], [1, 0, 0], [2, 0, 0]], faces: [[0, 1, 2]] }),
    /DEGENERATE TRIANGLE \(zero area/,
  );
});

test('refuses a degenerate triangle by name (a repeated vertex)', () => {
  assert.throws(
    () => flattenLSCM({ positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [[0, 1, 1]] }),
    /DEGENERATE TRIANGLE \(it uses the same vertex twice/,
  );
});

test('refuses a non-manifold mesh by name', () => {
  assert.throws(
    () => flattenLSCM({
      positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
      faces: [[0, 1, 2], [0, 1, 3], [0, 1, 4]],
    }),
    /NON-MANIFOLD/,
  );
});

test('refuses a disconnected mesh by name', () => {
  assert.throws(
    () => flattenLSCM({
      positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 0, 0], [11, 0, 0], [10, 1, 0]],
      faces: [[0, 1, 2], [3, 4, 5]],
    }),
    /DISCONNECTED/,
  );
});

test('refuses a mesh that is not a topological disk — a full revolve welded shut at its seam is an annulus', () => {
  const tube = revolve(makeLine([40, 0, 0], [40, 0, 55]), [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  assert.throws(() => flattenNurbsSurface(tube, { uRes: 6, vRes: 16 }), /TOPOLOGICAL DISK/);
});

test('refuses a closed mesh (no boundary at all) by name', () => {
  // A tetrahedron: manifold, connected, but with nowhere for the surface
  // to open out into the plane.
  const positions = [[0, 0, 0], [10, 0, 0], [0, 11, 0], [0, 0, 12]];
  const faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
  assert.throws(() => flattenLSCM({ positions, faces }), /CLOSED/);
});

test('refuses too few faces / vertices to constrain the solve, by name', () => {
  assert.throws(() => flattenLSCM({ positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [] }),
    /no triangles at all/);
  assert.throws(() => flattenLSCM({ positions: [[0, 0, 0], [1, 0, 0]], faces: [[0, 1, 0]] }),
    /at least 3/);
});

test('a single triangle is legal and flattens exactly (the smallest well-posed case)', () => {
  const r = flattenLSCM({ positions: [[0, 0, 0], [10, 0, 0], [0, 7, 0]], faces: [[0, 1, 2]] });
  assert.ok(r.distortion.edge.maxAbsErr < 1e-12, `edge maxAbsErr ${r.distortion.edge.maxAbsErr}`);
  assert.strictEqual(r.distortion.flippedTriangles, 0);
});

// Supporting machinery

test('weldTriangulation turns a non-indexed tessellation into a shared-vertex mesh', () => {
  const tris = tessellateTrimmedSurface(cylinderPatch(), null, 10, 14);
  const mesh = weldTriangulation(tris);
  assert.strictEqual(mesh.faces.length, tris.length);
  // 280 triangles carry 840 raw corners; a welded 11x15 grid has 165.
  assert.strictEqual(mesh.positions.length, 11 * 15);
  const topo = buildMeshTopology(mesh.positions, mesh.faces);
  assert.strictEqual(topo.componentCount, 1);
  assert.strictEqual(topo.nonManifoldEdges.length, 0);
  assert.ok(topo.boundaryEdges.length > 0, 'an open patch must have a boundary');
  // Euler characteristic of a disk.
  assert.strictEqual(topo.usedVertices.size - topo.edges.length + topo.faceCount, 1);
});

test('triangleLocalFrame lays one triangle out isometrically', () => {
  const p1 = [3, -2, 7], p2 = [3 + 5, -2, 7], p3 = [3, -2 + 4, 7 + 3];
  const fr = triangleLocalFrame(p1, p2, p3);
  const d = (ax, ay, bx, by) => Math.hypot(bx - ax, by - ay);
  assert.ok(Math.abs(d(fr.x1, fr.y1, fr.x2, fr.y2) - 5) < 1e-12);
  assert.ok(Math.abs(d(fr.x1, fr.y1, fr.x3, fr.y3) - 5) < 1e-12); // |p3-p1| = hypot(4,3)
  assert.ok(fr.twoArea > 0 && Number.isFinite(fr.twoArea));
});

test('solveSparseLeastSquares solves a small overdetermined system to its known least-squares answer', () => {
  // A = [[1,0],[0,1],[1,1]], b = [1,2,4]  ->  x = [4/3, 7/3] (hand-derived
  // from the normal equations [[2,1],[1,2]] x = [5,6]).
  const triplets = [
    { row: 0, col: 0, val: 1 },
    { row: 1, col: 1, val: 1 },
    { row: 2, col: 0, val: 1 }, { row: 2, col: 1, val: 1 },
  ];
  const r = solveSparseLeastSquares(triplets, [1, 2, 4], 2);
  assert.ok(r.converged);
  assert.ok(Math.abs(r.x[0] - 4 / 3) < 1e-9, `x0 ${r.x[0]}`);
  assert.ok(Math.abs(r.x[1] - 7 / 3) < 1e-9, `x1 ${r.x[1]}`);
});

test('the direct factorization and CG alone land on the same layout of a doubly curved patch', () => {
  const srf = spherePatch(10, 80, 140);
  const direct = flattenNurbsSurface(srf, { uRes: 24, vRes: 24 });
  const cg = flattenNurbsSurface(srf, { uRes: 24, vRes: 24, direct: false });
  assert.ok(direct.solver.converged && cg.solver.converged);
  assert.strictEqual(direct.solver.iterations, 0, 'the factorization alone meets the tolerance');
  assert.ok(cg.solver.iterations > 0);
  let worst = 0;
  for (let i = 0; i < direct.uv.length; i++) worst = Math.max(worst, Math.hypot(direct.uv[i][0] - cg.uv[i][0], direct.uv[i][1] - cg.uv[i][1]));
  assert.ok(worst < 1e-6, `largest uv difference ${worst}`);
});

test('a band too wide for the envelope budget falls back to CG and still converges', () => {
  const r = flattenNurbsSurface(spherePatch(10, 80, 140), { uRes: 16, vRes: 16, maxEnvelope: 10 });
  assert.ok(r.solver.converged);
  assert.ok(r.solver.iterations > 0 && r.solver.direct === false);
});

test('isDevelopable separates a cylinder from a sphere patch before any solve is paid for', () => {
  const cyl = weldTriangulation(tessellateTrimmedSurface(cylinderPatch(), null, 8, 12));
  const sph = weldTriangulation(tessellateTrimmedSurface(spherePatch(10, 80, 140), null, 8, 12));
  const a = isDevelopable(cyl.positions, cyl.faces);
  const b = isDevelopable(sph.positions, sph.faces);
  assert.strictEqual(a.developable, true);
  assert.strictEqual(b.developable, false);
  assert.ok(b.maxAbsInteriorAngleDefect > 1e-3);
});

test('nurbsSurfaceArea matches the cylinder patch\'s analytic area, and the tessellation\'s own loss is reported', () => {
  const cyl = cylinderPatch();
  const analytic = CYL_R * CYL_SWEEP * CYL_H;
  const measured = nurbsSurfaceArea(cyl);
  assert.ok(Math.abs(measured - analytic) / analytic < 1e-9,
    `analytic ${analytic}, integrated ${measured}`);

  const r = flattenNurbsSurface(cyl, { uRes: 10, vRes: 14 });
  const t = r.tessellation;
  assert.ok(Number.isFinite(t.trueSurfaceArea) && Number.isFinite(t.areaLostToTessellation));
  // A chord always undercuts its arc, so a triangulated curved patch is
  // always smaller than the true surface — and that loss happens before
  // the flattening does anything at all. Reporting it separately is the
  // point: this patch loses ~0.27% to tessellation alone.
  assert.ok(t.tessellatedArea < t.trueSurfaceArea, 'tessellation must undercut the true surface');
  assert.ok(t.areaLostToTessellation > 0 && t.areaRatioVsTrue < 1 && t.areaRatioVsTrue > 0.99);
});

test('flatteningDistortion is a real measurement, not a report from the solver — a deliberately wrong layout scores badly', () => {
  const r = flattenNurbsSurface(cylinderPatch(), { uRes: 8, vRes: 10 });
  const good = flatteningDistortion(r.positions, r.faces, r.uv);
  // Squash the layout in one direction: the map is still a valid function,
  // but not conformal or isometric. The metrics must notice.
  const squashed = r.uv.map(([u, v]) => [u, v * 0.5]);
  const bad = flatteningDistortion(r.positions, r.faces, squashed);
  assert.ok(good.angle.maxDeg < 1e-6 && bad.angle.maxDeg > 10,
    `good ${good.angle.maxDeg} deg vs squashed ${bad.angle.maxDeg} deg`);
  assert.ok(bad.area.totalRatio < 0.6, `squashed area ratio ${bad.area.totalRatio}`);
  // Mirroring the layout must be caught as a flip, not silently accepted.
  const mirrored = r.uv.map(([u, v]) => [-u, v]);
  const flip = flatteningDistortion(r.positions, r.faces, mirrored);
  assert.strictEqual(flip.flippedTriangles, r.faces.length);
});

test('validateFlattenMesh is reusable on its own and returns the topology it checked', () => {
  const mesh = weldTriangulation(tessellateTrimmedSurface(conePatch(), null, 6, 9));
  const topo = validateFlattenMesh(mesh.positions, mesh.faces);
  assert.strictEqual(topo.componentCount, 1);
  assert.strictEqual(topo.faceCount, mesh.faces.length);
  assert.ok(topo.boundaryVertices.size > 0);
});

// Poles and cone apexes
// A revolve whose profile touches the axis (a cone with its apex, a
// sphere, an ellipsoid) has a pole: the whole pole row of the parameter
// grid collapses to one point. `tessellateTrimmedSurface` emits two
// triangles per grid cell unconditionally, so after welding, the pole
// cell's second triangle has a repeated vertex — a face the NURBS entry
// point manufactures itself and `validateFlattenMesh` refuses. Left in, it
// would make every pole-bearing surface unflattenable, including a
// partial cone sector that is exactly developable.
//
// A repeated-vertex face carries zero area and zero topology (the "quad"
// at a pole is a triangle), so dropping it is lossless, not a
// tolerance. It is done only in the NURBS entry points, where the weld
// creates these faces — `validateFlattenMesh` keeps
// refusing a degenerate face in a mesh a caller supplied, which is a
// different situation and a real thing to catch.
test('dropDegenerateFaces removes exactly the repeated-vertex faces welding created, and nothing else', () => {
  const cone = revolve(makeLine([30, 0, 0], [0, 0, 50]), [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  const raw = weldTriangulation(tessellateTrimmedSurface(cone, null, 8, 12));
  const bad = raw.faces.filter(([a, b, c]) => a === b || b === c || c === a);
  assert.ok(bad.length > 0, 'the pole must actually produce repeated-vertex faces, or this test proves nothing');
  const cleaned = dropDegenerateFaces(raw);
  assert.strictEqual(cleaned.faces.length, raw.faces.length - bad.length);
  assert.strictEqual(cleaned.droppedFaces, bad.length);
  assert.ok(cleaned.faces.every(([a, b, c]) => a !== b && b !== c && c !== a));
  assert.strictEqual(cleaned.positions, raw.positions, 'positions are untouched — not one coordinate moves');
  // Zero area dropped: the summed triangle area is bit-for-bit unchanged.
  const area = (fs) => fs.reduce((s, [a, b, c]) => {
    const p = raw.positions, ux = p[b][0] - p[a][0], uy = p[b][1] - p[a][1], uz = p[b][2] - p[a][2];
    const vx = p[c][0] - p[a][0], vy = p[c][1] - p[a][1], vz = p[c][2] - p[a][2];
    return s + 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }, 0);
  assert.strictEqual(area(cleaned.faces), area(raw.faces));
});

test('a cone sector (a pole plus a partial sweep) flattens exactly — the pole does not block it', () => {
  // 90-degree sweep, so the apex sits on the domain corner and is a
  // boundary vertex: all of the cone's Gaussian curvature is concentrated
  // at that one point, and putting it on the boundary is precisely what
  // makes the sector isometric to the plane.
  const R = 30, H = 50, sweep = Math.PI / 2;
  const sector = revolve(makeLine([R, 0, 0], [0, 0, H]), [0, 0, 0], [0, 0, 1], 0, sweep);
  const r = flattenNurbsSurface(sector, { uRes: 10, vRes: 24 });
  assert.strictEqual(r.developable, true, `expected developable, defect ${r.distortion.intrinsic.maxAbsInteriorAngleDefect}`);
  assert.ok(r.distortion.area.maxRelErr < 1e-6, `area err ${r.distortion.area.maxRelErr}`);
  assert.ok(r.distortion.edge.maxRelErr < 1e-6, `edge err ${r.distortion.edge.maxRelErr}`);
  // The unrolled sector's own radial edge is the cone's slant length — an
  // exact analytic number this construction never had a chance to fit to.
  const slant = Math.hypot(R, H);
  let maxR = 0;
  for (const [u, v] of r.uv) maxR = Math.max(maxR, Math.hypot(u, v));
  // uv is translated to a (0,0)-based bbox, so measure the layout's own
  // longest edge instead: the apex-to-rim ruling, present as a real mesh edge.
  const poleIdx = r.positions.findIndex((p) => Math.hypot(p[0], p[1]) < 1e-9);
  assert.ok(poleIdx >= 0, 'the welded pole vertex must exist');
  let maxSpan = 0;
  for (let i = 0; i < r.uv.length; i++) {
    maxSpan = Math.max(maxSpan, Math.hypot(r.uv[i][0] - r.uv[poleIdx][0], r.uv[i][1] - r.uv[poleIdx][1]));
  }
  assert.ok(Math.abs(maxSpan - slant) < 1e-6 * slant,
    `unrolled apex-to-rim distance ${maxSpan} should be the exact slant length ${slant}`);
});

test('a full cone with its apex is reported as not developable — the apex is a real concentrated-curvature point', () => {
  // Mathematically load-bearing, and the opposite of a bug: a cone's whole
  // Gaussian curvature lives at its apex (total 2*pi - 2*pi*R/slant). With
  // the apex interior (a full 360-degree sweep is a topological disk whose
  // only boundary is the rim), no isometric flattening exists — unrolling a
  // cone requires a cut out to the boundary first. So the correct
  // answer here is "doubly curved", with the real number, not "exact".
  const R = 30, H = 50;
  const cone = revolve(makeLine([R, 0, 0], [0, 0, H]), [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  const expected = 2 * Math.PI * (1 - R / Math.hypot(R, H)); // the exact cone-point curvature
  const r = flattenNurbsSurface(cone, { uRes: 10, vRes: 64 });
  assert.strictEqual(r.developable, false);
  const defect = r.distortion.intrinsic.maxAbsInteriorAngleDefect;
  assert.ok(Math.abs(defect - expected) < 2e-3,
    `apex angle defect ${defect} should be the analytic cone-point curvature ${expected}`);
  // And it is a real discretization limit, not a fudged tolerance: the
  // measured defect converges onto the analytic value as the sweep is
  // sampled more finely.
  const coarse = flattenNurbsSurface(cone, { uRes: 10, vRes: 16 }).distortion.intrinsic.maxAbsInteriorAngleDefect;
  const fine = flattenNurbsSurface(cone, { uRes: 10, vRes: 128 }).distortion.intrinsic.maxAbsInteriorAngleDefect;
  assert.ok(Math.abs(fine - expected) < Math.abs(defect - expected)
         && Math.abs(defect - expected) < Math.abs(coarse - expected),
    `defect must converge: coarse ${coarse}, mid ${defect}, fine ${fine}, analytic ${expected}`);
  // Flattening it anyway costs more than half the area at the apex.
  assert.ok(r.distortion.area.maxRelErr > 0.5, `apex area error ${r.distortion.area.maxRelErr}`);
});

test('flatteningDistortion measures a mesh with more triangles than a call can take as arguments', () => {
  // 320 x 320 quads = 204,800 triangles, flat, laid out as itself.
  const n = 320, positions = [], uv = [], faces = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) { positions.push([i, j, 0]); uv.push([i, j]); }
  const at = (i, j) => j * (n + 1) + i;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    faces.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)], [at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
  }
  const d = flatteningDistortion(positions, faces, uv);
  assert.ok(Math.abs(d.area.minRatio - 1) < 1e-12 && Math.abs(d.area.maxRatio - 1) < 1e-12,
    `a mesh laid out as itself has area ratio 1 everywhere (min ${d.area.minRatio}, max ${d.area.maxRatio})`);
});

// Length strain: principalStrains / grainStrains

// A planar patch with jittered interior vertices, so its triangles differ in
// shape and orientation (a regular grid would hide a frame-ordering error).
function jitteredPlane(n = 9, size = 30) {
  const positions = [], faces = [];
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; };
  const h = size / n;
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const inner = i > 0 && j > 0 && i < n && j < n;
    positions.push([i * h + (inner ? 0.6 * h * rnd() : 0), j * h + (inner ? 0.6 * h * rnd() : 0), 0]);
  }
  const at = (i, j) => j * (n + 1) + i;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    faces.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)], [at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
  }
  return { positions, faces };
}

// A sphere cap of polar angle `cap` from a pole fan and rings.
function sphereCapFan(nr, na, cap) {
  const positions = [[0, 0, 1]], faces = [];
  for (let r = 1; r <= nr; r++) {
    const t = cap * r / nr;
    for (let a = 0; a < na; a++) { const p = 2 * Math.PI * a / na; positions.push([Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)]); }
  }
  const id = (r, a) => 1 + (r - 1) * na + ((a + na) % na);
  for (let a = 0; a < na; a++) faces.push([0, id(1, a), id(1, a + 1)]);
  for (let r = 1; r < nr; r++) for (let a = 0; a < na; a++) {
    faces.push([id(r, a), id(r + 1, a), id(r + 1, a + 1)], [id(r, a), id(r + 1, a + 1), id(r, a + 1)]);
  }
  return { positions, faces };
}

// A sphere cap as a (polar angle, azimuth) grid starting at a small ring, with
// the azimuth stopping just short of closing, so it is a disk; `grid` holds each
// vertex's (theta, phi) for the parallel thread direction.
function sphereCapGrid(cap, nr = 24, na = 64) {
  const positions = [], faces = [], grid = [];
  const t0 = cap * 0.04;
  for (let r = 0; r <= nr; r++) {
    const t = t0 + (cap - t0) * r / nr;
    for (let a = 0; a <= na; a++) {
      const p = 2 * Math.PI * a / na * 0.999;
      positions.push([Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)]);
      grid.push([t, p]);
    }
  }
  const id = (r, a) => r * (na + 1) + a;
  for (let r = 0; r < nr; r++) for (let a = 0; a < na; a++) {
    faces.push([id(r, a), id(r + 1, a), id(r + 1, a + 1)], [id(r, a), id(r + 1, a + 1), id(r, a + 1)]);
  }
  return { positions, faces, grid };
}

function halfCylinderMesh(nu = 48, nv = 24) {
  const positions = [], faces = [];
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) { const p = Math.PI * i / nu; positions.push([Math.cos(p), Math.sin(p), 2 * j / nv]); }
  const id = (i, j) => j * (nu + 1) + i;
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
    faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
  }
  return { positions, faces };
}

const everyNear = (arr, v, tol) => { let worst = 0; for (const x of arr) worst = Math.max(worst, Math.abs(x - v)); return { ok: worst <= tol, worst }; };

test('principalStrains — a plane laid out as itself has s1 = s2 = 1 on every triangle', () => {
  const m = jitteredPlane();
  const uv = m.positions.map((p) => [p[0], p[1]]);
  const r = principalStrains(m.positions, m.faces, uv);
  const a = everyNear(r.s1, 1, 1e-12), b = everyNear(r.s2, 1, 1e-12);
  assert.ok(a.ok && b.ok, `identity: worst |s1-1| ${a.worst}, |s2-1| ${b.worst}`);
  assert.strictEqual(r.flippedCount, 0);
  assert.ok(r.summary.max <= 1e-12 && r.summary.percentAreaOver === 0, `summary ${JSON.stringify(r.summary)}`);
});

test('principalStrains — a uniform 1.2 stretch along x reads s1 = 1.2, s2 = 1 everywhere', () => {
  const m = jitteredPlane();
  const uv = m.positions.map((p) => [1.2 * p[0], p[1]]);
  const r = principalStrains(m.positions, m.faces, uv);
  const a = everyNear(r.s1, 1.2, 1e-12), b = everyNear(r.s2, 1, 1e-12);
  assert.ok(a.ok && b.ok, `stretch: worst |s1-1.2| ${a.worst}, |s2-1| ${b.worst}`);
  assert.ok(Math.abs(r.summary.maxStretch - 0.2) < 1e-12 && Math.abs(r.summary.maxCompression) < 1e-12);
  assert.ok(Math.abs(r.summary.mean - 0.2) < 1e-12 && r.summary.percentAreaOver === 100, `summary ${JSON.stringify(r.summary)}`);
});

test('principalStrains — a rotated layout of a tilted plane has no strain; a mirrored one has the same s with every triangle counted flipped', () => {
  const m = jitteredPlane();
  // The 3D patch tilted out of z = 0 (50 deg about x, then 20 deg about z).
  const ca = Math.cos(50 * DEG), sa = Math.sin(50 * DEG), cb = Math.cos(20 * DEG), sb = Math.sin(20 * DEG);
  const P = m.positions.map(([x, y]) => { const y1 = y * ca, z1 = y * sa; return [x * cb - y1 * sb, x * sb + y1 * cb, z1]; });
  const ct = Math.cos(37 * DEG), st = Math.sin(37 * DEG);
  const uv = m.positions.map(([x, y]) => [x * ct - y * st + 5, x * st + y * ct - 3]);
  const r = principalStrains(P, m.faces, uv);
  const a = everyNear(r.s1, 1, 1e-12), b = everyNear(r.s2, 1, 1e-12);
  assert.ok(a.ok && b.ok, `rotation: worst |s1-1| ${a.worst}, |s2-1| ${b.worst}`);
  assert.strictEqual(r.flippedCount, 0);
  const mirrored = principalStrains(m.positions, m.faces, m.positions.map(([x, y]) => [-1.2 * x, y]));
  const c = everyNear(mirrored.s1, 1.2, 1e-12), d = everyNear(mirrored.s2, 1, 1e-12);
  assert.ok(c.ok && d.ok, `mirror: worst |s1-1.2| ${c.worst}, |s2-1| ${d.worst}`);
  assert.strictEqual(mirrored.flippedCount, m.faces.length);
});

test('principalStrains — a triangle with no 3D area is not measured and does not enter the summary', () => {
  const m = jitteredPlane(3);
  const positions = m.positions.concat([[0, 0, 5], [1, 0, 5], [2, 0, 5]]);
  const k = positions.length;
  const faces = m.faces.concat([[k - 3, k - 2, k - 1]]);
  const uv = positions.map((p) => [1.2 * p[0], p[1]]);
  uv[k - 1] = [9, 9];
  const r = principalStrains(positions, faces, uv);
  const last = faces.length - 1;
  assert.ok(Number.isNaN(r.s1[last]) && Number.isNaN(r.s2[last]) && r.area[last] === 0);
  assert.ok(Math.abs(r.summary.maxStretch - 0.2) < 1e-12 && r.summary.percentAreaOver === 100, `summary ${JSON.stringify(r.summary)}`);
});

test('principalStrains — LSCM fixtures: hemisphere 56.2% stretch / 30.7% compression, 30 deg cap 4.11%, half-cylinder none', () => {
  const hemi = sphereCapFan(24, 64, Math.PI / 2);
  const h = principalStrains(hemi.positions, hemi.faces, flattenLSCM(hemi).uv).summary;
  assert.ok(Math.abs(100 * h.maxStretch - 56.2) <= 1, `hemisphere max stretch ${100 * h.maxStretch}%`);
  assert.ok(Math.abs(100 * h.maxCompression - 30.7) <= 1, `hemisphere max compression ${100 * h.maxCompression}%`);
  const cap = sphereCapFan(16, 64, Math.PI / 6);
  const c = principalStrains(cap.positions, cap.faces, flattenLSCM(cap).uv).summary;
  assert.ok(Math.abs(100 * c.maxStretch - 4.11) <= 0.2, `30 deg cap max stretch ${100 * c.maxStretch}%`);
  const cyl = halfCylinderMesh();
  const y = principalStrains(cyl.positions, cyl.faces, flattenLSCM(cyl).uv).summary;
  assert.ok(y.max <= 1e-6, `half-cylinder max strain ${y.max}`);
});

test('grainStrains — a stretch and a shear read along the grain, across it, and as the angle between them', () => {
  const m = jitteredPlane();
  const st = m.positions.map(([x, y]) => [1.2 * x, y]);
  const g = grainStrains(m.positions, m.faces, st, [1, 0]);
  assert.ok(everyNear(g.sGrain, 1.2, 1e-12).ok && everyNear(g.sCross, 1, 1e-12).ok && everyNear(g.shearDeg, 0, 1e-9).ok);
  const g90 = grainStrains(m.positions, m.faces, st, [0, 1]);
  assert.ok(everyNear(g90.sGrain, 1, 1e-12).ok && everyNear(g90.sCross, 1.2, 1e-12).ok);
  // uv = (x + 0.2 y, y): surface threads along x and y open to atan(1/0.2).
  const sh = m.positions.map(([x, y]) => [x + 0.2 * y, y]);
  const want = 90 - Math.atan2(1, 0.2) / DEG;
  const onSurface = grainStrains(m.positions, m.faces, sh, [1, 0, 0]);
  assert.ok(everyNear(onSurface.sGrain, 1, 1e-12).ok && everyNear(onSurface.sCross, Math.hypot(0.2, 1), 1e-12).ok);
  const s1 = everyNear(onSurface.shearDeg, want, 1e-9);
  assert.ok(s1.ok, `surface grain shear worst error ${s1.worst} (want ${want} deg)`);
  // The same map with the grain drawn in the layout: J^-1 takes (0,1) to (-0.2, 1).
  const inLayout = grainStrains(m.positions, m.faces, sh, [1, 0]);
  assert.ok(everyNear(inLayout.sGrain, 1, 1e-12).ok && everyNear(inLayout.sCross, 1 / Math.hypot(0.2, 1), 1e-12).ok);
  assert.ok(everyNear(inLayout.shearDeg, want, 1e-9).ok);
  assert.ok(Math.abs(inLayout.summary.shear.max - want) < 1e-9 && inLayout.summary.shear.percentAreaOver === 100);
});

test('grainStrains — on the LSCM hemisphere the threads keep their angle (shear <= 3 deg) and the strain is stretch', () => {
  const m = sphereCapGrid(Math.PI / 2);
  const uv = flattenLSCM(m).uv;
  // The parallel through each triangle's centroid, as a surface direction.
  const parallels = m.faces.map(([a, b, c]) => {
    const p = (m.grid[a][1] + m.grid[b][1] + m.grid[c][1]) / 3;
    return [-Math.sin(p), Math.cos(p), 0];
  });
  const g = grainStrains(m.positions, m.faces, uv, parallels).summary;
  assert.ok(g.shear.max <= 3, `max warp/weft shear ${g.shear.max} deg`);
  assert.ok(g.grain.maxStretch > 0.4 && g.cross.maxStretch > 0.4,
    `the strain shows as stretch along both threads (${g.grain.maxStretch}, ${g.cross.maxStretch})`);
  // A grain drawn straight on the pattern: per triangle, the angle change of
  // two perpendicular threads is at most 2 atan(s1/s2) - 90 deg, so on a
  // conformal layout the shear is bounded by the anisotropy LSCM leaves.
  const hemi = sphereCapFan(24, 64, Math.PI / 2);
  const huv = flattenLSCM(hemi).uv;
  const ps = principalStrains(hemi.positions, hemi.faces, huv);
  const gl = grainStrains(hemi.positions, hemi.faces, huv, [1, 0]);
  let worst = -Infinity;
  for (let f = 0; f < hemi.faces.length; f++) {
    const bound = 2 * Math.atan(ps.s1[f] / ps.s2[f]) / DEG - 90;
    worst = Math.max(worst, gl.shearDeg[f] - bound);
  }
  assert.ok(worst <= 1e-9, `layout grain shear exceeds the anisotropy bound by ${worst} deg`);
  // The bound is not met vacuously: a fixed pattern grain does shear where the
  // pole fan leaves LSCM anisotropic (about 4.6 deg at s1/s2 = 1.087).
  assert.ok(gl.summary.shear.max > 1, `layout grain max shear ${gl.summary.shear.max} deg`);
});
