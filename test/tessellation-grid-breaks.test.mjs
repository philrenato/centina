// tessellationGridBreaks: breaks placed by measured sag. The drawn grid meets the
// tolerance, a straight direction takes one interval beyond the aspect guard, the knots stay breaks, the
// declared count is a ceiling, and a planar patch is left to the even grid.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tessellationGridBreaks, surfacePointAndPartials } from '../kernel/surface.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';

const h = Math.SQRT1_2;
// A quarter cylinder of radius 10, 40 long: u around the arc, v along the axis.
const quarterCylinder = {
  degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 1, 1],
  ctrlNet: [[[10, 0, 0, 1], [10, 0, 40, 1]], [[10, 10, 0, h], [10, 10, 40, h]], [[0, 10, 0, 1], [0, 10, 40, 1]]],
};
// A cubic strip, flat for its first half and rolled up over its last spans.
const knots = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6];
const rolled = {
  degU: 3, degV: 1, knotsU: knots, knotsV: [0, 0, 1, 1],
  ctrlNet: [0, 10, 20, 30, 40, 50, 60, 66, 68].map((x, i) => {
    const z = i < 6 ? 0 : [4, 12, 22][i - 6];
    return [[x, 0, z, 1], [x, 20, z, 1]];
  }),
};
// The largest distance, along the surface normal, between the drawn triangles
// and the surface, sampled at each triangle's edge midpoints and centroid in (u, v).
function drawnSag(srf, tris) {
  let worst = 0;
  for (const t of tris) {
    for (const [a, b, c] of [[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3, 1 / 3, 1 / 3]]) {
      const u = a * t[0].uv[0] + b * t[1].uv[0] + c * t[2].uv[0];
      const v = a * t[0].uv[1] + b * t[1].uv[1] + c * t[2].uv[1];
      const P = [0, 1, 2].map((k) => a * t[0].position[k] + b * t[1].position[k] + c * t[2].position[k]);
      const { point: S, su, sv } = surfacePointAndPartials(srf, u, v);
      const n = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
      const L = Math.hypot(n[0], n[1], n[2]);
      worst = Math.max(worst, Math.abs(((S[0] - P[0]) * n[0] + (S[1] - P[1]) * n[1] + (S[2] - P[2]) * n[2]) / L));
    }
  }
  return worst;
}

test('a quarter cylinder: the arc meets the tolerance, the straight axis takes only what the aspect guard asks', () => {
  const tol = 0.01;
  const g = tessellationGridBreaks(quarterCylinder, 96, 96, { absTolerance: tol });
  assert.ok(g && g.engaged);
  const nu = g.uBreaks.length - 1;
  // The straight direction is split only by the aspect guard: 40 long against
  // the arc's mean interval.
  const meanU = (Math.PI * 5) / nu;
  assert.ok(Math.abs(g.vBreaks.length - 1 - Math.ceil(40 / (3 * meanU))) <= 1, `axis intervals ${g.vBreaks.length - 1}`);
  // A circle of radius r meets sag s at chords of sqrt(8 r s): about 18 for this arc.
  assert.ok(nu >= 15 && nu <= 24, `arc intervals ${nu}`);
  const tris = tessellateTrimmedSurface(quarterCylinder, null, g.uBreaks, g.vBreaks);
  assert.ok(drawnSag(quarterCylinder, tris) <= tol * 1.05, `drawn sag ${drawnSag(quarterCylinder, tris)}`);
  const flat = tessellationGridBreaks(quarterCylinder, 96, 96, { absTolerance: tol, maxCellAspect: 0 });
  assert.equal(flat.vBreaks.length - 1, 1);
});

test('the breaks follow the curvature: the flat half of a strip is not gridded at the roll\'s pitch', () => {
  const tol = 0.005;
  const g = tessellationGridBreaks(rolled, 96, 96, { absTolerance: tol, maxCellAspect: 0 });
  assert.ok(g);
  for (const k of [1, 2, 3, 4, 5]) assert.ok(g.uBreaks.includes(k), `knot ${k} is a break`);
  const flatHalf = g.uBreaks.filter((u) => u < 3).length, rolledHalf = g.uBreaks.filter((u) => u > 3).length;
  assert.ok(rolledHalf > 3 * flatHalf, `rolled ${rolledHalf} vs flat ${flatHalf}`);
  const tris = tessellateTrimmedSurface(rolled, null, g.uBreaks, g.vBreaks);
  assert.ok(drawnSag(rolled, tris) <= tol * 1.05, `drawn sag ${drawnSag(rolled, tris)}`);
});

test('the declared count is a ceiling, and the need is redistributed under it', () => {
  const g = tessellationGridBreaks(quarterCylinder, 8, 8, { absTolerance: 1e-3 });
  assert.ok(g && g.relaxed);
  assert.equal(g.uBreaks.length - 1, 8);
  for (let i = 1; i < g.uBreaks.length; i++) assert.ok(g.uBreaks[i] > g.uBreaks[i - 1]);
});

test('a planar patch and a trimmed region keep their answers', () => {
  const plane = { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[0, 0, 0, 1], [0, 5, 0, 1]], [[7, 0, 0, 1], [9, 6, 0, 1]]] };
  assert.equal(tessellationGridBreaks(plane, 48, 48, { absTolerance: 0.01 }), null);
  // Only the region is measured: the rolled end outside it places nothing.
  const g = tessellationGridBreaks(rolled, 96, 96, { absTolerance: 0.005, maxCellAspect: 0, region: { uMin: 0, uMax: 2.5, vMin: 0, vMax: 1 } });
  assert.equal(g, null, 'the region is flat');
  const part = tessellationGridBreaks(rolled, 96, 96, { absTolerance: 0.005, maxCellAspect: 0, region: { uMin: 0, uMax: 4.5, vMin: 0, vMax: 1 } });
  assert.equal(part.uBreaks.filter((u) => u > 5 && u < 6).length, 0, "the span past the region keeps one interval");
});
