// Corners between unequal radii, sharp faces and mixed edges that no setback or
// net closes with one fixed face curve: the face curves are fitted to their ends
// and the face is faired down where it curves past its blends. Each is held to
// the same limits as any corner: G2 seams, no dent, 1.25 times its blends.
import test from 'node:test';
import assert from 'node:assert/strict';
import { g2CornerPatch, g2CornerPeakCurvature, measureG2Corner, G2_CORNER_LIMITS } from '../kernel/g2corner.mjs';
import { closestPointOnSurface } from '../kernel/surface.mjs';
import { surfaceCurvature } from '../kernel/curvature.mjs';
import { trimLoopsValid, pointInUVPolygon } from '../kernel/trim.mjs';

const D = Math.PI / 180;
const prism = (deg) => [[1, 0, 0], [Math.cos(deg * D), Math.sin(deg * D), 0], [0, 0, 1]];
const L = [[1, 0, 0], [0, 1, 0], [0, 0, -1]];

function builds(spec) {
  const built = g2CornerPatch(spec);
  assert.ok(built.ok, built.reason);
  const { face, geometry } = built;
  const meter = measureG2Corner(face, geometry);
  assert.equal(meter.pass, true, JSON.stringify([meter.gap, meter.normalDeg, meter.curvature]));
  assert.equal(trimLoopsValid([face.trimLoop]).ok, true);
  // The curves handed back are the ones the face was solved on.
  let off = 0;
  for (const side of geometry.sides) for (let k = 0; k <= 12; k++) off = Math.max(off, closestPointOnSurface(face.srf, side.point(k / 12)).distance);
  assert.ok(off <= G2_CORNER_LIMITS.gap * geometry.radiusMax, `boundary ${off} off the face`);
  let blend = 0;
  for (const side of geometry.sides.filter((s) => s.kind === 'fillet')) {
    for (let k = 0; k <= 64; k++) for (const v of [0, 0.05, 0.1]) {
      const c = surfaceCurvature(side.surface, k / 64, v);
      if (c.ok) blend = Math.max(blend, Math.abs(c.k1), Math.abs(c.k2));
    }
  }
  const bulge = g2CornerPeakCurvature(face, 1, 160).peak / blend;
  assert.ok(bulge <= G2_CORNER_LIMITS.bulge, `curves ${bulge} times its blends`);
  assert.ok(built.dent <= G2_CORNER_LIMITS.dent, `dent ${built.dent}`);
}

const CASES = [
  ['60 degree prism, 5/8/12 round', { edges: prism(60), radii: [5, 8, 12], profile: 'arc' }],
  ['60 degree prism, 10/10/6 round', { edges: prism(60), radii: [10, 10, 6], profile: 'arc' }],
  ['60 degree prism, 8/12/5 Smooth', { edges: prism(60), radii: [8, 12, 5], profile: 'smooth' }],
  ['45 degree prism, equal Smooth', { edges: prism(45), radii: [10, 10, 10], profile: 'smooth' }],
  ['45 degree prism, 5/8/12 round', { edges: prism(45), radii: [5, 8, 12], profile: 'arc' }],
  ['mixed convexity, 6/6/10 round', { edges: L, radii: [6, 6, 10], profile: 'arc', concave: [false, false, true] }],
  ['mixed convexity, 10/6/3 Smooth', { edges: L, radii: [10, 6, 3], profile: 'smooth', concave: [false, false, true] }],
  ['box corner, 10/6/3 Smooth', { edges: prism(90), radii: [10, 6, 3], profile: 'smooth' }],
];
for (const [name, spec] of CASES) test(`builds: ${name}`, () => builds(spec));

// The same corner named from another edge and mirrored: its face curves come
// back on the caller's own faces.
test('a fitted corner turned and mirrored keeps its curves on its face', () => {
  builds({ vertex: [4, -2, 7], edges: [[0, 0, -3], [3, 0, 0], [1.5, Math.sqrt(6.75), 0]], radii: [36, 15, 24], profile: 'arc' });
});

// A peak between two grid lines reads low. The brute reading is a grid eight
// times as fine.
test('the peak reading does not fall between its own samples', () => {
  const built = g2CornerPatch({ edges: prism(120), radii: [10, 10, 1.25], profile: 'smooth' });
  assert.ok(built.ok, built.reason);
  const { srf, trimLoop } = built.face;
  let brute = 0;
  for (let i = 0; i <= 640; i++) for (let j = 0; j <= 640; j++) {
    if (pointInUVPolygon(trimLoop, i / 640, j / 640) !== 'inside') continue;
    const c = surfaceCurvature(srf, i / 640, j / 640);
    if (c.ok) brute = Math.max(brute, Math.abs(c.k1), Math.abs(c.k2));
  }
  const read = g2CornerPeakCurvature(built.face, 1).peak;
  assert.ok(read >= brute * (1 - 2e-3), `read ${read} against ${brute}`);
});
