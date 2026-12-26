import test from 'node:test';
import assert from 'node:assert/strict';
import {
  g2CornerGeometry, g2CornerSolve, g2CornerPatch, g2CornerBlendPeak, measureG2Seam, measureG2Corner, g2CornerPeakCurvature, g2CornerDent, cornerDome, G2_CORNER_LIMITS,
} from '../kernel/g2corner.mjs';
import { closestPointOnSurface, surfacePoint } from '../kernel/surface.mjs';
import { trimLoopsValid } from '../kernel/trim.mjs';
import { surfaceCurvature, surfaceDerivs2 } from '../kernel/curvature.mjs';

const BOX = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const R = 10;
const corner = (spec, solve) => g2CornerPatch({ edges: BOX, radii: [R, R, R], ...spec }, solve);

function meets(built) {
  assert.ok(built.ok, built.reason);
  const { meter, face, geometry } = built;
  assert.ok(meter.gap <= G2_CORNER_LIMITS.gap, `gap ${meter.gap}`);
  assert.ok(meter.normalDeg <= G2_CORNER_LIMITS.normalDeg, `normal angle ${meter.normalDeg}`);
  assert.ok(meter.curvature <= G2_CORNER_LIMITS.curvature, `curvature mismatch ${meter.curvature}`);
  assert.equal(trimLoopsValid([face.trimLoop]).ok, true);
  assert.equal(geometry.sides.length, 6);
  // The trim loop itself, not only the meter's stations, lies on the six curves.
  let worst = 0;
  for (const side of geometry.sides) {
    for (let k = 0; k <= 12; k++) {
      const p = side.point(k / 12);
      worst = Math.max(worst, closestPointOnSurface(face.srf, p).distance);
    }
  }
  assert.ok(worst <= G2_CORNER_LIMITS.gap * R, `boundary ${worst}mm off the face`);
}

// The patch's sharpest curvature over the sharpest curvature read off its own
// three blends beside it.
function bulge(built) {
  let blend = 0;
  for (const side of built.geometry.sides) {
    if (side.kind !== 'fillet') continue;
    for (let k = 0; k <= 64; k++) {
      for (const v of [0, 0.05, 0.1]) {
        const c = surfaceCurvature(side.surface, k / 64, v);
        if (c.ok) blend = Math.max(blend, Math.abs(c.k1), Math.abs(c.k2));
      }
    }
  }
  return g2CornerPeakCurvature(built.face, 1, 160).peak / blend;
}
const SLACK = 1.25;

test('three Smooth blends at a box corner meet one G2 face on all six sides', () => {
  const built = corner({ profile: 'smooth' });
  meets(built);
  assert.ok(built.geometry.sides.every((s) => s.order === 2));
  for (const seam of built.meter.seams) {
    assert.ok(seam.curvature <= G2_CORNER_LIMITS.curvature);
    // Closing on an end, the mismatch does not grow.
    assert.ok(seam.insets[0.0001] <= seam.insets[0.01] + 1e-4, JSON.stringify(seam.insets));
  }
  const peak = g2CornerPeakCurvature(built.face, R);
  assert.ok(peak.peak < 2, `peak curvature ${peak.peak}/r`);
});

test('circular blends: G2 to the three blends, tangent to the three faces', () => {
  const built = corner({ profile: 'arc' });
  meets(built);
  assert.deepEqual(built.geometry.sides.map((s) => s.order), [2, 1, 2, 1, 2, 1]);
});

test('unequal radii', () => {
  meets(corner({ profile: 'arc', radii: [10, 10, 6] }));
  meets(corner({ profile: 'arc', radii: [10, 10, 2.5] }, { ladder: [[0.5, 32]] }));
});

test('a radius too small for the net is refused, with the change to make', () => {
  const built = corner({ profile: 'arc', radii: [10, 10, 0.25] }, { ladder: [[1, 24]] });
  assert.equal(built.ok, false);
  assert.match(built.reason, /bring the three radii closer/);
});

test('three edges in one plane are no corner', () => {
  const built = g2CornerGeometry({ edges: [[1, 0, 0], [0, 1, 0], [1, 1, 0]], radii: [1, 1, 1] });
  assert.equal(built.ok, false);
});

// The meter must fail on the ball that closes three circular blends today: it is
// tangent to them, and curved both ways where each cylinder is curved one way.
test('the meter fails a sphere corner on curvature and passes it on tangency', () => {
  const c = [R, R, R], w = Math.SQRT1_2;
  const P = (x, y, z, weight) => [R + x * R, R + y * R, R + z * R, weight];
  // The octant toward the vertex, its pole on -x, off the seam being read:
  // u from -y to -z, v from that great circle to the pole.
  const sphere = {
    degU: 2, degV: 2, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 0, 1, 1, 1],
    ctrlNet: [
      [P(0, -1, 0, 1), P(-1, -1, 0, w), P(-1, 0, 0, 1)],
      [P(0, -1, -1, w), P(-1, -1, -1, 0.5), P(-1, 0, 0, w)],
      [P(0, 0, -1, 1), P(-1, 0, -1, w), P(-1, 0, 0, 1)],
    ],
  };
  const mid = surfacePoint(sphere, 0.5, 0.5);
  assert.ok(Math.abs(Math.hypot(mid[0] - c[0], mid[1] - c[1], mid[2] - c[2]) - R) < 1e-9);
  // The x-edge cylinder, ending at the ball's center plane.
  const cylinder = {
    degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 1, 1],
    ctrlNet: [[R, 0, 1], [0, 0, w], [0, R, 1]].map(([y, z, weight]) => [[R, y, z, weight], [4 * R, y, z, weight]]),
  };
  const read = measureG2Seam(sphere, cylinder, (t) => surfacePoint(cylinder, t, 0), { r: R });
  assert.ok(read.gap < 1e-8, `gap ${read.gap}`);
  assert.ok(read.normalDeg < 0.001, `normal angle ${read.normalDeg}`);
  assert.ok(Math.abs(read.curvature - 1) < 1e-3, `curvature mismatch ${read.curvature}`);
});

const D = Math.PI / 180;
const prism = (deg) => [[1, 0, 0], [Math.cos(deg * D), Math.sin(deg * D), 0], [0, 0, 1]];
const cpu = (fn) => {
  const before = process.cpuUsage();
  const out = fn();
  return { out, ms: process.cpuUsage(before).user / 1000 };
};

// CPU time, which a loaded machine stretches far less than the clock. A dense
// elimination over the fairing rows takes several seconds.
test('a box corner solves within its time budget', () => {
  const geometry = g2CornerGeometry({ edges: BOX, radii: [R, R, R], profile: 'arc' });
  const { out, ms } = cpu(() => g2CornerSolve(geometry, { count: 28 }));
  assert.ok(out.ok, out.reason);
  assert.equal(measureG2Corner(out.face, geometry).pass, true);
  assert.ok(ms < 1500, `${ms.toFixed(0)} ms of CPU`);
});

test('a corner turned, mirrored, moved and resized is solved once', () => {
  const first = g2CornerPatch({ edges: BOX, radii: [9, 9, 4], profile: 'arc' });
  meets(first);
  const c = Math.cos(0.7), s = Math.sin(0.7);
  const turn = ([x, y, z]) => [c * x - s * y, s * x + c * y, z];
  // Edges in another order, one reflected (the frame is left handed), at 3x.
  const spec = { vertex: [40, -5, 12], edges: [turn([0, 0, -1]), turn([1, 0, 0]), turn([0, 1, 0])], radii: [12, 27, 27], profile: 'arc' };
  const { out, ms } = cpu(() => g2CornerPatch(spec));
  assert.equal(out.cached, true);
  assert.ok(ms < 150, `${ms.toFixed(0)} ms of CPU`);
  assert.ok(out.ok, out.reason);
  const reading = measureG2Corner(out.face, out.geometry);
  assert.equal(reading.pass, true, JSON.stringify([reading.gap, reading.normalDeg, reading.curvature]));
  assert.ok(trimLoopsValid([out.face.trimLoop]).ok);
  // Mirrored or not, the face normal still points out of the material.
  const d = surfaceDerivs2(out.face.srf, 0.5, 0.5);
  const up = [d.Su[1] * d.Sv[2] - d.Su[2] * d.Sv[1], d.Su[2] * d.Sv[0] - d.Su[0] * d.Sv[2], d.Su[0] * d.Sv[1] - d.Su[1] * d.Sv[0]];
  assert.ok(up.reduce((sum, v, k) => sum + v * out.geometry.n[k], 0) > 0);
});

test('a small radius beside two large ones meets G2 at the default settings', () => {
  for (const [radii, profile] of [[[10, 10, 2.5], 'smooth'], [[10, 10, 1.25], 'arc'], [[10, 10, 1.25], 'smooth']]) {
    const built = g2CornerPatch({ edges: BOX, radii, profile });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${radii} ${profile}: ${bulge(built)}`);
  }
});

test('three different radii stay within the slack of their sharpest blend', () => {
  for (const profile of ['arc', 'smooth']) {
    const built = g2CornerPatch({ edges: BOX, radii: [12, 8, 5], profile });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${profile}: ${bulge(built)}`);
  }
});

test('the blend curvature a corner is held to is measured, not one over the radius', () => {
  const read = (profile) => g2CornerBlendPeak(g2CornerGeometry({ edges: BOX, radii: [10, 10, 2.5], profile }));
  assert.ok(Math.abs(read('arc') - 4) < 1e-6, `${read('arc')}`);
  assert.ok(read('smooth') > 5 && read('smooth') < 7, `${read('smooth')}`);
});

test('a face that would bulge is refused, and the cap is the caller\'s', () => {
  const tight = corner({ profile: 'smooth' }, { peakCap: 0.8 });
  assert.equal(tight.ok, false);
  assert.match(tight.reason, /would bulge \(\d\.\d\d times its blends' curvature, limit 0\.8\) .* keep the standard corner/);
  const uneven = corner({ profile: 'arc', radii: [10, 10, 6] }, { peakCap: 0.8 });
  assert.match(uneven.reason, /would bulge .* bring the three radii closer/);
  assert.equal(corner({ profile: 'smooth' }).ok, true);
});

test('equal circular blends curve no harder than the slack allows', () => {
  // At 60 degrees the first rungs' faces curve far past the slack.
  for (const edges of [prism(60), BOX, prism(150)]) {
    const built = g2CornerPatch({ edges, radii: [R, R, R], profile: 'arc' });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${bulge(built)}`);
  }
});

// The mean of the face normals sits 76.6 degrees from the steep faces of a 45
// degree prism corner; the best direction is 69 degrees from all three.
test('the height direction is the one nearest all three faces', () => {
  const { n } = g2CornerGeometry({ edges: prism(45), radii: [1, 1, 1] });
  const faces = [[0, -1, 0], [-Math.sin(45 * D), Math.cos(45 * D), 0], [0, 0, -1]];
  const angles = faces.map((f) => Math.acos(f[0] * n[0] + f[1] * n[1] + f[2] * n[2]) / D);
  assert.ok(Math.max(...angles) < 69.3, angles.join(' '));
});

test('sharp and wide prism corners', () => {
  for (const deg of [60, 160]) {
    const built = g2CornerPatch({ edges: prism(deg), radii: [R, R, R], profile: 'smooth' });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${deg}: ${bulge(built)}`);
  }
});

// The corner inside a cavity is the same surface seen from the other side.
test('a concave corner is the convex face with its normal reversed', () => {
  const convex = corner({ profile: 'arc' });
  const concave = corner({ profile: 'arc', concave: true });
  meets(concave);
  const normal = (face, p) => {
    const at = closestPointOnSurface(face.srf, p);
    const d = surfaceDerivs2(face.srf, at.u, at.v);
    const x = [d.Su[1] * d.Sv[2] - d.Su[2] * d.Sv[1], d.Su[2] * d.Sv[0] - d.Su[0] * d.Sv[2], d.Su[0] * d.Sv[1] - d.Su[1] * d.Sv[0]];
    const l = Math.hypot(...x);
    return x.map((v) => v / l);
  };
  for (const side of concave.geometry.sides) {
    const p = side.point(0.5);
    const a = normal(convex.face, p), b = normal(concave.face, p);
    assert.ok(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < -0.999999, `${a} ${b}`);
  }
  assert.ok(convex.face.trimLoop.length === concave.face.trimLoop.length);
});

// The inside corner of an L: two convex rims along x and y, and the concave
// upright running down from them. The cap between the rims turns the reflex way.
const L = [[1, 0, 0], [0, 1, 0], [0, 0, -1]];
const ell = (spec) => g2CornerPatch({ edges: L, radii: [R, R, R], profile: 'arc', concave: [false, false, true], ...spec });
const normalNear = (face, p) => {
  const at = closestPointOnSurface(face.srf, p), d = surfaceDerivs2(face.srf, at.u, at.v);
  const n = [d.Su[1] * d.Sv[2] - d.Su[2] * d.Sv[1], d.Su[2] * d.Sv[0] - d.Su[0] * d.Sv[2], d.Su[0] * d.Sv[1] - d.Su[1] * d.Sv[0]];
  return n.map((x) => x / Math.hypot(...n));
};

test('one concave edge beside two convex ones closes with one G2 saddle', () => {
  for (const profile of ['arc', 'smooth']) {
    const built = ell({ profile });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${profile} bulge ${bulge(built)}`);
    assert.ok(g2CornerPeakCurvature(built.face, R).least < -0.5, 'a saddle');
    // Tangent to all three flat faces, its normal out of the material on each.
    const flat = built.geometry.sides.filter((s) => s.kind === 'face');
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]].forEach((out, i) => {
      const n = normalNear(built.face, flat[i].point(0.5));
      assert.ok(n[0] * out[0] + n[1] * out[1] + n[2] * out[2] > 0.9999, `${profile} face ${i} normal ${n}`);
    });
    // The curve on the reflex face stays off the quadrant the face does not cover.
    for (let k = 0; k <= 64; k++) {
      const p = flat[0].point(k / 64);
      assert.ok(Math.min(p[0], p[1]) < 0, `${p} is past the reflex face`);
    }
  }
});

test('two concave edges beside a convex one are the same saddle reversed, in any edge order', () => {
  const one = ell(), two = ell({ concave: [true, true, false] });
  meets(two);
  const mid = one.geometry.sides[1].point(0.5);
  const a = normalNear(one.face, mid), b = normalNear(two.face, mid);
  assert.ok(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < -0.9999, `${a} against ${b}`);
  const turned = g2CornerPatch({ edges: [L[2], L[0], L[1]], radii: [R, R, R], profile: 'arc', concave: [true, false, false] });
  meets(turned);
  assert.ok(normalNear(turned.face, mid)[2] > 0.9999);
});

test('a mixed corner with unequal radii builds or names the change', () => {
  for (const radii of [[10, 10, 6], [10, 6, 3]]) {
    const built = ell({ radii });
    meets(built);
    assert.ok(bulge(built) <= SLACK, `${radii} bulge ${bulge(built)}`);
  }
  const over = ell({ radii: [10, 10, 0.25] });
  assert.equal(over.ok, false);
  assert.match(over.reason, /bring the three radii closer/);
});

test('unequal rounds on a prism of 120 or 141 degrees build within the bulge limit', () => {
  for (const deg of [120, 141]) {
    const t = (deg * Math.PI) / 180;
    const edges = [[1, 0, 0], [Math.cos(t), Math.sin(t), 0], [0, 0, -1]];
    for (const radii of [[5, 8, 12], [12, 8, 5], [10, 6, 3]]) {
      const built = g2CornerPatch({ edges, radii, profile: 'arc' });
      assert.ok(built.ok, `${deg} ${radii}: ${built.reason}`);
      assert.ok(bulge(built) <= SLACK, `${deg} ${radii} bulge ${bulge(built)}`);
    }
  }
});

// The dent meter must fail on a face the fairing term is left to hollow, and
// read the same face held to a dome as flat of dents.
test('a Smooth corner between sharp faces is held from hollowing', () => {
  const edges = [[1, 0, 0], [Math.SQRT1_2, Math.SQRT1_2, 0], [0, 0, 1]];
  const geometry = g2CornerGeometry({ edges, radii: [R, R, R], setback: 1 });
  const free = g2CornerSolve(geometry, { count: 36, convex: 0 });
  assert.ok(free.ok, free.reason);
  assert.equal(measureG2Corner(free.face, geometry).pass, true);
  assert.ok(g2CornerDent(free.face, geometry) > 0.05);
  const built = g2CornerPatch({ edges, radii: [R, R, R], setback: 1 }, { peakCap: 2 });
  meets(built);
  assert.ok(built.dent <= G2_CORNER_LIMITS.dent, `dent ${built.dent}`);
});

test('unequal Smooth radii do not dent', () => {
  for (const radii of [[10, 10, 5], [10, 10, 2.5], [12, 8, 5]]) {
    const built = corner({ profile: 'smooth', radii });
    meets(built);
    assert.ok(g2CornerDent(built.face, built.geometry) <= G2_CORNER_LIMITS.dent, `${radii}: ${built.dent}`);
  }
});

// Faces at 45 degrees with one round a little under the other two: the circular
// face curves past the slack on every net, and the Smooth one does not.
test('10/10/8 at 45 degrees builds with Smooth rounds and is refused with circular ones', () => {
  const arc = corner({ edges: prism(45), profile: 'arc', radii: [10, 10, 8] });
  assert.equal(arc.ok, false);
  assert.match(arc.reason, /would bulge \(\d\.\d\d times .* limit 1\.25\) .* bring the three radii closer/);
  meets(corner({ edges: prism(45), profile: 'smooth', radii: [10, 10, 8] }));
});

// Three blends' cut ends on a box corner: the dome lies on them and stands on the
// ball in the middle.
test('cornerDome domes a corner between three blend ends', () => {
  const c = [R, R, R];
  // Quarter cylinder along axis `k`, from the face of `a` to the face of `b`, cut at c[k].
  const w = Math.SQRT1_2;
  const blend = (a, b, k) => {
    const at = (x, y, z) => { const p = [0, 0, 0]; p[a] = x; p[b] = y; p[k] = z; return p; };
    const section = [[at(0, R, 0), 1], [at(0, 0, 0), w], [at(R, 0, 0), 1]];
    return {
      degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 1, 1],
      ctrlNet: section.map(([p, weight]) => [[...p, weight], [...p.map((x, i) => (i === k ? 4 * R : x)), weight]]),
    };
  };
  const t = (R) / (4 * R);
  // Each side starts where the one before ends: (b face) to (a face) round the hole.
  const sides = [[1, 2, 0], [2, 0, 1], [0, 1, 2]].map(([a, b, k]) => ({ surface: blend(a, b, k), uvAt: (s) => [s, t] }));
  const out = cornerDome(sides);
  assert.ok(out.ok, out.reason);
  const ball = c.map((x) => x - R / Math.sqrt(3));
  const p = out.settle(ball);
  assert.ok(Math.hypot(p[0] - ball[0], p[1] - ball[1], p[2] - ball[2]) < 0.02 * R, `the middle stands off the ball at ${p}`);
});

// A solve that ends in a refusal runs every setback and net, some twenty seconds.
test('a corner too sharp for any net is refused before a solve', () => {
  for (const [edges, radii] of [[prism(30), [R, R, R]], [prism(38), [R, R, R]], [prism(45), [R, R, R / 2]]]) {
    for (const profile of ['arc', 'smooth']) {
      const { out, ms } = cpu(() => g2CornerPatch({ edges, radii, profile }));
      assert.equal(out.ok, false);
      assert.match(out.reason, /keep the standard corner|bring the three radii closer/);
      assert.ok(ms < 250, `${ms.toFixed(0)} ms of CPU`);
    }
  }
});

// Beside the refusals at 45 degrees, the case that builds: faces at 60, with a
// round half the size of the other two.
test('at 60 degrees a small radius beside two large ones still builds', () => {
  const built = g2CornerPatch({ edges: prism(60), radii: [R / 2, R, R], profile: 'arc' });
  meets(built);
  assert.ok(bulge(built) <= SLACK, `${bulge(built)}`);
});

test('Smooth and circular blends at one corner: G2 to every blend, G2 to a face only between two Smooth ones', () => {
  for (const profile of [['smooth', 'arc', 'arc'], ['smooth', 'smooth', 'arc']]) {
    for (const spec of [{}, { radii: [10, 10, 6] }, { edges: L, concave: [false, false, true] }]) {
      const built = corner({ profile, ...spec });
      meets(built);
      assert.ok(bulge(built) <= SLACK, `${profile} bulge ${bulge(built)}`);
      const { sides } = built.geometry;
      assert.deepEqual(sides.filter((s) => s.kind === 'fillet').map((s) => s.surface.degU > 2), profile.map((p) => p === 'smooth'));
      assert.deepEqual(sides.filter((s) => s.kind === 'face').map((s) => s.order),
        [0, 1, 2].map((i) => (profile[i] === 'smooth' && profile[(i + 1) % 3] === 'smooth' ? 2 : 1)));
    }
  }
  // The same corner named from another edge is the same face.
  const a = corner({ profile: ['smooth', 'arc', 'arc'] });
  const b = corner({ profile: ['arc', 'smooth', 'arc'] });
  meets(b);
  assert.ok(Math.abs(a.peak - b.peak) < 1e-9, `${a.peak} against ${b.peak}`);
});
