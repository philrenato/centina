// A drawn thickness against the rail's local bend radius.
//
// `bendSafeRadiusPoints` lowers drawn breakpoints only where the radius would
// pass the rail's bend radius there over PIPE_SELF_INTERSECT_MARGIN. On an arc
// of radius R the bend radius is R everywhere, so the safe radius is the
// constant R / margin; on a straight line nothing is lowered.

import test from 'node:test';
import assert from 'node:assert/strict';
import { makeArc, makeLine, makeCircle } from '../kernel/primitives.mjs';
import { globalCurveInterp } from '../kernel/interpolate.mjs';
import { bendSafeRadiusPoints, radiusAtT, PIPE_SELF_INTERSECT_MARGIN } from '../kernel/sweep.mjs';

const X = [1, 0, 0], Y = [0, 1, 0], O = [0, 0, 0];
const swell = [{ t: 0, radius: 2 }, { t: 0.5, radius: 8 }, { t: 1, radius: 2 }];

test('an arc holds the swelling at its bend radius and leaves the rest as drawn', () => {
  const R = 5;
  const rail = makeArc(O, X, Y, R, 0, Math.PI / 2);
  const safe = R / PIPE_SELF_INTERSECT_MARGIN;
  const r = bendSafeRadiusPoints(rail, swell);
  assert.equal(r.shrunk, true);
  assert.ok(Math.abs(r.held - safe) < 1e-6 * R, `held ${r.held} vs ${safe}`);
  assert.ok(r.drawn > safe);
  for (let i = 0; i <= 1000; i++) {
    const t = i / 1000;
    const drawn = radiusAtT(swell, t), got = radiusAtT(r.radiusPoints, t);
    assert.ok(got <= safe * (1 + 1e-6), `t ${t}: ${got} over ${safe}`);
    assert.ok(Math.abs(got - Math.min(drawn, safe)) < 0.02, `t ${t}: ${got} vs ${Math.min(drawn, safe)}`);
  }
  // the drawn breakpoints stay where they were drawn
  for (const p of swell) assert.ok(r.radiusPoints.some((q) => q.t === p.t));
});

test('a section that reaches twice its radius is held at half', () => {
  const R = 5;
  const r = bendSafeRadiusPoints(makeArc(O, X, Y, R, 0, Math.PI / 2), swell, 2);
  assert.ok(Math.abs(r.held - R / PIPE_SELF_INTERSECT_MARGIN / 2) < 1e-6 * R);
});

test('nothing to lower returns the same array', () => {
  const line = makeLine([0, 0, 0], [100, 0, 0]);
  assert.equal(bendSafeRadiusPoints(line, swell).radiusPoints, swell);
  assert.equal(bendSafeRadiusPoints(line, swell).shrunk, false);
  const gentle = makeCircle(O, X, Y, 100);
  assert.equal(bendSafeRadiusPoints(gentle, swell).radiusPoints, swell);
  assert.equal(bendSafeRadiusPoints(gentle, [{ t: 0, radius: 3 }]).shrunk, false);
});

test('only the stretch on the bend moves on a rail that bends once', () => {
  const rail = globalCurveInterp([[0, 0, 0], [40, 0, 0], [50, 8, 0], [42, 16, 0], [0, 16, 0]], 3);
  const r = bendSafeRadiusPoints(rail, [{ t: 0, radius: 1 }, { t: 0.5, radius: 9 }, { t: 1, radius: 1 }]);
  assert.equal(r.shrunk, true);
  assert.ok(r.t > 0.3 && r.t < 0.7, `worst at ${r.t}`);
  assert.equal(radiusAtT(r.radiusPoints, 0.05), radiusAtT([{ t: 0, radius: 1 }, { t: 0.5, radius: 9 }, { t: 1, radius: 1 }], 0.05));
});
