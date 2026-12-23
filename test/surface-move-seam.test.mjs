// Moving the seam of a closed direction must change only the description: every
// point of the old surface is still on the new one, at the same parameter (or
// one period later for the part that was before the new seam).
import test from 'node:test';
import assert from 'node:assert/strict';
import { surfacePoint, surfaceClosure } from '../kernel/surface.mjs';
import { surfaceMoveSeam } from '../kernel/surfaceknots.mjs';
import { makeArc, revolve } from '../kernel/primitives.mjs';

const dom = (k, d) => [k[d], k[k.length - 1 - d]];
function torus() {
  const profile = makeArc([10, 0, 0], [1, 0, 0], [0, 0, 1], 3, 0, 2 * Math.PI, 4);
  return revolve(profile, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
}
function worstShift(old, neu, dir, t) {
  const [uMin, uMax] = dom(old.knotsU, old.degU), [vMin, vMax] = dom(old.knotsV, old.degV);
  const [nuMin, nuMax] = dom(neu.knotsU, neu.degU), [nvMin, nvMax] = dom(neu.knotsV, neu.degV);
  const n = 23;
  let worst = 0;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) {
    let u = uMin + ((uMax - uMin) * i) / n, v = vMin + ((vMax - vMin) * j) / n;
    const a = surfacePoint(old, u, v);
    let u2 = u, v2 = v;
    if (dir === 'u' && u < t) u2 = u + (uMax - uMin);
    if (dir === 'v' && v < t) v2 = v + (vMax - vMin);
    const b = surfacePoint(neu, u2, v2);
    worst = Math.max(worst, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 13);
  }
  assert.ok(nuMax > nuMin && nvMax > nvMin);
  return worst;
}

for (const dir of ['u', 'v']) {
  const srf = torus();
  const closure = surfaceClosure(srf);
  const [lo, hi] = dom(dir === 'u' ? srf.knotsU : srf.knotsV, dir === 'u' ? srf.degU : srf.degV);
  for (const frac of [0.13, 0.5, 0.77]) {
    test(`torus seam moved in ${dir} to ${frac} of the period evaluates identically`, () => {
      assert.ok(dir === 'u' ? closure.closedU : closure.closedV, 'the fixture is closed in this direction');
      const t = lo + (hi - lo) * frac;
      const neu = surfaceMoveSeam(srf, dir, t);
      assert.ok(neu, 'a closed direction can have its seam moved');
      assert.ok(worstShift(srf, neu, dir, t) < 1e-9);
      const k = dir === 'u' ? neu.knotsU : neu.knotsV;
      assert.ok(Math.abs(k[0] - t) < 1e-12 && Math.abs(k[k.length - 1] - (t + hi - lo)) < 1e-12, 'the domain starts at the new seam');
      const c = surfaceClosure(neu);
      assert.ok(dir === 'u' ? c.closedU : c.closedV, 'the moved surface is still closed in that direction');
    });
  }
  test(`a seam moved onto an existing knot in ${dir} evaluates identically`, () => {
    const knots = dir === 'u' ? srf.knotsU : srf.knotsV, deg = dir === 'u' ? srf.degU : srf.degV;
    const interior = knots.slice(deg + 1, knots.length - deg - 1);
    if (!interior.length) return;
    const t = interior[0];
    const neu = surfaceMoveSeam(srf, dir, t);
    assert.ok(neu);
    assert.ok(worstShift(srf, neu, dir, t) < 1e-9);
  });
}

test('a seam cannot be moved in a direction that is not closed, or onto the domain end', () => {
  const srf = torus();
  assert.equal(surfaceMoveSeam(srf, 'u', srf.knotsU[0]), null);
  const open = { ...srf, ctrlNet: srf.ctrlNet.map((r, i) => (i === 0 ? r.map((p) => [p[0] + 1, p[1], p[2], p[3]]) : r)) };
  assert.equal(surfaceMoveSeam(open, 'u', 0.3 * srf.knotsU[srf.knotsU.length - 1]), null);
});
