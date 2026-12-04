import test from 'node:test';
import assert from 'node:assert/strict';
import { loft } from '../kernel/loft.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import { curvePoint } from '../kernel/curve.mjs';
import { globalCurveInterp } from '../kernel/interpolate.mjs';
import { makeLine } from '../kernel/primitives.mjs';

// Compatible sections (one degree >= 2, one knot vector relative to each domain, non-rational) are lofted
// through their own control points: each section is exactly the surface's isocurve at its parameter.
// Field's case: a 518 mm skin with three waves, which the 24-sample loft brought back millimetres off.
const wavy = (y, amp) => globalCurveInterp(Array.from({ length: 40 }, (_, i) => [i * 518 / 39, y, amp * Math.sin(i / 39 * 6 * Math.PI)]), 3);
const isoErr = (srf, crv, v) => {
  let w = 0;
  for (let k = 0; k <= 200; k++) {
    const t = k / 200, u0 = crv.knots[0], u1 = crv.knots[crv.knots.length - 1];
    const a = surfacePoint(srf, srf.knotsU[0] + t * (srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0]), v);
    const b = curvePoint(crv, u0 + t * (u1 - u0));
    w = Math.max(w, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
  }
  return w;
};

test('two compatible wavy sections loft exactly: each is the isocurve at its edge', () => {
  const a = wavy(0, 30), b = wavy(80, 45);
  // same parameter structure: the interpolation of two point sets at the same chord-proportional spacing
  b.knots = a.knots.slice();
  const s = loft([a, b]);
  assert.equal(s.degU, 3);
  const e0 = isoErr(s, a, s.knotsV[0]), e1 = isoErr(s, b, s.knotsV[s.knotsV.length - 1]);
  assert.ok(e0 < 1e-9 && e1 < 1e-9, `section errors ${e0}, ${e1}`);
});

test('three compatible sections: every section is an isocurve', () => {
  const secs = [wavy(0, 20), wavy(60, 35), wavy(130, 10)];
  for (const c of secs) c.knots = secs[0].knots.slice();
  const s = loft(secs);
  // the section parameters are the averaged chord lengths; recover them as the isocurve nearest each section
  for (const [j, c] of secs.entries()) {
    let best = Infinity;
    for (let k = 0; k <= 400; k++) best = Math.min(best, isoErr(s, c, k / 400));
    assert.ok(best < 0.5, `section ${j} best isocurve error ${best}`);
  }
});

test('incompatible sections still take the sampled loft', () => {
  const a = wavy(0, 30), b = globalCurveInterp(Array.from({ length: 25 }, (_, i) => [i * 518 / 24, 80, 10 * Math.sin(i)]), 3);
  const s = loft([a, b]);
  assert.equal(s.ctrlNet.length, 24);
});

test('polylines keep the sampled (smoothed) loft, unchanged', () => {
  const a = makeLine([0, 0, 0], [100, 0, 0]), b = makeLine([0, 50, 10], [100, 50, 10]);
  const s = loft([a, b]);
  assert.equal(s.ctrlNet.length, 24);
});
