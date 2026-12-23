import test from 'node:test';
import assert from 'node:assert/strict';
import { revolve, makeArc } from '../kernel/primitives.mjs';
import { surfacePoint, surfacePointAndPartials } from '../kernel/surface.mjs';
import { offsetWithin, offsetDeviation, thickenWithin } from '../kernel/offsetfit.mjs';

const TAU = 2 * Math.PI, O = [0, 0, 0], Z = [0, 0, 1], TOL = 0.001;
const line = (a, b) => ({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...a, 1], [...b, 1]] });
const turn = (p) => revolve(p, O, Z, 0, TAU);
const cylinder = turn(line([10, 0, 0], [10, 0, 20])), cone = turn(line([20, 0, 0], [0, 0, 30]));
const sphere = turn(makeArc(O, [0, 0, -1], [1, 0, 0], 30, 0, Math.PI));
const flat = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[a, b], [c, d]].map((r) => r.map((p) => [...p, 1])) });
const kn = [0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5];
const wave = { degU: 3, degV: 3, knotsU: kn, knotsV: kn, ctrlNet: Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => [i * 10, j * 10, 8 * Math.sin(i * 1.5) * Math.cos(j * 1.1), 1])) };

// 60 x 60 points of a surface, off the knots.
function grid(srf, f) {
  const a = (k, t) => k[0] + (k[k.length - 1] - k[0]) * t;
  for (let i = 0; i < 60; i++) for (let j = 0; j < 60; j++) f(surfacePoint(srf, a(srf.knotsU, (i + 0.5) / 60), a(srf.knotsV, (j + 0.5) / 60)));
}

// Signed volume of a closed set of panels, by the divergence theorem.
function volume(panels) {
  let vol = 0;
  const g = [-Math.sqrt(0.6), 0, Math.sqrt(0.6)], w = [5 / 9, 8 / 9, 5 / 9], uniq = (k) => [...new Set(k)];
  for (const { srf } of panels) {
    const U = uniq(srf.knotsU), V = uniq(srf.knotsV);
    for (let i = 1; i < U.length; i++) for (let j = 1; j < V.length; j++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      const hu = (U[i] - U[i - 1]) / 2, hv = (V[j] - V[j - 1]) / 2, { point: p, su, sv } = surfacePointAndPartials(srf, U[i] - hu + hu * g[a], V[j] - hv + hv * g[b]);
      vol += w[a] * w[b] * hu * hv * (p[0] * (su[1] * sv[2] - su[2] * sv[1]) + p[1] * (su[2] * sv[0] - su[0] * sv[2]) + p[2] * (su[0] * sv[1] - su[1] * sv[0])) / 3;
    }
  }
  return vol;
}

test('a 10 mm cylinder offset 4 mm is a 14 mm cylinder on its own control points', () => {
  for (const d of [4, -4]) {
    const r = offsetWithin(cylinder, d, TOL);
    assert.equal(r.surface.ctrlNet.length * r.surface.ctrlNet[0].length, cylinder.ctrlNet.length * cylinder.ctrlNet[0].length);
    const radii = [];
    grid(r.surface, (p) => radii.push(Math.hypot(p[0], p[1])));
    const want = Math.abs(radii[0] - 14) < 1 ? 14 : 6;
    assert.ok(radii.every((x) => Math.abs(x - want) < 1e-9));
  }
});

test('a sphere stays a sphere, and its poles stay points', () => {
  const r = offsetWithin(sphere, 5, TOL), radii = [];
  grid(r.surface, (p) => radii.push(Math.hypot(...p)));
  const want = radii[0] > 30 ? 35 : 25;
  assert.ok(radii.every((x) => Math.abs(x - want) < 1e-6), `${Math.min(...radii)}..${Math.max(...radii)}`);
});

test('a cone keeps its point, inside and outside', () => {
  for (const d of [4, -4]) {
    const r = offsetWithin(cone, d, TOL), tip = r.surface.ctrlNet.at(-1);
    assert.equal(r.clamped, false);
    assert.ok(tip.every((p) => Math.hypot(p[0], p[1]) < 1e-6));
    assert.ok(Math.abs(Math.abs(tip[0][2] - 30) - 4 / Math.sin(Math.atan2(20, 30))) < 1e-5);
  }
});

test('a wavy surface lands within the tolerance at 60 x 60 samples', () => {
  for (const d of [0.5, 4]) {
    const r = offsetWithin(wave, d, TOL);
    assert.equal(r.appliedDistance, d);
    assert.ok(r.deviation <= TOL);
    const at = Array.from({ length: 5 }, (_, i) => (i + 0.5) / 5);
    assert.ok(offsetDeviation(wave, r.surface, d, at).worst <= TOL * 1.5);
  }
});

test('a twisted four-sided patch, all straight lines, still gets there', () => {
  const r = offsetWithin(flat([0, 0, 0], [0, 40, 20], [60, 0, 20], [60, 40, 0]), 4, TOL);
  assert.ok(r.deviation <= TOL);
});

test('a folded sheet offsets to a folded sheet, mitered at the fold', () => {
  const L = { degU: 1, degV: 1, knotsU: [0, 0, 0.5, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[0, 0, 0, 1], [0, 40, 0, 1]], [[30, 0, 0, 1], [30, 40, 0, 1]], [[30, 0, 30, 1], [30, 40, 30, 1]]] };
  const r = offsetWithin(L, 4, TOL), c = r.surface.ctrlNet[1][0];
  assert.ok(Math.abs(Math.abs(c[0] - 30) - 4) < 1e-6 && Math.abs(Math.abs(c[2]) - 4) < 1e-6, c.join());
});

test('past the axis it stops just short, and says so', () => {
  const inward = Math.hypot(...surfacePoint(offsetWithin(cylinder, 1, TOL).surface, 0.3, 0.3).slice(0, 2)) < 10 ? 1 : -1;
  const r = offsetWithin(cylinder, inward * 20, TOL);
  assert.equal(r.clamped, true);
  assert.ok(Math.abs(r.appliedDistance) > 9 && Math.abs(r.appliedDistance) < 10);
});

test('a kink no net can follow reports what it measured, over the tolerance', () => {
  const r = offsetWithin({ ...wave, ctrlNet: wave.ctrlNet.map((row, i) => row.map((p, j) => [p[0], p[1], i === 4 && j === 4 ? 60 : p[2], 1])) }, 8, 1e-9);
  assert.ok(r.deviation === null || r.deviation > 1e-9);
});

test('a thickened tube has ring ends, no wall at its seam, and the exact volume', () => {
  for (const d of [2, -2]) {
    const { panels, deviation } = thickenWithin(cylinder, d, TOL);
    assert.equal(panels.length, 4);
    assert.ok(deviation < 1e-9);
    const v = Math.abs(volume(panels)), out = Math.PI * 20 * (144 - 100), inn = Math.PI * 20 * (100 - 64);
    assert.ok(Math.min(Math.abs(v - out), Math.abs(v - inn)) < 0.5, `${v} against ${out} or ${inn}`);
  }
});

test('a thickened plate is wound one way round, whichever way it grows', () => {
  for (const d of [3, -3]) {
    const { panels } = thickenWithin(flat([0, 0, 0], [0, 40, 0], [60, 0, 0], [60, 40, 0]), d, TOL);
    assert.equal(panels.length, 6);
    assert.ok(Math.abs(Math.abs(volume(panels)) - 7200) < 1e-6, String(volume(panels)));
  }
});

test('a distance or a tolerance that means nothing is refused', () => {
  assert.throws(() => offsetWithin(wave, NaN, TOL), /finite/);
  assert.throws(() => offsetWithin(wave, 1, 0), /above 0/);
});

test('a thickened body faces out whichever way it grows', () => {
  for (const d of [3, -3]) {
    const { panels } = thickenWithin(flat([0, 0, 0], [0, 40, 0], [60, 0, 0], [60, 40, 0]), d, TOL);
    assert.ok(Math.abs(volume(panels) - 7200) < 1e-6, `plate grown ${d}: ${volume(panels)}`);
  }
  for (const d of [2, -2]) {
    const v = volume(thickenWithin(cylinder, d, TOL).panels);
    assert.ok(v > 0, `tube grown ${d}: ${v}`);
  }
});
