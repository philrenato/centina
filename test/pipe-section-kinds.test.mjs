import test from 'node:test';
import assert from 'node:assert/strict';
import { pipeSectionCurve, pipeSectionRatio, pipeSectionReachPerRadius, pipeSectionInner, pipeSectionRing, pipeSectionFrameOpts, pipeSectionCapSurface, pipeDomeMeridian, pipeSectionMeanRadius, PIPE_SECTION_ALMOND_RATIO, PIPE_SECTION_KIND_PARAMS } from '../kernel/pipesection.mjs';
import { sweep1Rigid, ratioAtT } from '../kernel/sweep.mjs';
import { subdPipeCage } from '../kernel/subdpipe.mjs';
import { curvePoint, curvePointAndTangent } from '../kernel/curve.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import { globalCurveInterp } from '../kernel/interpolate.mjs';

const samples = (crv, n = 2000) => { const a = crv.knots[0], b = crv.knots[crv.knots.length - 1]; return Array.from({ length: n }, (_, i) => curvePoint(crv, a + ((b - a) * i) / n)); };
const area = (pts) => { let s = 0; for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) s += pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1]; return s / 2; };
const extents = (pts) => { const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]); return { w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) }; };
const unit2 = (v) => { const l = Math.hypot(v[0], v[1]); return [v[0] / l, v[1] / l]; };
// The tangent just before and just after parameter u.
const turnAt = (crv, u, eps = 1e-7) => {
  const a = unit2(curvePointAndTangent(crv, u - eps).tangent), b = unit2(curvePointAndTangent(crv, u + eps).tangent);
  return Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1])));
};
const seamTurn = (crv) => {
  const a = unit2(curvePointAndTangent(crv, crv.knots[crv.knots.length - 1]).tangent), b = unit2(curvePointAndTangent(crv, crv.knots[0]).tangent);
  return Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1])));
};
const interiorKnots = (crv) => [...new Set(crv.knots.filter((k) => k > crv.knots[0] && k < crv.knots[crv.knots.length - 1]))];

const KINDS = [
  { kind: 'oval', ratio: 0.5 }, { kind: 'oval', ratio: 1 },
  { kind: 'rect', ratio: 0.5, softness: 0 }, { kind: 'rect', ratio: 0.6, softness: 0.3 }, { kind: 'rect', ratio: 1, softness: 1 },
  { kind: 'triangle', softness: 0 }, { kind: 'triangle', softness: 0.4 }, { kind: 'triangle', softness: 1 },
  { kind: 'almond', ratio: 0.394 }, { kind: 'almond', ratio: 0.8 },
];

test('every new kind is closed, counter-clockwise and has the area of the round section of its radius', () => {
  for (const spec of KINDS) {
    const r = 5, crv = pipeSectionCurve(spec, r), pts = samples(crv, 6000);
    const s = curvePoint(crv, crv.knots[0]), e = curvePoint(crv, crv.knots[crv.knots.length - 1]);
    assert.ok(Math.hypot(s[0] - e[0], s[1] - e[1]) < 1e-12, `${JSON.stringify(spec)} closed`);
    assert.ok(crv.ctrlPts.every((q) => q[2] === 0 && q.every(Number.isFinite)), `${JSON.stringify(spec)} planar, finite`);
    const A = area(pts);
    assert.ok(Math.abs(A - Math.PI * r * r) / (Math.PI * r * r) < 2e-4, `${JSON.stringify(spec)} area ${A} vs ${Math.PI * r * r}`);
  }
});

test('ratio is width : length exactly for oval, rect and almond; the long axis is x', () => {
  for (const spec of KINDS.filter((k) => k.ratio != null)) {
    const { w, h } = extents(samples(pipeSectionCurve(spec, 4), 8000));
    assert.ok(Math.abs(h / w - spec.ratio) < 1e-4, `${JSON.stringify(spec)} ${h / w}`);
  }
  assert.equal(pipeSectionRatio({ kind: 'oval', ratio: 0.01 }), 0.15, 'clamped to the minimum');
  assert.equal(pipeSectionRatio({ kind: 'triangle', ratio: 0.5 }), 1, 'a kind without a ratio reads 1');
  assert.ok(Math.abs(PIPE_SECTION_ALMOND_RATIO - 0.3937) < 1e-4);
  assert.deepEqual(PIPE_SECTION_KIND_PARAMS.rect, ['ratio', 'softness']);
});

test('the oval is the exact ellipse', () => {
  const q = 0.4, r = 3, a = r / Math.sqrt(q), b = r * Math.sqrt(q), crv = pipeSectionCurve({ kind: 'oval', ratio: q }, r);
  for (const p of samples(crv, 500)) assert.ok(Math.abs((p[0] / a) ** 2 + (p[1] / b) ** 2 - 1) < 1e-12);
});

test('softness 0 leaves sharp corners on the rectangle and triangle; above 0 every join is tangent, and 1 is a circle', () => {
  const sharp = pipeSectionCurve({ kind: 'rect', ratio: 0.5, softness: 0 }, 5);
  const corners = interiorKnots(sharp).filter((u) => turnAt(sharp, u) > 1.5);
  assert.equal(corners.length, 4, 'four right-angle corners');
  const sharpTri = pipeSectionCurve({ kind: 'triangle', softness: 0 }, 5);
  assert.equal(interiorKnots(sharpTri).filter((u) => turnAt(sharpTri, u) > 2).length, 3, 'three 120-degree turns');
  for (const spec of [{ kind: 'rect', ratio: 0.5, softness: 0.05 }, { kind: 'rect', ratio: 0.7, softness: 0.5 }, { kind: 'triangle', softness: 0.05 }, { kind: 'triangle', softness: 0.6 }, { kind: 'oval', ratio: 0.3 }, { kind: 'almond', ratio: 0.5 }]) {
    const crv = pipeSectionCurve(spec, 5);
    for (const u of interiorKnots(crv)) assert.ok(turnAt(crv, u) < 1e-5, `${JSON.stringify(spec)} kink ${turnAt(crv, u)} at ${u}`);
    assert.ok(seamTurn(crv) < 1e-6, `${JSON.stringify(spec)} seam ${seamTurn(crv)}`);
  }
  for (const spec of [{ kind: 'triangle', softness: 1 }, { kind: 'rect', ratio: 1, softness: 1 }]) {
    for (const p of samples(pipeSectionCurve(spec, 5), 400)) assert.ok(Math.abs(Math.hypot(p[0], p[1]) - 5) < 1e-9, `${JSON.stringify(spec)} is the circle of its radius`);
  }
});

test('softness rounds the corner: the rectangle reaches its corner only when sharp', () => {
  // The farthest point over the half-diagonal of the bounding box: 1 only at a sharp corner.
  const cornerShare = (s) => {
    const pts = samples(pipeSectionCurve({ kind: 'rect', ratio: 0.5, softness: s }, 5), 4000), { w, h } = extents(pts);
    return Math.max(...pts.map((p) => Math.hypot(p[0], p[1]))) / Math.hypot(w / 2, h / 2);
  };
  const c0 = cornerShare(0), c3 = cornerShare(0.3), c6 = cornerShare(0.6);
  assert.ok(Math.abs(c0 - 1) < 1e-9, `sharp reaches its corner (${c0})`);
  assert.ok(c0 > c3 && c3 > c6, `${c0} ${c3} ${c6}`);
  assert.ok(Math.abs(pipeSectionReachPerRadius({ kind: 'rect', ratio: 0.5, softness: 0 }) * 5 - Math.max(...samples(pipeSectionCurve({ kind: 'rect', ratio: 0.5, softness: 0 }, 5)).map((p) => Math.hypot(p[0], p[1])))) < 1e-9);
});

test('an offset inner wall (lobes, oval, almond) lies inside the outer one', () => {
  for (const spec of [{ kind: 'lobes', lobes: 3, depth: 0.25 }, { kind: 'oval', ratio: 0.6 }, { kind: 'almond', ratio: 0.5 }]) {
    const outer = pipeSectionCurve(spec, 5), inner = pipeSectionInner(outer, spec, 5, 0.5);
    const shrink = Math.sqrt(area(samples(inner)) / area(samples(outer)));
    assert.ok(shrink < 0.95 && shrink > 0.8, `${JSON.stringify(spec)} ${shrink}`);
  }
});

test('a thick rectangle or triangle wall is even: the inner wall is the exact offset with the same control structure', () => {
  for (const spec of [{ kind: 'rect', ratio: 0.6, softness: 0.5 }, { kind: 'rect', ratio: 0.5, softness: 0 }, { kind: 'triangle', softness: 0.5 }, { kind: 'triangle', softness: 0 }, { kind: 'rect', ratio: 0.8, softness: 0.1 }]) {
    const r = 6, w = 1, outer = pipeSectionCurve(spec, r), inner = pipeSectionInner(outer, spec, r, w);
    assert.equal(inner.ctrlPts.length, outer.ctrlPts.length, `${JSON.stringify(spec)} same structure`);
    const op = samples(outer, 3000);
    for (const q of samples(inner, 150)) {
      const d = Math.min(...op.map((p) => Math.hypot(p[0] - q[0], p[1] - q[1])));
      assert.ok(Math.abs(d - w) < 0.01, `${JSON.stringify(spec)} wall ${d}`);
    }
  }
});

test('caps and walls work on every kind: a dome from the section closes on its center, a thick wall offsets inward', () => {
  for (const spec of KINDS) {
    const crv = pipeSectionCurve(spec, 4), frame = { origin: [0, 0, 0], xAxis: [1, 0, 0], yAxis: [0, 1, 0], zAxis: [0, 0, 1] };
    const h = pipeSectionMeanRadius(crv);
    const cap = pipeSectionCapSurface(frame, crv, null, pipeDomeMeridian(h), [0, 0, 1]);
    const top = surfacePoint(cap, cap.knotsU[0], cap.knotsV[cap.knotsV.length - 1]);
    assert.ok(Math.hypot(top[0], top[1], top[2] - h) < 1e-9, `${JSON.stringify(spec)} pole`);
    const rim = surfacePoint(cap, (cap.knotsU[0] + cap.knotsU[cap.knotsU.length - 1]) / 3, cap.knotsV[0]);
    const onSection = curvePoint(crv, (crv.knots[0] + crv.knots[crv.knots.length - 1]) / 3);
    assert.ok(Math.hypot(rim[0] - onSection[0], rim[1] - onSection[1], rim[2]) < 1e-9, `${JSON.stringify(spec)} rim on the section`);
    const inner = pipeSectionInner(crv, spec, 4, 0.5);
    assert.ok(inner.ctrlPts.flat().every(Number.isFinite), `${JSON.stringify(spec)} inner finite`);
    assert.ok(area(samples(inner, 2000)) < area(samples(crv, 2000)), `${JSON.stringify(spec)} inner smaller`);
    assert.equal(pipeSectionFrameOpts(spec).transport, 'rmf');
    assert.ok(pipeSectionRing(crv, 10).every((p) => p.every(Number.isFinite)));
  }
});

test('ratio points change the section along the pipe, keeping its area; none builds bit-identically', () => {
  const r = 5;
  const line = { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[0, 0, 0, 1], [0, 0, 100, 1]] };
  const curved = globalCurveInterp([[0, 0, 0], [30, 10, 20], [60, 0, 40], [90, 20, 30]], 3);
  for (const rail of [line, curved]) {
    const circle = pipeSectionCurve({ kind: 'round' }, r);
    const plain = sweep1Rigid(rail, circle, null);
    for (const none of [{}, { ratioPoints: [] }, { ratioPoints: null }, { ratioPoints: [{ t: 0.5, ratio: NaN }] }]) {
      assert.deepEqual(sweep1Rigid(rail, circle, none), plain, `${JSON.stringify(none)} is bit-identical`);
    }
    const withRadius = sweep1Rigid(rail, circle, { radiusPoints: [{ t: 0, radius: 5 }, { t: 1, radius: 7 }], baseRadius: 5 });
    assert.deepEqual(sweep1Rigid(rail, circle, { radiusPoints: [{ t: 0, radius: 5 }, { t: 1, radius: 7 }], baseRadius: 5, ratioPoints: [] }), withRadius);
    const srf = sweep1Rigid(rail, circle, { ratioPoints: [{ t: 0, ratio: 1 }, { t: 1, ratio: 0.25 }] });
    const ring = (v) => {
      const pts = Array.from({ length: 720 }, (_, i) => surfacePoint(srf, srf.knotsU[0] + ((srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0]) * i) / 720, v));
      const f = srf.frames[v === srf.knotsV[0] ? 0 : srf.frames.length - 1];
      return pts.map((p) => { const d = [p[0] - f.origin[0], p[1] - f.origin[1], p[2] - f.origin[2]]; return [d[0] * f.xAxis[0] + d[1] * f.xAxis[1] + d[2] * f.xAxis[2], d[0] * f.yAxis[0] + d[1] * f.yAxis[1] + d[2] * f.yAxis[2]]; });
    };
    const start = ring(srf.knotsV[0]), end = ring(srf.knotsV[srf.knotsV.length - 1]);
    const es = extents(start), ee = extents(end);
    assert.ok(Math.abs(es.h / es.w - 1) < 1e-3, `start ratio ${es.h / es.w}`);
    assert.ok(Math.abs(ee.h / ee.w - 0.25) < 1e-3, `end ratio ${ee.h / ee.w}`);
    assert.ok(Math.abs(Math.abs(area(end)) - Math.PI * r * r) / (Math.PI * r * r) < 1e-3, `end area ${area(end)}`);
  }
  assert.equal(ratioAtT([{ t: 0, ratio: 1 }, { t: 1, ratio: 0.5 }], 0.5), 0.75);
  assert.equal(ratioAtT([], 0.5), null);
});

test('a ratio along an oval is relative to the ratio it was built at', () => {
  const line = { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[0, 0, 0, 1], [0, 0, 100, 1]] };
  const oval = pipeSectionCurve({ kind: 'oval', ratio: 0.5 }, 5);
  const srf = sweep1Rigid(line, oval, { ratioPoints: [{ t: 0, ratio: 0.5 }, { t: 1, ratio: 1 }], baseRatio: 0.5 }, { transport: 'rmf' });
  const start = srf.ctrlNet.map((row) => row[0]), end = srf.ctrlNet.map((row) => row[row.length - 1]);
  const ext = (pts, f) => extents(pts.map((p) => [p[0] - f.origin[0], p[1] - f.origin[1]]));
  const s = ext(start, srf.frames[0]), e = ext(end, srf.frames[srf.frames.length - 1]);
  assert.ok(Math.abs(Math.min(s.w, s.h) / Math.max(s.w, s.h) - 0.5) < 1e-9, 'the start is the oval as built');
  assert.ok(Math.abs(e.w / e.h - 1) < 1e-9, 'the end is round');
});

test('a SuperB cage takes the ratio along its rail; without it the cage is unchanged', () => {
  const rail = globalCurveInterp([[0, 0, 0], [40, 0, 10], [80, 0, 0]], 2);
  const plain = subdPipeCage(rail, { radius: 4, segments: 6, facets: 8 });
  assert.deepEqual(subdPipeCage(rail, { radius: 4, segments: 6, facets: 8, ratioPoints: [] }).vertices, plain.vertices);
  const squashed = subdPipeCage(rail, { radius: 4, segments: 6, facets: 8, ratioPoints: [{ t: 0, ratio: 1 }, { t: 1, ratio: 0.25 }] });
  const lastRing = squashed.vertices.slice(-8), firstRing = squashed.vertices.slice(0, 8);
  const spread = (ring) => { const c = ring.reduce((s, p) => [s[0] + p[0] / 8, s[1] + p[1] / 8, s[2] + p[2] / 8], [0, 0, 0]); const d = ring.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])); return Math.max(...d) / Math.min(...d); };
  assert.ok(Math.abs(spread(firstRing) - 1) < 1e-9, 'the first ring is round');
  assert.ok(Math.abs(spread(lastRing) - 4) < 1e-6, `the last ring is 4:1 (${spread(lastRing)})`);
});
