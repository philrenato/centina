// Shells of closed solids of any faces: exact volumes where they are known, one
// wall everywhere, and a refusal that names its place.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { shellFaces, extendSurface } from '../kernel/solidshell.mjs';
import { solidBoolean, bodyVolume } from '../kernel/solidbool.mjs';
import { revolve, makeCircle, extrude } from '../kernel/primitives.mjs';
import { globalCurveInterp } from '../kernel/interpolate.mjs';
import { surfacePoint, surfacePointAndPartials, closestPointOnSurface } from '../kernel/surface.mjs';
import { planarCaps } from '../kernel/planarcaps.mjs';
import { pointInUVPolygon, trivialTrimLoop } from '../kernel/trim.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';

const PI = Math.PI, X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];
const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
const solid = (faces, n) => ({ faces, triangles: faces.flatMap((f) => tessellateTrimmedSurface(f.srf, f.trimLoop ?? trivialTrimLoop(f.srf), n, n, f.trimHoles ?? []).map((t) => t.map((v) => v.position))) });
// A prism on a polygon in XY from z0 to z1: floor, lid, then one wall per side.
function prism(pts, z0, z1) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const flat = (z) => ({ srf: quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]), trimLoop: pts.map((p) => [(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)]) });
  return solid([flat(z0), flat(z1), ...pts.map((p, i) => { const q = pts[(i + 1) % pts.length]; return { srf: quad([...p, z0], [...q, z0], [...q, z1], [...p, z1]) }; })], 1);
}
const box = (l, h) => prism([[l[0], l[1]], [h[0], l[1]], [h[0], h[1]], [l[0], h[1]]], l[2], h[2]);
const ring = (n) => Array.from({ length: n }, (_, i) => [0.5 + 0.5 * Math.cos(2 * i * PI / n), 0.5 + 0.5 * Math.sin(2 * i * PI / n)]);
function rod(c, x, y, ax, r, h) {
  const cap = (t) => { const at = (i, j) => c.map((v, k) => v + ax[k] * t + x[k] * r * i + y[k] * r * j); return { srf: quad(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)), trimLoop: ring(256) }; };
  return solid([cap(0), cap(h), { srf: extrude(makeCircle(c, x, y, r), ax, h) }], 48);
}
// A lone face and the flat faces that close it.
const capped = (srf) => { const open = solid([{ srf }], 64), c = planarCaps(open); assert.equal(c.skipped.length + c.loose, 0); return solid([{ srf }, ...c.caps], 64); };
const asSolid = (r) => solid(r.fragments.map((f) => ({ srf: f.srf, trimLoop: f.outer, trimHoles: f.holes })), 12);
const faceAt = (s, p) => s.faces.findIndex((f) => { const c = closestPointOnSurface(f.srf, p); return c.distance < 1e-6 && (!f.trimLoop || pointInUVPolygon(f.trimLoop, c.u, c.v) === 'inside'); });

// The nearest outside face from points spread over every inside face.
function walls(r) {
  const outer = r.faces.filter((f) => f.role === 'outer'), out = [];
  for (const f of r.faces) if (f.role === 'inner') for (let a = 1; a < 8; a++) for (let b = 1; b < 8; b++) {
    const s = f.srf, u = s.knotsU[0] + (s.knotsU.at(-1) - s.knotsU[0]) * a / 8, v = s.knotsV[0] + (s.knotsV.at(-1) - s.knotsV[0]) * b / 8;
    if (pointInUVPolygon(f.outer, u, v) !== 'inside' || f.holes.some((h) => pointInUVPolygon(h, u, v) === 'inside')) continue;
    const p = surfacePoint(s, u, v);
    out.push(Math.min(...outer.map((g) => { const c = closestPointOnSurface(g.srf, p); return !g.outer || (pointInUVPolygon(g.outer, c.u, c.v) !== 'outside' && !g.holes.some((h) => pointInUVPolygon(h, c.u, c.v) === 'inside')) ? c.distance : Infinity; })));
  }
  return out;
}
function good(s, open, wall, want, tol = 1e-9, even = 1e-6) {
  const r = shellFaces(s, open, wall);
  assert.ok(r.ok, `${r.kind}: ${r.reason}`);
  assert.equal(r.stats.nakedEdgeCount, 0);
  if (want != null) assert.ok(Math.abs(r.volume - want) <= tol * want, `volume ${r.volume}, not ${want}`);
  const w = walls(r);
  assert.ok(w.length > 8, 'walls were measured');
  // Behind an inner corner the wall is thicker than itself, nowhere thinner.
  const far = w.filter((x) => x - wall > even).length / w.length;
  assert.ok(Math.min(...w) >= wall - even && far < 0.1, `wall runs ${Math.min(...w)} to ${Math.max(...w)}, ${(far * 100).toFixed(1)}% of it thicker, not ${wall}`);
  return r;
}
const bad = (s, open, wall, kind) => { const r = shellFaces(s, open, wall); assert.equal(r.ok, false); assert.equal(r.kind, kind, r.reason); return r; };

test('a box with its lid off', () => { good(box([0, 0, 0], [40, 30, 20]), [1], 2, 24000 - 36 * 26 * 18); });
test('a box closed all round keeps its cavity', () => { const r = good(box([0, 0, 0], [40, 30, 20]), [], 2, 24000 - 36 * 26 * 16); assert.equal(r.stats.shellCount, 2); });
test('a box with two open sides that share an edge', () => {
  const s = box([0, 0, 0], [40, 30, 20]), front = faceAt(s, [20, 0, 10]);
  good(s, [1, front], 2, 24000 - 36 * 28 * 18);
});
test('a box open at both ends is a tube', () => { good(box([0, 0, 0], [40, 30, 20]), [0, 1], 2, 24000 - 36 * 26 * 20); });

const L = [[0, 0], [60, 0], [60, 8], [8, 8], [8, 40], [0, 40]];
test('an L bracket, its wall carried on into the inner corner', () => {
  const s = prism(L, 0, 30), inside = (z) => (56 * 4 + 4 * 32) * z;   // x 2..58 by y 2..6, then x 2..6 by y 6..38
  good(s, [1], 2, (60 * 8 + 8 * 32) * 30 - inside(28));
  good(s, [], 2, (60 * 8 + 8 * 32) * 30 - inside(26));
});
test('a box with a round boss on it', () => {
  const u = solidBoolean(box([0, 0, 0], [60, 40, 20]), rod([30, 20, 10], X, Y, Z, 8, 25), 'union'); assert.ok(u.ok, u.reason);
  const s = asSolid(u), floor = faceAt(s, [5, 5, 0]);
  good(s, [floor], 2, 48000 + PI * 64 * 15 - (56 * 36 * 18 + PI * 36 * 15), 2e-4, 2e-3);
});
test('a box with a hole through it keeps a wall round the hole', () => {
  const d = solidBoolean(box([0, 0, 0], [60, 40, 20]), rod([30, 20, -5], X, Y, Z, 5, 30), 'difference'); assert.ok(d.ok, d.reason);
  const s = asSolid(d);
  good(s, [faceAt(s, [5, 5, 20])], 2, 48000 - PI * 25 * 20 - (56 * 36 - PI * 49) * 18, 2e-4, 2e-3);
});
test('a cylinder open at the top, and at both ends', () => {
  const s = rod([0, 0, 0], X, Y, Z, 20, 50);
  good(s, [1], 2, PI * (400 * 50 - 324 * 48), 2e-4, 2e-3);
  good(s, [0, 1], 2, PI * 76 * 50, 2e-3, 2e-3);
});
// A lathed vase, its neck narrower than its belly, capped flat at the top.
const vase = () => capped(revolve(globalCurveInterp([[0, 0, 0], [22, 0, 0], [32, 0, 20], [28, 0, 50], [16, 0, 80], [22, 0, 100]], 3), [0, 0, 0], Z, 0, 2 * PI));
test('a lone surface closes at each flat rim', () => {
  const tube = capped(extrude(makeCircle([0, 0, 0], X, Y, 5), Z, 10)); assert.equal(tube.faces.length, 3);
  assert.ok(Math.abs(bodyVolume(tube).volume - PI * 250) < 1e-2 * PI * 250);
  assert.equal(vase().faces.length, 2);
  const c = globalCurveInterp([[10, 0, 0], [0, 10, 3], [-10, 0, 0], [0, -10, 3], [10, 0, 0]], 3), bent = planarCaps(solid([{ srf: extrude(c, Z, 10) }], 32));
  assert.equal(bent.caps.length, 0); assert.equal(bent.skipped.length, 2); assert.ok(bent.skipped[0].off > 0.5);
});
test('a vase open at the top has one wall from lip to foot', () => { const r = good(vase(), [1], 2, null, 0, 4e-3); assert.ok(r.volume > 20000); });

test('a round tighter than the wall gives way to the two faces it joins', () => {
  const s = solid(JSON.parse(readFileSync(new URL('./fixtures/boolean-operands.json', import.meta.url), 'utf8')).box_fillet.faces, 16);   // 40 mm, rounded 4 mm
  const whole = bodyVolume(s).volume;
  for (const [t, want] of [[5, whole - 30 ** 3], [6, whole - 28 ** 3]]) { const r = shellFaces(s, [], t); assert.ok(r.ok, r.reason); assert.ok(Math.abs(r.volume - want) < 1e-6 * want, `${r.volume}, not ${want}`); }
  const r = shellFaces(s, [], 2); assert.ok(r.ok, r.reason);   // and a wider one keeps a round of its own
  assert.ok(r.faces.filter((f) => f.role === 'inner').length === 26);
  const round = (a, q) => { const b = a - 2 * q; return b ** 3 + 6 * b * b * q + 3 * PI * q * q * b + 4 / 3 * PI * q ** 3; };
  assert.ok(Math.abs(r.volume - (round(40, 4) - round(36, 2))) < 1e-4 * r.volume, `${r.volume}`);
});

test('a wall the solid cannot hold is refused', () => {
  bad(box([0, 0, 0], [40, 30, 3]), [1], 4, 'thick'); bad(box([0, 0, 0], [40, 30, 20]), [1], 16, 'thick'); bad(rod([0, 0, 0], X, Y, Z, 5, 20), [1], 6, 'thick');
  // a hole too near the side: its tube would stand in the wall
  const d = solidBoolean(box([0, 0, 0], [60, 40, 20]), rod([6, 20, -5], X, Y, Z, 3, 30), 'difference'), s = asSolid(d);
  const r = bad(s, [faceAt(s, [30, 5, 20])], 2, 'thick'); assert.equal(r.points.length, 1);
  bad(box([0, 0, 0], [40, 30, 20]), [0, 1, 2, 3, 4, 5], 2, 'thick');
});
test('an open body is refused with its edges', () => { const b = box([0, 0, 0], [10, 10, 10]); const r = bad({ ...b, faces: b.faces.slice(1) }, [], 1, 'open'); assert.equal(r.edges.length, 4); });

test('the volume of a solid, however its faces are wound', () => {
  const b = box([0, 0, 0], [40, 30, 20]); assert.ok(Math.abs(bodyVolume(b).volume - 24000) < 1e-6);
  const turned = { ...b, faces: b.faces.map((f, i) => (i % 2 ? { ...f, srf: { ...f.srf, ctrlNet: f.srf.ctrlNet.slice().reverse() }, trimLoop: f.trimLoop && f.trimLoop.map(([u, v]) => [1 - u, v]) } : f)) };
  assert.ok(Math.abs(bodyVolume(turned).volume - 24000) < 1e-6);
  assert.equal(bodyVolume({ ...b, faces: b.faces.slice(1) }).volume, null);
});
test('a surface carried on past its border lies on itself', () => {
  const s = extrude(makeCircle([0, 0, 0], X, Y, 5), Z, 10), e = extendSurface(s, { u0: 0, u1: 0, v0: 0.3, v1: 0.5 });
  assert.ok(Math.abs(surfacePoint(e, 0.2, -0.3)[2] + 3) < 1e-9 && Math.abs(surfacePoint(e, 0.2, 1.5)[2] - 15) < 1e-9);
  const q = { ...s, knotsU: s.knotsU };   // and an arc goes on round its own circle
  const arc = extendSurface({ degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[5, 0, 0, 1], [5, 0, 1, 1]], [[5, 5, 0, Math.SQRT1_2], [5, 5, 1, Math.SQRT1_2]], [[0, 5, 0, 1], [0, 5, 1, 1]]] }, { u0: 0.2, u1: 0.2, v0: 0, v1: 0 });
  for (const u of [-0.2, 0, 0.5, 1, 1.2]) { const p = surfacePoint(arc, u, 0.5); assert.ok(Math.abs(Math.hypot(p[0], p[1]) - 5) < 1e-9); }
  assert.ok(q && surfacePointAndPartials(e, 0.1, 1.2));
});

test('an opening that names no face is refused, not shelled shut', () => {
  const s = box([0, 0, 0], [40, 30, 20]);
  for (const open of [[99], [-1], [1.5], ['1']]) {
    const r = shellFaces(s, open, 2);
    assert.equal(r.ok, false, `${JSON.stringify(open)} shelled`);
    assert.match(r.reason, /not one of its faces/);
  }
  assert.ok(shellFaces(s, [1], 2).ok);
});
