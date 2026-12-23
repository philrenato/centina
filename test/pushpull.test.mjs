import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';
import { pushFace, analyzePushFace } from '../kernel/pushpull.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import { surfacePlane, surfaceCylinder } from '../kernel/faceflux.mjs';

const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...b, 1]], [[...d, 1], [...c, 1]]] });
// a box 20 x 20 x 20 centred on the origin: six faces, twelve triangles
function box() {
  const P = (x, y, z) => [x * 10, y * 10, z * 10];
  const faces = [
    quad(P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1)), quad(P(-1, -1, -1), P(1, -1, -1), P(1, 1, -1), P(-1, 1, -1)),
    quad(P(1, -1, -1), P(1, 1, -1), P(1, 1, 1), P(1, -1, 1)), quad(P(-1, -1, -1), P(-1, 1, -1), P(-1, 1, 1), P(-1, -1, 1)),
    quad(P(-1, 1, -1), P(1, 1, -1), P(1, 1, 1), P(-1, 1, 1)), quad(P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1)),
  ].map((srf) => ({ srf }));
  const tris = [];
  for (const { srf } of faces) { const g = (u, v) => surfacePoint(srf, u, v); tris.push([g(0, 0), g(1, 0), g(1, 1)], [g(0, 0), g(1, 1), g(0, 1)]); }
  return { faces, tris };
}
const bounds = (faces) => { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const f of faces) for (const r of f.srf.ctrlNet) for (const p of r) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); } return [lo, hi]; };

test('a box top pulled out and pushed in keeps one closed box', () => {
  const { faces, tris } = box();
  const up = pushFace(faces, tris, 0, 10);
  assert.ok(up.ok);
  assert.deepEqual(bounds(up.faces).map((b) => b.map((x) => Math.round(x * 1e9) / 1e9)), [[-10, -10, -10], [10, 10, 20]]);
  const dn = pushFace(faces, tris, 0, -5);
  assert.equal(bounds(dn.faces)[1][2], 5);
});

test('a push through the whole body is refused with the limit, one short of it builds', () => {
  const { faces, tris } = box();
  const bad = pushFace(faces, tris, 0, -25);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(Math.round(bad.limit), 20);
  assert.ok(pushFace(faces, tris, 0, -19).ok);
});

test('a curved face has nothing to push along', () => {
  const { faces, tris } = box();
  faces[0].srf.ctrlNet[1][1][2] += 3;
  assert.equal(analyzePushFace(faces, tris, 0).kind, 'curved');
});

import { pushVolumeChange } from '../kernel/pushpull.mjs';

// A convex prism: the polygon `poly` (x, y) in the plane z = 0 extruded to z = h. Sides are untrimmed
// quads, the two caps flat trimmed patches. Face 0..n-1 are sides, n and n+1 the caps.
function prism(poly, h) {
  const n = poly.length, faces = [];
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n];
    faces.push({ srf: quad([a[0], a[1], 0], [b[0], b[1], 0], [b[0], b[1], h], [a[0], a[1], h]) });
  }
  const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  for (const z of [0, h]) {
    faces.push({
      srf: quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]),
      trimLoop: poly.map(([x, y]) => [(y - y0) / (y1 - y0), (x - x0) / (x1 - x0)]),
      trimHoles: [],
    });
  }
  return faces;
}
// The triangles of a convex solid's faces, and its volume by the divergence theorem with each triangle turned outward.
function measure(faces) {
  const tris = [];
  for (const f of faces) {
    const { srf } = f, g = (u, v) => surfacePoint(srf, u, v);
    if (f.trimLoop) { const pts = f.trimLoop.map(([u, v]) => g(u, v)); for (let k = 1; k + 1 < pts.length; k++) tris.push([pts[0], pts[k], pts[k + 1]]); }
    else tris.push([g(0, 0), g(1, 0), g(1, 1)], [g(0, 0), g(1, 1), g(0, 1)]);
  }
  const c = [0, 0, 0]; let cnt = 0;
  for (const t of tris) for (const p of t) { for (let k = 0; k < 3; k++) c[k] += p[k]; cnt++; }
  for (let k = 0; k < 3; k++) c[k] /= cnt;
  let vol = 0;
  const out = tris.map(([a, b, d]) => {
    const n = [(b[1] - a[1]) * (d[2] - a[2]) - (b[2] - a[2]) * (d[1] - a[1]), (b[2] - a[2]) * (d[0] - a[0]) - (b[0] - a[0]) * (d[2] - a[2]), (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])];
    const flip = n[0] * (a[0] - c[0]) + n[1] * (a[1] - c[1]) + n[2] * (a[2] - c[2]) < 0;
    const t = flip ? [a, d, b] : [a, b, d];
    const [p, q, r] = t;
    vol += (p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6;
    return t;
  });
  return { tris: out, volume: vol };
}
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));

test('a prism side pushed out re-intersects both slanted neighbours: exact volume', () => {
  const tri = [[0, 0], [20, 0], [10, 20]];
  const faces = prism(tri, 10), { tris, volume } = measure(faces);
  assert.ok(near(volume, 2000));
  for (const d of [5, -5]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const want = 10 * (20 + d) ** 2 / 2;
    assert.ok(near(measure(r.faces).volume, want), `${measure(r.faces).volume} vs ${want}`);
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), want - 2000));
    assert.equal(r.faces.length, 5);
  }
});

test('a prism side stops where it would vanish', () => {
  const faces = prism([[0, 0], [20, 0], [10, 20]], 10), { tris } = measure(faces);
  const bad = pushFace(faces, tris, 0, -20);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 20, 1e-6));
  assert.ok(pushFace(faces, tris, 0, -19).ok);
});

test('a chamfered box top: out and in exactly, refused where the chamfer ends', () => {
  // profile in x, y with the chamfer on the (20,15)-(15,20) corner, extruded 20 along z
  const faces = prism([[0, 0], [20, 0], [20, 15], [15, 20], [0, 20]], 20), { tris, volume } = measure(faces);
  assert.ok(near(volume, 387.5 * 20));
  const top = 3;                      // the side from (15,20) to (0,20)
  for (const [d, area] of [[5, 387.5 + 75 - 12.5], [-4, 387.5 - 60 - 8], [-2, 387.5 - 30 - 2]]) {
    const r = pushFace(faces, tris, top, d);
    assert.ok(r.ok, r.reason);
    assert.ok(near(measure(r.faces).volume, area * 20, 1e-9), `${d}: ${measure(r.faces).volume} vs ${area * 20}`);
  }
  const bad = pushFace(faces, tris, top, -5);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 5, 1e-6));
});

test('two opposite faces of a box move together, and meet in the middle at most', () => {
  const { faces, tris } = box();
  const r = pushFace(faces, tris, [2, 3], 5);
  assert.ok(r.ok);
  assert.deepEqual(bounds(r.faces).map((b) => b.map((x) => Math.round(x * 1e9) / 1e9)), [[-15, -10, -10], [15, 10, 10]]);
  assert.ok(near(pushVolumeChange(faces, r.analysis, 5), 5 * 400 * 2));
  assert.ok(pushFace(faces, tris, [2, 3], -9).ok);
  const bad = pushFace(faces, tris, [2, 3], -10);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 10, 1e-6));
});

test('two faces that share an edge offset together, one face listed twice is one push', () => {
  const { faces, tris } = box();
  const both = pushFace(faces, tris, [0, 2], 5);
  assert.ok(both.ok, both.reason);
  assert.deepEqual(bounds(both.faces).map((b) => b.map((x) => Math.round(x * 1e9) / 1e9)), [[-10, -10, -10], [15, 10, 15]]);
  assert.ok(near(pushVolumeChange(faces, both.analysis, 5), 25 * 20 * 25 - 8000));
  const all = pushFace(faces, tris, [0, 1, 2, 3, 4, 5], -4);
  assert.ok(all.ok, all.reason);
  assert.deepEqual(bounds(all.faces).map((b) => b.map((x) => Math.round(x * 1e9) / 1e9)), [[-6, -6, -6], [6, 6, 6]]);
  assert.ok(near(pushVolumeChange(faces, all.analysis, -4), 12 ** 3 - 8000));
  const once = pushFace(faces, tris, [0, 0], 5);
  assert.ok(once.ok);
  assert.equal(bounds(once.faces)[1][2], 15);
});

test('two slanted sides of a prism that share an edge offset together: exact volume', () => {
  const poly = [[0, 0], [20, 0], [20, 15], [15, 20], [0, 20]], faces = prism(poly, 20), { tris, volume } = measure(faces);
  const d = 3, r = pushFace(faces, tris, [1, 2], d);
  assert.ok(r.ok, r.reason);
  // the right side at x = 20 + d, the chamfer x + y = 35 + d * sqrt 2: they meet at y = 35 + d*sqrt2 - 20 - d
  const x = 20 + d, c = 35 + d * Math.SQRT2, section = x * 20 - (x + 20 - c) ** 2 / 2;
  assert.ok(near(measure(r.faces).volume, section * 20), `${measure(r.faces).volume} vs ${section * 20}`);
  assert.ok(near(pushVolumeChange(faces, r.analysis, d), section * 20 - volume));
});

test('both treads of a stair move together, the riser between them follows whole', () => {
  const faces = prism([[0, 0], [30, 0], [30, 10], [20, 10], [20, 20], [0, 20]], 10);
  const tris = [];
  for (const f of faces) {
    const g = (u, v) => surfacePoint(f.srf, u, v);
    if (f.trimLoop) { const p = f.trimLoop.map(([u, v]) => g(u, v)); for (let k = 1; k + 1 < p.length; k++) { tris.push([p[0], p[k], p[k + 1]]); } }
    else tris.push([g(0, 0), g(1, 0), g(1, 1)], [g(0, 0), g(1, 1), g(0, 1)]);
  }
  const r = pushFace(faces, tris, [2, 4], 5);
  assert.ok(r.ok, r.reason);
  assert.deepEqual(bounds(r.faces).map((b) => b.map((x) => Math.round(x * 1e9) / 1e9)), [[0, 0, 0], [30, 25, 10]]);
  const riser = r.faces[3].srf.ctrlNet.flat().map((p) => p[1]).sort((a, b) => a - b);
  assert.deepEqual(riser.map((y) => Math.round(y * 1e9) / 1e9), [15, 15, 25, 25]);
  assert.ok(near(pushVolumeChange(faces, r.analysis, 5), 5 * (10 * 10 + 20 * 10)));
  assert.ok(r.analysis.multi.length === 2);
});

// ---- the wall of a cylinder or a cone between flat ends, built as the Cylinder and Cone commands make them:
// a rational circle swept straight along the axis, and flat ends trimmed by the circle's polygon.
const SQ = Math.SQRT1_2;
function circleRow(r, z) {
  const c = [[r, 0, 1], [r, r, SQ], [0, r, 1], [-r, r, SQ], [-r, 0, 1], [-r, -r, SQ], [0, -r, 1], [r, -r, SQ], [r, 0, 1]];
  return c.map(([x, y, w]) => [x, y, z, w]);
}
function roundSolid(r0, r1, h, N = 256) {
  const wall = { srf: { degU: 1, degV: 2, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], ctrlNet: [circleRow(r0, 0), r1 > 0 ? circleRow(r1, h) : circleRow(0, h).map((p) => [0, 0, h, p[3]])] } };
  const faces = [wall];
  for (const [r, z] of [[r0, 0], [r1, h]]) {
    if (!(r > 0)) continue;
    const R = r * 1.02;
    faces.push({
      srf: quad([-R, -R, z], [R, -R, z], [R, R, z], [-R, R, z]),
      trimLoop: Array.from({ length: N }, (_, i) => { const t = 2 * Math.PI * i / N; return [(r * Math.sin(t) + R) / (2 * R), (r * Math.cos(t) + R) / (2 * R)]; }),
      trimHoles: [],
    });
  }
  return faces;
}
function roundMesh(faces, M = 128) {
  const tris = [];
  for (const f of faces) {
    const g = (u, v) => surfacePoint(f.srf, u, v);
    if (f.trimLoop) { const p = f.trimLoop.map(([u, v]) => g(u, v)); for (let k = 1; k + 1 < p.length; k++) tris.push([p[0], p[k], p[k + 1]]); continue; }
    for (let i = 0; i < M; i++) { const a = 4 * i / M, b = 4 * (i + 1) / M; tris.push([g(0, a), g(1, a), g(1, b)], [g(0, a), g(1, b), g(0, b)]); }
  }
  return tris;
}
// volume of the revolved solid from the wall's own sections: the solid under radius(z), by Simpson's rule on the exact surface
function solidVolume(faces) {
  const w = faces[0].srf, ctr = (u) => { const pts = Array.from({ length: 64 }, (_, i) => surfacePoint(w, u, 4 * i / 64)); return Math.hypot(pts[0][0], pts[0][1]); };
  const z = (u) => surfacePoint(w, u, 0)[2];
  const n = 8; let v = 0;
  for (let i = 0; i < n; i++) { const a = i / n, b = (i + 1) / n, m = (a + b) / 2; v += (z(b) - z(a)) / 6 * (ctr(a) ** 2 + 4 * ctr(m) ** 2 + ctr(b) ** 2); }
  return Math.PI * v;
}
const radiusOfRow = (srf, u) => { let worst = [Infinity, -Infinity]; for (let i = 0; i < 40; i++) { const p = surfacePoint(srf, u, 4 * i / 40), r = Math.hypot(p[0], p[1]); worst = [Math.min(worst[0], r), Math.max(worst[1], r)]; } return worst; };
const loopRadii = (f) => { const rs = f.trimLoop.map(([u, v]) => { const p = surfacePoint(f.srf, u, v); return Math.hypot(p[0], p[1]); }); return [Math.min(...rs), Math.max(...rs)]; };

test('a cylinder wall pushed out and in: radius r+d, ends re-trimmed, exact volume', () => {
  const faces = roundSolid(10, 10, 20), tris = roundMesh(faces);
  for (const d of [5, -4, 0.25, -9.999]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const [lo, hi] = radiusOfRow(r.faces[0].srf, 0.5);
    assert.ok(near(lo, 10 + d, 1e-12) && near(hi, 10 + d, 1e-12), `wall radius ${lo} ${hi}`);
    for (const k of [1, 2]) { const [a, b] = loopRadii(r.faces[k]); assert.ok(near(a, 10 + d, 1e-12) && near(b, 10 + d, 1e-12), `end ${k} ${a} ${b}`); }
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), Math.PI * ((10 + d) ** 2 - 100) * 20, 1e-12));
    assert.ok(near(solidVolume(r.faces), Math.PI * (10 + d) ** 2 * 20, 1e-12));
    assert.equal(r.faces.length, 3);
  }
});

test('a cylinder wall pushed in past its axis is refused naming the radius', () => {
  const faces = roundSolid(10, 10, 20), tris = roundMesh(faces);
  const bad = pushFace(faces, tris, 0, -10);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(bad.direction, 'in'); assert.ok(near(bad.limit, 10, 1e-9));
  assert.equal(pushFace(faces, tris, 0, -12).kind, 'limit');
});

test('a cone wall: the offset is a cone of the same slope, the apex slides along the axis', () => {
  const faces = roundSolid(10, 0, 20), tris = roundMesh(faces), s = Math.sqrt(1 + 0.25);
  for (const d of [4, -3]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const base = 10 + d * s, apexZ = 20 * base / 10;
    assert.ok(near(radiusOfRow(r.faces[0].srf, 0)[0], base, 1e-12));
    assert.ok(near(surfacePoint(r.faces[0].srf, 1, 0)[2], apexZ, 1e-12), `apex ${surfacePoint(r.faces[0].srf, 1, 0)[2]} vs ${apexZ}`);
    const [a, b] = loopRadii(r.faces[1]); assert.ok(near(a, base, 1e-12) && near(b, base, 1e-12));
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), Math.PI * base * base * apexZ / 3 - Math.PI * 100 * 20 / 3, 1e-12));
    // the distance from the old wall is d: the new wall's slope line is d away along the normal
    const p = surfacePoint(r.faces[0].srf, 0.5, 1), z = p[2], rr = Math.hypot(p[0], p[1]);
    const oldR = 10 - z / 2, dist = (rr - oldR) / s;
    assert.ok(near(dist, d, 1e-12), `normal distance ${dist}`);
  }
  const bad = pushFace(faces, tris, 0, -10 / s);
  assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 10 / s, 1e-9));
});

test('a cone frustum moves both ends and caps by the same shift', () => {
  const faces = roundSolid(10, 6, 20), tris = roundMesh(faces), s = Math.sqrt(1 + 0.04 );
  const r = pushFace(faces, tris, 0, 3);
  assert.ok(r.ok, r.reason);
  assert.ok(near(loopRadii(r.faces[1])[0], 10 + 3 * s, 1e-12) && near(loopRadii(r.faces[2])[0], 6 + 3 * s, 1e-12));
  const bad = pushFace(faces, tris, 0, -6 / s);
  assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 6 / s, 1e-9));
});

test('a cylinder cap pushed up extends the wall (a curved neighbour)', () => {
  const faces = roundSolid(10, 10, 20), tris = roundMesh(faces);
  const r = pushFace(faces, tris, 2, 7);
  assert.ok(r.ok, r.reason);
  assert.ok(near(solidVolume(r.faces), Math.PI * 100 * 27, 1e-12));
  assert.ok(near(pushVolumeChange(faces, r.analysis, 7), Math.PI * 100 * 7, 1e-3)); // the cap's area is its outline polygon's
  assert.ok(near(loopRadii(r.faces[2])[1], 10, 1e-12));
});

test('a face that is not a wall of revolution is refused naming what moves', () => {
  const faces = roundSolid(10, 10, 20), tris = roundMesh(faces);
  faces[0].srf.ctrlNet[0][1][0] += 2;
  const r = analyzePushFace(faces, tris, 0);
  assert.equal(r.ok, false); assert.equal(r.kind, 'curved'); assert.match(r.reason, /cylinder or cone wall/);
});

test('the flat base of a cone pushed along its axis: the wall goes on along its slope', () => {
  const faces = roundSolid(10, 0, 20), tris = roundMesh(faces);
  for (const d of [6, -8]) {
    const r = pushFace(faces, tris, 1, d);
    assert.ok(r.ok, r.reason);
    // the base moves d along -z, and the radius there grows by d/2 on the same slope
    const base = 10 + d / 2;
    assert.ok(near(loopRadii(r.faces[1])[0], base, 1e-12) && near(loopRadii(r.faces[1])[1], base, 1e-12), `${loopRadii(r.faces[1])} vs ${base}`);
    assert.ok(near(surfacePoint(r.faces[0].srf, 0, 0)[2], -d, 1e-12));
    assert.ok(near(surfacePoint(r.faces[0].srf, 1, 0)[2], 20, 1e-12));
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), Math.PI * base * base * (20 + d) / 3 - Math.PI * 100 * 20 / 3, 1e-12));
  }
  const bad = pushFace(faces, tris, 1, -20);
  assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 20, 1e-9));
});

test('a round with no flat face along its edges is refused naming the change', () => {
  const quarter = { srf: { degU: 1, degV: 2, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 0, 1, 1, 1], ctrlNet: [[[10, 0, 0, 1], [10, 10, 0, SQ], [0, 10, 0, 1]], [[10, 0, 5, 1], [10, 10, 5, SQ], [0, 10, 5, 1]]] } };
  const r = analyzePushFace([quarter], [], 0);
  assert.equal(r.ok, false); assert.match(r.reason, /needs a flat face along each edge/);
});

// ---- a round between flat faces: part of a cylinder, as the Fillet command makes it

// A rational arc about the axis through (cx, cy), from angle a0 to a1 (a0 < a1), swept from z0 to z1.
function arcSrf(cx, cy, r, a0, a1, z0, z1) {
  const n = Math.max(1, Math.ceil((a1 - a0) / (Math.PI / 2) - 1e-9)), d = (a1 - a0) / n, w = Math.cos(d / 2), rows = [];
  const at = (a, rad, wt) => [[cx + rad * Math.cos(a), cy + rad * Math.sin(a), z0, wt], [cx + rad * Math.cos(a), cy + rad * Math.sin(a), z1, wt]];
  rows.push(at(a0, r, 1));
  for (let k = 0; k < n; k++) { rows.push(at(a0 + (k + 0.5) * d, r / w, w)); rows.push(at(a0 + (k + 1) * d, r, 1)); }
  const knotsU = [0, 0, 0]; for (let k = 1; k < n; k++) knotsU.push(k, k); knotsU.push(n, n, n);
  return { degU: 2, degV: 1, knotsU, knotsV: [0, 0, 1, 1], ctrlNet: rows };
}
// The prism of a section made of straight pieces and arcs, in order round it counterclockwise. A line is
// { p, q }, an arc { c, r, from, to } traced from angle `from` to angle `to` (either way round).
// Faces: a quad per line, one band per arc, then the two flat ends; triangles for the ray tests.
function section(pieces, h, N = 512) {
  const faces = [], outline = [];
  for (const pc of pieces) {
    if (pc.p) { faces.push({ srf: quad([pc.p[0], pc.p[1], 0], [pc.q[0], pc.q[1], 0], [pc.q[0], pc.q[1], h], [pc.p[0], pc.p[1], h]) }); outline.push(pc.p); continue; }
    faces.push({ srf: arcSrf(pc.c[0], pc.c[1], pc.r, Math.min(pc.from, pc.to), Math.max(pc.from, pc.to), 0, h) });
    for (let k = 0; k < N; k++) { const a = pc.from + (pc.to - pc.from) * k / N; outline.push([pc.c[0] + pc.r * Math.cos(a), pc.c[1] + pc.r * Math.sin(a)]); }
  }
  const xs = outline.map((q) => q[0]), ys = outline.map((q) => q[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  for (const z of [0, h]) faces.push({ srf: quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]), trimLoop: outline.map(([x, y]) => [(y - y0) / (y1 - y0), (x - x0) / (x1 - x0)]), trimHoles: [] });
  const tris = [];
  for (const f of faces) {
    const g = (u, v) => surfacePoint(f.srf, u, v);
    if (f.trimLoop) { const q = f.trimLoop.map(([u, v]) => g(u, v)); for (let k = 1; k + 1 < q.length; k++) tris.push([q[0], q[k], q[k + 1]]); continue; }
    const nu = f.srf.degU === 2 ? 64 : 1, [u1, v1] = [f.srf.knotsU[f.srf.knotsU.length - 1], 1];
    for (let i = 0; i < nu; i++) { const a = u1 * i / nu, b = u1 * (i + 1) / nu; tris.push([g(a, 0), g(b, 0), g(b, v1)], [g(a, 0), g(b, v1), g(a, v1)]); }
  }
  return { faces, tris };
}
const H = 20;
// a block 20 x 20 with its corner at (10, 10) rounded to radius r about (10 - r, 10 - r)
const corner = (r) => section([
  { p: [-10, -10], q: [10, -10] }, { p: [10, -10], q: [10, 10 - r] },
  { c: [10 - r, 10 - r], r, from: 0, to: Math.PI / 2 },
  { p: [10 - r, 10], q: [-10, 10] }, { p: [-10, 10], q: [-10, -10] },
], H);
const bandIndex = 2;
// area of the corner the round leaves off, once the round has radius R about the same centre (tangent planes at distance r)
const cornerCut = (r, R) => { const s = Math.sqrt(R * R - r * r), beta = Math.acos(r / R); return r * (r - s) - 0.5 * R * R * (Math.PI / 2 - 2 * beta); };
const radiusAbout = (srf, cx, cy, u) => { let worst = [Infinity, -Infinity]; const hi = srf.knotsU[srf.knotsU.length - 1]; for (let i = 0; i <= 40; i++) { const p = surfacePoint(srf, hi * i / 40, u), r = Math.hypot(p[0] - cx, p[1] - cy); worst = [Math.min(worst[0], r), Math.max(worst[1], r)]; } return worst; };

test('a round between two flat faces pushed out: radius r + d, flats extended to meet it, exact volume', () => {
  const r = 3, { faces, tris } = corner(r);
  for (const d of [0.25, 0.6, 1.2]) {
    const out = pushFace(faces, tris, bandIndex, d);
    assert.ok(out.ok, out.reason);
    const R = r + d, beta = Math.acos(r / R), s = Math.sqrt(R * R - r * r), band = out.faces[bandIndex].srf;
    for (const z of [0, 1]) { const [lo, hi] = radiusAbout(band, 7, 7, z); assert.ok(near(lo, R, 1e-12) && near(hi, R, 1e-12), `radius ${lo} ${hi} vs ${R}`); }
    // the arc ends on the two planes, at 7 + s: the planes are extended there and not beyond
    const a = surfacePoint(band, 0, 0), b = surfacePoint(band, band.knotsU[band.knotsU.length - 1], 0);
    assert.ok(near(a[0], 10, 1e-12) && near(a[1], 7 + s, 1e-12), `start ${a}`);
    assert.ok(near(b[1], 10, 1e-12) && near(b[0], 7 + s, 1e-12), `end ${b}`);
    assert.ok(near(Math.atan2(a[1] - 7, a[0] - 7), beta, 1e-12));
    // the faces the band meets: the flats' outlines now reach the arc, the flat ends hold it as an arc of the new radius
    const sideTop = Math.max(...out.faces[1].trimLoop.map(([u, v]) => surfacePoint(out.faces[1].srf, u, v)[1]));
    assert.ok(near(sideTop, 7 + s, 1e-12), `plane x = 10 reaches ${sideTop}`);
    const capR = out.faces[5].trimLoop.map(([u, v]) => { const p = surfacePoint(out.faces[5].srf, u, v); return Math.hypot(p[0] - 7, p[1] - 7); });
    assert.ok(capR.filter((q) => Math.abs(q - R) < 1e-12).length > 100, 'cap holds the arc at the new radius');
    assert.ok(capR.every((q) => q > 2.5), 'no outline point of the cap is left on the old arc');
    // volume against the closed form: the corner the round cuts off shrinks as the radius grows
    assert.ok(near(pushVolumeChange(faces, out.analysis, d), H * (cornerCut(r, r) - cornerCut(r, R)), 1e-12), `${pushVolumeChange(faces, out.analysis, d)} vs ${H * (cornerCut(r, r) - cornerCut(r, R))}`);
    // and the built end's own area, a dense polygon, agrees to the polygon's own error
    const cap = out.faces[5], q = cap.trimLoop.map(([u, v]) => surfacePoint(cap.srf, u, v)); let A = 0;
    for (let i = 0; i < q.length; i++) { const p0 = q[i], p1 = q[(i + 1) % q.length]; A += p0[0] * p1[1] - p1[0] * p0[1]; }
    assert.ok(near(Math.abs(A) / 2, 400 - cornerCut(r, R), 2e-6), `end area ${Math.abs(A) / 2} vs ${400 - cornerCut(r, R)}`);
  }
});

test('a round runs out where it meets the sharp corner: refused naming how far out', () => {
  const r = 3, { faces, tris } = corner(r), limit = r * (Math.SQRT2 - 1);
  const bad = pushFace(faces, tris, bandIndex, limit + 0.01);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(bad.direction, 'out'); assert.ok(near(bad.limit, limit, 1e-9), `${bad.limit} vs ${limit}`);
  assert.ok(pushFace(faces, tris, bandIndex, limit - 0.01).ok);
});

test('a round pulled in leaves the flat faces it was tangent to: refused naming what to change', () => {
  const { faces, tris } = corner(3);
  const bad = pushFace(faces, tris, bandIndex, -0.5);
  assert.equal(bad.ok, false); assert.match(bad.reason, /leaves its flat faces behind; push it the other way, or change its radius/);
});

test('a dome whose planes cut it at an angle moves both ways and has no ceiling', () => {
  // x = -6 .. 6 under a circle of radius 10 about the origin, cut by the planes x = +-6
  const a = Math.atan2(8, 6), b = Math.PI - a;
  const { faces, tris } = section([
    { p: [-6, -6], q: [6, -6] }, { p: [6, -6], q: [6, 8] }, { c: [0, 0], r: 10, from: a, to: b }, { p: [-6, 8], q: [-6, -6] },
  ], H);
  const area = (R) => { const y = Math.sqrt(R * R - 36), al = Math.asin(6 / R); return 12 * (y + 6) + 0.5 * R * R * (2 * al - Math.sin(2 * al)); };
  for (const d of [3, -3, 25]) {
    const out = pushFace(faces, tris, 2, d);
    assert.ok(out.ok, out.reason);
    const R = 10 + d, band = out.faces[2].srf, hi = band.knotsU[band.knotsU.length - 1];
    assert.ok(near(radiusAbout(band, 0, 0, 0)[0], R, 1e-12) && near(radiusAbout(band, 0, 0, 1)[1], R, 1e-12));
    const p = surfacePoint(band, 0, 0), q = surfacePoint(band, hi, 0);
    assert.ok(near(p[0], 6, 1e-12) && near(p[1], Math.sqrt(R * R - 36), 1e-12) && near(q[0], -6, 1e-12), `ends ${p} ${q}`);
    assert.ok(near(pushVolumeChange(faces, out.analysis, d), H * (area(R) - area(10)), 1e-12));
  }
  const bad = pushFace(faces, tris, 2, -4);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(bad.direction, 'in'); assert.ok(near(bad.limit, 4, 1e-9), `${bad.limit}`);
});

test('a round groove (the solid outside the circle, half a turn): the radius follows the normal toward the axis', () => {
  const r = 3, { faces, tris } = section([
    { p: [-10, -5], q: [10, -5] }, { p: [10, -5], q: [10, 5] }, { p: [10, 5], q: [r, 5] },
    { c: [0, 5], r, from: 0, to: -Math.PI }, { p: [-r, 5], q: [-10, 5] }, { p: [-10, 5], q: [-10, -5] },
  ], H);
  const bandAt = 3;
  for (const d of [1, -2, -0.5]) {
    const out = pushFace(faces, tris, bandAt, d);
    assert.ok(out.ok, out.reason);
    const R = r - d, band = out.faces[bandAt].srf;
    assert.ok(near(radiusAbout(band, 0, 5, 0)[0], R, 1e-12) && near(radiusAbout(band, 0, 5, 1)[1], R, 1e-12), 'groove radius');
    // the half disc below the top plane: the solid loses what the groove gains
    assert.ok(near(pushVolumeChange(faces, out.analysis, d), -H * Math.PI / 2 * (R * R - r * r), 1e-12), `${pushVolumeChange(faces, out.analysis, d)}`);
  }
  const bad = pushFace(faces, tris, bandAt, 3);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(bad.direction, 'out'); assert.ok(near(bad.limit, 3, 1e-9));
});

test('a round next to a curved face, or with no flat face at an edge, is refused by name', () => {
  const { faces, tris } = corner(3);
  const lone = [faces[bandIndex]];
  assert.match(analyzePushFace(lone, [], 0).reason, /needs a flat face along each edge/);
  const tilted = faces.slice(); tilted[1] = { ...faces[1], srf: { ...faces[1].srf, ctrlNet: faces[1].srf.ctrlNet.map((row, i) => row.map((p, j) => (i === 1 && j === 1 ? [p[0], p[1], p[2], p[3]] : p))) } };
  assert.ok(analyzePushFace(tilted, tris, bandIndex).ok);
});

// ---- a sphere: the Sphere command's net, a rational half circle turned about the z axis
function sphereSrf(R) {
  const mer = [[0, -R, 1], [R, -R, SQ], [R, 0, 1], [R, R, SQ], [0, R, 1]];
  const circ = [[1, 0, 1], [1, 1, SQ], [0, 1, 1], [-1, 1, SQ], [-1, 0, 1], [-1, -1, SQ], [0, -1, 1], [1, -1, SQ], [1, 0, 1]];
  return { degU: 2, degV: 2, knotsU: [0, 0, 0, 1, 1, 2, 2, 2], knotsV: [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], ctrlNet: mer.map(([rho, z, w]) => circ.map(([x, y, wc]) => [rho * x, rho * y, z, w * wc])) };
}
const sphereMesh = (face, M = 48) => {
  const g = (u, v) => surfacePoint(face.srf, u, v), tris = [];
  let [u0, u1, v0, v1] = [0, 2, 0, 4];
  if (face.trimLoop) { const us = face.trimLoop.map((q) => q[0]), vs = face.trimLoop.map((q) => q[1]); [u0, u1, v0, v1] = [Math.min(...us), Math.max(...us), Math.min(...vs), Math.max(...vs)]; }
  for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
    const a = u0 + (u1 - u0) * i / M, b = u0 + (u1 - u0) * (i + 1) / M, c = v0 + (v1 - v0) * j / M, d = v0 + (v1 - v0) * (j + 1) / M;
    tris.push([g(a, c), g(b, c), g(b, d)], [g(a, c), g(b, d), g(a, d)]);
  }
  return tris;
};
const ballVolume = (R, frac) => frac * 4 / 3 * Math.PI * R ** 3;
const distFromOrigin = (srf, n = 25) => { let lo = Infinity, hi = -Infinity; const [u1, v1] = [srf.knotsU[srf.knotsU.length - 1], srf.knotsV[srf.knotsV.length - 1]]; for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) { const p = surfacePoint(srf, u1 * i / n, v1 * j / n), l = Math.hypot(...p); lo = Math.min(lo, l); hi = Math.max(hi, l); } return [lo, hi]; };

test('a whole sphere pushed out and in: radius R + d, volume exact', () => {
  const faces = [{ srf: sphereSrf(10) }], tris = sphereMesh(faces[0]);
  for (const d of [3, -4, 0.01, -9.5]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const [lo, hi] = distFromOrigin(r.faces[0].srf);
    assert.ok(near(lo, 10 + d, 1e-12) && near(hi, 10 + d, 1e-12), `radius ${lo} ${hi}`);
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), ballVolume(10 + d, 1) - ballVolume(10, 1), 1e-10), `${pushVolumeChange(faces, r.analysis, d)} vs ${ballVolume(10 + d, 1) - ballVolume(10, 1)}`);
  }
  const bad = pushFace(faces, tris, 0, -10);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.equal(bad.direction, 'in'); assert.ok(near(bad.limit, 10, 1e-9));
});

// A flat face in the plane through `o` spanned by the unit vectors eu and ev, outlined by the polygon `pts` of (s, t).
function planar(o, eu, ev, pts, k) {
  const at = (s, t) => [o[0] + eu[0] * s + ev[0] * t, o[1] + eu[1] * s + ev[1] * t, o[2] + eu[2] * s + ev[2] * t];
  return { srf: quad(at(0, 0), at(k, 0), at(k, k), at(0, k)), trimLoop: pts.map(([s, t]) => [t / k, s / k]), trimHoles: [] };
}
// The sphere face trimmed to z >= 0 and azimuth 0..90 degrees * quarters, with the flat faces through its centre that close it:
// quarters 4 is the hemisphere on its cap, quarters 1 the octant between three planes.
function ballPiece(R, quarters, N = 256) {
  const faces = [{ srf: sphereSrf(R), trimLoop: [[1, 0], [2, 0], [2, quarters], [1, quarters]], trimHoles: [] }], k = 1.01 * R;
  const arc = (a0, a1) => Array.from({ length: N + 1 }, (_, i) => [R * Math.cos(a0 + (a1 - a0) * i / N), R * Math.sin(a0 + (a1 - a0) * i / N)]);
  if (quarters === 4) {
    faces.push(planar([-k, -k, 0], [1, 0, 0], [0, 1, 0], arc(0, 2 * Math.PI).slice(0, -1).map(([x, y]) => [x + k, y + k]), 2 * k));
  } else {
    faces.push(planar([0, 0, 0], [1, 0, 0], [0, 1, 0], [[0, 0], ...arc(0, Math.PI / 2)], k));
    faces.push(planar([0, 0, 0], [1, 0, 0], [0, 0, 1], [[0, 0], ...arc(0, Math.PI / 2)], k));
    faces.push(planar([0, 0, 0], [0, 1, 0], [0, 0, 1], [[0, 0], ...arc(0, Math.PI / 2)], k));
  }
  return faces;
}
const meshOf = (faces) => {
  const tris = [];
  for (const f of faces) {
    if (f.trimLoop && f.srf.degU === 1) { const q = f.trimLoop.map(([u, v]) => surfacePoint(f.srf, u, v)); for (let k = 1; k + 1 < q.length; k++) tris.push([q[0], q[k], q[k + 1]]); }
    else tris.push(...sphereMesh(f, 48));
  }
  return tris;
};

test('a hemisphere on its flat cap: radius R + d, the cap circle resized with it, exact volume', () => {
  const faces = ballPiece(10, 4), tris = meshOf(faces);
  for (const d of [3, -4]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const R = 10 + d, [lo, hi] = distFromOrigin(r.faces[0].srf);
    assert.ok(near(lo, R, 1e-12) && near(hi, R, 1e-12));
    const cap = r.faces[1], ring = cap.trimLoop.map(([u, v]) => { const p = surfacePoint(cap.srf, u, v); return Math.hypot(p[0], p[1]); });
    assert.ok(ring.every((q) => near(q, R, 1e-12)), 'cap circle resized');
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), ballVolume(R, 0.5) - ballVolume(10, 0.5), 1e-9), `${pushVolumeChange(faces, r.analysis, d)} vs ${ballVolume(R, 0.5) - ballVolume(10, 0.5)}`);
  }
  const bad = pushFace(faces, tris, 0, -10.5);
  assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 10, 1e-9));
});

test('the octant of a sphere between three planes through its centre: radial offset, the three flats re-outlined', () => {
  const faces = ballPiece(10, 1), tris = meshOf(faces);
  for (const d of [2.5, -3]) {
    const r = pushFace(faces, tris, 0, d);
    assert.ok(r.ok, r.reason);
    const R = 10 + d, [lo, hi] = distFromOrigin(r.faces[0].srf);
    assert.ok(near(lo, R, 1e-12) && near(hi, R, 1e-12));
    for (const k of [1, 2, 3]) {
      const f = r.faces[k], rs = f.trimLoop.map(([u, v]) => Math.hypot(...surfacePoint(f.srf, u, v)));
      assert.ok(Math.abs(Math.max(...rs) - R) < 1e-12, `flat ${k} reaches ${Math.max(...rs)}`);
      assert.ok(rs.filter((q) => Math.abs(q - R) < 1e-12).length > 200, `flat ${k} holds the arc`);
    }
    assert.ok(near(pushVolumeChange(faces, r.analysis, d), (Math.PI / 6) * (R ** 3 - 1000), 1e-9), `${pushVolumeChange(faces, r.analysis, d)} vs ${(Math.PI / 6) * (R ** 3 - 1000)}`);
  }
});

test('a sphere cut by a flat face that misses its centre is refused naming the flat face', () => {
  const faces = ballPiece(10, 4), tris = meshOf(faces);
  // the cap moved up to z = 3, where its circle has radius sqrt(100 - 9)
  const rho = Math.sqrt(91), ring = Array.from({ length: 512 }, (_, i) => [rho * Math.cos(2 * Math.PI * i / 512), rho * Math.sin(2 * Math.PI * i / 512)]);
  faces[1] = { srf: quad([-11, -11, 3], [11, -11, 3], [11, 11, 3], [-11, 11, 3]), trimLoop: ring.map(([x, y]) => [(y + 11) / 22, (x + 11) / 22]), trimHoles: [] };
  const r = analyzePushFace(faces, tris, 0);
  assert.equal(r.ok, false); assert.match(r.reason, /misses the sphere's center meets it; push that flat face/);
});

// ---- a box with all twelve edges rounded: six flat faces, twelve bands, eight sphere octants

const SQ2 = Math.SQRT1_2;
const axisE = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const comb = (...terms) => terms.reduce((acc, [k, v]) => [acc[0] + k * v[0], acc[1] + k * v[1], acc[2] + k * v[2]], [0, 0, 0]);
// faces 0..5: flats (axis x, y, z; + then -); 6..17: bands (axis x, y, z; four each); 18..25: octants
function roundedBox(h, r) {
  const faces = [], tris = [];
  const addTris = (srf, nu, nv) => {
    const g = (u, v) => surfacePoint(srf, srf.knotsU[0] + (srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0]) * u, srf.knotsV[0] + (srf.knotsV[srf.knotsV.length - 1] - srf.knotsV[0]) * v);
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
      const a = g(i / nu, j / nv), b = g((i + 1) / nu, j / nv), c = g((i + 1) / nu, (j + 1) / nv), d = g(i / nu, (j + 1) / nv);
      tris.push([a, b, c], [a, c, d]);
    }
  };
  for (const s of [1, -1]) for (let k = 0; k < 3; k++) {
    const a = (k + 1) % 3, b = (k + 2) % 3, la = 2 * h[a], lb = 2 * h[b];
    const o = comb([s * h[k], axisE[k]], [-h[a], axisE[a]], [-h[b], axisE[b]]);
    const at = (x, y) => [...comb([1, o], [x, axisE[a]], [y, axisE[b]]), 1];
    const srf = { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(0, 0), at(0, lb)], [at(la, 0), at(la, lb)]] };
    const u0 = r / la, u1 = 1 - r / la, v0 = r / lb, v1 = 1 - r / lb, loop = [];
    const M = 8;
    for (let i = 0; i < M; i++) loop.push([u0 + (u1 - u0) * i / M, v0]);
    for (let i = 0; i < M; i++) loop.push([u1, v0 + (v1 - v0) * i / M]);
    for (let i = 0; i < M; i++) loop.push([u1 - (u1 - u0) * i / M, v1]);
    for (let i = 0; i < M; i++) loop.push([u0, v1 - (v1 - v0) * i / M]);
    faces.push({ srf, trimLoop: loop, trimHoles: [] });
    const p = (u, v) => surfacePoint(srf, u, v);
    tris.push([p(u0, v0), p(u1, v0), p(u1, v1)], [p(u0, v0), p(u1, v1), p(u0, v1)]);
  }
  for (let k = 0; k < 3; k++) for (const sa of [1, -1]) for (const sb of [1, -1]) {
    const a = (k + 1) % 3, b = (k + 2) % 3, L = h[k] - r;
    const c = comb([sa * (h[a] - r), axisE[a]], [sb * (h[b] - r), axisE[b]]), ua = axisE[a].map((x) => x * sa), ub = axisE[b].map((x) => x * sb);
    const row = (pt, w) => [-L, L].map((z) => [...comb([1, pt], [z, axisE[k]]), w]);
    const srf = { degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [row(comb([1, c], [r, ua]), 1), row(comb([1, c], [r, ua], [r, ub]), SQ2), row(comb([1, c], [r, ub]), 1)] };
    faces.push({ srf }); addTris(srf, 16, 1);
  }
  for (const sx of [1, -1]) for (const sy of [1, -1]) for (const sz of [1, -1]) {
    const c = [sx * (h[0] - r), sy * (h[1] - r), sz * (h[2] - r)], d = [[sx, 0, 0], [0, sy, 0], [0, 0, sz]];
    const prof = [[0, 1, 1], [1, 1, SQ2], [1, 0, 1]], rev = (al) => [[al, 0, 1], [al, al, SQ2], [0, al, 1]];
    const net = prof.map(([al, ga, wi]) => rev(al).map(([x, y, wj]) => [...comb([1, c], [r * x, d[0]], [r * y, d[1]], [r * ga, d[2]]), wi * wj]));
    const srf = { degU: 2, degV: 2, knotsU: [0, 0, 0, 1, 1, 1], knotsV: [0, 0, 0, 1, 1, 1], ctrlNet: net };
    faces.push({ srf }); addTris(srf, 16, 16);
  }
  return { faces, tris };
}
const roundedVolume = (h, r) => 8 * h[0] * h[1] * h[2] - 4 * r * r * (1 - Math.PI / 4) * (2 * (h[0] - r) + 2 * (h[1] - r) + 2 * (h[2] - r)) - 8 * r ** 3 * (1 - Math.PI / 6);
const sortedPts = (pts) => pts.map((p) => p.map((x) => Math.round(x * 1e8) / 1e8)).sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]);

// Every face of `got` is the face of `want` with the same index: the same plane or axis, the same radius, the same corners.
function sameSolid(got, want, tol = 1e-9) {
  got.forEach((f, i) => {
    const w = want[i];
    const corners = (face) => {
      const { srf } = face, d = [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1], srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
      if (face.trimLoop) return face.trimLoop.map(([u, v]) => surfacePoint(srf, u, v));
      return [[d[0], d[2]], [d[1], d[2]], [d[1], d[3]], [d[0], d[3]]].map(([u, v]) => surfacePoint(srf, u, v));
    };
    const box = (pts) => [0, 1, 2].flatMap((k) => [Math.min(...pts.map((p) => p[k])), Math.max(...pts.map((p) => p[k]))]);
    const a = box(corners(f)), b = box(corners(w));
    a.forEach((x, k) => assert.ok(Math.abs(x - b[k]) <= tol, `face ${i} extent ${k}: ${x} vs ${b[k]}`));
    // every point of the face lies on the wanted surface: same plane, cylinder or sphere
    const pw = surfacePlane(w.srf, 1e-9);
    const [u0, u1, v0, v1] = [f.srf.knotsU[0], f.srf.knotsU[f.srf.knotsU.length - 1], f.srf.knotsV[0], f.srf.knotsV[f.srf.knotsV.length - 1]];
    for (let x = 0; x <= 8; x++) for (let y = 0; y <= 8; y++) {
      const p = surfacePoint(f.srf, u0 + (u1 - u0) * x / 8, v0 + (v1 - v0) * y / 8);
      if (pw) assert.ok(Math.abs(dot3(sub3(p, pw.point), pw.normal)) <= tol, `face ${i} off its plane`);
      else if (i >= 18) { const c = sphereCentre(i, want); assert.ok(Math.abs(Math.hypot(...sub3(p, c.c)) - c.r) <= tol, `face ${i} off its sphere`); }
      else { const cy = surfaceCylinder(w.srf, 1e-9), q = sub3(p, cy.point), ax = dot3(q, cy.dir); assert.ok(Math.abs(Math.hypot(...sub3(q, cy.dir.map((t) => t * ax))) - cy.radius) <= tol, `face ${i} off its cylinder`); }
    }
  });
}
const dot3 = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const sub3 = (p, q) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
const sphereCentre = (i, faces) => fitSphere(faces[i].srf);
function fitSphere(srf) {
  // centre of the sphere through the four corners of the patch and its middle: the octant's apex points a, b, c are tangent to three coordinate planes
  const p = (u, v) => surfacePoint(srf, u, v), A = p(0, 0), B = p(1, 0), C = p(1, 1), D = p(0.5, 0.5);
  // least squares in three unknowns from |X - c|^2 equal
  const pts = [A, B, C, D], rows = [], rhs = [];
  for (let i = 1; i < pts.length; i++) { rows.push(pts[i].map((x, k) => 2 * (x - pts[0][k]))); rhs.push(dot3(pts[i], pts[i]) - dot3(pts[0], pts[0])); }
  // solve the 3x3 by Cramer's rule
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D0 = det(rows), c = [0, 1, 2].map((k) => det(rows.map((row, i) => row.map((x, j) => (j === k ? rhs[i] : x)))) / D0);
  return { c, r: Math.hypot(...sub3(A, c)) };
}

test('a flat face of a box with all twelve edges rounded: it moves, its rounds and corners go with it, the rest stretch', () => {
  const h = [10, 10, 10], r = 3, { faces, tris } = roundedBox(h, r);
  const a = analyzePushFace(faces, tris, 0);
  assert.ok(a.ok, a.reason);
  assert.equal(a.rounded.moving.length, 8); assert.equal(a.rounded.flats.length, 4); assert.equal(a.rounded.bands.length, 4);
  for (const [face, axis, sgn] of [[0, 0, 1], [1, 1, 1], [2, 2, 1], [3, 0, -1], [4, 1, -1], [5, 2, -1]]) {
    for (const d of [4, -5, 0.25]) {
      const res = pushFace(faces, tris, face, d);
      assert.ok(res.ok, `${face} ${d}: ${res.reason}`);
      const hh = h.slice(); hh[axis] += d / 2;
      // the whole solid grows by d along one axis: compare with the box built at the new size, shifted by half of d
      const want = roundedBox(hh, r).faces.map((f) => ({ ...f, srf: { ...f.srf, ctrlNet: f.srf.ctrlNet.map((row) => row.map((p) => { const q = p.slice(); q[axis] += sgn * d / 2; return q; })) } }));
      sameSolid(res.faces, want);
      const dv = pushVolumeChange(faces, res.analysis, d);
      assert.ok(Math.abs(dv - (roundedVolume(hh, r) - roundedVolume(h, r))) < 1e-9 * 8000, `${face} ${d}: ${dv} vs ${roundedVolume(hh, r) - roundedVolume(h, r)}`);
    }
  }
});

test('a box with rounded edges is not pushed in through itself: the stretching faces set the limit', () => {
  const { faces, tris } = roundedBox([10, 10, 10], 3);
  const bad = pushFace(faces, tris, 2, -14);
  assert.equal(bad.ok, false); assert.equal(bad.kind, 'limit'); assert.ok(Math.abs(bad.limit - 14) < 1e-6, `${bad.limit}`);
  assert.ok(pushFace(faces, tris, 2, -13.9).ok);
});

test('a flat face of a rounded box with different radii sides and a longer axis grows exactly', () => {
  const h = [12, 7, 9], r = 2.5, { faces, tris } = roundedBox(h, r);
  const res = pushFace(faces, tris, 2, 3), hh = [12, 7, 9 + 1.5];
  assert.ok(res.ok, res.reason);
  assert.ok(Math.abs(pushVolumeChange(faces, res.analysis, 3) - (roundedVolume(hh, r) - roundedVolume(h, r))) < 1e-8);
});

test('a round or a corner of a box with all its edges rounded is refused naming a flat face, and a flat face builds on the same solid', () => {
  const { faces, tris } = roundedBox([10, 10, 10], 3);
  const band = analyzePushFace(faces, tris, 6), corner = analyzePushFace(faces, tris, 18);
  assert.equal(band.ok, false); assert.match(band.reason, /push a flat face, or fillet again with a new radius/);
  assert.equal(corner.ok, false); assert.match(corner.reason, /push a flat face, or fillet again with a new radius/);
  assert.ok(pushFace(faces, tris, 0, 2).ok);
});

// ---- the app's own solids: a 20 mm box filleted (r = 3) on some edges, with a blind round hole, with a
// square pocket, and with a notch through one edge. Faces 0..5 of each are the box's +z, -z, +x, -x, +y, -y.
const FX = JSON.parse(readFileSync(new URL('./fixtures/pushpull_boxes.json', import.meta.url)));
function solid(name) {
  const faces = FX[name].map((f) => ({ srf: f.srf, trimLoop: f.trimLoop || null, trimHoles: f.trimHoles || [] }));
  const tris = [];
  for (const f of faces) {
    const { srf } = f, loop = f.trimLoop || [[srf.knotsU[0], srf.knotsV[0]], [srf.knotsU.at(-1), srf.knotsV[0]], [srf.knotsU.at(-1), srf.knotsV.at(-1)], [srf.knotsU[0], srf.knotsV.at(-1)]];
    for (const tri of tessellateTrimmedSurface(srf, loop, srf.degU === 1 && srf.degV === 2 ? 4 : 24, srf.degV === 2 && srf.degU === 1 ? 96 : 12, f.trimHoles)) tris.push(tri.map((v) => v.position));
  }
  return { faces, tris };
}
const outline = (f) => {
  const { srf } = f, loop = f.trimLoop || [[srf.knotsU[0], srf.knotsV[0]], [srf.knotsU.at(-1), srf.knotsV[0]], [srf.knotsU.at(-1), srf.knotsV.at(-1)], [srf.knotsU[0], srf.knotsV.at(-1)]];
  return [loop, ...(f.trimHoles || [])].flatMap((l) => l.map(([u, v]) => surfacePoint(srf, u, v)));
};
// An outline as its corners: a point in line with its neighbours, or on the way out and back, is not one.
function corners(ring) {
  let pts = ring.slice(), again = true;
  while (again && pts.length > 2) {
    again = false;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[(i + pts.length - 1) % pts.length], p = pts[i], b = pts[(i + 1) % pts.length];
      const u = [p[0] - a[0], p[1] - a[1], p[2] - a[2]], v = [b[0] - p[0], b[1] - p[1], b[2] - p[2]];
      const x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      if (Math.hypot(...u) < 1e-7 || (Math.hypot(...x) < 1e-7 * Math.hypot(...u) * Math.hypot(...v) && Math.hypot(...v) > 1e-7)) { pts.splice(i, 1); again = true; break; }
    }
  }
  return pts;
}
const ringsOfFace = (f) => {
  const { srf } = f, d = [srf.knotsU[0], srf.knotsU.at(-1), srf.knotsV[0], srf.knotsV.at(-1)];
  const loop = f.trimLoop || [[d[0], d[2]], [d[1], d[2]], [d[1], d[3]], [d[0], d[3]]];
  return [loop, ...(f.trimHoles || [])].map((l) => l.map(([u, v]) => surfacePoint(srf, u, v)));
};
// Every corner of every face stands where `move` takes it: the solid is exactly the old one with that part slid.
// A corner of an outline that is a polygon along a curve is judged only where `move` carries it.
function slid(got, was, move, label) {
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  was.forEach((f, i) => {
    const a = ringsOfFace(got[i]).map(corners), b = ringsOfFace(f).map((r) => corners(r.map(move)));
    assert.equal(a.length, b.length, `${label}: face ${i} has ${a.length} loops, ${b.length} before`);
    a.forEach((ring, r) => {
      assert.equal(ring.length, b[r].length, `${label}: face ${i} loop ${r} has ${ring.length} corners, wanted ${b[r].length}`);
      for (const p of ring) assert.ok(b[r].some((q) => dist(p, q) < 1e-7), `${label}: face ${i} corner ${p} is not one wanted`);
    });
  });
}
const FACE_AXIS = [2, 2, 0, 0, 1, 1], FACE_SIGN = [1, -1, 1, -1, 1, -1];
// The box face `fi` out by d: what lies on that half goes with it. `cuts` are the planes between the halves.
const halfMove = (list, d) => (p) => { const q = p.slice(); for (const fi of list) { const k = FACE_AXIS[fi], s = FACE_SIGN[fi]; if (p[k] * s > 1e-6) q[k] += s * d; } return q; };
// How many rounded edges of each box run along x, y, z; each takes r^2 (1 - pi/4) off the section across it.
const ROUNDS = { e1: [0, 1, 0], adj2: [1, 1, 0], par2: [0, 2, 0], diag2: [0, 2, 0], vert4: [0, 0, 4], top4: [2, 2, 0] };
const CUT = 9 * (1 - Math.PI / 4);
const grown = (name, size) => size[0] * size[1] * size[2] - CUT * ROUNDS[name].reduce((s, n, k) => s + n * size[k], 0);
const sizeAfter = (list, d) => { const s = [20, 20, 20]; for (const fi of list) s[FACE_AXIS[fi]] += d; return s; };

for (const name of Object.keys(ROUNDS)) {
  test(`partly rounded box ${name}: every flat face out and in, exact`, () => {
    const { faces, tris } = solid(name);
    for (let fi = 0; fi < 6; fi++) for (const d of [4, -5]) {
      const r = pushFace(faces, tris, fi, d);
      assert.ok(r.ok, `face ${fi} ${d}: ${r.reason}`);
      slid(r.faces, faces, halfMove([fi], d), `face ${fi} ${d}`);
      const dv = pushVolumeChange(faces, r.analysis, d), want = grown(name, sizeAfter([fi], d)) - grown(name, sizeAfter([], 0));
      assert.ok(near(dv, want), `face ${fi} ${d}: ${dv} vs ${want}`);
    }
  });
  test(`partly rounded box ${name}: several flat faces at once, adjacent and opposite`, () => {
    const { faces, tris } = solid(name);
    for (const list of [[0, 2], [2, 0], [0, 4], [2, 4], [3, 5], [0, 1], [2, 3], [0, 2, 4], [0, 1, 2, 3, 4, 5]]) for (const d of [3, -2]) {
      const r = pushFace(faces, tris, list, d);
      assert.ok(r.ok, `faces ${list} ${d}: ${r.reason}`);
      slid(r.faces, faces, halfMove(list, d), `faces ${list} ${d}`);
      const dv = pushVolumeChange(faces, r.analysis, d), want = grown(name, sizeAfter(list, d)) - grown(name, sizeAfter([], 0));
      assert.ok(near(dv, want), `faces ${list} ${d}: ${dv} vs ${want}`);
    }
  });
}

test('a mitred round pushed itself is refused naming a flat face, which builds', () => {
  const { faces, tris } = solid('adj2');
  assert.match(analyzePushFace(faces, tris, 6).reason, /push a whole wall or a flat face/);
  assert.ok(pushFace(faces, tris, 0, 1).ok);
});

test('a partly rounded box pushed in too far is refused with the distance left, one short of it builds', () => {
  const { faces, tris } = solid('adj2');
  for (const [list, limit] of [[0, 17], [3, 17], [[0, 1], 8.5]]) {
    const bad = pushFace(faces, tris, list, -limit - 0.01);
    assert.equal(bad.kind, 'limit', `${list}: ${bad.reason}`);
    assert.ok(near(bad.limit, limit, 1e-6), `${list}: ${bad.limit} vs ${limit}`);
    assert.ok(pushFace(faces, tris, list, -limit + 0.01).ok, `${list}`);
  }
});

// Walls a push meets besides the box's own: what moves, by how much the volume changes per unit, and how far it can go.
const near3 = (p, k, v) => Math.abs(p[k] - v) < 1e-6;
const shift = (test, k, s, d) => (p) => { const q = p.slice(); if (test(p)) q[k] += s * d; return q; };
const WALLS = {
  hole: [ // a hole of radius 4 from z = 0 up through the top
    ['top', 0, 400 - 16 * Math.PI, (d) => shift((p) => near3(p, 2, 10), 2, 1, d), 10, null],
    ['bottom', 1, 400, (d) => shift((p) => near3(p, 2, -10), 2, -1, d), 10, null],
    ['side +x', 2, 400, (d) => shift((p) => near3(p, 0, 10), 0, 1, d), 6, null],
    ['hole floor', 7, 16 * Math.PI, (d) => shift((p) => near3(p, 2, 0), 2, 1, d), 10, 10],
  ],
  pocket: [ // 6 x 6, floor at z = -2
    ['top', 0, 364, (d) => shift((p) => near3(p, 2, 10), 2, 1, d), 12, null],
    ['side -y', 5, 400, (d) => shift((p) => near3(p, 1, -10), 1, -1, d), 7, null],
    ['floor', 6, 36, (d) => shift((p) => near3(p, 2, -2), 2, 1, d), 8, 12],
    ['wall x = 3', 7, 72, (d) => shift((p) => near3(p, 0, 3), 0, -1, d), 7, 6],
  ],
  slotEdge: [ // a notch x 3..10, y -3..3, down to z = -2, open to the +x face
    ['top', 0, 358, (d) => shift((p) => near3(p, 2, 10), 2, 1, d), 12, null],
    ['notched side', 2, 328, (d) => shift((p) => near3(p, 0, 10), 0, 1, d), 7, null],
    ['notch floor', 6, 42, (d) => shift((p) => near3(p, 2, -2), 2, 1, d), 8, 12],
    ['notch back', 7, 72, (d) => shift((p) => near3(p, 0, 3), 0, 1, d), 13, 7],
    ['notch side', 8, 84, (d) => shift((p) => near3(p, 1, 3), 1, -1, d), 7, 6],
  ],
};
for (const [name, rows] of Object.entries(WALLS)) {
  test(`a trimmed wall, ${name}: the walls extend, exact volume, the limit where a wall ends`, () => {
    const { faces, tris } = solid(name);
    for (const [label, fi, rate, move, inward, outward] of rows) {
      for (const d of [3, -3]) {
        const r = pushFace(faces, tris, fi, d);
        assert.ok(r.ok, `${label} ${d}: ${r.reason}`);
        slid(r.faces, faces, move(d), `${label} ${d}`);
        assert.ok(near(pushVolumeChange(faces, r.analysis, d), rate * d), `${label} ${d}: ${pushVolumeChange(faces, r.analysis, d)} vs ${rate * d}`);
      }
      for (const [sign, limit, direction] of [[-1, inward, 'in'], [1, outward, 'out']]) {
        if (limit === null) continue;
        const bad = pushFace(faces, tris, fi, sign * (limit + 0.01));
        assert.equal(bad.ok, false, `${label}: ${direction} past ${limit} built`);
        assert.equal(bad.direction, direction); assert.ok(near(bad.limit, limit, 1e-6), `${label}: ${bad.limit} vs ${limit}`);
        assert.ok(pushFace(faces, tris, fi, sign * (limit - 0.01)).ok, `${label}: short of ${limit}`);
      }
    }
  });
}

test('a pocket floor and the top pushed together, and two facing walls that meet in the middle', () => {
  const { faces, tris } = solid('pocket');
  const both = pushFace(faces, tris, [0, 6], 3);
  assert.ok(both.ok, both.reason);
  assert.ok(near(pushVolumeChange(faces, both.analysis, 3), 364 * 3 + 36 * 3));
  const bad = pushFace(faces, tris, [7, 8], 3.01);
  assert.equal(bad.kind, 'limit'); assert.ok(near(bad.limit, 3, 1e-6), `${bad.limit}`);
  const ok = pushFace(faces, tris, [7, 8], 2);
  assert.ok(ok.ok, ok.reason); assert.ok(near(pushVolumeChange(faces, ok.analysis, 2), 2 * 2 * 72));
});

test('a flat and a curved face that meet are pushed one at a time', () => {
  const faces = roundSolid(10, 10, 20), tris = roundMesh(faces);
  assert.match(analyzePushFace(faces, tris, [0, 2]).reason, /push them one at a time/);
  assert.ok(pushFace(faces, tris, [1, 2], 3).ok);
});

test('a wall with several control rows along the push keeps them in order when it shortens', () => {
  const { faces, tris } = box();
  // the +x side as a cubic from bottom to top
  const col = (y) => [-10, -10 / 3, 10 / 3, 10].map((z) => [10, y, z, 1]);
  faces[2] = { srf: { degU: 1, degV: 3, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 0, 0, 1, 1, 1, 1], ctrlNet: [col(-10), col(10)] } };
  const r = pushFace(faces, tris, 0, -12);
  assert.ok(r.ok, r.reason);
  for (const row of r.faces[2].srf.ctrlNet) row.forEach((p, i) => assert.ok(near(p[2], -10 + 8 * i / 3), `${row.map((q) => q[2])}`));
});
