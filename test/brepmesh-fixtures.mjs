// Exact B-rep bodies for the brepmesh tests, built from Centina primitives as
// exchange bodies (kernel/exchange.mjs): exact rational surfaces, exact
// pcurves, shared edges, poles as singular trims, seams as one edge used
// twice by one face.
//
// Trim directions and loop orientation are derived from the geometry, not
// typed in: a trim runs along its edge where its pcurve's image starts next
// to the edge's start, and an outer loop is turned counterclockwise in
// (u, v). Each face's `reversed` comes from an outward-direction function.
import { curvePoint, reverseCurve } from '../kernel/curve.mjs';
import { surfacePoint, surfacePointAndPartials } from '../kernel/surface.mjs';
import { makeLine, makeCircle, makeArc, revolve, extrude } from '../kernel/primitives.mjs';
import { joinCurvesC0 } from '../kernel/knots.mjs';

const dom = (c) => [c.knots[c.degree], c.knots[c.knots.length - 1 - c.degree]];
const d3 = (a, b) => Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2);

/** A 2-D pcurve, [u, v, 0, w] control points. */
export function pline(a, b) { return { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[a[0], a[1], 0, 1], [b[0], b[1], 0, 1]] }; }

/** Maps a 3-D curve's control points into (u, v) by an affine map, which a
    rational curve survives exactly. */
export function pcurveByMap(crv, map) {
  return { degree: crv.degree, knots: crv.knots.slice(), ctrlPts: crv.ctrlPts.map((c) => { const [u, v] = map(c); return [u, v, 0, c[3]]; }) };
}

function loopArea(trims, S) {
  let a = 0;
  const pts = [];
  for (const t of trims) {
    const [s0, s1] = dom(t.pc);
    for (let i = 0; i < 64; i++) { const p = curvePoint(t.pc, s0 + (s1 - s0) * i / 64); pts.push(p); }
  }
  for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; a += p[0] * q[1] - q[0] * p[1]; }
  return a / 2;
}

export function makeBodyBuilder(name) {
  const body = { name, surfaces: [], edges: [], faces: [] };
  const builder = {
    body,
    surface(srf) { body.surfaces.push(srf); return body.surfaces.length - 1; },
    edge(curve) {
      const [t0, t1] = dom(curve);
      body.edges.push({ curve, start: curvePoint(curve, t0), end: curvePoint(curve, t1) });
      return body.edges.length - 1;
    },
    // An edge with no 3-D curve: its geometry is pcurve `pc` on surface si.
    edgeOnSurface(si, pc) {
      const S = body.surfaces[si];
      const [s0, s1] = dom(pc);
      const a = curvePoint(pc, s0), b = curvePoint(pc, s1);
      body.edges.push({ curve: null, start: surfacePoint(S, a[0], a[1]), end: surfacePoint(S, b[0], b[1]) });
      return body.edges.length - 1;
    },
    // loops: [[{ edge, pc } | { singular: true, pc }]], outer first.
    // outward(P) -> a vector pointing out of the solid at P.
    face(si, loops, outward) {
      const S = body.surfaces[si];
      const outLoops = loops.map((trims, li) => {
        let ts = trims.map((t) => ({ ...t }));
        const area = loopArea(ts, S);
        if ((li === 0 && area < 0) || (li > 0 && area > 0)) ts = ts.reverse().map((t) => ({ ...t, pc: reverseCurve(t.pc) }));
        return ts.map((t) => {
          if (t.singular) {
            const [s0] = dom(t.pc);
            const q = curvePoint(t.pc, s0);
            return { singular: true, point: surfacePoint(S, q[0], q[1]), curve: t.pc };
          }
          const e = body.edges[t.edge];
          const [s0, s1] = dom(t.pc);
          if (!e.curve) {
            const q0 = curvePoint(t.pc, s0), P0 = surfacePoint(S, q0[0], q0[1]);
            return { edgeIndex: t.edge, reversed: d3(P0, e.end) < d3(P0, e.start), curve: t.pc };
          }
          const [t0, t1] = dom(e.curve);
          const ds = (s1 - s0) * 1e-3, dt = (t1 - t0) * 1e-3;
          const q = curvePoint(t.pc, s0 + ds);
          const P = surfacePoint(S, q[0], q[1]);
          const reversed = d3(P, curvePoint(e.curve, t1 - dt)) < d3(P, curvePoint(e.curve, t0 + dt));
          return { edgeIndex: t.edge, reversed, curve: t.pc };
        });
      });
      // Orientation at the middle of the first real trim.
      const first = outLoops[0].find((t) => !t.singular);
      const [s0, s1] = dom(first.curve);
      const q = curvePoint(first.curve, 0.5 * (s0 + s1));
      const { point, su, sv } = surfacePointAndPartials(S, q[0], q[1]);
      const n = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
      const o = outward(point);
      const reversed = n[0] * o[0] + n[1] * o[1] + n[2] * o[2] < 0;
      body.faces.push({ surfaceIndex: si, reversed, loops: outLoops.map((trims, li) => ({ loopType: li ? 'inner' : 'outer', trims })) });
      return body.faces.length - 1;
    },
  };
  return builder;
}

function bilinear(p00, p10, p01, p11) {
  return { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...p00, 1], [...p01, 1]], [[...p10, 1], [...p11, 1]]] };
}

// The unit square's sides, counterclockwise; fresh curves on every call so a
// test that edits one fixture cannot edit the next.
const SQ_SIDES = [[[0, 0], [1, 0]], [[1, 0], [1, 1]], [[1, 1], [0, 1]], [[0, 1], [0, 0]]];
const sq = (k) => pline(...SQ_SIDES[k]);

// A box face over corners c00, c10, c11, c01 (in (u, v) order), with its four
// edges found or made by corner pair.
function boxFaces(B, corners, faceList, outward, edgeOf, holes = {}) {
  for (const [name, idx] of faceList) {
    const [a, b, c, d] = idx.map((i) => corners[i]);
    const si = B.surface(bilinear(a, b, d, c));
    const sides = [[a, b], [b, c], [c, d], [d, a]];
    const outer = sides.map(([p, q], k) => ({ edge: edgeOf(p, q), pc: sq(k) }));
    B.face(si, [outer, ...(holes[name] ? holes[name](si) : [])], outward);
  }
}

function edgeCache(B) {
  const map = new Map();
  const key = (p) => p.map((x) => x.toFixed(9)).join(',');
  return (p, q) => {
    const k1 = `${key(p)}|${key(q)}`, k2 = `${key(q)}|${key(p)}`;
    if (map.has(k1)) return map.get(k1);
    if (map.has(k2)) return map.get(k2);
    const e = B.edge(makeLine(p, q));
    map.set(k1, e);
    return e;
  };
}

const BOX_FACES = [['bottom', [0, 3, 2, 1]], ['top', [4, 5, 6, 7]], ['front', [0, 1, 5, 4]], ['right', [1, 2, 6, 5]], ['back', [2, 3, 7, 6]], ['left', [3, 0, 4, 7]]];

/** An axis-aligned box: 6 planar faces, 12 edges, 8 vertices. */
export function boxBody(w = 4, d = 3, h = 2) {
  const B = makeBodyBuilder('box');
  const corners = [[0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0], [0, 0, h], [w, 0, h], [w, d, h], [0, d, h]];
  const c = [w / 2, d / 2, h / 2];
  boxFaces(B, corners, BOX_FACES, (P) => [P[0] - c[0], P[1] - c[1], P[2] - c[2]], edgeCache(B));
  return B.body;
}

// A planar cap bounded by a circle: the surface is the square around it, the
// pcurve is the circle mapped into the square's (u, v).
function circleCap(B, circleEdge, circle, z, r, outward) {
  const si = B.surface(bilinear([-r, -r, z], [r, -r, z], [-r, r, z], [r, r, z]));
  const pc = pcurveByMap(circle, (c) => [(c[0] + r) / (2 * r), (c[1] + r) / (2 * r)]);
  return B.face(si, [[{ edge: circleEdge, pc }]], outward);
}

/** A closed cylinder along z: a periodic side with a seam, two capped ends. */
export function cylinderBody(r = 1, h = 3) {
  const B = makeBodyBuilder('cylinder');
  const bottom = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], r);
  const top = makeCircle([0, 0, h], [1, 0, 0], [0, 1, 0], r);
  const side = B.surface(extrude(bottom, [0, 0, 1], h));
  const eb = B.edge(bottom), et = B.edge(top), es = B.edge(makeLine([r, 0, 0], [r, 0, h]));
  const out = (P) => [P[0], P[1], 0];
  B.face(side, [[{ edge: eb, pc: pline([0, 0], [4, 0]) }, { edge: es, pc: pline([4, 0], [4, 1]) }, { edge: et, pc: pline([4, 1], [0, 1]) }, { edge: es, pc: pline([0, 1], [0, 0]) }]], out);
  circleCap(B, eb, bottom, 0, r, () => [0, 0, -1]);
  circleCap(B, et, top, h, r, () => [0, 0, 1]);
  return B.body;
}

/** A sphere: one revolved face, a seam meridian and two poles. */
export function sphereBody(R = 2) {
  const B = makeBodyBuilder('sphere');
  const prof = makeArc([0, 0, 0], [1, 0, 0], [0, 0, 1], R, -Math.PI / 2, Math.PI);
  const srf = revolve(prof, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  const si = B.surface(srf);
  const [u0, u1] = dom(prof);
  const es = B.edge(prof);
  B.face(si, [[
    { edge: es, pc: pline([u0, 0], [u1, 0]) },
    { singular: true, pc: pline([u1, 0], [u1, 4]) },
    { edge: es, pc: pline([u1, 4], [u0, 4]) },
    { singular: true, pc: pline([u0, 4], [u0, 0]) },
  ]], (P) => P);
  return B.body;
}

/** A torus: one face periodic both ways, two seams, one vertex (genus 1). */
export function torusBody(R = 3, r = 1) {
  const B = makeBodyBuilder('torus');
  const prof = makeCircle([R, 0, 0], [1, 0, 0], [0, 0, 1], r);
  const srf = revolve(prof, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI);
  const si = B.surface(srf);
  const e1 = B.edge(prof);
  const e2 = B.edge(makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], R + r));
  B.face(si, [[
    { edge: e1, pc: pline([0, 0], [4, 0]) },
    { edge: e2, pc: pline([4, 0], [4, 4]) },
    { edge: e1, pc: pline([4, 4], [0, 4]) },
    { edge: e2, pc: pline([0, 4], [0, 0]) },
  ]], (P) => { const l = Math.sqrt(P[0] * P[0] + P[1] * P[1]); return [P[0] - R * P[0] / l, P[1] - R * P[1] / l, P[2]]; });
  return B.body;
}

/** A box with a round hole through it along z (genus 1): planar faces with
    a circular inner loop, and a seamed cylindrical hole face. */
export function holedBoxBody(a = 2, h = 1.5, r = 0.7, cx = 0, cy = 0) {
  const B = makeBodyBuilder('holed box');
  const corners = [[-a, -a, 0], [a, -a, 0], [a, a, 0], [-a, a, 0], [-a, -a, h], [a, -a, h], [a, a, h], [-a, a, h]];
  const bottomC = makeCircle([cx, cy, 0], [1, 0, 0], [0, 1, 0], r);
  const topC = makeCircle([cx, cy, h], [1, 0, 0], [0, 1, 0], r);
  const eb = B.edge(bottomC), et = B.edge(topC);
  const toUV = (c) => [(c[0] + a) / (2 * a), (c[1] + a) / (2 * a)];
  const ec = edgeCache(B);
  const out = (P) => [P[0], P[1], P[2] - h / 2];
  boxFaces(B, corners, BOX_FACES.filter(([n]) => n !== 'bottom' && n !== 'top'), out, ec);
  for (const [z, circ, e, nz] of [[0, bottomC, eb, -1], [h, topC, et, 1]]) {
    const c00 = [-a, -a, z], c10 = [a, -a, z], c11 = [a, a, z], c01 = [-a, a, z];
    const si = B.surface(bilinear(c00, c10, c01, c11));
    const outer = [[c00, c10], [c10, c11], [c11, c01], [c01, c00]].map(([p, q], k) => ({ edge: ec(p, q), pc: sq(k) }));
    B.face(si, [outer, [{ edge: e, pc: pcurveByMap(circ, toUV) }]], () => [0, 0, nz]);
  }
  const hole = B.surface(extrude(bottomC, [0, 0, 1], h));
  const es = B.edge(makeLine([cx + r, cy, 0], [cx + r, cy, h]));
  B.face(hole, [[{ edge: eb, pc: pline([0, 0], [4, 0]) }, { edge: es, pc: pline([4, 0], [4, 1]) }, { edge: et, pc: pline([4, 1], [0, 1]) }, { edge: es, pc: pline([0, 1], [0, 0]) }]], (P) => [cx - P[0], cy - P[1], 0]);
  return B.body;
}

/** A capsule: a cylinder with two hemispherical ends, G1 across the two
    circles, so both faces' exact normals agree there. */
export function capsuleBody(r = 1, h = 2) {
  const B = makeBodyBuilder('capsule');
  const c0 = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], r);
  const c1 = makeCircle([0, 0, h], [1, 0, 0], [0, 1, 0], r);
  const e0 = B.edge(c0), e1 = B.edge(c1);
  const es = B.edge(makeLine([r, 0, 0], [r, 0, h]));
  const side = B.surface(extrude(c0, [0, 0, 1], h));
  B.face(side, [[{ edge: e0, pc: pline([0, 0], [4, 0]) }, { edge: es, pc: pline([4, 0], [4, 1]) }, { edge: e1, pc: pline([4, 1], [0, 1]) }, { edge: es, pc: pline([0, 1], [0, 0]) }]], (P) => [P[0], P[1], 0]);
  // Bottom: quarter arc from the south pole up to (r, 0, 0).
  const pb = makeArc([0, 0, 0], [1, 0, 0], [0, 0, 1], r, -Math.PI / 2, Math.PI / 2);
  const sb = B.surface(revolve(pb, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI));
  const eb = B.edge(pb);
  const [b0, b1] = dom(pb);
  B.face(sb, [[{ edge: eb, pc: pline([b0, 0], [b1, 0]) }, { edge: e0, pc: pline([b1, 0], [b1, 4]) }, { edge: eb, pc: pline([b1, 4], [b0, 4]) }, { singular: true, pc: pline([b0, 4], [b0, 0]) }]], (P) => P);
  // Top: quarter arc from (r, 0, h) up to the north pole.
  const pt = makeArc([0, 0, h], [1, 0, 0], [0, 0, 1], r, 0, Math.PI / 2);
  const st = B.surface(revolve(pt, [0, 0, 0], [0, 0, 1], 0, 2 * Math.PI));
  const et = B.edge(pt);
  const [t0, t1] = dom(pt);
  B.face(st, [[{ edge: et, pc: pline([t0, 0], [t1, 0]) }, { singular: true, pc: pline([t1, 0], [t1, 4]) }, { edge: et, pc: pline([t1, 4], [t0, 4]) }, { edge: e1, pc: pline([t0, 4], [t0, 0]) }]], (P) => [P[0], P[1], P[2] - h]);
  return B.body;
}

/** One flat 10 x 10 face with circular holes (open; for the area gate).
    holes: [[cx, cy, r], ...] in world units on the plate. */
export function plateBody(holes, W = 10) {
  const B = makeBodyBuilder('plate');
  const c = [[0, 0, 0], [W, 0, 0], [W, W, 0], [0, W, 0]];
  const si = B.surface(bilinear(c[0], c[1], c[3], c[2]));
  const ec = edgeCache(B);
  const outer = [[c[0], c[1]], [c[1], c[2]], [c[2], c[3]], [c[3], c[0]]].map(([p, q], k) => ({ edge: ec(p, q), pc: sq(k) }));
  const inner = holes.map(([x, y, r]) => {
    const circ = makeCircle([x, y, 0], [1, 0, 0], [0, 1, 0], r);
    const e = B.edge(circ);
    return [{ edge: e, pc: pcurveByMap(circ, (p) => [p[0] / W, p[1] / W]) }];
  });
  B.face(si, [outer, ...inner], () => [0, 0, 1]);
  return B.body;
}

/** A flat ring: a circular outer loop and a concentric circular hole, on a
    plane twice the outer radius wide (open; for the area gate). */
export function annulusBody(R = 4, r = 1.5) {
  const B = makeBodyBuilder('annulus');
  const si = B.surface(bilinear([-R, -R, 0], [R, -R, 0], [-R, R, 0], [R, R, 0]));
  const map = (p) => [(p[0] + R) / (2 * R), (p[1] + R) / (2 * R)];
  const co = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], R), ci = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], r);
  const eo = B.edge(co), ei = B.edge(ci);
  B.face(si, [[{ edge: eo, pc: pcurveByMap(co, map) }], [{ edge: ei, pc: pcurveByMap(ci, map) }]], () => [0, 0, 1]);
  return B.body;
}

// A closed prism over a closed planar profile (z = 0, counterclockwise seen
// from +z): one side face, C0 wherever the profile is, so its corners are
// crease lines inside the face and, at the profile's start, a creased seam;
// two planar caps bounded by the profile itself.
function prismBody(name, profile, h, interior) {
  const B = makeBodyBuilder(name);
  const [t0, t1] = dom(profile);
  const top = { degree: profile.degree, knots: profile.knots.slice(), ctrlPts: profile.ctrlPts.map((c) => [c[0], c[1], h, c[3]]) };
  const side = B.surface(extrude(profile, [0, 0, 1], h));
  const eb = B.edge(profile), et = B.edge(top);
  const p0 = curvePoint(profile, t0);
  const es = B.edge(makeLine(p0, [p0[0], p0[1], h]));
  B.face(side, [[{ edge: eb, pc: pline([t0, 0], [t1, 0]) }, { edge: es, pc: pline([t1, 0], [t1, 1]) }, { edge: et, pc: pline([t1, 1], [t0, 1]) }, { edge: es, pc: pline([t0, 1], [t0, 0]) }]], (P) => [P[0] - interior[0], P[1] - interior[1], 0]);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const c of profile.ctrlPts) { x0 = Math.min(x0, c[0]); y0 = Math.min(y0, c[1]); x1 = Math.max(x1, c[0]); y1 = Math.max(y1, c[1]); }
  const map = (c) => [(c[0] - x0) / (x1 - x0), (c[1] - y0) / (y1 - y0)];
  for (const [z, e, nz] of [[0, eb, -1], [h, et, 1]]) {
    const si = B.surface(bilinear([x0, y0, z], [x1, y0, z], [x0, y1, z], [x1, y1, z]));
    B.face(si, [[{ edge: e, pc: pcurveByMap(profile, map) }]], () => [0, 0, nz]);
  }
  return B.body;
}

/** A square prism whose four sides are one face: three crease lines and a
    creased seam. */
export function squarePrismBody(a = 2, h = 1.5) {
  const pts = [[0, 0, 0], [a, 0, 0], [a, a, 0], [0, a, 0], [0, 0, 0]];
  const profile = { degree: 1, knots: [0, 0, 1, 2, 3, 4, 4], ctrlPts: pts.map((p) => [...p, 1]) };
  return prismBody('square prism', profile, h, [a / 2, a / 2]);
}

/** A D-shaped prism: a half circle joined C0 to its diameter, as one
    degree-2 profile, so one side face carries a crease between curved and
    flat and a creased seam. */
export function dPrismBody(r = 1.2, h = 1) {
  const arc = makeArc([0, 0, 0], [1, 0, 0], [0, 1, 0], r, 0, Math.PI);
  const line = makeLine([-r, 0, 0], [r, 0, 0]);
  return prismBody('D prism', joinCurvesC0([arc, line]), h, [0, r / 2]);
}

/** An open plate folded once (an extruded two-segment polyline, so a crease
    line at u = 1 inside its one face) with an elliptical hole across the
    fold. Its edges have no 3-D curves: each is its pcurve on the plate. */
export function foldedPlateBody() {
  const B = makeBodyBuilder('folded plate');
  const profile = { degree: 1, knots: [0, 0, 1, 2, 2], ctrlPts: [[0, 0, 0, 1], [3, 0, 0, 1], [5, 0, 2, 1]] };
  const si = B.surface(extrude(profile, [0, 1, 0], 4));
  const corners = [[0, 0], [2, 0], [2, 1], [0, 1]];
  const outer = corners.map((c, i) => { const pc = pline(c, corners[(i + 1) % 4]); return { edge: B.edgeOnSurface(si, pc), pc }; });
  const hc = makeCircle([1, 0.5, 0], [0.3, 0, 0], [0, 0.2, 0], 1);
  const hole = { degree: hc.degree, knots: hc.knots, ctrlPts: hc.ctrlPts.map((c) => [c[0], c[1], 0, c[3]]) };
  B.face(si, [outer, [{ edge: B.edgeOnSurface(si, hole), pc: hole }]], () => [0, 0, 1]);
  return B.body;
}

/** Every closed fixture with its genus and points inside its material. */
export function closedFixtures() {
  return [
    { name: 'box', body: boxBody(), genus: 0, interior: [[2, 1.5, 1], [0.1, 2.9, 1.9]] },
    { name: 'cylinder', body: cylinderBody(), genus: 0, interior: [[0, 0, 1.5], [0.5, 0.2, 0.3]] },
    { name: 'sphere', body: sphereBody(), genus: 0, interior: [[0, 0, 0], [0.5, -0.7, 1]] },
    { name: 'torus', body: torusBody(), genus: 1, interior: [[3, 0, 0], [0, -3.2, 0.3]] },
    { name: 'holed box', body: holedBoxBody(), genus: 1, interior: [[1.4, 0, 0.75], [-1.2, 1.2, 0.3]] },
    { name: 'capsule', body: capsuleBody(), genus: 0, interior: [[0, 0, 1], [0, 0, -0.5], [0.3, 0, 2.6]] },
    { name: 'square prism', body: squarePrismBody(), genus: 0, interior: [[1, 1, 0.75], [1.9, 0.1, 1.4]] },
    { name: 'D prism', body: dPrismBody(), genus: 0, interior: [[0, 0.6, 0.5], [-1.1, 0.05, 0.9]] },
  ];
}

/** An L-shaped prism: a closed degree-1 polyline extruded, so the six sides are
    one face with five crease lines and a creased seam, plus two L caps. */
export function lPrismBody(h = 90) {
  const pts = [[0, 0, 0], [120, 0, 0], [120, 40, 0], [40, 40, 0], [40, 120, 0], [0, 120, 0], [0, 0, 0]];
  const profile = { degree: 1, knots: [0, 0, 1, 2, 3, 4, 5, 6, 6], ctrlPts: pts.map((p) => [...p, 1]) };
  return prismBody('L prism', profile, h, [30, 30]);
}

/** The L prism as a modeller writes it: the wall a degree-3-in-v extrusion of
    the closed profile, every profile segment its own edge between corner
    vertices, one seam edge used twice, and each cap bounded by the six
    segment edges. */
export function lSegmentedPrismBody(h = 90) {
  const P = [[0, 0], [120, 0], [120, 40], [40, 40], [40, 120], [0, 120], [0, 0]];
  const profile = { degree: 1, knots: [0, 0, 1, 2, 3, 4, 5, 6, 6], ctrlPts: P.map((p) => [p[0], p[1], 0, 1]) };
  const B = makeBodyBuilder('L segmented prism');
  const side = B.surface(extrude(profile, [0, 0, 1], h, 0, 3));
  const lo = [], hi = [];
  for (let i = 0; i < 6; i++) {
    // Edges run both ways round the profile, as a sewn solid's do: the far
    // bottom edges and the near top ones are stored against the loop.
    const seg = (z, flip) => (flip ? makeLine([...P[i + 1], z], [...P[i], z]) : makeLine([...P[i], z], [...P[i + 1], z]));
    lo.push(B.edge(seg(0, i >= 3)));
    hi.push(B.edge(seg(h, i < 3)));
  }
  const seam = B.edge(makeLine([0, 0, 0], [0, 0, h]));
  const loop = [];
  for (let i = 0; i < 6; i++) loop.push({ edge: lo[i], pc: pline([i, 0], [i + 1, 0]) });
  loop.push({ edge: seam, pc: pline([6, 0], [6, 1]) });
  for (let i = 5; i >= 0; i--) loop.push({ edge: hi[i], pc: pline([i + 1, 1], [i, 1]) });
  loop.push({ edge: seam, pc: pline([0, 1], [0, 0]) });
  B.face(side, [loop], (Q) => [Q[0] - 50, Q[1] - 50, 0]);
  const map = (c) => [c[0] / 120, c[1] / 120];
  const plane = (z) => B.surface({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[0, 0, z, 1], [0, 120, z, 1]], [[120, 0, z, 1], [120, 120, z, 1]]] });
  for (const [z, es, nz] of [[0, lo, -1], [h, hi, 1]]) {
    const trims = es.map((e, i) => ({ edge: e, pc: pline(map(P[i]), map(P[i + 1])) }));
    B.face(plane(z), [trims], () => [0, 0, nz]);
  }
  return B.body;
}
