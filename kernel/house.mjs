// House parts — closed planar polyhedra for walls, roofs, courses, windows,
// mitered runs and miter joins.
//
// Every builder returns SOLIDS in one plain shape:
//   { faces: [{ outer: [[x,y,z], ...], holes: [[[x,y,z], ...], ...] }], part, tone }
// Each face is planar. Its outer loop winds counter-clockwise seen from
// outside the solid (Newell normal points out), and each hole winds the other
// way. Edges match edge-for-edge between faces, except that a hole's edges
// meet the reveal faces that line it. `solidCheck` measures both.
//
// Units are the document's (millimetres). Z is up. Nothing here knows about
// NURBS, three.js or the page; the app turns each face into a planar trimmed
// face and each solid into a PolySurface.

import { buildPlanarArrangement, mergeFaces } from './arrangement.mjs';

const EPS = 1e-7;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a); return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]; };

// ---------------------------------------------------------------- 2D helpers
export function area2D(poly) {
  let a = 0;
  for (let i = 0, n = poly.length; i < n; i++) { const p = poly[i], q = poly[(i + 1) % n]; a += p[0] * q[1] - q[0] * p[1]; }
  return a / 2;
}
const ccw = (poly) => (area2D(poly) < 0 ? poly.slice().reverse() : poly.slice());
const cw = (poly) => (area2D(poly) > 0 ? poly.slice().reverse() : poly.slice());
export function pointInPolygon2D(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
// Drops repeated points and points on a straight run, so a merged region's
// boundary keeps only its corners.
export function simplifyLoop2D(poly, tol = 1e-6) {
  let pts = [];
  for (const p of poly) if (!pts.length || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > tol) pts.push(p);
  if (pts.length > 1 && Math.hypot(pts[0][0] - pts[pts.length - 1][0], pts[0][1] - pts[pts.length - 1][1]) <= tol) pts.pop();
  let changed = true;
  while (changed && pts.length > 3) {
    changed = false;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[(i + pts.length - 1) % pts.length], b = pts[i], c = pts[(i + 1) % pts.length];
      const ab = Math.hypot(b[0] - a[0], b[1] - a[1]), bc = Math.hypot(c[0] - b[0], c[1] - b[1]);
      const crossz = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(crossz) <= tol * Math.max(ab + bc, 1)) { pts.splice(i, 1); changed = true; break; }
    }
  }
  return pts;
}
// A point strictly inside a simple polygon: the middle of the widest span of
// a horizontal line through the polygon's middle height.
export function interiorPoint2D(poly, holes = []) {
  const ys = [...poly, ...holes.flat()].map((p) => p[1]).sort((a, b) => a - b);
  let best = null;
  const tryY = (y) => {
    const xs = [];
    for (const loop of [poly, ...holes]) for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      if ((a[1] > y) !== (b[1] > y)) xs.push(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
    }
    xs.sort((a, b) => a - b);
    for (let i = 0; i + 1 < xs.length; i += 2) if (!best || xs[i + 1] - xs[i] > best.w) best = { w: xs[i + 1] - xs[i], x: (xs[i] + xs[i + 1]) / 2, y };
  };
  for (let i = 0; i + 1 < ys.length; i++) if (ys[i + 1] - ys[i] > 1e-9) tryY((ys[i] + ys[i + 1]) / 2);
  return best ? [best.x, best.y] : null;
}

// ---------------------------------------------------------------- faces and solids
function newell(loop) {
  const n = [0, 0, 0];
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]); n[1] += (a[2] - b[2]) * (a[0] + b[0]); n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return n;
}
export function faceNormal(face) { return norm(newell(face.outer)); }
// A face whose outer loop turns toward `out` and whose holes turn away.
function faceToward(outer, out, holes = []) {
  const o = dot(newell(outer), out) < 0 ? outer.slice().reverse() : outer.slice();
  return { outer: o, holes: holes.map((h) => (dot(newell(h), out) > 0 ? h.slice().reverse() : h.slice())) };
}
export function solidVolume(solid) {
  let v = 0;
  const o = solid.faces[0]?.outer[0];
  for (const f of solid.faces) for (const loop of [f.outer, ...(f.holes || [])]) {
    const l = loop.map((p) => [p[0] - o[0], p[1] - o[1], p[2] - o[2]]);
    for (let i = 1; i + 1 < l.length; i++) v += dot(l[0], cross(l[i], l[i + 1]));
  }
  return v / 6;
}
function orientOut(solid) {
  if (solidVolume(solid) < 0) solid.faces = solid.faces.map((f) => ({ outer: f.outer.slice().reverse(), holes: (f.holes || []).map((h) => h.slice().reverse()) }));
  return solid;
}
// Closedness and planarity, measured: every directed edge must be met by its
// reverse (a T-junction counts its sub-segments), and every loop must lie
// within `tol` of its face plane.
export function solidCheck(solid, tol = 1e-4) {
  const key = (p) => p.map((c) => Math.round(c / tol)).join(',');
  const segs = [];
  let planar = 0;
  for (const f of solid.faces) {
    const n = norm(newell(f.outer));
    const d = dot(n, f.outer[0]);
    for (const loop of [f.outer, ...(f.holes || [])]) {
      for (const p of loop) planar = Math.max(planar, Math.abs(dot(n, p) - d));
      for (let i = 0; i < loop.length; i++) segs.push([loop[i], loop[(i + 1) % loop.length]]);
    }
  }
  // Split every segment at every vertex lying on it, then pair halves.
  const verts = new Map();
  for (const [a] of segs) verts.set(key(a), a);
  const all = [...verts.values()];
  const counts = new Map();
  for (const [a, b] of segs) {
    const d = sub(b, a), L = len(d);
    if (L < tol) continue;
    const u = scl(d, 1 / L);
    const ts = [0, L];
    for (const p of all) {
      const t = dot(sub(p, a), u);
      if (t > tol && t < L - tol && len(sub(add(a, scl(u, t)), p)) < tol) ts.push(t);
    }
    ts.sort((x, y) => x - y);
    for (let i = 0; i + 1 < ts.length; i++) {
      const k = `${key(add(a, scl(u, ts[i])))}>${key(add(a, scl(u, ts[i + 1])))}`;
      counts.set(k, (counts.get(k) || 0) + 1);
    }
  }
  let open = 0;
  for (const [k, c] of counts) {
    const [a, b] = k.split('>');
    if ((counts.get(`${b}>${a}`) || 0) !== c) open++;
  }
  return { closed: open === 0, open, planar, volume: solidVolume(solid), faces: solid.faces.length };
}

// A prism between two loops of equal length (`base` and `top`, point i over
// point i). The side quads are planar when each pair of matching edges is
// parallel, as it is for every builder here.
export function prismSolid(base, top, extra = {}) {
  const n = base.length;
  const faces = [{ outer: base.slice().reverse(), holes: [] }, { outer: top.slice(), holes: [] }];
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; faces.push({ outer: [base[i], base[j], top[j], top[i]], holes: [] }); }
  return orientOut({ faces, ...extra });
}
// The plane z = a x + b y + c through 3D points by least squares, and the
// farthest any point lies off it (vertical distance). A plan that is a line has
// no such plane.
export function planeThrough(pts) {
  const n = pts.length;
  if (n < 3) return { why: 'a plane needs three points' };
  const mx = pts.reduce((s, q) => s + q[0], 0) / n, my = pts.reduce((s, q) => s + q[1], 0) / n, mz = pts.reduce((s, q) => s + (q[2] || 0), 0) / n;
  let sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0;
  for (const q of pts) { const x = q[0] - mx, y = q[1] - my, z = (q[2] || 0) - mz; sxx += x * x; sxy += x * y; syy += y * y; sxz += x * z; syz += y * z; }
  const det = sxx * syy - sxy * sxy;
  if (!(Math.abs(det) > 1e-9 * Math.max(1, sxx * syy))) return { why: 'the points lie on one line in plan' };
  const a = (sxz * syy - syz * sxy) / det, b = (syz * sxx - sxz * sxy) / det, c = mz - a * mx - b * my;
  const off = Math.max(...pts.map((q) => Math.abs(a * q[0] + b * q[1] + c - (q[2] || 0))));
  return { plane: [a, b, c], off };
}
// A box in a frame: s along S, t along T, w along N (S, T, N unit and square).
export function frameBox(frame, s0, s1, t0, t1, w0, w1, extra = {}) {
  const P = (s, t, w) => add(add(add(frame.O, scl(frame.S, s)), scl(frame.T, t)), scl(frame.N, w));
  if (Math.abs(s1 - s0) < 1e-6 || Math.abs(t1 - t0) < 1e-6 || Math.abs(w1 - w0) < 1e-6) return null;
  return prismSolid([P(s0, t0, w0), P(s1, t0, w0), P(s1, t1, w0), P(s0, t1, w0)], [P(s0, t0, w1), P(s1, t0, w1), P(s1, t1, w1), P(s0, t1, w1)], extra);
}
// A planar region (outer + holes, in a frame's (s, t)) raised along N from
// `w0(s,t)` to `w1(s,t)`, each a linear function, so both caps stay planar.
export function slabSolid(frame, outer2, holes2, w0, w1, extra = {}) {
  const P = (s, t, w) => add(add(add(frame.O, scl(frame.S, s)), scl(frame.T, t)), scl(frame.N, w));
  const o = ccw(outer2), hs = (holes2 || []).map(cw);
  const lo = (p) => P(p[0], p[1], w0(p[0], p[1])), hi = (p) => P(p[0], p[1], w1(p[0], p[1]));
  const faces = [
    { outer: o.map(lo).reverse(), holes: hs.map((h) => h.map(lo).reverse()) },
    { outer: o.map(hi), holes: hs.map((h) => h.map(hi)) },
  ];
  for (const loop of [o, ...hs]) for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length];
    faces.push({ outer: [lo(a), lo(b), hi(b), hi(a)], holes: [] });
  }
  return orientOut({ faces, ...extra });
}

/* A slab with openings and no holed face. The outline is cut along every
   opening's sides, sill and head, right across; the cells outside the openings
   are the front and back faces, and each cell edge with no kept cell across it is
   a side. Every face is then a simple loop, which a Brep sewer reads cleanly, and
   front, back and sides meet edge for edge. */
export function slabSolidCells(frame, outer2, holes2, thickness, extra = {}) {
  const all = [outer2, ...holes2].flat();
  const x0 = Math.min(...all.map((q) => q[0])) - 1, x1 = Math.max(...all.map((q) => q[0])) + 1;
  const y0 = Math.min(...all.map((q) => q[1])) - 1, y1 = Math.max(...all.map((q) => q[1])) + 1;
  const segs = [outer2, ...holes2].flatMap(polySegments);
  for (const h of holes2) {
    for (const x of [...new Set(h.map((q) => q[0]))]) segs.push([[x, y0], [x, y1]]);
    for (const y of [...new Set(h.map((q) => q[1]))]) segs.push([[x0, y], [x1, y]]);
  }
  const span = Math.max(x1 - x0, y1 - y0);
  const { arr, cells } = arrangementCells(segs, 1e-7 * span);
  const keep = (x, y) => pointInPolygon2D(outer2, x, y) && !holes2.some((h) => pointInPolygon2D(h, x, y));
  const loops = cells.filter((c) => c && keep(c.pt[0], c.pt[1])).map((c) => simplifyLoop2D(ccw(arr.faces[c.i].outer), 1e-9));
  const P = (q, w) => add(add(add(frame.O, scl(frame.S, q[0])), scl(frame.T, q[1])), scl(frame.N, w));
  const key = (a, b) => `${a[0].toFixed(4)},${a[1].toFixed(4)}>${b[0].toFixed(4)},${b[1].toFixed(4)}`;
  const edges = new Set();
  for (const l of loops) for (let i = 0; i < l.length; i++) edges.add(key(l[i], l[(i + 1) % l.length]));
  const faces = [];
  for (const l of loops) {
    faces.push({ outer: l.map((q) => P(q, 0)).reverse(), holes: [] });
    faces.push({ outer: l.map((q) => P(q, thickness)), holes: [] });
    for (let i = 0; i < l.length; i++) {
      const a = l[i], b = l[(i + 1) % l.length];
      if (edges.has(key(b, a))) continue;
      faces.push({ outer: [P(a, 0), P(b, 0), P(b, thickness), P(a, thickness)], holes: [] });
    }
  }
  return orientOut({ faces, ...extra });
}

// ---------------------------------------------------------------- regions
// The cells of an arrangement of 2D segments, each with a point inside.
function arrangementCells(segments, weld) {
  const arr = buildPlanarArrangement(segments, { weldTolerance: weld });
  const cells = arr.faces.map((f, i) => {
    if (Math.abs(area2D(f.outer)) < weld * weld) return null;
    const pt = interiorPoint2D(f.outer, f.holes);
    return pt ? { i, pt } : null;
  });
  return { arr, cells };
}
// Groups labelled cells into connected regions of one label and merges each
// group into polygons with holes. `label(pt)` returns a key or null.
function regionsByLabel(arr, cells, label) {
  const lab = cells.map((c) => (c ? label(c.pt) : null));
  const seen = new Set(), out = [];
  for (let i = 0; i < lab.length; i++) {
    if (lab[i] == null || seen.has(i)) continue;
    const group = [], stack = [i]; seen.add(i);
    while (stack.length) {
      const k = stack.pop(); group.push(k);
      for (const nb of arr.adjacency[k]) if (!seen.has(nb) && lab[nb] === lab[i]) { seen.add(nb); stack.push(nb); }
    }
    for (const f of mergeFaces(arr, group)) {
      const outer = simplifyLoop2D(ccw(f.outer));
      if (outer.length < 3 || Math.abs(area2D(outer)) < 1e-6) continue;
      out.push({ label: lab[i], outer, holes: (f.holes || []).map((h) => simplifyLoop2D(cw(h))).filter((h) => h.length >= 3) });
    }
  }
  return out;
}
const polySegments = (loop) => loop.map((p, i) => [p, loop[(i + 1) % loop.length]]);

// ---------------------------------------------------------------- walls
// A plan outline (closed, either winding) and the side of it the wall stands
// on. Returns the two faces' plan loops, CCW, mitred at every corner.
function offsetLoop(poly, d) {
  const n = poly.length, out = [];
  for (let i = 0; i < n; i++) {
    const a = poly[(i + n - 1) % n], b = poly[i], c = poly[(i + 1) % n];
    const d0 = norm([b[0] - a[0], b[1] - a[1], 0]), d1 = norm([c[0] - b[0], c[1] - b[1], 0]);
    const n0 = [d0[1], -d0[0]], n1 = [d1[1], -d1[0]];   // right of travel = outward for CCW
    const m = [n0[0] + n1[0], n0[1] + n1[1]];
    const k = 1 + n0[0] * n1[0] + n0[1] * n1[1];
    if (k < 1e-6) return null;                           // a fold back on itself has no miter
    out.push([b[0] + d * m[0] / k, b[1] + d * m[1] / k]);
  }
  return out;
}
export function wallLoops(outline, thickness, side = 'inside') {
  const o = ccw(simplifyLoop2D(outline));
  if (o.length < 3) return { why: 'the outline needs three corners' };
  const outD = side === 'inside' ? 0 : side === 'outside' ? thickness : thickness / 2;
  const outer = offsetLoop(o, outD), inner = offsetLoop(o, outD - thickness);
  if (!outer || !inner) return { why: 'the outline folds back on itself' };
  // An inset past the far side turns edges round; one flipped axis shows as a negative area, two as a positive one.
  const turned = inner.some((q, i) => { const r = inner[(i + 1) % inner.length], a = o[i], b = o[(i + 1) % o.length];
    return (r[0] - q[0]) * (b[0] - a[0]) + (r[1] - q[1]) * (b[1] - a[1]) <= 0; });
  if (area2D(inner) <= 0 || turned) return { why: 'the wall is thicker than the outline is wide' };
  return { outline: o, outer, inner };
}
// One closed wall ring from z0 to z0 + height, its openings cut through.
// An opening is { edge, at, width, height, sill }: `at` is its middle measured
// along that outline edge from the edge's first corner, `sill` its bottom above
// z0. Returns { solid, openings: [{ frame, width, height, ... }], loop } or { why };
// `loop` is the outline as the edges are counted: counter-clockwise, collinear corners dropped.
// `heights` ({ edge from 0: height }) stands a side taller or lower than `height`; where two
// sides of unequal height meet, the taller one's mitre is closed by an end face above the lower.
export function wallSolid(outline, p) {
  const T = p.thickness, z0 = p.z0 || 0, z1 = z0 + p.height;
  // SOLID: the whole outline filled, a base slab or a floor, from z0 to z1.
  // A `plane` [a, b, c] tilts it: the underside at z = a x + b y + c, the top `height` above.
  // `holes` (plan loops inside the outline) go right through it: a stair well, a chimney.
  if (p.solid) {
    const o = ccw(simplifyLoop2D(outline));
    if (o.length < 3) return { why: 'the outline needs three corners' };
    const zb = (q) => (p.plane ? p.plane[0] * q[0] + p.plane[1] * q[1] + p.plane[2] : z0);
    const holes = (p.holes || []).map((h) => simplifyLoop2D(h)).filter((h) => h.length >= 3);
    for (const h of holes) if (!h.every((q) => pointInPolygon2D(o, q[0], q[1]))) return { why: 'a hole runs past the slab’s outline' };
    if (holes.length) {
      const flat = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 1, 0], N: [0, 0, 1] };
      return { solid: slabSolid(flat, o, holes, (x, y) => zb([x, y]), (x, y) => zb([x, y]) + p.height, { part: 'Slab' }), openings: [], outer: o, inner: o, loop: o };
    }
    return { solid: prismSolid(o.map((q) => [q[0], q[1], zb(q)]), o.map((q) => [q[0], q[1], zb(q) + p.height]), { part: 'Slab' }), openings: [], outer: o, inner: o, loop: o };
  }
  const L = wallLoops(outline, T, p.side || 'inside');
  if (L.why) return L;
  const { outer, inner, outline: o } = L;
  const n = o.length;
  const hOf = (i) => { const h = p.heights && p.heights[i]; return h > 0 ? h : p.height; };
  const top = Array.from({ length: n }, (_, i) => z0 + hOf(i));
  // SKIPPED SIDES (`skip`, edges from 0) stand no wall: the sides each side of one end on their corner's mitre.
  const skip = new Set((p.skip || []).map((e) => ((e | 0) % n + n) % n));
  if (skip.size >= n) return { why: 'every side is skipped' };
  const holesOuter = Array.from({ length: n }, () => []);
  const placed = [];
  for (const op of p.openings || []) {
    const e = ((op.edge | 0) % n + n) % n;
    if (skip.has(e)) return { why: `opening ${placed.length + 1} is on edge ${e + 1}, which is skipped` };
    if (op.arch > 0) return { why: `opening ${placed.length + 1} is arched; an arched opening goes in a gable (Roof → Gable windows)` };
    const A = outer[e], B = outer[(e + 1) % n], Ai = inner[e], Bi = inner[(e + 1) % n];
    const d = norm([B[0] - A[0], B[1] - A[1], 0]);
    const nOut = [d[1], -d[0], 0];
    // Measured along the outline edge, then carried square across to each face.
    const oa = o[e], ob = o[(e + 1) % n];
    const edgeLen = Math.hypot(ob[0] - oa[0], ob[1] - oa[1]);
    const s0 = op.at - op.width / 2, s1 = op.at + op.width / 2;
    const zs = z0 + op.sill, zt = zs + op.height;
    if (s0 < 0 || s1 > edgeLen || op.width <= 0 || op.height <= 0) return { why: `opening ${placed.length + 1} runs past edge ${e + 1}'s ends` };
    if (zs < z0 - EPS || zt > top[e] + EPS) return { why: `opening ${placed.length + 1} runs past the wall's height` };
    // The point at outline distance s, carried square across onto the face line through `base`.
    const along = (base, s) => { const k = (oa[0] + d[0] * s - base[0]) * d[0] + (oa[1] + d[1] * s - base[1]) * d[1]; return [base[0] + d[0] * k, base[1] + d[1] * k]; };
    // Each face's own corner-to-corner span along d must contain the opening.
    for (const [F0, F1] of [[A, B], [Ai, Bi]]) {
      const q0 = along(F0, s0), q1 = along(F0, s1);
      const t0 = dot([q0[0] - F0[0], q0[1] - F0[1], 0], d), t1 = dot([q1[0] - F0[0], q1[1] - F0[1], 0], d);
      const fl = Math.hypot(F1[0] - F0[0], F1[1] - F0[1]);
      if (t0 < -EPS || t1 > fl + EPS) return { why: `opening ${placed.length + 1} reaches into the corner at edge ${e + 1}` };
    }
    const po = (s, z) => { const q = along(A, s); return [q[0], q[1], z]; };
    for (const q of holesOuter[e]) if (s0 < q.s1 - EPS && s1 > q.s0 + EPS && zs < q.zt - EPS && zt > q.zs + EPS) return { why: `openings ${placed.length + 1} and another overlap on edge ${e + 1}` };
    holesOuter[e].push({ s0, s1, zs, zt });
    placed.push({ edge: e, at: op.at, width: op.width, height: op.height, sill: op.sill, kind: op.kind || 'window',
      frame: { O: po(op.at, zs), S: d, T: [0, 0, 1], N: nOut }, depth: T });
  }
  /* No face carries a hole. Each side is a grid of plain quads, cut along the
     edge at every opening's jambs and up the wall at every sill and head anywhere
     in the wall, skipping the cells an opening takes. The heights are shared by
     every side, so two sides meet at a corner edge for edge; the reveals are cut
     at the same lines, and the top and bottom are a trapezoid a side carrying the
     jamb points. Every face is then a simple loop. Courses joins the coplanar quads
     back into one face with holes (coplanarRegion). */
  const levels = [...new Set([z0, ...top, ...holesOuter.flat().flatMap((h) => [h.zs, h.zt])])].sort((x, y) => x - y);
  const levelsTo = (zt) => levels.filter((z) => z <= zt + EPS);
  const jambs = (e) => [...new Set(holesOuter[e].flatMap((h) => [h.s0, h.s1]))].sort((x, y) => x - y);
  const edgeFrame = (i) => {
    const a = o[i], b = o[(i + 1) % n];
    const dd = norm([b[0] - a[0], b[1] - a[1], 0]);
    const along = (base, s) => { const k = (a[0] + dd[0] * s - base[0]) * dd[0] + (a[1] + dd[1] * s - base[1]) * dd[1]; return [base[0] + dd[0] * k, base[1] + dd[1] * k]; };
    const sOf = (q) => (q[0] - a[0]) * dd[0] + (q[1] - a[1]) * dd[1];
    return { dd, along, sOf };
  };
  const faces = [];
  const sideOf = [];   // the side each face belongs to, to part runs of kept sides into solids
  const up = [0, 0, 1], down = [0, 0, -1];
  // The top and bottom: one trapezoid a side, mitred corner to corner, carrying the jamb points.
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (skip.has(i)) continue;
    const { along } = edgeFrame(i);
    const os = [outer[i], ...jambs(i).map((c) => along(outer[i], c)), outer[j]];
    const is = [inner[i], ...jambs(i).map((c) => along(inner[i], c)), inner[j]];
    const plan = [...os, ...is.reverse()];
    faces.push(faceToward(plan.map((q) => [q[0], q[1], z0]), down));
    faces.push(faceToward(plan.map((q) => [q[0], q[1], top[i]]), up));
    sideOf.push(i, i);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (skip.has(i)) continue;
    const { dd, along, sOf } = edgeFrame(i);
    // An end on a mitre where the next or previous side is skipped, cut at every level so it meets the faces edge for edge.
    // A side standing taller than its kept neighbour closes its mitre above the neighbour's top the same way.
    for (const [k, other, dir] of [[i, (i + n - 1) % n, scl(dd, -1)], [j, j, dd]]) {
      const from = skip.has(other) ? z0 : top[other];
      if (from >= top[i] - EPS) continue;
      const lv = levelsTo(top[i]).filter((z) => z >= from - EPS);
      for (let m = 0; m + 1 < lv.length; m++) {
        const za = lv[m], zb = lv[m + 1];
        faces.push(faceToward([[outer[k][0], outer[k][1], za], [inner[k][0], inner[k][1], za], [inner[k][0], inner[k][1], zb], [outer[k][0], outer[k][1], zb]], dir));
      }
    }
    const nOut = [dd[1], -dd[0], 0];
    const js = jambs(i), hs = holesOuter[i];
    const inHole = (s, z) => hs.some((h) => s > h.s0 && s < h.s1 && z > h.zs && z < h.zt);
    for (const [F0, F1, sign] of [[outer[i], outer[j], 1], [inner[i], inner[j], -1]]) {
      const cols = [sOf(F0), ...js, sOf(F1)];
      const at = (k) => (k === 0 ? F0 : k === cols.length - 1 ? F1 : along(F0, cols[k]));
      const lv = levelsTo(top[i]);
      for (let k = 0; k + 1 < cols.length; k++) {
        const p0 = at(k), p1 = at(k + 1), sm = (cols[k] + cols[k + 1]) / 2;
        for (let m = 0; m + 1 < lv.length; m++) {
          const za = lv[m], zb = lv[m + 1];
          if (inHole(sm, (za + zb) / 2)) continue;
          faces.push(faceToward([[p0[0], p0[1], za], [p1[0], p1[1], za], [p1[0], p1[1], zb], [p0[0], p0[1], zb]], scl(nOut, sign)));
        }
      }
    }
    // Reveals, cut at the same jambs and levels as the faces they meet.
    const po = (s, z) => { const q = along(outer[i], s); return [q[0], q[1], z]; };
    const pi = (s, z) => { const q = along(inner[i], s); return [q[0], q[1], z]; };
    for (const h of hs) {
      const sCuts = [h.s0, ...js.filter((c) => c > h.s0 + EPS && c < h.s1 - EPS), h.s1];
      const zCuts = [h.zs, ...levels.filter((z) => z > h.zs + EPS && z < h.zt - EPS), h.zt];
      for (let k = 0; k + 1 < sCuts.length; k++) {
        const sa = sCuts[k], sb = sCuts[k + 1];
        faces.push(faceToward([po(sa, h.zs), po(sb, h.zs), pi(sb, h.zs), pi(sa, h.zs)], up));
        faces.push(faceToward([po(sa, h.zt), po(sb, h.zt), pi(sb, h.zt), pi(sa, h.zt)], down));
      }
      for (let k = 0; k + 1 < zCuts.length; k++) {
        const za = zCuts[k], zb = zCuts[k + 1];
        faces.push(faceToward([po(h.s0, za), pi(h.s0, za), pi(h.s0, zb), po(h.s0, zb)], dd));
        faces.push(faceToward([po(h.s1, za), pi(h.s1, za), pi(h.s1, zb), po(h.s1, zb)], scl(dd, -1)));
      }
    }
    while (sideOf.length < faces.length) sideOf.push(i);
  }
  // CORNER BOARDS (`corners`, their width): an L of two boards on every outside corner, proud of the siding.
  const trims = [];
  if (p.corners > 0) {
    const Wc = p.corners, tc = p.cornerThick ?? 32;
    for (let k = 0; k < n; k++) {
      const prev = (k + n - 1) % n;
      // A corner beside a skipped side keeps its boards: a gable-end wall stands there.
      if (skip.has(k) && skip.has(prev)) continue;
      const d0 = norm([o[k][0] - o[prev][0], o[k][1] - o[prev][1], 0]), d1 = norm([o[(k + 1) % n][0] - o[k][0], o[(k + 1) % n][1] - o[k][1], 0]);
      if (d0[0] * d1[1] - d0[1] * d1[0] <= 1e-9) continue;   // an inside corner
      const c = outer[k], n0 = [d0[1], -d0[0]], n1 = [d1[1], -d1[0]];
      for (const [dir, nn] of [[d1, n1], [scl(d0, -1), n0]]) {
        const q = [[c[0], c[1]], [c[0] + dir[0] * Wc, c[1] + dir[1] * Wc], [c[0] + dir[0] * Wc + nn[0] * tc, c[1] + dir[1] * Wc + nn[1] * tc], [c[0] + nn[0] * tc, c[1] + nn[1] * tc]];
        const zc = Math.min(skip.has(k) ? Infinity : top[k], skip.has(prev) ? Infinity : top[prev]);
        trims.push(prismSolid(q.map((v) => [v[0], v[1], z0]), q.map((v) => [v[0], v[1], zc]), { part: 'Corner' }));
      }
    }
  }
  if (!skip.size) return { solid: orientOut({ faces, part: 'Wall' }), trims, openings: placed, outer, inner, loop: o };
  // One solid per run of kept sides.
  const runs = [];
  const start = [...Array(n).keys()].find((i) => skip.has((i + n - 1) % n) && !skip.has(i));
  for (let k = 0, cur = null; k < n; k++) {
    const i = (start + k) % n;
    if (skip.has(i)) { cur = null; continue; }
    if (!cur) { cur = []; runs.push(cur); }
    cur.push(i);
  }
  const solids = runs.map((run) => orientOut({ faces: faces.filter((_, f) => run.includes(sideOf[f])), part: 'Wall' }));
  return { solid: solids[0], solids, trims, openings: placed, outer, inner, loop: o };
}

// ---------------------------------------------------------------- mitered runs
// A profile (closed 2D polygon in (side, up), side to the right of travel)
// swept along a polyline as one piece per segment, each cut at its ends on
// the plane that bisects the corner, so neighbours meet face to face. An open
// run's ends are square unless `squareEnds` is false at that end. `up` is the
// world direction the profile's second axis follows (Z by default).
export function miteredRun(path, profile, opts = {}) {
  const closed = !!opts.closed;
  const upW = opts.up || [0, 0, 1];
  const pts = path.map((p) => [p[0], p[1], p[2] ?? 0]);
  const segCount = closed ? pts.length : pts.length - 1;
  if (segCount < 1) return { why: 'the path needs two points' };
  const prof = ccw(profile);
  const dirs = [];
  for (let i = 0; i < segCount; i++) {
    const d = sub(pts[(i + 1) % pts.length], pts[i]);
    if (len(d) < 1e-9) return { why: `point ${i + 2} sits on point ${i + 1}` };
    dirs.push(norm(d));
  }
  const frameOf = (t) => {
    let up = sub(upW, scl(t, dot(upW, t)));
    if (len(up) < 1e-6) up = Math.abs(t[0]) < 0.9 ? cross(t, [1, 0, 0]) : cross(t, [0, 1, 0]);
    up = norm(up);
    return { side: cross(t, up), up };
  };
  // The cutting plane at vertex k: bisector of the two segments, or square.
  const planeAt = (k) => {
    const P = pts[k % pts.length];
    const inD = closed || k > 0 ? dirs[(k - 1 + segCount) % segCount] : null;
    const outD = closed || k < segCount ? dirs[k % segCount] : null;
    if (inD && outD) {
      const nrm = norm(add(inD, outD));
      if (len(add(inD, outD)) < 1e-6) return null;
      return { P, n: nrm };
    }
    return { P, n: inD || outD };
  };
  const solids = [];
  for (let i = 0; i < segCount; i++) {
    const t = dirs[i], f = frameOf(t), A = pts[i];
    const p0 = planeAt(i), p1 = planeAt(i + 1);
    if (!p0 || !p1) return { why: `the path turns straight back at point ${i + 1}` };
    const onPlane = (pl, q) => { const den = dot(t, pl.n); const lam = dot(sub(pl.P, q), pl.n) / den; return add(q, scl(t, lam)); };
    const ring = prof.map(([s, u]) => add(add(A, scl(f.side, s)), scl(f.up, u)));
    const base = ring.map((q) => onPlane(p0, q)), top = ring.map((q) => onPlane(p1, q));
    for (let k = 0; k < base.length; k++) if (dot(sub(top[k], base[k]), t) <= 1e-9) return { why: `segment ${i + 1} is shorter than its corner cuts` };
    solids.push(prismSolid(base, top, { part: opts.part || 'Run', piece: i }));
  }
  return { solids };
}

// ---------------------------------------------------------------- roofs
// A footprint split into the rectangles a builder would roof as wings: every
// maximal axis-aligned rectangle inside an orthogonal outline, in a frame
// turned to the outline's longest edge.
export function orthoFrame(outline) {
  let best = null;
  for (let i = 0; i < outline.length; i++) {
    const a = outline[i], b = outline[(i + 1) % outline.length];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (!best || L > best.L) best = { L, ang: Math.atan2(b[1] - a[1], b[0] - a[0]) };
  }
  const c = Math.cos(best.ang), s = Math.sin(best.ang), o = outline[0];
  const to = (p) => [(p[0] - o[0]) * c + (p[1] - o[1]) * s, -(p[0] - o[0]) * s + (p[1] - o[1]) * c];
  const from = (q) => [o[0] + q[0] * c - q[1] * s, o[1] + q[0] * s + q[1] * c];
  return { to, from, ang: best.ang };
}
/* Square within a degree. An outline drawn or typed on a turned axis is square
   to a millimetre, not to the float: each edge within a degree of an axis is
   taken as on it, and every corner is set from its two edges (x from its upright
   edge, y from its level one) before the rectangles are found. */
export function squareUp(poly, degrees = 1) {
  const n = poly.length, k = Math.tan(degrees * Math.PI / 180);
  const upright = [];
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n], dx = Math.abs(b[0] - a[0]), dy = Math.abs(b[1] - a[1]);
    if (Math.min(dx, dy) > k * Math.max(dx, dy)) return { why: `edge ${i + 1} is not square to the others; walls must meet at right angles` };
    upright.push(dy > dx);
  }
  const out = poly.map((q) => q.slice());
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, ax = upright[i] ? 0 : 1, m = (poly[i][ax] + poly[j][ax]) / 2;
    out[i][ax] = m; out[j][ax] = m;
  }
  return { poly: out };
}
export function maximalRects(poly0, tol = 1e-3) {
  const sq = squareUp(poly0);
  if (sq.why) return sq;
  const poly = sq.poly;
  const uniq = (v) => v.sort((p, q) => p - q).filter((x, i, arr) => i === 0 || x - arr[i - 1] > tol);
  const xs = uniq(poly.map((p) => p[0])), ys = uniq(poly.map((p) => p[1]));
  const nx = xs.length - 1, ny = ys.length - 1;
  const inside = [];
  for (let i = 0; i < nx; i++) { inside.push([]); for (let j = 0; j < ny; j++) inside[i].push(pointInPolygon2D(poly, (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2)); }
  const full = (i0, i1, j0, j1) => { if (i0 < 0 || j0 < 0 || i1 >= nx || j1 >= ny) return false; for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) if (!inside[i][j]) return false; return true; };
  const rects = [];
  for (let i0 = 0; i0 < nx; i0++) for (let i1 = i0; i1 < nx; i1++) for (let j0 = 0; j0 < ny; j0++) for (let j1 = j0; j1 < ny; j1++) {
    if (!full(i0, i1, j0, j1)) continue;
    if (full(i0 - 1, i1, j0, j1) || full(i0, i1 + 1, j0, j1) || full(i0, i1, j0 - 1, j1) || full(i0, i1, j0, j1 + 1)) continue;
    rects.push({ x0: xs[i0], x1: xs[i1 + 1], y0: ys[j0], y1: ys[j1 + 1] });
  }
  return { rects, poly };
}
// The planes of one wing: z = a x + b y + c, each rising from one eave.
function wingPlanes(r, p) {
  const tanP = Math.tan(p.pitch * Math.PI / 180), zp0 = p.plate;
  // Ridges run along each wing's long side, or across it with `ridge: 'short'`.
  const longX = ((r.x1 - r.x0) >= (r.y1 - r.y0)) !== (p.ridge === 'short');
  const sides = p.type === 'shed' ? [r.low || (longX ? 'S' : 'W')]
    : (p.type === 'gable' || p.type === 'gambrel') ? (longX ? ['S', 'N'] : ['W', 'E'])
    : ['S', 'N', 'W', 'E'];
  const out = [];
  const rise = (side, tanA, z0, d0) => {
    // height = z0 + tanA * (distance in from that side's wall - d0)
    if (side === 'S') return { a: 0, b: tanA, c: z0 - tanA * (r.y0 + d0), side };
    if (side === 'N') return { a: 0, b: -tanA, c: z0 + tanA * (r.y1 - d0), side };
    if (side === 'W') return { a: tanA, b: 0, c: z0 - tanA * (r.x0 + d0), side };
    return { a: -tanA, b: 0, c: z0 + tanA * (r.x1 - d0), side };
  };
  const gambrel = p.type === 'gambrel' || p.type === 'mansard';
  for (const sd of sides) {
    // An eave can sit above or below the plate on its own side (a catslide roof): r.raise[side].
    const zp = zp0 + ((r.raise && r.raise[sd]) || 0);
    if (gambrel) {
      const tanL = Math.tan((p.lowerPitch ?? 60) * Math.PI / 180);
      const dB = (p.breakHeight ?? 2000) / tanL;
      out.push(rise(sd, tanL, zp, 0));
      out.push(rise(sd, tanP, zp + (p.breakHeight ?? 2000), dB));
    } else out.push(rise(sd, tanP, zp, 0));
  }
  return { planes: out, sides };
}
const zOn = (pl, x, y) => pl.a * x + pl.b * y + pl.c;
// Roof boards over an orthogonal outline: each roof plane's visible part, as
// one slab from the plane to `thickness` above it measured square to the main
// pitch. Wings are the outline's maximal rectangles; where two meet, the
// higher wins, which makes the valleys. Board sides are vertical, so two
// boards meet exactly along every hip, ridge and valley. Also returns the
// gable infills: the wall above the plate on each wall line no plane rises from.
export function roofSolids(outline, p) {
  const fr = orthoFrame(outline);
  const mr = maximalRects(ccw(simplifyLoop2D(outline.map(fr.to), 1e-3)));
  if (mr.why) return mr;
  const poly = mr.poly;
  const oh = p.overhang ?? 0;
  /* FLUSH EDGES: outline edges (counted from 1 in the order drawn) where the roof
     meets something, a taller block's wall, so it stops at the wall line with no
     overhang there and no gable wall on it. A wing side is flush where it lies
     along one of them. */
  const flush = (p.flush || []).map((k) => ((k - 1) % outline.length + outline.length) % outline.length)
    .map((i) => [fr.to(outline[i]), fr.to(outline[(i + 1) % outline.length])]);
  const sideFlush = (r, sd) => {
    const line = sd === 'S' ? [[r.x0, r.y0], [r.x1, r.y0]] : sd === 'N' ? [[r.x0, r.y1], [r.x1, r.y1]] : sd === 'W' ? [[r.x0, r.y0], [r.x0, r.y1]] : [[r.x1, r.y0], [r.x1, r.y1]];
    return flush.some(([a, b]) => boundaryOverlaps([a, b], line[0], line[1], 5).length > 0);
  };
  /* A SHED's low side can be named by outline edge (`low`); RAKE is the overhang
     past a gable end, where it differs from the eaves'. */
  const lowEdge = p.low ? [fr.to(outline[(p.low - 1) % outline.length]), fr.to(outline[p.low % outline.length])] : null;
  const onLow = (r, sd) => {
    if (!lowEdge) return false;
    const line = sd === 'S' ? [[r.x0, r.y0], [r.x1, r.y0]] : sd === 'N' ? [[r.x0, r.y1], [r.x1, r.y1]] : sd === 'W' ? [[r.x0, r.y0], [r.x0, r.y1]] : [[r.x1, r.y0], [r.x1, r.y1]];
    return boundaryOverlaps(lowEdge, line[0], line[1], 5).length > 0;
  };
  const rake = p.rake ?? oh;
  // EAVES: per outline edge, how far its eave stands above (+) or below (-) the plate.
  const eaveEdges = Object.entries(p.eaves || {}).map(([k, dz]) => [[fr.to(outline[(k - 1) % outline.length]), fr.to(outline[k % outline.length])], dz]);
  const sideLine = (r, sd) => (sd === 'S' ? [[r.x0, r.y0], [r.x1, r.y0]] : sd === 'N' ? [[r.x0, r.y1], [r.x1, r.y1]] : sd === 'W' ? [[r.x0, r.y0], [r.x0, r.y1]] : [[r.x1, r.y0], [r.x1, r.y1]]);
  const wings = mr.rects.map((r) => {
    r.low = ['S', 'N', 'W', 'E'].find((sd) => onLow(r, sd)) || null;
    r.raise = {};
    for (const sd of ['S', 'N', 'W', 'E']) for (const [e, dz] of eaveEdges) if (boundaryOverlaps(e, ...sideLine(r, sd), 5).length) r.raise[sd] = dz;
    const f = { S: sideFlush(r, 'S'), N: sideFlush(r, 'N'), W: sideFlush(r, 'W'), E: sideFlush(r, 'E') };
    // A hip raises no plane from a flush side: against a wall it is a lean-to with hipped ends (a porch roof).
    const wp = wingPlanes(r, p), kept = wp.planes.filter((pl) => !f[pl.side]), planes = p.type === 'hip' && kept.length ? kept : wp.planes, sides = wp.sides;
    const o = (sd) => (f[sd] ? 0 : planes.some((pl) => pl.side === sd) ? oh : rake);
    return { r, f, E: { x0: r.x0 - o('W'), x1: r.x1 + o('E'), y0: r.y0 - o('S'), y1: r.y1 + o('N') }, planes, sides };
  });
  const inE = (E, x, y) => x > E.x0 && x < E.x1 && y > E.y0 && y < E.y1;
  const env = (x, y) => {
    let best = null;
    wings.forEach((w, wi) => {
      if (!inE(w.E, x, y)) return;
      let lo = null;
      w.planes.forEach((pl, k) => { const z = zOn(pl, x, y); if (!lo || z < lo.z - 1e-9) lo = { z, k }; });
      if (!best || lo.z > best.z + 1e-9) best = { z: lo.z, wi, k: lo.k };
    });
    return best;
  };
  // Lines where the winning plane can change: every board edge lies on one.
  const X0 = Math.min(...wings.map((w) => w.E.x0)) - 1, X1 = Math.max(...wings.map((w) => w.E.x1)) + 1;
  const Y0 = Math.min(...wings.map((w) => w.E.y0)) - 1, Y1 = Math.max(...wings.map((w) => w.E.y1)) + 1;
  const segs = [[[X0, Y0], [X1, Y0]], [[X1, Y0], [X1, Y1]], [[X1, Y1], [X0, Y1]], [[X0, Y1], [X0, Y0]]];
  for (const w of wings) { segs.push([[w.E.x0, Y0], [w.E.x0, Y1]], [[w.E.x1, Y0], [w.E.x1, Y1]], [[X0, w.E.y0], [X1, w.E.y0]], [[X0, w.E.y1], [X1, w.E.y1]]); }
  const allPl = wings.flatMap((w) => w.planes);
  const lineSeg = (A, B, C) => { // A x + B y + C = 0 clipped to the box
    const pts = [];
    if (Math.abs(B) > 1e-12) for (const x of [X0, X1]) { const y = -(A * x + C) / B; if (y >= Y0 - 1e-9 && y <= Y1 + 1e-9) pts.push([x, y]); }
    if (Math.abs(A) > 1e-12) for (const y of [Y0, Y1]) { const x = -(B * y + C) / A; if (x >= X0 - 1e-9 && x <= X1 + 1e-9) pts.push([x, y]); }
    if (pts.length < 2) return null;
    pts.sort((p1, p2) => p1[0] - p2[0] || p1[1] - p2[1]);
    return [pts[0], pts[pts.length - 1]];
  };
  for (let i = 0; i < allPl.length; i++) for (let j = i + 1; j < allPl.length; j++) {
    const A = allPl[i].a - allPl[j].a, B = allPl[i].b - allPl[j].b, C = allPl[i].c - allPl[j].c;
    if (Math.hypot(A, B) < 1e-9) continue;
    const s = lineSeg(A, B, C);
    if (s) segs.push(s);
  }
  const weld = 1e-3 * Math.max(X1 - X0, Y1 - Y0) / 1000;
  const { arr, cells } = arrangementCells(segs, Math.max(weld, 1e-6));
  // A cell's plane, by the plane's coefficients, so the same plane reached from two wings is one board.
  const plKey = (pl) => `${pl.a.toFixed(9)},${pl.b.toFixed(9)},${pl.c.toFixed(6)}`;
  const regions = regionsByLabel(arr, cells, (pt) => { const e = env(pt[0], pt[1]); return e ? plKey(wings[e.wi].planes[e.k]) : null; });
  const byKey = new Map(allPl.map((pl) => [plKey(pl), pl]));
  const tanMain = Math.tan(p.pitch * Math.PI / 180);
  const dz = (p.thickness ?? 20) * Math.sqrt(1 + tanMain * tanMain);
  const lift = (q) => { const f = fr.from(q); return [f[0], f[1]]; };
  const frame = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 1, 0], N: [0, 0, 1] };
  const boards = [];
  for (const rg of regions) {
    const pl = byKey.get(rg.label);
    const outer = rg.outer.map(lift), holes = rg.holes.map((h) => h.map(lift));
    // z as a function of world (x, y): turn back into the frame first.
    const zAt = (x, y) => { const q = fr.to([x, y]); return zOn(pl, q[0], q[1]); };
    boards.push(slabSolid(frame, outer, holes, (x, y) => zAt(x, y), (x, y) => zAt(x, y) + dz, { part: 'Roof', plane: pl.side }));
  }
  const trimOut = roofTrim(regions, byKey, fr, dz, p, flush);
  /* SKYLIGHTS and VENT STACKS, by plan point (world): each sits on the board under
     it, square to its slope. A skylight is a curb `w` across by `l` up the slope
     standing 110 off the deck, glass on top; a stack is a pipe 90 square standing
     350 clear of the deck. */
  const skylightFrames = [];
  for (const sk of p.skylights || []) {
    const q = fr.to([sk.x, sk.y]);
    const rg = regions.find((r) => pointInPolygon2D(r.outer, q[0], q[1]));
    if (!rg) return { why: `the skylight at ${sk.x}, ${sk.y} is off the roof` };
    const pl = byKey.get(rg.label);
    const g = [pl.a, pl.b], gl = Math.hypot(g[0], g[1]);
    const upP = gl > 1e-9 ? [g[0] / gl, g[1] / gl] : [0, 1];               // up the slope, in plan (frame)
    const T3 = (() => { const o = fr.from([0, 0]), u = fr.from(upP); return norm([u[0] - o[0], u[1] - o[1], gl]); })();
    const N3 = norm(cross(cross(T3, [0, 0, 1]), T3)[2] < 0 ? scl(cross(cross(T3, [0, 0, 1]), T3), -1) : cross(cross(T3, [0, 0, 1]), T3));
    const S3 = norm(cross(T3, N3));
    const w = fr.from(q), O = [w[0], w[1], zOn(pl, q[0], q[1]) + dz];
    skylightFrames.push({ O, S: S3, T: T3, N: N3 });
    if (sk.stack) {
      const b0 = frameBox({ O, S: S3, T: T3, N: [0, 0, 1] }, -45, 45, -45, 45, -40, 350 + 45 * gl, { part: 'Stack' });
      if (b0) boards.push(b0);
      continue;
    }
    const W2 = (sk.w || 600) / 2, L2 = (sk.l || 1200) / 2;
    const F = (part, s0, s1, t0, t1, n0, n1) => { const b0 = frameBox({ O, S: S3, T: T3, N: N3 }, s0, s1, t0, t1, n0, n1, { part }); if (b0) boards.push(b0); };
    F('Curb', -W2, W2, -L2, -L2 + 60, -5, 110); F('Curb', -W2, W2, L2 - 60, L2, -5, 110);
    F('Curb', -W2, -W2 + 60, -L2 + 60, L2 - 60, -5, 110); F('Curb', W2 - 60, W2, -L2 + 60, L2 - 60, -5, 110);
    // OPEN (°): a venting skylight's glass lifts from its top (uphill) edge.
    const th = Math.max(0, Math.min(60, sk.open || 0)) * Math.PI / 180;
    if (th > 0) {
      const c = Math.cos(th), sn = Math.sin(th), Pv = add(add(O, scl(T3, L2 - 60)), scl(N3, 105));
      const R = (v) => { const a_ = dot(v, T3), n_ = dot(v, N3); return add(scl(S3, dot(v, S3)), add(scl(T3, a_ * c + n_ * sn), scl(N3, -a_ * sn + n_ * c))); };
      const fr2 = { O: add(Pv, R(sub(O, Pv))), S: S3, T: R(T3), N: R(N3) };
      const b0 = frameBox(fr2, -W2 + 60, W2 - 60, -L2 + 60, L2 - 60, 95, 105, { part: 'Glass' });
      if (b0) boards.push(b0);
    } else F('Glass', -W2 + 60, W2 - 60, -L2 + 60, L2 - 60, 95, 105);
  }

  // Gable infill: on each wing side no plane rises from, the wall up to the roof.
  const infills = [], infillOpenings = [], gableFrames = [], gableEdges = new Set();
  if ((p.gableThickness ?? 0) > 0) {
    const t = p.gableThickness;
    for (const w of wings) {
      const all = ['S', 'N', 'W', 'E'];
      for (const sd of all) {
        // A side with no plane rising from it is a gable; a side whose own eave stands above the plate
        // (a raised eave) gets a knee wall up to it. Either way the wall under the roof is filled.
        if (w.f[sd]) continue;
        const r = w.r;
        // The wall line and its inward normal, in the frame.
        const line = sd === 'S' ? [[r.x0, r.y0], [r.x1, r.y0], [0, 1]] : sd === 'N' ? [[r.x1, r.y1], [r.x0, r.y1], [0, -1]]
          : sd === 'W' ? [[r.x0, r.y1], [r.x0, r.y0], [1, 0]] : [[r.x1, r.y0], [r.x1, r.y1], [-1, 0]];
        const [a, b, inn] = line;
        // Only where this wall line is on the outline itself.
        for (const [u0, u1] of boundaryOverlaps(poly, a, b)) {
          const at = (u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
          // The wing's own roof along the line: the lower envelope of its planes.
          const us = [u0, u1];
          for (let i = 0; i < w.planes.length; i++) for (let j = i + 1; j < w.planes.length; j++) {
            const P0 = at(0), P1 = at(1);
            const f0 = zOn(w.planes[i], ...P0) - zOn(w.planes[j], ...P0), f1 = zOn(w.planes[i], ...P1) - zOn(w.planes[j], ...P1);
            if (Math.abs(f0 - f1) > 1e-12) { const u = f0 / (f0 - f1); if (u > u0 && u < u1) us.push(u); }
          }
          us.sort((x, y) => x - y);
          const top = us.map((u) => { const q = at(u); return [q[0], q[1], Math.min(...w.planes.map((pl) => zOn(pl, q[0], q[1])))]; });
          // `down` (by outline edge, from 1): this gable stands that far below the plate, a whole gable-end wall.
          const edgesOn = outline.map((_, i) => i).filter((i) => boundaryOverlaps([fr.to(outline[i]), fr.to(outline[(i + 1) % outline.length])], at(u0), at(u1), 5).length > 0);
          const drop = Math.max(0, ...edgesOn.map((i) => (p.down || {})[i + 1] || 0));
          const zBot = p.plate - drop;
          const prof = [[...at(u0), zBot], [...at(u1), zBot], ...top.slice().reverse().map((q) => q)];
          if (top.every((q) => q[2] <= p.plate + 1e-6)) continue;
          for (const i of edgesOn) gableEdges.add(i + 1);
          const toW = (q) => { const f = fr.from([q[0], q[1]]); return [f[0], f[1], q[2]]; };
          const inW = fr.from([inn[0], inn[1]]), o0 = fr.from([0, 0]);
          const nIn = [inW[0] - o0[0], inW[1] - o0[1], 0];
          const base = simplify3(prof.map(toW));
          if (base.length < 3) continue;
          /* Openings in a gable: a window up in a gable end, given like a Wall's
             (outline edge, distance from that edge's first corner, sill above the
             wall's foot). The gable is then a slab with the openings as holes, and
             each gets its frame, sashes and glass. */
          const Aw = toW([...at(u0), 0]), Bw = toW([...at(u1), 0]);
          const Sd = norm(sub(Bw, Aw));
          const edgesHere = edgesOn;
          const mine = (p.gableOpenings || []).filter((op) => edgesHere.includes(op.edge));
          if (!mine.length) { infills.push(prismSolid(base, base.map((q) => add(q, scl(nIn, t))), { part: 'Gable' })); continue; }
          const s2 = (q) => [dot(sub(q, Aw), Sd), q[2]];
          const outer2 = base.map(s2);
          const holes2 = [];
          const fr3 = { O: Aw, S: Sd, T: [0, 0, 1], N: scl(nIn, 1) };
          for (const op of mine) {
            const e0 = outline[op.edge], e1 = outline[(op.edge + 1) % outline.length];
            const ed = norm([e1[0] - e0[0], e1[1] - e0[1], 0]);
            const mid = [e0[0] + ed[0] * op.at, e0[1] + ed[1] * op.at, 0];
            // Sills from the gable's own foot when it stands down, else from the wall's.
            const sm = dot(sub(mid, Aw), Sd), zs = (drop > 0 ? zBot : p.gableFrom === 'plate' ? p.plate : (p.foot ?? p.plate)) + op.sill;
            const hole = openingOutline(op.width, op.height, op.arch || 0).map((q) => [sm + q[0], zs + q[1]]);
            if (!hole.every((q) => pointInPolygon2D(outer2, q[0], q[1]))) return { why: `gable opening on edge ${op.edge + 1} at ${op.at} does not fit inside the gable` };
            holes2.push(hole);
            const O = add(add(Aw, scl(Sd, sm)), [0, 0, zs]);
            const gi = p.gableOpenings.indexOf(op);
            if (!gableFrames[gi]) gableFrames[gi] = { O, S: Sd, T: [0, 0, 1], N: scl(nIn, -1), width: op.width, height: op.height, foot: zs - op.sill };
            infillOpenings.push(...openingSolids({ O, S: Sd, T: [0, 0, 1], N: scl(nIn, -1) }, { width: op.width, height: op.height, depth: t, kind: op.kind, hinge: op.hinge, swing: op.swing, open: op.open, shut: op.shut, lightsAcross: op.lightsAcross, lightsUp: op.lightsUp, lowerAcross: op.lowerAcross, lowerUp: op.lowerUp, casing: p.casing || 0, arch: op.arch || 0, shutters: op.shutters || false, plain: op.plain || false, brick: op.brick || false, brickColor: op.brickColor || null, trimColor: op.trimColor || null, reveal: op.reveal || 0, color: op.color || null }).solids);
          }
          infills.push(slabSolidCells(fr3, outer2, holes2, t, { part: 'Gable' }));
        }
      }
    }
  }
  return { boards, infills: [...infills, ...infillOpenings], trim: trimOut.solids, eaves: trimOut.eaves, wings: wings.map((w) => ({ ...w.r })), frame: fr.ang, gableFrames, skylightFrames,
    gableEdges: [...gableEdges].sort((a, b) => a - b) };
}
/* ROOF TRIM, from the boards' own edges. An edge no other board shares is the
   roof's rim: level, it is an eave (a fascia board hanging from the deck's top
   and a soffit back to the wall line); sloped, a rake (a bargeboard following
   it). An edge two boards share where both fall away from it is a ridge, hip or
   gambrel knuckle, and takes cap pieces; a valley takes none. A rim edge on a
   flush side meets a wall and takes nothing. World space; `eaves` lists the
   eave lines for gutters: { a, b, z (fascia top), out (unit, away from the roof), depth }. */
function roofTrim(regions, byKey, fr, dz, p, flush) {
  const solids = [], eaves = [];
  if (!p.trim && !p.caps) return { solids, eaves };
  const F = p.fascia ?? 190, T = 25, oh = p.overhang ?? 0;
  const W3 = (q, z) => { const f = fr.from(q); return [f[0], f[1], z]; };
  const key = (a, b) => `${a[0].toFixed(3)},${a[1].toFixed(3)}|${b[0].toFixed(3)},${b[1].toFixed(3)}`;
  const count = new Map();
  for (const rg of regions) for (const loop of [rg.outer]) for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length], k1 = key(a, b), k2 = key(b, a);
    count.set(k1, (count.get(k1) || 0) + 1); if (k1 !== k2) count.set(k2, (count.get(k2) || 0) + 1);
  }
  const onFlush = (a, b) => flush.some(([fa, fb]) => boundaryOverlaps([fa, fb], a, b, 5).length > 0);
  const capsDone = new Set();
  for (const rg of regions) {
    const pl = byKey.get(rg.label);
    const zb = (q) => zOn(pl, q[0], q[1]);
    const loop = ccw(rg.outer);
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (L < 1) continue;
      const d = [(b[0] - a[0]) / L, (b[1] - a[1]) / L], n = [d[1], -d[0]];   // n: outward for a CCW loop, in the frame
      const shared = (count.get(key(a, b)) || 0) > 1;
      const za = zb(a) + dz, zbb = zb(b) + dz;
      if (!shared) {
        if (!p.trim || onFlush(a, b)) continue;
        const nW = (() => { const o = fr.from([0, 0]), q = fr.from(n); return [q[0] - o[0], q[1] - o[1], 0]; })();
        const off = (q, k) => [q[0] + n[0] * k, q[1] + n[1] * k];
        /* The rim, as built: the deck (and the shingles on it) runs 20 past the
           board; the board (25 thick, `fascia` or `rakeBoard` deep) hangs under the
           deck's edge, a 19 x 19 bed mould in the corner behind its foot, and a
           drip edge turns down over the deck's edge. */
        const SET = 20, MB = 19;
        const zd = (q, zTop) => zTop - dz;                         // the deck's underside at that edge point
        const band = (part, q0, q1, zt0, zt1, h, inA, inB) => {    // a strip under the edge from inA to inB in, h deep
          const P = [W3(off(q0, -inA), zt0 - h), W3(off(q1, -inA), zt1 - h), W3(off(q1, -inB), zt1 - h), W3(off(q0, -inB), zt0 - h)];
          solids.push(prismSolid(P, P.map((v, i) => [v[0], v[1], (i === 0 || i === 3 ? zt0 : zt1)]), { part }));
        };
        const drip = () => {
          const P = [W3(a, za + 2), W3(b, zbb + 2), W3(off(b, 3), zbb + 2), W3(off(a, 3), za + 2)];
          solids.push(prismSolid(P, P.map((v, i) => [v[0], v[1], (i === 0 || i === 3 ? za : zbb) - dz - 30]), { part: 'Drip' }));
        };
        if (Math.abs(za - zbb) < 1e-6) {
          // Eave: fascia under the deck edge, then the soffit from its back to the wall line.
          const zt = zd(a, za);
          band('Fascia', a, b, zt, zt, F, SET, SET + T);
          drip();
          // A level rim the deck falls TO is an eave; one it rises to (a shed's high side) takes the fascia alone.
          const zInside = zb([(a[0] + b[0]) / 2 - n[0] * 50, (a[1] + b[1]) / 2 - n[1] * 50]) + dz;
          if (zInside < za - 1e-6) continue;
          if (oh > SET + T) {
            // `soffitTilt` (degrees): the soffit rises from the wall out to the fascia, so a print's overhang grows outward from the wall instead of starting flat in the air.
            const zo = zt - F + 16, zi = zo - Math.tan((p.soffitTilt || 0) * Math.PI / 180) * (oh - SET - T);
            const Sf = [W3(off(a, -SET - T), zo - 16), W3(off(b, -SET - T), zo - 16), W3(off(b, -oh), zi - 16), W3(off(a, -oh), zi - 16)];
            solids.push(prismSolid(Sf, Sf.map((v) => [v[0], v[1], v[2] + 16]), { part: 'Soffit' }));
            band('Moulding', a, b, zt - F + 16 + MB, zt - F + 16 + MB, MB, SET + T, SET + T + MB);
          }
          eaves.push({ a: W3(off(a, -SET), za), b: W3(off(b, -SET), za), z: za - dz, out: nW, depth: oh - SET });
        } else {
          // Rake: the bargeboard under the deck edge, following the slope, a bed mould behind its foot.
          const R = p.rakeBoard ?? F;
          band('Rake', a, b, zd(a, za), zd(b, zbb), R, SET, SET + T);
          band('Moulding', a, b, zd(a, za) - R + MB, zd(b, zbb) - R + MB, MB, SET + T, SET + T + MB);
          drip();
          // An eave return (`returns`, its length): a small triangle under the rake's low end, between the board and
          // the gable wall, its top following the deck.
          const rk = p.rake ?? oh;
          if (p.returns > 0 && rk > SET + T + 5) {
            const [lo, hi, zl] = za < zbb ? [a, b, za] : [b, a, zbb];
            const up = [(hi[0] - lo[0]) / L, (hi[1] - lo[1]) / L], Lr = Math.min(p.returns, L / 3);
            const zTop = zl - dz, zBot = zTop - F;
            const tri = (k) => [W3(off(lo, -k), zBot), W3(off([lo[0] + up[0] * Lr, lo[1] + up[1] * Lr], -k), zBot), W3(off(lo, -k), zTop)];
            solids.push(prismSolid(tri(SET + T), tri(rk), { part: 'Return' }));
          }
          // A boxed return (`returnBox`, its length): a closed block as deep as the fascia from the wall out to the rake, for prints and houses whose return is a box. No thin wedge to lose.
          if (p.returnBox > 0 && rk > SET + T + 5) {
            const [lo, hi, zl] = za < zbb ? [a, b, za] : [b, a, zbb];
            const up = [(hi[0] - lo[0]) / L, (hi[1] - lo[1]) / L], Lr = Math.min(p.returnBox, L / 3), q = [lo[0] + up[0] * Lr, lo[1] + up[1] * Lr];
            const zTop = zl - dz, zBot = zTop - F;
            const box = (k) => [W3(off(lo, -k), zBot), W3(off(q, -k), zBot), W3(off(q, -k), zTop), W3(off(lo, -k), zTop)];
            solids.push(prismSolid(box(SET + T), box(rk), { part: 'Return' }));
          }
        }
        continue;
      }
      if (!p.caps) continue;
      const k = [key(a, b), key(b, a)].sort()[0];
      if (capsDone.has(k)) continue;
      // Convex (ridge, hip, gambrel knuckle) when the edge stands above the two sides' mean; a valley stands below it.
      const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], zm = (zb(a) + zb(b)) / 2;
      const zIn = zb([m[0] - n[0] * 50, m[1] - n[1] * 50]);
      const other = regions.find((r2) => r2 !== rg && pointInPolygon2D(r2.outer, m[0] + n[0] * 50, m[1] + n[1] * 50));
      const zOut = other ? zOn(byKey.get(other.label), m[0] + n[0] * 50, m[1] + n[1] * 50) : -Infinity;
      if (!(Number.isFinite(zOut) && zm > (zIn + zOut) / 2 + 1e-6)) continue;
      capsDone.add(k);
      // Cap pieces along the edge: `capLength` long, 250 across, standing 30 over the deck's top.
      const A = W3(a, za), B = W3(b, zbb), S = norm(sub(B, A)), len3 = len(sub(B, A));
      let N = sub([0, 0, 1], scl(S, S[2])); N = norm(N);
      const Tv = cross(N, S);
      const piece = p.capLength ?? 300, half = 125;
      for (let u = 0; u < len3 - 1; u += piece) {
        const fb = frameBox({ O: A, S, T: Tv, N }, u, Math.min(len3, u + piece - 3), -half, half, -10, 30, { part: 'Cap', tone: Math.round(u / piece) % 3 });
        if (fb) solids.push(fb);
      }
    }
  }
  return { solids, eaves };
}
function simplify3(loop) {
  const out = [];
  for (const p of loop) if (!out.length || len(sub(p, out[out.length - 1])) > 1e-6) out.push(p);
  if (out.length > 1 && len(sub(out[0], out[out.length - 1])) <= 1e-6) out.pop();
  return out.filter((p, i) => {
    const a = out[(i + out.length - 1) % out.length], c = out[(i + 1) % out.length];
    return len(cross(sub(p, a), sub(c, p))) > 1e-9 * Math.max(1, len(sub(c, a)));
  });
}
// The parameter intervals of segment a→b that lie along the polygon's boundary.
function boundaryOverlaps(poly, a, b, tol = 1e-3) {
  const d = [b[0] - a[0], b[1] - a[1]], L2 = d[0] * d[0] + d[1] * d[1], L = Math.sqrt(L2);
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i], q = poly[(i + 1) % poly.length];
    const off = (r) => Math.abs((r[0] - a[0]) * d[1] - (r[1] - a[1]) * d[0]) / L;
    if (off(p) > tol || off(q) > tol) continue;
    let u0 = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / L2, u1 = ((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / L2;
    if (u0 > u1) [u0, u1] = [u1, u0];
    u0 = Math.max(0, u0); u1 = Math.min(1, u1);
    if (u1 - u0 > tol / L) out.push([u0, u1]);
  }
  return out;
}

// ---------------------------------------------------------------- coplanar regions
// The faces that lie in one plane with `seed` and touch it, joined into one
// region: { outer, holes } in 3D. A wall side built as a grid of quads around
// its openings comes back as one face with the openings as holes.
export function coplanarRegion(faces, seed, tol = 1e-3) {
  const f0 = faces[seed];
  const n = norm(newell(f0.outer)), dPlane = dot(n, f0.outer[0]);
  const on = (f) => { const m = norm(newell(f.outer)); return dot(m, n) > 1 - 1e-6 && f.outer.every((q) => Math.abs(dot(n, q) - dPlane) < tol); };
  const cand = faces.map((f, i) => (on(f) ? i : -1)).filter((i) => i >= 0);
  const key = (q) => q.map((c) => Math.round(c / tol)).join(',');
  const group = new Set([seed]), queue = [seed];
  while (queue.length) {
    const g = queue.pop(), ks = new Set(faces[g].outer.map(key));
    for (const c of cand) if (!group.has(c) && faces[c].outer.some((q) => ks.has(key(q)))) { group.add(c); queue.push(c); }
  }
  if (group.size === 1) return { outer: f0.outer.slice(), holes: (f0.holes || []).map((h) => h.slice()) };
  const fr = faceFrame(f0.outer);
  const to = (q) => toFrame(fr, q);
  const from = (p2) => add(add(fr.O, scl(fr.S, p2[0])), scl(fr.T, p2[1]));
  const members = [...group].map((i) => ({ outer: faces[i].outer.map(to), holes: (faces[i].holes || []).map((h) => h.map(to)) }));
  const segs = members.flatMap((m) => [m.outer, ...m.holes].flatMap(polySegments));
  const span = Math.max(...segs.flat().map((q) => Math.hypot(q[0], q[1]))) + 1;
  const { arr, cells } = arrangementCells(segs, 1e-6 * span);
  const inside = (x, y) => members.some((m) => pointInPolygon2D(m.outer, x, y) && !m.holes.some((h) => pointInPolygon2D(h, x, y)));
  const regions = regionsByLabel(arr, cells, ([x, y]) => (inside(x, y) ? 1 : null));
  const seedPt = interiorPoint2D(members[[...group].indexOf(seed)].outer, members[[...group].indexOf(seed)].holes);
  const r = regions.find((rg) => pointInPolygon2D(rg.outer, seedPt[0], seedPt[1])) || regions[0];
  if (!r) return { outer: f0.outer.slice(), holes: [] };
  return { outer: r.outer.map(from), holes: r.holes.map((h) => h.map(from)) };
}

// ---------------------------------------------------------------- courses
// A plane frame for a face: N its normal, T up the face (world Z laid into the
// face, or the face's own first edge turned square when the face is level),
// S along the courses.
export function faceFrame(loop, flip = false) {
  let n = norm(newell(loop));
  if (flip) n = scl(n, -1);
  let t = sub([0, 0, 1], scl(n, n[2]));
  if (len(t) < 1e-3) { const e = sub(loop[1], loop[0]); t = norm(cross(n, norm(e))); }
  t = norm(t);
  const s = cross(t, n);
  return { O: loop[0].slice(), S: s, T: t, N: n };
}
const toFrame = (fr, p) => { const r = sub(p, fr.O); return [dot(r, fr.S), dot(r, fr.T)]; };
// A small, repeatable hash for tone choice: no diagonal stripes, unlike a sum mod n.
function hash32(...k) {
  let h = 2166136261 >>> 0;
  for (const v of k) { h = Math.imul(h ^ ((v | 0) >>> 0), 16777619) >>> 0; }
  h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995) >>> 0; h ^= h >>> 15;
  return h >>> 0;
}
// Courses laid on a planar face (outer loop + holes, 3D): rows `exposure`
// high from the face's lowest point up, each cut into units `unit` long with a
// `gap` between, every row shifted by `stagger` (a fraction of a unit, or
// 'random'). A unit stands `butt` proud of the face at its bottom edge and
// `top` at its upper edge. Tones: each run of `toneEvery` units takes one of
// `tones` by a hash of row, run and `seed`.
/* HERRINGBONE on a face: bricks `unit` by `exposure` (unit = 2 x exposure
   tiles exactly), laid in pairs at right angles and turned `angle` degrees on
   the face. With W the brick's width, H(k, m) = [k + 2m, k + 2m + 2] x
   [k - 2m, k - 2m + 1] and V(k, m) = [k + 2m, k + 2m + 1] x [k - 2m + 1,
   k - 2m + 3] (in W) fill the plane without overlap. Each brick, less half
   the joint all round, is clipped to the face (a convex outline). */
function herringboneOnFace(outer3, holes3, p) {
  const fr = faceFrame(outer3, !!p.flip);
  const outer = ccw(outer3.map((q) => toFrame(fr, q)));
  if ((holes3 || []).length) return { why: 'herringbone takes a face without holes' };
  for (let i = 0; i < outer.length; i++) {
    const a = outer[i], b = outer[(i + 1) % outer.length], c = outer[(i + 2) % outer.length];
    if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) < -1e-6) return { why: 'herringbone takes a convex face' };
  }
  const W = p.exposure, gap = p.gap ?? 0, ang = ((p.angle ?? 45) * Math.PI) / 180, ca = Math.cos(ang), sa = Math.sin(ang);
  if (!(W > 0)) return { why: 'the exposure must be more than zero' };
  const xs = outer.map((q) => q[0]), ys = outer.map((q) => q[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const R = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 + 3 * W;
  const rot = ([x, y]) => [cx + x * ca - y * sa, cy + x * sa + y * ca];
  // Clip a convex polygon to the (convex) face: Sutherland–Hodgman, one face edge at a time.
  const clip = (poly) => {
    let out = poly;
    for (let i = 0; i < outer.length && out.length; i++) {
      const a = outer[i], b = outer[(i + 1) % outer.length];
      const side = (q) => (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]);
      const next = [];
      for (let j = 0; j < out.length; j++) {
        const P = out[j], Q = out[(j + 1) % out.length], sp = side(P), sq = side(Q);
        if (sp >= 0) next.push(P);
        if ((sp >= 0) !== (sq >= 0)) { const t = sp / (sp - sq); next.push([P[0] + (Q[0] - P[0]) * t, P[1] + (Q[1] - P[1]) * t]); }
      }
      out = next;
    }
    return out;
  };
  const n = Math.ceil(R / W) + 4, solids = [];
  const tones = Math.max(1, p.tones | 0 || 1);
  const g = gap / 2 / W;
  for (let k = -2 * n; k <= 2 * n; k++) for (let m = -n; m <= n; m++) {
    for (const [x0, x1, y0, y1, part] of [[k + 2 * m, k + 2 * m + 2, k - 2 * m, k - 2 * m + 1, 0], [k + 2 * m, k + 2 * m + 1, k - 2 * m + 1, k - 2 * m + 3, 1]]) {
      if (Math.abs(x0) * W > R + 3 * W && Math.abs(x1) * W > R + 3 * W) continue;
      if (Math.abs(y0) * W > R + 3 * W && Math.abs(y1) * W > R + 3 * W) continue;
      const brick = [[x0 + g, y0 + g], [x1 - g, y0 + g], [x1 - g, y1 - g], [x0 + g, y1 - g]].map(([x, y]) => rot([x * W, y * W]));
      const c = clip(brick);
      if (c.length < 3 || Math.abs(area2D(c)) < 1) continue;
      const tone = tones > 1 ? hash32(k, m, part, p.seed | 0) % tones : 0;
      solids.push(slabSolid(fr, c, [], () => p.offset ?? 0, () => (p.offset ?? 0) + (p.butt ?? 20), { part: 'Course', row: k, unit: m, tone }));
    }
  }
  return { solids, frame: fr, rows: 0 };
}
/* LATTICE on a convex face: slats `exposure` wide at `unit` centres, one layer
   at +45° and one at -45° over it, as a deck skirt. */
function latticeOnFace(outer3, holes3, p) {
  const fr = faceFrame(outer3, !!p.flip);
  const outer = ccw(outer3.map((q) => toFrame(fr, q)));
  const W = p.exposure || 38, sp = p.unit || 120, t = p.butt ?? 10;
  const xs = outer.map((q) => q[0]), ys = outer.map((q) => q[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const R = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 + sp;
  const clip = (poly) => {
    let out = poly;
    for (let i = 0; i < outer.length && out.length; i++) {
      const a = outer[i], b = outer[(i + 1) % outer.length];
      const side = (q) => (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]);
      const next = [];
      for (let j = 0; j < out.length; j++) {
        const P = out[j], Q = out[(j + 1) % out.length], sp0 = side(P), sq = side(Q);
        if (sp0 >= 0) next.push(P);
        if ((sp0 >= 0) !== (sq >= 0)) { const k = sp0 / (sp0 - sq); next.push([P[0] + (Q[0] - P[0]) * k, P[1] + (Q[1] - P[1]) * k]); }
      }
      out = next;
    }
    return out;
  };
  const solids = [];
  for (const [ang, w0] of [[Math.PI / 4, 0], [-Math.PI / 4, t]]) {
    const c = Math.cos(ang), s2 = Math.sin(ang);
    for (let u = -R; u <= R; u += sp) {
      const slat = [[u - W / 2, -R], [u + W / 2, -R], [u + W / 2, R], [u - W / 2, R]].map(([x, y]) => [cx + x * c - y * s2, cy + x * s2 + y * c]);
      const cl = clip(slat);
      if (cl.length >= 3 && Math.abs(area2D(cl)) > 1) solids.push(slabSolid(fr, cl, [], () => (p.offset ?? 0) + w0, () => (p.offset ?? 0) + w0 + t, { part: 'Course' }));
    }
  }
  return { solids, frame: fr, rows: 0 };
}
export function coursesOnFace(outer3, holes3, p) {
  if (p.pattern === 'herringbone') return herringboneOnFace(outer3, holes3, p);
  if (p.pattern === 'lattice') return latticeOnFace(outer3, holes3, p);
  // `upright`: the courses run up the face (boards and battens), laid across it from one side.
  const fr0 = faceFrame(outer3, !!p.flip);
  const fr = p.upright ? { ...fr0, S: fr0.T, T: scl(fr0.S, -1) } : fr0;
  let outer = ccw(outer3.map((q) => toFrame(fr, q)));
  const holes = (holes3 || []).map((h) => cw(h.map((q) => toFrame(fr, q))));
  // `wrap`: the courses run that far past the face's two ends, so two faces' courses lap at a corner (woven shakes).
  if (p.wrap > 0) {
    const s0 = Math.min(...outer.map((q) => q[0])), s1 = Math.max(...outer.map((q) => q[0]));
    outer = outer.map(([x, y]) => [Math.abs(x - s0) < 1 ? x - p.wrap : Math.abs(x - s1) < 1 ? x + p.wrap : x, y]);
  }
  const e = p.exposure, U = p.unit, gap = p.gap ?? 0;
  if (!(e > 0)) return { why: 'the exposure must be more than zero' };
  if (!(U > gap)) return { why: `a length of ${Math.round(U)} must be more than the ${Math.round(gap)} mm joint` };
  const all = [outer, ...holes].flat();
  const sMin = Math.min(...all.map((q) => q[0])), sMax = Math.max(...all.map((q) => q[0]));
  const tMin = Math.min(...all.map((q) => q[1])), tMax = Math.max(...all.map((q) => q[1]));
  const rows = Math.ceil((tMax - tMin - (p.start ?? 0)) / e);
  if (rows * Math.ceil((sMax - sMin) / U + 2) > (p.maxUnits ?? 60000)) return { why: `that face takes more than ${p.maxUnits ?? 60000} units; raise the unit length or exposure` };
  const faceSegs = [outer, ...holes].flatMap(polySegments);
  const inFace = (x, y) => pointInPolygon2D(outer, x, y) && !holes.some((h) => pointInPolygon2D(h, x, y));
  const solids = [];
  const tones = Math.max(1, p.tones | 0 || 1), toneEvery = Math.max(1, p.toneEvery | 0 || 1);
  for (let r = 0; r < rows; r++) {
    // A bed joint `rowGap` is left bare along the top of every course.
    const t0 = tMin + (p.start ?? 0) + r * e, t1 = t0 + e - Math.min(Math.max(0, p.rowGap || 0), 0.95 * e);
    if (t1 <= tMin + 1e-9) continue;
    const shift = p.stagger === 'random' ? (hash32(r, p.seed | 0) % 1000) / 1000 * U : (((r * (p.stagger ?? 0.5)) % 1) + 1) % 1 * U;
    const k0 = Math.floor((sMin - shift) / U) - 1, k1 = Math.ceil((sMax - shift) / U) + 1;
    const segs = faceSegs.filter(([a, b]) => Math.max(a[1], b[1]) >= t0 - 1e-9 && Math.min(a[1], b[1]) <= t1 + 1e-9);
    const X0 = sMin - U, X1 = sMax + U;
    segs.push([[X0, t0], [X1, t0]], [[X0, t1], [X1, t1]], [[X0, t0], [X0, t1]], [[X1, t0], [X1, t1]]);
    // `jitter` (0..1) moves each cut by up to half that much of a unit: tabs of random width (architectural shingles).
    const jit = Math.max(0, Math.min(0.9, p.jitter || 0));
    const cut = (k) => shift + k * U + (jit ? ((hash32(r, k, (p.seed | 0) + 7) % 1000) / 1000 - 0.5) * jit * U : 0);
    for (let k = k0; k <= k1; k++) {
      const a = cut(k) + gap / 2, b = cut(k + 1) - gap / 2;
      if (b < sMin || a > sMax) continue;
      segs.push([[a, t0], [a, t1]], [[b, t0], [b, t1]]);
    }
    const { arr, cells } = arrangementCells(segs, 1e-6 * Math.max(1, e));
    const regions = regionsByLabel(arr, cells, ([x, y]) => {
      if (y <= t0 || y >= t1 || !inFace(x, y)) return null;
      let k = Math.floor((x - shift) / U);
      if (x < cut(k)) k--; else if (x >= cut(k + 1)) k++;
      if (x < cut(k) + gap / 2 || x > cut(k + 1) - gap / 2) return null;
      return k;
    });
    for (const rg of regions) {
      const k = rg.label;
      const tone = tones > 1 ? hash32(r, Math.floor(k / toneEvery), p.seed | 0) % tones : 0;
      const butt = p.butt, topT = p.top ?? p.butt;
      const w1 = (s, t) => butt - (butt - topT) * (t - t0) / (t1 - t0);
      solids.push(slabSolid(fr, rg.outer, rg.holes, () => p.offset ?? 0, (s, t) => (p.offset ?? 0) + w1(s, t), { part: 'Course', row: r, unit: k, tone }));
    }
  }
  return { solids, frame: fr, rows };
}

// ---------------------------------------------------------------- windows and doors
// A window or door in an opening's frame: O at the opening's bottom middle on
// the wall's outer face, S along the wall, T up, N out of the wall. `depth` is
// the wall's thickness. Parts: frame (jambs, head), casing, sill or
// threshold, sashes or door leaf, muntins, glass.
/* An arched head: a circular arc over the opening's width, springing at its
   height `H` and rising `R` more (R = W / 2 is a half-round). The arc of radius
   r round (0, cy), from the right spring to the left, as `n` + 1 points;
   `grow` widens it by that much (a frame's inner line, a casing's outer). */
export function archArc(W, H, R, grow = 0, n = 16) {
  const r = (W * W / 4 + R * R) / (2 * R), cy = H + R - r;
  const a0 = Math.atan2(H - cy, W / 2), a1 = Math.PI - a0, rr = r + grow;
  return Array.from({ length: n + 1 }, (_, i) => { const a = a0 + (a1 - a0) * i / n; return [rr * Math.cos(a), cy + rr * Math.sin(a)]; });
}
// The opening's outline in its frame's (s, t): the rectangle, with the arc over it when arched.
export function openingOutline(W, H, R = 0, n = 16) {
  if (!(R > 0)) return [[-W / 2, 0], [W / 2, 0], [W / 2, H], [-W / 2, H]];
  return [[-W / 2, 0], [W / 2, 0], ...archArc(W, H, R, 0, n), [-W / 2, 0]].slice(0, -1);
}
export function openingSolids(frame, p) {
  const r = openingSolidsBare(frame, p);
  // A colour of its own ("door red") paints the door leaf and the shutters.
  if (p.color) for (const x of r.solids) if (x.part === 'Door' || x.part === 'Shutter') x.color = p.color;
  // and its brick trim takes the brick's colour ("soldier c9a978").
  if (p.brickColor) for (const x of r.solids) if (x.part === 'Brick') x.color = p.brickColor;
  // A trim colour ("trim b5c8b0") paints the casing and the sill.
  if (p.trimColor) for (const x of r.solids) if (x.part === 'Casing' || x.part === 'Sill') x.color = p.trimColor;
  return r;
}
function openingSolidsBare(frame, p) {
  // A REVEAL (`reveal`, mm): frame, sash and glass set back from the wall's face; the brick trim and the shutters stay on it.
  const F0 = frame, back = p.reveal > 0 ? p.reveal : 0;
  if (back) frame = { ...frame, O: add(frame.O, scl(frame.N, -back)) };
  const W = p.width, H = p.height, D = back ? Math.max(40, (p.depth ?? 150) - back) : (p.depth ?? 150);
  const J = p.jamb ?? 30, kind = p.kind || 'doublehung', C = p.brick ? 50 : (p.casing || 90);
  const s0 = -W / 2, s1 = W / 2;
  const out = [];
  const box = (part, a, b, c, d, w0, w1) => { const s = frameBox(frame, a, b, c, d, w0, w1, { part }); if (s) out.push(s); };
  const door = kind === 'door';
  // Frame: two jambs and a head, lining the opening through the wall.
  box('Frame', s0, s0 + J, 0, H, -D, 0);
  box('Frame', s1 - J, s1, 0, H, -D, 0);
  box('Frame', s0 + J, s1 - J, H - J, H, -D, 0);
  if (!door) box('Frame', s0 + J, s1 - J, 0, J, -D, 0);
  // Casing: flat boards on the outer face, a head across them with a drip cap.
  // An arched head (`arch`, its rise over H) gets a curved frame, a lite and a casing that follow the arc; the
  // straight head stays below it as the transom bar.
  const R = p.arch > 0 ? Math.min(p.arch, W / 2) : 0;
  if (C > 0) {
    box('Casing', s0 - C, s0, door ? 0 : -40, H, 0, 22);
    box('Casing', s1, s1 + C, door ? 0 : -40, H, 0, 22);
    if (!R && p.brick) box('Casing', s0 - C, s1 + C, H, H + C, 0, 22);
    else if (!R && p.plain) box('Casing', s0 - C, s1 + C, H, H + C, 0, 42);   // "plain": a flat head board, no cap, standing proud of board and batten laid over the wall
    else if (!R) {
      box('Casing', s0 - C - 10, s1 + C + 10, H, H + 100, 0, 22);
      box('Casing', s0 - C - 15, s1 + C + 15, H + 100, H + 115, 0, 40);
    }
  }
  if (R) {
    const P = (q, w) => add(add(add(frame.O, scl(frame.S, q[0])), scl(frame.T, q[1])), scl(frame.N, w));
    // A band between two arcs, piece by piece, from w0 to w1 off the face.
    const band = (part, inner, outer, w0, w1) => {
      for (let i = 0; i + 1 < inner.length; i++) {
        const q = [inner[i], outer[i], outer[i + 1], inner[i + 1]];
        out.push(prismSolid(q.map((v) => P(v, w0)), q.map((v) => P(v, w1)), { part }));
      }
    };
    band('Frame', archArc(W, H, R, -J), archArc(W, H, R, 0), -D, 0);
    if (C > 0) {
      // The casing's arc springs from the side casings' outer edges.
      band('Casing', archArc(W, H, R, 0), archArc(W, H, R, C), 0, 22);
      const outerArc = archArc(W, H, R, C);
      box('Casing', s0 - C, s0, H, outerArc[outerArc.length - 1][1], 0, 22);
      box('Casing', s1, s1 + C, H, outerArc[0][1], 0, 22);
    }
    // The arched lite: glass from the transom bar up to the frame's inner arc; a vent's arch takes louvres instead,
    // each as wide as the arc lets it at its height.
    const lite = [[s1 - J, H], ...archArc(W, H, R, -J).slice(1, -1), [s0 + J, H]].filter((q) => q[1] >= H - 1e-9);
    if (kind === 'vent') {
      const r = (W * W / 4 + R * R) / (2 * R) - J, cy = H + R - (W * W / 4 + R * R) / (2 * R);
      for (let t = H + 10; t + 45 < cy + r; t += 55) {
        const half = Math.sqrt(Math.max(0, r * r - (t + 45 - cy) ** 2)) - 5;
        if (half < 20) continue;
        const q = [[-half, t], [half, t], [half, t + 45], [-half, t + 45]];
        out.push(prismSolid(q.map((v, i) => P([v[0], v[1] - (i < 2 ? 0 : 25)], -D / 2 - 20)), q.map((v, i) => P([v[0], v[1] - (i < 2 ? 0 : 25)], -D / 2 + 6)), { part: 'Vent' }));
      }
    } else if (lite.length >= 3) out.push(prismSolid(lite.map((v) => P(v, -D / 2 - 3)), lite.map((v) => P(v, -D / 2 + 3)), { part: 'Glass' }));
  }
  // BRICK TRIM (`brick`): a brick mould for the casing, a SOLDIER course over the head (bricks on end, 57 wide and
  // 194 tall, 10 joints, standing 10 proud of the running bond) and, under a window, a ROWLOCK sill (bricks on edge
  // across the wall, 57 wide, their face tipped out to shed water) in place of the wood sill.
  if (p.brick) {
    frame = F0;
    const span = (x0, x1, u) => { const n = Math.max(1, Math.round((x1 - x0 + 10) / u)), w = (x1 - x0 + 10) / n; return Array.from({ length: n }, (_, i) => [x0 + i * w, x0 + (i + 1) * w - 10]); };
    const top = R ? 0 : H + C;
    if (!R) for (const [x0, x1] of span(s0 - C - 60, s1 + C + 60, 67)) box('Brick', x0, x1, top + 5, top + 199, 0, 30);
    if (!door) {
      const P = (v, w, dt) => add(add(add(frame.O, scl(frame.S, v)), scl(frame.T, dt)), scl(frame.N, w));
      for (const [x0, x1] of span(s0 - C - 40, s1 + C + 40, 67)) {
        const q = [[x0, -102, 0], [x1, -102, 0], [x1, -10, 0], [x0, -10, 0]];
        // the top face falls 25 over its 70 of projection
        out.push(prismSolid(q.map(([v, t]) => P(v, -60, t)), q.map(([v, t]) => P(v, 70, t > -50 ? t - 25 : t)), { part: 'Brick' }));
      }
    }
    if (back) frame = { ...F0, O: add(F0.O, scl(F0.N, -back)) };
  }
  if (door) {
    box('Sill', s0, s1, -30, 0, -D, 45);
    const a = s0 + J, b = s1 - J, top = H - J;
    box('Door', a, b, 0, top, -D / 2 - 22, -D / 2 + 22);
    const across = p.lightsAcross | 0, upN = p.lightsUp | 0, wide = W >= 2000;
    // OPEN (%), a garage door: the bottom rises that share of the way, what has gone up lies back under the head.
    if (wide && across >= 2 && p.open > 0) {
      out.pop();
      const f = Math.min(1, p.open / 100), up = f * top;
      if (top - up > 1) box('Door', a, b, up, top, -D / 2 - 22, -D / 2 + 22);
      box('Door', a, b, top - 44, top, -D / 2 - 22 - up, -D / 2 - 22);
      return { solids: out };
    }
    if (wide && across >= 2) {
      // A SECTIONAL (garage) door, "door 4x1": four panels with a groove between, a row of lites in the top one
      // ("door 4x0": raised panels, two to a section, and no glass).
      if (upN < 1) for (let k = 0; k < 4; k++) for (const [x0, x1] of [[a + 60, (a + b) / 2 - 30], [(a + b) / 2 + 30, b - 60]]) box('Door', x0, x1, k * (top / 4) + 70, (k + 1) * (top / 4) - 70, -D / 2 + 22, -D / 2 + 34);
      const sec = top / 4;
      for (let k = 1; k < 4; k++) box('Muntin', a, b, k * sec - 6, k * sec + 6, -D / 2 + 22, -D / 2 + 26);
      const g = 80, lw = (b - a - g * (across + 1)) / across;
      if (lw > 40 && upN >= 1) for (let k = 0; k < across; k++) box('Glass', a + g + k * (lw + g), a + g + k * (lw + g) + lw, 3 * sec + 80, top - 80, -D / 2 + 18, -D / 2 + 24);
      return { solids: out };
    }
    if (wide && upN >= 2) {
      // A flat modern door, "door 1x4": a column of lites down its left side.
      const g = 90, lh = (top - g * (upN + 1)) / upN, lw = (b - a) * 0.2;   // the lites take a fifth of the door's width
      if (lh > 40) for (let k = 0; k < upN; k++) box('Glass', a + 200, a + 200 + lw, g + k * (lh + g), g + k * (lh + g) + lh, -D / 2 + 18, -D / 2 + 24);
      return { solids: out };
    }
    // Hinge, swing and open: given any, the leaf sits on the face it swings to, hung from
    // its hinge jamb (left or right seen from outside), turned `open` degrees, with a lever each side.
    if (p.hinge || p.swing || p.open > 0) {
      out.pop();
      const lw = b - a, T = 44, inward = p.swing !== 'out';
      const wh = inward ? -D + 10 : -10, sh = p.hinge === 'right' ? b : a;
      const u0 = scl(frame.S, p.hinge === 'right' ? -1 : 1), sd = scl(frame.N, inward ? -1 : 1);
      const th = Math.max(0, Math.min(170, p.open || 0)) * Math.PI / 180;
      const u = add(scl(u0, Math.cos(th)), scl(sd, Math.sin(th))), v = add(scl(u0, Math.sin(th)), scl(sd, -Math.cos(th)));
      const H0 = add(add(frame.O, scl(frame.S, sh)), scl(frame.N, wh));
      const blk = (part, u0_, u1_, v0, v1, z0_, z1_) => {
        const Q = (uu, vv) => add(add(H0, scl(u, uu)), scl(v, vv));
        const base = [Q(u0_, v0), Q(u1_, v0), Q(u1_, v1), Q(u0_, v1)];
        out.push(prismSolid(base.map((q) => add(q, scl(frame.T, z0_))), base.map((q) => add(q, scl(frame.T, z1_))), { part }));
      };
      blk('Door', 0, lw, 0, T, 0, top);
      blk('Handle', lw - 90, lw - 60, -60, T + 60, 960, 1000);
      return { solids: out };
    }
    const lights = p.lights | 0;
    if (lights > 0) {
      // A door's glass in its upper part; "door 2x2" divides it into four lights.
      const ga = a + 120, gb = b - 120, gc = top * 0.55, gd = top - 120;
      box('Glass', ga, gb, gc, gd, -D / 2 - 3, -D / 2 + 3);
      for (let i = 1; i < Math.max(1, across); i++) { const m = ga + (gb - ga) * i / across; box('Muntin', m - 12, m + 12, gc, gd, -D / 2 - 26, -D / 2 + 26); }
      for (let j = 1; j < Math.max(1, upN); j++) { const m = gc + (gd - gc) * j / upN; box('Muntin', ga, gb, m - 12, m + 12, -D / 2 - 26, -D / 2 + 26); }
    }
    return { solids: out };
  }
  if (p.brick) box('Sill', s0, s1, -10, 0, -D, 0);
  else box('Sill', s0 - C - 20, s1 + C + 20, -40, 0, -D, 45);
  // A VENT ("vent"): louvres across the whole opening, tipped out, behind the casing; no glass.
  if (kind === 'vent') {
    for (let t = J + 10; t + 30 < H - J; t += 55) {
      const q = [[s0 + J, t], [s1 - J, t], [s1 - J, t + 45], [s0 + J, t + 45]];
      const Pq = (v, w, dzz) => add(add(add(frame.O, scl(frame.S, v[0])), scl(frame.T, v[1] + dzz)), scl(frame.N, w));
      out.push(prismSolid(q.map((v, i) => Pq(v, -D / 2 - 20, i < 2 ? 0 : -25)), q.map((v, i) => Pq(v, -D / 2 + 6, i < 2 ? 0 : -25)), { part: 'Vent' }));
    }
    return { solids: out };
  }
  // LOUVRED SHUTTERS (`shutters`): a panel each side, half the window wide, stiles and rails round flat slats;
  // 'left' or 'right' hangs the one panel on that side (seen from outside).
  if (p.shutters) {
    const Fr = frame; frame = F0;
    const sw = Math.max(250, W / 2), st = 30, slat = 45;
    const sz = p.brick ? 85 : 0;   // on a brick wall the shutter hangs on the brick's face, or the 90 mm veneer buries it
    const sides = [[s0 - C - sw, s0 - C], [s1 + C, s1 + C + sw]];
    // SHUT (°): each panel turns about its edge by the casing, out from the wall and over the window at 180.
    const th = Math.max(0, Math.min(180, p.shut || 0)) * Math.PI / 180;
    for (const [x0, x1] of p.shutters === 'left' ? [sides[0]] : p.shutters === 'right' ? [sides[1]] : sides) {
      if (th > 0) {
        const left = x0 < s0, sg = left ? -1 : 1, c = Math.cos(th), sn = -Math.sin(th);
        const R = (v) => { const a_ = dot(v, F0.S), n_ = dot(v, F0.N); return add(scl(F0.T, dot(v, F0.T)), add(scl(F0.S, a_ * c + sg * n_ * sn), scl(F0.N, -sg * a_ * sn + n_ * c))); };
        const Pv = add(add(F0.O, scl(F0.S, left ? x1 : x0)), scl(F0.N, sz + st));
        frame = { O: add(Pv, R(sub(F0.O, Pv))), S: R(F0.S), T: F0.T, N: R(F0.N) };
      } else frame = F0;
      box('Shutter', x0, x0 + 50, -20, H + 20, sz, sz + st);
      box('Shutter', x1 - 50, x1, -20, H + 20, sz, sz + st);
      box('Shutter', x0 + 50, x1 - 50, -20, 60, sz, sz + st);
      box('Shutter', x0 + 50, x1 - 50, H - 40, H + 20, sz, sz + st);
      box('Shutter', x0 + 50, x1 - 50, H / 2 - 30, H / 2 + 30, sz, sz + st);
      for (let t = 60 + 8; t + slat - 12 < H - 40; t += slat) {
        if (t < H / 2 + 30 && t + slat - 12 > H / 2 - 30) continue;
        box('Shutter', x0 + 50, x1 - 50, t, t + slat - 12, sz + 4, sz + st - 6);
      }
    }
    frame = Fr;
  }
  // GLASS BLOCK ("block 6x5"): that many blocks across and up, each standing 25 proud of a white mortar bed, 24 joints (true 10 x 10 would not resolve in a 1:59 print).
  if (kind === 'block') {
    const nx = Math.max(1, p.lightsAcross | 0 || 1), ny = Math.max(1, p.lightsUp | 0 || 1);
    const gx = (W - 2 * J) / nx, gy = (H - 2 * J) / ny;
    box('Frame', s0 + J, s1 - J, J, H - J, -D / 2 - 40, -D / 2 + 30);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) box('Glass block', s0 + J + i * gx + 12, s0 + J + (i + 1) * gx - 12, J + j * gy + 12, J + (j + 1) * gy - 12, -D / 2 - 50, -D / 2 + 55);
    return { solids: out };
  }
  const a = s0 + J, b = s1 - J, z0 = J, z1 = H - J;
  const muntin = 20, rail = 50;
  const lx = Math.max(1, p.lightsAcross | 0 || 1), ly = Math.max(1, p.lightsUp | 0 || 1);
  const sash = (lo, hi, w0, w1, bottom, nx = lx, ny = ly) => {
    box('Sash', a, a + rail, lo, hi, w0, w1);
    box('Sash', b - rail, b, lo, hi, w0, w1);
    box('Sash', a + rail, b - rail, lo, lo + bottom, w0, w1);
    box('Sash', a + rail, b - rail, hi - rail, hi, w0, w1);
    const ga = a + rail, gb = b - rail, gc = lo + bottom, gd = hi - rail;
    const wm = (w0 + w1) / 2;
    box('Glass', ga - 8, gb + 8, gc - 8, gd + 8, wm - 3, wm + 3);
    for (let i = 1; i < nx; i++) { const m = ga + (gb - ga) * i / nx; box('Muntin', m - muntin / 2, m + muntin / 2, gc, gd, w0 + 5, w1 - 5); }
    for (let j = 1; j < ny; j++) { const m = gc + (gd - gc) * j / ny; box('Muntin', ga, gb, m - muntin / 2, m + muntin / 2, w0 + 5, w1 - 5); }
  };
  if (kind === 'doublehung') {
    const zm = (z0 + z1) / 2;
    sash(zm - 15, z1, -65, -30, 30);    // upper sash, outer track
    // lower sash, inner track; "3x2/1x1" gives it lights of its own (a 6-over-1).
    // OPEN (%): raised that share of the way up its track.
    const up = Math.max(0, Math.min(1, (p.open || 0) / 100)) * (z1 - zm - 15);
    sash(z0 + up, zm + 15 + up, -105, -70, 80, p.lowerAcross || lx, p.lowerUp || ly);
  } else if (kind === 'casement') {
    // OPEN (°): the sash swings out about its hinge side (left unless `hinge` says right, seen from outside).
    const th = Math.max(0, Math.min(90, p.open || 0)) * Math.PI / 180;
    if (th > 0) {
      const right = p.hinge === 'right', c = Math.cos(th), sn = Math.sin(th) * (right ? -1 : 1);
      const R = (v) => add(scl(frame.S, dot(v, frame.S) * c - dot(v, frame.N) * sn), add(scl(frame.N, dot(v, frame.S) * sn + dot(v, frame.N) * c), scl(frame.T, dot(v, frame.T))));
      const Pv = add(add(frame.O, scl(frame.S, right ? b : a)), scl(frame.N, -40));
      const keep = frame;
      frame = { O: add(Pv, R(sub(frame.O, Pv))), S: R(frame.S), T: frame.T, N: R(frame.N) };
      sash(z0, z1, -80, -40, rail);
      frame = keep;
    } else sash(z0, z1, -80, -40, rail);
  } else {
    // fixed: glass in the frame with a stop.
    box('Glass', a - 8, b + 8, z0 - 8, z1 + 8, -D / 2 - 3, -D / 2 + 3);
    box('Sash', a, b, z0, z0 + 20, -D / 2 + 3, -D / 2 + 20);
    box('Sash', a, b, z1 - 20, z1, -D / 2 + 3, -D / 2 + 20);
    box('Sash', a, a + 20, z0 + 20, z1 - 20, -D / 2 + 3, -D / 2 + 20);
    box('Sash', b - 20, b, z0 + 20, z1 - 20, -D / 2 + 3, -D / 2 + 20);
  }
  return { solids: out };
}

// ---------------------------------------------------------------- railings and stairs
// An upright box on a plan centre, w by w, from z0 to z1, turned to `dir`.
function postSolid(c, dir, w, z0, z1, part) {
  const d = norm([dir[0], dir[1], 0]), sd = [d[1], -d[0], 0], h = w / 2;
  const at = (a, b, z) => [c[0] + d[0] * a + sd[0] * b, c[1] + d[1] * a + sd[1] * b, z];
  const ring = [at(-h, -h, 0), at(h, -h, 0), at(h, h, 0), at(-h, h, 0)];
  return prismSolid(ring.map((q) => [q[0], q[1], z0]), ring.map((q) => [q[0], q[1], z1]), { part });
}
/* A chain-link fence along a path: round galvanised line posts at most
   `postEvery` apart, heavier posts at the ends and corners, a round top rail
   `height` up, and the wire mesh as a thin see-through panel between them. */
export function chainLinkSolids(path, p = {}) {
  const H = p.height ?? 1200, pe = p.postEvery ?? 3000, line = p.post ?? 50, heavy = p.cornerPost ?? 65, rail = p.rail ?? 40, steel = p.color ?? 'a3a6a8';
  const pts = path.map((q) => [q[0], q[1], q[2] ?? 0]);
  if (pts.length < 2) return { why: 'a fence needs a path of two points' };
  const round = (c, d, z0, z1) => {
    const ring = Array.from({ length: 12 }, (_, i) => [c[0] + d / 2 * Math.cos(i * Math.PI / 6), c[1] + d / 2 * Math.sin(i * Math.PI / 6)]);
    return { ...prismSolid(ring.map((q) => [q[0], q[1], z0]), ring.map((q) => [q[0], q[1], z1]), { part: 'Post' }), color: steel };
  };
  const tube = Array.from({ length: 12 }, (_, i) => [rail / 2 * Math.cos(i * Math.PI / 6), rail / 2 * Math.sin(i * Math.PI / 6) - rail / 2]);
  const top = miteredRun(pts.map((q) => [q[0], q[1], q[2] + H]), tube, { part: 'Rail' });
  if (top.why) return top;
  const solids = top.solids.map((x) => ({ ...x, part: 'Rail', color: steel }));
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], b = pts[i + 1], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-6) continue;
    const d = [(b[0] - a[0]) / L, (b[1] - a[1]) / L], n = Math.max(1, Math.ceil(L / pe)), zAt = (u) => a[2] + (b[2] - a[2]) * u / L;
    for (let k = i === 0 ? 0 : 1; k <= n; k++) {
      const u = L * k / n, end = k === 0 || k === n;
      solids.push(round([a[0] + d[0] * u, a[1] + d[1] * u], end ? heavy : line, zAt(u), zAt(u) + H + (end ? 60 : 20)));
    }
    // The mesh: 3 thick, from 50 off the ground to the rail, between the posts' centres.
    const nr = [-d[1] * 1.5, d[0] * 1.5], q = [[a[0], a[1], a[2] + 50], [b[0], b[1], b[2] + 50], [b[0], b[1], b[2] + H - rail / 2], [a[0], a[1], a[2] + H - rail / 2]];
    solids.push(prismSolid(q.map((v) => [v[0] - nr[0], v[1] - nr[1], v[2]]), q.map((v) => [v[0] + nr[0], v[1] + nr[1], v[2]]), { part: 'Mesh' }));
  }
  return { solids };
}
/* A RAILING along a path (the walking surface's edge, open): posts at every
   corner and at most `postEvery` apart, a cap rail `height` above the path, a
   bottom rail, and square balusters at `spacing` centres between posts. On a
   sloped path (a stair) the rails follow the slope and the balusters stand
   upright. */
export function railingSolids(path, p = {}) {
  const H = p.height ?? 914, cw = p.cap ?? 140, ct = p.capThick ?? 38;
  const bw = p.baluster ?? 38, sp = p.spacing ?? 100, pw = p.post ?? 89, pe = p.postEvery ?? 1800;
  const brH = p.bottomRail ?? 89, brAt = p.bottomGap ?? 75;
  const pts = path.map((q) => [q[0], q[1], q[2] ?? 0]);
  if (pts.length < 2) return { why: 'a railing needs a path of two points' };
  const solids = [];
  const lift = (dz) => pts.map((q) => [q[0], q[1], q[2] + dz]);
  const picket = p.flat === 'picket';
  const cap = miteredRun(lift(picket ? H - 150 : H + ct), [[-cw / 2, 0], [cw / 2, 0], [cw / 2, -ct], [-cw / 2, -ct]], { part: picket ? 'Rail' : 'Handrail' });
  if (cap.why) return cap;
  const bot = miteredRun(lift(brAt + brH), [[-bw / 2, 0], [bw / 2, 0], [bw / 2, -brH], [-bw / 2, -brH]], { part: 'Rail' });
  solids.push(...cap.solids.map((x) => ({ ...x, part: picket ? 'Rail' : 'Handrail' })), ...bot.solids);
  // Flat cut balusters (`flat`): a board `flatWidth` wide and `flatThick` thick cut to a vase in the rail's own plane.
  const vase = [[0, 0.62], [0.06, 0.62], [0.1, 0.95], [0.2, 1], [0.32, 0.62], [0.46, 0.38], [0.6, 0.62], [0.74, 1], [0.86, 0.95], [0.9, 0.62], [1, 0.62]];
  const flatBaluster = (c, dir, z0, z1) => {
    const fw = p.flatWidth ?? 90, ft = p.flatThick ?? 25, h = z1 - z0, nrm = [-dir[1], dir[0]];
    // A picket: a flat board with a pointed top, standing past the top rail.
    const outline = picket ? [[-fw / 2, 0], [fw / 2, 0], [fw / 2, h + 100], [0, h + 160], [-fw / 2, h + 100]]
      : [...vase.map(([t, w]) => [w * fw / 2, t * h]), ...vase.slice().reverse().map(([t, w]) => [-w * fw / 2, t * h])];
    const P = (q, k) => [c[0] + dir[0] * q[0] + nrm[0] * k, c[1] + dir[1] * q[0] + nrm[1] * k, z0 + q[1]];
    return prismSolid(outline.map((q) => P(q, -ft / 2)), outline.map((q) => P(q, ft / 2)), { part: 'Baluster' });
  };
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], b = pts[i + 1];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-6) continue;
    const dir = [(b[0] - a[0]) / L, (b[1] - a[1]) / L];
    const posts = Math.max(1, Math.ceil(L / pe));
    const zAt = (u) => a[2] + (b[2] - a[2]) * u / L;
    for (let k = i === 0 ? 0 : 1; k <= posts; k++) {
      const u = L * k / posts;
      solids.push(postSolid([a[0] + dir[0] * u, a[1] + dir[1] * u], dir, pw, zAt(u) - (p.postDepth ?? 0), zAt(u) + H + ct + 50, 'Post'));
      // The newel's cap, a little wider than the post.
      solids.push(postSolid([a[0] + dir[0] * u, a[1] + dir[1] * u], dir, pw + 30, zAt(u) + H + ct + 50, zAt(u) + H + ct + 90, 'Post'));
    }
    // Balusters in each bay between posts, evenly at about `spacing`.
    for (let k = 0; k < posts; k++) {
      const u0 = L * k / posts + pw / 2, u1 = L * (k + 1) / posts - pw / 2;
      const n = Math.max(0, Math.floor((u1 - u0) / sp));
      for (let j = 1; j < n; j++) {
        const u = u0 + (u1 - u0) * j / n;
        // Bottom-rail top and cap underside at this point of a sloped rail, less a margin for the slope.
        const slope = Math.abs(b[2] - a[2]) / L * bw;
        const c = [a[0] + dir[0] * u, a[1] + dir[1] * u], z0 = zAt(u) + brAt + brH + slope, z1 = zAt(u) + H - slope;
        solids.push(p.flat ? flatBaluster(c, dir, z0, z1) : postSolid(c, dir, bw, z0, z1, 'Baluster'));
      }
    }
  }
  return { solids };
}
/* A straight stair from `foot` (the bottom of the first riser) to `top` (the
   nosing line at the upper floor), both on the flight's centre line: as many
   risers as keep each under `maxRise`, treads `thick` with `nosing`, two
   stringers `stringer` deep, and a railing on either side, both or neither. */
export function stairSolids(foot, top, p = {}) {
  const dz = top[2] - foot[2];
  const dx = top[0] - foot[0], dy = top[1] - foot[1], run = Math.hypot(dx, dy);
  if (!(dz > 50) || !(run > 50)) return { why: 'a stair needs its top higher than its foot, and some run between them' };
  const n = Math.max(2, Math.ceil(dz / (p.maxRise ?? 180) - 1e-9));
  const rise = dz / n, going = run / (n - 1);
  if (going < 150) return { why: `that is ${n} risers in ${Math.round(run)} mm: treads of ${Math.round(going)} are too short` };
  const W = p.width ?? 1000, t = p.thick ?? 38, nos = p.nosing ?? 25, sd = p.stringer ?? 250, st = p.stringerThick ?? 38;
  const d = [dx / run, dy / run, 0], side = [d[1], -d[0], 0];
  const frame = { O: foot.slice(), S: d, T: [0, 0, 1], N: side };
  const solids = [];
  // Tread i sits at height i·rise, from (i-1)·going back to i·going plus the nosing.
  for (let i = 1; i < n; i++) {
    const b = frameBox(frame, (i - 1) * going - nos, i * going, i * rise - t, i * rise, -W / 2 + st, W / 2 - st, { part: 'Tread' });
    if (b) solids.push(b);
  }
  // Stringers: a band under the treads' back corners, from the foot to the top.
  const zTop = (u) => rise * (u / going + 1);
  for (const w0 of [-W / 2, W / 2 - st]) {
    const L = (n - 1) * going;
    const prof = [[0, 0], [L, zTop(L) - sd], [L, zTop(L)], [0, zTop(0)]];
    solids.push(slabSolid(frame, [[0, Math.max(0, zTop(0) - sd)], [L, zTop(L) - sd], [L, zTop(L)], [0, zTop(0)]], [], () => w0, () => w0 + st, { part: 'Stringer' }));
    void prof;
  }
  const rails = p.rail === 'both' ? [-1, 1] : p.rail === 'left' ? [-1] : p.rail === 'right' ? [1] : [];
  for (const sgn of rails) {
    const off = sgn * (W / 2 - st / 2);
    const at = (u, z) => [foot[0] + d[0] * u + side[0] * off, foot[1] + d[1] * u + side[1] * off, foot[2] + z];
    const r = railingSolids([at(0, rise), at((n - 1) * going, n * rise)], { height: p.railHeight ?? 914, cap: 89, spacing: 120, postEvery: 2400, postDepth: rise });
    if (!r.why) solids.push(...r.solids);
  }
  return { solids, risers: n, rise, going };
}

/* A stair along a path: each straight leg of a plan polyline is a flight, each
   corner a landing as wide as the stair, one riser up from the flight before.
   The risers are shared out over the flights by their runs, so every flight has
   the same rise and nearly the same going. `pts` [x, y] in plan; the foot and
   top heights come from `z0` and `z1`. Returns { solids, risers, rise, going, landings }. */
export function stairPathSolids(pts, z0, z1, p = {}) {
  const P = [];
  for (const q of pts) if (!P.length || Math.hypot(q[0] - P[P.length - 1][0], q[1] - P[P.length - 1][1]) > 1) P.push([q[0], q[1]]);
  if (P.length < 2) return { why: 'a stair needs a line from its foot to its top' };
  const dz = z1 - z0, W = p.width ?? 1000;
  if (!(dz > 50)) return { why: 'a stair needs its top higher than its foot' };
  const m = P.length - 1;
  const dirs = [], runs = [];
  for (let k = 0; k < m; k++) {
    const a = P[k], b = P[k + 1], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    dirs.push([(b[0] - a[0]) / L, (b[1] - a[1]) / L]);
    runs.push(L - (k > 0 ? W / 2 : 0) - (k < m - 1 ? W / 2 : 0));
  }
  if (runs.some((L) => !(L > 150))) return { why: `a leg is too short for a flight and a ${Math.round(W)} landing` };
  const n = Math.max(m + 1, Math.ceil(dz / (p.maxRise ?? 180) - 1e-9));
  const rise = dz / n, treads = n - 1 - (m - 1);
  if (treads < m) return { why: 'too few risers for that many flights; raise the top or add rise' };
  // Treads shared by run, largest remainder first.
  const total = runs.reduce((a, b) => a + b, 0), raw = runs.map((L) => (L / total) * treads);
  const t = raw.map((x) => Math.max(1, Math.floor(x)));
  while (t.reduce((a, b) => a + b, 0) < treads) { let best = 0; for (let k = 1; k < m; k++) if (raw[k] - t[k] > raw[best] - t[best]) best = k; t[best]++; }
  while (t.reduce((a, b) => a + b, 0) > treads) { let best = -1; for (let k = 0; k < m; k++) if (t[k] > 1 && (best < 0 || t[k] - raw[k] > t[best] - raw[best])) best = k; if (best < 0) break; t[best]--; }
  const solids = [], landings = [];
  let h = z0, minGoing = Infinity;
  for (let k = 0; k < m; k++) {
    const d = dirs[k], a = P[k], b = P[k + 1];
    const s0 = k > 0 ? W / 2 : 0, s1 = Math.hypot(b[0] - a[0], b[1] - a[1]) - (k < m - 1 ? W / 2 : 0);
    const foot = [a[0] + d[0] * s0, a[1] + d[1] * s0, h], top = [a[0] + d[0] * s1, a[1] + d[1] * s1, h + (t[k] + 1) * rise];
    const r = stairSolids(foot, top, { ...p, maxRise: rise * (1 + 1e-9) });
    if (r.why) return r;
    if (r.risers !== t[k] + 1) return { why: 'the flights could not share the risers evenly' };
    minGoing = Math.min(minGoing, r.going);
    solids.push(...r.solids);
    h = top[2];
    if (k < m - 1) {
      // The landing: the flight's top edge and the next flight's foot edge, closed round the corner.
      const e = dirs[k + 1], C = P[k + 1], sd = [d[1], -d[0]], se = [e[1], -e[0]];
      const q = [[C[0] - d[0] * W / 2 + sd[0] * W / 2, C[1] - d[1] * W / 2 + sd[1] * W / 2], [C[0] - d[0] * W / 2 - sd[0] * W / 2, C[1] - d[1] * W / 2 - sd[1] * W / 2],
        [C[0] + e[0] * W / 2 - se[0] * W / 2, C[1] + e[1] * W / 2 - se[1] * W / 2], [C[0] + e[0] * W / 2 + se[0] * W / 2, C[1] + e[1] * W / 2 + se[1] * W / 2]];
      const hull = convexHull2D(q);
      if (hull.length >= 3) { solids.push(prismSolid(hull.map((v) => [v[0], v[1], h - 200]), hull.map((v) => [v[0], v[1], h]), { part: 'Landing' })); landings.push(h); }
    }
  }
  return { solids, risers: n, rise, going: minGoing, landings: landings.length };
}
export function convexHull2D(pts) {
  const P = pts.map((q) => [q[0], q[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], hi = [];
  for (const q of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 1e-9) lo.pop(); lo.push(q); }
  for (const q of P.slice().reverse()) { while (hi.length >= 2 && cr(hi[hi.length - 2], hi[hi.length - 1], q) <= 1e-9) hi.pop(); hi.push(q); }
  return lo.slice(0, -1).concat(hi.slice(0, -1));
}
/* A curtain wall along a plan path (closed: an outline's sides): mullions at each
   end and at bays no wider than `bay`, transoms at the foot, the head and every
   `tier` between, a pane of glass in every cell. Mullions are `mullion` square on
   the face and `depth` deep, centred on the path. Sides take `heights` and `skip`
   as a Wall's do (edges from 0). Returns { solids, bays }. */
export function curtainWallSolids(path, closed, p = {}) {
  const P = [];
  for (const q of path) if (!P.length || Math.hypot(q[0] - P[P.length - 1][0], q[1] - P[P.length - 1][1]) > 1) P.push([q[0], q[1]]);
  if (closed && P.length > 2 && Math.hypot(P[0][0] - P[P.length - 1][0], P[0][1] - P[P.length - 1][1]) <= 1) P.pop();
  const n = closed ? P.length : P.length - 1;
  if (n < 1) return { why: 'a curtain wall needs a line of two points or more' };
  const z0 = p.z0 || 0, m = p.mullion ?? 60, D = p.depth ?? 150, bay = Math.max(m * 3, p.bay ?? 1500), tier = Math.max(m * 3, p.tier ?? 1200);
  const skip = new Set(p.skip || []), out = [];
  let bays = 0;
  for (let i = 0; i < n; i++) {
    if (skip.has(i)) continue;
    const A = P[i], B = P[(i + 1) % P.length], L = Math.hypot(B[0] - A[0], B[1] - A[1]);
    if (L < 3 * m) continue;
    const H = (p.heights && p.heights[i] > 0) ? p.heights[i] : p.height;
    const S = [(B[0] - A[0]) / L, (B[1] - A[1]) / L, 0], fr = { O: [A[0], A[1], z0], S, T: [0, 0, 1], N: [S[1], -S[0], 0] };
    const nb = Math.max(1, Math.ceil(L / bay)), nt = Math.max(1, Math.round(H / tier));
    const xs = Array.from({ length: nb + 1 }, (_, k) => L * k / nb), zs = Array.from({ length: nt + 1 }, (_, k) => H * k / nt);
    const box = (part, a, b, c, d, w0, w1) => { const x = frameBox(fr, a, b, c, d, w0, w1, { part }); if (x) out.push(x); };
    // A closed outline's corner mullion belongs to the side that starts there; an open path's last end gets its own.
    xs.forEach((x, k) => { if (k < nb || !closed) box('Mullion', Math.max(k === 0 && !closed ? 0 : -m / 2, x - m / 2), Math.min(k === nb && !closed ? L : L + m / 2, x + m / 2), 0, H, -D / 2, D / 2); });
    for (let k = 0; k < nb; k++) {
      const a = xs[k] + m / 2, b = xs[k + 1] - m / 2;
      zs.forEach((z, j) => box('Transom', a, b, Math.max(0, z - m / 2), Math.min(H, z + m / 2), -D / 2 + 10, D / 2 - 10));
      for (let j = 0; j < nt; j++) box('Glass', a, b, zs[j] + (j === 0 ? m : m / 2), zs[j + 1] - (j === nt - 1 ? m : m / 2), -6, 6);
      bays++;
    }
  }
  if (!out.length) return { why: 'every side is skipped or too short for a bay' };
  return { solids: out, bays };
}
/* A COLUMN standing from z0 to z1 at a plan point: square (`size` a side) or round
   (`size` across, sixteen sides), with a plinth and a cap a fifth wider when `trim`. */
export function columnSolids(at, z0, z1, p = {}) {
  if (!(z1 - z0 > 10)) return { why: 'a column needs its top above its foot' };
  const S = p.size ?? 150, round = p.shape === 'round';
  const ring = (r) => (round ? Array.from({ length: 16 }, (_, i) => [at[0] + r * Math.cos(i * Math.PI / 8), at[1] + r * Math.sin(i * Math.PI / 8)])
    : [[at[0] - r, at[1] - r], [at[0] + r, at[1] - r], [at[0] + r, at[1] + r], [at[0] - r, at[1] + r]]);
  const shaft = (r, za, zb, part) => { const q = ring(r); return prismSolid(q.map((v) => [v[0], v[1], za]), q.map((v) => [v[0], v[1], zb]), { part }); };
  const t = p.trim ? Math.min(S * 0.6, (z1 - z0) / 6) : 0;
  const out = [shaft(S / 2, z0 + t, z1 - t, 'Column')];
  if (t) out.push(shaft(S * 0.6, z0, z0 + t, 'Plinth'), shaft(S * 0.6, z1 - t, z1, 'Cap'));
  return { solids: out };
}

// ---------------------------------------------------------------- cutting by a plane
// The part of a solid on the side of the plane (through P, normal n) where
// (x - P)·n <= 0. Every face is clipped in its own plane; the cut faces' new
// edges, chained, make the cap. Returns { solid } or { why }.
export function cutSolid(solid, P, n) {
  n = norm(n);
  const side = (q) => dot(sub(q, P), n);
  const faces = [], capSegs = [];
  let keptAny = false, cutAny = false;
  for (const f of solid.faces) {
    const loops = [f.outer, ...(f.holes || [])];
    const sd = loops.flat().map(side);
    if (sd.every((v) => v <= 1e-9)) {
      // Kept whole; any of its edges lying in the plane still bound the cap.
      faces.push(f); keptAny = true;
      const tol = 1e-9 * Math.max(1, ...loops.flat().map((q) => len(sub(q, P))));
      for (const loop of loops) for (let i = 0; i < loop.length; i++) {
        const a = loop[i], b = loop[(i + 1) % loop.length];
        if (Math.abs(side(a)) <= tol && Math.abs(side(b)) <= tol) capSegs.push([a, b]);
      }
      continue;
    }
    if (sd.every((v) => v >= -1e-9)) { cutAny = true; continue; }
    cutAny = true; keptAny = true;
    const fn = norm(newell(f.outer));
    const fr = { O: f.outer[0], S: norm(sub(f.outer[1], f.outer[0])), T: null, N: fn };
    fr.T = cross(fn, fr.S);
    const to2 = (q) => { const r = sub(q, fr.O); return [dot(r, fr.S), dot(r, fr.T)]; };
    const to3 = (q) => add(add(fr.O, scl(fr.S, q[0])), scl(fr.T, q[1]));
    // The cut line in the face's plane: points with side == 0.
    const o2 = loops.map((l) => l.map(to2));
    const lineDir = cross(fn, n);
    if (len(lineDir) < 1e-12) continue;
    const ld = norm(lineDir);
    // a point on both planes
    const onBoth = (() => {
      const q0 = f.outer[0];
      const g = scl(cross(ld, fn), 1);  // in-face direction square to the line
      const den = dot(g, n);
      return add(q0, scl(g, -side(q0) / den));
    })();
    const a2 = to2(onBoth), d2 = [dot(ld, fr.S), dot(ld, fr.T)];
    const all = o2.flat(), R = Math.max(...all.map((q) => Math.hypot(q[0] - a2[0], q[1] - a2[1]))) * 2 + 1;
    const segs = o2.flatMap(polySegments);
    segs.push([[a2[0] - d2[0] * R, a2[1] - d2[1] * R], [a2[0] + d2[0] * R, a2[1] + d2[1] * R]]);
    const { arr, cells } = arrangementCells(segs, 1e-7 * R);
    const regions = regionsByLabel(arr, cells, (pt) => {
      if (!pointInPolygon2D(o2[0], pt[0], pt[1]) || o2.slice(1).some((h) => pointInPolygon2D(h, pt[0], pt[1]))) return null;
      return side(to3(pt)) < 0 ? 1 : null;
    });
    for (const rg of regions) {
      const outer3 = rg.outer.map(to3), holes3 = rg.holes.map((h) => h.map(to3));
      faces.push(faceToward(outer3, fn, holes3));
      for (const loop of [outer3, ...holes3]) for (let i = 0; i < loop.length; i++) {
        const a = loop[i], b = loop[(i + 1) % loop.length];
        if (Math.abs(side(a)) < 1e-6 * Math.max(1, R) && Math.abs(side(b)) < 1e-6 * Math.max(1, R)) capSegs.push([a, b]);
      }
    }
  }
  if (!keptAny) return { why: 'the whole solid is on the cut side' };
  if (!cutAny) return { solid: { ...solid, faces: solid.faces.slice() } };
  // The cap: the cut segments in the cutting plane, regions at even nesting depth.
  const cs = norm(Math.abs(n[0]) < 0.9 ? cross(n, [1, 0, 0]) : cross(n, [0, 1, 0])), ct = cross(n, cs);
  const c2 = (q) => { const r = sub(q, P); return [dot(r, cs), dot(r, ct)]; };
  const c3 = (q) => add(add(P, scl(cs, q[0])), scl(ct, q[1]));
  const segs2 = capSegs.map(([a, b]) => [c2(a), c2(b)]);
  if (!segs2.length) return { why: 'the cut leaves no closed section' };
  const span = Math.max(...segs2.flat().map((q) => Math.hypot(q[0], q[1]))) + 1;
  const arr = buildPlanarArrangement(segs2, { weldTolerance: 1e-6 * span });
  const loops = arr.faces.map((f) => f.outer).filter((l) => Math.abs(area2D(l)) > 1e-9 * span * span);
  for (const f of arr.faces) {
    if (Math.abs(area2D(f.outer)) <= 1e-9 * span * span) continue;
    const pt = interiorPoint2D(f.outer, f.holes);
    if (!pt) continue;
    const depth = loops.filter((l) => l !== f.outer && pointInPolygon2D(l, pt[0], pt[1])).length;
    if (depth % 2) continue;
    faces.push(faceToward(simplifyLoop2D(ccw(f.outer)).map(c3), n, (f.holes || []).map((h) => simplifyLoop2D(h).map(c3))));
  }
  return { solid: { ...solid, faces } };
}

// The two members' cutting plane. A bar (one long dimension) is cut on the
// bisector of the two axes through the point where they come closest; a plate
// on the plane through the line where the two outer faces meet and the line
// where the two inner faces meet.
function principal(solid) {
  const pts = solid.faces.flatMap((f) => f.outer);
  const c = scl(pts.reduce((s, q) => add(s, q), [0, 0, 0]), 1 / pts.length);
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const q of pts) { const d = sub(q, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i][j] += d[i] * d[j]; }
  // power iteration for the two largest axes
  const iter = (m, deflate) => { let v = [0.577, 0.577, 0.577]; for (let k = 0; k < 100; k++) { let w = [dot(m[0], v), dot(m[1], v), dot(m[2], v)]; if (deflate) w = sub(w, scl(deflate, dot(w, deflate))); const l = len(w); if (l < 1e-12) break; v = scl(w, 1 / l); } return v; };
  const a1 = iter(M, null), a2 = iter(M, a1), a3 = norm(cross(a1, a2));
  const ext = (a) => { const ds = pts.map((q) => dot(sub(q, c), a)); return [Math.min(...ds), Math.max(...ds)]; };
  return { c, axes: [a1, a2, a3], ext: [ext(a1), ext(a2), ext(a3)] };
}
export function miterPlane(A, B) {
  const pa = principal(A), pb = principal(B);
  const size = (p, i) => p.ext[i][1] - p.ext[i][0];
  const isBar = (p) => size(p, 1) < 0.3 * size(p, 0);
  if (isBar(pa) && isBar(pb)) {
    let a = pa.axes[0], b = pb.axes[0];
    if (dot(sub(pb.c, pa.c), a) < 0) a = scl(a, -1);
    if (dot(sub(pa.c, pb.c), b) < 0) b = scl(b, -1);
    const w = cross(a, b);
    if (len(w) < 1e-6) {
      // Parallel: end to end on one line meets square; apart, they never meet.
      const dl = sub(pb.c, pa.c), along = dot(dl, pa.axes[0]);
      const perp = len(sub(dl, scl(pa.axes[0], along)));
      if (perp > (size(pa, 1) + size(pb, 1)) / 2) return { why: 'the two run side by side; nothing to miter' };
      const ax = along >= 0 ? pa.axes[0] : scl(pa.axes[0], -1);
      const endA = dot(pa.c, ax) + (along >= 0 ? pa.ext[0][1] : -pa.ext[0][0]);
      const endB = dot(pb.c, ax) - (dot(pb.axes[0], ax) > 0 ? -pb.ext[0][0] : pb.ext[0][1]);
      const m = (endA + endB) / 2;
      return { P: add(pa.c, scl(ax, m - dot(pa.c, ax))), n: ax };
    }
    // closest points of the two axis lines
    const d0 = sub(pa.c, pb.c), aa = dot(a, a), bb = dot(b, b), ab = dot(a, b), ad = dot(a, d0), bd = dot(b, d0);
    const den = aa * bb - ab * ab;
    const s = (ab * bd - bb * ad) / den, t = (aa * bd - ab * ad) / den;
    const P = scl(add(add(pa.c, scl(a, s)), add(pb.c, scl(b, t))), 0.5);
    return { P, n: norm(sub(a, b)) };
  }
  // plates: mid-plane normals turned away from the other member
  let na = pa.axes[2], nb = pb.axes[2];
  if (dot(sub(pb.c, pa.c), na) > 0) na = scl(na, -1);
  if (dot(sub(pa.c, pb.c), nb) > 0) nb = scl(nb, -1);
  const lineDir = cross(na, nb);
  if (len(lineDir) < 1e-6) return { why: 'the two lie in one plane; nothing to miter' };
  const meet = (ca, oa, cb, ob) => {
    // a point on plane (ca + na*oa, na) and plane (cb + nb*ob, nb), nearest the midpoint
    const qa = add(ca, scl(na, oa)), qb = add(cb, scl(nb, ob));
    const ld = norm(lineDir);
    const n1 = na, n2 = nb, d1 = dot(n1, qa), d2 = dot(n2, qb);
    const c12 = dot(n1, n2), det = 1 - c12 * c12;
    const k1 = (d1 - d2 * c12) / det, k2 = (d2 - d1 * c12) / det;
    const base = add(scl(n1, k1), scl(n2, k2));
    const mid = scl(add(ca, cb), 0.5);
    return add(base, scl(ld, dot(sub(mid, base), ld)));
  };
  const ha = (pa.ext[2][1] - pa.ext[2][0]) / 2, hb = (pb.ext[2][1] - pb.ext[2][0]) / 2;
  // extents along the (possibly flipped) normals, measured from each centroid
  const off = (p, nrm, hi) => { const ds = p.ext[2]; const flipped = dot(nrm, p.axes[2]) < 0; return hi ? (flipped ? -ds[0] : ds[1]) : (flipped ? -ds[1] : ds[0]); };
  void ha; void hb;
  const L1 = meet(pa.c, off(pa, na, true), pb.c, off(pb, nb, true));
  const L2 = meet(pa.c, off(pa, na, false), pb.c, off(pb, nb, false));
  let n = norm(cross(lineDir, sub(L1, L2)));
  if (len(sub(L1, L2)) < 1e-9) n = norm(sub(na, nb));
  if (dot(sub(pa.c, L1), n) > 0) n = scl(n, -1);
  return { P: L1, n };
}
// Each member cut by its bisector with every other member it meets.
export function miterJoin(solids) {
  if (solids.length < 2) return { why: 'pick two or three members to join' };
  const out = solids.map((s) => ({ ...s, faces: s.faces.slice() }));
  const planes = [];
  for (let i = 0; i < solids.length; i++) for (let j = i + 1; j < solids.length; j++) {
    const pl = miterPlane(solids[i], solids[j]);
    if (pl.why) return { why: `members ${i + 1} and ${j + 1}: ${pl.why}` };
    planes.push({ i, j, ...pl });
    const ci = cutSolid(out[i], pl.P, pl.n);
    const cj = cutSolid(out[j], pl.P, scl(pl.n, -1));
    if (ci.why) return { why: `member ${i + 1}: ${ci.why}` };
    if (cj.why) return { why: `member ${j + 1}: ${cj.why}` };
    out[i] = ci.solid; out[j] = cj.solid;
  }
  return { solids: out, planes };
}

// ---------------------------------------------------------------- terrain
/* A height grid made finer and smoother: `factor` new samples per old cell
   along each axis by Catmull-Rom (bicubic) interpolation, then `smooth`
   passes of a 3 x 3 average, so a 0.5 m DEM does not show its triangles.
   Missing samples take their nearest valid neighbour first. The first and
   last samples stay where they were: the grid covers the same ground. */
export function refineGrid(grid, factor = 1, smooth = 0) {
  const f = Math.max(1, Math.round(factor)), C = grid.cols, R = grid.rows;
  const src = new Float64Array(C * R);
  for (let k = 0; k < C * R; k++) { const v = grid.values[k]; src[k] = v != null && Number.isFinite(v) && v !== grid.nodata ? v : NaN; }
  for (let k = 0; k < C * R; k++) if (Number.isNaN(src[k])) {
    const i = k % C, j = (k / C) | 0;
    for (let r = 1; r < Math.max(C, R) && Number.isNaN(src[k]); r++) for (const [di, dj] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
      const ii = i + di, jj = j + dj;
      if (ii >= 0 && jj >= 0 && ii < C && jj < R && !Number.isNaN(src[jj * C + ii]) && Number.isNaN(src[k])) src[k] = src[jj * C + ii];
    }
  }
  const at = (i, j) => src[Math.max(0, Math.min(R - 1, j)) * C + Math.max(0, Math.min(C - 1, i))];
  const cr = (p0, p1, p2, p3, t) => 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
  const cols = (C - 1) * f + 1, rows = (R - 1) * f + 1;
  let out = new Float64Array(cols * rows);
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const x = i / f, y = j / f, i0 = Math.floor(x), j0 = Math.floor(y), tx = x - i0, ty = y - j0;
    const row = (jj) => cr(at(i0 - 1, jj), at(i0, jj), at(i0 + 1, jj), at(i0 + 2, jj), tx);
    out[j * cols + i] = cr(row(j0 - 1), row(j0), row(j0 + 1), row(j0 + 2), ty);
  }
  for (let s = 0; s < (smooth | 0); s++) {
    const nx = new Float64Array(out.length);
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      let sum = 0, n = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const ii = i + di, jj = j + dj; if (ii >= 0 && jj >= 0 && ii < cols && jj < rows) { sum += out[jj * cols + ii]; n++; } }
      nx[j * cols + i] = sum / n;
    }
    out = nx;
  }
  return { cols, rows, cell: grid.cell / f, values: out, nodata: null };
}
// A height grid (row-major, `cols` x `rows`, row 0 at the north edge) into a
// closed mesh: the ground on top, four skirts, a flat base `base` below the
// lowest sample. `cell` is the grid spacing, `scaleZ` exaggerates heights, and
// `step` samples every n-th cell. Missing samples (null/NaN) take the nearest
// valid neighbour in their row. Returns { vertices, triangles, min, max }.
export function terrainMesh(grid, p) {
  const step = Math.max(1, p.step | 0 || 1);
  const cols = Math.floor((grid.cols - 1) / step) + 1, rows = Math.floor((grid.rows - 1) / step) + 1;
  if (cols < 2 || rows < 2) return { why: 'the grid needs at least 2 x 2 samples' };
  const z = new Float64Array(cols * rows);
  let min = Infinity, max = -Infinity, valid = 0;
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const v = grid.values[(j * step) * grid.cols + i * step];
    const ok = v != null && Number.isFinite(v) && v !== grid.nodata;
    z[j * cols + i] = ok ? v : NaN;
    if (ok) { valid++; if (v < min) min = v; if (v > max) max = v; }
  }
  if (!valid) return { why: 'the grid has no valid heights' };
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    if (!Number.isNaN(z[j * cols + i])) continue;
    let best = null;
    for (let r = 1; r < Math.max(cols, rows) && best == null; r++) for (const [di, dj] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
      const ii = i + di, jj = j + dj;
      if (ii >= 0 && jj >= 0 && ii < cols && jj < rows && !Number.isNaN(z[jj * cols + ii])) { best = z[jj * cols + ii]; break; }
    }
    z[j * cols + i] = best ?? min;
  }
  const cell = (p.cell || grid.cell || 1) * step, sz = p.scaleZ ?? 1;
  // A pad is level at `z`, or on its `plane` [a, b, c] (z = a x + b y + c): a drive up a slope.
  const padZ = (pd, x, y) => (pd.plane ? pd.plane[0] * x + pd.plane[1] * y + pd.plane[2] : pd.z);
  const zBase = Math.min((min - (p.zero ?? min)) * sz, ...(p.pads || []).flatMap((pd) => (pd.poly || []).map((q) => padZ(pd, q[0], q[1])))) - (p.base ?? 10);
  const ox = p.origin ? p.origin[0] : 0, oy = p.origin ? p.origin[1] : 0;
  const X = (i) => ox + i * cell, Y = (j) => oy + (rows - 1 - j) * cell;
  /* PADS: ground levelled inside closed plan outlines, each at its own final Z
     (a terrace, a building pad, a drive). A sample inside a pad takes the pad's
     height; the last pad listed wins where two overlap. */
  const pads = (p.pads || []).filter((pd) => pd.poly && pd.poly.length >= 3);
  /* A GRADED pad (`grade` mm) has no step at its edge: outside it the ground eases from the pad's edge height back to
     the file's over that distance, the nearest graded pad winning. */
  const edgeNear = (P, x, y) => {
    let best = null;
    for (let e = 0; e < P.length; e++) {
      const a = P[e], b = P[(e + 1) % P.length], dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
      const t = L2 > 0 ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L2)) : 0;
      const c = [a[0] + dx * t, a[1] + dy * t], d = Math.hypot(x - c[0], y - c[1]);
      if (!best || d < best.d) best = { d, c };
    }
    return best;
  };
  const H = (i, j) => {
    for (let k = pads.length - 1; k >= 0; k--) if (pointInPolygon2D(pads[k].poly, X(i), Y(j))) return padZ(pads[k], X(i), Y(j));
    const ground = (z[j * cols + i] - (p.zero ?? min)) * sz;
    let near = null;
    for (const pd of pads) {
      if (!(pd.grade > 0)) continue;
      const e = edgeNear(pd.poly, X(i), Y(j));
      if (e.d < pd.grade && (!near || e.d / pd.grade < near.t)) near = { t: e.d / pd.grade, z: padZ(pd, e.c[0], e.c[1]) };
    }
    if (!near) return ground;
    const s = near.t * near.t * (3 - 2 * near.t);
    return near.z + (ground - near.z) * s;
  };
  const vertices = [], triangles = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) vertices.push([X(i), Y(j), H(i, j)]);
  /* A pad's edge is drawn, not sampled. A step on the grid follows the cells, a
     sawtooth on any edge not square to it. So each sample within a cell's
     diagonal of a pad's edge (anything a triangle can join across it) is moved: on the higher side onto the edge itself, on the lower side to
     `band` past it, so the whole step falls inside that band — where a retaining
     wall `band` thick, standing on the lower side, covers it. */
  if (pads.length) {
    const band = Math.min(p.band ?? 250, 0.9 * cell);
    // Every sample a triangle can join across the edge: a cell's diagonal.
    const reach = cell * Math.SQRT2 * 1.001;
    const heightAt = (x, y) => {
      for (let k = pads.length - 1; k >= 0; k--) if (pointInPolygon2D(pads[k].poly, x, y)) return padZ(pads[k], x, y);
      const i = Math.max(0, Math.min(cols - 1, Math.round((x - ox) / cell))), j = Math.max(0, Math.min(rows - 1, Math.round((rows - 1) - (y - oy) / cell)));
      return (z[j * cols + i] - (p.zero ?? min)) * sz;
    };
    const ccwPads = pads.filter((pd) => !(pd.grade > 0)).map((pd) => ({ ...pd, poly: area2D(pd.poly) < 0 ? pd.poly.slice().reverse() : pd.poly }));
    for (const v of vertices) {
      if (v === undefined) continue;
      let best = null;
      for (const pd of ccwPads) {
        const P = pd.poly;
        for (let e = 0; e < P.length; e++) {
          const a = P[e], b = P[(e + 1) % P.length];
          const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
          if (!(L2 > 0)) continue;
          const t = Math.max(0, Math.min(1, ((v[0] - a[0]) * dx + (v[1] - a[1]) * dy) / L2));
          const c = [a[0] + dx * t, a[1] + dy * t], d = Math.hypot(v[0] - c[0], v[1] - c[1]);
          if (d >= reach || (best && d >= best.d)) continue;
          const L = Math.sqrt(L2);
          best = { d, c, n: [dy / L, -dx / L] };   // outward for a CCW pad
        }
      }
      if (!best) continue;
      const zIn = heightAt(best.c[0] - best.n[0] * cell * 0.25, best.c[1] - best.n[1] * cell * 0.25);
      const zOut = heightAt(best.c[0] + best.n[0] * cell * 0.25, best.c[1] + best.n[1] * cell * 0.25);
      const vIn = (v[0] - best.c[0]) * best.n[0] + (v[1] - best.c[1]) * best.n[1] < 0;
      const high = vIn ? zIn >= zOut : zOut > zIn;
      const lowSide = zIn >= zOut ? 1 : -1;            // +n: the low side is outside the pad
      const to = high ? best.c : [best.c[0] + best.n[0] * band * lowSide, best.c[1] + best.n[1] * band * lowSide];
      v[0] = to[0]; v[1] = to[1];
    }
  }
  const top = (i, j) => j * cols + i;
  for (let j = 0; j + 1 < rows; j++) for (let i = 0; i + 1 < cols; i++) {
    const a = top(i, j), b = top(i + 1, j), c = top(i + 1, j + 1), d = top(i, j + 1);
    // rows run south as j grows, so (a, d, c) and (a, c, b) face up
    triangles.push([a, d, c], [a, c, b]);
  }
  // Base ring under the boundary, walking the boundary counter-clockwise from above.
  const ring = [];
  for (let i = 0; i < cols; i++) ring.push([i, rows - 1]);
  for (let j = rows - 2; j >= 0; j--) ring.push([cols - 1, j]);
  for (let i = cols - 2; i >= 0; i--) ring.push([i, 0]);
  for (let j = 1; j < rows - 1; j++) ring.push([0, j]);
  const baseStart = vertices.length;
  for (const [i, j] of ring) vertices.push([X(i), Y(j), zBase]);
  for (let k = 0; k < ring.length; k++) {
    const k2 = (k + 1) % ring.length;
    const t0 = top(...ring[k]), t1 = top(...ring[k2]), b0 = baseStart + k, b1 = baseStart + k2;
    triangles.push([t0, b0, b1], [t0, b1, t1]);
  }
  // The base: a fan from its centre, facing down.
  const cIdx = vertices.length;
  vertices.push([X((cols - 1) / 2), Y((rows - 1) / 2), zBase]);
  for (let k = 0; k < ring.length; k++) triangles.push([cIdx, baseStart + (k + 1) % ring.length, baseStart + k]);
  return { vertices, triangles, min, max, cols, rows, cell };
}
// Contour lines of the same grid every `interval` of height (before scaleZ),
// as 3D polylines on the ground.
export function terrainContours(grid, p, marchingSquares) {
  const step = Math.max(1, p.step | 0 || 1);
  const cols = Math.floor((grid.cols - 1) / step) + 1, rows = Math.floor((grid.rows - 1) / step) + 1;
  const vals = new Float64Array(cols * rows);
  let min = Infinity, max = -Infinity;
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const v = grid.values[(j * step) * grid.cols + i * step];
    const ok = v != null && Number.isFinite(v) && v !== grid.nodata;
    vals[i * rows + j] = ok ? v : NaN;
    if (ok) { min = Math.min(min, v); max = Math.max(max, v); }
  }
  // A missing sample takes its nearest valid neighbour in its row or column, as the mesh does;
  // a contour traced through a NaN would carry it into every point it touches.
  for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
    if (!Number.isNaN(vals[i * rows + j])) continue;
    let fill = null;
    for (let r = 1; r < Math.max(cols, rows) && fill == null; r++) for (const [di, dj] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
      const ii = i + di, jj = j + dj;
      if (ii >= 0 && jj >= 0 && ii < cols && jj < rows && !Number.isNaN(vals[ii * rows + jj])) { fill = vals[ii * rows + jj]; break; }
    }
    vals[i * rows + j] = fill ?? min;
  }
  const cell = (p.cell || grid.cell || 1) * step, sz = p.scaleZ ?? 1;
  const ox = p.origin ? p.origin[0] : 0, oy = p.origin ? p.origin[1] : 0;
  const zero = p.zero ?? min;
  const out = [];
  if (!(p.interval > 0)) return out;
  for (let h = Math.ceil(min / p.interval) * p.interval; h <= max; h += p.interval) {
    for (const line of marchingSquares(vals, cols, rows, h)) {
      out.push({ height: h, closed: line.closed, pts: line.pts.map(([ci, cj]) => [ox + ci * cell, oy + (rows - 1 - cj) * cell, (h - zero) * sz]) });
    }
  }
  return out;
}

// ---------------------------------------------------------------- lamps
// A glowing part's emission for a bulb: a closed diffuse shade of area A (m²)
// passing flux F (lm) shines at L = F / (π A) cd/m². Rendre's emission is in
// its own radiance units, `k` cd/m² each (108 sets a night view right at
// +2 EV), and its strength multiplies the colour's luminance.
export const LAMP_COLOR_2700K = [1.0, 0.55, 0.22];
export function lampEmission({ watts = 60, lumensPerWatt = 800 / 60, areaM2, k = 108, color = LAMP_COLOR_2700K }) {
  if (!(areaM2 > 0)) return null;
  const L = watts * lumensPerWatt / (Math.PI * areaM2);
  const lum = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
  return { luminance: L, strength: L / k / lum, color: color.slice() };
}
