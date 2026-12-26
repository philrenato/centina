// A wall of one thickness inside any closed solid, with some faces opened.
//
// Every kept face is moved in by the wall, and where two faces met at an edge the
// two moved faces are solved for the point they share, so an edge of the solid
// has its own edge inside. Three or more faces at a corner are solved together.
// Nothing is cut and nothing is fitted along an edge: the inside has the same
// faces, edges and corners as the outside, and an opened face keeps the strip
// between its outline and the inside's.
//
// What that asks for:
//   - A face that has to reach farther inside than outside (two walls meeting in
//     an inner corner) is first continued past its own border along itself.
//   - A round smaller than the wall has no inside: the two faces it joined meet
//     there instead.
//   - A wall thicker than the solid can hold turns an edge round or brings the
//     inside too near another outside face. Both are measured, and refused.

import { representativeInteriorPoint } from './facesplit.mjs';
import { offsetWithin } from './offsetfit.mjs';
import { surfaceInsertKnot } from './surfaceknots.mjs';
import { surfacePoint, surfacePointAndPartials, surfaceClosure, closestPointOnSurface } from './surface.mjs';
import { pointInUVPolygon, polylineSelfIntersects, signedArea2D } from './trim.mjs';
import { surfacePlane } from './faceflux.mjs';
import { outlineSolid, outlineFrom, orientFaces } from './solidcut.mjs';
import { outwardSense } from './solidsweep.mjs';
import { closeInFrame } from './solidbool.mjs';
import { modelUnit, weldReach, framePoint, frameSolid, unframeFaces, unframeBrep, unframeEdges } from './modelframe.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const SOLVED = 1e-7;       // how near a solved point stands to every face it is on
const FREE = 1e-4;         // squared sine under which two faces are one tangent plane
const MEETS = 2e-5;        // how far a corner of many faces may miss one of them
const HELD = 2e-3;         // the share of the wall that may be missing at a sample

const unit = (a) => { const l = length(a); return l > 0 ? scale(a, 1 / l) : null; };

// ---- Continuing a surface past its border

// One end of one direction moved out by `by` in that direction's own parameter:
// the end's last span, read past its knot.
function extendEnd(srf, dir, atEnd, by) {
  const deg = dir === 'u' ? srf.degU : srf.degV, knots = dir === 'u' ? srf.knotsU : srf.knotsV;
  const lo = knots[0], hi = knots[knots.length - 1], eps = (hi - lo) * 1e-12;
  const inner = knots.filter((k) => k > lo + eps && k < hi - eps);
  let s = srf;
  if (inner.length) {
    const k = atEnd ? inner[inner.length - 1] : inner[0], have = inner.filter((x) => Math.abs(x - k) <= eps).length;
    if (have < deg) s = surfaceInsertKnot(srf, dir, k, deg - have);
  }
  const K = (dir === 'u' ? s.knotsU : s.knotsV).slice(), n = K.length;
  const a = atEnd ? (inner.length ? inner[inner.length - 1] : lo) : lo, b = atEnd ? hi : (inner.length ? inner[0] : hi);
  const t = atEnd ? (hi + by - a) / (b - a) : -by / (b - a);
  const H = (p) => { const w = p[3] ?? 1; return [p[0] * w, p[1] * w, p[2] * w, w]; };
  const move = (line) => {
    const at = atEnd ? line.length - deg - 1 : 0;
    let row = line.slice(at, at + deg + 1).map(H);
    const out = new Array(deg + 1);
    out[atEnd ? 0 : deg] = row[atEnd ? 0 : deg];
    for (let r = 1; r <= deg; r++) {
      row = row.slice(1).map((q, i) => q.map((x, c) => row[i][c] * (1 - t) + x * t));
      if (atEnd) out[r] = row[0]; else out[deg - r] = row[row.length - 1];
    }
    const back = out.map((q) => [q[0] / q[3], q[1] / q[3], q[2] / q[3], q[3]]);
    return atEnd ? [...line.slice(0, at), ...back] : [...back, ...line.slice(deg + 1)];
  };
  for (let i = 0; i <= deg; i++) { if (atEnd) K[n - 1 - i] = hi + by; else K[i] = lo - by; }
  const net = s.ctrlNet;
  const ctrlNet = dir === 'v' ? net.map((row) => move(row)) : (() => { const cols = net[0].map((_, j) => move(net.map((r) => r[j]))); return cols[0].map((_, i) => cols.map((c) => c[i])); })();
  if (!ctrlNet.every((row) => row.every((p) => p[3] > 0 && p.every(Number.isFinite)))) return null;
  return dir === 'u' ? { ...s, knotsU: K, ctrlNet } : { ...s, knotsV: K, ctrlNet };
}

/** `srf` continued along itself by the four parameter amounts { u0, u1, v0, v1 }, or null. */
export function extendSurface(srf, by) {
  let s = srf;
  for (const [dir, end, d] of [['u', false, by.u0], ['u', true, by.u1], ['v', false, by.v0], ['v', true, by.v1]]) if (d > 0) { s = s && extendEnd(s, dir, end, d); }
  return s;
}

// ---- A face moved in

const domain = (s) => ({ lo: [s.knotsU[0], s.knotsV[0]], hi: [s.knotsU[s.knotsU.length - 1], s.knotsV[s.knotsV.length - 1]] });

// The nearest point of a surface to `x`, walked to from `seed`, with how far past
// the border the true foot lies (in parameters) when it stops against one.
function nearestFoot(srf, dom, x, seed) {
  let u = Math.min(dom.hi[0], Math.max(dom.lo[0], seed[0])), v = Math.min(dom.hi[1], Math.max(dom.lo[1], seed[1]));
  const wu = dom.hi[0] - dom.lo[0], wv = dom.hi[1] - dom.lo[1];
  let e = null, past = [0, 0];
  for (let k = 0; k < 60; k++) {
    e = surfacePointAndPartials(srf, u, v);
    const r = sub(x, e.point), E = dot(e.su, e.su), F = dot(e.su, e.sv), G = dot(e.sv, e.sv), a = dot(r, e.su), b = dot(r, e.sv), det = E * G - F * F;
    const tiny = 1e-20 + 1e-14 * (E * wu * wu + G * wv * wv);
    let du = 0, dv = 0;
    if (E * wu * wu > tiny && G * wv * wv > tiny && det > 1e-12 * E * G) { du = (G * a - F * b) / det; dv = (E * b - F * a) / det; } else if (E * wu * wu > tiny) du = a / E; else if (G * wv * wv > tiny) dv = b / G;
    // A bound direction gives up its step, and the other takes the one it has alone.
    const cu = (u <= dom.lo[0] && du < 0) || (u >= dom.hi[0] && du > 0), cv = (v <= dom.lo[1] && dv < 0) || (v >= dom.hi[1] && dv > 0);
    past = [cu ? du : 0, cv ? dv : 0];
    if (cu && !cv && G * wv * wv > tiny) dv = b / G; else if (cv && !cu && E * wu * wu > tiny) du = a / E;
    const most = 0.25, nu = cu ? u : Math.min(dom.hi[0], Math.max(dom.lo[0], u + Math.max(-most * wu, Math.min(most * wu, du)))), nv = cv ? v : Math.min(dom.hi[1], Math.max(dom.lo[1], v + Math.max(-most * wv, Math.min(most * wv, dv))));
    const still = Math.abs(nu - u) <= wu * 1e-14 && Math.abs(nv - v) <= wv * 1e-14;
    u = nu; v = nv;
    if (still) break;
  }
  let n = unit(cross(e.su, e.sv));
  if (!n || length(cross(e.su, e.sv)) < 1e-9 * (dot(e.su, e.su) + dot(e.sv, e.sv))) {
    const mu = (dom.lo[0] + dom.hi[0]) / 2, mv = (dom.lo[1] + dom.hi[1]) / 2, f = surfacePointAndPartials(srf, u + (mu - u) * 1e-5, v + (mv - v) * 1e-5);
    n = unit(cross(f.su, f.sv));
  }
  return { uv: [u, v], q: e.point, n, past };
}

const tipAt = (frame, uv) => [0, 1].some((ax) => (uv[ax] === frame.lo[ax] && frame.poles[ax][0]) || (uv[ax] === frame.hi[ax] && frame.poles[ax][1]));

// A point on the seam or the middle line of a closed direction stays exactly on it,
// where the face is later halved.
const onLine = (frame, from, uv) => uv.map((x, ax) => {
  if (!frame.closed[ax]) return x;
  const { lo, hi } = frame, at = [lo[ax], (lo[ax] + hi[ax]) / 2, hi[ax]].find((v) => v === from[ax]);
  return at !== undefined && Math.abs(x - at) < 1e-5 * (hi[ax] - lo[ax]) ? at : x;
});

const planeFrame = (n) => { const a = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], x = unit(cross(a, n)); return [x, cross(n, x)]; };

// The face as it will stand: a plane by its equation, anything else by its own
// surface `O`. `back` is how far inward it has moved, 0 for an opened face.
function movedFace(f, sense, back, tolerance) {
  const plane = surfacePlane(f.srf, 1e-7);
  if (plane) {
    const n = plane.normal, at = sub(plane.point, scale(n, sense * back));
    return { f, sense, back, plane: { n, at }, reach: () => ({ n, r: null }), on: (x) => ({ n, r: dot(sub(x, at), n), past: null }) };
  }
  const shut = surfaceClosure(f.srf), m = { f, sense, back, shut, grown: { u0: 0, u1: 0, v0: 0, v1: 0 } };
  m.build = () => {
    const E = extendSurface(f.srf, m.grown);
    if (!E) return { ok: false };
    if (!back) { m.O = E; m.dom = domain(E); return { ok: true }; }
    const o = offsetWithin(E, -sense * back, tolerance);
    if (!o.surface || o.clamped) return { ok: false, most: o.safeMaxDistance };
    m.O = o.surface; m.dom = domain(m.O);
    return { ok: true, off: o.deviation };
  };
  m.on = (x, seed) => { const g = nearestFoot(m.O, m.dom, x, seed); return { n: g.n, r: dot(sub(x, g.q), g.n), past: g.past, uv: g.uv, side: length(sub(sub(x, g.q), scale(g.n, dot(sub(x, g.q), g.n)))) }; };
  return m;
}

// The point nearest `p` that lies on every moved face given. Faces that share a
// tangent plane count once; the point does not slide along what they leave free.
function solveOn(p, list) {
  let x = p.slice(), worst = Infinity, got = null;
  const seeds = list.map((l) => l.uv);
  for (let k = 0; k < 40; k++) {
    got = list.map((l, i) => l.face.on(x, seeds[i]));
    got.forEach((g, i) => { if (g.uv) seeds[i] = g.uv; });
    if (got.some((g) => !g.n)) return null;
    worst = Math.max(...got.map((g) => Math.abs(g.r)));
    if (worst < SOLVED * 1e-3) break;
    // Orthogonal directions out of the normals, strongest first.
    const basis = [];
    const left = got.map((g) => ({ n: g.n.slice(), r: -g.r }));
    for (let d = 0; d < 3; d++) {
      let best = null;
      for (const l of left) { const s = dot(l.n, l.n); if (!best || s > best.s) best = { s, l }; }
      if (!best || best.s < FREE) break;
      const len = Math.sqrt(best.s), e = scale(best.l.n, 1 / len), h = best.l.r / len;
      basis.push([e, h]);
      for (const l of left) { const c = dot(l.n, e); l.r -= c * h; l.n = sub(l.n, scale(e, c)); }
    }
    const step = basis.reduce((s, [e, h]) => add(s, scale(e, h)), [0, 0, 0]);
    x = add(x, step);
    if (length(step) < SOLVED * 1e-5) { got = list.map((l, i) => l.face.on(x, seeds[i])); worst = Math.max(...got.map((g) => Math.abs(g.r))); break; }
  }
  return { x, worst, got, seeds };
}

// Edges chained into runs: a node where exactly two edges of one pair of faces meet
// is part way along a run. A closed run with no corner on it starts anywhere.
function edgeRuns(uses) {
  const beside = new Map(), done = new Set(), runs = [];
  for (const [k, u] of uses) {
    const [a, b] = k.split('|').map(Number), label = u.map((x) => x.f.index).sort((x, y) => x - y).join('|');
    for (const [p, q] of [[a, b], [b, a]]) { if (!beside.has(p)) beside.set(p, []); beside.get(p).push({ to: q, key: k, label }); }
  }
  const through = (r) => { const l = beside.get(r); return l.length === 2 && l[0].label === l[1].label; };
  const walk = (from, e) => {
    const run = [from];
    for (let at = from; e && !done.has(e.key);) { done.add(e.key); run.push(e.to); const back = e.key; at = e.to; e = at !== from && through(at) ? beside.get(at).find((x) => x.key !== back) : null; }
    return run;
  };
  for (const r of beside.keys()) if (!through(r)) for (const e of beside.get(r)) if (!done.has(e.key)) { const run = walk(r, e); run.corner = true; runs.push(run); }
  for (const r of beside.keys()) for (const e of beside.get(r)) if (!done.has(e.key)) runs.push(walk(r, e));
  return runs;
}

// ---- The whole shell

// Two faces' copies of an edge stand up to `gape` apart, so points along it closer
// than a few gapes have no order of their own, and their places inside can change
// over. One of each such pair goes, from both faces at once.
function thinEdges(out) {
  const { nodes } = out, P = nodes.points, near = Math.min(4 * out.gape, nodes.most), uses = new Map();
  const step = (x, y) => length(sub(P[x.r], P[y.r]));
  const ringed = out.faces.flatMap((f) => f.loops.map((loop, li) => {
    const cells = loop.map((c) => ({ f, c, r: nodes.root(c.id), on: true }));
    cells.forEach((x, i) => { x.next = cells[(i + 1) % cells.length]; cells[(i + 1) % cells.length].prev = x; if (!uses.has(x.r)) uses.set(x.r, []); uses.get(x.r).push(x); });
    return { f, li, cells, left: cells.length };
  }));
  const ringOf = new Map(ringed.flatMap((g) => g.cells.map((x) => [x, g])));
  // A closed face is halved on these lines, so a point on one stays.
  const held = ({ f: { frame }, c }) => [0, 1].some((ax) => frame.closed[ax] && [frame.lo[ax], frame.hi[ax], (frame.lo[ax] + frame.hi[ax]) / 2].includes(c.uv[ax]));
  const ends = (x) => [x.prev.r, x.next.r].sort((a, b) => a - b).join();
  for (const g of ringed) for (const x of g.cells) {
    if (!x.on || Math.min(step(x, x.prev), step(x, x.next)) > near) continue;
    const both = uses.get(x.r);
    if (both.length !== 2 || ends(both[0]) !== ends(both[1]) || both.some((y) => held(y) || ringOf.get(y).left < 5)) continue;
    for (const y of both) { y.on = false; y.prev.next = y.next; y.next.prev = y.prev; ringOf.get(y).left--; }
  }
  for (const g of ringed) g.f.loops[g.li] = g.cells.filter((x) => x.on).map((x) => x.c);
}

// The shell is built in the frame of the solid's size (kernel/modelframe.mjs): the
// wall and the fit tolerance go in divided by the unit, and the answer comes back.
export function shellFaces(solid, open, wall, opts = {}) {
  const unit = modelUnit(solid), weld = weldReach(opts.flush, unit);
  if (unit === 1) return shellInFrame(solid, open, wall, { ...opts, weld });
  const f = frameSolid(solid, unit);
  const r = shellInFrame(f.solid, open, wall / unit, { ...opts, weld, ...(opts.tolerance == null ? {} : { tolerance: opts.tolerance / unit }) });
  if (!r.ok) return { ...r, points: r.points.map((p) => framePoint(p, unit)), edges: unframeEdges(r.edges, unit) };
  return { ...r, faces: unframeFaces(r.faces, unit, f.homes), solid: unframeBrep(r.solid, unit, null, f.homes), volume: r.volume * unit ** 3, maxWeld: r.maxWeld * unit };
}

/**
 * `solid`  { faces: [{ srf, trimLoop?, trimHoles? }], triangles }
 * `open`   indices of the faces to open
 * `wall`   the thickness, inward
 *
 * On success { ok, faces, solid, stats, verdict, loopOwner, volume }: `faces` are
 * { srf, outer, holes, sense, role, of }, role 'outer' | 'inner' | 'rim', `of` the
 * face it came from. On refusal { ok: false, kind, reason, points, edges, faces }
 * with kind 'open' (the solid is not closed), 'pick' (an opening names no face),
 * 'thick', 'corner', 'tangent', 'curve' or 'sew'.
 */
function shellInFrame(solid, open, wall, opts) {
  const tolerance = opts.tolerance ?? 2e-4, isOpen = new Set(open);
  const refuse = (kind, reason, at = {}) => ({ ok: false, kind, reason, points: [], edges: [], faces: [], ...at });
  if (!(wall > 0) || !Number.isFinite(wall)) return refuse('thick', 'the wall has to be more than nothing');
  // An opening that names no face would leave the shell shut without a word.
  const stray = [...isOpen].find((i) => !(Number.isInteger(i) && i >= 0 && i < solid.faces.length));
  if (stray !== undefined) return refuse('pick', `face ${String(stray)} is not one of its faces`);
  const out = outlineSolid(solid, opts.weld), { nodes } = out, P = nodes.points;
  if (out.naked.length) return refuse('open', `${out.naked.length} of its edges have a face on one side only`, { edges: out.naked });
  thinEdges(out);
  const count = solid.faces.length;
  if (!solid.faces.some((_, i) => !isOpen.has(i))) return refuse('thick', 'every face is open, so there is no wall left');
  const turn = orientFaces(out, (i) => outwardSense(solid, i));
  if (!turn.ok) return refuse('sew', turn.reason, { edges: turn.edges || [] });
  const sense = turn.sense;

  // Who meets at each node, and across each edge.
  const at = new Map();
  for (const f of out.faces) for (const l of f.loops) for (const c of l) { const r = nodes.root(c.id); if (!at.has(r)) at.set(r, new Map()); if (!at.get(r).has(f.index)) at.get(r).set(f.index, c.uv); }
  const across = (f, li, i) => { const l = f.loops[li], u = turn.uses.get(turn.key(nodes.root(l[i].id), nodes.root(l[(i + 1) % l.length].id))); const o = u && u.find((x) => x.f !== f); return o ? o.f.index : f.index; };

  const moved = [], gone = new Set();
  for (const f of out.faces) {
    const m = movedFace(f, sense[f.index], isOpen.has(f.index) ? 0 : wall, tolerance);
    moved.push(m);
    if (m.plane) continue;
    const b = m.build();
    if (!b.ok) { if (isOpen.has(f.index) || !(b.most > 0)) return refuse('curve', 'a face folds over itself', { faces: [f.index] }); gone.add(f.index); m.most = b.most; }
  }
  // A round with no inside hands over to the faces it runs smoothly into.
  const normalAt = (i, uv) => { const e = surfacePointAndPartials(solid.faces[i].srf, uv[0], uv[1]), n = unit(cross(e.su, e.sv)); return n && scale(n, sense[i]); };
  const beside = new Map();
  for (const i of gone) {
    const f = out.faces[i], seen = new Map();
    f.loops.forEach((l, li) => l.forEach((c, k) => {
      const g = across(f, li, k); if (g === i) return;
      const d = l[(k + 1) % l.length], r = nodes.root(c.id), q = nodes.root(d.id); if (r === q) return;
      const a = normalAt(i, c.uv), b = normalAt(g, at.get(r).get(g)), a2 = normalAt(i, d.uv), b2 = normalAt(g, at.get(q).get(g));
      const smooth = a && b && a2 && b2 && dot(a, b) > 0.999 && dot(a2, b2) > 0.999;
      seen.set(g, (seen.get(g) ?? true) && smooth);
    }));
    beside.set(i, [...seen].filter(([, s]) => s).map(([g]) => g));
  }
  // A band along an edge has its two faces beside it. A patch where bands meet has
  // only bands, and takes theirs.
  const direct = (i) => beside.get(i).filter((g) => !gone.has(g));
  const heirs = (i) => { const d = direct(i); return d.length > 1 ? d : [...new Set([...d, ...beside.get(i).filter((g) => gone.has(g)).flatMap(direct)])]; };
  for (const i of gone) {
    const h = new Set(heirs(i));
    if (h.size < 2) return refuse('thick', 'a round is tighter than the wall', { faces: [i], most: moved[i].most });
  }
  const meets = new Map();
  const listAt = (r) => {
    const mine = at.get(r), all = new Map();
    for (const [i, uv] of mine) if (!gone.has(i)) all.set(i, uv);
    for (const i of mine.keys()) if (gone.has(i)) for (const h of heirs(i)) if (!all.has(h)) { const c = moved[h].plane ? null : closestPointOnSurface(solid.faces[h].srf, P[r]); all.set(h, c ? [c.u, c.v] : null); }
    return [...all].map(([i, uv]) => ({ i, face: moved[i], uv }));
  };
  // The edges as runs of nodes from corner to corner. A point part way along an
  // edge moves straight in, and near a corner that can land past where the inside's
  // own corner is: those points are left out, from each end up to the first that is not.
  const runs = edgeRuns(turn.uses), skip = new Set();
  const passed = () => {
    skip.clear();
    const x = (r) => meets.get(r).x;
    for (const run of runs) {
      if (run[0] === run[run.length - 1] && !run.corner) continue;
      for (const l of [run, run.slice().reverse()]) for (let k = 1; k + 1 < l.length; k++) {
        if (dot(sub(x(l[k]), x(l[0])), sub(P[l[k + 1]], P[l[k - 1]])) > 1e-9) break;
        skip.add(l[k]);
      }
    }
  };
  const solveAll = () => {
    meets.clear();
    const need = new Map();
    for (const r of at.keys()) {
      const list = listAt(r);
      if (list.every((l) => isOpen.has(l.i))) { meets.set(r, { x: P[r], seeds: new Map(list.map((l) => [l.i, l.uv])) }); continue; }
      // A border drawn to a point moves to where the moved surface draws it to, and a
      // face's own seam keeps its place along the face: the nearest point of a fitted
      // surface wanders along it where it bends most.
      const tip = list.find((l) => !l.face.plane && l.uv && (list.length === 1 || tipAt(out.faces[l.i].frame, l.uv)));
      if (tip) { meets.set(r, { x: surfacePoint(tip.face.O, tip.uv[0], tip.uv[1]), worst: 0, list, seeds: new Map(list.map((l) => [l.i, l.uv])) }); continue; }
      const s = solveOn(P[r], list);
      if (!s) return { fail: refuse('curve', 'a face has no direction at one of its corners', { points: [P[r]] }) };
      meets.set(r, { x: s.x, worst: s.worst, got: s.got, list, seeds: new Map(list.map((l, k) => [l.i, s.seeds[k]])) });
    }
    passed();
    for (const [r, m] of meets) if (m.got && !skip.has(r)) {
      m.got.forEach((g, k) => {
        if (!g.past) return;
        const i = m.list[k].i, d = need.get(i) || need.set(i, { u0: 0, u1: 0, v0: 0, v1: 0 }).get(i), shut = moved[i].shut, w = [moved[i].dom.hi[0] - moved[i].dom.lo[0], moved[i].dom.hi[1] - moved[i].dom.lo[1]];
        if (!shut.closedU) { if (g.past[0] < -1e-9 * w[0]) d.u0 = Math.max(d.u0, -g.past[0]); else if (g.past[0] > 1e-9 * w[0]) d.u1 = Math.max(d.u1, g.past[0]); }
        if (!shut.closedV) { if (g.past[1] < -1e-9 * w[1]) d.v0 = Math.max(d.v0, -g.past[1]); else if (g.past[1] > 1e-9 * w[1]) d.v1 = Math.max(d.v1, g.past[1]); }
      });
    }
    return { need: [...need].filter(([, d]) => d.u0 + d.u1 + d.v0 + d.v1 > 0) };
  };
  for (let round = 0; ; round++) {
    const s = solveAll();
    if (s.fail) return s.fail;
    if (!s.need.length) break;
    if (round === 6) return refuse('curve', 'a face cannot be carried on far enough to meet its neighbor', { faces: s.need.map(([i]) => i) });
    for (const [i, d] of s.need) {
      const g = moved[i].grown, w = domain(solid.faces[i].srf), most = [w.hi[0] - w.lo[0], w.hi[1] - w.lo[1]];
      for (const [k, ax] of [['u0', 0], ['u1', 0], ['v0', 1], ['v1', 1]]) if (d[k] > 0) { g[k] += d[k] * 1.25 + most[ax] * 1e-3; if (g[k] > most[ax] * 20) return refuse('thick', 'a face would have to reach far past the solid', { faces: [i] }); }
      const b = moved[i].build();
      if (!b.ok) return refuse('thick', 'a face cannot be carried on to meet its neighbor', { faces: [i] });
    }
  }
  // The insides of two faces meet no nearer than the faces do, and a fitted one is
  // off by its own fit: a blend stands that far from the wall it runs into.
  const loose = 3 * tolerance + out.gape;
  for (const [r, m] of meets) if (m.list && m.worst > MEETS + (m.list.some((l) => !l.face.plane) ? loose : 0) && !skip.has(r)) {
    const open1 = m.list.some((l) => isOpen.has(l.i)), tangent = open1 && m.list.length === 2;
    return refuse(tangent ? 'tangent' : 'corner', tangent ? 'an opened face runs smoothly into the one beside it' : `${m.list.length} faces meet at a corner with no one point inside`, { points: [P[r]], faces: m.list.map((l) => l.i) });
  }
  const X = (id) => meets.get(nodes.root(id)).x, stays = (l) => l.filter((c) => !skip.has(nodes.root(c.id)));

  // ---- The faces of the answer
  const faces = [];
  const onPlane = (n, loops) => {
    const [e1, e2] = planeFrame(n), flat = loops.map((l) => l.map((p) => [dot(p, e1), dot(p, e2)])), level = loops[0].reduce((s, p) => s + dot(p, n), 0) / loops[0].length;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const l of flat) for (const p of l) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
    const m = 0.05 * Math.max(x1 - x0, y1 - y0); x0 -= m; y0 -= m; x1 += m; y1 += m;
    const c = (x, y) => [...add(add(scale(e1, x), scale(e2, y)), scale(n, level)), 1];
    return { srf: { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[c(x0, y0), c(x0, y1)], [c(x1, y0), c(x1, y1)]] }, loops: flat.map((l) => l.map((p) => [(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)])) };
  };
  // `loops` in the new face's parameters, `ids` the node at each point of them.
  const put = (srf, loops, ids, s, role, of) => {
    const keep = loops.map((l) => l.map((p, i) => i).filter((i) => { const q = l[(i + 1) % l.length]; return Math.hypot(l[i][0] - q[0], l[i][1] - q[1]) > 1e-12; }));
    const l = loops.map((x, k) => keep[k].map((i) => x[i]));
    if (l[0].length < 3) return 'a face of the inside has no width left';
    if (l.some((x) => x.length < 3 || polylineSelfIntersects(x))) return 'the inside crosses itself';
    if (!(signedArea2D(l[0]) > 0)) return 'the inside is turned over';
    for (const h of l.slice(1)) if (!(signedArea2D(h) < 0) || pointInUVPolygon(l[0], h[0][0], h[0][1]) === 'outside') return 'a hole has outgrown its face';
    for (let a = 1; a < l.length; a++) for (let b = a + 1; b < l.length; b++) if (pointInUVPolygon(l[a], l[b][0][0], l[b][0][1]) === 'inside' || pointInUVPolygon(l[b], l[a][0][0], l[a][0][1]) === 'inside') return 'two holes have grown into one';
    faces.push({ srf, outer: l[0], holes: l.slice(1), sense: s, role, of, loops: l.map((x, k) => x.map((uv, j) => ({ uv, id: ids[k][keep[k][j]] }))) });
    return null;
  };
  // A point of the inside is a node of its own; one that did not move is the same node.
  const inner = new Map();
  const N = (c) => { const r = nodes.root(c.id), x = X(r); if (x === P[r]) return r; if (!inner.has(r)) inner.set(r, nodes.at(x)); return inner.get(r); };
  const thick = (why, i) => refuse('thick', why, { faces: [i] });
  for (const f of out.faces) {
    const i = f.index, m = moved[i];
    if (!isOpen.has(i)) faces.push({ srf: f.srf, outer: f.trimmed ? f.loops[0].map((c) => c.uv) : null, holes: f.loops.slice(1).map((l) => l.map((c) => c.uv)), sense: sense[i], role: 'outer', of: i, loops: f.loops });
    if (isOpen.has(i)) {
      // The strip between the outline and the inside's, where the neighbor is kept.
      for (const [li, l] of f.loops.entries()) {
        const n = l.length, kept = l.map((_, k) => !isOpen.has(across(f, li, k)));
        const uvOf = (c) => c.uv, inUV = (c) => meets.get(nodes.root(c.id)).seeds.get(i);
        const make = (a, b) => {   // two node lists: the outline, and the inside's against it
          if (m.plane) return onPlane(m.plane.n, [a.map((c) => P[nodes.root(c.id)]), stays(b).map((c) => X(c.id))]);
          return { srf: m.O, loops: [a.map(uvOf), stays(b).map(inUV)] };
        };
        if (kept.every(Boolean)) {
          const g = make(l, l), back = g.loops[1].slice().reverse(), ids = [l.map((c) => c.id), stays(l).map(N).reverse()];
          const why = li === 0 ? put(g.srf, [g.loops[0], back], ids, sense[i], 'rim', i) : put(g.srf, [back, g.loops[0]], ids.reverse(), sense[i], 'rim', i);
          if (why) return thick(why, i);
          continue;
        }
        if (!kept.some(Boolean)) continue;
        const from = kept.findIndex((k, j) => k && !kept[(j - 1 + n) % n]);
        for (let j = 0; j < n;) {
          const s = (from + j) % n;
          if (!kept[s]) { j++; continue; }
          let e = 0; while (e < n && kept[(s + e) % n]) e++;
          const run = Array.from({ length: e + 1 }, (_, k) => l[(s + k) % n]), g = make(run, run);
          const why = put(g.srf, [[...g.loops[0], ...g.loops[1].slice().reverse()]], [[...run.map((c) => c.id), ...stays(run).map(N).reverse()]], sense[i], 'rim', i);
          if (why) return thick(why, i);
          j += e;
        }
      }
      continue;
    }
    if (gone.has(i)) continue;
    // An edge that runs the other way inside has been passed by its neighbors.
    const loops = f.loops.map(stays);
    for (const l of loops) for (let k = 0; k < l.length; k++) {
      const a = nodes.root(l[k].id), b = nodes.root(l[(k + 1) % l.length].id);
      if (a !== b && dot(sub(P[b], P[a]), sub(X(b), X(a))) < -1e-9) return refuse('thick', 'the wall is thicker than the solid can hold', { points: [P[a]], faces: [i] });
    }
    let g;
    if (m.plane) g = onPlane(m.plane.n, loops.map((l) => l.map((c) => X(c.id))));
    else g = { srf: m.O, loops: loops.map((l) => l.map((c) => (tipAt(f.frame, c.uv) ? c.uv : onLine(f.frame, c.uv, nearestFoot(m.O, m.dom, X(c.id), c.uv).uv)))) };
    const why = put(g.srf, g.loops, loops.map((l) => l.map(N)), -sense[i], 'inner', i);
    if (why) return thick(why, i);
  }

  const near = opts.check === false ? null : tooNear(solid, faces, nodes, out, isOpen, wall);
  if (near) return refuse('thick', 'the wall would run into another wall', { points: [near.point], faces: [near.of, near.face].filter((x) => x != null) });
  // Every edge of the inside is the same nodes in both faces beside it, unless a
  // round gave way: its two sides were sampled apart, and are matched by place.
  let sewn = gone.size ? null : closeInFrame(faces, outlineFrom(nodes, faces.map((f) => ({ srf: f.srf, loops: f.loops, whole: f.outer === null }))));
  if (!sewn || !sewn.ok) sewn = closeInFrame(faces, null, opts.weld);
  if (!sewn.ok) return refuse('sew', sewn.reason, { edges: sewn.edges || [] });
  return { ok: true, faces: sewn.fragments.map((f, k) => ({ srf: f.srf, outer: f.outer, holes: f.holes, whole: faces[k].outer === null, sense: f.sense, role: faces[k].role, of: faces[k].of })), solid: sewn.solid, stats: sewn.stats, verdict: sewn.verdict, loopOwner: sewn.loopOwner, volume: sewn.volume, maxWeld: Math.max(nodes.applied, sewn.maxWeld) };
}

// The first place where the inside stands nearer than the wall to an outside face,
// or null. Faces that stay open bound no wall.
function tooNear(solid, faces, nodes, out, isOpen, wall) {
  const least = wall * (1 - HELD) - 1e-5;
  const outer = solid.faces.map((f, i) => {
    if (isOpen.has(i)) return null;
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of f.srf.ctrlNet.flat()) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    const loops = out.faces[i].loops.map((l) => l.map((c) => c.uv));
    return { i, srf: f.srf, lo, hi, plane: surfacePlane(f.srf, 1e-7), loops, whole: !f.trimLoop };
  }).filter(Boolean);
  const holds = (g, u, v) => g.whole || (pointInUVPolygon(g.loops[0], u, v) === 'inside' && !g.loops.slice(1).some((h) => pointInUVPolygon(h, u, v) === 'inside'));
  for (const f of faces) {
    if (f.role !== 'inner') continue;
    const pts = [], deep = representativeInteriorPoint(f.outer, f.holes);
    if (deep) pts.push(deep);
    let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
    for (const p of f.outer) { u0 = Math.min(u0, p[0]); u1 = Math.max(u1, p[0]); v0 = Math.min(v0, p[1]); v1 = Math.max(v1, p[1]); }
    for (let a = 0; a < 7; a++) for (let b = 0; b < 7; b++) { const u = u0 + (u1 - u0) * (a + 0.5) / 7, v = v0 + (v1 - v0) * (b + 0.5) / 7; if (pointInUVPolygon(f.outer, u, v) === 'inside' && !f.holes.some((h) => pointInUVPolygon(h, u, v) === 'inside')) pts.push([u, v]); }
    for (const l of [f.outer, ...f.holes]) { const step = Math.max(1, Math.floor(l.length / 24)); for (let k = 0; k < l.length; k += step) pts.push(l[k]); }
    for (const uv of pts) {
      const p = surfacePoint(f.srf, uv[0], uv[1]);
      for (const g of outer) {
        if (g.i === f.of || [0, 1, 2].some((k) => p[k] < g.lo[k] - least || p[k] > g.hi[k] + least)) continue;
        if (g.plane && Math.abs(dot(sub(p, g.plane.point), g.plane.normal)) >= least) continue;
        const c = closestPointOnSurface(g.srf, p);
        if (c.distance < least && holds(g, c.u, c.v)) return { point: p, of: f.of, face: g.i };
      }
    }
  }
  return null;
}
