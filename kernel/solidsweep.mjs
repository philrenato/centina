// Where two solids meet: every face of one against every face of the other, as
// the curves a boolean cuts along. This owns everything between one surface
// pair and one face pair:
//
//   - Faces, not surfaces. A trimmed face occupies part of its surface, so a
//     curve is cut back to the stretches both faces hold, each ending exactly on
//     the trim boundary it leaves by.
//   - Flush faces. Two flat faces in one plane, or two round walls of one radius
//     on one axis, share area and no curve, so the outline of each is drawn on
//     the other instead. Those outlines are the cuts, and which way the two faces
//     look decides what is kept. A round wall is worked on unrolled, where its
//     rims are straight and the two faces' chords agree. Any other two curved
//     faces of one surface (sphere, cone, torus, a copy however parametrized)
//     are worked in space, on the surface itself.
//   - What was not found. Every stretch that could not be followed, every place
//     the solids only touch, and whether the search proved itself complete
//     (ssicells.mjs) travel with the result, with points a caller can show.

import { intersectSurfacesComplete, domainOf, wrapInto, correctorStep, pairPoint } from './ssi.mjs';
import { surfacePoint, surfacePointAndPartials, surfaceClosure, closestPointOnSurface } from './surface.mjs';
import { pointInUVPolygon, trivialTrimLoop, uvLoopClassifier } from './trim.mjs';
import { prepareSolids } from './solidcut.mjs';
import { DOCUMENT_TOLERANCE } from './modelframe.mjs';
import { representativeInteriorPoint } from './facesplit.mjs';
import { classifyPointInSolid } from './classify.mjs';
import { surfacePlane, surfaceCylinder } from './faceflux.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const SWEEP_WELD = 1e-4;       // the sew's own weld distance
export const SWEEP_FLUSH = 2.5e-5;    // two planes this close, under one node's reach, are one plane (`opts.plane`)
const OUTLINE_LEAST = 0.1;     // a run beside an outline for less than this only crosses or grazes it
const CORNER_REACH = 0.02;     // how far from an outline's corner a run may be seen to leave it
const REFUSALS_SHOWN = 6;      // places a refusal points at
const SWEEP_DEDUPE = 0.02;     // two runs this close along their whole length are one curve
const SWEEP_DEDUPE_SHARE = 4e-4; // and never further apart than this share of the smaller solid, so a small part keeps its curves
const SKIN_PAST = 1e-7;        // how far past a curved face's border still counts as on it, when the border itself is sought
const SKIN_CELLS = 8;          // cells each way in which two curved surfaces are looked at for a patch they share

export function faceBox(srf) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const row of srf.ctrlNet) for (const p of row) for (let k = 0; k < 3; k++) {
    if (p[k] < lo[k]) lo[k] = p[k];
    if (p[k] > hi[k]) hi[k] = p[k];
  }
  return { lo, hi };
}

// A lower bound on the distance between two surfaces: each lies inside the box
// of its own control points.
export function boxGap(a, b) {
  return Math.hypot(...[0, 1, 2].map((k) => Math.max(0, a.lo[k] - b.hi[k], b.lo[k] - a.hi[k])));
}

// How far apart the middles of two boxes are.
const boxApart = (a, b) => Math.hypot(...[0, 1, 2].map((k) => (a.lo[k] + a.hi[k] - b.lo[k] - b.hi[k]) / 2));

// Does this face occupy this (u,v)? A point on the boundary counts: the curve of
// two solids meeting along a shared edge runs exactly along it.
export function faceContainsUV(face, u, v) {
  if (!face.trimLoop) return true;
  if (pointInUVPolygon(face.trimLoop, u, v) === 'outside') return false;
  for (const hole of face.trimHoles || []) if (pointInUVPolygon(hole, u, v) === 'inside') return false;
  return true;
}

// The same answer for a face asked many times over while its loops stay put.
export function faceHolder(face) {
  if (!face.trimLoop) return () => true;
  const outer = uvLoopClassifier(face.trimLoop), holes = (face.trimHoles || []).map((h) => uvLoopClassifier(h));
  return (u, v) => outer(u, v) !== 'outside' && !holes.some((h) => h(u, v) === 'inside');
}

function wrapOf(srf1, srf2) {
  const d1 = domainOf(srf1), d2 = domainOf(srf2);
  const { closedU: c1u, closedV: c1v } = surfaceClosure(srf1), { closedU: c2u, closedV: c2v } = surfaceClosure(srf2);
  return (p) => {
    if (c1u) p[0] = wrapInto(p[0], d1.uMin, d1.uMax);
    if (c1v) p[1] = wrapInto(p[1], d1.vMin, d1.vMax);
    if (c2u) p[2] = wrapInto(p[2], d2.uMin, d2.uMax);
    if (c2v) p[3] = wrapInto(p[3], d2.vMin, d2.vMax);
  };
}

// A sample between two marched ones, corrected back onto the curve. Blending the
// two parameter pairs alone breaks their agreement, so the blend is the guess
// and the chord is the plane the corrector holds. A blend goes the short way
// round a closed direction; beside a pole, where no blend means anything, the
// chord's own point projected onto each surface is the guess. Null when neither
// lands between the two.
function sampleBetween(a, b, t, ctx) {
  const chord = sub(b.point, a.point), l = length(chord);
  if (!(l > 1e-12)) return null;
  const at = [0, 1, 2].map((k) => a.point[k] + chord[k] * t), along = scale(chord, 1 / l);
  const settle = (u1, v1, u2, v2) => {
    const c = correctorStep(ctx.srf1, ctx.srf2, u1, v1, u2, v2, at, along, null, ctx.wrap);
    if (!c || !(c.residual < 1e-4)) return null;
    const point = pairPoint(ctx.srf1, c.u1, c.v1, ctx.srf2, c.u2, c.v2);
    return length(sub(point, at)) <= Math.max(l * 0.75, 1e-6) ? { u1: c.u1, v1: c.v1, u2: c.u2, v2: c.v2, point } : null;
  };
  const L = (x, y, span) => { let d = y - x; if (span && Math.abs(d) > span / 2) d -= Math.sign(d) * span; return x + d * t; };
  const s = ctx.spans;
  const q = [L(a.u1, b.u1, s[0]), L(a.v1, b.v1, s[1]), L(a.u2, b.u2, s[2]), L(a.v2, b.v2, s[3])];
  ctx.wrap(q);
  const r = settle(...q);
  if (r) return r;
  const x = closestPointOnSurface(ctx.srf1, at), y = closestPointOnSurface(ctx.srf2, at);
  return settle(x.u, x.v, y.u, y.v);
}

// What sampleBetween needs to know about a pair.
function pairContext(srf1, srf2) {
  const spans = [srf1, srf2].flatMap((s) => { const d = domainOf(s), c = surfaceClosure(s); return [c.closedU ? d.uMax - d.uMin : 0, c.closedV ? d.vMax - d.vMin : 0]; });
  return { srf1, srf2, spans, wrap: wrapOf(srf1, srf2) };
}

// Where a straight (u,v) step crosses a face's trim loops, as fractions of it.
function loopCrossings(face, p, q, out) {
  if (!face.trimLoop) return;
  const dx = q[0] - p[0], dy = q[1] - p[1];
  const x0 = Math.min(p[0], q[0]), x1 = Math.max(p[0], q[0]), y0 = Math.min(p[1], q[1]), y1 = Math.max(p[1], q[1]);
  for (const loop of [face.trimLoop, ...(face.trimHoles || [])]) {
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      if ((a[0] < x0 && b[0] < x0) || (a[0] > x1 && b[0] > x1) || (a[1] < y0 && b[1] < y0) || (a[1] > y1 && b[1] > y1)) continue;
      const ex = b[0] - a[0], ey = b[1] - a[1], den = dx * ey - dy * ex;
      if (den === 0) continue;
      const t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / den, s = ((a[0] - p[0]) * dy - (a[1] - p[1]) * dx) / den;
      if (s >= -1e-12 && s <= 1 + 1e-12 && t > 1e-12 && t < 1 - 1e-12) out.push(t);
    }
  }
}

/**
 * One marched component cut to the stretches both faces hold. Every stretch ends
 * on the boundary crossing itself, found by bisecting along the curve, so the
 * run reaches the trim loop it is meant to cut along. A stretch that enters and
 * leaves between two samples is found from the loops' own crossings.
 * Returns [{ samples, closed }].
 */
export function clipToFaces(component, faceA, faceB) {
  const S = component.samples;
  const inA = faceHolder(faceA), inB = faceHolder(faceB);
  const holds = (s) => inA(s.u1, s.v1) && inB(s.u2, s.v2);
  const inside = S.map(holds);
  if (!faceA.trimLoop && !faceB.trimLoop) return S.length >= 2 ? [{ samples: S, closed: !!component.closed }] : [];
  const ctx = pairContext(faceA.srf, faceB.srf);
  const d1 = domainOf(faceA.srf), d2 = domainOf(faceB.srf);
  const wraps = (a, b) => Math.abs(a.u1 - b.u1) > (d1.uMax - d1.uMin) / 2 || Math.abs(a.v1 - b.v1) > (d1.vMax - d1.vMin) / 2
    || Math.abs(a.u2 - b.u2) > (d2.uMax - d2.uMin) / 2 || Math.abs(a.v2 - b.v2) > (d2.vMax - d2.vMin) / 2;
  // The last held sample between a held one and one that is not.
  const edge = (a, b, ta, tb) => {
    let lo = ta, hi = tb, best = null;
    for (let k = 0; k < 40; k++) {
      const m = (lo + hi) / 2, s = sampleBetween(a, b, m, ctx);
      if (s && holds(s)) { lo = m; best = s; } else hi = m;
    }
    return best;
  };
  const runs = [];
  let open = inside[0] ? [S[0]] : null;
  for (let i = 0; i + 1 < S.length; i++) {
    const a = S[i], b = S[i + 1];
    const ts = [];
    if (!wraps(a, b)) { loopCrossings(faceA, [a.u1, a.v1], [b.u1, b.v1], ts); loopCrossings(faceB, [a.u2, a.v2], [b.u2, b.v2], ts); }
    if (!ts.length && inside[i] === inside[i + 1]) { if (inside[i + 1]) open.push(b); continue; }
    ts.sort((x, y) => x - y);
    const marks = [0, ...ts, 1];
    // Held or not at the middle of every gap between crossings.
    const probes = [{ t: 0, s: a, held: inside[i] }];
    for (let k = 0; k + 1 < marks.length; k++) {
      if (marks[k + 1] - marks[k] < 1e-9) continue;
      const t = (marks[k] + marks[k + 1]) / 2, s = sampleBetween(a, b, t, ctx);
      if (s) probes.push({ t, s, held: holds(s) });
    }
    probes.push({ t: 1, s: b, held: inside[i + 1] });
    for (let k = 1; k < probes.length; k++) {
      const p = probes[k - 1], q = probes[k];
      if (p.held && !q.held) {
        const e = edge(a, b, p.t, q.t);
        if (e) open.push(e);
        runs.push(open); open = null;
      } else if (!p.held && q.held) {
        open = [];
        const e = edge(a, b, q.t, p.t);
        if (e) open.push(e);
      }
      if (q.held && (q.t === 1 || q.t > 0 && !(p.held && probes[k + 1]?.held))) open.push(q.s);
    }
  }
  if (open) runs.push(open);
  const all = inside.every(Boolean) && runs.length === 1;
  if (all) return [{ samples: S, closed: !!component.closed }];
  if (component.closed && runs.length >= 2 && inside[0] && inside[S.length - 1]) {
    const first = runs.shift(), last = runs.pop();
    runs.push([...last, ...first.slice(1)]);
  }
  return runs.filter((r) => r.length >= 2 && reach(r) > SWEEP_WELD * 2).map((samples) => ({ samples, closed: false }));
}

// How far a run gets from where it starts: one that stays within a node's reach
// is a point.
function reach(r) {
  let d = 0;
  for (const s of r) d = Math.max(d, length(sub(s.point, r[0].point)));
  return d;
}

function pointToChain(p, chain) {
  let best = Infinity;
  for (let i = 0; i + 1 < chain.length; i++) {
    const a = chain[i], e = sub(chain[i + 1], a), l = dot(e, e);
    const t = l < 1e-18 ? 0 : Math.max(0, Math.min(1, dot(sub(p, a), e) / l));
    best = Math.min(best, length(sub(p, add(a, scale(e, t)))));
  }
  return best;
}
// Both directions: a short run lying along part of a long one is another curve.
function sameRun(a, b, tol) {
  for (const p of [a[0], a[a.length - 1], a[a.length >> 1]]) if (pointToChain(p, b) > tol) return false;
  for (const p of a) if (pointToChain(p, b) > tol) return false;
  for (const p of b) if (pointToChain(p, a) > tol) return false;
  return true;
}

// ---- Faces that lie on each other

const IN_SPACE = { to: (p) => p }; // the frame of two faces taken where they stand

function frameOf(plane) {
  const n = plane.normal;
  const e1 = (() => { const c = cross(n, Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]); return scale(c, 1 / length(c)); })();
  const e2 = cross(n, e1), o = plane.point;
  return { to: (p) => { const d = sub(p, o); return [dot(d, e1), dot(d, e2)]; }, between: (P, Q, t) => add(P, scale(sub(Q, P), t)), period: 0 };
}

// A round wall rolled out flat: length round it, then height along it.
function unrolledOf({ point, dir, radius }) {
  const e1 = (() => { const c = cross(dir, Math.abs(dir[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]); return scale(c, 1 / length(c)); })();
  const e2 = cross(dir, e1), period = 2 * Math.PI * radius;
  const to = (p) => { const d = sub(p, point); return [radius * Math.atan2(dot(d, e2), dot(d, e1)), dot(d, dir)]; };
  const between = (P, Q, t) => {
    const a = to(P), b = to(Q), w = (a[0] + (b[0] - a[0] - period * Math.round((b[0] - a[0]) / period)) * t) / radius, h = a[1] + (b[1] - a[1]) * t;
    return [0, 1, 2].map((k) => point[k] + radius * (Math.cos(w) * e1[k] + Math.sin(w) * e2[k]) + h * dir[k]);
  };
  return { to, between, period };
}

// One cylinder, to within a node's reach along both walls.
function sameCylinder(a, b, boxA, boxB, plane) {
  if (1 - Math.abs(dot(a.dir, b.dir)) > 1e-9 || Math.abs(a.radius - b.radius) > plane) return false;
  const off = (c, p) => length(cross(sub(p, c.point), c.dir));
  const ends = (c, box) => [box.lo, box.hi].map((x) => add(c.point, scale(c.dir, dot(sub(x, c.point), c.dir))));
  return [...ends(b, boxB).map((p) => off(a, p)), ...ends(a, boxA).map((p) => off(b, p))].every((d) => d <= plane);
}

function regionIn(face, frame) {
  const loops3 = face.outline.map((l) => l.map((x) => x.p));
  const T = frame.period, turns = T ? [-2, -1, 0, 1, 2].map((k) => k * T) : [0];
  const loops2 = loops3.map((l) => {
    const q = l.map(frame.to);
    if (T) for (let i = 1; i < q.length; i++) q[i][0] -= T * Math.round((q[i][0] - q[i - 1][0]) / T);
    return q;
  });
  // A seam is passed twice and bounds nothing.
  const name = (p) => p.map((x) => Math.round(x * 1e7)).join();
  const uses = new Map();
  if (T) loops3.forEach((l) => l.forEach((p, i) => { const k = [name(p), name(l[(i + 1) % l.length])].sort().join('|'); uses.set(k, (uses.get(k) || 0) + 1); }));
  const seam = (li, i) => { if (!T) return false; const l = loops3[li]; return uses.get([name(l[i]), name(l[(i + 1) % l.length])].sort().join('|')) > 1; };
  const edges = [], seams = [];
  loops2.forEach((l, li) => l.forEach((a, i) => {
    const b = l[(i + 1) % l.length];
    for (const t of turns) {
      const x = [a[0] + t, a[1]], y = [b[0] + t, b[1]];
      (seam(li, i) ? seams : edges).push({ a: x, b: y, li, i, lo: [Math.min(x[0], y[0]), Math.min(x[1], y[1])], hi: [Math.max(x[0], y[0]), Math.max(x[1], y[1])] });
    }
  }));
  const nearestOf = (list) => (p, within = Infinity) => {
    let best = within;
    for (const e of list) {
      if (p[0] < e.lo[0] - best || p[0] > e.hi[0] + best || p[1] < e.lo[1] - best || p[1] > e.hi[1] + best) continue;
      const dx = e.b[0] - e.a[0], dy = e.b[1] - e.a[1], l = dx * dx + dy * dy;
      const t = l > 0 ? Math.max(0, Math.min(1, ((p[0] - e.a[0]) * dx + (p[1] - e.a[1]) * dy) / l)) : 0;
      best = Math.min(best, Math.hypot(p[0] - e.a[0] - dx * t, p[1] - e.a[1] - dy * t));
    }
    return best;
  };
  const distance = nearestOf(edges), toSeam = nearestOf(seams);
  const inLoop = loops2.map((l) => {
    const test = uvLoopClassifier(l);
    let lo = Infinity, hi = -Infinity;
    for (const q of l) { lo = Math.min(lo, q[0]); hi = Math.max(hi, q[0]); }
    return (p, want) => turns.some((t) => p[0] + t >= lo - 1e-6 && p[0] + t <= hi + 1e-6 && want(test(p[0] + t, p[1])));
  });
  const holds = (p) => {
    if (!inLoop[0](p, (x) => x !== 'outside') && !(seams.length && toSeam(p, 1e-6) < 1e-6)) return false;
    for (let i = 1; i < inLoop.length; i++) if (inLoop[i](p, (x) => x === 'inside')) return false;
    return true;
  };
  // On the outline itself: a round one bows off its chords by more than points on it are out.
  const bend = (l, i) => {
    const n = l.length, a = l[(i + n - 1) % n], b = l[i % n], c = l[(i + 1) % n], x = [b[0] - a[0], b[1] - a[1]], y = [c[0] - b[0], c[1] - b[1]];
    const turn = Math.abs(Math.atan2(x[0] * y[1] - x[1] * y[0], x[0] * y[0] + x[1] * y[1]));
    return turn < 0.3 ? 2 * turn / (Math.hypot(...x) + Math.hypot(...y)) : 0; // a sharper turn is a corner
  };
  const bow = (e) => ((e.b[0] - e.a[0]) ** 2 + (e.b[1] - e.a[1]) ** 2) / 8 * Math.max(bend(loops2[e.li], e.i), bend(loops2[e.li], e.i + 1));
  const along = (p, tol) => {
    for (const e of edges) {
      const reach = tol + (e.bow ??= bow(e));
      if (p[0] < e.lo[0] - reach || p[0] > e.hi[0] + reach || p[1] < e.lo[1] - reach || p[1] > e.hi[1] + reach) continue;
      const dx = e.b[0] - e.a[0], dy = e.b[1] - e.a[1], q = dx * dx + dy * dy;
      const t = q > 0 ? Math.max(0, Math.min(1, ((p[0] - e.a[0]) * dx + (p[1] - e.a[1]) * dy) / q)) : 0;
      if (Math.hypot(p[0] - e.a[0] - dx * t, p[1] - e.a[1] - dy * t) <= reach) return true;
    }
    return false;
  };
  return { loops3, loops2, edges, distance, along, holds, seam, between: frame.between };
}

// A point both surfaces cover, when they are one surface over some area: a cell
// of `a` whose corners and middle all lie on `b`. A line of tangency fills no
// cell, and a shared patch is found whatever either parametrization. A patch
// narrower than a cell of both surfaces is not seen.
function sharedPatch(a, b, boxB, near) {
  const d = domainOf(a), steps = 2 * SKIN_CELLS, known = new Map();
  const at = (i, j) => surfacePoint(a, d.uMin + (d.uMax - d.uMin) * i / steps, d.vMin + (d.vMax - d.vMin) * j / steps);
  const on = (p) => p.every((x, k) => x >= boxB.lo[k] - near && x <= boxB.hi[k] + near) && closestPointOnSurface(b, p).distance <= near;
  const corner = (i, j) => { const k = i * (steps + 1) + j; if (!known.has(k)) known.set(k, on(at(i, j))); return known.get(k); };
  for (let i = 1; i < steps; i += 2) for (let j = 1; j < steps; j += 2) {
    const mid = at(i, j);
    if (on(mid) && corner(i - 1, j - 1) && corner(i + 1, j - 1) && corner(i + 1, j + 1) && corner(i - 1, j + 1)) return mid;
  }
  return null;
}

// What regionIn is for a flat or unrolled face, for a face taken where it
// stands: membership by the nearest point of its surface, its outline as the
// chords in space, each allowed its bow.
function skinRegion(face, near) {
  const loops3 = face.outline.map((l) => l.map((x) => x.p));
  const name = (p) => p.map((x) => Math.round(x * 1e7)).join(), edgeName = (li, i) => [name(loops3[li][i]), name(loops3[li][(i + 1) % loops3[li].length])].sort().join('|');
  const uses = new Map();
  loops3.forEach((l, li) => l.forEach((_, i) => { const k = edgeName(li, i); uses.set(k, (uses.get(k) || 0) + 1); }));
  const seam = (li, i) => uses.get(edgeName(li, i)) > 1; // passed twice, it bounds nothing
  const bend = (l, i) => {
    const n = l.length, a = l[(i + n - 1) % n], b = l[i % n], c = l[(i + 1) % n], x = sub(b, a), y = sub(c, b);
    const turn = Math.atan2(length(cross(x, y)), dot(x, y));
    return turn < 0.3 ? 2 * turn / (length(x) + length(y)) : 0;
  };
  const edges = [];
  loops3.forEach((l, li) => l.forEach((a, i) => {
    const b = l[(i + 1) % l.length], d = sub(b, a), q = dot(d, d);
    if (!(q > 0) || seam(li, i)) return;
    const bow = q / 8 * Math.max(bend(l, i), bend(l, i + 1));
    edges.push({ a, d, q, bow, lo: a.map((x, k) => Math.min(x, b[k])), hi: a.map((x, k) => Math.max(x, b[k])) });
  }));
  const distance = (p, within = Infinity) => {
    let best = within;
    for (const e of edges) {
      const reach = best + e.bow;
      if (p.some((x, k) => x < e.lo[k] - reach || x > e.hi[k] + reach)) continue;
      const t = Math.max(0, Math.min(1, dot(sub(p, e.a), e.d) / e.q));
      best = Math.min(best, Math.max(0, length(sub(p, add(e.a, scale(e.d, t)))) - e.bow));
    }
    return best;
  };
  const nearest = (p) => { const c = closestPointOnSurface(face.srf, p); return c.distance <= Math.max(near, SWEEP_WELD) && faceContainsUV(face, c.u, c.v) ? c : null; };
  const holds = (p) => !!nearest(p);
  // holds, and not merely near a border: past the surface's own end the nearest
  // point stays on it, and the offset then lies along the surface.
  const covers = (p) => {
    const c = nearest(p);
    if (!c) return false;
    const e = surfacePointAndPartials(face.srf, c.u, c.v), n = cross(e.su, e.sv), l = length(n), d = sub(p, e.point);
    return !(l > 0) || length(cross(d, n)) / l <= SKIN_PAST;
  };
  return { loops3, srf: face.srf, seam, distance, along: (p, tol) => distance(p, tol * 2) <= tol, holds, covers };
}

// outlineOn for two faces of one curved surface: the outline of `from` is walked
// on its own surface and cut where it enters or leaves `onto`.
function outlineOnSkin(from, onto) {
  const chains = [];
  from.loops3.forEach((loop, li) => {
    const pieces = [];
    loop.forEach((P, i) => {
      const Q = loop[(i + 1) % loop.length];
      if (!(length(sub(Q, P)) > 1e-9)) return;
      const at = (t) => {
        if (t <= 0 || t >= 1) return t <= 0 ? P : Q;
        const c = closestPointOnSurface(from.srf, add(P, scale(sub(Q, P), t)));
        return surfacePoint(from.srf, c.u, c.v);
      };
      if (from.seam(li, i)) { pieces.push({ keep: false, a: P, b: Q }); return; }
      const ts = [0];
      let was = onto.holds(P);
      for (let k = 1; k <= 4; k++) {
        const is = onto.holds(at(k / 4));
        if (is !== was) {
          let lo = (k - 1) / 4, hi = k / 4;
          // Where the outline crosses a border is found to the border itself, not
          // to where holds gives up, or the two outlines cross at two places.
          const test = onto.covers(at(lo)) === was && onto.covers(at(hi)) === is ? onto.covers : onto.holds;
          for (let n = 0; n < 30; n++) { const m = (lo + hi) / 2; if (test(at(m)) === was) lo = m; else hi = m; }
          ts.push((lo + hi) / 2);
          was = is;
        }
      }
      ts.push(1);
      for (let k = 0; k + 1 < ts.length; k++) {
        if ((ts[k + 1] - ts[k]) * length(sub(Q, P)) < 1e-9) continue;
        const three = [(ts[k] + ts[k + 1]) / 2, ts[k], ts[k + 1]].map(at);
        pieces.push({ keep: onto.holds(three[0]) && three.some((x) => !onto.along(x, SWEEP_WELD * 2)), a: three[1], b: three[2] });
      }
    });
    chainsOf(pieces, chains);
  });
  return longEnough(chains);
}

// The kept pieces of one loop, in order round it, joined into chains.
function chainsOf(pieces, chains) {
  if (!pieces.length) return;
  if (pieces.every((x) => x.keep)) { chains.push({ points: [...pieces.map((x) => x.a), pieces[0].a], closed: true }); return; }
  const start = pieces.findIndex((x, i) => x.keep && !pieces[(i - 1 + pieces.length) % pieces.length].keep);
  if (start < 0) return;
  let cur = null;
  for (let k = 0; k < pieces.length; k++) {
    const x = pieces[(start + k) % pieces.length];
    if (!x.keep) { cur = null; continue; }
    if (!cur) { cur = { points: [x.a], closed: false }; chains.push(cur); }
    cur.points.push(x.b);
  }
}
const longEnough = (chains) => chains.filter((c) => { let s = 0; for (let i = 1; i < c.points.length; i++) s += length(sub(c.points[i], c.points[i - 1])); return s > SWEEP_WELD; });

// The parts of `from`'s outline that lie strictly inside `onto`, as chains of
// 3D points. A part running along `onto`'s own boundary cuts nothing; one that only
// touches it has an end clear of it, and is kept, or a tangent circle would stay open.
function outlineOn(from, onto) {
  const chains = [];
  from.loops2.forEach((loop, li) => {
    const pts3 = from.loops3[li], n = loop.length;
    const pieces = []; // in order round the loop: { keep, a, b } as 3D points
    for (let i = 0; i < n; i++) {
      const p = loop[i], q = loop[(i + 1) % n], P = pts3[i], Q = pts3[(i + 1) % n];
      const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy);
      if (!(l > 0)) continue;
      const lo = [Math.min(p[0], q[0]) - SWEEP_WELD, Math.min(p[1], q[1]) - SWEEP_WELD], hi = [Math.max(p[0], q[0]) + SWEEP_WELD, Math.max(p[1], q[1]) + SWEEP_WELD];
      const ts = [0, 1];
      for (const e of onto.edges) {
        if (e.hi[0] < lo[0] || e.lo[0] > hi[0] || e.hi[1] < lo[1] || e.lo[1] > hi[1]) continue;
        const ex = e.b[0] - e.a[0], ey = e.b[1] - e.a[1], den = dx * ey - dy * ex;
        const t = ((e.a[0] - p[0]) * ey - (e.a[1] - p[1]) * ex) / den, s = ((e.a[0] - p[0]) * dy - (e.a[1] - p[1]) * dx) / den;
        if (Number.isFinite(t) && t > 0 && t < 1 && s >= 0 && s <= 1) ts.push(t);
        // A corner of `onto` on this edge divides it as a crossing does.
        const c = ((e.a[0] - p[0]) * dx + (e.a[1] - p[1]) * dy) / (l * l);
        if (c > 0 && c < 1 && Math.abs((e.a[0] - p[0]) * dy - (e.a[1] - p[1]) * dx) / l <= SWEEP_WELD) ts.push(c);
      }
      ts.sort((x, y) => x - y);
      const at = (t) => (t <= 0 ? P : t >= 1 ? Q : from.between(P, Q, t));
      for (let k = 0; k + 1 < ts.length; k++) {
        if ((ts[k + 1] - ts[k]) * l < 1e-9) continue;
        const m = (ts[k] + ts[k + 1]) / 2, mid = [p[0] + dx * m, p[1] + dy * m];
        pieces.push({ keep: !from.seam(li, i) && onto.holds(mid) && [m, ts[k], ts[k + 1]].some((x) => onto.distance([p[0] + dx * x, p[1] + dy * x], SWEEP_WELD * 2) > SWEEP_WELD), a: at(ts[k]), b: at(ts[k + 1]) });
      }
    }
    chainsOf(pieces, chains);
  });
  return longEnough(chains);
}

/**
 * Which way out of the solid a face looks: +1 along its own Su x Sv, -1 against
 * it, null when the solid's triangles cannot say.
 */
// What is learned about a solid (its boxes, which way each face looks) is kept
// beside it, for as long as its faces and triangles are the same arrays: a solid
// given new ones is asked again, and the caller's object is never written to.
const learned = new WeakMap();
export function solidMemo(solid) {
  let m = learned.get(solid);
  if (!m || m.faces !== solid.faces || m.triangles !== solid.triangles) learned.set(solid, m = { faces: solid.faces, triangles: solid.triangles, outward: new Map(), box: null, boxes: null, holds: [] });
  return m;
}

export function outwardSense(solid, index) {
  const memo = solidMemo(solid), cache = memo.outward;
  if (cache.has(index)) return cache.get(index);
  const face = solid.faces[index];
  let answer = null;
  const uv = representativeInteriorPoint(face.trimLoop ?? trivialTrimLoop(face.srf), face.trimHoles ?? []);
  if (uv) {
    const e = surfacePointAndPartials(face.srf, uv[0], uv[1]), c = cross(e.su, e.sv), l = length(c);
    const box = memo.box ?? (memo.box = solid.faces.map((f) => faceBox(f.srf)).reduce((a, b) => ({ lo: a.lo.map((x, k) => Math.min(x, b.lo[k])), hi: a.hi.map((x, k) => Math.max(x, b.hi[k])) })));
    const size = length(sub(box.hi, box.lo));
    if (l > 0) {
      const n = scale(c, 1 / l);
      // The last steps are for a skin thinner than the rest of them.
      for (const h of [2e-3, 6e-3, 2e-2, 5e-4, 1e-4, 1e-5, 1e-6]) {
        const p = classifyPointInSolid(solid.triangles, add(e.point, scale(n, h * size)), { boundaryTolerance: 0 });
        const q = classifyPointInSolid(solid.triangles, sub(e.point, scale(n, h * size)), { boundaryTolerance: 0 });
        if (p.region === 'outside' && q.region === 'inside') { answer = 1; break; }
        if (p.region === 'inside' && q.region === 'outside') { answer = -1; break; }
      }
    }
  }
  cache.set(index, answer);
  return answer;
}

/**
 * Every face of `solidA` against every face of `solidB`.
 *
 * Returns { curves, refusals, contacts, flush, level, facesA, facesB, proven, stats }:
 *   curves    [{ samples, chain, closed, faceA, faceB }]: `chain` in 3D, `samples`
 *             with the (u,v) on each face. A curve drawn on one face only (a
 *             flush neighbor's outline) has a negative index on the other side.
 *   refusals  [{ faceA, faceB, reason, point, kind }], each a cut that could not
 *             be followed, with the place it stopped.
 *   contacts  [{ faceA, faceB, kind, point }], where the solids touch.
 *   flush     [{ faceA, faceB, same, flat, normal, point, onA, onB }], faces lying on
 *             each other with area in common, in one plane (`flat`) or on one
 *             curved surface: `same` when both look the same way, and whether a 3D
 *             point lies within either face's outline.
 *   level     [{ faceA, faceB, normal, point }], faces in one plane, side by side.
 *   facesA/B  the faces as searched: the ones given, with outlines that agree
 *             along the edges they share (solidcut.mjs, prepareSolids).
 *   proven    no loop was left unfound in any pair.
 */
export function sweepFaces(solidA, solidB, opts = {}) {
  const most = opts.weld ?? DOCUMENT_TOLERANCE;
  const ready = prepareSolids(solidA, solidB, opts.follow, most);
  const { facesA, facesB } = ready;
  const planeNear = opts.plane ?? SWEEP_FLUSH;
  const boxesA = facesA.map((f) => faceBox(f.srf)), boxesB = facesB.map((f) => faceBox(f.srf));
  const span = (boxes) => { const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]; for (const b of boxes) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], b.lo[k]); hi[k] = Math.max(hi[k], b.hi[k]); } return Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); };
  const dedupe = opts.dedupeTolerance ?? Math.min(SWEEP_DEDUPE, SWEEP_DEDUPE_SHARE * Math.min(span(boxesA), span(boxesB)));
  // The chords of two samplings of one curve stand a sag apart, so they only nominate:
  // one curve is one when its points lie on the other's two faces to the tolerance.
  const lies = (points, i, j) => points.every((p) => [facesA[i], facesB[j]].every((f) => closestPointOnSurface(f.srf, p).distance <= most));
  const planesA = facesA.map((f) => surfacePlane(f.srf)), planesB = facesB.map((f) => surfacePlane(f.srf));
  const roundA = facesA.map((f, i) => (planesA[i] ? null : surfaceCylinder(f.srf))), roundB = facesB.map((f, j) => (planesB[j] ? null : surfaceCylinder(f.srf)));
  const runs = [], refusals = [], contacts = [], flush = [];
  const close = []; // pairs whose boxes meet and whose faces do not
  let proven = true, pairsTried = 0, pairsMet = 0, pairsSkipped = 0, nearest = null;

  // Flat faces in one plane first: their outlines replace the curves that would
  // run along their own edges.
  const flushOf = new Map(); // "a3" -> [{ region, frame, plane }] of the faces it lies flush with
  const lieTogether = (i, j, frame, along, flat) => {
    const ra = regionIn(facesA[i], frame), rb = regionIn(facesB[j], frame);
    for (const [key, other] of [[`a${i}`, rb], [`b${j}`, ra]]) { if (!flushOf.has(key)) flushOf.set(key, []); flushOf.get(key).push({ region: other, frame }); }
    flush.push({ i, j, ra, rb, frame, along, flat });
  };
  for (let i = 0; i < facesA.length; i++) {
    for (let j = 0; j < facesB.length; j++) {
      const p = planesA[i], q = planesB[j], m = roundA[i], n = roundB[j];
      if (!(p && q) && !(m && n) || boxGap(boxesA[i], boxesB[j]) > planeNear) continue;
      if (m) { if (sameCylinder(m, n, boxesA[i], boxesB[j], planeNear)) lieTogether(i, j, unrolledOf(m), m.sign === n.sign, false); continue; }
      const c = dot(p.normal, q.normal);
      if (1 - Math.abs(c) > 1e-9) continue;
      // Both ways and at every corner, so a slight lean over a long face counts.
      const off = Math.max(...facesB[j].srf.ctrlNet.flat().map((x) => Math.abs(dot(sub(x, p.point), p.normal))));
      const lean = Math.max(...facesA[i].srf.ctrlNet.flat().map((x) => Math.abs(dot(sub(x, q.point), q.normal))));
      if (Math.min(off, lean) <= planeNear) lieTogether(i, j, frameOf(p), c > 0, true);
    }
  }
  const alongOutline = (key, points) => (flushOf.get(key) || []).some(({ region, frame }) => points.every((p) => region.along(frame.to(p), SWEEP_WELD * 2)));

  // Curved faces of one surface that unrolling does not serve. Searching such a
  // pair for a curve finds the whole patch, so it is never searched.
  for (let i = 0; i < facesA.length; i++) for (let j = 0; j < facesB.length; j++) {
    if (planesA[i] || planesB[j] || (roundA[i] && roundB[j]) || boxGap(boxesA[i], boxesB[j]) > planeNear) continue;
    const fa = facesA[i], fb = facesB[j];
    const at = sharedPatch(fa.srf, fb.srf, boxesB[j], planeNear) ?? sharedPatch(fb.srf, fa.srf, boxesA[i], planeNear);
    if (!at) continue;
    const ra = skinRegion(fa, planeNear), rb = skinRegion(fb, planeNear);
    for (const [key, other] of [[`a${i}`, rb], [`b${j}`, ra]]) { if (!flushOf.has(key)) flushOf.set(key, []); flushOf.get(key).push({ region: other, frame: IN_SPACE }); }
    const normal = (srf) => { const c = closestPointOnSurface(srf, at), e = surfacePointAndPartials(srf, c.u, c.v); return cross(e.su, e.sv); };
    flush.push({ i, j, ra, rb, frame: IN_SPACE, along: dot(normal(fa.srf), normal(fb.srf)) > 0, flat: false, skin: true });
  }
  // Two faces that each stand, surface and trim, in the other solid too meet only
  // as two faces of one solid do, along outlines already drawn: searching the pair
  // for a curve there is slow and finds nothing that is kept.
  const [twinA, twinB] = twins(solidA.faces, solidB.faces);
  // One place that cannot be cut refuses the operation, so past a few there is
  // nothing more to find.
  const stop = REFUSALS_SHOWN;
  for (let i = 0; i < facesA.length && refusals.length < stop; i++) {
    for (let j = 0; j < facesB.length && refusals.length < stop; j++) {
      const gap = boxGap(boxesA[i], boxesB[j]);
      if (gap > SWEEP_WELD) {
        pairsSkipped++;
        // Of pairs equally far apart, the one standing opposite each other.
        const apart = !nearest || gap <= nearest.gap + 1e-9 ? boxApart(boxesA[i], boxesB[j]) : Infinity;
        if (!nearest || gap < nearest.gap - 1e-9 || (gap <= nearest.gap + 1e-9 && apart < nearest.apart - 1e-9)) nearest = { gap, i, j, apart };
        continue;
      }
      if (twinA[i] && twinB[j] || flush.some((f) => f.i === i && f.j === j)) continue;
      pairsTried++;
      const fa = facesA[i], fb = facesB[j];
      let res;
      try { res = intersectSurfacesComplete(fa.srf, fb.srf, { ...opts, closestApproach: false }); }
      catch (e) { refusals.push({ faceA: i, faceB: j, reason: e.message, point: null, kind: 'search' }); proven = false; continue; }
      const held = (c) => faceContainsUV(fa, c.u1, c.v1) && faceContainsUV(fb, c.u2, c.v2);
      for (const c of res.contacts || []) if (held(c)) contacts.push({ faceA: i, faceB: j, kind: c.kind, point: c.point, u1: c.u1, v1: c.v1, u2: c.u2, v2: c.v2 });
      for (const r of res.refusals || []) {
        if (r.point && (alongOutline(`a${i}`, [r.point]) || alongOutline(`b${j}`, [r.point]))) continue;
        refusals.push({ faceA: i, faceB: j, reason: r.reason, point: r.point ?? null, kind: 'march' });
      }
      if (res.overlap) refusals.push({ faceA: i, faceB: j, reason: 'two curved faces lie on each other', point: (res.contacts.find(held) || res.contacts[0] || {}).point ?? null, kind: 'overlap' });
      else if (res.unresolved?.length) { proven = false; refusals.push({ faceA: i, faceB: j, reason: 'the curves between two faces did not finish', point: res.unresolved[0], kind: 'search' }); }
      if (!res.ok) { if (close.length < 12) close.push({ gap: 0, i, j }); continue; }
      let met = false;
      for (const component of res.components) {
        for (const run of clipToFaces(component, fa, fb)) {
          const chain = run.samples.map((s) => s.point.slice());
          if (alongOutline(`a${i}`, chain) || alongOutline(`b${j}`, chain)) continue;
          if (runs.some((r) => sameRun(chain, r.chain, dedupe) && lies(chain, r.faceA, r.faceB) && lies(r.chain, i, j))) continue;
          const ctx = pairContext(fa.srf, fb.srf), between = (a, b, t) => sampleBetween(a, b, t, ctx);
          const whole = { samples: run.samples, chain, closed: run.closed, faceA: i, faceB: j, ctx: between };
          const regions = [...(flushOf.get(`a${i}`) || []), ...(flushOf.get(`b${j}`) || [])];
          runs.push(...((opts.partial && regions.length && offOutlines(whole, regions, between)) || [whole]));
          met = true;
        }
      }
      if (met) pairsMet++; else if (close.length < 12) close.push({ gap: 0, i, j });
    }
  }

  // Each flush face's outline on the other.
  const flushOut = [], level = [];
  let drawn = 0;
  for (const f of flush) {
    const onA = (f.skin ? outlineOnSkin : outlineOn)(f.rb, f.ra), onB = (f.skin ? outlineOnSkin : outlineOn)(f.ra, f.rb);
    const over = (region) => (p) => { const q = f.frame.to(p); return region.holds(q) && region.distance(q, SWEEP_WELD * 2) > SWEEP_WELD; };
    const inside = (face, region) => { const p = middleOf(face); return !!p && over(region)(p); };
    const overlap = onA.length || onB.length || (f.skin ? inside(facesA[f.i], f.rb) || inside(facesB[f.j], f.ra) : sharesArea(f.ra, f.rb));
    if (!overlap) { if (f.flat) level.push({ faceA: f.i, faceB: f.j, normal: planesA[f.i].normal, point: planesA[f.i].point }); continue; }
    const sa = outwardSense(solidA, f.i), sb = outwardSense(solidB, f.j);
    flushOut.push({ faceA: f.i, faceB: f.j, same: sa && sb ? (sa * sb > 0) === f.along : null, flat: f.flat, normal: planesA[f.i]?.normal ?? null, point: planesA[f.i]?.point ?? null, onA: over(f.ra), onB: over(f.rb) });
    for (const [chains, side, face] of [[onA, 'A', facesA[f.i]], [onB, 'B', facesB[f.j]]]) {
      for (const c of chains) {
        drawn++;
        const samples = c.points.map((p) => { const x = closestPointOnSurface(face.srf, p); return side === 'A' ? { u1: x.u, v1: x.v, point: p } : { u2: x.u, v2: x.v, point: p }; });
        const run = { samples, chain: c.points, closed: c.closed, faceA: side === 'A' ? f.i : -drawn, faceB: side === 'B' ? f.j : -drawn, flush: true };
        if (!f.flat) { run.ctx = onWall(face.srf, side === 'A' ? 1 : 2); run.rim = { side: side === 'A' ? 1 : 0, face: side === 'A' ? f.j : f.i }; }
        runs.push(run);
      }
    }
  }
  return {
    curves: runs, refusals, contacts, flush: flushOut, level, facesA, facesB, ready, proven: proven && !refusals.length,
    nearest, close, stats: { pairsTried, pairsMet, pairsSkipped, curveCount: runs.length },
  };
}

// Which faces of each list are in the other exactly: surface and trim.
function twins(a, b) {
  const key = ({ srf, trimLoop, trimHoles }) => JSON.stringify([srf.degU, srf.degV, srf.knotsU, srf.knotsV, srf.ctrlNet, trimLoop ?? null, trimHoles?.length ? trimHoles : null]);
  const ka = a.map(key), kb = b.map(key), inA = new Set(ka), inB = new Set(kb);
  return [ka.map((k) => inB.has(k)), kb.map((k) => inA.has(k))];
}

// The stretches of a run that leave the outlines of the faces flush with it, each
// ending at the corner where its outline turns away; null when it follows none. The
// outline itself cuts the rest, and the two side by side would leave a hairline.
function offOutlines(run, regions, between) {
  const on = (p) => regions.some(({ region, frame }) => region.distance(frame.to(p), SWEEP_WELD * 3) <= SWEEP_WELD * 2);
  const S = run.samples, n = S.length - 1, at = S.map((s) => on(s.point));
  const along = Array.from({ length: n }, (_, i) => at[i] && at[i + 1] && on(between(S[i], S[i + 1], 0.5).point));
  let reach = 0;
  along.forEach((x, i) => { if (x) reach += length(sub(S[i + 1].point, S[i].point)); });
  if (reach < OUTLINE_LEAST) return null;
  const turn = (a, b) => { // the last place from a (on) towards b (off) still on it
    let lo = 0, hi = 1;
    for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (on(between(a, b, m).point)) lo = m; else hi = m; }
    const s = between(a, b, lo);
    let best = null, d = CORNER_REACH;
    for (const { region } of regions) for (const l of region.loops3) l.forEach((p, i) => {
      const x = length(sub(p, s.point));
      if (x < d && sharp(l[(i - 1 + l.length) % l.length], p, l[(i + 1) % l.length])) { d = x; best = p; }
    });
    return best ? { ...s, point: best.slice() } : s;
  };
  const out = [], start = run.closed ? along.findIndex((x, i) => x && !along[(i + 1) % n]) + 1 : 0;
  let cur = null;
  for (let k = 0; k < n; k++) {
    const i = (start + k) % n, a = S[i], b = S[i + 1];
    if (along[i]) { cur = null; continue; }
    if (!cur) { cur = [k && at[i] && !at[i + 1] ? turn(a, b) : a]; out.push(cur); }
    const last = k + 1 < n ? along[(i + 1) % n] : run.closed;
    cur.push(last && at[i + 1] && !at[i] ? turn(b, a) : b);
  }
  return out.map((samples) => ({ ...run, samples, chain: samples.map((s) => s.point.slice()), closed: false }));
}
function sharp(a, p, b) {
  const x = sub(p, a), y = sub(b, p), l = length(x) * length(y);
  return l > 0 && dot(x, y) / l < 0.92;
}

function middleOf(face) {
  const uv = representativeInteriorPoint(face.trimLoop ?? trivialTrimLoop(face.srf), face.trimHoles ?? []);
  return uv ? surfacePoint(face.srf, uv[0], uv[1]) : null;
}

// A sample between two on one closed wall, the short way round it.
function onWall(srf, n) {
  const d = domainOf(srf), c = surfaceClosure(srf), U = `u${n}`, V = `v${n}`;
  const mix = (x, y, t, lo, hi, closed) => {
    const span = hi - lo, e = y - x;
    if (!closed || Math.abs(e) <= span / 2) return x + e * t;
    const r = x + (e - Math.sign(e) * span) * t;
    return r < lo ? r + span : r > hi ? r - span : r;
  };
  return (a, b, t) => {
    const u = mix(a[U], b[U], t, d.uMin, d.uMax, c.closedU), v = mix(a[V], b[V], t, d.vMin, d.vMax, c.closedV);
    return { [U]: u, [V]: v, point: surfacePoint(srf, u, v) };
  };
}

// Two flat regions in one plane overlap when a deep point of either is in the
// other: with no outline of one crossing the other's inside, that decides it.
function sharesArea(ra, rb) {
  for (const [x, y] of [[ra, rb], [rb, ra]]) {
    const p = representativeInteriorPoint(x.loops2[0], x.loops2.slice(1));
    if (p && y.holds(p) && y.distance(p, SWEEP_WELD * 2) > SWEEP_WELD) return true;
  }
  return false;
}
