// A whole boolean between two solids: find where they meet (solidsweep.mjs),
// cut both along it (solidcut.mjs), keep the regions the operation asks for, and
// only then decide whether to believe it.
//
// A closed shell is not evidence. When one loop of intersection is missed, both
// faces it lies on go uncut, the two mistakes agree with each other, and the
// sew returns a closed solid with an ordinary Euler characteristic. Adding up
// volumes does not see it either: every fragment is counted once on each side of
//     V(A or B) + V(A and B) = V(A) + V(B)
// whatever the cuts were. What does see it:
//
//   - The search's own proof. A pair of faces whose search did not finish, or a
//     curve that could not be followed, refuses here by name and place.
//   - Every fragment lies on one side. It is asked at several points spread over
//     it; two points that disagree are a cut that is not there.
//   - The faces close in space. The integral of the normal over every kept
//     trimmed face, with the windings the sew chose, is zero for a real solid.
//
// Sides are taken on the true surfaces. The triangles an operand comes with sit
// inside a curved wall by their own sagitta, so a point near them is settled
// against the nearest surface point and that face's outward normal instead.

import { buildBrepSolid, brepVerdict } from './brepbuild.mjs';
import { classifyPointInSolid } from './classify.mjs';
import { faceFlux, surfaceCylinder, surfacePlane } from './faceflux.mjs';
import { representativeInteriorPoint } from './facesplit.mjs';
import { bringTogether, cutSolids, nodeLoopsOf, outlineSolid, orientFaces, wholeFragments, simpleNodeLoops } from './solidcut.mjs';
import { DOCUMENT_TOLERANCE, modelUnit, modelShift, weldReach, framePoint, scaleSurface, frameSolid, unframeFaces, unframeBrep, unframeEdges } from './modelframe.mjs';
import { sweepFaces, outwardSense, solidMemo, faceContainsUV, faceHolder, faceBox, boxGap, SWEEP_FLUSH } from './solidsweep.mjs';
import { surfacePoint, surfacePointAndPartials, closestPointOnSurface } from './surface.mjs';
import { pointInUVPolygon, signedArea2D, uvLoopClassifier } from './trim.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const SIDE_NEAR = 0.01;    // a point nearer than this fraction of the solid is settled on its surfaces
const RIM_REACH = 1e-3;    // mm: how far off a healed rim a curve may end and still end on it
const RIM_NEAR = 1e-3;     // and how far off, by the same measure, its triangles may lie
const CHORD_NEAR = 2.5e-3; // mm: a curved cut is drawn as chords, and a point this near the other solid may be across one
const SIDE_PROBES = 4;     // extra points every fragment is asked at
const STITCH_REACH = [1e-4, 5e-4, 2e-3]; // how far apart two faces' copies of one rim may lie, tried in turn
const STITCH_MOST = 4000;  // open edges beyond which the faces do not nearly meet
const OPEN_LIMIT = 2e-3;   // the normal integral over the area, above which the faces do not close

function boxOf(solid) {
  const m = solidMemo(solid);
  if (!m.boxes) m.boxes = solid.faces.map((f) => faceBox(f.srf));
  if (!m.box) m.box = m.boxes.reduce((a, b) => ({ lo: a.lo.map((x, k) => Math.min(x, b.lo[k])), hi: a.hi.map((x, k) => Math.max(x, b.hi[k])) }));
  return m.box;
}

// Inside or outside one solid. `sure` is false when only the triangles say so
// and the point is within their own error.
function sideOf(solid, p) {
  const box = boxOf(solid), size = length(sub(box.hi, box.lo));
  const r = classifyPointInSolid(solid.triangles, p, { boundaryTolerance: 0 });
  const far = r.distance ?? Infinity;
  if (r.region && r.region !== 'boundary' && far > size * SIDE_NEAR) return { region: r.region, sure: true };
  let best = null;
  const reach = size * SIDE_NEAR * 2;
  solid.faces.forEach((f, i) => {
    const b = solidMemo(solid).boxes[i];
    for (let k = 0; k < 3; k++) if (p[k] < b.lo[k] - reach || p[k] > b.hi[k] + reach) return;
    const c = closestPointOnSurface(f.srf, p);
    if (best && c.distance >= best.d) return;
    const holds = solidMemo(solid).holds;
    if (!(holds[i] ?? (holds[i] = faceHolder(f)))(c.u, c.v)) return;
    best = { d: c.distance, i, u: c.u, v: c.v };
  });
  if (best && best.d > size * 1e-7) {
    const e = surfacePointAndPartials(solid.faces[best.i].srf, best.u, best.v), c = cross(e.su, e.sv), l = length(c);
    const out = l > 0 ? outwardSense(solid, best.i) : null;
    const s = out ? out * dot(sub(p, e.point), c) / l : 0;
    // A face further off than the solid itself is not what the point is beside: the
    // nearest place is a rim, off the end of every face. The triangles know better.
    const beside = best.d <= far + size * RIM_NEAR;
    if (beside && Math.abs(s) > best.d * 0.9) return { region: s > 0 ? 'outside' : 'inside', sure: true, d: best.d };
    if (!beside && r.region && r.region !== 'boundary' && far > size * RIM_NEAR * 2) return { region: r.region, sure: true, d: far };
  }
  return { region: r.region === 'boundary' ? null : r.region, sure: false };
}

// Points spread over a fragment, the deepest first.
function probesOf(fragment) {
  const deep = representativeInteriorPoint(fragment.outer, fragment.holes || []);
  if (!deep) return [];
  const out = [deep];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of fragment.outer) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const w = x1 - x0 || 1, h = y1 - y0 || 1, cand = [];
  // A cut is drawn as chords and the true curve bows past them, so a point hard
  // against the outline may really be across it. How far in counts as well inside is
  // measured against the deepest point.
  const edges = [fragment.outer, ...(fragment.holes || [])].flatMap((l) => l.map((a, i) => [a, l[(i + 1) % l.length]]));
  let nearer = 0; // the edge that turned the last point away, asked first of the next
  const clear = (p, stop) => {
    let best = Infinity;
    for (let k = 0, i = nearer; k < edges.length; k++, i = i + 1 === edges.length ? 0 : i + 1) {
      const a = edges[i][0], b = edges[i][1], dx = (b[0] - a[0]) / w, dy = (b[1] - a[1]) / h, px = (p[0] - a[0]) / w, py = (p[1] - a[1]) / h, q = dx * dx + dy * dy;
      const t = q > 0 ? Math.max(0, Math.min(1, (px * dx + py * dy) / q)) : 0, d = Math.hypot(px - dx * t, py - dy * t);
      if (d < best) { best = d; if (best < stop) { nearer = i; return best; } }
    }
    return best;
  };
  const margin = clear(deep, 0) * 0.3;
  const inOuter = uvLoopClassifier(fragment.outer), inHoles = (fragment.holes || []).map((q) => uvLoopClassifier(q));
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
    const u = x0 + w * (i + 0.5 + 0.13 * (j % 2)) / 6.2, v = y0 + h * (j + 0.5) / 6;
    if (inOuter(u, v) !== 'inside' || inHoles.some((f) => f(u, v) !== 'outside')) continue;
    if (clear([u, v], margin) >= margin) cand.push([u, v]);
  }
  // Each next point the farthest from those already chosen.
  while (out.length <= SIDE_PROBES && cand.length) {
    let pick = 0, far = -1;
    cand.forEach((c, k) => { const d = Math.min(...out.map((o) => Math.hypot((c[0] - o[0]) / w, (c[1] - o[1]) / h))); if (d > far) { far = d; pick = k; } });
    if (far < 0.12) break;
    out.push(cand.splice(pick, 1)[0]);
  }
  return out;
}

function classifierFor(solidA, solidB, sweep) {
  return (side, faceIndex, srf, fragment) => {
    const other = side === 'a' ? solidB : solidA;
    const partners = sweep.flush.filter((f) => (side === 'a' ? f.faceA : f.faceB) === faceIndex);
    const probes = probesOf(fragment);
    if (!probes.length) return { region: null, reason: 'it has no findable interior point' };
    let region = null, point = null, unsure = null, firm = false;
    for (const uv of probes) {
      const p = surfacePoint(srf, uv[0], uv[1]);
      if (!p.every(Number.isFinite)) continue;
      point = point || p;
      const on = partners.find((f) => (side === 'a' ? f.onB : f.onA)(p));
      let here;
      if (on) {
        if (on.same === null) return { region: null, point: p, reason: 'which way its flush neighbor faces could not be told' };
        here = on.same ? 'same' : 'opposite';
        firm = true;
      } else {
        const s = sideOf(other, p);
        if (!s.sure) { if (s.region) { unsure = unsure === null || unsure === s.region ? s.region : 'mixed'; } continue; }
        here = s.region;
        // In a piece thinner than its own edge is drawn, a point that near the other
        // solid may be across the cut: one that stands clear speaks for the piece.
        const clear = !(s.d <= CHORD_NEAR);
        if (region && region.endsWith('side') && here !== region && clear !== firm) { if (clear) { region = here; firm = true; } continue; }
        firm = clear || firm;
      }
      if (region && here !== region) {
        return { region: null, point: p, straddles: true, reason: 'it lies on both sides of the other solid; no cut found' };
      }
      region = here;
    }
    if (!region && unsure && unsure !== 'mixed') region = unsure;
    if (!region) return { region: null, point, reason: 'it runs too close to the other solid\'s surface to tell which side it is on' };
    return { region, point };
  };
}

// ---- Flush neighbors joined into one face

function frameFor(normal, direction) {
  const d = sub(direction, scale(normal, dot(direction, normal))), l = length(d);
  const e1 = scale(d, 1 / l);
  return [e1, cross(normal, e1)];
}

// Kept pieces of flat faces in one plane that now continue one another, joined:
// the edge between them is dropped, and so is a corner only that edge made.
// Works on node loops, so the faces beside them lose the same corners. Returns a
// new fragment list, or the one given when there is nothing to join.
function joinFlush(kept, sweep, nodes, size) {
  const group = new Map();
  const find = (k) => { while (group.get(k) !== k) k = group.get(k); return k; };
  const flats = [...sweep.flush.filter((f) => f.flat), ...sweep.level];
  for (const f of flats) {
    for (const k of [`a${f.faceA}`, `b${f.faceB}`]) if (!group.has(k)) group.set(k, k);
    group.set(find(`a${f.faceA}`), find(`b${f.faceB}`));
  }
  const keyOf = (fr) => { const k = `${fr.side}${fr.faceIndex}`; return group.has(k) ? find(k) : null; };
  // Counterclockwise seen from outside.
  const outward = (fr) => [fr.outerIds, ...fr.holeIds].map((l) => (fr.sense > 0 ? l : l.slice().reverse()));
  const joined = [];
  let any = false;
  for (const g of new Set(kept.map(keyOf).filter((x) => x !== null))) {
    const mine = kept.filter((fr) => keyOf(fr) === g);
    if (mine.length < 2) continue;
    const edges = new Map();
    let cancelled = 0;
    for (const fr of mine) for (const l of outward(fr)) l.forEach((x, i) => {
      const y = l[(i + 1) % l.length];
      if (x === y) return;
      if (edges.has(`${y}|${x}`)) { edges.delete(`${y}|${x}`); cancelled++; } else edges.set(`${x}|${y}`, [x, y]);
    });
    if (!cancelled) continue;
    const from = new Map();
    let pinched = false;
    for (const [x, y] of edges.values()) { if (from.has(x)) pinched = true; from.set(x, y); }
    if (pinched) continue;
    const loops = [];
    while (from.size) {
      const start = from.keys().next().value, l = [];
      let v = start;
      while (from.has(v)) { l.push(v); const n = from.get(v); from.delete(v); v = n; }
      if (v !== start) { pinched = true; break; }
      loops.push(l);
    }
    if (pinched || !loops.length) continue;
    any = true;
    joined.push({ pair: flats.find((f) => find(`a${f.faceA}`) === g), mine, loops });
  }
  if (!any) return kept;
  const gone = new Set(joined.flatMap((j) => j.mine));
  const rest = kept.filter((fr) => !gone.has(fr)).map((fr) => ({ ...fr }));
  // A corner with two edges left, straight in every face that passes it.
  const beside = new Map();
  const walk = (l, visit) => l.forEach((x, i) => visit(l[(i - 1 + l.length) % l.length], x, l[(i + 1) % l.length], i));
  const see = (x, y) => { if (x === y) return; for (const [p, q] of [[x, y], [y, x]]) { if (!beside.has(p)) beside.set(p, new Set()); beside.get(p).add(q); } };
  for (const fr of rest) for (const l of [fr.outerIds, ...fr.holeIds, ...fr.pieces]) walk(l, (a, b, c) => see(b, c));
  for (const j of joined) for (const l of j.loops) walk(l, (a, b, c) => see(b, c));
  const straight = new Set(), P = nodes.points;
  for (const j of joined) for (const l of j.loops) for (const b of l) {
    const n = beside.get(b);
    if (!n || n.size !== 2) continue;
    const [a, c] = [...n], e = sub(P[c], P[a]), len = length(e);
    if (len > 0 && length(cross(sub(P[b], P[a]), e)) / len <= size * 1e-9 && dot(sub(P[b], P[a]), sub(P[b], P[c])) < 0) straight.add(b);
  }
  for (const fr of rest) {
    const thin = (uv, ids) => {
      const at = ids.map((x, i) => i).filter((i) => !straight.has(ids[i]));
      return at.length >= 3 ? [at.map((i) => uv[i]), at.map((i) => ids[i])] : [uv, ids];
    };
    if (![fr.outerIds, ...fr.holeIds].some((l) => l.some((x) => straight.has(x)))) continue;
    [fr.outer, fr.outerIds] = thin(fr.outer, fr.outerIds);
    const holes = fr.holes.map((h, i) => thin(h, fr.holeIds[i]));
    fr.holes = holes.map((h) => h[0]); fr.holeIds = holes.map((h) => h[1]);
    fr.pieces = fr.pieces.map((l) => l.filter((x) => !straight.has(x)));
  }
  const out = rest;
  let next = 0;
  const spread = (fr) => { const l = fr.outerIds.map((x) => P[x]); let n = [0, 0, 0]; for (let i = 1; i + 1 < l.length; i++) n = add(n, cross(sub(l[i], l[0]), sub(l[i + 1], l[0]))); return length(n); };
  for (const j of joined) {
    const source = j.mine.map((fr) => ({ side: fr.side, faceIndex: fr.faceIndex, size: spread(fr) })).sort((a, b) => b.size - a.size).map(({ side, faceIndex }) => ({ side, faceIndex }));
    const loops = j.loops.map((l) => l.filter((x) => !straight.has(x)));
    const points = loops.map((l) => l.map((x) => P[x]));
    let n = [0, 0, 0], long = null, best = 0;
    for (const l of points) for (let i = 1; i + 1 < l.length; i++) n = add(n, cross(sub(l[i], l[0]), sub(l[i + 1], l[0])));
    const normal = dot(n, j.pair.normal) >= 0 ? j.pair.normal : scale(j.pair.normal, -1);
    for (const l of points) l.forEach((p, i) => { const e = sub(l[(i + 1) % l.length], p), d = length(e); if (d > best * (1 + 1e-9)) { best = d; long = e; } });
    const [e1, e2] = frameFor(normal, long);
    const flat = points.map((l) => l.map((p) => [dot(p, e1), dot(p, e2)]));
    const areas = flat.map(signedArea2D), level = dot(j.pair.point, normal);
    const outers = flat.map((l, i) => i).filter((i) => areas[i] > 0);
    for (const i of outers) {
      const holes = flat.map((l, k) => k).filter((k) => areas[k] < 0 && pointInUVPolygon(flat[i], flat[k][0][0], flat[k][0][1]) === 'inside'
        && !outers.some((o) => o !== i && areas[o] < areas[i] && pointInUVPolygon(flat[o], flat[k][0][0], flat[k][0][1]) === 'inside'));
      const fr = { ...flatFragment(flat[i], holes.map((k) => flat[k]), e1, e2, normal, level), side: 'joined', faceIndex: next++, from: source, sense: 1, outerIds: loops[i], holeIds: holes.map((k) => loops[k]) };
      const ids = new Map();
      [fr.outer, ...fr.holes].forEach((l, li) => l.forEach((q, m) => ids.set(q, (li ? fr.holeIds[li - 1] : fr.outerIds)[m])));
      fr.pieces = nodeLoopsOf(fr, (q) => ids.get(q) ?? nodes.at(surfacePoint(fr.srf, q[0], q[1])));
      if (!fr.pieces) return kept;
      out.push(fr);
    }
  }
  return out;
}

// Whether a straight line in (u,v) is always the straight line in space between its ends.
function evenPlane(srf, tolerance) {
  const { knotsU: U, knotsV: V } = srf, u0 = U[srf.degU], du = U[U.length - 1 - srf.degU] - u0, v0 = V[srf.degV], dv = V[V.length - 1 - srf.degV] - v0;
  const at = (s, t) => surfacePoint(srf, u0 + s * du, v0 + t * dv), o = at(0, 0), x = sub(at(1, 0), o), y = sub(at(0, 1), o), steps = [0, 0.13, 0.37, 0.5, 0.71, 1];
  return steps.every((s) => steps.every((t) => length(sub(at(s, t), add(o, add(scale(x, s), scale(y, t))))) <= tolerance));
}

// Where two flat faces cross, the cut is one straight edge and needs its two ends:
// points between them come out of every face that has them, where each face's
// outline runs straight through them as well.
function thinStraight(list, nodes, size) {
  const P = nodes.points, beside = new Map(), bent = new Set();
  const loopsOf = (fr) => [[fr.outer, fr.outerIds], ...fr.holes.map((h, i) => [h, fr.holeIds[i]])];
  const see = (l) => l.forEach((x, i) => { const y = l[(i + 1) % l.length]; if (x !== y) for (const [p, q] of [[x, y], [y, x]]) { if (!beside.has(p)) beside.set(p, new Set()); beside.get(p).add(q); } });
  const flat = new Map(), isFlat = (srf) => { if (!flat.has(srf)) flat.set(srf, evenPlane(srf, size * 1e-9)); return flat.get(srf); };
  for (const fr of list) {
    for (const l of fr.pieces) see(l);
    for (const [uv, ids] of loopsOf(fr)) {
      see(ids);
      if (ids.length < 4 || !isFlat(fr.srf)) { ids.forEach((x) => bent.add(x)); continue; }
      ids.forEach((x, i) => {
        const a = uv[(i - 1 + uv.length) % uv.length], b = uv[i], c = uv[(i + 1) % uv.length], e = [c[0] - a[0], c[1] - a[1]], len = Math.hypot(e[0], e[1]);
        if (!(len > 0) || Math.abs((b[0] - a[0]) * e[1] - (b[1] - a[1]) * e[0]) > 1e-9 * len || !((b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) > 0)) bent.add(x);
      });
    }
  }
  const off = (b, a, c) => { const e = sub(P[c], P[a]), l = length(e); return l > 0 && dot(sub(P[b], P[a]), sub(P[c], P[b])) > 0 ? length(cross(sub(P[b], P[a]), e)) / l : Infinity; };
  const straight = new Set();
  for (const [b, n] of beside) if (n.size === 2 && !bent.has(b) && off(b, ...n) <= size * 1e-9) straight.add(b);
  // Each run against the one line between its ends: a wide arc is nearly straight at every point of it.
  const done = new Set();
  for (const start of [...straight]) {
    if (done.has(start)) continue;
    const run = [start], ends = [];
    for (const way of beside.get(start)) { let at = start, to = way; while (straight.has(to) && to !== start) { run.push(to); const next = [...beside.get(to)].find((x) => x !== at); at = to; to = next; } ends.push(to); }
    run.forEach((x) => done.add(x));
    if (ends[0] === ends[1] || ends.includes(start) || run.some((x) => off(x, ends[0], ends[1]) > size * 1e-9)) run.forEach((x) => straight.delete(x));
  }
  if (!straight.size) return list;
  // A loop that would be left with under three corners keeps all it has.
  for (let again = true; again;) {
    again = false;
    for (const fr of list) for (const l of [fr.outerIds, ...fr.holeIds, ...fr.pieces]) if (l.some((x) => straight.has(x)) && l.filter((x) => !straight.has(x)).length < 3) { l.forEach((x) => straight.delete(x)); again = true; }
  }
  return list.map((fr) => {
    const thin = loopsOf(fr).map(([uv, ids]) => { const at = ids.map((_, i) => i).filter((i) => !straight.has(ids[i])); return [at.map((i) => uv[i]), at.map((i) => ids[i])]; });
    return { ...fr, outer: thin[0][0], outerIds: thin[0][1], holes: thin.slice(1).map((h) => h[0]), holeIds: thin.slice(1).map((h) => h[1]), pieces: fr.pieces.map((l) => l.filter((x) => !straight.has(x))) };
  });
}

// A flat trimmed face in a given frame. Four square corners are a plain patch;
// any other outline is a patch a little larger than itself, trimmed.
function flatFragment(outer, holes, e1, e2, normal, level) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of outer) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const eps = Math.max(x1 - x0, y1 - y0) * 1e-10;
  const square = !holes.length && outer.length === 4 && outer.every((p) => (Math.abs(p[0] - x0) < eps || Math.abs(p[0] - x1) < eps) && (Math.abs(p[1] - y0) < eps || Math.abs(p[1] - y1) < eps));
  if (!square) { const m = 0.05 * Math.max(x1 - x0, y1 - y0); x0 -= m; y0 -= m; x1 += m; y1 += m; }
  const at = (x, y) => { const p = add(add(scale(e1, x), scale(e2, y)), scale(normal, level)); return [p[0], p[1], p[2], 1]; };
  const srf = { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(x0, y0), at(x0, y1)], [at(x1, y0), at(x1, y1)]] };
  const uv = (l) => l.map((p) => [(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)]);
  const snap = (l) => l.map((p) => p.map((x) => (Math.abs(x) < 1e-9 ? 0 : Math.abs(x - 1) < 1e-9 ? 1 : x)));
  return { srf, outer: square ? snap(uv(outer)) : uv(outer), holes: square ? [] : holes.map(uv) };
}

// ---- The whole operation

// The point a flux is summed about, taken from the body itself: the middle of the
// control nets. A flat face with a curve for an outline holds it as a polyline, and
// the sliver between the two lies in the face's plane, so about a point of that
// plane it counts for nothing. Where one point lies on every such plane, the middle
// is moved onto it.
function measuringPoint(fragments) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const f of fragments) for (const row of f.srf.ctrlNet) for (const p of row) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
  const mid = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2);
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], rhs = [0, 0, 0], planes = [];
  let total = 0;
  for (const f of fragments) {
    const long = [f.outer ?? [], ...(f.holes || [])].reduce((n, l) => n + (l.length > 8 ? l.length : 0), 0);
    const plane = long && surfacePlane(f.srf);
    if (!plane) continue;
    const n = plane.normal, h = dot(n, sub(plane.point, mid));
    for (let i = 0; i < 3; i++) { rhs[i] += long * n[i] * h; for (let j = 0; j < 3; j++) A[i][j] += long * n[i] * n[j]; }
    total += long;
    planes.push({ n, h });
  }
  if (!total) return mid;
  for (let i = 0; i < 3; i++) A[i][i] += 1e-9 * total;
  const det = (m) => dot(m[0], cross(m[1], m[2])), D = det(A);
  // A is symmetric, so its rows stand for its columns.
  const step = [0, 1, 2].map((k) => det(A.map((row, i) => (i === k ? rhs : row))) / D);
  const off = 1e-6 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const inside = step.every((d, k) => Math.abs(d) <= (hi[k] - lo[k]) / 2 + off);
  return inside && planes.every(({ n, h }) => Math.abs(dot(n, step) - h) <= off) ? mid.map((x, k) => x + step[k]) : mid;
}

// The fragments moved so that their measuring point is the origin.
function aboutTheBody(fragments) {
  const c = measuringPoint(fragments), moved = new Map();
  return fragments.map((f) => {
    let srf = moved.get(f.srf);
    if (!srf) moved.set(f.srf, srf = { ...f.srf, ctrlNet: f.srf.ctrlNet.map((row) => row.map((p) => [p[0] - c[0], p[1] - c[1], p[2] - c[2], ...p.slice(3)])) });
    return { ...f, srf };
  });
}

// ---- The rim two faces share, measured once
//
// A flat face is measured on the chords of its outline, a curved one on the image
// of straight steps in (u,v), and neither is the curve the two share: the slivers
// between are volume that is counted by no face, or by two. Every step two faces
// share is given the one point of both surfaces beside its middle. The curved face
// takes it into its outline; the flat one adds the parabola through it.

const RIM_PAIR = 2e-3;  // of a step's own length: how far apart two faces' copies of one corner may lie
const RIM_BOW = 0.25;   // of a step's own length: a middle further off it than this is another edge's
const RIM_ROUNDS = 6;   // alternating projections onto the two surfaces
const RIM_STRAY = 2e-3; // of a step's own length: a middle further from the face's own is found by quarters

// Gauss-Newton towards the point of the surface nearest `p`, from (u,v).
function nearestFrom(srf, u, v, p) {
  const U = srf.knotsU, V = srf.knotsV;
  for (let i = 0; i < 3; i++) {
    const e = surfacePointAndPartials(srf, u, v), r = sub(p, e.point);
    const a = dot(e.su, e.su), b = dot(e.su, e.sv), c = dot(e.sv, e.sv), x = dot(e.su, r), y = dot(e.sv, r), D = a * c - b * b;
    if (!(D > 1e-12 * a * c)) break;
    const du = (c * x - b * y) / D, dv = (a * y - b * x) / D;
    u = Math.max(U[0], Math.min(U[U.length - 1], u + du));
    v = Math.max(V[0], Math.min(V[V.length - 1], v + dv));
    // Newton's next step would be the square of this one.
    if (a * du * du + c * dv * dv <= 1e-14 * dot(r, r)) break;
  }
  return [u, v];
}

// The point of both faces' surfaces beside `m`, or null.
function onBoth(one, two, m, chord) {
  let p = m;
  for (let i = 0; i < RIM_ROUNDS; i++) {
    const was = p;
    for (const side of [one, two]) {
      if (side.plane) p = sub(p, scale(side.plane.normal, dot(sub(p, side.plane.point), side.plane.normal)));
      else { side.uv = nearestFrom(side.srf, side.uv[0], side.uv[1], p); p = surfacePoint(side.srf, side.uv[0], side.uv[1]); }
    }
    if (length(sub(p, was)) <= chord * 1e-9) break;
  }
  return p;
}

// { loops: each fragment's loops with the shared points in them, extra: each
// flat fragment's added area along its normal }.
function sharedRims(fragments) {
  const flat = fragments.map((f) => {
    const plane = surfacePlane(f.srf);
    return plane && (f.srf.degU === 1 || f.outer) && (f.srf.degV === 1 || f.outer) ? plane : null;
  });
  const loops = fragments.map((f) => [f.outer, ...(f.holes || [])]), extra = fragments.map(() => 0);
  if (flat.every(Boolean)) return { loops, extra };
  const steps = [];
  fragments.forEach((f, i) => loops[i].forEach((uv, li) => {
    if (!uv || uv.length < 3) return;
    const at = uv.map((q) => surfacePoint(f.srf, q[0], q[1]));
    // as `faceFlux` turns it: the outline with the surface's normal, a hole against
    const turn = (signedArea2D(uv) > 0) === (li === 0) ? 1 : -1;
    uv.forEach((q, k) => {
      const n = (k + 1) % uv.length, len = length(sub(at[n], at[k]));
      if (len > 0) steps.push({ i, li, k, a: q, b: uv[n], P: at[k], Q: at[n], len, turn, x: Math.min(at[k][0], at[n][0]) });
    });
  }));
  steps.sort((s, t) => s.x - t.x);
  // Two steps within reach of each other have their middles within it, so the
  // partners of one are looked for among the middles beside its own, along a line
  // that no flat face of a body square to the axes stands across.
  steps.forEach((s, j) => { s.order = j; s.along = 0.2673 * (s.P[0] + s.Q[0]) + 0.5345 * (s.P[1] + s.Q[1]) + 0.8018 * (s.P[2] + s.Q[2]); });
  const line = steps.slice().sort((s, t) => s.along - t.along);
  line.forEach((s, k) => { s.rank = k; });
  const added = new Map();
  for (let j = 0; j < steps.length; j++) {
    const s = steps[j];
    if (s.done) continue;
    const reach = s.len * RIM_PAIR, near = 2 * reach * (1 + 1e-6) + 1e-12 * Math.abs(s.along);
    let best = null, far = reach, way = 0;
    // the closest, and of equals the last in x
    const offer = (t) => {
      if (t.done || t.i === s.i || t.order < j) return;
      for (const [w, p, q] of [[1, t.P, t.Q], [-1, t.Q, t.P]]) {
        const d = Math.max(length(sub(s.P, p)), length(sub(s.Q, q)));
        if (d < far || (d === far && (!best || t.order >= best.order))) { far = d; best = t; way = w; }
      }
    };
    for (let k = s.rank + 1; k < line.length && line[k].along - s.along <= near; k++) offer(line[k]);
    for (let k = s.rank - 1; k >= 0 && s.along - line[k].along <= near; k--) offer(line[k]);
    if (!best) continue;
    s.done = best.done = true;
    if (flat[s.i] && flat[best.i]) continue;
    const sides = [s, best].map((x) => ({ x, plane: flat[x.i], srf: fragments[x.i].srf, uv: [(x.a[0] + x.b[0]) / 2, (x.a[1] + x.b[1]) / 2] }));
    const from = sides.find((x) => !x.plane), image = surfacePoint(from.srf, from.uv[0], from.uv[1]);
    const chordMid = scale(add(s.P, s.Q), 0.5), m = onBoth(sides[0], sides[1], image, s.len);
    if (!(length(sub(m, chordMid)) <= s.len * RIM_BOW)) continue;
    // Where the curved face's own steps stray from the shared curve, the quarters too.
    const quarters = length(sub(m, image)) > s.len * RIM_STRAY;
    const rim = quarters ? [null, m, null] : [m];
    if (quarters) for (const [k, t] of [[0, 0.25], [2, 0.75]]) {
      const at = sides.map((side) => {
        const x = side.x, w = side === sides[0] || way > 0 ? t : 1 - t;
        return { ...side, uv: [x.a[0] + (x.b[0] - x.a[0]) * w, x.a[1] + (x.b[1] - x.a[1]) * w] };
      });
      const one = at.find((x) => !x.plane);
      rim[k] = onBoth(at[0], at[1], surfacePoint(one.srf, one.uv[0], one.uv[1]), s.len);
    }
    for (const side of sides) {
      const x = side.x, own = x === s || way > 0 ? rim : rim.slice().reverse();
      if (side.plane) {
        // the polygon through the points, carried on to its parabolas
        const area = (pts) => pts.reduce((sum, p, k) => (k ? sum + dot(cross(sub(pts[k - 1], x.P), sub(p, x.P)), side.plane.normal) / 2 : sum), 0);
        const all = [x.P, ...own, x.Q], half = all.filter((_, k) => k % 2 === 0);
        // the area between the path through them and the chord, as the outline turns
        extra[x.i] += x.turn * (area(all) + (area(all) - area(half)) / 3);
      } else {
        const uvs = own.map((p, k) => {
          const t = (k + 1) / (own.length + 1);
          return nearestFrom(side.srf, x.a[0] + (x.b[0] - x.a[0]) * t, x.a[1] + (x.b[1] - x.a[1]) * t, p);
        });
        if (uvs.some((uv, k) => !(length(sub(surfacePoint(side.srf, uv[0], uv[1]), own[k])) <= s.len * RIM_PAIR))) continue;
        const key = `${x.i}|${x.li}`;
        if (!added.has(key)) added.set(key, new Map());
        added.get(key).set(x.k, uvs);
      }
    }
  }
  for (const [key, at] of added) {
    const [i, li] = key.split('|').map(Number);
    loops[i][li] = loops[i][li].flatMap((q, k) => (at.has(k) ? [q, ...at.get(k)] : [q]));
  }
  return { loops, extra, flat };
}

// Exact volume of the kept faces, and how far from closed they are in space.
// Summed about a point of the body: trimmed outlines close only to the accuracy of
// their polylines, and a flux summed about a far origin counts that gap times the
// distance.
export function measureKept(fragments) {
  let volume = 0, area = 0, vector = [0, 0, 0];
  const about = aboutTheBody(fragments), rims = sharedRims(about);
  about.forEach((f, i) => {
    const [outer, ...holes] = rims.loops[i];
    let { volume: v, vector: n } = faceFlux(f.srf, outer, holes);
    if (rims.extra[i]) {
      const { point, normal } = rims.flat[i];
      v += dot(point, normal) * rims.extra[i] / 3; n = add(n, scale(normal, rims.extra[i]));
    }
    volume += f.sense * v; area += length(n); vector = add(vector, scale(n, f.sense));
  });
  // A face closed on itself adds nothing to `area`; the volume gives its size.
  area += Math.abs(volume) ** (2 / 3);
  return { volume, open: area > 0 ? length(vector) / area : 0 };
}

// Which regions of each solid bound the answer, and which way round.
const KEEP = {
  union: { a: ['outside', 'same'], b: ['outside'], turn: 1 },
  intersect: { a: ['inside', 'same'], b: ['inside'], turn: 1 },
  difference: { a: ['outside', 'opposite'], b: ['inside'], turn: -1 },
};

// The furthest a fragment's own surface passes from a corner it names.
function heldWithin(fragments, points) {
  let far = 0;
  for (const f of fragments) [f.outer, ...f.holes].forEach((uv, li) => {
    const ids = li ? f.holeIds[li - 1] : f.outerIds;
    uv.forEach((q, i) => { far = Math.max(far, length(sub(surfacePoint(f.srf, q[0], q[1]), points[ids[i]]))); });
  });
  return far;
}

// Each place a face's surface stands further than `over` from the corner it names.
function cornersOver(fragments, points, over) {
  const far = new Map();
  for (const f of fragments) [f.outer, ...f.holes].forEach((uv, li) => {
    const ids = li ? f.holeIds[li - 1] : f.outerIds;
    uv.forEach((q, i) => { const gap = length(sub(surfacePoint(f.srf, q[0], q[1]), points[ids[i]])); if (gap > over && gap > (far.get(ids[i]) ?? 0)) far.set(ids[i], gap); });
  });
  return [...far].map(([id, gap]) => ({ p: points[id].slice(0, 3), gap }));
}

// The kept fragments as one solid. Their node loops are wound already, so faces
// that pair but look opposite ways are a failure here and not a repair.
function buildFrom(kept, nodes) {
  const loops = [], owner = [];
  kept.forEach((fr, i) => { for (const l of fr.pieces) { const p = l.map((x) => nodes.points[x]); loops.push(fr.sense > 0 ? p : p.reverse()); owner.push(i); } });
  const res = buildBrepSolid(loops, { tolerance: 1e-9, wound: true });
  if (!res.ok) return { ok: false, res };
  const of = new Map(res.faces.map((f, i) => [f, owner[i]]));
  res.faces.forEach((f, i) => { f.surface = kept[owner[i]].srf; });
  return { ok: true, res, loopOwner: res.solid.shells.flatMap((x) => x.faces).map((f) => of.get(f)) };
}

// The fragments by the body they bound: [[fragment index...]...], one list for each
// closed surface with material inside, a cavity's faces listed with the body round it.
// Two faces are of one surface when they name the same two nodes one after the other.
function lumpsOf(fragments, points) {
  const root = fragments.map((_, i) => i), find = (i) => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; }, first = new Map();
  fragments.forEach((f, i) => { for (const l of [f.outerIds, ...f.holeIds]) l.forEach((a, k) => {
    const b = l[(k + 1) % l.length]; if (a === b) return;
    const key = a < b ? `${a}|${b}` : `${b}|${a}`; if (first.has(key)) root[find(i)] = find(first.get(key)); else first.set(key, i);
  }); });
  const shells = new Map(); root.forEach((_, i) => { const r = find(i); if (!shells.has(r)) shells.set(r, []); shells.get(r).push(i); });
  if (shells.size === 1) return [...shells.values()];
  const parts = [...shells.values()].map((faces) => {
    const box = { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity] };
    for (const i of faces) for (const n of fragments[i].outerIds) points[n].slice(0, 3).forEach((x, a) => { box.lo[a] = Math.min(box.lo[a], x); box.hi[a] = Math.max(box.hi[a], x); });
    return { faces, box, volume: measureKept(faces.map((i) => fragments[i])).volume };
  });
  const bodies = parts.filter((p) => p.volume > 0);
  for (const p of parts) if (!(p.volume > 0)) {
    const round = bodies.filter((b) => b.volume > -p.volume && b.box.lo.every((x, a) => x <= p.box.lo[a]) && b.box.hi.every((x, a) => x >= p.box.hi[a])).sort((a, b) => a.volume - b.volume)[0];
    if (round) round.faces = round.faces.concat(p.faces);
  }
  return bodies.map((b) => b.faces);
}

// Faces that share a rim and each carry their own copy of it: a corner twice, a node
// on one side only, two samplings of one line a hair apart. Every open edge takes the
// nodes of the others that stand within `reach` of it and corners that near become
// one, so nothing moves further than `reach`; a piece left with no width goes. Null
// when nothing stood that near.
function stitched(kept, nodes, reach) {
  const P = nodes.points, key = (x, y) => (x < y ? `${x}|${y}` : `${y}|${x}`);
  let now = kept, changed = false;
  for (let round = 0; round < 4; round++) {
    const uses = new Map();
    for (const fr of now) for (const l of fr.pieces) l.forEach((x, i) => { const y = l[(i + 1) % l.length], k = key(x, y), u = uses.get(k); if (u) u.n++; else uses.set(k, { x, y, n: 1 }); });
    const open = [...uses.values()].filter((e) => e.n === 1);
    if (!open.length || open.length > STITCH_MOST) break;
    const ends = [...new Set(open.flatMap((e) => [e.x, e.y]))].sort((a, b) => P[a][0] - P[b][0]);
    const from = (x) => { let s = 0, t = ends.length; while (s < t) { const m = (s + t) >> 1; if (P[ends[m]][0] < x) s = m + 1; else t = m; } return s; };
    // Nearest first, and onto a corner that stays, so steps of `reach` never add up.
    const near = [], onto = new Map(), stays = new Set();
    ends.forEach((x, i) => { for (let j = i + 1; j < ends.length && P[ends[j]][0] - P[x][0] <= reach; j++) { const d = length(sub(P[ends[j]], P[x])); if (d <= reach) near.push({ x, y: ends[j], d }); } });
    for (const { x, y } of near.sort((a, b) => a.d - b.d)) {
      if (onto.has(x) || onto.has(y) || (stays.has(x) && stays.has(y))) continue;
      const [gone, kept1] = stays.has(x) ? [y, x] : [x, y];
      onto.set(gone, kept1); stays.add(kept1);
      nodes.moved(length(sub(P[x], P[y])));
    }
    const at = (x) => onto.get(x) ?? x, adds = new Map();
    for (const e of open) {
      const x = at(e.x), y = at(e.y);
      if (x === y) continue;
      const ab = sub(P[y], P[x]), l2 = dot(ab, ab), on = new Map(), hi = Math.max(P[x][0], P[y][0]) + reach;
      for (let i = from(Math.min(P[x][0], P[y][0]) - reach); i < ends.length && P[ends[i]][0] <= hi; i++) {
        const p = at(ends[i]);
        if (p === x || p === y || on.has(p)) continue;
        const t = dot(sub(P[p], P[x]), ab) / l2;
        const off = t > 0 && t < 1 ? length(sub(P[p], add(P[x], scale(ab, t)))) : Infinity;
        if (off <= reach) { nodes.moved(off); on.set(p, { p, t }); }
      }
      if (on.size) adds.set(key(x, y), { from: x, on: [...on.values()].sort((a, b) => a.t - b.t) });
    }
    if (!adds.size && !onto.size) break;
    changed = true;
    let off = false;
    const threaded = (raw, uv, srf) => {
      // A step straight in (u,v) sags off a curved face: a node goes where the face holds it.
      const onFace = (a, z, t, P0) => {
        const q = [a[0] + (z[0] - a[0]) * t, a[1] + (z[1] - a[1]) * t];
        if (length(sub(surfacePoint(srf, q[0], q[1]), P0)) <= nodes.most) return q;
        const c = closestPointOnSurface(srf, P0);
        off ||= c.distance > nodes.most;
        return [c.u, c.v];
      };
      const ids = raw.map(at), out = [], to = [];
      ids.forEach((x, i) => {
        const j = (i + 1) % ids.length, more = adds.get(key(x, ids[j]));
        out.push(x); if (uv) to.push(uv[i]);
        if (!more || x === ids[j]) return;
        const way = more.from === x ? more.on : more.on.slice().reverse().map((o) => ({ p: o.p, t: 1 - o.t }));
        for (const { p, t } of way) { out.push(p); if (uv) to.push(onFace(uv[i], uv[j], t, P[p])); }
      });
      return [out, to];
    };
    now = now.map((fr) => {
      const [outerIds, outer] = threaded(fr.outerIds, fr.outer, fr.srf), holes = fr.holeIds.map((h, i) => threaded(h, fr.holes[i], fr.srf));
      return { ...fr, outer, outerIds, holes: holes.map((h) => h[1]), holeIds: holes.map((h) => h[0]), pieces: fr.pieces.flatMap((l) => simpleNodeLoops(threaded(l)[0])) };
    }).filter((fr) => fr.pieces.length);
    if (off) return null;
  }
  return changed && now.length ? now : null;
}

const WHY = {
  march: 'the curve where they meet could not be followed',
  overlap: 'two curved faces lie on each other',
  search: 'the search for every place they meet did not finish',
};

// ---- Solids a hair off touching

const CORNER_TURN = Math.cos(Math.PI / 9); // a trim outline turning more than this has a corner there
const ALONG = [0.5, 0.25, 0.75, 0.05, 0.95]; // where along a round wall its line of tangency is looked for
const SAME_PLACE = 1e-9; // a smaller move than this is the arithmetic's, not the model's

const loopsOf = (f) => [f.trimLoop ?? domainCorners(f.srf), ...(f.trimHoles ?? [])];

// Whether every fragment lies within the tolerance of one flat one's plane.
function withinSkin(fragments, nodes) {
  const at = fragments.flatMap((f) => [...probesOf(f), ...f.outer].map((q) => surfacePoint(f.srf, q[0], q[1])));
  return fragments.some((f) => {
    const plane = surfacePlane(f.srf);
    return plane && at.every((p) => Math.abs(dot(sub(p, plane.point), plane.normal)) <= nodes.most);
  });
}

// Whether the face itself, not only its surface, comes within `near` of `p`.
function faceReaches(face, p, near) {
  const c = closestPointOnSurface(face.srf, p);
  if (c.distance > near) return false;
  if (faceContainsUV(face, c.u, c.v)) return true;
  return loopsOf(face).some((loop) => {
    let from = surfacePoint(face.srf, ...loop[loop.length - 1]);
    return loop.some((q) => {
      const to = surfacePoint(face.srf, ...q), ab = sub(to, from), t = Math.max(0, Math.min(1, dot(sub(p, from), ab) / (dot(ab, ab) || 1)));
      const off = length(sub(p, add(from, scale(ab, t))));
      from = to;
      return off <= near;
    });
  });
}

// The corners of a solid's flat faces: where an outline turns sharply.
function cornersOf(faces) {
  const out = new Map();
  for (const f of faces) {
    if (!f.plane) continue;
    for (const loop of loopsOf(f.face)) {
      const at = loop.map((q) => surfacePoint(f.srf, ...q)).filter((p, i, all) => length(sub(p, all[(i + 1) % all.length])) > SAME_PLACE);
      at.forEach((p, i) => {
        const inward = sub(p, at[(i + at.length - 1) % at.length]), onward = sub(at[(i + 1) % at.length], p);
        if (dot(inward, onward) < CORNER_TURN * length(inward) * length(onward)) out.set(p.map((x) => Math.round(x / SAME_PLACE)).join(), p);
      });
    }
  }
  return [...out.values()];
}

// The step along a flat face's normal that puts a round wall running beside it
// exactly tangent, as { n, d } for moving the wall, or null: the two do not come
// within `reach` of tangent where both faces are.
function tangentAsk(wall, flat, reach) {
  const { point, dir, radius } = wall.round, n = flat.plane.normal;
  if (Math.abs(dot(dir, n)) > 1e-9) return null;
  const h = dot(sub(point, flat.plane.point), n), side = Math.sign(h) || 1;
  if (Math.abs(Math.abs(h) - radius) > reach) return null;
  const along = wall.srf.ctrlNet.flat().map((p) => dot(sub(p, point), dir)), lo = Math.min(...along), hi = Math.max(...along);
  const touches = ALONG.some((t) => {
    const at = sub(add(point, scale(dir, lo + (hi - lo) * t)), scale(n, side * radius));
    return faceReaches(wall.face, at, reach * 2) && faceReaches(flat.face, sub(at, scale(n, dot(sub(at, flat.plane.point), n))), reach * 2);
  });
  return touches ? { n, d: side * radius - h } : null;
}

// The rigid move of the second solid that makes everything nearer than `reach`
// to touching the first exact, or null: nothing is that near, it is exact
// already, or the near features ask for different moves. Flat faces in parallel
// planes and a round wall beside a flat face ask for a step along the normal, a
// corner of one near a flat face of the other for the step onto its plane (edges
// that nearly coincide are held by their end corners), and round walls of one
// radius and direction for the two steps that bring the axes together. No
// surface or trim changes against its own body.
function flushShift(solidA, solidB, tolerance, plane) {
  const reach = tolerance * (1 - 1e-6); // a gap of the tolerance itself is meant
  const read = (s) => { boxOf(s); return s.faces.map((f, i) => { const plane = surfacePlane(f.srf); return { face: f, srf: f.srf, box: solidMemo(s).boxes[i], plane, round: plane ? null : surfaceCylinder(f.srf) }; }); };
  const A = read(solidA), B = read(solidB), asks = [];
  const off = (f, plane) => Math.max(...f.srf.ctrlNet.flat().map((p) => Math.abs(dot(sub(p, plane.point), plane.normal))));
  for (const a of A) for (const b of B) {
    if (boxGap(a.box, b.box) > reach) continue;
    if (a.plane && b.plane) {
      if (1 - Math.abs(dot(a.plane.normal, b.plane.normal)) > 1e-9 || Math.min(off(b, a.plane), off(a, b.plane)) > reach) continue;
      asks.push({ n: a.plane.normal, d: dot(sub(a.plane.point, b.plane.point), a.plane.normal) });
    } else if (a.plane && b.round) {
      const ask = tangentAsk(b, a, reach);
      if (ask) asks.push(ask);
    } else if (a.round && b.plane) {
      const ask = tangentAsk(a, b, reach);
      if (ask) asks.push({ n: ask.n, d: -ask.d });
    } else if (a.round && b.round) {
      if (1 - Math.abs(dot(a.round.dir, b.round.dir)) > 1e-9 || Math.abs(a.round.radius - b.round.radius) > plane) continue;
      const dir = a.round.dir, w = sub(a.round.point, b.round.point), across = sub(w, scale(dir, dot(w, dir)));
      if (length(across) > reach) continue;
      const e1 = frameFor(dir, Math.abs(dir[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
      for (const n of e1) asks.push({ n, d: dot(across, n) });
    }
  }
  // `way` is +1 where the corner is the second solid's and so is what moves.
  for (const [corners, faces, way] of [[cornersOf(B), A, 1], [cornersOf(A), B, -1]]) {
    for (const p of corners) for (const f of faces) {
      if (!f.plane || boxGap(f.box, { lo: p, hi: p }) > reach) continue;
      const h = dot(sub(p, f.plane.point), f.plane.normal);
      if (Math.abs(h) <= reach && faceReaches(f.face, sub(p, scale(f.plane.normal, h)), reach * 2)) asks.push({ n: f.plane.normal, d: -way * h });
    }
  }
  // One direction at a time, the widest gap first, each along what the ones before
  // it leave free.
  asks.sort((x, y) => Math.abs(y.d) - Math.abs(x.d));
  let move = [0, 0, 0];
  const held = [];
  for (const { n, d } of asks) {
    const free = held.reduce((v, h) => sub(v, scale(h, dot(v, h))), n), l = length(free);
    if (l < 1e-3) continue;
    const u = scale(free, 1 / l);
    move = add(move, scale(u, (d - dot(move, n)) / l));
    held.push(u);
  }
  const far = length(move);
  if (!(far > SAME_PLACE) || far > reach * 2 || asks.some(({ n, d }) => Math.abs(dot(move, n) - d) > plane / 4)) return null;
  return move;
}

function movedBy(solid, d) {
  return {
    faces: solid.faces.map((f) => ({ ...f, srf: { ...f.srf, ctrlNet: f.srf.ctrlNet.map((r) => r.map((p) => [p[0] + d[0], p[1] + d[1], p[2] + d[2], ...p.slice(3)])) } })),
    triangles: solid.triangles.map((t) => t.map((p) => [p[0] + d[0], p[1] + d[1], p[2] + d[2]])),
  };
}

// The same two solids with what nearly touches touching exactly, or null. The smaller one
// moves, whichever was picked first, so both orders cut the same two bodies.
function flushed(solidA, solidB, reach, plane = SWEEP_FLUSH) {
  const d = flushShift(solidA, solidB, reach, plane);
  if (!d) return null;
  const a = boxOf(solidA), b = boxOf(solidB), sa = length(sub(a.hi, a.lo)), sb = length(sub(b.hi, b.lo));
  const order = Math.abs(sa - sb) > 1e-9 * (sa + sb) ? sa - sb : [0, 1, 2].map((k) => a.lo[k] - b.lo[k]).find((x) => Math.abs(x) > reach * 4) ?? 0;
  return order < 0 ? { A: movedBy(solidA, scale(d, -1)), B: solidB, by: length(d) } : { A: solidA, B: movedBy(solidB, d), by: length(d) };
}

// How near two planes of the frame have to stand to be one. It is a share of the
// document tolerance wherever that is the tighter, so a part many times the frame's
// size keeps every step and gap the document can tell apart.
const planeReach = (flush, unit) => Math.min(SWEEP_FLUSH, (flush || DOCUMENT_TOLERANCE) / unit / 40);

// Reading or restating a body that already stands (its volume, its sew, its outline,
// its flat rims) is held to a tolerance only where the caller gives one: an imported
// body's faces miss each other by their own sampling and are still one body.
const givenReach = (flush, unit) => (flush == null ? undefined : weldReach(flush, unit));

// The public operations: each brings its bodies into the frame of their size
// (kernel/modelframe.mjs), solves there and brings the answer back.

/**
 * The curves two solids' faces share, as `sweepFaces` (kernel/solidsweep.mjs) gives
 * them. Kept by `solidBoolean` as `opts.sweep` and by `nearestApproach`.
 */
export function sweepSolids(solidA, solidB, opts = {}) {
  const unit = modelUnit(solidA, solidB), from = modelShift(solidA, solidB);
  const weld = weldReach(opts.flush, unit);
  if (unit === 1 && !from) return sweepFaces(solidA, solidB, { ...opts, weld });
  const a = frameSolid(solidA, unit, from), b = frameSolid(solidB, unit, from);
  const raw = sweepFaces(a.solid, b.solid, { ...opts, weld, plane: planeReach(opts.flush, unit), ...(opts.dedupeTolerance == null ? {} : { dedupeTolerance: opts.dedupeTolerance / unit }) });
  const out = (p) => framePoint(p, unit, from), into = (p) => framePoint(from ? sub(p, from) : p, 1 / unit), placed = (x) => ({ ...x, point: out(x.point) });
  return {
    ...raw, unit, from, raw,
    curves: raw.curves.map((c) => ({ ...c, chain: c.chain.map(out), samples: c.samples.map(placed) })),
    refusals: raw.refusals.map(placed),
    contacts: raw.contacts.map((c) => ({ ...c, point: out(c.point), ...(c.gap == null ? {} : { gap: c.gap * unit }) })),
    flush: raw.flush.map((f) => ({ ...f, point: out(f.point), onA: (p) => f.onA(into(p)), onB: (p) => f.onB(into(p)) })),
    level: raw.level.map(placed),
    facesA: unframeFaces(raw.facesA, unit, a.homes, from), facesB: unframeFaces(raw.facesB, unit, b.homes, from),
  };
}

/**
 * Union, difference or intersection of two solids, right or refused.
 *
 * `solidA`, `solidB`  { faces: [{ srf, trimLoop?, trimHoles? }], triangles }
 * `opts.sweep`        a `sweepSolids` result for the same pair and order, to
 *                     save finding the curves again for a second operation.
 * `opts.flush`        the document tolerance: faces nearer flush, corners nearer a
 *                     flat face and round walls nearer tangent than this are taken
 *                     as exact, so no sliver of that thickness is cut or left and no
 *                     gap of it keeps two bodies apart; 0 for never. The smaller
 *                     solid is moved rigidly (`flushShift`), so neither body's volume
 *                     changes and the answer's is within the moved body's area times
 *                     the move. `nudged`, on an answer or a refusal, is how far it
 *                     moved. Where the two as moved only touch, stand apart or hold
 *                     one another, that is the answer; where they cannot be solved
 *                     for another reason, they are solved as given.
 * `opts.apart`        a union of two that stand clear of each other is answered
 *                     with both bodies (two `lumps`) and not refused.
 *
 * On success: { ok, solid, fragments, points, lumps, loopOwner, stats, verdict, keptCount,
 * volume, curveCount, loopSearchProven }. `fragments` are the faces of the answer
 * ({ srf, outer, holes } in (u,v), with `sense` +1 where outward is along
 * Su x Sv, `outerIds` and `holeIds` naming each corner's entry in `points`); `solid` is the closed Brep, whose faces are simple pieces of them,
 * `loopOwner[k]` naming the fragment face k came from; `lumps` the fragments of each
 * separate body, a cavity's with the body round it; `volume` is measured on the
 * trimmed surfaces.
 *
 * A difference of one shape and itself is answered with nothing: { ok: true,
 * empty: true, fragments: [], volume: 0, solid: null, place: { kind: 'same' } }.
 *
 * On refusal: { ok: false, reason, place }. `place` is null or
 *   { kind, points: [[x,y,z]...], edges: [[[x,y,z],[x,y,z]]...], faceA, faceB }
 * in the operands' own space: `kind` is 'march' | 'overlap' | 'search' |
 * 'side' | 'sew' | 'open' | 'touch' | 'apart' | 'inside' (a difference that
 * leaves nothing because the first lies in the second),
 * `points` where it failed, `edges` the
 * boundary edges left without a partner, `faceA`/`faceB` indices into the two
 * face lists where one is known.
 */
export function solidBoolean(solidA, solidB, operation, opts = {}) {
  const unit = modelUnit(solidA, solidB), from = modelShift(solidA, solidB), flush = opts.flush ?? DOCUMENT_TOLERANCE;
  const weld = weldReach(flush, unit);
  if (unit === 1 && !from) return booleanInFrame(solidA, solidB, operation, { ...opts, flush, weld });
  const a = frameSolid(solidA, unit, from), b = frameSolid(solidB, unit, from);
  const r = booleanInFrame(a.solid, b.solid, operation, { ...opts, weld, flush: flush / unit, plane: planeReach(flush, unit), sweep: opts.sweep?.raw, ...(opts.dedupeTolerance == null ? {} : { dedupeTolerance: opts.dedupeTolerance / unit }) });
  const out = (p) => framePoint(p, unit, from);
  if (!r.ok) {
    return {
      ...r,
      place: r.place && { ...r.place, points: r.place.points.map(out), edges: unframeEdges(r.place.edges, unit, from) },
      ...(r.closestApproach == null ? {} : { closestApproach: r.closestApproach * unit, reason: r.reason.replace(`${r.closestApproach.toPrecision(3)}mm`, `${(r.closestApproach * unit).toPrecision(3)}mm`) }),
      ...(r.nakedEdgePoints ? { nakedEdgePoints: unframeEdges(r.nakedEdgePoints, unit, from) } : {}),
      ...(r.nudged == null ? {} : { nudged: r.nudged * unit }),
    };
  }
  if (r.empty) return { ...r, ...(r.nudged == null ? {} : { nudged: r.nudged * unit }) };
  const fragments = unframeFaces(r.fragments, unit, [a.homes, b.homes], from);
  const placed = new Map(r.fragments.map((f, i) => [f.srf, fragments[i].srf])); // the solid's faces stand on the fragments' surfaces
  return {
    ...r, solid: unframeBrep(r.solid, unit, from, [a.homes, b.homes, placed]), fragments, points: r.points.map(out), volume: r.volume * unit ** 3, maxWeld: r.maxWeld * unit,
    ...(r.nudged == null ? {} : { nudged: r.nudged * unit }),
  };
}

function booleanInFrame(solidA, solidB, operation, opts) {
  const reach = opts.flush;
  if (reach > 0) {
    // Kept beside the curves: a second operation on the pair asks for the same move.
    const near = opts.sweep?.flushed !== undefined ? opts.sweep.flushed : flushed(solidA, solidB, reach, opts.plane);
    if (opts.sweep) opts.sweep.flushed = near;
    if (near) {
      near.sweep ??= sweepFaces(near.A, near.B, opts);
      const r = solved(near.A, near.B, operation, near.sweep, opts);
      if (r.ok || saysHowTheyStand(r, near)) return { ...r, nudged: near.by };
    }
  }
  return solved(solidA, solidB, operation, opts.sweep ?? sweepFaces(solidA, solidB, opts), opts);
}

// A refusal that is about the two shapes and not about the solving of them. Two
// that only touch along a line do not sew when joined; their intersection says so.
function saysHowTheyStand(r, near) {
  if (['touch', 'apart', 'inside', 'same'].includes(r.place.kind)) return true;
  return r.place.kind === 'sew' && solveBoolean(near.A, near.B, 'intersect', near.sweep).place?.kind === 'touch';
}

// As swept; where that leaves pieces nobody can place or faces that do not close,
// once more the careful way: of a curve that ran beside a flush outline only the part
// that leaves it, and a curve's end allowed the healing of the rim it stops at. Both
// are judged by the same closure and volume.
function solved(solidA, solidB, operation, sweep, opts) {
  const r = solveBoolean(solidA, solidB, operation, sweep, opts.apart);
  if (r.ok || !['side', 'sew'].includes(r.place.kind)) return r;
  if (!sweep.second) { sweep.second = sweepFaces(solidA, solidB, { ...opts, partial: true }); sweep.second.ready.rim = RIM_REACH; }
  const again = solveBoolean(solidA, solidB, operation, sweep.second, opts.apart);
  if (again.ok || !(sweep.ready.a.keeps || sweep.ready.b.keeps)) return again.ok ? again : r;
  // An edge kept as its two faces share it runs a hair off one of them, and a cut that
  // close leaves a sliver between: once more with every edge on its own surface.
  if (!sweep.follow) { sweep.follow = sweepFaces(solidA, solidB, { ...opts, partial: true, follow: true }); sweep.follow.ready.rim = RIM_REACH; }
  const own = solveBoolean(solidA, solidB, operation, sweep.follow, opts.apart);
  return own.ok ? own : r;
}

function solveBoolean(solidA, solidB, operation, sweep, apart = false) {
  const place = (kind, o = {}) => ({ kind, points: [], edges: [], faceA: null, faceB: null, ...o });
  const refuse = (reason, at, extra = {}) => ({ ok: false, reason, place: at, curveCount: sweep.curves.length, ...extra });

  // Every fragment discarded: a difference's first solid lies in its second, or two
  // solids to be intersected share surface and no volume.
  function nothingLeft() {
    if (operation === 'difference') {
      if (regions.b.has('outside')) return refuse('the first lies wholly inside the second, so nothing would be left; pick them the other way round', place('inside'));
      // A shape less itself is answered: nothing.
      return {
        ok: true, empty: true, reason: 'both are the same shape, so nothing is left', place: place('same'),
        solid: null, fragments: [], lumps: [], loopOwner: [], stats: null, verdict: null, points: [], maxWeld: 0, keptCount: 0, volume: 0, curveCount: sweep.curves.length, loopSearchProven: sweep.proven,
      };
    }
    const near = nearestApproach(sweep), flat = sweep.flush[0];
    const points = near.points.length ? near.points : sweep.flush.map((f) => f.point).filter(Boolean);
    return refuse('they only touch; nothing overlaps — overlap them', place('touch', { points, faceA: near.faceA ?? flat?.faceA ?? null, faceB: near.faceB ?? flat?.faceB ?? null }), { closestApproach: 0 });
  }

  if (sweep.refusals.length) {
    const r = sweep.refusals[0];
    return refuse(`${WHY[r.kind] ?? r.reason} — ${r.reason}`, place(r.kind, { points: sweep.refusals.map((x) => x.point).filter(Boolean), faceA: r.faceA, faceB: r.faceB }));
  }
  const classify = classifierFor(solidA, solidB, sweep);
  if (!sweep.curves.length && !sweep.flush.length) {
    // No cut at all: one solid holds the other, or they are apart.
    const whole = (s, other) => s.faces.map((f) => classifierFor(s, other, { flush: [] })('a', 0, f.srf, { outer: f.trimLoop ?? domainCorners(f.srf), holes: f.trimHoles || [] }));
    // Bodies whose boxes stand clear of each other have every face outside.
    const clear = boxGap(boxOf(solidA), boxOf(solidB)) > 0 ? [{ region: 'outside' }] : null;
    const a = clear ?? whole(solidA, solidB), b = clear ?? whole(solidB, solidA);
    const bad = [...a, ...b].find((x) => x.straddles || !x.region);
    if (bad) return refuse(`no curve was found between them, yet ${bad.reason}`, place('side', { points: bad.point ? [bad.point] : [] }));
    if (a.every((x) => x.region === 'outside') && b.every((x) => x.region === 'outside') && !(operation === 'union' && apart)) {
      const near = approachInFrame(sweep);
      const at = place(sweep.contacts.length ? 'touch' : 'apart', { points: near.points, faceA: near.faceA ?? null, faceB: near.faceB ?? null });
      return refuse(sweep.contacts.length ? 'they only touch; nothing overlaps' : `no shared intersection — they are apart${near.distance != null ? ` by ${near.distance.toPrecision(3)}mm` : ''} and have to overlap`, at, { closestApproach: near.distance });
    }
  }

  const named = (side, faceIndex) => ({ faceA: side === 'a' ? faceIndex : null, faceB: side === 'b' ? faceIndex : null });
  for (const [side, open] of [['first', sweep.ready.a.naked], ['second', sweep.ready.b.naked]]) {
    if (open.length) return refuse(`the ${side} solid is not closed: ${open.length} of its edges have a face on one side only`, place('open', { edges: open }));
  }
  const cut = sweep.cut ?? (sweep.cut = cutSolids(sweep.ready, sweep.curves, sweep.contacts.filter((c) => c.kind === 'crossing').map((c) => c.point)));
  if (!cut.ok) return refuse(`${cut.side.toUpperCase()} face ${cut.faceIndex}: could not be split — ${cut.reason}`, place('side', { points: cut.point ? [cut.point] : [], ...named(cut.side, cut.faceIndex) }));

  const rule = KEEP[operation], kept = [], regions = { a: new Set(), b: new Set() };
  for (const [side, solid, faces] of [['a', solidA, cut.facesA], ['b', solidB, cut.facesB]]) for (const face of faces) {
    const out = outwardSense(solid, face.index);
    for (const [k, fr] of face.fragments.entries()) {
      const at = fr.where ?? (fr.where = classify(side, face.index, fr.srf, fr));
      if (!at.region) return refuse(`${side.toUpperCase()} face ${face.index}: fragment ${k} could not be classified — ${at.reason}`, place('side', { points: at.point ? [at.point] : [], ...named(side, face.index) }));
      regions[side].add(at.region);
      if (!rule[side].includes(at.region)) continue;
      if (!out) return refuse(`${side.toUpperCase()} face ${face.index}: which way it faces could not be told`, place('side', named(side, face.index)));
      kept.push({ ...fr, side, faceIndex: face.index, sense: side === 'b' ? out * rule.turn : out });
    }
  }
  if (!kept.length) return nothingLeft();

  const box = boxOf(solidA), size = length(sub(box.hi, box.lo));
  const merged = sweep.flush.length || sweep.level.length ? joinFlush(kept, sweep, cut.nodes, size) : kept;
  let fragments = thinStraight(merged, cut.nodes, size);
  let built = buildFrom(fragments, cut.nodes);
  if (!built.ok && fragments !== merged) { fragments = merged; built = buildFrom(merged, cut.nodes); }
  if (!built.ok && fragments !== kept) { fragments = kept; built = buildFrom(kept, cut.nodes); }
  if (!built.ok) {
    const tries = merged === kept ? [kept] : [merged, kept];
    for (const reach of STITCH_REACH.map((x) => Math.min(x, cut.nodes.most))) for (const from of tries) {
      if (built.ok) break;
      const whole = stitched(from, cut.nodes, reach), again = whole ? buildFrom(whole, cut.nodes) : null;
      if (again?.ok) { fragments = whole; built = again; }
    }
  }
  if (!built.ok) {
    const { res } = built, verdict = brepVerdict(res);
    const edges = res.nakedEdgePoints ?? (res.nonManifold || []).map((e) => [res.points[e.a], res.points[e.b]]);
    return refuse(`the kept fragments do not sew into a closed solid — ${verdict}`, place('sew', { edges }), { verdict, stats: res.stats ?? null, nakedEdgePoints: res.nakedEdgePoints ?? null });
  }
  // Whatever was joined on the way, no face may stand further from a corner it names
  // than the document can tell.
  const held = heldWithin(fragments, cut.nodes.points);
  if (!(held <= cut.nodes.widest * (1 + 1e-9))) return refuse('the kept faces only meet across more than the document tolerance', place('sew'), { stats: built.res.stats });
  const m = measureKept(fragments);
  // Two that share no more than a skin under the tolerance only touch.
  if (operation === 'intersect' && !(m.open <= OPEN_LIMIT && m.volume > 0) && withinSkin(fragments, cut.nodes)) return nothingLeft();
  if (!(m.open <= OPEN_LIMIT) || !(m.volume > 0)) {
    return refuse('the kept faces join at their edges but do not enclose one space', place('sew'), { stats: built.res.stats });
  }
  return {
    ok: true, solid: built.res.solid, fragments, lumps: lumpsOf(fragments, cut.nodes.points), loopOwner: built.loopOwner, stats: built.res.stats, verdict: brepVerdict(built.res),
    points: cut.nodes.points, maxWeld: Math.max(cut.nodes.applied, held), keptCount: fragments.length, volume: m.volume, curveCount: sweep.curves.length, loopSearchProven: sweep.proven,
  };
}

function unframeSewn(r, unit, homes) {
  if (unit === 1) return r;
  if (!r.ok) return r.edges ? { ...r, edges: unframeEdges(r.edges, unit) } : r;
  const fragments = unframeFaces(r.fragments, unit, homes);
  const placed = new Map(r.fragments.map((f, i) => [f.srf, fragments[i].srf]));
  return { ...r, solid: unframeBrep(r.solid, unit, null, [homes, placed]), fragments, volume: r.volume * unit ** 3, maxWeld: r.maxWeld * unit };
}

export function closeFaces(list, out = null, opts = {}) {
  const body = { faces: list }, unit = modelUnit(body), f = frameSolid(body, unit);
  // An outline the caller drew by node is in model units, so a framed list is outlined again.
  return unframeSewn(closeInFrame(f.solid.faces, unit === 1 ? out : null, weldReach(opts.flush, unit)), unit, f.homes);
}

/**
 * A solid as a Boolean takes it from a file. Where its outlines do not sew as they
 * stand but do once brought together (sewSolid's `mend`), each face carries the
 * brought-together outline. Where they only sew across tolerant edges (`tolerant`),
 * the solid also carries `flush`, the distance that took, for the Boolean to work
 * at. Otherwise it comes back as it was.
 */
export function mendedOperand(solid, flush) {
  const unit = modelUnit(solid), f = frameSolid(solid, unit), most = givenReach(flush, unit);
  if (most == null || sewInFrame(f.solid, most).ok) return solid;
  const mended = bringTogether(f.solid.faces, MEND_REACH * most, most);
  const outlined = () => ({ ...solid, faces: solid.faces.map((face, i) => ({ ...face, trimLoop: mended[i].trimLoop, trimHoles: mended[i].trimHoles })) });
  if (mended && sewInFrame({ ...f.solid, faces: mended }, most).ok) return outlined();
  const sewn = sewSolid(solid, { flush, mend: true, tolerant: true });
  if (!sewn.ok || !sewn.tolerant) return solid;
  const far = Math.max(sewn.tolerant, ...solid.faces.map((face) => face.reach ?? 0)) * flush;
  return { ...(sewn.mended && mended ? outlined() : solid), flush: far };
}

export function bodyVolume(solid, opts = {}) {
  const unit = modelUnit(solid), r = volumeInFrame(frameSolid(solid, unit).solid, { ...opts, weld: givenReach(opts.flush, unit) });
  return r.volume == null ? r : { ...r, volume: r.volume * unit ** 3 };
}

/** How many tolerances off a file's outlines may stop and still be brought to the edge. */
export const MEND_REACH = 10;
/** The widest gap, in tolerances, an edge may be sewn across. */
export const TOLERANT_REACH = 5;
const lengthWords = (x) => String(+x.toPrecision(2));
function sizeOf(solid) {
  const all = solid.faces.flatMap((f) => f.srf.ctrlNet.flat());
  return Math.hypot(...[0, 1, 2].map((k) => all.reduce((m, p) => Math.max(m, p[k]), -Infinity) - all.reduce((m, p) => Math.min(m, p[k]), Infinity)));
}

/**
 * Sewn with no two places further apart than `opts.flush` made one. With
 * `opts.mend`, outlines that do not close are first brought together along their
 * surfaces, from up to MEND_REACH times `flush`; `mended` says that was needed.
 * With `opts.tolerant`, what still stays open is sewn across the smallest step of
 * 2 or TOLERANT_REACH times `flush` that closes it, and `gaps` ({ over, widest, at:
 * [{ p, gap }] }) lists where that left a face further than `flush` from its edge. A face may carry
 * `reach`, in multiples of `flush`: how far its file says its edges stand off, sewn across as far.
 * Edges further apart than TOLERANT_REACH times `flush`, or their faces' reach, stay open; the
 * refusal then carries `gap`. A refusal carries `open`, the edges open on the faces as given.
 * To bound a retry: `budgetMs` starts no further step past that long, `fewerThan` tries nothing
 * more where the faces as given leave no fewer edges open than that, `narrow: false` leaves
 * out the narrower steps after the widest has failed, and `probe` asks only whether it closes,
 * so the first step that closes it is the answer.
 */
export function sewSolid(solid, opts = {}) {
  const unit = modelUnit(solid), f = frameSolid(solid, unit), most = givenReach(opts.flush, unit);
  const until = opts.budgetMs == null ? Infinity : performance.now() + opts.budgetMs;
  let r = sewInFrame(f.solid, most), mended = null;
  // How many edges stand open on the faces as given; null where they fail otherwise.
  const open = r.ok || !r.edges ? null : r.edges.length;
  // Given edges to beat, faces that leave no fewer open are not worth another try.
  const beaten = !r.ok && opts.fewerThan != null && open != null && open >= opts.fewerThan;
  if (!r.ok && !beaten && opts.mend && most != null) {
    mended = bringTogether(f.solid.faces, MEND_REACH * most, most);
    const again = mended && sewInFrame({ ...f.solid, faces: mended }, most);
    if (again?.ok) r = { ...again, mended: true };
  }
  if (!r.ok && !beaten && opts.tolerant && most != null) {
    let widest = null;
    // { ok answer } or { left: edges the step left open, null where it failed otherwise }
    const at = (k) => {
      let left = null;
      for (const faces of [f.solid.faces, mended]) {
        if (!faces || performance.now() > until) continue;
        const wide = sewInFrame({ ...f.solid, faces }, k * most * (1 + 1e-9), most);
        if (wide.ok) return { ok: { ...wide, tolerant: k, mended: faces === mended } };
        if (faces !== f.solid.faces) continue;
        left = wide.out ? wide.edges.length : null;
        if (wide.out && k === TOLERANT_REACH) widest = wide;
      }
      return { left };
    };
    // Twice over before the widest step, which can run two corners of a small feature together.
    const top = at(TOLERANT_REACH);
    let close = top.ok;
    if (close) { if (!opts.probe) close = at(2).ok ?? close; }
    // Where the widest does not close it, a narrower one can only where the widest
    // ran corners together: it got further than the faces as given, and left no more
    // than an edge a face. Each narrower step goes on only while it gets further still.
    else if (opts.narrow !== false && (top.left == null || (top.left <= f.solid.faces.length && top.left < (open ?? Infinity)))) {
      const two = at(2);
      close = two.ok ?? (two.left == null || top.left == null || two.left < top.left ? at(1).ok : undefined);
    }
    if (close) r = close;
    else {
      const gap = widest ? openGap(widest.out, sizeOf(f.solid)) * unit : 0;
      if (gap > TOLERANT_REACH * opts.flush) r = { ...r, gap, reason: `edges ${lengthWords(gap)} mm apart; the file's tolerance is ${lengthWords(opts.flush)}` };
    }
  }
  const { out: _, ...sewn } = r;
  const out = unframeSewn(sewn, unit, f.homes);
  if (!out.ok) out.open = open;
  if (out.gaps) out.gaps = { over: out.gaps.over * unit, widest: out.gaps.widest * unit, at: out.gaps.at.map((g) => ({ p: framePoint(g.p, unit), gap: g.gap * unit })) };
  return out;
}

export function outlineBody(solid, opts = {}) {
  const unit = modelUnit(solid), f = frameSolid(solid, unit), r = outlineBodyInFrame(f.solid, givenReach(opts.flush, unit));
  if (unit === 1 || !r.ok) return r;
  const out = (p) => framePoint(p, unit), { body } = r;
  return {
    ...r, body: {
      surfaces: body.surfaces.map((s) => f.homes.get(s) ?? scaleSurface(s, unit)),
      vertices: body.vertices.map(out),
      edges: body.edges.map((e) => ({ ...e, curve: { ...e.curve, ctrlPts: e.curve.ctrlPts.map((p) => [...out(p), p[3]]) } })),
      faces: body.faces.map((face) => ({ ...face, loops: face.loops.map((l) => ({ ...l, trims: l.trims.map((t) => (t.point ? { ...t, point: out(t.point) } : t)) })) })),
    },
  };
}

/** How far apart the two solids of a `sweepSolids` result are: { distance, points, faceA, faceB }. */
export function nearestApproach(sweep) {
  if (!sweep.raw) return approachInFrame(sweep);
  const r = approachInFrame(sweep.raw);
  return { ...r, distance: r.distance == null ? r.distance : r.distance * sweep.unit, points: r.points.map((p) => framePoint(p, sweep.unit, sweep.from)) };
}

/**
 * Faces already cut to each other, sewn into one solid: `list` is [{ srf, outer,
 * holes, sense }] with `outer` null for a whole surface, and `out` their outlines
 * when the caller has them by node. The same proof as a boolean's answer.
 */
export function closeInFrame(list, out = null, most, over = null) {
  if (!out) out = outlineSolid({ faces: list.map((f) => ({ srf: f.srf, trimLoop: f.outer ?? null, trimHoles: f.holes || [] })) });
  if (out.naked.length) return { ok: false, reason: `${out.naked.length} edges have a face on one side only`, edges: out.naked };
  const cut = wholeFragments(out);
  if (!cut.ok) return { ok: false, reason: cut.reason };
  const fragments = cut.fragments.map((f) => ({ ...f, sense: list[f.faceIndex].sense })), built = buildFrom(fragments, out.nodes);
  if (!built.ok) return { ok: false, reason: `the faces do not sew into a closed solid — ${brepVerdict(built.res)}`, edges: built.res.nakedEdgePoints ?? [] };
  const held = heldWithin(fragments, out.nodes.points);
  if (!(held <= out.nodes.widest * (1 + 1e-9))) return { ok: false, reason: 'the faces only meet across more than the document tolerance' };
  const m = measureKept(fragments);
  if (!(m.open <= OPEN_LIMIT) || !(m.volume > 0)) return { ok: false, reason: 'the faces join at their edges but do not enclose one space' };
  return { ok: true, solid: built.res.solid, fragments, loopOwner: built.loopOwner, stats: built.res.stats, verdict: brepVerdict(built.res), volume: m.volume, maxWeld: Math.max(out.nodes.applied, held), ...(over == null ? {} : { gaps: { over, widest: Math.max(out.nodes.applied, held), at: cornersOver(fragments, out.nodes.points, over) } }) };
}

/**
 * The volume a closed solid holds, on its trimmed surfaces: { volume }, or
 * { volume: null, reason } when it is open or its faces do not close. A cavity's
 * own shell takes away. `opts.closed` says the caller has proved it closed, so an
 * edge two faces meet along only loosely does not count against it.
 */
function volumeInFrame(solid, opts) {
  const out = outlineSolid(solid, opts.weld);
  if (out.naked.length && !opts.closed) return { volume: null, reason: `${out.naked.length} edges have a face on one side only` };
  const lone = solid.faces.length === 1, turn = orientFaces(out, (i) => (lone ? 1 : outwardSense(solid, i)));
  if (!turn.ok) return { volume: null, reason: turn.reason };
  const m = measureKept(out.faces.map((f) => ({ srf: f.srf, outer: f.trimmed ? f.loops[0].map((c) => c.uv) : null, holes: f.loops.slice(1).map((l) => l.map((c) => c.uv)), sense: turn.sense[f.index] })));
  const volume = lone ? Math.abs(m.volume) : m.volume;
  if (!(m.open <= OPEN_LIMIT) || !(volume > 0)) return { volume: null, reason: 'its faces join at their edges but do not enclose one space' };
  return { volume };
}

// The widest distance between an open edge and the open edge of another face that
// runs beside it; 0 where the open edges have no such mate (a face is missing).
function openGap(out, size) {
  const open = out.naked.map((n) => { const [a, b] = n, d = sub(b, a), l = length(d); return l > 0 ? { f: n.face, a, d, l, mid: add(a, scale(d, 0.5)) } : null; }).filter(Boolean);
  let worst = 0;
  for (const s of open) {
    let near = Infinity;
    for (const t of open) {
      if (t.f === s.f || Math.abs(dot(s.d, t.d)) < 0.9 * s.l * t.l) continue;
      const u = Math.max(0, Math.min(1, dot(sub(s.mid, t.a), t.d) / (t.l * t.l)));
      near = Math.min(near, length(sub(s.mid, add(t.a, scale(t.d, u)))));
    }
    if (near < 0.1 * size && near > worst) worst = near;
  }
  return worst;
}

/** Faces that already meet all round, drawn either way out, sewn and proved as `closeFaces` does. */
function sewInFrame(solid, most, over) {
  const out = outlineSolid(solid, most, over != null, over);
  if (out.naked.length) return { ok: false, reason: `${out.naked.length} edges have a face on one side only`, edges: out.naked, out };
  const turn = orientFaces(out, (i) => outwardSense(solid, i));
  if (!turn.ok) return turn;
  return closeInFrame(solid.faces.map((f, i) => ({ srf: f.srf, sense: turn.sense[i] })), out, most, over);
}

/**
 * A closed solid as a body of shared edges, for a mesher: each edge the straight
 * steps between the nodes both its faces hold, with the same steps in each face's
 * (u,v). { ok, body: { surfaces, vertices, edges, faces } } or { ok: false, reason }.
 * `body` is what `tessellateBrep` takes; `reversed` marks a face that looks inward.
 */
function outlineBodyInFrame(solid, most) {
  const out = outlineSolid(solid, most), { nodes } = out;
  if (out.naked.length) return { ok: false, reason: `${out.naked.length} edges have a face on one side only` };
  const lone = solid.faces.length === 1, turn = orientFaces(out, (i) => (lone ? 1 : outwardSense(solid, i)));
  if (!turn.ok) return { ok: false, reason: turn.reason };
  const sense = lone && !(measureKept([{ srf: solid.faces[0].srf, outer: solid.faces[0].trimLoop ?? null, holes: solid.faces[0].trimHoles ?? [], sense: 1 }]).volume > 0) ? [-1] : turn.sense;
  const rootOf = (c) => nodes.root(c.id);
  // Where an edge ends: a node with other than two ways on, or where the pair of faces changes.
  const ways = new Map();
  for (const [k, u] of turn.uses) {
    const label = u.map((x) => x.f.index).sort((x, y) => x - y).join('|');
    for (const r of k.split('|').map(Number)) { if (!ways.has(r)) ways.set(r, []); ways.get(r).push(label); }
  }
  const through = (r) => { const w = ways.get(r); return w.length === 2 && w[0] === w[1]; };
  const line = (points) => ({ degree: 1, knots: [0, ...points.map((_, i) => i), points.length - 1], ctrlPts: points });
  const body = { surfaces: [], vertices: [], edges: [], faces: [] }, vertexOf = new Map(), edgeAt = new Map();
  const vertex = (r) => { if (!vertexOf.has(r)) vertexOf.set(r, body.vertices.push(nodes.points[r].slice()) - 1); return vertexOf.get(r); };
  // Every face ends its run where one of them stands still at a pole, and a ring
  // with no corner starts at one node, whichever face comes to it first.
  const starts = new Set();
  const chains = [];
  for (const f of out.faces) for (const l of f.loops) {
    const n = l.length, R = l.map(rootOf), steps = [];
    for (let i = 0; i < n; i++) steps.push(R[i] === R[(i + 1) % n] ? 'point' : turn.key(R[i], R[(i + 1) % n]));
    steps.forEach((s, i) => { if (s === 'point') starts.add(R[i]); });
    chains.push({ f, l, n, R, steps });
  }
  const ends = (r) => starts.has(r) || !through(r);
  for (const c of chains) if (!c.R.some((r, i) => c.steps[i] === 'point' || ends(r))) starts.add(c.R[0]);
  for (const f of out.faces) {
    const loops = [];
    for (const c of chains) {
      if (c.f !== f) continue;
      const { l, n, R, steps } = c, trims = [];
      const cut = (i) => steps[i] === 'point' || steps[(i - 1 + n) % n] === 'point' || ends(R[i]);
      const from = R.findIndex((_, i) => cut(i));
      if (from < 0) return { ok: false, reason: 'an outline has no place to start' };
      for (let j = 0; j < n;) {
        const s = (from + j) % n;
        let e = 1; while (j + e < n && !cut((s + e) % n)) e++;
        const run = Array.from({ length: e + 1 }, (_, k) => l[(s + k) % n]);
        const uv = run.map((p) => [p.uv[0], p.uv[1], 0, 1]);
        j += e;
        if (steps[s] === 'point') {
          if (Math.hypot(uv[0][0] - uv[1][0], uv[0][1] - uv[1][1]) <= 1e-9) continue;
          // One pole is one trim, however many points the outline has along it.
          const last = trims[trims.length - 1], v = vertex(R[s]);
          if (last && last.singular && last.vertex === v) last.curve = line([last.curve.ctrlPts[0], uv[1]]);
          else trims.push({ singular: true, vertex: v, point: nodes.points[R[s]].slice(), curve: line(uv) });
          continue;
        }
        const ids = run.map(rootOf), had = edgeAt.get(steps[s]);
        let edgeIndex = had ? had.edge : -1;
        if (!had) {
          edgeIndex = body.edges.push({ curve: line(ids.map((r) => [...nodes.points[r], 1])), vertices: [vertex(ids[0]), vertex(ids[e])], count: e }) - 1;
          for (let k = 0; k < e; k++) edgeAt.set(turn.key(ids[k], ids[k + 1]), { edge: edgeIndex, a: ids[k] });
        } else if (body.edges[edgeIndex].count !== e) return { ok: false, reason: 'two faces break one edge in different places' };
        trims.push({ edgeIndex, reversed: !!had && had.a !== ids[0], sameParameter: true, curve: line(uv) });
      }
      if (!trims.some((t) => !t.singular)) continue;
      while (trims.length > 1 && trims[0].singular && trims[trims.length - 1].singular && trims[0].vertex === trims[trims.length - 1].vertex) {
        const t = trims.pop(); trims[0].curve = line([t.curve.ctrlPts[0], trims[0].curve.ctrlPts[trims[0].curve.ctrlPts.length - 1]]);
      }
      loops.push({ loopType: l === f.loops[0] ? 'outer' : 'inner', trims });
    }
    body.faces.push({ surfaceIndex: body.surfaces.push(f.srf) - 1, reversed: sense[f.index] < 0, loops });
  }
  return { ok: true, body };
}

function domainCorners(srf) {
  const a = srf.knotsU[0], b = srf.knotsU[srf.knotsU.length - 1], c = srf.knotsV[0], d = srf.knotsV[srf.knotsV.length - 1];
  return [[a, c], [b, c], [b, d], [a, d]];
}

// How far apart two solids that do not meet are, over the face pairs whose boxes
// meet and the closest pair whose boxes do not: a grid of points on one face
// against the other, then back and forth between the two until they settle.
function approachInFrame(sweep) {
  if (sweep.contacts.length) return { distance: 0, points: sweep.contacts.map((c) => c.point), faceA: sweep.contacts[0].faceA, faceB: sweep.contacts[0].faceB };
  let best = null;
  for (const { i, j } of [...(sweep.close || []), ...(sweep.nearest ? [sweep.nearest] : [])]) {
    const fa = sweep.facesA[i], fb = sweep.facesB[j], s = fa.srf;
    const u0 = s.knotsU[0], u1 = s.knotsU[s.knotsU.length - 1], v0 = s.knotsV[0], v1 = s.knotsV[s.knotsV.length - 1];
    for (let a = 0; a <= 8; a++) for (let b = 0; b <= 8; b++) {
      const u = u0 + (u1 - u0) * a / 8, v = v0 + (v1 - v0) * b / 8;
      if (!faceContainsUV(fa, u, v)) continue;
      const p = surfacePoint(s, u, v), c = closestPointOnSurface(fb.srf, p);
      if ((!best || c.distance < best.distance) && faceContainsUV(fb, c.u, c.v)) best = { distance: c.distance, points: [p, surfacePoint(fb.srf, c.u, c.v)], fa, fb, i, j };
    }
  }
  if (!best) return { distance: null, points: [] };
  for (let k = 0; k < 20; k++) {
    const x = closestPointOnSurface(best.fa.srf, best.points[1]), p = surfacePoint(best.fa.srf, x.u, x.v), y = closestPointOnSurface(best.fb.srf, p), q = surfacePoint(best.fb.srf, y.u, y.v);
    const d = length(sub(p, q));
    if (!(d < best.distance - 1e-9) || !faceContainsUV(best.fa, x.u, x.v) || !faceContainsUV(best.fb, y.u, y.v)) break;
    best.distance = d; best.points = [p, q];
  }
  return { distance: best.distance, points: best.points, faceA: best.i, faceB: best.j };
}
