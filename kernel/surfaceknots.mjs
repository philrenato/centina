// Knot surgery in one direction of a surface, and the harmonization Match Edge
// needs before a control-row edit means anything.
//
// A control point exists at a specific parameter. Matching one surface's
// boundary row to another's is only meaningful if both edges agree on where
// those parameters fall — otherwise row k of one and row k of the other are
// simply different places, and an edit that looks tidy in the net produces a
// surface nobody asked for. So before any match: bring both to a common domain,
// a common degree, and the union of their knots along the seam.
//
// Every operation here is shape-preserving by construction. Knot insertion
// (Boehm) and degree elevation both add control points without moving the
// surface, so harmonizing is free in geometry and only costs description size:
// the surface evaluates identically afterwards.
//
// A surface direction is just a family of curves: the v direction is the rows
// of the control net, the u direction its columns. So this file is mostly the
// bookkeeping of turning a net into curves and back; the knot operations
// themselves live in knots.mjs.
import { insertKnot, degreeElevateCurve, rescaleCurveDomain } from './knots.mjs';

const KNOT_TOL = 1e-9;

// The rows (dir 'v') or columns (dir 'u') of a surface, as curves.
// Exported under qualified names (`surfaceDirCurves`/`surfaceFromDirCurves`)
// below, because flipseam.mjs runs a per-direction curve operation over a
// surface exactly the way surfaceInsertKnot does and re-deriving this
// bookkeeping there would be a second copy of the net<->curves conversion
// that could drift from this one.
function asCurves(srf, dir) {
  if (dir === 'v') {
    return srf.ctrlNet.map((row) => ({ degree: srf.degV, knots: srf.knotsV.slice(), ctrlPts: row.map((p) => p.slice()) }));
  }
  const nv = srf.ctrlNet[0].length;
  const out = [];
  for (let j = 0; j < nv; j++) {
    out.push({ degree: srf.degU, knots: srf.knotsU.slice(), ctrlPts: srf.ctrlNet.map((r) => r[j].slice()) });
  }
  return out;
}

function fromCurves(srf, dir, curves) {
  if (dir === 'v') {
    return { ...srf, degV: curves[0].degree, knotsV: curves[0].knots.slice(), ctrlNet: curves.map((c) => c.ctrlPts.map((p) => p.slice())) };
  }
  const nu = curves[0].ctrlPts.length;
  const net = [];
  for (let i = 0; i < nu; i++) net.push(curves.map((c) => c.ctrlPts[i].slice()));
  return { ...srf, degU: curves[0].degree, knotsU: curves[0].knots.slice(), ctrlNet: net };
}

export function surfaceDirCurves(srf, dir) { return asCurves(srf, dir); }
export function surfaceFromDirCurves(srf, dir, curves) { return fromCurves(srf, dir, curves); }

export function surfaceInsertKnot(srf, dir, u, r = 1) {
  return fromCurves(srf, dir, asCurves(srf, dir).map((c) => insertKnot(c, u, r)));
}

// Move the seam of a closed direction. A clamped curve whose two ends coincide
// has its seam at the domain ends; a feature that straddles that seam cannot be
// written as one parameter interval. Inserting the knot t to multiplicity
// `degree` makes the control point at t the curve point C(t) and decouples the
// two halves (a knot of multiplicity p is C0 and each side depends only on its
// own control points). The halves are then swapped: [t,b] first, [a,t] after it
// shifted by the period, joined at C(b) = C(a) by a knot of multiplicity p, and
// both ends re-clamped to p+1. Only the representation changes: the curve
// evaluates identically at every parameter, shifted by the period past b.
// Returns null when the curve is not closed (first and last point differ), when
// t is not strictly inside the domain, or when t already carries more than p
// knots. The result's domain is [t, t + (b - a)].
function moveSeamOfCurve(crv, t) {
  const p = crv.degree;
  const a = crv.knots[0], b = crv.knots[crv.knots.length - 1];
  const period = b - a;
  const first = crv.ctrlPts[0], last = crv.ctrlPts[crv.ctrlPts.length - 1];
  const scale = Math.max(1, Math.abs(first[0]), Math.abs(first[1]), Math.abs(first[2]));
  if (Math.hypot(first[0] - last[0], first[1] - last[1], first[2] - last[2]) > 1e-9 * scale) return null;
  for (const k of crv.knots) if (Math.abs(k - t) < KNOT_TOL) t = k; // use the knot already there, never a hair beside it
  if (!(t > a + KNOT_TOL && t < b - KNOT_TOL)) return null;
  let have = 0;
  for (const k of crv.knots) if (k === t) have++;
  if (have > p) return null;
  const c = insertKnot(crv, t, p - have);
  const U = c.knots, P = c.ctrlPts;
  const s = U.indexOf(t); // the p copies of t sit at s .. s+p-1, and P[s-1] is C(t)
  const k = s - 1;
  const knots = [];
  for (let i = 0; i <= p; i++) knots.push(t);
  for (let i = s + p; i <= U.length - p - 2; i++) knots.push(U[i]);
  for (let i = 0; i < p; i++) knots.push(b);
  for (let i = p + 1; i <= s - 1; i++) knots.push(U[i] + period);
  for (let i = 0; i <= p; i++) knots.push(t + period);
  const ctrlPts = [];
  for (let i = k; i < P.length; i++) ctrlPts.push(P[i].slice());
  for (let i = 1; i <= k; i++) ctrlPts.push(P[i].slice());
  return { degree: p, knots, ctrlPts };
}

// The surface with its seam in direction `dir` moved to parameter t, or null
// when that direction is not a clamped closed curve at t (see moveSeamOfCurve).
export function surfaceMoveSeam(srf, dir, t) {
  const moved = asCurves(srf, dir).map((c) => moveSeamOfCurve(c, t));
  if (moved.some((c) => !c)) return null;
  return fromCurves(srf, dir, moved);
}

// The parameter, inside the domain [lo, hi) of a closed direction, in the middle
// of the widest stretch that no range occupies; null when the ranges together
// cover the whole period (within a hair). `ranges` are unwrapped [min, max]
// pairs, one per loop.
export function seamClearanceParam(ranges, lo, hi) {
  const period = hi - lo;
  const spans = [];
  for (const [min, max] of ranges) {
    if (max - min >= period * (1 - 1e-6)) return null; // a full-period loop occupies every parameter
    const a = lo + ((((min - lo) % period) + period) % period);
    const b = a + (max - min);
    spans.push([a, Math.min(b, hi)]);
    if (b > hi) spans.push([lo, b - period]);
  }
  spans.sort((x, y) => x[0] - y[0]);
  let best = -1, mid = null, reach = lo;
  for (const [a, b] of spans) {
    if (a - reach > best) { best = a - reach; mid = (a + reach) / 2; }
    if (b > reach) reach = b;
  }
  if (hi - reach > best) { best = hi - reach; mid = (hi + reach) / 2; }
  return best > period * 1e-3 ? mid : null;
}

function loopRange(loop, axis) {
  let min = Infinity, max = -Infinity;
  for (const p of loop) { if (p[axis] < min) min = p[axis]; if (p[axis] > max) max = p[axis]; }
  return [min, max];
}
// The loop shifted by whole periods so that its range starts inside [lo, hi).
function loopIntoPeriod(loop, axis, lo, period) {
  const shift = period * Math.floor((loopRange(loop, axis)[0] - lo + period * 1e-6) / period);
  return loop.map((p) => { const q = [p[0], p[1]]; q[axis] -= shift; return q; });
}
// The rectangle's border, counter-clockwise, `n` steps to a side.
function rectangleLoop(u0, u1, v0, v1, n) {
  const out = [];
  for (let i = 0; i < n; i++) out.push([u0 + ((u1 - u0) * i) / n, v0]);
  for (let i = 0; i < n; i++) out.push([u1, v0 + ((v1 - v0) * i) / n]);
  for (let i = 0; i < n; i++) out.push([u1 - ((u1 - u0) * i) / n, v1]);
  for (let i = 0; i < n; i++) out.push([u0, v1 - ((v1 - v0) * i) / n]);
  return out;
}
// Cuts every hole that crosses the seam s = lo/hi of `axis` into the outer
// loop, which spans the whole period and therefore runs along the seam on both
// sides. The part of a hole below s = hi becomes a notch in the side at hi, the
// part beyond it (one period back) a notch in the side at lo; both sides break
// at the same parameters, so they still pair as one seam edge. Null when a part
// does not start and end, in order, on a side of the outer loop.
function notchSeam(outer, holes, axis, lo, hi) {
  const period = hi - lo, eps = period * 1e-6, other = 1 - axis;
  const kept = [], chains = [];
  for (const raw of holes) {
    const hole = loopIntoPeriod(raw, axis, lo, period);
    const [min, max] = loopRange(hole, axis);
    if (max - min >= period - eps) return null;
    if (max <= hi + eps) {
      for (const p of hole) p[axis] = Math.min(hi, Math.max(lo, p[axis]));
      kept.push(hole);
      continue;
    }
    // A vertex on the seam line is stepped off it, so every crossing is proper.
    for (const p of hole) if (Math.abs(p[axis] - hi) <= period * 1e-9) p[axis] = hi - period * 1e-9;
    const ring = [];
    for (let i = 0; i < hole.length; i++) {
      const a = hole[i], b = hole[(i + 1) % hole.length];
      ring.push({ p: a, cut: false });
      if ((a[axis] < hi) !== (b[axis] < hi)) {
        const t = (hi - a[axis]) / (b[axis] - a[axis]);
        const q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        q[axis] = hi;
        ring.push({ p: q, cut: true });
      }
    }
    const first = ring.findIndex((r) => r.cut);
    for (let i = 0; i < ring.length;) {
      const pts = [ring[(first + i) % ring.length].p];
      let r;
      do { r = ring[(first + ++i) % ring.length]; pts.push(r.p); } while (!r.cut);
      const beyond = pts[1][axis] > hi;
      chains.push({ side: beyond ? lo : hi, used: false, pts: pts.map((p) => { const q = [p[0], p[1]]; if (beyond) q[axis] -= period; return q; }) });
    }
  }
  if (!chains.length) return { outer, holes: kept };
  const onSide = (p, side) => Math.abs(p[axis] - side) <= eps;
  const start = outer.findIndex((p) => !onSide(p, lo) && !onSide(p, hi));
  if (start < 0) return null;
  const walk = outer.slice(start).concat(outer.slice(0, start));
  const out = [];
  let side = null, reach = 0, sign = 0, notched = false; // the side being walked and how far along it the notches have got
  for (let i = 0; i < walk.length; i++) {
    const a = walk[i], b = walk[(i + 1) % walk.length];
    // a vertex of the side that a notch has already passed is left out
    if (!(notched && side !== null && onSide(a, side) && (a[other] - reach) * sign <= 0)) out.push(a);
    const s = onSide(a, lo) && onSide(b, lo) ? lo : onSide(a, hi) && onSide(b, hi) ? hi : null;
    if (s === null) { side = null; continue; }
    if (side !== s) { side = s; sign = Math.sign(b[other] - a[other]); reach = a[other]; notched = false; }
    for (;;) {
      let next = null;
      for (const c of chains) {
        if (c.used || c.side !== s) continue;
        const at = c.pts[0][other];
        if ((at - reach) * sign > 0 && (b[other] - at) * sign > 0 && (!next || (next.pts[0][other] - at) * sign > 0)) next = c;
      }
      if (!next) break;
      const end = next.pts[next.pts.length - 1][other];
      if ((end - next.pts[0][other]) * sign <= 0) return null;
      next.used = notched = true;
      for (const p of next.pts) out.push(p);
      reach = end;
    }
  }
  return chains.every((c) => c.used) ? { outer: out, holes: kept } : null;
}

// A face whose outer loop spans the whole period of a closed direction while a
// hole crosses that direction's seam: no seam position clears the loops, so the
// boundary itself is re-described. `outer` is counter-clockwise, `holes` are
// clockwise, all as (u,v) polylines continuous across the seam (a hole may run
// outside the domain). `closed` is [closedU, closedV]. An outer loop that is the
// whole rectangle has no boundary of its own on a closed direction, so there the
// seam first moves into a stretch the holes leave free, and they stay holes; a
// seam that cannot move takes the holes into the outer loop as notches. Returns { srf, outer, holes },
// or null when a hole cannot be expressed either way.
export function cutSeamHoles(srf, outer, holes, closed) {
  const dom = (s, a) => { const k = a ? s.knotsV : s.knotsU; return [k[0], k[k.length - 1]]; };
  const crosses = (s, hole, a) => {
    const [lo, hi] = dom(s, a);
    return loopRange(loopIntoPeriod(hole, a, lo, hi - lo), a)[1] > hi + (hi - lo) * 1e-6;
  };
  const isRectangle = (s, loop) => {
    const [u0, u1] = dom(s, 0), [v0, v1] = dom(s, 1);
    const eu = (u1 - u0) * 1e-3, ev = (v1 - v0) * 1e-3;
    let twice = 0;
    loop.forEach(([u, v], i) => { const [x, y] = loop[(i + 1) % loop.length]; twice += (u - u0) * (y - v0) - (x - u0) * (v - v0); });
    return Math.abs(twice) / 2 >= (u1 - u0) * (v1 - v0) * 0.999
      && loop.every(([u, v]) => Math.abs(u - u0) <= eu || Math.abs(u - u1) <= eu || Math.abs(v - v0) <= ev || Math.abs(v - v1) <= ev);
  };
  // A hole that reaches an open side is not expressible wherever the seam goes.
  const clearOfOpenSides = (s, hole) => [0, 1].every((a) => {
    if (closed[a]) return true;
    const [lo, hi] = dom(s, a), [min, max] = loopRange(hole, a);
    return min > lo && max < hi;
  });
  let cur = srf, out = outer, inner = holes;
  if (isRectangle(cur, out) && inner.every((h) => clearOfOpenSides(cur, h))) {
    // One direction is left for notching when its seam cannot move; on a doubly
    // closed face a hole over the corner needs the other one moved first.
    for (const a of [1, 0]) {
      if (!closed[a] || !inner.some((h) => crosses(cur, h, a))) continue;
      const [lo, hi] = dom(cur, a);
      const t = seamClearanceParam(inner.map((h) => loopRange(h, a)), lo, hi);
      const moved = t == null ? null : surfaceMoveSeam(cur, a ? 'v' : 'u', t);
      if (!moved) continue;
      cur = moved;
      inner = inner.map((h) => loopIntoPeriod(h, a, t, hi - lo));
      out = rectangleLoop(...dom(cur, 0), ...dom(cur, 1), Math.max(16, Math.ceil(out.length / 4)));
    }
  }
  for (const a of [0, 1]) {
    if (!closed[a] || !inner.some((h) => crosses(cur, h, a))) continue;
    const [lo, hi] = dom(cur, a);
    const [min, max] = loopRange(out, a);
    if (max - min < (hi - lo) * (1 - 1e-6)) return null;
    const cut = notchSeam(out, inner, a, lo, hi);
    if (!cut) return null;
    out = cut.outer;
    inner = cut.holes;
  }
  return { srf: cur, outer: out, holes: inner };
}

export function surfaceElevateDegree(srf, dir, targetDegree) {
  return fromCurves(srf, dir, asCurves(srf, dir).map((c) => degreeElevateCurve(c, targetDegree)));
}

export function surfaceRescaleDomain(srf, dir, newMin, newMax) {
  return fromCurves(srf, dir, asCurves(srf, dir).map((c) => rescaleCurveDomain(c, newMin, newMax)));
}

export function degreeIn(srf, dir) { return dir === 'v' ? srf.degV : srf.degU; }
export function knotsIn(srf, dir) { return dir === 'v' ? srf.knotsV : srf.knotsU; }
export function countIn(srf, dir) { return dir === 'v' ? srf.ctrlNet[0].length : srf.ctrlNet.length; }

// The interior knots and how many times each appears — the clamped ends are
// structural and never part of a union.
export function interiorKnotMultiplicities(knots, degree) {
  const out = [];
  for (let i = degree + 1; i < knots.length - degree - 1; i++) {
    const k = knots[i];
    const last = out[out.length - 1];
    if (last && Math.abs(last.value - k) <= KNOT_TOL) last.count++;
    else out.push({ value: k, count: 1 });
  }
  return out;
}

// Bring two surfaces to a common description along one direction each: same
// domain, same degree, same knots — and therefore the same control count, which
// is what Match Edge needs.
//
// The domains are reconciled first. A revolve's
// sweep direction runs 0..4 while a hand-built patch runs 0..1; taking the
// union of two knot vectors that do not live on the same interval produces a
// vector that is not a superset of either, and every insertion after it lands
// somewhere arbitrary. Rescaling is an affine reparametrization and moves no
// point on the surface.
export function harmonizeDirections(a, dirA, b, dirB, opts = {}) {
  const degA = degreeIn(a, dirA), degB = degreeIn(b, dirB);
  const kA = knotsIn(a, dirA);
  const domain = [kA[0], kA[kA.length - 1]];
  if (!(domain[1] > domain[0])) return { ok: false, reason: 'the seam direction has an empty parameter domain', a: null, b: null };

  let A = a;
  let B = surfaceRescaleDomain(b, dirB, domain[0], domain[1]);

  const deg = Math.max(degA, degB);
  if (degA < deg) A = surfaceElevateDegree(A, dirA, deg);
  if (degB < deg) B = surfaceElevateDegree(B, dirB, deg);

  // Union of interior knots, by multiplicity. Elevation rewrites them, so this
  // has to be read after it rather than before.
  const mA = interiorKnotMultiplicities(knotsIn(A, dirA), deg);
  const mB = interiorKnotMultiplicities(knotsIn(B, dirB), deg);
  const values = [];
  for (const { value } of [...mA, ...mB]) {
    if (!values.some((v) => Math.abs(v - value) <= KNOT_TOL)) values.push(value);
  }
  values.sort((x, y) => x - y);
  const countAt = (list, value) => (list.find((e) => Math.abs(e.value - value) <= KNOT_TOL) || { count: 0 }).count;
  for (const value of values) {
    const want = Math.max(countAt(mA, value), countAt(mB, value));
    const needA = want - countAt(mA, value);
    const needB = want - countAt(mB, value);
    if (needA > 0) A = surfaceInsertKnot(A, dirA, value, needA);
    if (needB > 0) B = surfaceInsertKnot(B, dirB, value, needB);
  }

  if (countIn(A, dirA) !== countIn(B, dirB)) {
    // The union has done what it can and the two still disagree.
    //
    // Knot insertion is exact: it rewrites a surface's description and moves
    // no point of the surface, so bringing the coarser side up to the
    // finer one costs nothing but a denser net — which a match was going to
    // rewrite anyway. That is what `force` does. It is opt-in rather than
    // assumed, because a denser net changes what the user will be dragging
    // afterwards.
    if (!opts.force) {
      return {
        ok: false,
        reason: `harmonisation did not converge (${countIn(A, dirA)} vs ${countIn(B, dirB)} control points along the seam)`,
        a: null, b: null, forceable: true,
        counts: [countIn(A, dirA), countIn(B, dirB)],
      };
    }
    if (countIn(A, dirA) < countIn(B, dirB)) A = refineToCount(A, dirA, countIn(B, dirB));
    else B = refineToCount(B, dirB, countIn(A, dirA));
    if (countIn(A, dirA) !== countIn(B, dirB)) {
      return { ok: false, reason: `harmonisation could not be forced (${countIn(A, dirA)} vs ${countIn(B, dirB)} control points along the seam)`, a: null, b: null };
    }
  }
  return { ok: true, a: A, b: B, degree: deg, knots: knotsIn(A, dirA).slice(), forced: !!opts.force };
}

// Insert knots into one direction until it carries `target` control points,
// always splitting the widest remaining span. Widest-first keeps the resulting
// net as even as it can be;
// splitting arbitrarily would pile new points into one corner of the seam.
//
// Every insertion is exact — this changes the surface's description and not the
// surface — so the only thing at stake is where the new points sit, not where
// the geometry does.
export function refineToCount(srf, dir, target) {
  let out = srf;
  let guard = 0;
  while (countIn(out, dir) < target && guard++ < 1000) {
    const knots = knotsIn(out, dir);
    const deg = degreeIn(out, dir);
    let bestAt = null, bestWidth = 0;
    for (let i = deg; i < knots.length - deg - 1; i++) {
      const width = knots[i + 1] - knots[i];
      if (width > bestWidth + KNOT_TOL) { bestWidth = width; bestAt = (knots[i] + knots[i + 1]) / 2; }
    }
    if (bestAt === null || !(bestWidth > KNOT_TOL)) break; // nothing left to split
    out = surfaceInsertKnot(out, dir, bestAt, 1);
  }
  return out;
}

// Which direction runs along a given edge — the one that has to be harmonized.
// An edge at constant u is traversed by varying v, and vice versa; getting this
// backwards harmonizes the direction that crosses the seam instead of the one
// that follows it, which changes the wrong control count.
export function seamDirectionFor(edge) {
  if (edge === 'u0' || edge === 'u1') return 'v';
  if (edge === 'v0' || edge === 'v1') return 'u';
  throw new Error(`seamDirectionFor: unknown edge ${edge}`);
}
