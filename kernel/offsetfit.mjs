// Offset and thicken to a tolerance.
//
// offset.mjs moves each control point along the normal at its own Greville
// parameter, which lands the surface short wherever it curves: a 4 mm offset of
// a 10 mm cylinder is off by 0.68 mm. Here the true offset points are
// interpolated instead, in the source surface's own rational basis. A cylinder,
// cone, sphere or torus offsets to a surface that basis already holds, so those
// come back exact with no added points. For any other form, knots go in where
// the measured error is, until it is inside the tolerance.
//
// Where the surface creases, at a seam or a collapsed pole row, the normals on
// either side disagree. The offset point there is the mitered corner, which
// stands `distance` off every one of the tangent planes that meet.

import { surfacePoint, surfacePointAndPartials } from './surface.mjs';
import { interpAtParamsMany } from './interpolate.mjs';
import { grevilleFromKnots } from './noise.mjs';
import { surfaceInsertKnot, surfaceElevateDegree } from './surfaceknots.mjs';
import { reverseSurfaceU } from './offset.mjs';

const OFFSETFIT_MAX_POINTS = 6400;
const OFFSETFIT_ROUNDS = 12;
const OFFSETFIT_SAFETY = 0.98;
const OFFSETFIT_AT = [0.11, 0.37, 0.63, 0.89];
const OFFSETFIT_STEER = [0.2, 0.72];
// A miter longer than this many distances is a spike, not a corner.
const OFFSETFIT_MITER = 5;

const ofDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const ofSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const ofXYZ = (p) => [p[0], p[1], p[2]];

function ofSpans(knots, degree) {
  const lo = knots[degree], hi = knots[knots.length - 1 - degree], eps = (hi - lo) * 1e-9, out = [lo];
  for (const k of knots) if (k > out[out.length - 1] + eps && k < hi - eps) out.push(k);
  out.push(hi);
  return out;
}

// The knots a surface may crease at: interior, repeated to the full degree.
function ofCreases(knots, degree) {
  const s = ofSpans(knots, degree), eps = (s[s.length - 1] - s[0]) * 1e-9;
  return s.slice(1, -1).filter((t) => knots.filter((k) => Math.abs(k - t) < eps).length >= degree);
}

function ofNormal(srf, u, v) {
  const { su, sv } = surfacePointAndPartials(srf, u, v);
  return ofCross(su, sv);
}

function ofCross(su, sv) {
  const n = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
  const len = Math.hypot(...n);
  if (!(len > 1e-10 * (ofDot(su, su) + ofDot(sv, sv))) || !(len > 1e-18)) return null;
  return [n[0] / len, n[1] / len, n[2] / len];
}

// One vector m with m . n = 1 for every normal given, or null where no such
// corner exists or it would be a spike.
function ofMiter(normals) {
  const ns = normals.filter(Boolean);
  if (!ns.length) return null;
  // Least squares on those conditions. The ridge picks the shortest m where
  // two planes, or one, leave it free to slide along their common line.
  const A = [[1e-10, 0, 0], [0, 1e-10, 0], [0, 0, 1e-10]], y = [0, 0, 0];
  for (const n of ns) for (let r = 0; r < 3; r++) { y[r] += n[r]; for (let c = 0; c < 3; c++) A[r][c] += n[r] * n[c]; }
  const det3 = (p, q, r) => p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0]);
  const D = det3(...A);
  if (!(D > 0)) return null;
  const m = [0, 1, 2].map((c) => det3(...A.map((row, r) => row.map((x, k) => (k === c ? y[r] : x)))) / D);
  if (!(Math.hypot(...m) <= OFFSETFIT_MITER)) return null;
  return ns.every((n) => Math.abs(ofDot(m, n) - 1) < 1e-3) ? m : null;
}

// The point and the unit-distance offset vector at every Greville parameter.
function ofGrid(srf) {
  const nu = srf.ctrlNet.length, nv = srf.ctrlNet[0].length;
  const gU = grevilleFromKnots(srf.knotsU, srf.degU, nu), gV = grevilleFromKnots(srf.knotsV, srf.degV, nv);
  const creaseU = ofCreases(srf.knotsU, srf.degU), creaseV = ofCreases(srf.knotsV, srf.degV);
  const u0 = gU[0], u1 = gU[nu - 1], v0 = gV[0], v1 = gV[nv - 1], eU = (u1 - u0) * 1e-7, eV = (v1 - v0) * 1e-7;
  const P = gU.map((u) => gV.map((v) => ofXYZ(surfacePoint(srf, u, v))));
  let size = 0;
  for (const row of P) for (const p of row) size = Math.max(size, Math.hypot(...ofSub(p, P[0][0])));
  const same = (a, b) => Math.hypot(...ofSub(a, b)) <= size * 1e-7;
  const closedU = P[0].every((p, j) => same(p, P[nu - 1][j])), closedV = P.every((row) => same(row[0], row[nv - 1]));
  // The parameters to read a normal at: both sides of a crease or a seam.
  const sides = (t, lo, hi, e, creases, closed) => {
    if (closed && (Math.abs(t - lo) <= e || Math.abs(t - hi) <= e)) return [lo, hi];
    if (creases.some((k) => Math.abs(k - t) <= e)) return [t - e, t + e];
    return [t];
  };
  const M = gU.map((u, i) => gV.map((v, j) => {
    const got = [];
    for (const a of sides(u, u0, u1, eU, creaseU, closedU)) for (const b of sides(v, v0, v1, eV, creaseV, closedV)) got.push(ofNormal(srf, a, b));
    const own = got.filter(Boolean);
    if (!own.length) return null;
    // Smooth across the knot: the normal at the knot itself carries no nudge.
    if (own.every((n) => ofDot(n, own[0]) > 1 - 1e-12)) return ofNormal(srf, u, v) || own[0];
    return ofMiter(own) || own[0];
  }));
  // A collapsed edge is one point, and its offset is one point.
  const pole = (cells, at) => {
    if (!cells.every(([i, j]) => same(P[i][j], P[cells[0][0]][cells[0][1]]))) return;
    const around = at();
    const m = ofMiter(around);
    cells.forEach(([i, j], k) => { M[i][j] = m || around[k] || M[i][j]; });
  };
  const inside = 1e-5;
  const rowAt = (i) => pole(gV.map((_, j) => [i, j]), () => gV.map((v) => ofNormal(srf, i ? u1 - (u1 - u0) * inside : u0 + (u1 - u0) * inside, v)));
  const colAt = (j) => pole(gU.map((_, i) => [i, j]), () => gU.map((u) => ofNormal(srf, u, j ? v1 - (v1 - v0) * inside : v0 + (v1 - v0) * inside)));
  rowAt(0); rowAt(nu - 1); colAt(0); colAt(nv - 1);
  return { P, M, gU, gV };
}

// The farthest the surface can go this way before it folds. `edge` is where a
// run between two neighboring offset points shrinks to nothing; `bend` is the
// smallest radius of curvature on that side. `bend` is zero at a cone's point,
// which a mitered offset passes without folding, so it binds only where the
// offset built past it does turn over (ofFolds).
function ofSafeDistance(srf, sign, grid) {
  let safe = Infinity, bend = Infinity;
  const { P, M } = grid, nu = P.length, nv = P[0].length;
  const edge = (a, b, ma, mb) => {
    if (!ma || !mb) return;
    const e = ofSub(b, a), l2 = ofDot(e, e), k = sign * ofDot(ofSub(mb, ma), e);
    if (l2 > 1e-18 && k < -1e-12 * l2) safe = Math.min(safe, l2 / -k);
  };
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    if (i + 1 < nu) edge(P[i][j], P[i + 1][j], M[i][j], M[i + 1][j]);
    if (j + 1 < nv) edge(P[i][j], P[i][j + 1], M[i][j], M[i][j + 1]);
  }
  const sU = ofSpans(srf.knotsU, srf.degU), sV = ofSpans(srf.knotsV, srf.degV);
  for (let i = 0; i + 1 < sU.length; i++) for (let j = 0; j + 1 < sV.length; j++) {
    const hu = sU[i + 1] - sU[i], hv = sV[j + 1] - sV[j];
    for (const a of OFFSETFIT_AT) for (const b of OFFSETFIT_AT) {
      const u = sU[i] + hu * a, v = sV[j] + hv * b, n = ofNormal(srf, u, v);
      const nu1 = n && ofNormal(srf, u + hu * 1e-4, v), nv1 = n && ofNormal(srf, u, v + hv * 1e-4);
      if (!nu1 || !nv1) continue;
      const { su, sv } = surfacePointAndPartials(srf, u, v);
      const du = ofSub(nu1, n).map((x) => x / (hu * 1e-4)), dv = ofSub(nv1, n).map((x) => x / (hv * 1e-4));
      // The shape operator in the (Su, Sv) basis; its eigenvalues bend the normal.
      const E = ofDot(su, su), F = ofDot(su, sv), G = ofDot(sv, sv), det = E * G - F * F;
      if (!(det > 0)) continue;
      const a1 = ofDot(su, du), a2 = ofDot(su, dv), b1 = ofDot(sv, du), b2 = ofDot(sv, dv);
      const w11 = (G * a1 - F * b1) / det, w12 = (G * a2 - F * b2) / det, w21 = (E * b1 - F * a1) / det, w22 = (E * b2 - F * a2) / det;
      const tr = w11 + w22, root = Math.sqrt(Math.max(0, tr * tr / 4 - (w11 * w22 - w12 * w21)));
      for (const k of [tr / 2 + root, tr / 2 - root]) if (sign * k < -1e-12) bend = Math.min(bend, -1 / (sign * k));
    }
  }
  return { edge: safe * OFFSETFIT_SAFETY, bend: bend * OFFSETFIT_SAFETY };
}

function ofFolds(srf, off) {
  const sU = ofSpans(srf.knotsU, srf.degU), sV = ofSpans(srf.knotsV, srf.degV);
  for (let i = 0; i + 1 < sU.length; i++) for (let j = 0; j + 1 < sV.length; j++) for (const a of OFFSETFIT_AT) for (const b of OFFSETFIT_AT) {
    const u = sU[i] + (sU[i + 1] - sU[i]) * a, v = sV[j] + (sV[j + 1] - sV[j]) * b, n = ofNormal(srf, u, v), m = ofNormal(off, u, v);
    if (n && m && ofDot(n, m) < 0) return true;
  }
  return false;
}

// The offset of `srf` in its own basis: interpolates P + distance * M.
function ofInterpolate(srf, distance, grid) {
  const { P, M, gU, gV } = grid, nu = P.length, nv = P[0].length;
  if (M.some((row) => row.some((m) => !m))) return null;
  // Homogeneous rows: interpolate w * Q with the source's own weight function.
  const W = { ...srf, ctrlNet: srf.ctrlNet.map((row) => row.map((p) => [p[3] ?? 1, 0, 0, 1])) };
  const rational = srf.ctrlNet.some((row) => row.some((p) => (p[3] ?? 1) !== 1));
  const Q = P.map((row, i) => row.map((p, j) => {
    const w = rational ? surfacePoint(W, gU[i], gV[j])[0] : 1;
    return [0, 1, 2].map((c) => w * (p[c] + distance * M[i][j][c]));
  }));
  const rows = interpAtParamsMany(Q, srf.degV, gV, srf.knotsV);
  const cols = interpAtParamsMany(gV.map((_, j) => rows.map((r) => r[j])), srf.degU, gU, srf.knotsU);
  const ctrlNet = P.map((_, i) => gV.map((__, j) => {
    const w = srf.ctrlNet[i][j][3] ?? 1, p = cols[j][i];
    return [p[0] / w, p[1] / w, p[2] / w, w];
  }));
  return ctrlNet.every((row) => row.every((p) => p.every(Number.isFinite))) ? { ...srf, ctrlNet } : null;
}

// How far the offset surface `off` stands from `distance` off `srf`, at its
// worst, over samples inside every knot span of `off`. Each sample is dropped
// onto the source by Newton steps from its own parameter. null when no sample
// could be measured. `errU`/`errV` hold the worst per span.
export function offsetDeviation(srf, off, distance, at = OFFSETFIT_AT) {
  const sU = ofSpans(off.knotsU, off.degU), sV = ofSpans(off.knotsV, off.degV);
  const patch = (knots, degree) => { const s = ofSpans(knots, degree); return [s[0], ...ofCreases(knots, degree), s[s.length - 1]]; };
  const pU = patch(srf.knotsU, srf.degU), pV = patch(srf.knotsV, srf.degV);
  const within = (list, t) => { let k = 0; while (k + 2 < list.length && t > list[k + 1]) k++; const e = (list[k + 1] - list[k]) * 1e-9; return [list[k] + e, list[k + 1] - e]; };
  const errU = new Array(sU.length - 1).fill(0), errV = new Array(sV.length - 1).fill(0);
  let worst = null;
  for (let i = 0; i + 1 < sU.length; i++) for (let j = 0; j + 1 < sV.length; j++) {
    for (const a of at) for (const b of at) {
      let u = sU[i] + (sU[i + 1] - sU[i]) * a, v = sV[j] + (sV[j + 1] - sV[j]) * b;
      const q = surfacePoint(off, u, v), [uLo, uHi] = within(pU, u), [vLo, vHi] = within(pV, v);
      let d = null;
      for (let step = 0; step < 8; step++) {
        const { point, su, sv } = surfacePointAndPartials(srf, u, v), n = ofCross(su, sv);
        if (!n) break;
        const r = ofSub(q, point);
        d = ofDot(r, n);
        const E = ofDot(su, su), F = ofDot(su, sv), G = ofDot(sv, sv), det = E * G - F * F, x = ofDot(r, su), y = ofDot(r, sv);
        // At a collapsed edge one direction has no length; a step along it is
        // rounding noise, so that parameter stays where it is.
        const far = 1e-12 * ofDot(r, r), holdU = E * (uHi - uLo) ** 2 < far, holdV = G * (vHi - vLo) ** 2 < far;
        const du = holdU ? 0 : holdV ? x / E : (G * x - F * y) / det, dv = holdV ? 0 : holdU ? y / G : (E * y - F * x) / det;
        const nu = Math.min(uHi, Math.max(uLo, u + du)), nv = Math.min(vHi, Math.max(vLo, v + dv));
        const still = Math.abs(nu - u) <= (uHi - uLo) * 1e-9 && Math.abs(nv - v) <= (vHi - vLo) * 1e-9;
        u = nu; v = nv;
        if (still) break;
      }
      if (d === null || !Number.isFinite(d)) continue;
      const e = Math.abs(d - distance);
      if (worst === null || e > worst) worst = e;
      errU[i] = Math.max(errU[i], e); errV[j] = Math.max(errV[j], e);
    }
  }
  return { worst, errU, errV };
}

function ofSplit(srf, dir, err, tol) {
  const s = dir === 'u' ? ofSpans(srf.knotsU, srf.degU) : ofSpans(srf.knotsV, srf.degV);
  let out = srf;
  const order = (dir === 'u' ? srf.degU : srf.degV) + 1;
  // The error falls as the span length to the power `order`, which says how many
  // pieces a span needs.
  err.forEach((e, k) => {
    if (!(e > tol)) return;
    const parts = Math.max(2, Math.min(6, Math.ceil((1.5 * e / tol) ** (1 / order))));
    for (let q = 1; q < parts; q++) out = surfaceInsertKnot(out, dir, s[k] + (s[k + 1] - s[k]) * q / parts);
  });
  return out;
}

// offsetWithin(srf, distance, tolerance) ->
//   { surface, source, appliedDistance, clamped, safeMaxDistance, deviation }
// `source` is the input with the same added knots as `surface`, so the two nets
// pair up point for point. `deviation` is the measured error of `surface`; over
// the tolerance when no net of a workable size gets there.
export function offsetWithin(srf, distance, tolerance) {
  if (!Number.isFinite(distance)) throw new Error('offsetWithin: distance must be a finite number');
  if (!(tolerance > 0)) throw new Error('offsetWithin: tolerance must be above 0');
  if (distance === 0) return { surface: srf, source: srf, appliedDistance: 0, clamped: false, safeMaxDistance: Infinity, deviation: 0 };
  const sign = distance > 0 ? 1 : -1;
  let source = srf, grid = ofGrid(source);
  const { edge, bend } = ofSafeDistance(source, sign, grid);
  let safe = edge;
  if (bend < edge) {
    const past = Math.abs(distance) > bend ? ofInterpolate(source, sign * Math.min(Math.abs(distance), edge), grid) : null;
    if (!past || ofFolds(srf, past)) safe = bend;
  }
  const clamped = Math.abs(distance) > safe, applied = clamped ? sign * safe : distance;
  // Four samples a span steer the refinement; sixteen decide whether it is done.
  const build = (src, g = ofGrid(src), at = OFFSETFIT_STEER) => {
    const surface = ofInterpolate(src, applied, g);
    const m = surface && offsetDeviation(srf, surface, applied, at);
    return m && m.worst !== null ? { source: src, surface, ...m } : null;
  };
  let best = build(source, grid);
  for (let round = 0; best && round < OFFSETFIT_ROUNDS; round++) {
    if (!(best.worst > tolerance)) {
      if (best.full) break;
      best = { ...best, ...offsetDeviation(srf, best.surface, applied), full: true };
      if (!(best.worst > tolerance)) break;
    }
    // A direction of straight segments cannot bend to follow, so it is raised first.
    const tries = [];
    const s = best.source;
    if (s.degU < 2) tries.push(surfaceElevateDegree(s, 'u', 3)); else tries.push(ofSplit(s, 'u', best.errU, tolerance));
    if (s.degV < 2) tries.push(surfaceElevateDegree(s, 'v', 3)); else tries.push(ofSplit(s, 'v', best.errV, tolerance));
    const fits = (x) => x.ctrlNet.length * x.ctrlNet[0].length <= OFFSETFIT_MAX_POINTS;
    const one = tries.filter(fits).map((x) => build(x)).filter(Boolean).sort((a, b) => a.worst - b.worst)[0];
    if (one && one.worst < best.worst * 0.5) { best = one; continue; }
    // Neither direction alone carries the error: both go.
    let both = s.degU < 2 ? surfaceElevateDegree(s, 'u', 3) : ofSplit(s, 'u', best.errU, tolerance);
    both = s.degV < 2 ? surfaceElevateDegree(both, 'v', 3) : ofSplit(both, 'v', best.errV, tolerance);
    const two = fits(both) ? build(both) : null;
    const next = [one, two].filter(Boolean).sort((a, b) => a.worst - b.worst)[0];
    if (!next || !(next.worst < best.worst * 0.95)) break;
    best = next;
  }
  if (!best) return { surface: null, source: srf, appliedDistance: applied, clamped, safeMaxDistance: safe, deviation: null };
  return { surface: best.surface, source: best.source, appliedDistance: applied, clamped, safeMaxDistance: safe, deviation: best.full ? best.worst : offsetDeviation(srf, best.surface, applied).worst };
}

// thickenWithin(srf, distance, tolerance) -> { panels, ...as offsetWithin }
// The surface, its offset turned over, and one ruled wall on each open edge. A
// wall spans two edges with one knot vector, so it meets both exactly. An edge
// that closes on its opposite, or is collapsed to a point, has no wall.
export function thickenWithin(srf, distance, tolerance) {
  const off = offsetWithin(srf, distance, tolerance);
  const { surface, source, ...rest } = off;
  if (!surface) return { panels: null, ...rest };
  const A = source.ctrlNet, B = surface.ctrlNet, nu = A.length, nv = A[0].length;
  const sides = [
    { a: A.map((r) => r[0]), b: B.map((r) => r[0]), other: A.map((r) => r[nv - 1]), dir: 'u' },
    { a: A[nu - 1], b: B[nu - 1], other: A[0], dir: 'v' },
    { a: A.map((r) => r[nv - 1]), b: B.map((r) => r[nv - 1]), other: A.map((r) => r[0]), dir: 'u', turn: true },
    { a: A[0], b: B[0], other: A[nu - 1], dir: 'v', turn: true },
  ];
  let size = 0;
  for (const row of A) for (const p of row) size = Math.max(size, Math.hypot(...ofSub(p, A[0][0])));
  const same = (p, q) => Math.hypot(...ofSub(p, q)) <= size * 1e-7;
  const walls = [];
  for (const side of sides) {
    if (side.a.every((p, i) => same(p, side.other[i]))) continue;
    if (side.a.every((p) => same(p, side.a[0]))) continue;
    const deg = side.dir === 'u' ? source.degU : source.degV, knots = side.dir === 'u' ? source.knotsU : source.knotsV;
    const wall = { degU: 1, knotsU: [0, 0, 1, 1], degV: deg, knotsV: knots.slice(), ctrlNet: [side.a.map((p) => p.slice()), side.b.map((p) => p.slice())] };
    if (!side.turn) walls.push(wall);
    else walls.push({ ...wall, ctrlNet: [wall.ctrlNet[1], wall.ctrlNet[0]] });
  }
  const original = { ...srf, ctrlNet: srf.ctrlNet.map((row) => row.map((p) => p.slice())) };
  // As built, the panels face out when the offset lies behind the surface
  // (along -(Su x Sv)); grown the other way, every panel is turned.
  const panels = [original, reverseSurfaceU(surface), ...walls];
  return { panels: (rest.appliedDistance > 0 ? panels.map(reverseSurfaceU) : panels).map((s) => ({ srf: s })), ...rest };
}
