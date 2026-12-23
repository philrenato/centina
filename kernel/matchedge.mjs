// Match edge — reshaping one surface's boundary to meet its neighbor, at a
// stated order of continuity. The continuity overlay shows the crease; this
// closes it.
//
// Tiers:
//   G0 position  — the base's boundary control row becomes the target's. Exact
//                  and not a fit: the boundary row of a clamped NURBS surface
//                  is its edge curve's own control polygon, so this is literal
//                  substitution.
//   G1 tangent   — the base's second row is redirected so the cross-boundary
//                  derivative continues the target's through the seam, with the
//                  base's own row spacing preserved. Direction only, magnitude
//                  kept: cloning the magnitude would visibly balloon or flatten
//                  an otherwise reasonable surface, and Rhino's MatchSrf keeps
//                  it for the same reason.
//   G2 curvature — a separate pass, `applyG2`, layered on a net that has
//                  already reached G1 (`matchEdge` itself refuses order 2):
//                  the normal curvature at a boundary station is linear in the
//                  third row's position, so the coefficient is measured rather
//                  than transcribed from a knot-spacing expression. A net two
//                  rows deep across the seam is refused.
//   G3 and beyond — not built. The same construction extends — the curvature
//                  derivative across the seam is linear in the fourth row — but
//                  it needs a third-derivative evaluator, which `curvature.mjs`
//                  does not have, and four rows of depth on both surfaces.
//
// Weights travel with the positions they belong to. G0 is a substitution, so it
// takes the target's weight along with the target's point — keeping the base's
// own weight there would reproduce the target's position under a different
// rational parametrization, which is a different curve through the same control
// points. G1 only ever redirects, so it keeps the weight it found.
import { surfacePointAndPartials } from './surface.mjs';

export const EDGES = ['u0', 'u1', 'v0', 'v1'];

// `ctrlNet` stores plain positions with the weight alongside — it is not
// pre-multiplied (homogeneousAt in surface.mjs does the multiplying).
// Dividing by w here would move every control point of a rational surface;
// with w = 1 the error would show only on rational nets such as a sphere or
// cylinder.
const euclid = (cp) => [cp[0], cp[1], cp[2]];
const homog = (p, w) => [p[0], p[1], p[2], w];
const weightOf = (cp) => (cp[3] === undefined ? 1 : cp[3]);
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const L = len(a); return L > 1e-14 ? [a[0] / L, a[1] / L, a[2] / L] : [0, 0, 0]; };
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// The control points lying on an edge, and the row one step in from it. Which
// index moves and which runs along the edge depends on the edge, so this is the
// single place that mapping is written down.
export function edgeRows(ctrlNet, edge) {
  const nu = ctrlNet.length, nv = ctrlNet[0].length;
  if (edge === 'u0') return { boundary: ctrlNet[0].map((_, j) => [0, j]), second: ctrlNet[1].map((_, j) => [1, j]), along: nv, depth: nu };
  if (edge === 'u1') return { boundary: ctrlNet[nu - 1].map((_, j) => [nu - 1, j]), second: ctrlNet[nu - 2].map((_, j) => [nu - 2, j]), along: nv, depth: nu };
  if (edge === 'v0') return { boundary: ctrlNet.map((_, i) => [i, 0]), second: ctrlNet.map((_, i) => [i, 1]), along: nu, depth: nv };
  if (edge === 'v1') return { boundary: ctrlNet.map((_, i) => [i, nv - 1]), second: ctrlNet.map((_, i) => [i, nv - 2]), along: nu, depth: nv };
  throw new Error(`edgeRows: unknown edge ${edge}`);
}

// End bulge — change how full a surface is near one edge, without moving the
// edge or tilting the surface there.
//
// This is matchEdge's G1 branch turned inside out. That one holds the magnitude
// of each column's boundary-to-second-row vector and redirects it to agree with
// a neighbor. This one holds the direction — the surface's own — and scales the
// magnitude. So:
//   · the boundary row is not written at all, so G0 is exact by construction and
//     costs nothing to verify;
//   · every column's cross-boundary direction is unchanged, so the tangent plane
//     along the edge is exact too, and a surface matched to a neighbor stays
//     matched.
// What changes is how far the second row sits from the edge, which is what
// "fullness" means: the surface leaves the edge on the same heading and then
// bellies out more or less before it gets where it was going.
//
// The tangent-plane guarantee is narrower than "always". Scaling every column
// about its boundary point gives a rational
// cross-boundary derivative
//     S_u' = (c/w)(f*T + B),   B = SUM_j N_j(v) * (w1j - w0j) * (P0j - S(0,v))
// so the tangent plane survives exactly when B vanishes. It does in two regimes,
// which between them cover every surface this kernel builds:
//   · Polynomial nets (all weights equal) — exact at every parameter along the
//     edge, including between control-point stations, at any knot vector.
//   · Rational nets whose second-row weights are proportional to the boundary
//     row's (w1j = k*w0j) — B collapses to k*(S*w - S*w) = 0. Spheres, revolves,
//     pipes and tori are all product-weight nets, and knot insertion and degree
//     elevation both preserve that structure.
// It does not hold on a rational net with non-proportional weight rows. On a
// sphere-octant variant at factor 2 the edge does not move and the tangent
// plane tilts 1.73 degrees mid-edge, falling to exactly 0 at both corners —
// between the stations a control-point check looks at. A surface matched to a
// rational neighbor is exactly this shape,
// because the G0 blend writes the target's boundary weights over an unchanged
// second row. So the result reports which regime it is in rather than promising
// the stronger one everywhere.
//
// It is the parametric speed that moves, not the geometry of the edge. Scaling
// a first-derivative magnitude preserves the tangent plane (G1) while changing
// the derivative itself (C1).
//
// It refuses on a net only two deep: with two control points across, the
// "second" row is the opposite boundary, so scaling it
// would drag the far edge of the surface around while claiming to adjust the near
// one. A plain ruled or extruded surface is exactly this shape.
//
// `factor` is a multiplier on the existing distance — 1 changes nothing, below 1
// flattens toward the edge, above 1 fills out. Returns { ok, net, moved,
// tangentPlaneExact, maxSafeFactor, folds } or { ok: false, reason }.
export function endBulgeNet(ctrlNet, edge, factor) {
  if (!Array.isArray(ctrlNet) || !ctrlNet.length || !Array.isArray(ctrlNet[0])) {
    return { ok: false, reason: 'there is no control net to bulge' };
  }
  if (!Number.isFinite(factor) || factor <= 0) {
    return { ok: false, reason: `a fullness of ${factor} is not a positive number` };
  }
  const rows = edgeRows(ctrlNet, edge);
  if (rows.depth < 3) {
    return { ok: false, reason: `this surface is only ${rows.depth} control points across at that edge, so the row behind the edge IS the opposite edge — bulging it would move the far side` };
  }
  /* The fold limit. The second row travels along its own direction, and once
     it passes the third row the net doubles back on itself and the surface
     ripples near the edge. Computed per column and reported as `maxSafeFactor`
     with a 0.98 margin, as Noise and Wave's `maxSafeDisplacementScale`
     (kernel/noise.mjs); the caller clamps. Columns whose third row lies behind
     the second impose no limit: that direction is already traveling away from
     the net. */
  const SAFETY = 0.98;
  const depthDir = (edge === 'u0' || edge === 'u1') ? 'u' : 'v';
  let maxSafeFactor = Infinity;
  for (let k = 0; k < rows.second.length; k++) {
    const [si, sj] = rows.second[k];
    const [bi, bj] = rows.boundary[k];
    const ti = depthDir === 'u' ? (edge === 'u0' ? 2 : ctrlNet.length - 3) : si;
    const tj = depthDir === 'v' ? (edge === 'v0' ? 2 : ctrlNet[0].length - 3) : sj;
    const third = ctrlNet[ti] && ctrlNet[ti][tj];
    if (!third) continue;
    const P0 = euclid(ctrlNet[bi][bj]);
    const away = sub(euclid(ctrlNet[si][sj]), P0);
    const L = len(away);
    if (L < 1e-14) continue;
    const dir = unit(away);
    const reach = sub(euclid(third), P0);
    const t = reach[0] * dir[0] + reach[1] * dir[1] + reach[2] * dir[2];
    if (t <= L) continue; // the third row is not further out along this column
    const limit = (t / L) * SAFETY;
    if (limit < maxSafeFactor) maxSafeFactor = limit;
  }
  const net = ctrlNet.map((row) => row.map((cp) => cp.slice()));
  let moved = 0;
  for (let k = 0; k < rows.second.length; k++) {
    const [si, sj] = rows.second[k];
    const [bi, bj] = rows.boundary[k];
    const P0 = euclid(ctrlNet[bi][bj]);
    const P1 = euclid(ctrlNet[si][sj]);
    const away = sub(P1, P0);
    const L = len(away);
    // A column whose second row sits on the edge — a pole, a collapsed corner —
    // has no direction to preserve, so it is left exactly where it is rather
    // than being given an invented one.
    if (L < 1e-14) continue;
    const dir = unit(away);
    const d = L * factor;
    net[si][sj] = homog([P0[0] + dir[0] * d, P0[1] + dir[1] * d, P0[2] + dir[2] * d], weightOf(ctrlNet[si][sj]));
    moved++;
  }
  if (!moved) return { ok: false, reason: 'every column at that edge is degenerate, so there is no fullness to change' };
  /* Which regime this net is in, decided from the weights. `tangentPlaneExact`
     false does not mean the result is wrong — it means the guarantee is the
     weaker one and the caller should measure rather than promise. */
  let tangentPlaneExact = true;
  let ratio = null;
  for (let k = 0; k < rows.second.length && tangentPlaneExact; k++) {
    const [si, sj] = rows.second[k];
    const [bi, bj] = rows.boundary[k];
    const w0 = weightOf(ctrlNet[bi][bj]), w1 = weightOf(ctrlNet[si][sj]);
    if (!(Math.abs(w0) > 1e-12)) { tangentPlaneExact = false; break; }
    const r = w1 / w0;
    if (ratio === null) ratio = r;
    else if (Math.abs(r - ratio) > 1e-9) tangentPlaneExact = false;
  }
  return { ok: true, net, moved, tangentPlaneExact, maxSafeFactor, folds: factor > maxSafeFactor };
}

const cloneNet = (net) => net.map((row) => row.map((cp) => [...cp]));

// Does this edge run in the same direction as the other's, or reversed? Two
// surfaces meeting at a seam are just as likely to have been built in opposite
// directions, and matching row k to row k blindly would twist the base into a
// bowtie.
export function edgeOrientation(baseNet, baseEdge, targetNet, targetEdge) {
  const b = edgeRows(baseNet, baseEdge), t = edgeRows(targetNet, targetEdge);
  if (b.along !== t.along) return null;
  const bp = b.boundary.map(([i, j]) => euclid(baseNet[i][j]));
  const tp = t.boundary.map(([i, j]) => euclid(targetNet[i][j]));
  let same = 0, flipped = 0;
  for (let k = 0; k < bp.length; k++) {
    same += len(sub(bp[k], tp[k]));
    flipped += len(sub(bp[k], tp[tp.length - 1 - k]));
  }
  return flipped < same ? 'reversed' : 'aligned';
}

// How far apart the two edges currently are — the coincidence check, so a match
// is refused when the edges do not actually meet rather than silently dragging
// one surface across the scene to the other.
export function edgeGap(baseNet, baseEdge, targetNet, targetEdge, orientation) {
  const b = edgeRows(baseNet, baseEdge), t = edgeRows(targetNet, targetEdge);
  if (b.along !== t.along) return Infinity;
  const rev = orientation === 'reversed';
  let worst = 0;
  for (let k = 0; k < b.boundary.length; k++) {
    const [bi, bj] = b.boundary[k];
    const [ti, tj] = t.boundary[rev ? b.boundary.length - 1 - k : k];
    worst = Math.max(worst, len(sub(euclid(baseNet[bi][bj]), euclid(targetNet[ti][tj]))));
  }
  return worst;
}

// Returns a new control net for the base; never mutates.
export function matchEdge(base, baseEdge, target, targetEdge, opts = {}) {
  const order = opts.order ?? 1;
  const blend = Math.max(0, Math.min(1, opts.blend ?? 1));
  if (order === 2) {
    return { ok: false, reason: 'G2 (curvature) is not built yet — it constrains a third control row through a relation this kernel has not re-derived and tested', net: null };
  }
  if (order !== 0 && order !== 1) return { ok: false, reason: `unknown continuity order ${order}`, net: null };

  const baseNet = base.ctrlNet, targetNet = target.ctrlNet;
  const b = edgeRows(baseNet, baseEdge);
  const t = edgeRows(targetNet, targetEdge);
  if (b.along !== t.along) {
    return { ok: false, reason: `the two edges carry different control counts (${b.along} and ${t.along}) — they need a shared knot vector along the seam before a row edit means anything`, net: null };
  }
  if (b.depth < 2) return { ok: false, reason: 'the base surface has no second control row to redirect', net: null };
  if (order === 1 && t.depth < 2) return { ok: false, reason: 'the target surface has no second control row to take a tangent direction from', net: null };

  const orientation = opts.orientation || edgeOrientation(baseNet, baseEdge, targetNet, targetEdge);
  const rev = orientation === 'reversed';
  const idx = (k) => (rev ? b.boundary.length - 1 - k : k);

  const net = cloneNet(baseNet);

  // G0: the boundary row becomes the target's, weights blended with it.
  for (let k = 0; k < b.boundary.length; k++) {
    const [bi, bj] = b.boundary[k];
    const [ti, tj] = t.boundary[idx(k)];
    const from = euclid(baseNet[bi][bj]);
    const to = euclid(targetNet[ti][tj]);
    const wFrom = weightOf(baseNet[bi][bj]), wTo = weightOf(targetNet[ti][tj]);
    net[bi][bj] = homog(lerp(from, to, blend), wFrom + (wTo - wFrom) * blend);
  }
  if (order === 0) return { ok: true, net, order: 0, blend, orientation };

  // G1: redirect the second row so the cross-boundary derivative continues
  // the target's through the seam. The target's own second row points into the
  // target, so for the two surfaces to read as one the base's must point the
  // opposite way — anti-parallel, not parallel. The wrong sign folds the base
  // back on itself while the tangent angle still reads as matched, so the test
  // asserts the surfaces lie on opposite sides of the seam.
  for (let k = 0; k < b.second.length; k++) {
    const [bi, bj] = b.second[k];
    const [b0i, b0j] = b.boundary[k];
    const [ti, tj] = t.second[idx(k)];
    const [t0i, t0j] = t.boundary[idx(k)];

    const P0 = euclid(net[b0i][b0j]);          // the edge point, already matched above
    const P1 = euclid(baseNet[bi][bj]);        // where the base's second row is now
    const magnitude = len(sub(P1, euclid(baseNet[b0i][b0j])));
    const targetDir = unit(sub(euclid(targetNet[ti][tj]), euclid(targetNet[t0i][t0j])));
    if (len(targetDir) < 0.5) continue;        // a degenerate target row says nothing; leave this column alone

    const wanted = [P0[0] - targetDir[0] * magnitude, P0[1] - targetDir[1] * magnitude, P0[2] - targetDir[2] * magnitude];
    net[bi][bj] = homog(lerp(P1, wanted, blend), weightOf(baseNet[bi][bj]));
  }
  return { ok: true, net, order: 1, blend, orientation };
}

// The same surface with its along-the-edge direction run the other way. Two edges
// that run opposite ways share a knot vector only once one of them is turned:
// pairing row k with row n-1-k puts the right points at the wrong parameters
// unless the knots are symmetric.
export function reverseAlong(srf, dir) {
  const flip = (K) => { const s = K[0] + K[K.length - 1]; return K.map((v) => s - v).reverse(); };
  if (dir === 'v') return { ...srf, knotsV: flip(srf.knotsV), ctrlNet: srf.ctrlNet.map((r) => r.slice().reverse().map((p) => [...p])) };
  return { ...srf, knotsU: flip(srf.knotsU), ctrlNet: srf.ctrlNet.slice().reverse().map((r) => r.map((p) => [...p])) };
}

// The target's own rows continued through the seam into the base.
//
// Written on homogeneous rows, so it is exact for rational edges: where the
// weights vary along the edge (any circle), a second row placed point by point
// leaves the tangent plane between the control points by whole degrees. Here the
// base's cross derivatives are the target's under t -> -c t, which is tangent
// (order 1) or curvature (order 2) continuous at every point of the edge. `c` is
// one number for the whole edge, chosen so the base keeps its own row spacing.
//
// The two edges must already run the same way and share a knot vector along the
// seam. `ease` carries the change of the edge into the rows behind it, falling
// to nothing at the last two, so a rim that grows flares along the whole surface
// and the far rim keeps its place and its direction.
export function continueAcross(base, baseEdge, target, targetEdge, opts = {}) {
  const order = opts.order ?? 1, blend = Math.max(0, Math.min(1, opts.blend ?? 1));
  const side = (srf, edge) => {
    const acrossU = edge === 'u0' || edge === 'u1', far = edge === 'u1' || edge === 'v1';
    const K = acrossU ? srf.knotsU : srf.knotsV, p = acrossU ? srf.degU : srf.degV, e = K[K.length - 1];
    const knots = far ? K.map((v) => e - v).reverse() : K.map((v) => v - K[0]);
    const n = acrossU ? srf.ctrlNet.length : srf.ctrlNet[0].length, m = acrossU ? srf.ctrlNet[0].length : srf.ctrlNet.length;
    const at = (r, j) => { const i = far ? n - 1 - r : r; return acrossU ? [i, j] : [j, i]; };
    return { knots, p, n, m, at, get: (r, j) => { const [i, k] = at(r, j); return srf.ctrlNet[i][k]; } };
  };
  const B = side(base, baseEdge), T = side(target, targetEdge);
  if (B.m !== T.m) return { ok: false, reason: `the two edges carry different control counts (${B.m} and ${T.m})`, net: null };
  if (B.n < order + 1 || T.n < order + 1 || B.p < order || T.p < order) return { ok: false, reason: 'too few rows across the seam', net: null };
  const hom = (cp) => { const w = weightOf(cp); return [cp[0] * w, cp[1] * w, cp[2] * w, w]; };
  const mix = (a, b, s, t) => a.map((v, i) => v * s + b[i] * t);
  const dT = [], ddT = [];
  let reachB = 0, reachT = 0;
  for (let j = 0; j < B.m; j++) {
    const t0 = hom(T.get(0, j)), t1 = order > 0 ? hom(T.get(1, j)) : t0;
    const q0 = order > 0 ? mix(t1, t0, T.p / T.knots[T.p + 1], -T.p / T.knots[T.p + 1]) : t0.map(() => 0);
    dT.push(q0);
    if (order > 0) {
      reachT += len(sub(euclid(T.get(1, j)), euclid(T.get(0, j)))) * T.p / T.knots[T.p + 1];
      reachB += len(sub(euclid(B.get(1, j)), euclid(B.get(0, j)))) * B.p / B.knots[B.p + 1];
    }
    if (order === 2) {
      const s = T.p / (T.knots[T.p + 2] - T.knots[2]), q1 = mix(hom(T.get(2, j)), t1, s, -s);
      const f = (T.p - 1) / T.knots[T.p + 1];
      ddT.push(mix(q1, q0, f, -f));
    }
  }
  if (order > 0 && !(reachT > 1e-12)) return { ok: false, reason: 'the target has no direction across this edge', net: null };
  let c = order > 0 ? reachB / reachT : 0, rows = null;
  // A weight falling toward zero sends its point to infinity; a shorter reach
  // keeps every weight a real fraction of its edge's own.
  for (let tries = 0; tries < 30; tries++, c *= 0.7) {
    rows = []; let sound = true;
    for (let j = 0; j < B.m; j++) {
      const h0 = hom(T.get(0, j)), out = [h0];
      if (order > 0) out.push(mix(h0, dT[j], 1, -c * B.knots[B.p + 1] / B.p));
      if (order === 2) {
        const q1 = mix(dT[j], ddT[j], -c, c * c * B.knots[B.p + 1] / (B.p - 1));
        out.push(mix(out[1], q1, 1, (B.knots[B.p + 2] - B.knots[2]) / B.p));
      }
      if (out.some((h) => !(h[3] > 0.2 * h0[3]))) sound = false;
      rows.push(out);
    }
    if (sound) break;
    rows = null;
  }
  if (!rows) return { ok: false, reason: 'the target bends too sharply at this edge', net: null };
  const net = cloneNet(base.ctrlNet);
  const put = (r, j, P, w) => { const [i, k] = B.at(r, j); net[i][k] = [P[0], P[1], P[2], w]; };
  for (let j = 0; j < B.m; j++) {
    const was = B.get(0, j), P0 = euclid(was), w0 = weightOf(was);
    const shift = sub(euclid(T.get(0, j)), P0), dw = weightOf(T.get(0, j)) - w0;
    for (let r = 0; r < B.n; r++) {
      const from = B.get(r, j), P = euclid(from), w = weightOf(from);
      if (r <= order) {
        const h = rows[j][r], Q = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
        put(r, j, lerp(P, Q, blend), w + (h[3] - w) * blend);
      } else if (opts.ease) {
        const x = Math.min(1, r / Math.max(1, B.n - 2)), f = (1 - x) * (1 - x) * (1 + 2 * x) * blend;
        // The weights run on to the far rim only where it already shares them.
        put(r, j, [P[0] + shift[0] * f, P[1] + shift[1] * f, P[2] + shift[2] * f], w + dw * f);
      }
    }
  }
  return { ok: true, net, order, blend, orientation: 'aligned' };
}

// Tangent deviation, measured on the surfaces themselves rather than
// inferred from the control net. The angle between the two cross-boundary
// derivatives at a shared parameter: 180 degrees is tangent-continuous, because
// the two derivatives point away from the seam in opposite directions.
// Reported as the deviation from that, so 0 means matched.
export function tangentDeviationAcross(base, baseEdge, target, targetEdge, samples = 9) {
  const dom = (knots, deg) => [knots[deg], knots[knots.length - 1 - deg]];
  const [buMin, buMax] = dom(base.knotsU, base.degU);
  const [bvMin, bvMax] = dom(base.knotsV, base.degV);
  const [tuMin, tuMax] = dom(target.knotsU, target.degU);
  const [tvMin, tvMax] = dom(target.knotsV, target.degV);

  // The parameter that runs along each edge, and the cross-derivative to read.
  const paramsFor = (edge, uMin, uMax, vMin, vMax, s) => {
    if (edge === 'u0') return { u: uMin, v: vMin + (vMax - vMin) * s, cross: 'u', sign: +1 };
    if (edge === 'u1') return { u: uMax, v: vMin + (vMax - vMin) * s, cross: 'u', sign: -1 };
    if (edge === 'v0') return { u: uMin + (uMax - uMin) * s, v: vMin, cross: 'v', sign: +1 };
    return { u: uMin + (uMax - uMin) * s, v: vMax, cross: 'v', sign: -1 };
  };
  const orientation = edgeOrientation(base.ctrlNet, baseEdge, target.ctrlNet, targetEdge);
  let worst = 0;
  for (let i = 0; i < samples; i++) {
    const s = samples === 1 ? 0.5 : i / (samples - 1);
    const sT = orientation === 'reversed' ? 1 - s : s;
    const pb = paramsFor(baseEdge, buMin, buMax, bvMin, bvMax, s);
    const pt = paramsFor(targetEdge, tuMin, tuMax, tvMin, tvMax, sT);
    const B = surfacePointAndPartials(base, pb.u, pb.v);
    const T = surfacePointAndPartials(target, pt.u, pt.v);
    const db = unit((pb.cross === "u" ? B.su : B.sv).map((c) => c * pb.sign));
    const dt = unit((pt.cross === "u" ? T.su : T.sv).map((c) => c * pt.sign));
    if (len(db) < 0.5 || len(dt) < 0.5) continue;
    // Both point away from the seam into their own surface, so a smooth join is
    // 180 degrees apart.
    const dot = Math.max(-1, Math.min(1, db[0] * dt[0] + db[1] * dt[1] + db[2] * dt[2]));
    worst = Math.max(worst, Math.abs(180 - (Math.acos(dot) * 180) / Math.PI));
  }
  return worst;
}

// Merge — two patches becoming one surface, exactly.
//
// This is not an approximation and does not need to be. A B-spline with an
// interior knot of multiplicity equal to its degree is C0 there, and the two
// halves either side of it reproduce the original patches identically. So the
// merged surface is both originals, joined, with the seam surviving as a knot
// rather than as a join between two objects. Whatever continuity the pair had
// before the merge — creased, tangent — it still has after; merging changes the
// bookkeeping, not the shape.
//
// The prerequisites are the ones Match Edge already needs: a shared description
// along the seam (harmonizeDirections), and equal degree across it, which the
// caller supplies by elevating the lower one.
//
// Orientation is handled in both directions. Across the seam, each net is
// turned so the base's shared row is last and the target's is first. Along it,
// the target is reversed when the two edges run opposite ways; without that
// the merged surface is folded through itself.

// A net as [cross][along], with the shared row at the requested end.
function orientForMerge(srf, edge, seamAt) {
  const crossIsU = edge === 'u0' || edge === 'u1';
  let net = srf.ctrlNet.map((r) => r.map((p) => [...p]));
  let crossDeg = srf.degU, crossKnots = srf.knotsU.slice();
  let alongDeg = srf.degV, alongKnots = srf.knotsV.slice();
  if (!crossIsU) {
    const nu = net.length, nv = net[0].length;
    const t = [];
    for (let j = 0; j < nv; j++) { const row = []; for (let i = 0; i < nu; i++) row.push(net[i][j]); t.push(row); }
    net = t;
    crossDeg = srf.degV; crossKnots = srf.knotsV.slice();
    alongDeg = srf.degU; alongKnots = srf.knotsU.slice();
  }
  const seamAtStart = edge === 'u0' || edge === 'v0';
  const wantStart = seamAt === 'start';
  if (seamAtStart !== wantStart) {
    net = net.slice().reverse();
    const lo = crossKnots[0], hi = crossKnots[crossKnots.length - 1];
    crossKnots = crossKnots.map((k) => lo + hi - k).reverse();
  }
  return { net, crossDeg, crossKnots, alongDeg, alongKnots };
}

const rescale = (knots, lo, hi) => {
  const a = knots[0], b = knots[knots.length - 1];
  const span = b - a;
  return span > 1e-12 ? knots.map((k) => lo + ((k - a) / span) * (hi - lo)) : knots.map(() => lo);
};

export function mergeAcrossSeam(base, baseEdge, target, targetEdge, opts = {}) {
  const B = orientForMerge(base, baseEdge, 'end');
  const T = orientForMerge(target, targetEdge, 'start');
  if (B.net[0].length !== T.net[0].length) {
    return { ok: false, reason: `the two edges carry different control counts along the seam (${B.net[0].length} and ${T.net[0].length}) — harmonise them first`, srf: null };
  }
  if (B.crossDeg !== T.crossDeg) {
    return { ok: false, reason: `the two surfaces differ in degree across the seam (${B.crossDeg} and ${T.crossDeg}) — elevate the lower one first`, srf: null };
  }
  const orientation = opts.orientation || 'aligned';
  if (orientation === 'reversed') T.net = T.net.map((row) => row.slice().reverse());

  const p = B.crossDeg;
  const bK = rescale(B.crossKnots, 0, 1);
  const tK = rescale(T.crossKnots, 1, 2);
  const interior = (knots, deg) => knots.slice(deg + 1, knots.length - deg - 1);
  const knots = [
    ...new Array(p + 1).fill(0),
    ...interior(bK, p),
    ...new Array(p).fill(1), // multiplicity p: C0 at the seam, which is what makes the join exact
    ...interior(tK, p),
    ...new Array(p + 1).fill(2),
  ];
  // The shared row appears once.
  const net = [...B.net, ...T.net.slice(1)];
  if (knots.length !== net.length + p + 1) {
    return { ok: false, reason: `merged knot vector does not match the merged control count (${knots.length} vs ${net.length + p + 1})`, srf: null };
  }
  return {
    ok: true,
    srf: { degU: p, degV: B.alongDeg, knotsU: knots, knotsV: B.alongKnots.slice(), ctrlNet: net },
  };
}

// G2 — curvature continuity.
//
// G1 makes the two surfaces share a tangent plane along the seam. G2 makes them
// share the curvature there as well, so a reflection running across the join
// stays connected and does not bend at it.
//
// The constraint. Along the seam both surfaces already agree (G0), so their
// derivatives along it agree to every order. What
// is left is the cross-boundary direction. Writing the base's cross-derivative
// as D1 and its second as D2, and the target's as T1 and T2, the two patches
// meet with curvature continuity when the second fundamental forms agree at
// every shared parameter — and with G1 already imposed (D1 = -T1, the
// anti-parallel continuation), that reduces to matching the normal component of
// the second cross-derivative:
//
//     D2 . N  =  T2 . N        at every station along the seam
//
// which is a condition on the base's third control row, because for a clamped
// B-spline the second cross-derivative at the boundary depends on exactly the
// first three rows. Solving it for that row is a linear step, and that is what
// this does.
//
// Only the normal component is constrained: that is the difference between
// geometric continuity and parametric. Forcing the whole vector would
// additionally demand the two surfaces share a parametrization, which would
// change the base's shape with no geometric effect on the join. The
// tangential part is left where the base had it, as G1 preserves the base's
// own row spacing.
//
// It needs three rows. A surface only two control points deep across the seam
// has no third row to solve for, and is refused.

// The row two steps in from an edge — the one G2 solves for.
function thirdRowIndices(ctrlNet, edge) {
  const nu = ctrlNet.length, nv = ctrlNet[0].length;
  if (edge === 'u0') return nu >= 3 ? ctrlNet[2].map((_, j) => [2, j]) : null;
  if (edge === 'u1') return nu >= 3 ? ctrlNet[nu - 3].map((_, j) => [nu - 3, j]) : null;
  if (edge === 'v0') return nv >= 3 ? ctrlNet.map((_, i) => [i, 2]) : null;
  return nv >= 3 ? ctrlNet.map((_, i) => [i, nv - 3]) : null;
}

// The parameter a control point sits at — its Greville abscissa, the average
// of the q knots that span it. Registering row k to k/(count-1) instead would
// mis-aim every solve away from the ends, because a clamped knot vector is not
// uniform near its boundary.
function matchEdgeGreville(knots, degree, count) {
  const out = [];
  for (let k = 0; k < count; k++) {
    let sum = 0;
    for (let i = 1; i <= degree; i++) sum += knots[k + i];
    out.push(sum / degree);
  }
  return out;
}

// The parameters of a station on an edge, and which second derivative crosses
// it.
function edgeStation(srf, edge, s) {
  const dom = (k, d) => [k[d], k[k.length - 1 - d]];
  const [uMin, uMax] = dom(srf.knotsU, srf.degU);
  const [vMin, vMax] = dom(srf.knotsV, srf.degV);
  if (edge === 'u0') return { u: uMin, v: vMin + (vMax - vMin) * s, cross: 'u' };
  if (edge === 'u1') return { u: uMax, v: vMin + (vMax - vMin) * s, cross: 'u' };
  if (edge === 'v0') return { u: uMin + (uMax - uMin) * s, v: vMin, cross: 'v' };
  return { u: uMin + (uMax - uMin) * s, v: vMax, cross: 'v' };
}

// Normal curvature across the boundary — the quantity G2 has to equalize.
//
// Not the raw second derivative: that depends on how fast each surface is
// parametrized, and two patches can be perfectly curvature-continuous while
// their second derivatives differ by a scale factor. The normal curvature
// (second fundamental form over the first) is the geometric quantity, and it is
// what a reflection line reads.
function normalCurvatureAcross(srf, edge, s, derivs2) {
  const st = edgeStation(srf, edge, s);
  const d = derivs2(srf, st.u, st.v);
  const cross = st.cross === 'u' ? d.Su : d.Sv;
  const second = st.cross === 'u' ? d.Suu : d.Svv;
  const n = [
    d.Su[1] * d.Sv[2] - d.Su[2] * d.Sv[1],
    d.Su[2] * d.Sv[0] - d.Su[0] * d.Sv[2],
    d.Su[0] * d.Sv[1] - d.Su[1] * d.Sv[0],
  ];
  const nl = len(n);
  const cl2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
  if (nl < 1e-14 || cl2 < 1e-18) return null;
  const N = [n[0] / nl, n[1] / nl, n[2] / nl];
  return { kn: (second[0] * N[0] + second[1] * N[1] + second[2] * N[2]) / cl2, N };
}

// Apply G2 on top of a net that has already been matched to G1.
//
// Solved numerically. The normal curvature at a boundary station is linear in
// the third control row's position — moving that row along the normal by d
// changes the second derivative by a fixed multiple of d and changes nothing
// else, because the first derivative depends only on the two rows nearer the
// edge. So two evaluations give the exact coefficient, and the step is a
// division. The closed-form B-spline boundary coefficient is a knot-spacing
// expression that is easy to get subtly wrong (squaring the first-derivative
// factor shifts the curvature jump by 3%).
export function applyG2(baseSrf, baseEdge, targetSrf, targetEdge, g1Net, opts = {}) {
  const derivs2 = opts.derivs2;
  if (typeof derivs2 !== 'function') return { ok: false, reason: 'G2 needs a second-derivative evaluator', net: null };
  const blend = Math.max(0, Math.min(1, opts.blend ?? 1));
  const orientation = opts.orientation || 'aligned';
  const bThird = thirdRowIndices(g1Net, baseEdge);
  const tThird = thirdRowIndices(targetSrf.ctrlNet, targetEdge);
  if (!bThird) return { ok: false, reason: 'this surface is only two control points deep across the seam, so it has no third row to solve for — rebuild it deeper to reach G2', net: null };
  if (!tThird) return { ok: false, reason: 'the neighbor is only two control points deep across the seam, so it carries no curvature there to match', net: null };
  const b = edgeRows(g1Net, baseEdge);
  const t = edgeRows(targetSrf.ctrlNet, targetEdge);
  if (b.along !== t.along) return { ok: false, reason: 'the two edges carry different control counts along the seam — harmonise them first', net: null };

  const net = g1Net.map((row) => row.map((cp) => [...cp]));
  const rev = orientation === 'reversed';
  const count = bThird.length;
  // The stations are coupled, so one pass overshoots. Moving row k changes the
  // curvature at its neighbors too — the along-seam basis functions overlap —
  // so solving each station against a target its neighbors are still moving
  // lands past it. On a five-deep patch a single pass takes the base from
  // 0.0415 to -0.012 against a target of 0.0020, overshooting worst at
  // mid-span, where the overlap is greatest.
  //
  // The coupling is linear, so sweeping repeatedly converges (this is
  // Gauss-Seidel on a small, diagonally dominant system). Bounded, and it stops
  // as soon as a sweep stops moving anything.
  const MAX_SWEEPS = 12;
  const SETTLED = 1e-9;
  // The along-seam direction and its knots, so each row is solved at the
  // parameter it governs.
  const alongIsV = baseEdge === 'u0' || baseEdge === 'u1';
  const alongKnots = alongIsV ? baseSrf.knotsV : baseSrf.knotsU;
  const alongDeg = alongIsV ? baseSrf.degV : baseSrf.degU;
  const gre = matchEdgeGreville(alongKnots, alongDeg, count);
  const lo = alongKnots[alongDeg], hi = alongKnots[alongKnots.length - 1 - alongDeg];
  for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
  let worstMove = 0;
  for (let k = 0; k < count; k++) {
    const s = hi > lo ? Math.max(0, Math.min(1, (gre[k] - lo) / (hi - lo))) : 0.5;
    const sT = rev ? 1 - s : s;
    const want = normalCurvatureAcross(targetSrf, targetEdge, sT, derivs2);
    const have = normalCurvatureAcross({ ...baseSrf, ctrlNet: net }, baseEdge, s, derivs2);
    if (!want || !have) continue;
    // The two normals need not point the same way. Each is Su x Sv in its own
    // surface's parametrization, and two patches that meet perfectly can still
    // be built with opposite orientation — which flips the sign of the normal
    // curvature and turns a match into a doubling. Compared through the base's
    // normal, so the quantity means the same thing on both sides.
    const wantKn = (want.N[0] * have.N[0] + want.N[1] * have.N[1] + want.N[2] * have.N[2]) < 0 ? -want.kn : want.kn;

    // One unit probe along the normal gives the exact linear coefficient.
    const [i2, j2] = bThird[k];
    const keep = [...net[i2][j2]];
    const P = euclid(keep), w = weightOf(keep);
    net[i2][j2] = homog([P[0] + have.N[0], P[1] + have.N[1], P[2] + have.N[2]], w);
    const probed = normalCurvatureAcross({ ...baseSrf, ctrlNet: net }, baseEdge, s, derivs2);
    net[i2][j2] = keep;
    if (!probed) continue;
    const slope = probed.kn - have.kn;
    if (Math.abs(slope) < 1e-14) continue; // this row cannot influence the curvature here
    const delta = ((wantKn - have.kn) / slope) * blend;
    if (!Number.isFinite(delta)) continue;
    net[i2][j2] = homog([P[0] + have.N[0] * delta, P[1] + have.N[1] * delta, P[2] + have.N[2] * delta], w);
    worstMove = Math.max(worstMove, Math.abs(delta));
  }
  if (worstMove < SETTLED) break;
  }
  return { ok: true, net };
}

// How much the curvature jumps across the seam.
//
// Measured as the normal curvature in the cross-boundary direction, which is
// exactly the quantity curvature continuity is about and exactly what G2
// solves. Mean curvature is the wrong instrument here: it averages both
// principal directions, so it moves when the along-seam curvature moves — and
// that one is already shared by G0 and has nothing to do with the join.
//
// Relative, because an absolute difference means nothing without a scale:
// 0.001 per mm is enormous on a 5mm fillet and invisible on a 2m panel.
//
// The scale cannot be the larger of the two curvatures alone. Against a
// planar target the target's normal curvature across the seam is exactly zero,
// and a successful G2 drives the base's to zero with it — so a ratio floored at
// 1e-9 divides a residual of 1e-9 by a scale of 1e-9 and returns 1.0, the worst
// reading, when the match is perfect.
//
// So the floor is a curvature on the model's scale: one over the base's own
// size. Where both sides are curved this is the relative measure; where both
// approach flat it becomes an absolute difference expressed in units of the
// surface.
function netSpan(ctrlNet) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const row of ctrlNet) for (const cp of row) for (let k = 0; k < 3; k++) {
    if (cp[k] < lo[k]) lo[k] = cp[k];
    if (cp[k] > hi[k]) hi[k] = cp[k];
  }
  const d = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  return Number.isFinite(d) && d > 0 ? d : 1;
}
// Returns null when it cannot measure, never NaN. A refined or force-
// harmonized seam can carry zero-width knot spans, and a derivative taken there
// is not a number. Stations that cannot be evaluated are skipped, and if none
// survives the result is null ("not measurable") rather than a number.
export function curvatureDeviationAcross(base, baseEdge, target, targetEdge, derivs2, samples = 7) {
  const orientation = edgeOrientation(base.ctrlNet, baseEdge, target.ctrlNet, targetEdge);
  const kRef = 1 / netSpan(base.ctrlNet);
  let worst = 0, measured = 0;
  for (let i = 1; i < samples - 1; i++) { // skip the corners, where a neighboring edge's own behavior intrudes
    const s = i / (samples - 1);
    const sT = orientation === 'reversed' ? 1 - s : s;
    const cb = normalCurvatureAcross(base, baseEdge, s, derivs2);
    const ct = normalCurvatureAcross(target, targetEdge, sT, derivs2);
    if (!cb || !ct || !Number.isFinite(cb.kn) || !Number.isFinite(ct.kn)) continue;
    // Same orientation caveat as the solve: compare through one normal.
    const ctKn = (ct.N[0] * cb.N[0] + ct.N[1] * cb.N[1] + ct.N[2] * cb.N[2]) < 0 ? -ct.kn : ct.kn;
    const scale = Math.max(Math.abs(cb.kn), Math.abs(ctKn), kRef);
    const d = Math.abs(cb.kn - ctKn) / scale;
    if (!Number.isFinite(d)) continue;
    worst = Math.max(worst, d);
    measured++;
  }
  return measured ? worst : null;
}
