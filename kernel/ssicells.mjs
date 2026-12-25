// Finding every intersection of two surfaces, with a proof that none was left
// out. Both surfaces are cut into their own Bezier pieces and the pieces are
// compared pair by pair, halving whichever piece a comparison is stuck on:
//
//   1. Two pieces whose control points are separated by a box or by a slab
//      along either piece's mean normal do not meet. A piece lies inside the
//      convex hull of its control points, so this is a bound and not a sample.
//   2. Two pieces whose normals are never parallel meet, if at all, in one
//      curve that is monotone along a fixed direction T. For two common points
//      p and q, the chord q - p is a combination a*du + b*dv of averages of
//      each piece's own partials, so it is perpendicular to some product of
//      Su-directions with Sv-directions on each side. Bound those products by a
//      cone about n1 (half angle h1) and a cone about n2 (half angle h2): when
//      h1 + h2 is less than the angle between n1 and n2, the chord always has a
//      component of one sign along T = n1 x n2. So every value of T carries at
//      most one common point. (The closed-loop form of this is Sederberg and
//      Meyers 1988 and Hohmeyer 1991; this is the stronger, pointwise form.)
//   3. That makes exclusion checkable. The one curve is traced over the whole
//      range of T the two pieces share, on both pieces extended a little past
//      their own edges. A traced value of T is spent: its only common point is
//      the traced one, inside the pieces or outside. When the trace covers the
//      range, nothing else can be in the pair.
//
// Every traced stretch that lies inside both pieces is handed to the caller as
// a seed. The search is symmetric in the two surfaces and uses no grid, so the
// answer does not depend on which surface is named first or on how fine either
// one is.
//
// Where the surfaces touch with parallel normals no cone separates them. The
// nearest parallel-normal point is solved for and its gap measured. A gap within
// the contact tolerance is reported as a contact (an isolated touch, a crossing
// of two branches, or contact along a curve) and its small neighborhood is not
// searched further. Contact at many unrelated places means the two surfaces
// share area, which no curve can describe; that ends the search at once.
//
// `proven` is true when every pair was settled by 1, 2 and 3. A loop smaller
// than `tiny` is below the search's own floor and is not looked for.

import { add, cross, dot, length, scale, sub } from './vec3.mjs';
import { closestPointOnSurface } from './surface.mjs';

const CELL_INFLATE = 0.5;          // how far past its own edges a piece is extended, as a fraction of its width
const CELL_TRACE_STEPS = 8;        // samples across the shared range of T
const CELL_BUDGET = 150000;        // pair comparisons before the search gives up and says so
const CELL_IN = 1e-9;              // a traced point this far past an edge still counts as on the piece
const CELL_CONTACT_CONE = 0.35;    // solve for a parallel-normal point once both cones are narrower than this, radians
const CELL_OVERLAP_CONTACTS = 24;  // flat contacts at this many separate places: the surfaces share area

const BINOMIAL = [[1]];
for (let n = 1; n <= 24; n++) {
  const r = [1];
  for (let k = 1; k < n; k++) r.push(BINOMIAL[n - 1][k - 1] + BINOMIAL[n - 1][k]);
  r.push(1);
  BINOMIAL.push(r);
}

// Bezier control points of one direction's knot spans, by blossoming: control
// point j of span [a, b] is the blossom at (a repeated p-j, b repeated j).
function spanBlossoms(knots, degree) {
  const spans = [];
  for (let k = degree; k < knots.length - degree - 1; k++) {
    if (!(knots[k + 1] > knots[k])) continue;
    const a = knots[k], b = knots[k + 1], rows = [];
    for (let j = 0; j <= degree; j++) {
      // Weights of control points k-p..k for this Bezier point.
      let w = Array.from({ length: degree + 1 }, (_, i) => { const e = new Float64Array(degree + 1); e[i] = 1; return e; });
      for (let r = 1; r <= degree; r++) {
        const t = r <= degree - j ? a : b;
        const next = [];
        for (let i = degree; i >= r; i--) {
          const gi = k - degree + i;
          const den = knots[gi + degree - r + 1] - knots[gi];
          const al = den > 0 ? (t - knots[gi]) / den : 0;
          const e = new Float64Array(degree + 1);
          for (let m = 0; m <= degree; m++) e[m] = (1 - al) * w[i - 1][m] + al * w[i][m];
          next[i] = e;
        }
        w = next;
      }
      rows.push(w[degree]);
    }
    spans.push({ a, b, first: k - degree, rows });
  }
  return spans;
}

export function bezierPieces(srf) {
  const p = srf.degU, q = srf.degV;
  const su = spanBlossoms(srf.knotsU, p), sv = spanBlossoms(srf.knotsV, q);
  const out = [];
  for (let iu = 0; iu < su.length; iu++) {
    const line = [];
    for (let iv = 0; iv < sv.length; iv++) {
      const U = su[iu], V = sv[iv];
      const H = new Float64Array((p + 1) * (q + 1) * 4);
      for (let i = 0; i <= p; i++) for (let j = 0; j <= q; j++) {
        let x = 0, y = 0, z = 0, w = 0;
        for (let m = 0; m <= p; m++) {
          const wu = U.rows[i][m];
          if (wu === 0) continue;
          const row = srf.ctrlNet[U.first + m];
          for (let n = 0; n <= q; n++) {
            const c = wu * V.rows[j][n];
            if (c === 0) continue;
            const cp = row[V.first + n], h = c * cp[3];
            x += h * cp[0]; y += h * cp[1]; z += h * cp[2]; w += h;
          }
        }
        const o = (i * (q + 1) + j) * 4;
        H[o] = x; H[o + 1] = y; H[o + 2] = z; H[o + 3] = w;
      }
      line.push(makeCell({ p, q }, H, U.a, U.b, V.a, V.b));
    }
    out.push(line);
  }
  return out;
}

function makeCell(deg, H, u0, u1, v0, v1) {
  const cell = { p: deg.p, q: deg.q, H, u0, u1, v0, v1, lo: null, hi: null, size: 0, pts: null, kids: null, wide: undefined, mean: undefined };
  const n = H.length / 4;
  const pts = new Float64Array(n * 3);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) {
    const w = H[4 * i + 3];
    for (let k = 0; k < 3; k++) {
      const x = H[4 * i + k] / w;
      pts[3 * i + k] = x;
      if (x < lo[k]) lo[k] = x;
      if (x > hi[k]) hi[k] = x;
    }
  }
  cell.pts = pts; cell.lo = lo; cell.hi = hi;
  cell.size = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  return cell;
}

// A binary tree over the Bezier pieces, so a surface of thousands of pieces is
// discarded by a few box tests.
function cellTree(pieces, i0, i1, j0, j1) {
  if (i1 - i0 === 1 && j1 - j0 === 1) return pieces[i0][j0];
  let a, b;
  if (i1 - i0 >= j1 - j0) { const m = (i0 + i1) >> 1; a = cellTree(pieces, i0, m, j0, j1); b = cellTree(pieces, m, i1, j0, j1); }
  else { const m = (j0 + j1) >> 1; a = cellTree(pieces, i0, i1, j0, m); b = cellTree(pieces, i0, i1, m, j1); }
  const lo = [0, 1, 2].map((k) => Math.min(a.lo[k], b.lo[k])), hi = [0, 1, 2].map((k) => Math.max(a.hi[k], b.hi[k]));
  return { group: true, kids: [a, b], lo, hi, size: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) };
}

// The same polynomial piece over the parameter range [s0, s1] x [t0, t1] of
// itself. Ranges past 0 and 1 extend it along its own polynomial.
function cellRange(cell, s0, s1, t0, t1) {
  const { p, q } = cell;
  let H = cell.H;
  if (s0 !== 0 || s1 !== 1) {
    const out = new Float64Array(H.length);
    const tmp = new Float64Array(p + 1);
    for (let j = 0; j <= q; j++) for (let c = 0; c < 4; c++) for (let m = 0; m <= p; m++) {
      for (let i = 0; i <= p; i++) tmp[i] = H[(i * (q + 1) + j) * 4 + c];
      for (let r = 1; r <= p; r++) {
        const t = r <= p - m ? s0 : s1;
        for (let i = 0; i <= p - r; i++) tmp[i] = (1 - t) * tmp[i] + t * tmp[i + 1];
      }
      out[(m * (q + 1) + j) * 4 + c] = tmp[0];
    }
    H = out;
  }
  if (t0 !== 0 || t1 !== 1) {
    const out = new Float64Array(H.length);
    const tmp = new Float64Array(q + 1);
    for (let i = 0; i <= p; i++) for (let c = 0; c < 4; c++) for (let m = 0; m <= q; m++) {
      for (let j = 0; j <= q; j++) tmp[j] = H[(i * (q + 1) + j) * 4 + c];
      for (let r = 1; r <= q; r++) {
        const t = r <= q - m ? t0 : t1;
        for (let j = 0; j <= q - r; j++) tmp[j] = (1 - t) * tmp[j] + t * tmp[j + 1];
      }
      out[(i * (q + 1) + m) * 4 + c] = tmp[0];
    }
    H = out;
  }
  return H;
}

function splitCell(cell) {
  if (cell.kids) return cell.kids;
  const { p, q, pts } = cell;
  // Halve the direction the piece is longer in, measured on its control net.
  let lu = 0, lv = 0;
  const d = (a, b) => Math.hypot(pts[3 * a] - pts[3 * b], pts[3 * a + 1] - pts[3 * b + 1], pts[3 * a + 2] - pts[3 * b + 2]);
  for (let j = 0; j <= q; j++) { let s = 0; for (let i = 0; i < p; i++) s += d(i * (q + 1) + j, (i + 1) * (q + 1) + j); lu = Math.max(lu, s); }
  for (let i = 0; i <= p; i++) { let s = 0; for (let j = 0; j < q; j++) s += d(i * (q + 1) + j, i * (q + 1) + j + 1); lv = Math.max(lv, s); }
  if (lu >= lv) {
    const m = (cell.u0 + cell.u1) / 2;
    cell.kids = [makeCell(cell, cellRange(cell, 0, 0.5, 0, 1), cell.u0, m, cell.v0, cell.v1), makeCell(cell, cellRange(cell, 0.5, 1, 0, 1), m, cell.u1, cell.v0, cell.v1)];
  } else {
    const m = (cell.v0 + cell.v1) / 2;
    cell.kids = [makeCell(cell, cellRange(cell, 0, 1, 0, 0.5), cell.u0, cell.u1, cell.v0, m), makeCell(cell, cellRange(cell, 0, 1, 0.5, 1), cell.u0, cell.u1, m, cell.v1)];
  }
  return cell.kids;
}

// An edge that is one point (a pole) cannot be extended past: the partial along
// it changes sign there.
function edgeIsPoint(cell, edge) {
  const { p, q, pts } = cell;
  const ids = [];
  if (edge === 'u0' || edge === 'u1') { const i = edge === 'u0' ? 0 : p; for (let j = 0; j <= q; j++) ids.push(i * (q + 1) + j); }
  else { const j = edge === 'v0' ? 0 : q; for (let i = 0; i <= p; i++) ids.push(i * (q + 1) + j); }
  const a = ids[0];
  for (const b of ids) if (Math.hypot(pts[3 * a] - pts[3 * b], pts[3 * a + 1] - pts[3 * b + 1], pts[3 * a + 2] - pts[3 * b + 2]) > cell.size * 1e-7) return false;
  return true;
}

// The directions a partial can take over a piece, as control vectors: every
// value is a positive combination of them. For a rational piece S = P/w the
// partial is (P' w - P w') / w^2, whose numerator is a Bezier form of its own.
function partialVectors(H, p, q, along) {
  const cols = q + 1;
  let wMin = Infinity, wMax = -Infinity;
  for (let i = 3; i < H.length; i += 4) { if (H[i] < wMin) wMin = H[i]; if (H[i] > wMax) wMax = H[i]; }
  if (!(wMin > 0)) return null;
  const at = (i, j) => (i * cols + j) * 4;
  const pD = along === 0 ? p - 1 : p, qD = along === 0 ? q : q - 1;
  if (pD < 0 || qD < 0) return null;
  const D = new Float64Array((pD + 1) * (qD + 1) * 4);
  // About the piece's own middle, which keeps P w' small beside P' w.
  let cx = 0, cy = 0, cz = 0, cw = 0;
  for (let i = 0; i < H.length; i += 4) { cx += H[i]; cy += H[i + 1]; cz += H[i + 2]; cw += H[i + 3]; }
  cx /= cw; cy /= cw; cz /= cw;
  const G = new Float64Array(H.length);
  for (let i = 0; i < H.length; i += 4) { const w = H[i + 3]; G[i] = H[i] - cx * w; G[i + 1] = H[i + 1] - cy * w; G[i + 2] = H[i + 2] - cz * w; G[i + 3] = w; }
  for (let i = 0; i <= pD; i++) for (let j = 0; j <= qD; j++) for (let c = 0; c < 4; c++) {
    D[(i * (qD + 1) + j) * 4 + c] = (along === 0 ? G[at(i + 1, j) + c] : G[at(i, j + 1) + c]) - G[at(i, j) + c];
  }
  const out = [];
  if (wMax - wMin <= wMax * 1e-13) {
    for (let i = 0; i < D.length; i += 4) out.push([D[i], D[i + 1], D[i + 2]]);
    return out;
  }
  const P = pD + p, Q = qD + q;
  for (let k = 0; k <= P; k++) for (let l = 0; l <= Q; l++) {
    let x = 0, y = 0, z = 0;
    for (let i = Math.max(0, k - p); i <= Math.min(pD, k); i++) {
      const bu = BINOMIAL[pD][i] * BINOMIAL[p][k - i];
      for (let j = Math.max(0, l - q); j <= Math.min(qD, l); j++) {
        const b = bu * BINOMIAL[qD][j] * BINOMIAL[q][l - j];
        const d = (i * (qD + 1) + j) * 4, g = at(k - i, l - j);
        x += b * (D[d] * G[g + 3] - G[g] * D[d + 3]);
        y += b * (D[d + 1] * G[g + 3] - G[g + 1] * D[d + 3]);
        z += b * (D[d + 2] * G[g + 3] - G[g + 2] * D[d + 3]);
      }
    }
    out.push([x, y, z]);
  }
  return out;
}

function dropZero(list) {
  let m = 0;
  for (const a of list) m = Math.max(m, length(a));
  return m > 0 ? list.filter((a) => length(a) > m * 1e-11) : [];
}

// The cone holding every product of an Su-direction with an Sv-direction.
function normalCone(H, p, q) {
  const A = partialVectors(H, p, q, 0), B = partialVectors(H, p, q, 1);
  if (!A || !B) return null;
  const a = dropZero(A), b = dropZero(B);
  if (!a.length || !b.length) return null;
  const ns = [];
  const axis = [0, 0, 0];
  for (const x of a) for (const y of b) {
    const n = cross(x, y), l = length(n);
    if (!(l > 1e-10 * length(x) * length(y))) return null;
    const m = [n[0] / l, n[1] / l, n[2] / l];
    ns.push(m); axis[0] += m[0]; axis[1] += m[1]; axis[2] += m[2];
  }
  const l = length(axis);
  if (!(l > 1e-6 * ns.length)) return null;
  const ax = scale(axis, 1 / l);
  let c = 1;
  for (const n of ns) { const d = dot(n, ax); if (d < c) c = d; if (c <= 0) return null; }
  return { axis: ax, half: c >= 1 ? 0 : Math.acos(c) };
}

// The piece extended past its edges, with its normal cone.
function wideCell(cell) {
  if (cell.wide !== undefined) return cell.wide;
  const e = CELL_INFLATE;
  const s0 = edgeIsPoint(cell, 'u0') ? 0 : -e, s1 = edgeIsPoint(cell, 'u1') ? 1 : 1 + e;
  const t0 = edgeIsPoint(cell, 'v0') ? 0 : -e, t1 = edgeIsPoint(cell, 'v1') ? 1 : 1 + e;
  const cone = normalCone(cellRange(cell, s0, s1, t0, t1), cell.p, cell.q);
  cell.wide = cone ? { cone, s0, s1, t0, t1 } : null;
  return cell.wide;
}

// The mean normal, for the slab test: any direction is sound, a good one is fast.
function meanNormal(cell) {
  if (cell.mean !== undefined) return cell.mean;
  const { p, q, pts } = cell, o = (i, j) => 3 * (i * (q + 1) + j);
  const P = (k) => [pts[k], pts[k + 1], pts[k + 2]];
  const n = cross(sub(P(o(p, q)), P(o(0, 0))), sub(P(o(0, q)), P(o(p, 0))));
  const l = length(n);
  cell.mean = l > cell.size * cell.size * 1e-12 ? scale(n, 1 / l) : null;
  return cell.mean;
}

function extentAlong(cell, d) {
  const pts = cell.pts;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < pts.length; i += 3) {
    const x = pts[i] * d[0] + pts[i + 1] * d[1] + pts[i + 2] * d[2];
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
}

function apartAlong(a, b, d, pad) {
  const x = extentAlong(a, d), y = extentAlong(b, d);
  return x[0] > y[1] + pad || y[0] > x[1] + pad;
}

// The normal at the middle of each edge of a piece, with the point it stands on.
function edgeNormals(cell) {
  if (cell.edges) return cell.edges;
  cell.edges = [];
  for (const at of [[0, 0.5], [1, 0.5], [0.5, 0], [0.5, 1]]) {
    const E = cellEval(cell, ...at), n = cross(E.Su, E.Sv), l = length(n);
    if (l > 1e-9 * length(E.Su) * length(E.Sv)) cell.edges.push({ at, P: E.P, n: scale(n, 1 / l) });
  }
  return cell.edges;
}

// Two pieces on either side of one plane meet only in that plane. The plane to try
// is the tangent plane at an edge: a fillet ends on the face it rounds along a whole
// edge of itself, and left to the search that edge would be divided until every bit
// of it was a contact. The pieces are taken extended past their edges: a curve that
// crosses exactly along a piece's own edge also leaves the piece on one side, and
// only the extension shows it going through. A plane both pieces lie in says nothing.
// Returns where they touch, or null when no such plane is found.
function eitherSide(a, b, wa, wb, pad) {
  for (const cell of [a, b]) for (const e of edgeNormals(cell)) {
    const x = extentAlong(a, e.n), y = extentAlong(b, e.n);
    if (x[1] - x[0] <= 4 * pad && y[1] - y[0] <= 4 * pad) continue;
    const sign = x[0] >= y[1] - pad ? 1 : y[0] >= x[1] - pad ? -1 : 0;
    if (!sign) continue;
    const X = reachPast(a, wa, x, e.n), Y = reachPast(b, wb, y, e.n);
    if (X && Y && (sign > 0 ? X[0] >= Y[1] - 4 * pad : Y[0] >= X[1] - 4 * pad)) return { ...e, onA: cell === a };
  }
  return null;
}

// A piece's extent along d with its extensions. Each extension is a piece of its own,
// divided from the rest at the edge: an arc tangent to a plane at that edge has both
// its halves on one side of it, and the control points of the two taken as one arc
// do not. Null where an extension has no positive weights to bound it by.
function reachPast(cell, w, inside, d) {
  if (!w.past) {
    w.past = [];
    for (const [s0, s1] of [[w.s0, 0], [0, 1], [1, w.s1]]) for (const [t0, t1] of [[w.t0, 0], [0, 1], [1, w.t1]]) {
      if (s0 === s1 || t0 === t1 || (s0 === 0 && s1 === 1 && t0 === 0 && t1 === 1)) continue;
      const H = cellRange(cell, s0, s1, t0, t1), pts = new Float64Array(H.length / 4 * 3);
      for (let i = 0, k = 0; i < H.length; i += 4) {
        if (!(H[i + 3] > 0)) return (w.past = [null]) && null;
        for (let c = 0; c < 3; c++) pts[k++] = H[i + c] / H[i + 3];
      }
      w.past.push({ pts });
    }
  }
  let [lo, hi] = inside;
  for (const p of w.past) { if (!p) return null; const x = extentAlong(p, d); lo = Math.min(lo, x[0]); hi = Math.max(hi, x[1]); }
  return [lo, hi];
}

function boxesApart(a, b, pad) {
  for (let k = 0; k < 3; k++) if (a.lo[k] > b.hi[k] + pad || b.lo[k] > a.hi[k] + pad) return true;
  return false;
}

// Position and both partials at local parameters (s, t), optionally the second
// partials. Local parameters outside 0..1 extend the polynomial.
function pieceBasis(n, t, der) {
  const b = new Float64Array(n + 1);
  const m = n - der;
  if (m < 0) return b;
  const low = new Float64Array(m + 1);
  low[0] = 1;
  for (let k = 1; k <= m; k++) { let s = 0; for (let i = 0; i < k; i++) { const x = low[i]; low[i] = s + (1 - t) * x; s = t * x; } low[k] = s; }
  if (der === 0) return low;
  if (der === 1) { for (let i = 0; i <= m; i++) { b[i] -= n * low[i]; b[i + 1] += n * low[i]; } return b; }
  for (let i = 0; i <= m; i++) { const c = n * (n - 1) * low[i]; b[i] += c; b[i + 1] -= 2 * c; b[i + 2] += c; }
  return b;
}
function cellEval(cell, s, t, second = false) {
  const { p, q, H } = cell;
  const bu = pieceBasis(p, s, 0), du = pieceBasis(p, s, 1), bv = pieceBasis(q, t, 0), dv = pieceBasis(q, t, 1);
  const sum = (a, b) => {
    let x = 0, y = 0, z = 0, w = 0;
    for (let i = 0; i <= p; i++) for (let j = 0; j <= q; j++) {
      const c = a[i] * b[j], o = (i * (q + 1) + j) * 4;
      x += c * H[o]; y += c * H[o + 1]; z += c * H[o + 2]; w += c * H[o + 3];
    }
    return [x, y, z, w];
  };
  const A = sum(bu, bv), U = sum(du, bv), V = sum(bu, dv), w = A[3];
  const P = [A[0] / w, A[1] / w, A[2] / w];
  const der = (D) => [(D[0] - D[3] * P[0]) / w, (D[1] - D[3] * P[1]) / w, (D[2] - D[3] * P[2]) / w];
  const out = { P, Su: der(U), Sv: der(V) };
  if (second) {
    const ddu = pieceBasis(p, s, 2), ddv = pieceBasis(q, t, 2);
    const UU = sum(ddu, bv), VV = sum(bu, ddv), UV = sum(du, dv);
    const d2 = (D, wa, Sa, wb, Sb) => [0, 1, 2].map((k) => (D[k] - D[3] * P[k] - wa * Sb[k] - wb * Sa[k]) / w);
    out.Suu = d2(UU, U[3], out.Su, U[3], out.Su);
    out.Svv = d2(VV, V[3], out.Sv, V[3], out.Sv);
    out.Suv = d2(UV, U[3], out.Su, V[3], out.Sv);
  }
  return out;
}

function solve4(M) {
  for (let c = 0; c < 4; c++) {
    let piv = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (!(Math.abs(M[piv][c]) > 1e-300)) return null;
    if (piv !== c) [M[c], M[piv]] = [M[piv], M[c]];
    const row = M[c];
    for (let r = 0; r < 4; r++) {
      if (r === c) continue;
      const f = M[r][c] / row[c];
      if (f === 0) continue;
      for (let k = c; k < 5; k++) M[r][k] -= f * row[k];
    }
  }
  const x = [M[0][4] / M[0][0], M[1][4] / M[1][1], M[2][4] / M[2][2], M[3][4] / M[3][3]];
  return x.every(Number.isFinite) ? x : null;
}

// The common point of both pieces on the plane T.x = c, from a starting guess.
function commonPointAt(a, b, T, c, guess, tol) {
  let x = guess.slice();
  let last = Infinity;
  for (let it = 0; it < 16; it++) {
    const A = cellEval(a, x[0], x[1]), B = cellEval(b, x[2], x[3]);
    const r = sub(A.P, B.P), h = dot(A.P, T) - c;
    const err = Math.max(length(r), Math.abs(h));
    if (err <= tol) return { x, P: A.P };
    if (!(err < last * 4)) return null;
    last = err;
    const d = solve4([
      [A.Su[0], A.Sv[0], -B.Su[0], -B.Sv[0], -r[0]],
      [A.Su[1], A.Sv[1], -B.Su[1], -B.Sv[1], -r[1]],
      [A.Su[2], A.Sv[2], -B.Su[2], -B.Sv[2], -r[2]],
      [dot(A.Su, T), dot(A.Sv, T), 0, 0, -h],
    ]);
    if (!d) return null;
    for (let k = 0; k < 4; k++) { x[k] += d[k]; if (!(Math.abs(x[k] - 0.5) < 4)) return null; }
  }
  return null;
}

// The pair's one curve over the range of T both pieces reach. Returns whether
// the whole range was traced and the stretches that lie inside both pieces.
function traceShared(a, b, wa, wb, T, lo, hi, tol) {
  const inWide = (x) => x[0] >= wa.s0 - CELL_IN && x[0] <= wa.s1 + CELL_IN && x[1] >= wa.t0 - CELL_IN && x[1] <= wa.t1 + CELL_IN
    && x[2] >= wb.s0 - CELL_IN && x[2] <= wb.s1 + CELL_IN && x[3] >= wb.t0 - CELL_IN && x[3] <= wb.t1 + CELL_IN;
  const step = (hi - lo) / CELL_TRACE_STEPS;
  const mid = (lo + hi) / 2;
  const start = commonPointAt(a, b, T, mid, [0.5, 0.5, 0.5, 0.5], tol);
  if (!start || !inWide(start.x)) return { covered: false, runs: [], touched: false };
  const walk = (sign) => {
    const out = [];
    let prev = null, cur = start, c = mid;
    const end = sign > 0 ? hi : lo;
    while (sign > 0 ? c < end - step * 1e-9 : c > end + step * 1e-9) {
      const next = sign > 0 ? Math.min(end, c + step) : Math.max(end, c - step);
      const guess = prev ? cur.x.map((v, k) => v + (v - prev.x[k])) : cur.x;
      let hit = commonPointAt(a, b, T, next, guess, tol);
      if (!hit && prev) hit = commonPointAt(a, b, T, next, cur.x, tol);
      if (!hit || !inWide(hit.x)) return { out, done: false };
      out.push(hit);
      prev = cur; cur = hit; c = next;
    }
    return { out, done: true };
  };
  const f = walk(1), g = walk(-1);
  const line = [...g.out.reverse(), start, ...f.out];
  // Each traced segment clipped to the two pieces themselves: a stretch that
  // enters and leaves between two samples is still seen.
  const runs = [];
  let open = null;
  for (let i = 0; i + 1 < line.length; i++) {
    const p = line[i].x, q = line[i + 1].x;
    let t0 = 0, t1 = 1;
    for (let k = 0; k < 4 && t0 <= t1; k++) {
      const d = q[k] - p[k], l = -CELL_IN - p[k], h = 1 + CELL_IN - p[k];
      if (Math.abs(d) < 1e-15) { if (l > 0 || h < 0) t1 = -1; continue; }
      t0 = Math.max(t0, Math.min(l / d, h / d)); t1 = Math.min(t1, Math.max(l / d, h / d));
    }
    if (!(t1 >= t0)) { open = null; continue; }
    const piece = { i, t0, t1, len: (t1 - t0) };
    if (open && t0 <= 0) { open.push(piece); } else { open = [piece]; runs.push(open); }
    if (t1 < 1) open = null;
  }
  const seeds = runs.map((r) => {
    const m = r.reduce((best, x) => (x.len > best.len ? x : best), r[0]);
    const t = (m.t0 + m.t1) / 2, p = line[m.i], q = line[m.i + 1];
    const guess = p.x.map((v, k) => v + (q.x[k] - v) * t);
    const c = dot(p.P, T) + (dot(q.P, T) - dot(p.P, T)) * t;
    return commonPointAt(a, b, T, c, guess, tol) || { x: guess, P: p.P };
  });
  return { covered: f.done && g.done, runs: seeds, touched: true };
}

// The normal equations of a scaled 4x4 system, with a floor under them.
function damped(M) {
  const R = M.map((r) => { const l = Math.hypot(r[0], r[1], r[2], r[3]) || 1; return r.map((x) => x / l); });
  return [0, 1, 2, 3].map((i) => [0, 1, 2, 3, 4].map((j) => { let s = i === j ? 1e-3 : 0; for (let k = 0; k < 4; k++) s += R[k][i] * R[k][j]; return s; }));
}

// Where the two pieces' normals are parallel, with the line between the points
// along them: the place a small loop would close around, or a touch. Returns the
// gap, and the two principal curvatures of one piece relative to the other.
//
// Along a curve of contact the equations lose one direction, and a plain step
// runs away along it. `held` damps every step, which leaves that direction alone
// and still closes the others: the nearest point of the contact curve.
function parallelPoint(a, b, held = false) {
  let x = [0.5, 0.5, 0.5, 0.5];
  for (let it = 0; it < (held ? 30 : 20); it++) {
    const A = cellEval(a, x[0], x[1], true), B = cellEval(b, x[2], x[3], true);
    const r = sub(A.P, B.P), n = cross(B.Su, B.Sv), nl = length(n);
    if (!(nl > 0)) return null;
    const f = [dot(r, B.Su), dot(r, B.Sv), dot(A.Su, n) / nl, dot(A.Sv, n) / nl];
    const nu = add(cross(B.Suu, B.Sv), cross(B.Su, B.Suv)), nv = add(cross(B.Suv, B.Sv), cross(B.Su, B.Svv));
    const M = [
      [dot(A.Su, B.Su), dot(A.Sv, B.Su), -dot(B.Su, B.Su) + dot(r, B.Suu), -dot(B.Sv, B.Su) + dot(r, B.Suv), -f[0]],
      [dot(A.Su, B.Sv), dot(A.Sv, B.Sv), -dot(B.Su, B.Sv) + dot(r, B.Suv), -dot(B.Sv, B.Sv) + dot(r, B.Svv), -f[1]],
      [dot(A.Suu, n) / nl, dot(A.Suv, n) / nl, dot(A.Su, nu) / nl, dot(A.Su, nv) / nl, -f[2]],
      [dot(A.Suv, n) / nl, dot(A.Svv, n) / nl, dot(A.Sv, nu) / nl, dot(A.Sv, nv) / nl, -f[3]],
    ];
    const d = solve4(held ? damped(M) : M);
    if (!d) return held ? null : { flat: true };
    let worst = 0;
    for (let k = 0; k < 4; k++) { worst = Math.max(worst, Math.abs(d[k])); x[k] += Math.max(-0.5, Math.min(0.5, d[k])); if (!(Math.abs(x[k] - 0.5) < 3)) return null; }
    if (worst < 1e-12) break;
    if (held && worst < 1e-7) break;
    if (it === (held ? 29 : 19) && worst > (held ? 1e-5 : 1e-6)) return null;
  }
  const A = cellEval(a, x[0], x[1], true), B = cellEval(b, x[2], x[3], true);
  const n = scale(cross(B.Su, B.Sv), 1 / (length(cross(B.Su, B.Sv)) || 1));
  const gap = dot(sub(A.P, B.P), n);
  if (held) {
    const m = cross(A.Su, A.Sv), l = length(m);
    if (!(l > 0) || length(cross(m, n)) > 1e-5 * l || length(sub(A.P, B.P)) > Math.abs(gap) + a.size * 1e-6) return null;
  }
  // Second fundamental forms of both in one tangent frame (e1, e2).
  const e1 = scale(B.Su, 1 / (length(B.Su) || 1)), e2 = cross(n, e1);
  const form = (E) => {
    const g = [[dot(E.Su, e1), dot(E.Sv, e1)], [dot(E.Su, e2), dot(E.Sv, e2)]];
    const det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if (!(Math.abs(det) > 0)) return null;
    const iv = [[g[1][1] / det, -g[0][1] / det], [-g[1][0] / det, g[0][0] / det]];
    const L = dot(E.Suu, n), M = dot(E.Suv, n), N = dot(E.Svv, n);
    const q = (a1, b1, a2, b2) => L * a1 * a2 + M * (a1 * b2 + a2 * b1) + N * b1 * b2;
    return [q(iv[0][0], iv[1][0], iv[0][0], iv[1][0]), q(iv[0][0], iv[1][0], iv[0][1], iv[1][1]), q(iv[0][1], iv[1][1], iv[0][1], iv[1][1])];
  };
  const fa = form(A), fb = form(B);
  if (!fa || !fb) return null;
  const h = [fa[0] - fb[0], fa[1] - fb[1], fa[2] - fb[2]];
  const m = (h[0] + h[2]) / 2, r = Math.hypot((h[0] - h[2]) / 2, h[1]);
  return { x, gap, P: A.P, k1: m - r, k2: m + r };
}

// The poles of a surface: { ax, at, cells }, the pieces whose `ax` parameter ends
// in one point at local value `at`.
function polesOf(pieces) {
  const nu = pieces.length, nv = pieces[0].length, col = (j) => pieces.map((r) => r[j]);
  return [['u0', 0, 0, pieces[0]], ['u1', 0, 1, pieces[nu - 1]], ['v0', 1, 0, col(0)], ['v1', 1, 1, col(nv - 1)]]
    .filter(([e, , , cells]) => cells.every((c) => edgeIsPoint(c, e))).map(([, ax, at, cells]) => ({ ax, at, cells }));
}

// The nearest point of a piece to p, from a guess: local parameters, the normal
// there and the signed distance along it.
function footOn(b, p, from) {
  let y = from.slice();
  for (let it = 0; it < 16; it++) {
    const B = cellEval(b, y[0], y[1]), r = sub(p, B.P), E = dot(B.Su, B.Su), F = dot(B.Su, B.Sv), G = dot(B.Sv, B.Sv), det = E * G - F * F;
    if (!(det > 1e-14 * E * G)) return null;
    const f = dot(r, B.Su), g = dot(r, B.Sv), du = (f * G - g * F) / det, dv = (g * E - f * F) / det;
    y = [y[0] + du, y[1] + dv];
    if (!(Math.abs(y[0] - 0.5) < 3 && Math.abs(y[1] - 0.5) < 3)) return null;
    if (Math.abs(du) + Math.abs(dv) < 1e-12) break;
  }
  const B = cellEval(b, y[0], y[1]), n = cross(B.Su, B.Sv), l = length(n);
  return l > 0 ? { y, n: scale(n, 1 / l), gap: dot(sub(p, B.P), n) / l } : null;
}

// A touch at a pole. No parallel-normal point can be solved for there, because
// the partials give a pole no normal: its tangent plane is the limit of the
// directions leaving it. The pole is projected onto the other surface's piece;
// when it lies on it, every direction leaves along the other's tangent plane, and
// the surface bends away to one side all the way round, the two meet there in
// that point alone; where it neither nears nor leaves the other surface along some
// direction, a curve of contact runs through the pole. Left to the search, the ring round the pole where the gap is
// below the search's own tolerance would be divided without end.
function poleTouch({ ax, at, cells }, b, gapMax) {
  const local = (r, k) => { const x = at ? 1 - r : r; return ax === 0 ? [x, k] : [k, x]; };
  const P = cellEval(cells[0], ...local(0, 0.5)).P, on = footOn(b, P, [0.5, 0.5]);
  if (!on || Math.abs(on.gap) > gapMax || on.y.some((v) => v < -1e-6 || v > 1 + 1e-6)) return null;
  let side = 0, along = false;
  for (const a of cells) for (const k of [0, 0.25, 0.5, 0.75, 1]) {
    const A = cellEval(a, ...local(0, k)), t = ax === 0 ? A.Su : A.Sv, l = length(t);
    if (!(l > 0) || Math.abs(dot(t, on.n)) > 1e-6 * l) return null;
    for (const r of [0.004, 0.015, 0.05]) {
      const q = cellEval(a, ...local(r, k)).P, f = footOn(b, q, on.y), d = length(sub(q, P));
      if (!f) return null;
      const bend = (f.gap - on.gap) / (d * d) * a.size;
      if (!(Math.abs(bend) > 1e-4)) { along = true; continue; }
      if (side && Math.sign(bend) !== side) return null;
      side = Math.sign(bend);
    }
  }
  if (!side) return null;
  return { P, kind: along ? 'curve' : 'touch', gap: on.gap, cell: cells[0], at: local(0, 0.5), foot: on.y };
}

/**
 * Settle every pair of pieces of two surfaces.
 *
 * `onPoint({u1, v1, u2, v2})` receives one point of every stretch of
 *   intersection found, in the surfaces' own parameters. The caller decides
 *   whether it is on a curve it already has.
 * `opts.scale`   the pair's size; `opts.tiny` the size of loop not looked for;
 * `opts.contact` the gap that counts as touching; `opts.budget` pair limit.
 *
 * Returns { proven, met, pairs, contacts, overlap, unresolved }. `contacts` is
 * [{ kind: 'touch' | 'crossing' | 'curve', point, gap, u1, v1, u2, v2 }];
 * `unresolved` is where the budget ran out, as points.
 */
export function searchPieces(srf1, srf2, onPoint, opts = {}) {
  const size = opts.scale ?? 1;
  const pad = size * 1e-9, tol = Math.max(size * 1e-13, 1e-13);
  const tiny = opts.tiny ?? Math.max(size * 1e-7, 1e-5);
  const contactGap = opts.contact ?? 1e-6;
  const budget = opts.budget ?? CELL_BUDGET;
  const zone = size * 1e-3, curveZone = size / 200;
  const p1 = bezierPieces(srf1), p2 = bezierPieces(srf2);
  if (!p1.length || !p2.length || !p1[0].length || !p2[0].length) return { proven: false, met: false, pairs: 0, contacts: [], overlap: false, unresolved: [] };
  const contacts = [];
  const stack = [[cellTree(p1, 0, p1.length, 0, p1[0].length), cellTree(p2, 0, p2.length, 0, p2[0].length)]];
  let pairs = 0, met = false, overlap = false;
  const uv = (a, b, x) => ({
    u1: a.u0 + (a.u1 - a.u0) * Math.max(0, Math.min(1, x[0])), v1: a.v0 + (a.v1 - a.v0) * Math.max(0, Math.min(1, x[1])),
    u2: b.u0 + (b.u1 - b.u0) * Math.max(0, Math.min(1, x[2])), v2: b.v0 + (b.v1 - b.v0) * Math.max(0, Math.min(1, x[3])),
  });
  const near = (cell, p, d) => {
    let s = 0;
    for (let k = 0; k < 3; k++) { const g = Math.max(cell.lo[k] - p[k], 0, p[k] - cell.hi[k]); s += g * g; }
    return s <= d * d;
  };
  for (const [mine, other, first] of [[p1, p2, true], [p2, p1, false]]) for (const pole of polesOf(mine)) for (const b of other.flat()) {
    const k = boxesApart(pole.cells[0], b, pad) ? null : poleTouch(pole, b, contactGap);
    if (!k || contacts.some((c) => length(sub(c.point, k.P)) < zone)) continue;
    contacts.push({ kind: k.kind, point: k.P, gap: k.gap, ...(first ? uv(k.cell, b, [...k.at, ...k.foot]) : uv(b, k.cell, [...k.foot, ...k.at])) });
  }
  while (stack.length) {
    const [a, b] = stack.pop();
    if (boxesApart(a, b, pad)) continue;
    if (++pairs > budget) { stack.push([a, b]); break; }
    if (a.group || b.group) {
      const splitA = a.group && (!b.group || a.size >= b.size);
      if (splitA) { stack.push([a.kids[0], b], [a.kids[1], b]); } else { stack.push([a, b.kids[0]], [a, b.kids[1]]); }
      continue;
    }
    const na = meanNormal(a), nb = meanNormal(b);
    if ((na && apartAlong(a, b, na, pad)) || (nb && apartAlong(a, b, nb, pad))) continue;
    const big = Math.max(a.size, b.size);
    if (contacts.length && contacts.some((c) => big <= (c.kind === 'curve' ? curveZone : zone) * 1.01 && near(a, c.point, big) && near(b, c.point, big))) continue;
    const wa = wideCell(a), wb = wideCell(b);
    let splitA = a.size >= b.size;
    if (wa && wb) {
      const c = dot(wa.cone.axis, wb.cone.axis);
      const between = Math.acos(Math.min(1, Math.abs(c)));
      if (wa.cone.half + wb.cone.half < between * 0.999) {
        const T = (() => { const t = cross(wa.cone.axis, wb.cone.axis); return scale(t, 1 / length(t)); })();
        const x = extentAlong(a, T), y = extentAlong(b, T);
        const lo = Math.max(x[0], y[0]) - pad, hi = Math.min(x[1], y[1]) + pad;
        if (lo > hi) continue;
        if (apartAlong(a, b, cross(T, wa.cone.axis), pad) || apartAlong(a, b, cross(T, wb.cone.axis), pad)) continue;
        const r = traceShared(a, b, wa, wb, T, lo, hi, tol);
        for (const s of r.runs) { met = true; onPoint(uv(a, b, s.x)); }
        if (r.covered || big < tiny) continue;
      } else {
        const side = eitherSide(a, b, wa, wb, pad);
        if (side) {
          const on = footOn(side.onA ? b : a, side.P, [0.5, 0.5]);
          if (on && Math.abs(on.gap) <= contactGap && on.y.every((v) => v >= -CELL_IN && v <= 1 + CELL_IN) && !contacts.some((c) => c.kind === 'curve' && length(sub(c.point, side.P)) < curveZone * 0.5)) {
            contacts.push({ kind: 'curve', point: side.P, gap: on.gap, ...uv(a, b, side.onA ? [...side.at, ...on.y] : [...on.y, ...side.at]) });
          }
          continue;
        }
        if (wa.cone.half < CELL_CONTACT_CONE && wb.cone.half < CELL_CONTACT_CONE) {
          const isIn = (k) => k?.x && k.x[0] >= wa.s0 && k.x[0] <= wa.s1 && k.x[1] >= wa.t0 && k.x[1] <= wa.t1 && k.x[2] >= wb.s0 && k.x[2] <= wb.s1 && k.x[3] >= wb.t0 && k.x[3] <= wb.t1;
          let k = parallelPoint(a, b);
          if (k?.flat || (big <= curveZone && !isIn(k))) k = parallelPoint(a, b, true);
          if (isIn(k)) {
            const kMax = Math.max(Math.abs(k.k1), Math.abs(k.k2)), kMin = Math.min(Math.abs(k.k1), Math.abs(k.k2));
            const flat = kMin * size < 1e-5 || kMin < kMax * 1e-5;
            if (Math.abs(k.gap) <= contactGap) {
              const kind = flat ? 'curve' : k.k1 * k.k2 > 0 ? 'touch' : 'crossing';
              if (!contacts.some((c) => c.kind === kind && length(sub(c.point, k.P)) < (flat ? curveZone * 0.5 : zone))) {
                // A foot in a piece's inflated margin belongs to the piece beside it,
                // whose parameters the clamp does not give: they are read off the point.
                const at = uv(a, b, k.x);
                if (k.x[0] < 0 || k.x[0] > 1 || k.x[1] < 0 || k.x[1] > 1) { const c = closestPointOnSurface(srf1, k.P); at.u1 = c.u; at.v1 = c.v; }
                if (k.x[2] < 0 || k.x[2] > 1 || k.x[3] < 0 || k.x[3] > 1) { const c = closestPointOnSurface(srf2, k.P); at.u2 = c.u; at.v2 = c.v; }
                contacts.push({ kind, point: k.P, gap: k.gap, ...at });
              }
              if (flat && kMax * size < 1e-5 && contacts.filter((c) => c.kind === 'curve').length >= CELL_OVERLAP_CONTACTS) { overlap = true; break; }
              if (big <= (flat ? curveZone : zone)) continue;
            }
          }
        }
        if (big < tiny) continue;
        splitA = wa.cone.half > wb.cone.half * 1.5 && a.size > big * 0.05 ? true : wb.cone.half > wa.cone.half * 1.5 && b.size > big * 0.05 ? false : splitA;
      }
    } else {
      if (big < tiny) continue;
      splitA = !wa && wb ? a.size * 8 > b.size : !wb && wa ? b.size * 8 <= a.size : splitA;
    }
    if (splitA) { const k = splitCell(a); stack.push([k[0], b], [k[1], b]); } else { const k = splitCell(b); stack.push([a, k[0]], [a, k[1]]); }
  }
  const unresolved = stack.slice(0, 16).map(([a]) => [0, 1, 2].map((k) => (a.lo[k] + a.hi[k]) / 2));
  return { proven: !overlap && !stack.length, met, pairs, contacts, overlap, unresolved };
}
