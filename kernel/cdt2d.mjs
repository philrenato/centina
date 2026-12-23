// Constrained Delaunay triangulation in the plane, with point insertion for
// refinement. kernel/brepmesh.mjs fills each trimmed face with it, in the
// face's metric-scaled (u,v).
//
// Method: incremental insertion with Lawson flips (Lawson 1977; de Berg et
// al., "Computational Geometry", ch. 9), constraint recovery by flipping the
// edges a segment crosses (Sloan, "A fast algorithm for generating
// constrained Delaunay triangulations", Computers & Structures 1993), and
// inside/outside by the parity of constrained edges crossed from the hull.
// Constrained segments are never split: their endpoints are shared with a
// neighbor face, and a point added to one would open a crack.
//
// Predicates: orientation is exact (Shewchuk's floating-point filter, then
// an expansion-arithmetic fallback: Shewchuk, "Adaptive Precision
// Floating-Point Arithmetic and Fast Robust Geometric Predicates", 1997), so
// the triangulation is valid on any input. The in-circle test is floating
// point with a relative dead band: it only chooses between two valid
// triangulations, and the band stops two cocircular choices from flipping
// back and forth.
//
// Storage is flat typed arrays. Triangle t has vertices V[3t..3t+2] in
// counterclockwise order; edge k of t runs V[3t+k] -> V[3t+(k+1)%3], its
// neighbor across is N[3t+k] (-1 on the hull) and C[3t+k] is 1 when it is
// constrained. Every operation is deterministic: no randomness, and ties are
// broken by index.

const EPS = 1.1102230246251565e-16;          // 2^-53
const CCW_ERR_A = (3 + 16 * EPS) * EPS;
const SPLITTER = 134217729;                   // 2^27 + 1

function twoProduct(a, b, out, k) {
  const x = a * b;
  let c = SPLITTER * a;
  const ahi = c - (c - a), alo = a - ahi;
  c = SPLITTER * b;
  const bhi = c - (c - b), blo = b - bhi;
  out[k] = alo * blo - (((x - ahi * bhi) - alo * bhi) - ahi * blo);
  out[k + 1] = x;
}

// Grow-Expansion: adds one component to a nonoverlapping expansion.
function growExpansion(e, n, b) {
  let q = b;
  for (let i = 0; i < n; i++) {
    const x = q + e[i];
    const bv = x - q, av = x - bv;
    e[i] = (q - av) + (e[i] - bv);
    q = x;
  }
  e[n] = q;
  return n + 1;
}

const prodScratch = new Float64Array(12);
const expScratch = new Float64Array(13);

function orientExactSign(ax, ay, bx, by, cx, cy) {
  const p = prodScratch;
  twoProduct(ax, by, p, 0);
  twoProduct(-ay, bx, p, 2);
  twoProduct(bx, cy, p, 4);
  twoProduct(-by, cx, p, 6);
  twoProduct(cx, ay, p, 8);
  twoProduct(-cy, ax, p, 10);
  let n = 0;
  for (let i = 0; i < 12; i++) n = growExpansion(expScratch, n, p[i]);
  for (let i = n - 1; i >= 0; i--) if (expScratch[i] !== 0) return expScratch[i] > 0 ? 1 : -1;
  return 0;
}

/** Sign of the orientation of (a, b, c): 1 counterclockwise, -1 clockwise,
    0 exactly collinear. */
export function orient2dSign(ax, ay, bx, by, cx, cy) {
  const l = (ax - cx) * (by - cy), r = (ay - cy) * (bx - cx);
  const det = l - r;
  const sum = (l < 0 ? -l : l) + (r < 0 ? -r : r);
  const bound = CCW_ERR_A * sum;
  if (det > bound) return 1;
  if (-det > bound) return -1;
  if (sum === 0) return 0;
  return orientExactSign(ax, ay, bx, by, cx, cy);
}

export class CDT2D {
  constructor(capacity = 64) {
    this.nv = 0; this.nt = 0;
    this.X = new Float64Array(capacity); this.Y = new Float64Array(capacity);
    this.VT = new Int32Array(capacity);
    const tc = capacity * 2 + 8;
    this.V = new Int32Array(tc * 3); this.N = new Int32Array(tc * 3); this.C = new Uint8Array(tc * 3);
    this.inside = new Uint8Array(tc);
    this.touched = [];
    this.flipBudget = 0;
  }

  growV(n) {
    if (n <= this.X.length) return;
    let cap = this.X.length * 2; while (cap < n) cap *= 2;
    const X = new Float64Array(cap); X.set(this.X); this.X = X;
    const Y = new Float64Array(cap); Y.set(this.Y); this.Y = Y;
    const VT = new Int32Array(cap); VT.set(this.VT); this.VT = VT;
  }

  growT(n) {
    if (n * 3 <= this.V.length) return;
    let cap = this.V.length / 3 * 2; while (cap < n) cap *= 2;
    const V = new Int32Array(cap * 3); V.set(this.V); this.V = V;
    const N = new Int32Array(cap * 3); N.set(this.N); this.N = N;
    const C = new Uint8Array(cap * 3); C.set(this.C); this.C = C;
    const I = new Uint8Array(cap); I.set(this.inside); this.inside = I;
  }

  addVertex(x, y) {
    this.growV(this.nv + 1);
    this.X[this.nv] = x; this.Y[this.nv] = y; this.VT[this.nv] = -1;
    return this.nv++;
  }

  newTri() { this.growT(this.nt + 1); return this.nt++; }

  setTri(t, a, b, c, nab, nbc, nca, cab, cbc, cca, ins) {
    const k = 3 * t, V = this.V, N = this.N, C = this.C;
    V[k] = a; V[k + 1] = b; V[k + 2] = c;
    N[k] = nab; N[k + 1] = nbc; N[k + 2] = nca;
    C[k] = cab; C[k + 1] = cbc; C[k + 2] = cca;
    this.inside[t] = ins;
    this.VT[a] = t; this.VT[b] = t; this.VT[c] = t;
    this.touched.push(t);
  }

  // Points neighbor `n`'s edge that pointed at `from` at `to` instead.
  relink(n, from, to) {
    if (n < 0) return;
    const k = 3 * n, N = this.N;
    if (N[k] === from) N[k] = to; else if (N[k + 1] === from) N[k + 1] = to; else if (N[k + 2] === from) N[k + 2] = to;
  }

  orient(a, b, c) {
    const X = this.X, Y = this.Y;
    return orient2dSign(X[a], Y[a], X[b], Y[b], X[c], Y[c]);
  }

  // > 0 when d lies strictly inside the circumcircle of counterclockwise
  // (a, b, c), by more than the relative dead band.
  inCircle(a, b, c, d) {
    const X = this.X, Y = this.Y;
    const adx = X[a] - X[d], ady = Y[a] - Y[d];
    const bdx = X[b] - X[d], bdy = Y[b] - Y[d];
    const cdx = X[c] - X[d], cdy = Y[c] - Y[d];
    const al = adx * adx + ady * ady, bl = bdx * bdx + bdy * bdy, cl = cdx * cdx + cdy * cdy;
    const t1 = bdx * cdy - cdx * bdy, t2 = cdx * ady - adx * cdy, t3 = adx * bdy - bdx * ady;
    const det = al * t1 + bl * t2 + cl * t3;
    const perm = al * (Math.abs(bdx * cdy) + Math.abs(cdx * bdy))
      + bl * (Math.abs(cdx * ady) + Math.abs(adx * cdy))
      + cl * (Math.abs(adx * bdy) + Math.abs(bdx * ady));
    return det > perm * 1e-12 ? 1 : 0;
  }

  /** Starts a triangulation covering the box [x0,x1] x [y0,y1] with a wide
      margin: four hull vertices (ids 0..3) and two triangles. */
  initBox(x0, y0, x1, y1) {
    const w = Math.max(x1 - x0, y1 - y0, 1e-300);
    const m = w * 16;
    const a = this.addVertex(x0 - m, y0 - m), b = this.addVertex(x1 + m, y0 - m);
    const c = this.addVertex(x1 + m, y1 + m), d = this.addVertex(x0 - m, y1 + m);
    const t0 = this.newTri(), t1 = this.newTri();
    this.setTri(t0, a, b, c, -1, -1, t1, 0, 0, 0, 0);
    this.setTri(t1, a, c, d, t0, -1, -1, 0, 0, 0, 0);
    this.lastTri = t0;
  }

  /** Inserts a point during the build phase, locating it by walking.
      Returns its vertex id, or an existing id when it coincides exactly. */
  insertPoint(x, y) {
    const X = this.X, Y = this.Y, V = this.V, N = this.N;
    let t = this.lastTri;
    if (!(t >= 0 && t < this.nt)) t = 0;
    let steps = 0;
    const limit = 4 * this.nt + 64;
    for (;;) {
      if (++steps > limit) throw new Error('CDT2D.insertPoint: the walk did not terminate');
      const k = 3 * t;
      let moved = false;
      // Start the edge scan at a rotating offset so a degenerate walk cannot
      // bounce between the same two triangles.
      const r = steps % 3;
      for (let e = 0; e < 3; e++) {
        const i = (e + r) % 3;
        const a = V[k + i], b = V[k + (i + 1) % 3];
        if (orient2dSign(X[a], Y[a], X[b], Y[b], x, y) < 0) {
          const n = N[k + i];
          if (n < 0) throw new Error('CDT2D.insertPoint: point outside the hull');
          t = n; moved = true; break;
        }
      }
      if (!moved) break;
    }
    const k = 3 * t;
    let zeros = 0, onEdge = -1;
    for (let i = 0; i < 3; i++) {
      const a = V[k + i], b = V[k + (i + 1) % 3];
      if (orient2dSign(X[a], Y[a], X[b], Y[b], x, y) === 0) { zeros++; onEdge = i; }
    }
    for (let i = 0; i < 3; i++) { const a = V[k + i]; if (X[a] === x && Y[a] === y) return a; }
    const p = this.addVertex(x, y);
    if (zeros === 0) this.splitTriangle(t, p);
    else this.splitEdge(t, onEdge, p);
    this.lastTri = this.VT[p];
    return p;
  }

  /** The triangle holding (x, y), by a walk from the last insertion that
      ignores constraints; { t, edge } as locateFrom. */
  locate(x, y) {
    const X = this.X, Y = this.Y, V = this.V, N = this.N;
    let t = this.lastTri >= 0 && this.lastTri < this.nt ? this.lastTri : 0;
    const limit = 4 * this.nt + 64;
    for (let steps = 1; steps <= limit; steps++) {
      const k = 3 * t;
      let moved = false, zeroEdge = -1, zeros = 0;
      const r = steps % 3;
      for (let e = 0; e < 3; e++) {
        const i = (e + r) % 3;
        const a = V[k + i], b = V[k + (i + 1) % 3];
        const o = orient2dSign(X[a], Y[a], X[b], Y[b], x, y);
        if (o < 0) { if (N[k + i] < 0) return null; t = N[k + i]; moved = true; break; }
        if (o === 0) { zeros++; zeroEdge = i; }
      }
      if (!moved) return { t, edge: zeros === 1 ? zeroEdge : -1, onVertex: zeros > 1 };
    }
    return null;
  }

  /** Walks from triangle t toward (x, y) without crossing a constrained
      edge. Returns { t, edge } (edge -1 when strictly inside, else the edge
      the point lies on), or null when a constrained edge is in the way. */
  locateFrom(t, x, y) {
    const X = this.X, Y = this.Y, V = this.V, N = this.N, C = this.C;
    const limit = 4 * this.nt + 64;
    for (let steps = 1; ; steps++) {
      if (steps > limit) return null;
      const k = 3 * t;
      let moved = false, zeroEdge = -1, zeros = 0;
      const r = steps % 3;
      for (let e = 0; e < 3; e++) {
        const i = (e + r) % 3;
        const a = V[k + i], b = V[k + (i + 1) % 3];
        const o = orient2dSign(X[a], Y[a], X[b], Y[b], x, y);
        if (o < 0) {
          if (C[k + i] || N[k + i] < 0) return null;
          t = N[k + i]; moved = true; break;
        }
        if (o === 0) { zeros++; zeroEdge = i; }
      }
      if (moved) continue;
      if (zeros > 1) return null;
      return { t, edge: zeros ? zeroEdge : -1 };
    }
  }

  /** Splits triangle t at new vertex p (inside it), then legalizes. */
  splitTriangle(t, p) {
    const k = 3 * t, V = this.V, N = this.N, C = this.C;
    const a = V[k], b = V[k + 1], c = V[k + 2];
    const nab = N[k], nbc = N[k + 1], nca = N[k + 2];
    const cab = C[k], cbc = C[k + 1], cca = C[k + 2];
    const ins = this.inside[t];
    const t1 = this.newTri(), t2 = this.newTri();
    this.setTri(t, a, b, p, nab, t1, t2, cab, 0, 0, ins);
    this.setTri(t1, b, c, p, nbc, t2, t, cbc, 0, 0, ins);
    this.setTri(t2, c, a, p, nca, t, t1, cca, 0, 0, ins);
    this.relink(nbc, t, t1);
    this.relink(nca, t, t2);
    this.VT[p] = t;
    this.legalize([t, 0, t1, 0, t2, 0]);
  }

  /** Splits edge `i` of triangle t at new vertex p (on it), then legalizes.
      A constrained edge stays constrained on both halves. */
  splitEdge(t, i, p) {
    const V = this.V, N = this.N, C = this.C;
    const k = 3 * t;
    const a = V[k + i], b = V[k + (i + 1) % 3], c = V[k + (i + 2) % 3];
    const nbc = N[k + (i + 1) % 3], nca = N[k + (i + 2) % 3];
    const cbc = C[k + (i + 1) % 3], cca = C[k + (i + 2) % 3];
    const ce = C[k + i];
    const t2 = N[k + i];
    const ins = this.inside[t];
    const t3 = this.newTri();
    if (t2 < 0) {
      this.setTri(t, p, b, c, -1, nbc, t3, ce, cbc, 0, ins);
      this.setTri(t3, a, p, c, -1, t, nca, ce, 0, cca, ins);
      this.relink(nca, t, t3);
      this.VT[p] = t;
      this.legalize([t, 1, t3, 2]);
      return;
    }
    const k2 = 3 * t2;
    let j = 0; while (N[k2 + j] !== t) j++;
    const d = V[k2 + (j + 2) % 3];
    const nad = N[k2 + (j + 1) % 3], ndb = N[k2 + (j + 2) % 3];
    const cad = C[k2 + (j + 1) % 3], cdb = C[k2 + (j + 2) % 3];
    const ins2 = this.inside[t2];
    const t4 = this.newTri();
    this.setTri(t, p, b, c, t4, nbc, t3, ce, cbc, 0, ins);
    this.setTri(t3, a, p, c, t2, t, nca, ce, 0, cca, ins);
    this.setTri(t2, p, a, d, t3, nad, t4, ce, cad, 0, ins2);
    this.setTri(t4, b, p, d, t, t2, ndb, ce, 0, cdb, ins2);
    this.relink(nca, t, t3);
    this.relink(ndb, t2, t4);
    this.VT[p] = t;
    this.legalize([t, 1, t3, 2, t2, 1, t4, 2]);
  }

  // Flips edge i of triangle t (shared with its neighbor) to the other
  // diagonal of the quad. Returns false when the quad is not strictly convex.
  flip(t, i) {
    const V = this.V, N = this.N, C = this.C;
    const k = 3 * t;
    const t2 = N[k + i];
    if (t2 < 0) return false;
    const a = V[k + i], b = V[k + (i + 1) % 3], c = V[k + (i + 2) % 3];
    const k2 = 3 * t2;
    let j = 0; while (N[k2 + j] !== t) j++;
    const d = V[k2 + (j + 2) % 3];
    if (this.orient(c, a, d) <= 0 || this.orient(d, b, c) <= 0) return false;
    const nbc = N[k + (i + 1) % 3], nca = N[k + (i + 2) % 3];
    const cbc = C[k + (i + 1) % 3], cca = C[k + (i + 2) % 3];
    const nad = N[k2 + (j + 1) % 3], ndb = N[k2 + (j + 2) % 3];
    const cad = C[k2 + (j + 1) % 3], cdb = C[k2 + (j + 2) % 3];
    const ins = this.inside[t], ins2 = this.inside[t2];
    this.setTri(t, c, a, d, nca, nad, t2, cca, cad, 0, ins);
    this.setTri(t2, d, b, c, ndb, nbc, t, cdb, cbc, 0, ins2);
    this.relink(nad, t2, t);
    this.relink(nbc, t, t2);
    return true;
  }

  // Lawson's legalization from a stack of (triangle, edge) pairs: an edge
  // whose opposite vertex lies inside the circumcircle is flipped, and the
  // four outer edges of the new pair are checked in turn.
  legalize(stack) {
    const V = this.V, N = this.N, C = this.C;
    while (stack.length) {
      const i = stack.pop(), t = stack.pop();
      const k = 3 * t;
      if (C[k + i]) continue;
      const t2 = N[k + i];
      if (t2 < 0) continue;
      const a = V[k + i], b = V[k + (i + 1) % 3], c = V[k + (i + 2) % 3];
      const k2 = 3 * t2;
      let j = 0; while (j < 3 && N[k2 + j] !== t) j++;
      if (j === 3) continue;
      const d = V[k2 + (j + 2) % 3];
      if (!this.inCircle(a, b, c, d)) continue;
      if (++this.flipBudget > 50000000) throw new Error('CDT2D.legalize: flip budget exhausted');
      if (!this.flip(t, i)) continue;
      // t = (c, a, d), t2 = (d, b, c): the outer edges are t:0, t:1, t2:0, t2:1.
      stack.push(t, 0, t, 1, t2, 0, t2, 1);
    }
  }

  // The triangle holding directed edge a -> b, and that edge's index, or
  // null. Walks the fan around a.
  findEdge(a, b) {
    const V = this.V, N = this.N;
    const start = this.VT[a];
    if (start < 0) return null;
    // Counterclockwise around a: leave t across the edge entering a.
    let t = start;
    for (let guard = 0; guard < 100000; guard++) {
      const k = 3 * t;
      let ia = 0; while (V[k + ia] !== a) ia++;
      if (V[k + (ia + 1) % 3] === b) return { t, i: ia };
      const n = N[k + (ia + 2) % 3];
      if (n < 0 || n === start) break;
      t = n;
    }
    // Clockwise, for a fan that meets the hull.
    t = start;
    for (let guard = 0; guard < 100000; guard++) {
      const k = 3 * t;
      let ia = 0; while (V[k + ia] !== a) ia++;
      if (V[k + (ia + 1) % 3] === b) return { t, i: ia };
      const n = N[k + ia];
      if (n < 0 || n === start) break;
      t = n;
    }
    return null;
  }

  // Every triangle incident to a, in fan order.
  fan(a) {
    const out = [];
    const V = this.V, N = this.N;
    const start = this.VT[a];
    if (start < 0) return out;
    let t = start;
    for (let guard = 0; guard < 100000; guard++) {
      out.push(t);
      const k = 3 * t;
      let ia = 0; while (V[k + ia] !== a) ia++;
      const n = N[k + (ia + 2) % 3];
      if (n < 0) {
        // Hull: collect the clockwise side too.
        let u = start;
        for (let g2 = 0; g2 < 100000; g2++) {
          const k2 = 3 * u;
          let ib = 0; while (V[k2 + ib] !== a) ib++;
          const m = N[k2 + ib];
          if (m < 0) break;
          out.push(m);
          u = m;
        }
        return out;
      }
      if (n === start) return out;
      t = n;
    }
    return out;
  }

  // kind 1 is a boundary (it counts for inside/outside), kind 2 an interior
  // constraint such as a crease (it only stops flips).
  markConstrained(t, i, kind = 1) {
    const k = 3 * t;
    if (this.C[k + i] === 1) return;
    this.C[k + i] = kind;
    const n = this.N[k + i];
    if (n < 0) return;
    const k2 = 3 * n;
    for (let j = 0; j < 3; j++) if (this.N[k2 + j] === t) { this.C[k2 + j] = kind; return; }
  }

  /** Makes segment a-b an edge of the triangulation and marks it
      constrained. A vertex lying exactly on the segment splits it in two.
      Returns false when the segment crosses another constrained edge. */
  insertSegment(a, b, kind = 1) {
    const work = [[a, b]];
    let guard = 0;
    while (work.length) {
      if (++guard > 1000000) return false;
      const [p, q] = work.pop();
      if (p === q) continue;
      const e = this.findEdge(p, q) || this.findEdge(q, p);
      if (e) { this.markConstrained(e.t, e.i, kind); continue; }
      const r = this.crossings(p, q);
      if (r === null) return false;
      if (r.through != null) { work.push([r.through, q], [p, r.through]); continue; }
      if (!this.flipOut(p, q, r.edges)) return false;
      const e2 = this.findEdge(p, q) || this.findEdge(q, p);
      if (!e2) return false;
      this.markConstrained(e2.t, e2.i, kind);
    }
    return true;
  }

  // The edges segment p-q crosses, walking from p, as vertex pairs; or the
  // first vertex lying exactly on the segment; or null when a constrained
  // edge is crossed.
  crossings(p, q) {
    const V = this.V, N = this.N, C = this.C;
    const X = this.X, Y = this.Y;
    const px = X[p], py = Y[p], qx = X[q], qy = Y[q];
    const onSeg = (v) => {
      if (orient2dSign(px, py, qx, qy, X[v], Y[v]) !== 0) return false;
      const dx = qx - px, dy = qy - py;
      const s = (X[v] - px) * dx + (Y[v] - py) * dy;
      return s > 0 && s < dx * dx + dy * dy;
    };
    // The triangle at p whose far edge the segment leaves through.
    let t = -1, ei = -1;
    for (const f of this.fan(p)) {
      const k = 3 * f;
      let ip = 0; while (V[k + ip] !== p) ip++;
      const v1 = V[k + (ip + 1) % 3], v2 = V[k + (ip + 2) % 3];
      if (onSeg(v1)) return { through: v1 };
      if (onSeg(v2)) return { through: v2 };
      const o1 = orient2dSign(px, py, X[v1], Y[v1], qx, qy);
      const o2 = orient2dSign(px, py, X[v2], Y[v2], qx, qy);
      if (o1 > 0 && o2 < 0) { t = f; ei = (ip + 1) % 3; break; }
    }
    if (t < 0) return null;
    const edges = [];
    for (let guard = 0; guard < 1000000; guard++) {
      const k = 3 * t;
      if (C[k + ei]) return null;
      const a = V[k + ei], b = V[k + (ei + 1) % 3];
      edges.push(a, b);
      const n = N[k + ei];
      if (n < 0) return null;
      const k2 = 3 * n;
      let j = 0; while (N[k2 + j] !== t) j++;
      const d = V[k2 + (j + 2) % 3];
      if (d === q) return { edges };
      if (onSeg(d)) return { through: d };
      // The crossed edge runs from a vertex right of p->q to one left of it,
      // which holds for the next one too: n = (b, a, d) with (a, d) at j+1
      // and (d, b) at j+2, and d replaces whichever of a, b is on its side.
      const od = orient2dSign(px, py, qx, qy, X[d], Y[d]);
      ei = od > 0 ? (j + 1) % 3 : (j + 2) % 3;
      t = n;
    }
    return null;
  }

  // Sloan's recovery: flip every crossing edge whose quad is convex, and
  // queue the rest again, until none crosses p-q.
  flipOut(p, q, pairs) {
    const X = this.X, Y = this.Y;
    const px = X[p], py = Y[p], qx = X[q], qy = Y[q];
    const crosses = (u, w) => {
      if (u === p || u === q || w === p || w === q) return false;
      const o1 = orient2dSign(px, py, qx, qy, X[u], Y[u]);
      const o2 = orient2dSign(px, py, qx, qy, X[w], Y[w]);
      if (o1 * o2 >= 0) return false;
      const o3 = orient2dSign(X[u], Y[u], X[w], Y[w], px, py);
      const o4 = orient2dSign(X[u], Y[u], X[w], Y[w], qx, qy);
      return o3 * o4 < 0;
    };
    const queue = [];
    for (let i = 0; i < pairs.length; i += 2) queue.push(pairs[i], pairs[i + 1]);
    let head = 0, stall = 0;
    while (head < queue.length) {
      const u = queue[head++], w = queue[head++];
      const e = this.findEdge(u, w);
      if (!e) continue;
      if (!crosses(u, w)) continue;
      if (this.C[3 * e.t + e.i]) return false;
      if (!this.flip(e.t, e.i)) {
        queue.push(u, w);
        if (++stall > 4 * queue.length + 1000) return false;
        continue;
      }
      stall = 0;
      // After the flip t = (c, a, d): the new diagonal is c-d, edge 2 of t.
      const k = 3 * e.t;
      const c = this.V[k], d = this.V[k + 2];
      if (crosses(c, d)) queue.push(c, d);
      if (queue.length > 4000000) return false;
    }
    return true;
  }

  /** Inside = an odd number of constrained edges crossed from the hull. */
  classify() {
    const nt = this.nt, N = this.N, C = this.C;
    const depth = new Int32Array(nt).fill(-1);
    // Layer by layer: flood across unconstrained edges at depth d, and
    // collect what lies across a constrained edge for depth d + 1. Hull
    // vertex 0 is outside every constraint, so its triangle starts at 0.
    let layer = [this.VT[0]];
    for (let d = 0; layer.length; d++) {
      const next = [];
      const stack = layer;
      while (stack.length) {
        const t = stack.pop();
        if (depth[t] !== -1) continue;
        depth[t] = d;
        const k = 3 * t;
        for (let i = 0; i < 3; i++) {
          const n = N[k + i];
          if (n < 0 || depth[n] !== -1) continue;
          if (C[k + i] === 1) next.push(n); else stack.push(n);
        }
      }
      layer = next;
    }
    for (let t = 0; t < nt; t++) this.inside[t] = depth[t] >= 0 && (depth[t] & 1) ? 1 : 0;
  }

  /** Lawson over every unconstrained edge: the constrained Delaunay
      triangulation of what is there. */
  delaunayAll() {
    const stack = [];
    for (let t = 0; t < this.nt; t++) stack.push(t, 0, t, 1, t, 2);
    this.legalize(stack);
  }
}
