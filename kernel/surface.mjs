// NURBS surface evaluation — Piegl & Tiller Ch. 3/4, the 2D analog of
// curve.mjs. A NurbsSrf here is { degU, degV, knotsU, knotsV, ctrlNet }
// where ctrlNet[i][j] = [x, y, z, w] (real point + weight, U-direction first
// index, V-direction second — matches this kernel's data model).
//
// Surface derivatives (A4.4, for shading normals / isocurve tangents) are in
// curvature.mjs (surfaceDerivs).

import { findSpan, basisFunsInto, dersBasisFunsInto } from './basis.mjs';

/* The evaluators allocate nothing but what they return. Basis rows live in
   shared scratch, sized to the degree (a typed array drops an out-of-range
   write instead of throwing), and the homogeneous sums are locals. An
   evaluation reads only the (degU+1)(degV+1) points its spans cover, each
   weighted where it is read: the net is never copied, so a control point moved
   in place is seen by the next call. */
let evalNu = new Float64Array(8), evalNv = new Float64Array(8);
let evalDu = new Float64Array(8), evalDv = new Float64Array(8);
const evalRowsU = [evalNu, evalDu], evalRowsV = [evalNv, evalDv];
function ensureEvalRows(p, q) {
  const d = Math.max(p, q) + 1;
  if (d <= evalNu.length) return;
  evalRowsU[0] = evalNu = new Float64Array(d); evalRowsV[0] = evalNv = new Float64Array(d);
  evalRowsU[1] = evalDu = new Float64Array(d); evalRowsV[1] = evalDv = new Float64Array(d);
}

export function surfacePointHomogeneous(srf, u, v) {
  assertSurface(srf, 'surfacePoint');
  const { degU: p, degV: q, knotsU: U, knotsV: V, ctrlNet: net } = srf;
  ensureEvalRows(p, q);
  const i0 = findSpan(net.length - 1, p, u, U), j0 = findSpan(net[0].length - 1, q, v, V);
  basisFunsInto(i0, u, p, U, evalNu);
  basisFunsInto(j0, v, q, V, evalNv);
  let sx = 0, sy = 0, sz = 0, sw = 0;
  for (let l = 0; l <= q; l++) {
    let x = 0, y = 0, z = 0, w = 0;
    for (let k = 0; k <= p; k++) {
      const cp = net[i0 - p + k][j0 - q + l], N = evalNu[k], cw = cp[3];
      x += N * (cp[0] * cw); y += N * (cp[1] * cw); z += N * (cp[2] * cw); w += N * cw;
    }
    const N = evalNv[l];
    sx += N * x; sy += N * y; sz += N * z; sw += N * w;
  }
  return [sx, sy, sz, sw];
}

/* Points on a grid of parameters, x y z each, u by u: the same point
   surfacePoint returns for (us[a], vs[b]), to the last bit. Each u's basis is
   taken once and contracts the net to one row of columns; each v's is taken
   once for every row. */
export function surfacePointGrid(srf, us, vs) {
  assertSurface(srf, 'surfacePointGrid');
  const { degU: p, degV: q, knotsU: U, knotsV: V, ctrlNet: net } = srf;
  ensureEvalRows(p, q);
  const nv = vs.length, m = net[0].length;
  const out = new Float64Array(us.length * nv * 3);
  const first = new Int32Array(nv), Nv = new Float64Array(nv * (q + 1));
  let jLo = m, jHi = -1;
  for (let b = 0; b < nv; b++) {
    const j0 = first[b] = findSpan(m - 1, q, vs[b], V) - q;
    basisFunsInto(j0 + q, vs[b], q, V, evalNv);
    for (let l = 0; l <= q; l++) Nv[b * (q + 1) + l] = evalNv[l];
    if (j0 < jLo) jLo = j0;
    if (j0 + q > jHi) jHi = j0 + q;
  }
  const col = new Float64Array(m * 4);
  for (let a = 0, o = 0; a < us.length; a++) {
    const i0 = findSpan(net.length - 1, p, us[a], U) - p;
    basisFunsInto(i0 + p, us[a], p, U, evalNu);
    for (let j = jLo; j <= jHi; j++) {
      let x = 0, y = 0, z = 0, w = 0;
      for (let k = 0; k <= p; k++) {
        const cp = net[i0 + k][j], N = evalNu[k], cw = cp[3];
        x += N * (cp[0] * cw); y += N * (cp[1] * cw); z += N * (cp[2] * cw); w += N * cw;
      }
      col[j * 4] = x; col[j * 4 + 1] = y; col[j * 4 + 2] = z; col[j * 4 + 3] = w;
    }
    for (let b = 0; b < nv; b++) {
      let sx = 0, sy = 0, sz = 0, sw = 0;
      for (let l = 0, c = first[b] * 4, n = b * (q + 1); l <= q; l++, c += 4) {
        const N = Nv[n + l];
        sx += N * col[c]; sy += N * col[c + 1]; sz += N * col[c + 2]; sw += N * col[c + 3];
      }
      out[o++] = sx / sw; out[o++] = sy / sw; out[o++] = sz / sw;
    }
  }
  return out;
}

/* Validates the surface shape, the surface half of `assertCurve`, so a
   malformed argument fails with a message naming the missing field rather than
   a property-read TypeError. */
export function assertSurface(srf, fn = 'this function') {
  if (!srf || typeof srf !== 'object') throw new Error(`${fn}: expected a surface object { degU, knotsU, degV, knotsV, ctrlNet }, got ${srf === null ? 'null' : typeof srf}`);
  if (!Array.isArray(srf.knotsU) || !Array.isArray(srf.knotsV)) throw new Error(`${fn}: the surface has no usable knot vectors — expected { degU, knotsU, degV, knotsV, ctrlNet }`);
  if (!Array.isArray(srf.ctrlNet) || !Array.isArray(srf.ctrlNet[0])) throw new Error(`${fn}: the surface has no control net — expected ctrlNet indexed [u][v]`);
  if (!Number.isFinite(srf.degU) || !Number.isFinite(srf.degV)) throw new Error(`${fn}: the surface has no degrees — expected { degU, degV }`);
  return srf;
}

/* The (u, v) ranges a surface is defined over, as `curveDomain`: neither is
   [0,1] in general. */
export function surfaceDomain(srf) {
  assertSurface(srf, 'surfaceDomain');
  return {
    u: [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1]],
    v: [srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]],
  };
}

export function surfacePoint(srf, u, v) {
  const Sw = surfacePointHomogeneous(srf, u, v);
  return [Sw[0] / Sw[3], Sw[1] / Sw[3], Sw[2] / Sw[3]];
}

// True if every control point in the net has finite, defined coordinates and
// a positive weight — the well-formedness check every primitive/history
// command should pass before an object enters the document.
// Expects the nested surface shape (ctrlNet[i][j] = [x,y,z,w]). The app's
// version takes a flat array (ctrlPts = [x,y,z,w][]) and is called on
// srf.ctrlNet.flat() for surfaces; it is not a copy of this one.
export function isFiniteNet(ctrlNet) {
  for (const row of ctrlNet) {
    for (const [x, y, z, w] of row) {
      if (![x, y, z, w].every(Number.isFinite)) return false;
      if (w <= 0) return false;
    }
  }
  return true;
}

// Whether a surface's control net wraps around in U and/or V — the first and
// last U-rows (or V-columns) of the net coincide within tolerance, meaning
// that parametric boundary is an internal seam, not a free edge. Computed
// from the control net alone, with no Brep/topology structure.
export function surfaceClosure(srf, tol = 1e-6) {
  const net = srf.ctrlNet;
  const nu = net.length, nv = net[0].length;
  const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= tol && Math.abs(a[3] - b[3]) <= tol;
  let closedU = true;
  for (let j = 0; j < nv; j++) if (!same(net[0][j], net[nu - 1][j])) { closedU = false; break; }
  let closedV = true;
  for (let i = 0; i < nu; i++) if (!same(net[i][0], net[i][nv - 1])) { closedV = false; break; }
  return { closedU, closedV };
}

// The seam band — the control points a drag near a closed surface's seam must
// carry with it, the companion to surfaceStructuralGroup's "same physical
// point" rule. These are different points: they move together not because
// they coincide but because the seam's smoothness is a relation among them.
//
// A closed direction is stored clamped, its first and last control column
// holding the same point with nothing structural tying the two ends. Writing
// one column alone breaks both position and tangent continuity. On a
// degree-3 torus, moving the seam column by 12 against an untouched seam of
// 0.0033 degrees:
//   · the seam column alone         — an 8.0 mm gap and a 64.5 degree break
//   · the coincident pair together  — no gap, still a 129 degree crease
//   · one column either side too    — no gap, 0.0434 degrees
//   · the full `degree`-wide band   — no gap, 0.0033 degrees, its own value
// Closing the gap is not enough on its own, and the band is where it stops
// improving: every difference inside a rigidly moved band is unchanged, and
// the continuity relations across the seam are relations among exactly those
// differences, so they survive the edit exactly rather than approximately.
//
// Returns every other (i, j) in the band — matching surfaceStructuralGroup's
// convention of excluding the point asked about. An open direction
// contributes nothing.
export function surfaceSeamBandGroup(srf, i0, j0, closure) {
  const c = closure || surfaceClosure(srf);
  const rows = seamBandIndices(i0, srf.ctrlNet.length, srf.degU, c.closedU);
  const cols = seamBandIndices(j0, srf.ctrlNet[0].length, srf.degV, c.closedV);
  const out = [];
  for (const i of rows) for (const j of cols) if (i !== i0 || j !== j0) out.push({ i, j });
  return out;
}

// The band is `degree` wide at each end, capped at half the net so a net too
// small to hold two disjoint bands moves as a whole rather than producing an
// overlapping one.
function seamBandIndices(index, count, degree, closed) {
  if (!closed || count < 2) return [index];
  const deg = Math.max(1, Math.min(degree, Math.floor(count / 2)));
  if (index >= deg && index < count - deg) return [index];
  const band = new Set();
  for (let k = 0; k < deg; k++) { band.add(k); band.add(count - 1 - k); }
  return [...band].sort((a, b) => a - b);
}

// DivideSrf — the surface analog of curve.mjs's divideByArcLength, placing
// points on a parameter-space grid (equal U/V domain fractions), as Rhino's
// DivideSrf does, not an arc-length-even one. A general surface patch has no
// single well-defined grid that is even by length without privileging one
// direction: a surface's physical spacing along an isoparametric line varies
// row-to-row and column-to-column. uCount/vCount are segment counts (the
// same semantics as divideByArcLength's `count`). In a direction the surface
// is open in, that gives uCount+1 (or vCount+1) points, both domain ends
// included exactly (not derived from a fractional step) so a bilinear patch
// reproduces exact grid corners/edges bit-for-bit. In a direction the
// surface is closed in (surfaceClosure), the domain's two ends are the same
// physical seam, so only uCount (or vCount) points are placed around the
// loop, never repeating the seam column/row — divideByArcLength's rule for a
// closed curve's seam, applied per direction.
export function divideSrfGrid(srf, uCount, vCount) {
  if (!Number.isInteger(uCount) || uCount < 1) throw new Error('divideSrfGrid: uCount must be a positive integer');
  if (!Number.isInteger(vCount) || vCount < 1) throw new Error('divideSrfGrid: vCount must be a positive integer');
  const uMin = srf.knotsU[0], uMax = srf.knotsU[srf.knotsU.length - 1];
  const vMin = srf.knotsV[0], vMax = srf.knotsV[srf.knotsV.length - 1];
  const { closedU, closedV } = surfaceClosure(srf);
  const uN = closedU ? uCount : uCount + 1;
  const vN = closedV ? vCount : vCount + 1;
  const results = [];
  for (let i = 0; i < uN; i++) {
    const u = i === 0 ? uMin : (!closedU && i === uCount) ? uMax : uMin + (uMax - uMin) * (i / uCount);
    for (let j = 0; j < vN; j++) {
      const v = j === 0 ? vMin : (!closedV && j === vCount) ? vMax : vMin + (vMax - vMin) * (j / vCount);
      results.push({ u, v, point: surfacePoint(srf, u, v) });
    }
  }
  return results;
}

// The number of naked (free, unshared) boundary edges of a single
// untrimmed-face surface — up to 4 parametric sides, minus 2 for each
// direction that wraps (a seam is internal, not a boundary). A side whose
// control row collapses to one point (a pole, as revolve() builds where the
// profile touches the axis) is a singular edge of zero length: it bounds
// nothing and is not naked, as in Rhino. Same 1e-6 coincidence test as
// surfaceStructuralGroup.
export function nakedEdgeCount(srf) {
  const { closedU, closedV } = surfaceClosure(srf);
  const net = srf.ctrlNet;
  const nu = net.length, nv = net[0].length;
  const samePos = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= 1e-6;
  const rowIsPole = (i) => { for (let j = 1; j < nv; j++) if (!samePos(net[i][0], net[i][j])) return false; return true; };
  const colIsPole = (j) => { for (let i = 1; i < nu; i++) if (!samePos(net[0][j], net[i][j])) return false; return true; };
  let n = 0;
  if (!closedU) n += (rowIsPole(0) ? 0 : 1) + (rowIsPole(nu - 1) ? 0 : 1);
  if (!closedV) n += (colIsPole(0) ? 0 : 1) + (colIsPole(nv - 1) ? 0 : 1);
  return n;
}

// Seam/pole structural siblings — given a control-net (row, col) index,
// returns every other (row, col) index that is the same physical point and
// must move together with it, so a control-point drag cannot open a seam or
// tear a pole apart by moving only one of its duplicated copies. Two sources:
//   - Seam: a direction the surface is closed in (surfaceClosure above)
//     makes its first and last control row (or column) the same physical
//     seam — moving row 0 without row (nu-1) at the same column opens a gap.
//   - Pole: an entire row (or column) sharing one point, as revolve()
//     produces for a profile point on the axis, is a pole wherever in the net
//     it sits, not only at a boundary (an hourglass/goblet profile can touch
//     the axis at an interior control point). Detected on the built net.
// Both checks are structural — whole-row/whole-column/whole-boundary
// coincidence, which the surface's construction makes near-exact — never a
// pairwise "these two points are near each other" test, which could weld two
// distinct control points that merely touch. A BFS closure (not one hop) is
// required because a direction closed in both U and V (a torus) identifies a
// corner control point across all four of its index combinations,
// transitively.
//
// The pole check compares position only (x, y, z), not weight: revolve()'s
// pole row carries the alternating rational weight shape across its columns
// (see revolve()'s header comment) while every column's position is the same
// point. setControlHandle leaves weight untouched on a write, so pairing on
// position moves every pole column to the same spot while each keeps its own
// weight.
export function surfaceStructuralGroup(srf, i0, j0, tol = 1e-6) {
  const net = srf.ctrlNet;
  const nu = net.length, nv = net[0].length;
  const samePos = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= tol;
  const { closedU, closedV } = surfaceClosure(srf, tol);
  const key = (i, j) => `${i}|${j}`;
  const seen = new Set([key(i0, j0)]);
  const queue = [[i0, j0]];
  while (queue.length) {
    const [i, j] = queue.shift();
    const add = (ni, nj) => { const k = key(ni, nj); if (!seen.has(k)) { seen.add(k); queue.push([ni, nj]); } };
    if (closedU) {
      if (i === 0) add(nu - 1, j);
      if (i === nu - 1) add(0, j);
    }
    if (closedV) {
      if (j === 0) add(i, nv - 1);
      if (j === nv - 1) add(i, 0);
    }
    let rowIsPole = true;
    for (let jj = 1; jj < nv && rowIsPole; jj++) if (!samePos(net[i][0], net[i][jj])) rowIsPole = false;
    if (rowIsPole) for (let jj = 0; jj < nv; jj++) add(i, jj);
    let colIsPole = true;
    for (let ii = 1; ii < nu && colIsPole; ii++) if (!samePos(net[0][j], net[ii][j])) colIsPole = false;
    if (colIsPole) for (let ii = 0; ii < nu; ii++) add(ii, j);
  }
  seen.delete(key(i0, j0));
  return [...seen].map((k) => { const [i, j] = k.split('|').map(Number); return { i, j }; });
}

// Row/column selection — the whole U row / V column a control point belongs
// to. A tensor-product control net makes this arithmetic (every point
// sharing a row or column index), not the graph walk a SubD cage's
// SelEdgeLoop/SelEdgeRing needs over arbitrary topology. On a closed surface
// the selection must include both coincident seam copies (and a full pole
// row), or dragging the whole row tears the seam, so every (i,j) is expanded
// through surfaceStructuralGroup; a torus corner (row and column both
// closed) resolves to its full seam-complete set from either function.
export function surfaceRowGroup(srf, i0, tol = 1e-6) {
  const nv = srf.ctrlNet[0].length;
  const seen = new Set();
  const out = [];
  const add = (i, j) => { const k = `${i}|${j}`; if (!seen.has(k)) { seen.add(k); out.push({ i, j }); } };
  for (let j = 0; j < nv; j++) {
    add(i0, j);
    for (const sib of surfaceStructuralGroup(srf, i0, j, tol)) add(sib.i, sib.j);
  }
  return out;
}
export function surfaceColGroup(srf, j0, tol = 1e-6) {
  const nu = srf.ctrlNet.length;
  const seen = new Set();
  const out = [];
  const add = (i, j) => { const k = `${i}|${j}`; if (!seen.has(k)) { seen.add(k); out.push({ i, j }); } };
  for (let i = 0; i < nu; i++) {
    add(i, j0);
    for (const sib of surfaceStructuralGroup(srf, i, j0, tol)) add(sib.i, sib.j);
  }
  return out;
}

// Face (isocurve-cell) chains — the ordinary-surface counterpart of a SubD
// face loop, so "the strip of faces running this way" means the same thing
// on both surface families.
//
// A face here is one cell bounded by four adjacent drawn isocurves. Those
// isocurves sit at Greville abscissae —
// one per control point — so an nu x nv control net draws an
// (nu-1) x (nv-1) grid of cells, and cell (i, j) spans grevilleU[i]..
// grevilleU[i+1] by grevilleV[j]..grevilleV[j+1].
//
// A tensor-product surface's cells are a rectangular grid, so the strip
// through one is every cell sharing its row or column — no traversal, no
// termination cases, unlike the SubD walk over arbitrary topology.
//
// No seam special case, unlike the control-point groups above: a closed
// direction makes the first and last control rows coincide, so
// surfaceRowGroup has to pair them, but cells sit between Grevilles, so
// there is no duplicated cell to pair — a closed surface's cell strip is
// every cell in that row.

// Cell counts for a surface, as [uCells, vCells].
export function surfaceCellCounts(srf) {
  return [srf.ctrlNet.length - 1, srf.ctrlNet[0].length - 1];
}

// The strip of cells running through cell (i0, j0).
//   dir 'u' — every cell along U (i varies, j0 fixed)
//   dir 'v' — every cell along V (i0 fixed, j varies)
// Throws on an out-of-range cell or an unknown direction rather than
// returning an empty strip.
export function surfaceCellStrip(srf, i0, j0, dir) {
  const [uCells, vCells] = surfaceCellCounts(srf);
  if (!(i0 >= 0 && i0 < uCells && j0 >= 0 && j0 < vCells)) {
    throw new Error(`surfaceCellStrip: cell (${i0}, ${j0}) is outside this surface's ${uCells}x${vCells} cell grid`);
  }
  if (dir !== 'u' && dir !== 'v') throw new Error(`surfaceCellStrip: direction must be 'u' or 'v', got "${dir}"`);
  const out = [];
  if (dir === 'u') for (let i = 0; i < uCells; i++) out.push({ i, j: j0 });
  else for (let j = 0; j < vCells; j++) out.push({ i: i0, j });
  return out;
}

// The strip direction a press means — the direction whose bounding isocurve
// the press landed nearest, given its position inside the cell expressed
// as fractions (fu, fv) of that cell's span.
//
// Same rule as the SubD sibling (nearestFaceEdgeToPoint): a press near an
// edge points at the strip that crosses it. Crossing a constant-u isocurve
// steps to the next cell in i, so a press near one yields 'u'.
//
// Compared in cell fractions, not raw parameters: u and v domains have
// unrelated scales (a revolve's sweep parameter against its profile's), so
// raw parameter distances would let the numerically larger domain win
// nearly every press.
//
// A dead-center press is a tie and resolves to 'u' every time, so repeated
// reads of the same press agree.
export function nearestCellDirection(fu, fv) {
  const du = Math.min(fu, 1 - fu); // distance to the nearer constant-u edge
  const dv = Math.min(fv, 1 - fv);
  return du <= dv ? 'u' : 'v';
}

// Surface point inversion: given a 3D point on (or very near) the surface,
// such as a viewport raycast hit, find the (u, v) parameter it corresponds
// to. curve.mjs's closestPointOnCurve solves the 1D analog (coarse search,
// then Newton-Raphson refinement); this is the same two-stage recipe in 2
// parameters. A surface's closest-point problem is a 2-variable
// least-squares minimization of |S(u,v) - P|^2, so the refinement step is
// Gauss-Newton: solve the 2x2 normal-equations system J^T J * delta =
// -J^T r using the first partials Su/Sv, dropping the second-partial term
// full Newton would need. That term is multiplied by the residual r, which
// shrinks toward zero near the closest point.
//
// surfacePointAndPartials is the 2-variable sibling of curve.mjs's
// rationalCurveDerivs: dersBasisFuns gives the value and first-derivative
// basis functions in each direction independently (only Su and Sv are
// needed, no mixed partial), and the quotient rule on the homogeneous form
// applies per direction: Su = (Swu - wu*S)/w, Sv = (Swv - wv*S)/w.
export function surfacePointAndPartials(srf, u, v) {
  const { degU: p, degV: q, knotsU: U, knotsV: V, ctrlNet: net } = srf;
  ensureEvalRows(p, q);
  const i0 = findSpan(net.length - 1, p, u, U), j0 = findSpan(net[0].length - 1, q, v, V);
  dersBasisFunsInto(i0, u, p, 1, U, evalRowsU); // the functions, then their first derivatives
  dersBasisFunsInto(j0, v, q, 1, V, evalRowsV);
  let sx = 0, sy = 0, sz = 0, sw = 0;
  let ux = 0, uy = 0, uz = 0, uw = 0;
  let vx = 0, vy = 0, vz = 0, vw = 0;
  for (let k = 0; k <= p; k++) {
    const row = net[i0 - p + k], N = evalNu[k], D = evalDu[k];
    for (let l = 0; l <= q; l++) {
      const cp = row[j0 - q + l];
      const w = cp[3], x = cp[0] * w, y = cp[1] * w, z = cp[2] * w;
      const a = N * evalNv[l], b = D * evalNv[l], c = N * evalDv[l];
      sx += a * x; sy += a * y; sz += a * z; sw += a * w;
      ux += b * x; uy += b * y; uz += b * z; uw += b * w;
      vx += c * x; vy += c * y; vz += c * z; vw += c * w;
    }
  }
  const x = sx / sw, y = sy / sw, z = sz / sw;
  return {
    point: [x, y, z],
    su: [(ux - uw * x) / sw, (uy - uw * y) / sw, (uz - uw * z) / sw],
    sv: [(vx - vw * x) / sw, (vy - vw * y) / sw, (vz - vw * z) / sw],
  };
}

// Wraps t into [tMin,tMax) when `closed`, otherwise clamps to the domain —
// the domain-boundary rule for every Gauss-Newton step below and in
// refineClosestPointOnSurface (kernel/trim.mjs). A surface closed in a
// direction (a full torus/revolve/sphere sweep) has no domain edge there —
// u=uMin and u=uMax are the same physical point — so a search must be able
// to continue past the seam rather than stop against it.
export function wrapParam(t, tMin, tMax, closed) {
  const span = tMax - tMin;
  if (!closed || span <= 0) return Math.max(tMin, Math.min(tMax, t));
  let r = (t - tMin) % span;
  if (r < 0) r += span;
  return tMin + r;
}

// A pole is rank-1, not rank-0, and a search that treats it as rank-0 cannot
// leave it. Where a revolve's profile meets its axis, every v names the same
// physical point: `sv` collapses, and the Gauss-Newton determinant with it,
// while `su` along the profile stays as large as anywhere else on the
// surface (e.g. 3e+4 against 5e-31). Returning the current point there — the
// only safe move for a 2-D solve that cannot be formed — makes the pole
// absorbing, and a coarse seed grid puts searches there often: on a strongly
// shaped revolve the pole can be the nearest sample of the whole grid,
// because the true minimum lies inside the first cell beside it, where the
// surface expands fastest per unit of u. A target lying on such a surface
// then reads over a millimeter away from it.
//
// The escape is a 1-D move, but the live direction is only half of it: which
// meridian to leave along is decided by the collapsed parameter, whose value
// at a pole is arbitrary. Stepping along the live direction while keeping that
// arbitrary value walks away from the target on any surface whose pole is not
// far from it (on a sphere the step is then rejected and the search stays at
// the pole). So the dead parameter is chosen, not kept: step just off the
// degenerate point (a thousandth of the domain,
// where the collapsed direction has opened up but the geometry is still the
// pole's own neighborhood) and scan the dead parameter across its whole
// domain there, at the same 24 samples the seed grid caps itself at.
//
// A step is taken only if it improves, so a target whose nearest point is the
// pole — anything on the axis — keeps the pole and this returns null,
// leaving the caller to stop where it is.
export function escapeDegeneratePoint(srf, targetPt, u, v, curDistSq, Juu, Jvv, closedU, closedV) {
  if (Juu < 1e-14 && Jvv < 1e-14) return null; // both directions collapsed — no move exists
  const uMin = srf.knotsU[0], uMax = srf.knotsU[srf.knotsU.length - 1];
  const vMin = srf.knotsV[0], vMax = srf.knotsV[srf.knotsV.length - 1];
  const liveIsU = Juu >= Jvv;
  const liveMin = liveIsU ? uMin : vMin, liveMax = liveIsU ? uMax : vMax;
  const deadMin = liveIsU ? vMin : uMin, deadMax = liveIsU ? vMax : uMax;
  const here = liveIsU ? u : v;
  // A pole sits at an end of its own direction's domain, so the step goes
  // toward the interior; from the middle (which no pole occupies) either way
  // is as good.
  const inward = here - liveMin < (liveMax - liveMin) * 0.5 ? 1 : -1;
  const stepped = wrapParam(here + inward * (liveMax - liveMin) * 1e-3, liveMin, liveMax, liveIsU ? closedU : closedV);
  let bestDead = null, bestDistSq = curDistSq;
  for (let k = 0; k < 24; k++) {
    const dead = deadMin + (deadMax - deadMin) * (k / 24);
    const p = liveIsU ? surfacePoint(srf, stepped, dead) : surfacePoint(srf, dead, stepped);
    const dx = p[0] - targetPt[0], dy = p[1] - targetPt[1], dz = p[2] - targetPt[2];
    const d = dx * dx + dy * dy + dz * dz;
    if (d < bestDistSq) { bestDistSq = d; bestDead = dead; }
  }
  if (bestDead === null) return null;
  return liveIsU
    ? { u: stepped, v: bestDead, distSq: bestDistSq }
    : { u: bestDead, v: stepped, distSq: bestDistSq };
}

// The seed grid of the closest-point search, kept with the control net it was
// taken from. A search is usually one of hundreds against one surface, and the
// grid is most of its cost. A kept grid is used only while every number it was
// made from still reads the same, so a control point or knot moved in place
// makes a new one.
const seedGrids = new WeakMap();
function closestPointSeedGrid(srf, gridU, gridV) {
  const { degU, degV, knotsU: U, knotsV: V, ctrlNet: net } = srf;
  const m = net[0].length, n = U.length + V.length + net.length * m * 4;
  const kept = seedGrids.get(net);
  let same = !!kept && kept.from.length === n && kept.m === m && kept.gridU === gridU && kept.gridV === gridV && kept.degU === degU && kept.degV === degV;
  let o = 0;
  if (same) {
    const from = kept.from;
    for (let i = 0; i < U.length && same; i++) if (from[o++] !== U[i]) same = false;
    for (let i = 0; i < V.length && same; i++) if (from[o++] !== V[i]) same = false;
    for (let i = 0; i < net.length && same; i++) {
      const row = net[i];
      for (let j = 0; j < m; j++, o += 4) {
        const c = row[j];
        if (from[o] !== c[0] || from[o + 1] !== c[1] || from[o + 2] !== c[2] || from[o + 3] !== c[3]) { same = false; break; }
      }
    }
    if (same) return kept;
  }
  o = 0;
  const copy = new Float64Array(n);
  for (let i = 0; i < U.length; i++) copy[o++] = U[i];
  for (let i = 0; i < V.length; i++) copy[o++] = V[i];
  for (let i = 0; i < net.length; i++) for (let j = 0; j < m; j++) { const c = net[i][j]; copy[o++] = c[0]; copy[o++] = c[1]; copy[o++] = c[2]; copy[o++] = c[3]; }
  const uMin = U[0], uMax = U[U.length - 1], vMin = V[0], vMax = V[V.length - 1];
  const us = new Float64Array(gridU + 1), vs = new Float64Array(gridV + 1);
  for (let i = 0; i <= gridU; i++) us[i] = uMin + (uMax - uMin) * (i / gridU);
  for (let j = 0; j <= gridV; j++) vs[j] = vMin + (vMax - vMin) * (j / gridV);
  const grid = { from: copy, m, gridU, gridV, degU, degV, us, vs, points: surfacePointGrid(srf, us, vs) };
  seedGrids.set(net, grid);
  return grid;
}

// Closest (u, v) on the surface to an arbitrary 3D point. Stage 1: a coarse
// parameter-space grid search (resolution scales with the control net's
// size, clamped to [8,24] per direction, so a dense net is not under-seeded).
// Stage 2: bounded Gauss-Newton refinement. A direction the surface is
// closed in wraps at the domain boundary instead of clamping (wrapParam), so
// the search can cross a torus/revolve seam. A step that worsens the
// distance is backtracked (halved, up to 5 times) rather than rejected: only
// on an affine surface (a plane or a straight-profile ruled extrusion) does
// Gauss-Newton converge in one exact step; on a curved surface the full step
// often overshoots (the curvature term (S-P).Suu is dropped), and rejecting
// it would freeze the search at its current point. A smaller step along the
// same direction is usually still an improvement.
export function closestPointOnSurface(srf, targetPt, opts = {}) {
  const uMin = srf.knotsU[0], uMax = srf.knotsU[srf.knotsU.length - 1];
  const vMin = srf.knotsV[0], vMax = srf.knotsV[srf.knotsV.length - 1];
  const gridU = opts.gridU ?? Math.max(8, Math.min(24, srf.ctrlNet.length * 3));
  const gridV = opts.gridV ?? Math.max(8, Math.min(24, srf.ctrlNet[0].length * 3));
  const { closedU, closedV } = surfaceClosure(srf);
  const distSq = (p) => {
    const dx = p[0] - targetPt[0], dy = p[1] - targetPt[1], dz = p[2] - targetPt[2];
    return dx * dx + dy * dy + dz * dz;
  };
  /* The grid's best sample is not always in the right basin, and descending
     from it alone gives a wrong answer rather than a slow one. A surface that
     comes back near itself has several locally nearest places, the grid
     resolves each only to its own spacing, and where a tight lobe is sampled
     closer than the true nearest region the solve converges in the lobe,
     somewhere else on the shape.

     Grid density does not fix this: on a freeform rim, seeds of 12, 30, 48, 96
     and 192 all find the right point at 0.005mm, while 24 returns 6.57mm
     because at that spacing one sample lands on the tightest lobe.

     So every local minimum of the grid is a candidate and the best three are
     each descended from, keeping whichever converges nearest. The extra cost
     falls only on surfaces with more than one candidate. */
  const { us, vs, points } = closestPointSeedGrid(srf, gridU, gridV);
  const stride = gridV + 1, d2 = new Float64Array(us.length * stride);
  for (let k = 0, o = 0; k < d2.length; k++, o += 3) {
    const dx = points[o] - targetPt[0], dy = points[o + 1] - targetPt[1], dz = points[o + 2] - targetPt[2];
    d2[k] = dx * dx + dy * dy + dz * dz;
  }
  const seedAt = (k) => ({ u: us[Math.floor(k / stride)], v: vs[k % stride], d: d2[k] });
  const seeds = [];
  for (let i = 0, k = 0; i <= gridU; i++) {
    // The neighbor past an edge is the cell itself, or across the seam.
    const up = (i > 0 ? i - 1 : closedU ? gridU - 1 : 0) * stride, down = (i < gridU ? i + 1 : closedU ? 1 : gridU) * stride;
    for (let j = 0; j <= gridV; j++, k++) {
      const d = d2[k];
      if (d <= d2[up + j] && d <= d2[down + j]
        && d <= d2[i * stride + (j > 0 ? j - 1 : closedV ? gridV - 1 : 0)]
        && d <= d2[i * stride + (j < gridV ? j + 1 : closedV ? 1 : gridV)]) seeds.push(seedAt(k));
    }
  }
  seeds.sort((a, b) => a.d - b.d).splice(3);
  if (!seeds.length) { let best = 0; for (let k = 1; k < d2.length; k++) if (d2[k] < d2[best]) best = k; seeds.push(seedAt(best)); }
  const refineFrom = (seed) => {
  let u = seed.u, v = seed.v, curDistSq = seed.d, at = null;
  for (let iter = 0; iter < 20; iter++) {
    const { point, su, sv } = surfacePointAndPartials(srf, u, v);
    const r = [point[0] - targetPt[0], point[1] - targetPt[1], point[2] - targetPt[2]];
    const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const Juu = dot3(su, su), Juv = dot3(su, sv), Jvv = dot3(sv, sv);
    const bu = dot3(su, r), bv = dot3(sv, r);
    const det = Juu * Jvv - Juv * Juv;
    if (Math.abs(det) < 1e-14) {
      const esc = escapeDegeneratePoint(srf, targetPt, u, v, curDistSq, Juu, Jvv, closedU, closedV);
      if (!esc) break;
      u = esc.u; v = esc.v; curDistSq = esc.distSq;
      continue;
    }
    const du = -(Jvv * bu - Juv * bv) / det;
    const dv = -(Juu * bv - Juv * bu) / det;
    let accepted = false, didConverge = false;
    for (let bt = 0, step = 1; bt < 5; bt++, step *= 0.5) {
      const uNext = wrapParam(u + du * step, uMin, uMax, closedU);
      const vNext = wrapParam(v + dv * step, vMin, vMax, closedV);
      const pNext = surfacePoint(srf, uNext, vNext), nextDistSq = distSq(pNext);
      if (nextDistSq <= curDistSq + 1e-12) {
        didConverge = Math.abs(uNext - u) < 1e-10 && Math.abs(vNext - v) < 1e-10;
        u = uNext; v = vNext; curDistSq = nextDistSq; at = { u, v, p: pNext };
        accepted = true;
        break;
      }
    }
    if (!accepted || didConverge) break;
  }
  // The point last evaluated at (u, v), when there is one: evaluating it again gives the same numbers.
  return { u, v, point: at && at.u === u && at.v === v ? at.p : surfacePoint(srf, u, v), distance: Math.sqrt(curDistSq), distSq: curDistSq };
  };
  /* A start already in the right place. A caller walking a point onto a surface a
     step at a time knows the (u, v) it found a step ago, and its point is on the
     surface to within a hair. Descending from there and landing within
     `near.within` of the target is the answer the grid would give: no other part of
     the surface can be nearer than a point that is on it. Anything further away is
     searched for from the grid, as always. */
  if (opts.near && Number.isFinite(opts.near.u) && Number.isFinite(opts.near.v) && opts.near.within > 0) {
    const u0 = wrapParam(opts.near.u, uMin, uMax, closedU), v0 = wrapParam(opts.near.v, vMin, vMax, closedV);
    const got = refineFrom({ u: u0, v: v0, d: distSq(surfacePoint(srf, u0, v0)) });
    if (got.distSq <= opts.near.within * opts.near.within) return got;
  }
  let best = null;
  for (const seed of seeds) {
    const got = refineFrom(seed);
    if (!best || got.distSq < best.distSq) best = got;
  }
  /* A sharp corner inside the surface stops the search on the wrong side of it.
     An extrusion of a profile with corners is one surface whose corners are knots
     of full multiplicity: the surface is only C0 there, and a descent cannot turn
     the corner. A seed on the neighbouring span either runs to the knot and stops
     (from that side the surface only leads away) or settles on a true local
     minimum of the neighbouring span. Measured on a capped extrude of lines and a
     sketch curve: a vertex on line B-C read 4.0625mm off its own wall (the
     distance to corner C), and points on the curve just past corner F read up to
     15.87mm off it (their perpendicular feet on line E-F, half a span short of
     the corner); the solid exported as loose surfaces. So unless the answer
     already lies on the surface, every corner knot is descended from again, from
     just either side of it, keeping the nearest. Only extrusions of cornered
     profiles have such knots, and a point on the surface pays nothing. */
  const kinksOf = (knots, deg) => {
    const lo = knots[deg], hi = knots[knots.length - 1 - deg], eps = (hi - lo) * 1e-9, out = [];
    for (let i = deg + 1; i < knots.length - deg - 1;) {
      let j = i;
      while (j + 1 < knots.length && Math.abs(knots[j + 1] - knots[i]) <= eps) j++;
      if (j - i + 1 >= deg && knots[i] > lo + eps && knots[i] < hi - eps) out.push(knots[i]);
      i = j + 1;
    }
    return out;
  };
  const kinksU = srf.degU > 0 ? kinksOf(srf.knotsU, srf.degU) : [];
  const kinksV = srf.degV > 0 ? kinksOf(srf.knotsV, srf.degV) : [];
  // "On the surface" in the net's own scale: a billionth of its extent.
  let onSurfSq = 0;
  if (kinksU.length || kinksV.length) {
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const row of srf.ctrlNet) for (const q of row) for (let k = 0; k < 3; k++) { if (q[k] < lo[k]) lo[k] = q[k]; if (q[k] > hi[k]) hi[k] = q[k]; }
    onSurfSq = (Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 1e-9) ** 2;
  }
  if ((kinksU.length || kinksV.length) && best.distSq > onSurfSq) {
    const hu = (uMax - uMin) * 1e-6, hv = (vMax - vMin) * 1e-6;
    const start = best;
    const nudges = [];
    for (const k of kinksU) nudges.push([k - hu, start.v], [k + hu, start.v]);
    for (const k of kinksV) nudges.push([start.u, k - hv], [start.u, k + hv]);
    for (const [u0, v0] of nudges) {
      const u = wrapParam(u0, uMin, uMax, closedU), v = wrapParam(v0, vMin, vMax, closedV);
      const got = refineFrom({ u, v, d: distSq(surfacePoint(srf, u, v)) });
      if (got.distSq < best.distSq * (1 - 1e-9) - 1e-18) best = got;
      if (best.distSq <= onSurfSq) break;
    }
  }
  return best;
}

// V-direction sample parameters for tessellation, with a density floor per
// span. A uniform V loop (`v = vMin + (j/vRes)*(vMax-vMin)`) ignores the
// surface's span boundaries. On an irregular swept rail (a short fillet-arc
// span next to long straight runs) one span's share of the V domain can be
// under 0.01, and at `vRes=96` the uniform step (≈0.0104) can place no
// sample strictly inside it, so two samples several degrees of surface
// curvature apart are joined by one straight mesh edge. On a 15mm-corner
// fixture swept with a 5mm tube this gave a 16.9-degree adjacent-face-normal
// fold, though the surface is G1 across those knots (derivative dot >= 0.999,
// the same test `tessellateSurface` uses for U-direction breaks). It is a
// sampling gap, not a kink, so the remedy adds density, not a duplicated
// vertex row.
//
// Every span boundary in `srf.knotsV` (knots of multiplicity >= degV,
// excluding the two domain ends — the same joint test as `kernel/sweep.mjs`'s
// `railHardBreakParams`) is found, and any span whose uniform allotment
// falls under `minSamplesPerSpan` (default 48, `kernel/sweep.mjs`'s
// `MIN_SPAN_SAMPLES`) gets extra evenly spaced samples merged in. A surface
// with a single span returns the plain uniform array. On the 15mm fixture the
// worst fold drops from 16.9 to 2.4 degrees; the residual is finite density.
//
// Known limitation: when a Pipe's corner radius is smaller than the tube's
// cross-section radius (e.g. a 2mm fillet with a 5mm tube), the fold stays at
// 176-179 degrees at any density and grows slightly as density rises. Across
// corner radii from 2mm to 40mm the fold stays at 150-179 degrees while the
// corner radius is below the tube radius and drops to single digits above
// it: the swept surface intersects itself, since a tube cannot bend around a
// radius of curvature smaller than its own without overlapping. No
// tessellation density resolves that; it would need self-intersection
// handling at Pipe-build time (e.g. refusing or clamping a `cornerRadius`
// smaller than `radius`).
export function tessellationVSamples(srf, vRes, minSamplesPerSpan = 48) {
  const vMin = srf.knotsV[srf.degV], vMax = srf.knotsV[srf.knotsV.length - 1 - srf.degV];
  const vSamples = [];
  for (let j = 0; j <= vRes; j++) vSamples.push(vMin + (j / vRes) * (vMax - vMin));
  const mult = new Map();
  for (const k of srf.knotsV) mult.set(k, (mult.get(k) || 0) + 1);
  const bounds = [vMin];
  for (const [k, m] of mult) {
    if (k <= vMin + 1e-9 || k >= vMax - 1e-9 || m < srf.degV) continue; // domain boundary, or multiplicity below degV — not a span break
    bounds.push(k);
  }
  bounds.push(vMax);
  bounds.sort((a, b) => a - b);
  if (bounds.length <= 2 || !minSamplesPerSpan) return vSamples; // single span (or disabled): plain uniform
  const merged = new Set(vSamples);
  const uniformStep = (vMax - vMin) / vRes;
  for (let s = 0; s < bounds.length - 1; s++) {
    const lo = bounds[s], hi = bounds[s + 1];
    let inside = 0;
    for (const v of vSamples) if (v > lo + 1e-9 && v < hi - 1e-9) inside++;
    if (inside >= minSamplesPerSpan) continue;
    /* A forced sample that lands almost on top of a uniform one adds a
       sliver, not density. `Set` dedupes on exact equality, so two
       parameters a millionth of a span apart both survive and the grid gets a
       row strip that width — triangles whose circumradius-to-inradius ratio
       runs into the hundreds on a surface that is otherwise evenly meshed, and
       the worst-shaped triangles in the whole mesh on every closed revolve.
       The two lists nearly coincide by construction whenever this fires: a span
       one sample short of the floor is allotted 47 uniform samples at k/48 of
       the span and then handed 48 forced ones at k/49, which agree to
       1/(48*49) at the span ends and only separate toward the middle.
       A forced sample within a quarter of the local spacing of a uniform one is
       therefore dropped, not added: the uniform sample already resolves that
       part of the span, so the span still clears `minSamplesPerSpan` counting
       it. */
    const gap = Math.min((hi - lo) / (minSamplesPerSpan + 1), uniformStep) * 0.25;
    for (let k = 1; k <= minSamplesPerSpan; k++) {
      const v = lo + (hi - lo) * k / (minSamplesPerSpan + 1);
      if (Math.abs(v - (vMin + Math.round((v - vMin) / uniformStep) * uniformStep)) <= gap) continue;
      merged.add(v);
    }
  }
  return [...merged].sort((a, b) => a - b);
}

// Arc-length grid resolution — a declared `uRes x vRes` is a count, and a
// count says nothing about the shape it is counting across. The same 96x192
// grid that is well proportioned on a sphere puts 192 divisions along the
// 7mm straight wall of a disc extrusion whose circumference is 283mm, so its
// cells measure 1.47 x 0.036 units and its triangles carry interior angles
// under 3 degrees. A rasterizer hides that; a path tracer draws it.
//
// The measurement is chord deviation in world units, not parameter span.
// A coarse probe grid (`probe` cells per direction, capped by the declared
// count so a small grid is never probed more finely than it is drawn) is
// evaluated once, and three deviations are read off it:
//
//   devU  the sagitta of an isocurve in U — the perpendicular distance of a
//         sample from the chord joining its two neighbors along U. Zero on
//         a straight ruling, largest where the surface turns tightest.
//   devV  the same one direction over.
//   devT  the twist: the distance of a cell's fourth corner from the plane
//         of its other three. This is the term a per-direction sagitta
//         cannot see, and it is the one that matters for a bilinear patch
//         with a corner lifted — every isocurve of that saddle is a straight
//         line, devU and devV are both exactly zero, and the patch still
//         needs subdividing both ways. Planarity of the control net is the
//         wrong test for the same reason; developability is the right one,
//         and devT is what measures it.
//
// A chord's sagitta scales as the square of the sample spacing and a
// bilinear cell's twist error scales as the product of its two spacings, so
// each deviation can be re-evaluated at any division count without
// re-sampling: dev(n) = devU * (su/n)^2, and devT(nu,nv) = devT * (su/nu) *
// (sv/nv).
//
// The tolerance is the declared grid's own worst deviation, not a new
// constant. Evaluate all three at the declared counts, take the largest, and
// solve each direction for the count that meets exactly that. Three
// properties follow, and they are what make this safe under every surface:
//
//   1. Nothing gets coarser than it was. The direction that set the
//      tolerance solves back to its own declared count; every other
//      direction was already finer than the tolerance and can only shrink.
//      The mesh's worst chord deviation is therefore unchanged, by
//      construction.
//   2. The count never rises. Both results are clamped to the declared
//      counts, so no surface costs more triangles than declared — including
//      under the aspect guard below. A ruled wall declared with
//      one division across stays at one division across, which is exact.
//   3. It composes with a global density multiplier. Applied after that
//      multiplier has scaled the declared counts, doubling the multiplier
//      quarters the tolerance and doubles both solved counts — linear
//      density scaling, preserved exactly.
//
// Curvature falls out of the same mechanism. Equal deviation in both directions means cell edges in the ratio
// 1/sqrt(curvature), so a tight fillet gets shorter edges than a slack one
// of the same arc length, and a flat span collapses to a single division,
// with no separate curvature term and no second set of constants to tune.
//
// The aspect guard is the one place arc length itself is read. Equal
// deviation does not imply a square cell: on a surface that is curved one
// way and straight the other, the straight direction solves to one division
// and the cell is as long as the surface. That is geometrically exact and
// shades exactly — a ruled quad is planar and its normal is constant along
// the ruling — but a cell tens of times longer than it is wide still yields
// slivers a tracer can find. So a direction is subdivided further, up to but
// never past its declared count, until no cell edge exceeds `maxCellAspect`
// times the other. On a ruled wall whose declared count across is already 1
// the clamp holds it at 1, which is why a ruled extrusion cannot be inflated
// by this.
//
// A surface that is already exact is left alone. When all three deviations
// sit at the numerical floor the patch is planar (or bilinear-flat) and the
// declared counts carry information this function does not have — a plane in
// a modeling application is resolved for the shape it is about to be
// deformed into, not the flat one it starts as — so the declared counts are
// returned untouched rather than collapsed to a single quad.
//
// Below `minCells` the mechanism is skipped entirely: a grid that small has
// no waste to reclaim, the probe would cost more than the mesh, and the
// per-object budgets that produce those grids are deliberate.
export function tessellationGridResolution(srf, uRes, vRes, opts = {}) {
  const minCells = opts.minCells == null ? 1024 : opts.minCells;
  const maxAspect = opts.maxCellAspect == null ? 3 : opts.maxCellAspect;
  const probeCells = opts.probe == null ? 16 : opts.probe;
  const out = (u, v, engaged, note) => ({ uRes: u, vRes: v, engaged, note });
  if (!Number.isFinite(uRes) || !Number.isFinite(vRes) || uRes < 1 || vRes < 1) return out(uRes, vRes, false, 'no declared grid to reallocate');
  if (uRes * vRes < minCells) return out(uRes, vRes, false, 'declared grid is below the reallocation floor');
  const uMin = srf.knotsU[srf.degU], uMax = srf.knotsU[srf.knotsU.length - 1 - srf.degU];
  const vMin = srf.knotsV[srf.degV], vMax = srf.knotsV[srf.knotsV.length - 1 - srf.degV];
  const su = Math.max(2, Math.min(probeCells, Math.floor(uRes)));
  const sv = Math.max(2, Math.min(probeCells, Math.floor(vRes)));
  const P = [];
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i <= su; i++) {
    const u = uMin + (i / su) * (uMax - uMin);
    const row = [];
    for (let j = 0; j <= sv; j++) {
      const p = surfacePoint(srf, u, vMin + (j / sv) * (vMax - vMin));
      if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) return out(uRes, vRes, false, 'probe hit a non-finite surface point');
      for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
      row.push(p);
    }
    P.push(row);
  }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(diag > 0)) return out(uRes, vRes, false, 'the probe collapsed to a point');
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  // The perpendicular distance of p1 from the chord p0->p2 — the sagitta the
  // mesh would carry if p1 were skipped and that chord drawn instead. That
  // chord spans two probe steps, and a sagitta scales as the square of its
  // chord, so the reading is divided by four to express it at one probe step —
  // the same unit the twist term below is already measured in, and the unit
  // every scaling here assumes.
  const sagitta = (p0, p1, p2) => {
    const c = sub(p2, p0), L = len(c);
    if (L < 1e-15) return len(sub(p1, p0)) / 4; // a closed or collapsed triple — the whole excursion is the error
    return len(cross(sub(p1, p0), c)) / L / 4;
  };
  // The distance of d from the plane through a, b, c — zero exactly when the
  // cell is planar, which is what makes a ruled direction free.
  const planeDev = (a, b, c, d) => {
    const n = cross(sub(b, a), sub(c, a)), L = len(n);
    if (L < 1e-15) return 0; // three collinear corners carry no plane to measure against
    const e = sub(d, a);
    return Math.abs((e[0] * n[0] + e[1] * n[1] + e[2] * n[2]) / L);
  };
  let devU = 0, devV = 0, devT = 0, lenU = 0, lenV = 0;
  for (let j = 0; j <= sv; j++) {
    let L = 0;
    for (let i = 0; i < su; i++) L += len(sub(P[i + 1][j], P[i][j]));
    if (L > lenU) lenU = L;
    for (let i = 1; i < su; i++) { const d = sagitta(P[i - 1][j], P[i][j], P[i + 1][j]); if (d > devU) devU = d; }
  }
  for (let i = 0; i <= su; i++) {
    let L = 0;
    for (let j = 0; j < sv; j++) L += len(sub(P[i][j + 1], P[i][j]));
    if (L > lenV) lenV = L;
    for (let j = 1; j < sv; j++) { const d = sagitta(P[i][j - 1], P[i][j], P[i][j + 1]); if (d > devV) devV = d; }
  }
  for (let i = 0; i < su; i++) for (let j = 0; j < sv; j++) {
    const d = planeDev(P[i][j], P[i + 1][j], P[i][j + 1], P[i + 1][j + 1]);
    if (d > devT) devT = d;
  }
  const flatEps = 1e-9 * diag;
  if (devU <= flatEps && devV <= flatEps && devT <= flatEps) return out(uRes, vRes, false, 'planar within tolerance — the declared grid carries the intent');

  /* The target deviation, and why there are two ways to set it.

     By default the target is the declared grid's own worst chord deviation, so
     this function only redistributes density between the two directions
     and can never call a grid finer than it needs to be. That is right when the
     declared grid means something -- the untrimmed path derives it from the
     surface, so it carries the caller's intent and is worth preserving.

     It is wrong when the declared grid is a constant. The trimmed path hands
     every piece a flat 64x64 with no relation to its size, and a self-
     referential target can only agree with it: a 5mm fillet band on a 90mm
     box edge solves back to 64x64 and costs 8192 triangles, of which the arc
     needs about 15. On a filleted box that is 110,592 of its 116,320
     triangles, with cells of aspect 11,145:1 -- needles, which make a fillet
     show its tessellation under a shiny material.

     `relTolerance` sets the target instead as a fraction of arc length, per
     direction. Per direction is what matters: a band's bounding box is
     dominated by its 90mm length while the curvature a viewer can see is the
     5mm arc, so one tolerance taken from the diagonal is set by the direction
     that is already straight. Each direction is allowed a sagitta proportional
     to its own extent, which is what makes the result scale-invariant.

     `absTolerance` (model units) is a floor under the relative target: a
     scale-invariant target asks a 2 mm face for the grid of a 200 mm one,
     resolving sags far below anything drawn.

     Neither mode returns a count higher than the one handed in. */
  const relTol = opts.relTolerance == null ? 0 : opts.relTolerance;
  const absTol = opts.absTolerance == null ? 0 : opts.absTolerance;
  const relative = relTol > 0 && lenU > 0 && lenV > 0;
  const tolU = relative ? Math.max(lenU * relTol, absTol) : Math.max(devU * (su / uRes) ** 2, devV * (sv / vRes) ** 2, devT * (su / uRes) * (sv / vRes));
  const tolV = relative ? Math.max(lenV * relTol, absTol) : tolU;
  const tolT = Math.min(tolU, tolV);
  const tol = tolU;
  if (!(tolU > 0 && tolV > 0)) return out(uRes, vRes, false, 'the declared grid already meets the surface exactly');
  let nu = devU > flatEps ? su * Math.sqrt(devU / tolU) : 1;
  let nv = devV > flatEps ? sv * Math.sqrt(devV / tolV) : 1;
  if (devT > flatEps) {
    const at = devT * (su / nu) * (sv / nv);
    if (at > tolT) { const s = Math.sqrt(at / tolT); nu *= s; nv *= s; }
  }
  nu = Math.max(1, Math.min(Math.round(uRes), Math.ceil(nu - 1e-9)));
  nv = Math.max(1, Math.min(Math.round(vRes), Math.ceil(nv - 1e-9)));
  // The aspect guard. The clamp to the declared count keeps a ruled wall
  // declared at one division across from being inflated.
  if (maxAspect > 0 && lenU > 0 && lenV > 0) {
    const hu = lenU / nu, hv = lenV / nv;
    if (hu > maxAspect * hv) nu = Math.min(Math.round(uRes), Math.ceil(lenU / (maxAspect * hv)));
    else if (hv > maxAspect * hu) nv = Math.min(Math.round(vRes), Math.ceil(lenV / (maxAspect * hu)));
  }
  return { uRes: nu, vRes: nv, engaged: true,
    note: relative
      ? `solved for a chord deviation of ${relTol} of each direction's own arc length`
      : 'solved for equal chord deviation at the declared grid\'s own worst',
    devU, devV, devT, lenU, lenV, tol, probeU: su, probeV: sv };
}

/* The grid a trimmed face is cut into, placed by measured sag rather than
   spaced evenly. `tessellationGridResolution` answers with two counts, so the
   tightest curvature anywhere on a face sets the spacing everywhere on it: a
   panel with one rolled edge of 1.3 mm radius is gridded at that roll's pitch
   across its whole gentle middle. This answers with the breaks themselves —
   ascending parameter values from the domain's start to its end — and each
   interval is only as short as the surface over it needs.

   Every distinct knot is a break, so a kink at a knot is always a grid
   line. Each pass measures every cell on the current breaks:

     along u   the sag of the u-isocurve over each interval, at a quarter, a
               half and three quarters, on both of the cell's v breaks, and at
               the half on its middle v line;
     along v   the same, one direction over;
     across    the distance, along the cell's normal, of the surface at the
               cell's centre from the midpoint of the diagonal the mesh draws
               there — the twist a per-direction sag cannot see.

   A ratio is a cell's sag over its direction's tolerance. A knot span that
   holds a ratio above one takes more intervals — at least the sum of the
   square roots of its intervals' ratios, since sag goes as the square of the
   spacing — and every span is re-placed so its intervals share the measured
   need evenly. Passes repeat until no ratio is above one. Only cells meeting
   `region` (the trim loop's box) are measured: a cell the trim removes draws
   nothing, so its curvature places nothing.

   The tolerance is the pair `tessellationGridResolution` takes, per
   direction: `relTolerance` of that direction's arc length across the region,
   never below `absTolerance` (model units). The centre test takes the larger
   of the two: the drawn diagonal already carries both directions' sag, so only
   what exceeds the looser one is twist, and it is charged to both directions.

   A face whose need outgrows the declared count is placed again at that count
   with the same distribution, so it never has more intervals than declared in
   either direction. `null` means "not engaged" and the caller keeps the even
   grid: the surface is planar over the region (the declared grid carries
   intent this function does not have — see tessellationGridResolution), the
   knot spans alone outnumber the declared count, a sample was not finite, or
   the need passed eight times the declared count. */
export function tessellationGridBreaks(srf, uRes, vRes, opts = {}) {
  const p = srf.degU, q = srf.degV, U = srf.knotsU, V = srf.knotsV, net = srf.ctrlNet;
  if (!Array.isArray(net) || !net.length || !Array.isArray(net[0]) || !net[0].length) return null;
  let capU = Math.round(uRes), capV = Math.round(vRes);
  if (!(capU >= 1) || !(capV >= 1)) return null;
  const uMin = U[0], uMax = U[U.length - 1], vMin = V[0], vMax = V[V.length - 1];
  if (!(uMax > uMin) || !(vMax > vMin)) return null;
  const n = net.length - 1, m = net[0].length - 1;
  const nc = m + 1, Pw = new Float64Array((n + 1) * nc * 4);
  for (let i = 0, o = 0; i <= n; i++) for (let j = 0; j < nc; j++, o += 4) { const c = net[i][j], w = c[3]; Pw[o] = c[0] * w; Pw[o + 1] = c[1] * w; Pw[o + 2] = c[2] * w; Pw[o + 3] = w; }
  let bad = false;
  // Samples persist across refinement passes: a break, once placed, stays.
  // The samples share their parameters along rows and columns, so each u keeps
  // its span and basis with its column of points, and each v its span and basis.
  const memo = new Map(), vBasis = new Map();
  const ev = (u, v) => {
    let col = memo.get(u);
    if (!col) { const iu = findSpan(n, p, u, U), Nu = new Float64Array(p + 1); basisFunsInto(iu, u, p, U, Nu); col = { iu, Nu, pts: new Map() }; memo.set(u, col); }
    const hit = col.pts.get(v);
    if (hit) return hit;
    let bv = vBasis.get(v);
    if (!bv) { const iv = findSpan(m, q, v, V), Nv = new Float64Array(q + 1); basisFunsInto(iv, v, q, V, Nv); bv = { iv, Nv }; vBasis.set(v, bv); }
    const iu = col.iu, Nu = col.Nu, iv = bv.iv, Nv = bv.Nv;
    let x = 0, y = 0, z = 0, w = 0;
    for (let k = 0; k <= p; k++) {
      const a = Nu[k];
      for (let l = 0, o = ((iu - p + k) * nc + iv - q) * 4; l <= q; l++, o += 4) {
        const b = a * Nv[l];
        x += b * Pw[o]; y += b * Pw[o + 1]; z += b * Pw[o + 2]; w += b * Pw[o + 3];
      }
    }
    const P = [x / w, y / w, z / w];
    if (!Number.isFinite(P[0]) || !Number.isFinite(P[1]) || !Number.isFinite(P[2])) bad = true;
    col.pts.set(v, P);
    return P;
  };
  const R = opts.region;
  const clampU = (t) => Math.max(uMin, Math.min(uMax, t)), clampV = (t) => Math.max(vMin, Math.min(vMax, t));
  const ru0 = R ? clampU(R.uMin) : uMin, ru1 = R ? clampU(R.uMax) : uMax;
  const rv0 = R ? clampV(R.vMin) : vMin, rv1 = R ? clampV(R.vMax) : vMax;
  if (!(ru1 > ru0) || !(rv1 > rv0)) return null;
  /* The grid is laid over the region only. Outside it, between the region and
     the domain's edge, one interval each side: those cells hold no trim loop and
     draw nothing, so breaks there are waste. The region is padded by a
     thousandth of the domain so no grid line runs through the loop's extreme
     point. The declared count is a count over the whole domain, so the
     ceiling inside the region is its share of it — never more cells inside the
     trim than an even grid at the declared count put there. */
  const inside = (K, lo, hi, a, b) => {
    const pad = (hi - lo) * 1e-3;
    const a0 = a - pad > lo + pad ? a - pad : lo, b0 = b + pad < hi - pad ? b + pad : hi;
    const out = [lo];
    if (a0 > lo) out.push(a0);
    for (const k of K) if (k > out[out.length - 1] && k < b0) out.push(k);
    if (b0 < hi) out.push(b0);
    out.push(hi);
    return { out, outside: (a0 > lo ? 1 : 0) + (b0 < hi ? 1 : 0), share: (b0 - a0) / (hi - lo) };
  };
  const gu = inside(U, uMin, uMax, ru0, ru1), gv = inside(V, vMin, vMax, rv0, rv1);
  let ub = gu.out, vb = gv.out;
  capU = Math.max(ub.length - 1, Math.round(capU * gu.share) + gu.outside);
  capV = Math.max(vb.length - 1, Math.round(capV * gv.share) + gv.outside);
  if (ub.length - 1 > Math.round(uRes) || vb.length - 1 > Math.round(vRes)) return null;
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  // Each direction's longest isocurve across the region, and the region's extent.
  const PR = 16;
  let lenU = 0, lenV = 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const G = [];
  for (let i = 0; i <= PR; i++) {
    const row = [];
    for (let j = 0; j <= PR; j++) {
      const P = ev(ru0 + (ru1 - ru0) * i / PR, rv0 + (rv1 - rv0) * j / PR);
      for (let k = 0; k < 3; k++) { if (P[k] < lo[k]) lo[k] = P[k]; if (P[k] > hi[k]) hi[k] = P[k]; }
      row.push(P);
    }
    G.push(row);
  }
  if (bad) return null;
  for (let j = 0; j <= PR; j++) { let L = 0; for (let i = 0; i < PR; i++) L += dist(G[i + 1][j], G[i][j]); if (L > lenU) lenU = L; }
  for (let i = 0; i <= PR; i++) { let L = 0; for (let j = 0; j < PR; j++) L += dist(G[i][j + 1], G[i][j]); if (L > lenV) lenV = L; }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(diag > 0)) return null;
  const relTol = opts.relTolerance == null ? 0 : opts.relTolerance;
  const absTol = opts.absTolerance == null ? 0 : opts.absTolerance;
  const maxAspect = opts.maxCellAspect == null ? 3 : opts.maxCellAspect;
  const tolU0 = Math.max(lenU * relTol, absTol), tolV0 = Math.max(lenV * relTol, absTol);
  if (!(tolU0 > 0) || !(tolV0 > 0)) return null;
  const flat = 1e-9 * diag;
  // The perpendicular distance of s from the chord a->b.
  const sag = (a, b, s) => {
    const cx = b[0] - a[0], cy = b[1] - a[1], cz = b[2] - a[2];
    const ex = s[0] - a[0], ey = s[1] - a[1], ez = s[2] - a[2];
    const L2 = cx * cx + cy * cy + cz * cz;
    if (!(L2 > 0)) return Math.hypot(ex, ey, ez);
    const t = (ex * cx + ey * cy + ez * cz) / L2;
    return Math.hypot(ex - t * cx, ey - t * cy, ez - t * cz);
  };
  // The sag of the isocurve between two lattice points, at its quarters.
  const isoSag = (ua, va, ue, ve) => {
    const a = ev(ua, va), b = ev(ue, ve);
    return Math.max(sag(a, b, ev(ua + (ue - ua) / 4, va + (ve - va) / 4)),
      sag(a, b, ev((ua + ue) / 2, (va + ve) / 2)),
      sag(a, b, ev(ua + 3 * (ue - ua) / 4, va + 3 * (ve - va) / 4)));
  };
  // The intervals meeting [a, b].
  const range = (B, a, b) => {
    let i0 = 0; while (i0 < B.length - 2 && B[i0 + 1] <= a) i0++;
    let i1 = B.length - 2; while (i1 > 0 && B[i1] >= b) i1--;
    return [i0, Math.max(i0, i1)];
  };
  // Each interval split into the number of equal pieces `pieces(k)` asks for.
  const split = (B, pieces) => {
    let changed = false;
    const out = [];
    for (let k = 0; k < B.length - 1; k++) {
      out.push(B[k]);
      const c = pieces(k);
      if (c > 1) {
        changed = true;
        for (let s = 1; s < c; s++) out.push(B[k] + (B[k + 1] - B[k]) * s / c);
      }
    }
    out.push(B[B.length - 1]);
    return { out, changed };
  };
  // The knot spans, as [first, last] break indices into the current breaks.
  const spansOf = (B, K) => {
    const out = [];
    let k = 0;
    for (let s = 0; s < K.length - 1; s++) {
      const a = k;
      while (k < B.length - 1 && B[k + 1] <= K[s + 1]) k++;
      out.push([a, k - 1]);
    }
    return out;
  };
  /* Places `counts[s]` intervals in knot span s, equidistributing `weight`:
     weight[i] is how many pieces interval i of B asks for, spread evenly
     across it. Every knot stays a break. */
  const place = (B, K, weight, counts) => {
    const out = [B[0]];
    spansOf(B, K).forEach(([a, b], s) => {
      const n = counts[s];
      let W = 0;
      for (let i = a; i <= b; i++) W += weight[i];
      let i = a, acc = 0;
      for (let k = 1; k < n; k++) {
        const target = W * k / n;
        while (i < b && acc + weight[i] < target) { acc += weight[i]; i++; }
        const f = weight[i] > 0 ? Math.min(1, Math.max(0, (target - acc) / weight[i])) : 0.5;
        out.push(B[i] + (B[i + 1] - B[i]) * f);
      }
      out.push(K[s + 1]);
    });
    return out;
  };
  // The pieces an interval asks for: the square root of its sag ratio, floored.
  const pieces = (r) => Math.sqrt(Math.max(r, 1e-4));
  const ub0 = ub, vb0 = vb;
  const ceilU = 8 * capU, ceilV = 8 * capV;
  const tolT = Math.max(tolU0, tolV0);
  /* Each pass measures every cell on the current breaks. A ratio is a cell's
     sag over its direction's tolerance; a knot span holding a ratio above one
     takes more intervals (at least the sum of the square roots of its
     intervals' ratios, since sag goes as the square of the spacing), and every
     span is re-placed so its intervals share the measured need evenly. */
  let bu = ub0, bv = vb0, sawCurve = false, done = false, rU = null, rV = null;
  const nU = new Array(ub0.length - 1).fill(1), nV = new Array(vb0.length - 1).fill(1);
  for (let pass = 0; pass < 16 && !done; pass++) {
    const [i0, i1] = range(bu, ru0, ru1), [j0, j1] = range(bv, rv0, rv1);
    rU = new Float64Array(bu.length - 1); rV = new Float64Array(bv.length - 1);
    for (let i = i0; i <= i1; i++) {
      const ua = bu[i], ue = bu[i + 1], um = (ua + ue) / 2;
      for (let j = j0; j <= j1; j++) {
        const va = bv[j], ve = bv[j + 1], vm = (va + ve) / 2;
        const c = ev(um, vm);
        const dU = Math.max(isoSag(ua, va, ue, va), isoSag(ua, ve, ue, ve), sag(ev(ua, vm), ev(ue, vm), c));
        const dV = Math.max(isoSag(ua, va, ua, ve), isoSag(ue, va, ue, ve), sag(ev(um, va), ev(um, ve), c));
        // The mesh splits the cell along the diagonal (ua, ve) -> (ue, va).
        const A = ev(ua, va), B = ev(ue, va), D = ev(ua, ve), E = ev(ue, ve);
        const d1x = E[0] - A[0], d1y = E[1] - A[1], d1z = E[2] - A[2];
        const d2x = D[0] - B[0], d2y = D[1] - B[1], d2z = D[2] - B[2];
        const nx = d1y * d2z - d1z * d2y, ny = d1z * d2x - d1x * d2z, nz = d1x * d2y - d1y * d2x;
        const nl = Math.hypot(nx, ny, nz);
        const ox = c[0] - (D[0] + B[0]) / 2, oy = c[1] - (D[1] + B[1]) / 2, oz = c[2] - (D[2] + B[2]) / 2;
        const dT = nl > 0 ? Math.abs((ox * nx + oy * ny + oz * nz) / nl) : Math.hypot(ox, oy, oz);
        if (bad) return null;
        if (dU > flat || dV > flat || dT > flat) sawCurve = true;
        let qU = dU / tolU0, qV = dV / tolV0;
        if (dT > tolT && qU <= 1 && qV <= 1) { qU = Math.max(qU, dT / tolT); qV = Math.max(qV, dT / tolT); }
        if (qU > rU[i]) rU[i] = qU;
        if (qV > rV[j]) rV[j] = qV;
      }
    }
    if (!sawCurve) return null;
    const grow = (B, K, r, n) => {
      let grew = false;
      spansOf(B, K).forEach(([a, b], s) => {
        let want = 0, over = false;
        for (let i = a; i <= b; i++) { want += pieces(r[i]); if (r[i] > 1) over = true; }
        if (over) { n[s] = Math.max(n[s] + 1, Math.ceil(want - 1e-9)); grew = true; }
      });
      return grew;
    };
    const gu = grow(bu, ub0, rU, nU), gv = grow(bv, vb0, rV, nV);
    if (!gu && !gv) { done = true; break; }
    if (nU.reduce((x, y) => x + y, 0) > ceilU || nV.reduce((x, y) => x + y, 0) > ceilV) return null;
    bu = place(bu, ub0, Array.from(rU, pieces), nU);
    bv = place(bv, vb0, Array.from(rV, pieces), nV);
  }
  if (!done) return null;
  /* A face that needs more intervals than declared keeps the distribution its
     measurement found and is placed again at the declared count, each span's
     share in proportion to what it needed: the sag stays equidistributed, where
     an even grid at that count would put it all where the curvature is. */
  const fit = (B, K, r, n, cap) => {
    const total = n.reduce((x, y) => x + y, 0);
    if (total <= cap) return B;
    const m = n.map((c) => Math.max(1, Math.floor(c * cap / total)));
    let left = cap - m.reduce((x, y) => x + y, 0);
    const order = n.map((c, s) => [c * cap / total - m[s], s]).sort((x, y) => y[0] - x[0]);
    for (let k = 0; left > 0 && k < order.length; k++, left--) m[order[k][1]]++;
    for (let s = m.indexOf(Math.max(...m)); left < 0 && m[s] > 1; s = m.indexOf(Math.max(...m)), left++) m[s]--;
    return place(B, K, Array.from(r, pieces), m);
  };
  const relaxed = nU.reduce((x, y) => x + y, 0) > capU || nV.reduce((x, y) => x + y, 0) > capV;
  ub = fit(bu, ub0, rU, nU, capU); vb = fit(bv, vb0, rV, nV, capV);
  /* The aspect guard, as in tessellationGridResolution: an interval far longer
     than the other direction's mean interval across the region is split, up
     to the declared count. A ruled cell that long is exact, but its slivers
     are what a tracer finds. */
  if (maxAspect > 0) {
    const [i0, i1] = range(ub, ru0, ru1), [j0, j1] = range(vb, rv0, rv1);
    const lu = [], lv = [];
    for (let i = i0; i <= i1; i++) { let L = 0; for (let j = j0; j <= j1 + 1; j++) L = Math.max(L, dist(ev(ub[i], vb[j]), ev(ub[i + 1], vb[j]))); lu.push(L); }
    for (let j = j0; j <= j1; j++) { let L = 0; for (let i = i0; i <= i1 + 1; i++) L = Math.max(L, dist(ev(ub[i], vb[j]), ev(ub[i], vb[j + 1]))); lv.push(L); }
    const meanU = lu.reduce((x, y) => x + y, 0) / lu.length, meanV = lv.reduce((x, y) => x + y, 0) / lv.length;
    const guard = (B, k0, lens, other, cap) => {
      if (!(other > 0)) return B;
      let room = cap - (B.length - 1);
      return split(B, (k) => {
        const L = k >= k0 && k < k0 + lens.length ? lens[k - k0] : 0;
        const c = Math.min(1 + Math.max(0, room), Math.ceil(L / (maxAspect * other) - 1e-9));
        if (c > 1) { room -= c - 1; return c; }
        return 1;
      }).out;
    };
    const ug = guard(ub, i0, lu, meanV, capU), vg = guard(vb, j0, lv, meanU, capV);
    ub = ug; vb = vg;
  }
  if (bad) return null;
  return { uBreaks: ub, vBreaks: vb, engaged: true, note: 'breaks placed by measured sag', tolU: tolU0, tolV: tolV0, lenU, lenV, relaxed };
}
