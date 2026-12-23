// Watertight adaptive tessellation of trimmed B-rep bodies (exchange-record
// bodies, kernel/exchange.mjs).
//
// Edges first, then faces, as OpenCascade's BRepMesh does: every edge is
// discretized once, and both faces that share it triangulate against those
// same points, so a closed body's mesh is closed by construction, by index,
// with no weld tolerance.
//
//   1. Vertices. A B-rep vertex is where consecutive trims of a loop meet, so
//      vertex identity is read from the loops (or from explicit indices), never
//      from distances. Each vertex is one position.
//   2. Edges. Each edge is sampled once by adaptive bisection until, between
//      consecutive samples, the curve stays within the chord tolerance of the
//      chord (probed at 1/4, 1/2, 3/4), and on every face using it the normal
//      at the midpoint stays within the angle tolerance of the interpolated
//      normal and the two ends' normals within twice it of each other. The
//      tolerances are the strictest of the faces using the edge. Each sample
//      is mapped into each face's (u,v) through that face's pcurve (refined
//      onto the 3-D point by Gauss-Newton), or, where the file has no pcurve,
//      by projecting it onto the surface. Where the (u,v) crosses a crease
//      line of the face, the crossing is a sample too.
//   3. Faces. Each face is triangulated in (u,v), scaled per face by its mean
//      |Su| and |Sv| so a fillet band is not meshed as needles, and by how
//      much less it bends one way than the other so a ruled face is not cut
//      across its rulings (bendMetric), as a constrained Delaunay triangulation of the shared edge points
//      (kernel/cdt2d.mjs). Crease lines (interior knots where the surface is
//      only C0 and its normal turns) are added as constrained chains between
//      their boundary crossings. Then any triangle whose edge midpoints or
//      centroid deviate from the surface by more than the chord tolerance,
//      whose interpolated normal there deviates from the exact one by more
//      than the angle tolerance, or whose corner normals differ by more than
//      twice it, gets a point: at its metric circumcenter, or at the failing
//      interior edge's midpoint or its centroid. Boundary and crease edges
//      are never split.
//   Seams appear twice in (u,v) and once in 3-D: both copies carry the same
//   position. Poles are (u,v) segments at one position; the triangles that
//   collapse onto a pole are dropped and the rest fan around it. A vertex on
//   a crease (or on a creased seam) is emitted once per side, with that
//   side's normal.
//
// Output, for one body:
//   positions        Float64Array, xyz per position (shared across faces)
//   vertexPosition   Uint32Array, the position of each vertex
//   normals          Float64Array, the exact outward normal per vertex
//   uvs              Float64Array, the face (u,v) per vertex
//   vertexFace       Uint32Array, the face of each vertex
//   triangles        Uint32Array, counterclockwise seen from outside, as
//                    vertex indices
//   triangleFace     Uint32Array
//   report           counts, the worst measured chord and angle, naked
//                    edges, refused faces
// Vertices are per face, so a sharp edge keeps two normals; positions are
// shared, so it keeps one point. Watertightness is a property of
// vertexPosition, and `brepMeshTopology` measures it.
//
// Determinism: only +, -, *, /, sqrt and comparisons reach an output or a
// decision (kernel/detmath.mjs), so V8 and JavaScriptCore give byte-equal
// meshes. Faces are independent once their edges are cut, so the processing
// order (`opts.order`) does not change a byte of the result.
//
// Each surface's homogeneous control net is built once per call, not once
// per evaluation.

import { findSpan, dersBasisFunsInto } from './basis.mjs';
import { validateExchangeBody } from './exchange.mjs';
import { detCosDeg, detAngleBetween, detDegrees } from './detmath.mjs';
import { CDT2D, orient2dSign } from './cdt2d.mjs';
import { solveTolerance } from './exactbounds.mjs';

// Prepared geometry

function prepSurface(srf) {
  const p = srf.degU, q = srf.degV, net = srf.ctrlNet;
  const nu = net.length, nv = net[0].length;
  const P = new Float64Array(nu * nv * 4);
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const c = net[i][j], w = c[3], o = (i * nv + j) * 4;
    P[o] = c[0] * w; P[o + 1] = c[1] * w; P[o + 2] = c[2] * w; P[o + 3] = w;
    if (c[0] < x0) x0 = c[0]; if (c[0] > x1) x1 = c[0];
    if (c[1] < y0) y0 = c[1]; if (c[1] > y1) y1 = c[1];
    if (c[2] < z0) z0 = c[2]; if (c[2] > z1) z1 = c[2];
  }
  const U = Float64Array.from(srf.knotsU), V = Float64Array.from(srf.knotsV);
  const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
  const diag = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const near = (a, b) => {
    const ex = a[0] - b[0], ey = a[1] - b[1], ez = a[2] - b[2];
    return Math.sqrt(ex * ex + ey * ey + ez * ez) <= diag * 1e-9;
  };
  let closedU = true, closedV = true;
  for (let j = 0; j < nv && closedU; j++) if (!near(net[0][j], net[nu - 1][j])) closedU = false;
  for (let i = 0; i < nu && closedV; i++) if (!near(net[i][0], net[i][nv - 1])) closedV = false;
  const S = {
    p, q, nu, nv, P, U, V,
    u0: U[p], u1: U[nu], v0: V[q], v1: V[nv],
    closedU, closedV, diag,
    du: [new Float64Array(p + 1), new Float64Array(p + 1)],
    dv: [new Float64Array(q + 1), new Float64Array(q + 1)],
    creaseU: [], creaseV: [],
  };
  S.creaseU = creaseKnots(S, 0);
  S.creaseV = creaseKnots(S, 1);
  return S;
}

// Interior knots where the surface is only C0 and its normal turns: crease
// lines inside one face (an extruded polyline has one per corner). A knot of
// multiplicity >= degree is a candidate; it is a crease where the one-sided
// normals across it differ by more than half a degree at any of 9 stations.
const CREASE_COS = 0.9999619230641713;          // cos(0.5 degrees)
function creaseKnots(S, dir) {
  const K = dir ? S.V : S.U, deg = dir ? S.q : S.p, n = dir ? S.nv : S.nu;
  const lo = K[deg], hi = K[n], oLo = dir ? S.u0 : S.v0, oHi = dir ? S.u1 : S.v1;
  const out = [];
  const na = [0, 0, 0], nb = [0, 0, 0];
  for (let i = deg + 1; i < n;) {
    const k = K[i];
    let m = 1;
    while (i + m < n && K[i + m] === k) m++;
    i += m;
    if (!(k > lo && k < hi) || m < deg) continue;
    const d = (hi - lo) * 1e-9;
    let creased = false;
    for (let j = 1; j <= 9 && !creased; j++) {
      const o = oLo + (oHi - oLo) * (j / 10);
      if (dir) { surfaceNormal(S, o, k - d, na); surfaceNormal(S, o, k + d, nb); }
      else { surfaceNormal(S, k - d, o, na); surfaceNormal(S, k + d, o, nb); }
      if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < CREASE_COS) creased = true;
    }
    if (creased) out.push(k);
  }
  return out;
}

// The crease value of direction `dir` that t sits on (within a hundred-
// billionth of the domain, shifted by whole periods in a closed direction),
// or null.
function onCrease(S, dir, t) {
  const list = dir ? S.creaseV : S.creaseU;
  if (!list.length) return null;
  const lo = dir ? S.v0 : S.u0, hi = dir ? S.v1 : S.u1, per = hi - lo;
  const closed = dir ? S.closedV : S.closedU;
  for (const c of list) {
    const cc = closed ? c + per * Math.round((t - c) / per) : c;
    if (Math.abs(t - cc) <= per * 1e-11) return cc;
  }
  return null;
}

// A closed direction wraps only outside its domain, so u1 itself (the far
// side of a seam) stays u1 rather than turning into u0: on a surface that is
// closed but creased at its seam the two sides have different normals.
function wrapOrClamp(t, t0, t1, closed) {
  if (closed) {
    const span = t1 - t0, eps = span * 1e-12;
    if (t < t0 - eps || t > t1 + eps) t = t - span * Math.floor((t - t0) / span);
    if (t > t1) t = t1;
    if (t < t0) t = t0;
    return t;
  }
  return t < t0 ? t0 : t > t1 ? t1 : t;
}

// A projection that lands on a seam is on both sides at once; it is put on
// the side its seed came from, so a chain of projections stays on one side.
function snapToSeedSide(S, r, su, sv) {
  if (S.closedU) {
    const P = S.u1 - S.u0, w = (r[0] - S.u0) / P, k = Math.round(w);
    if (Math.abs(w - k) < 1e-9) r[0] = S.u0 + P * Math.round((su - S.u0) / P);
  }
  if (S.closedV) {
    const P = S.v1 - S.v0, w = (r[1] - S.v0) / P, k = Math.round(w);
    if (Math.abs(w - k) < 1e-9) r[1] = S.v0 + P * Math.round((sv - S.v0) / P);
  }
}

// Whether (u, v) lies on a seam of a closed direction; returns the (u, v) of
// the seam's other side, or null.
function otherSeamSide(S, u, v) {
  let ou = u, ov = v, on = false;
  if (S.closedU) {
    const P = S.u1 - S.u0, w = (u - S.u0) / P;
    if (Math.abs(w - Math.round(w)) < 1e-9) { ou = wrapOrClamp(u, S.u0, S.u1, true) - S.u0 < P * 0.5 ? S.u1 : S.u0; on = true; }
  }
  if (S.closedV) {
    const P = S.v1 - S.v0, w = (v - S.v0) / P;
    if (Math.abs(w - Math.round(w)) < 1e-9) { ov = wrapOrClamp(v, S.v0, S.v1, true) - S.v0 < P * 0.5 ? S.v1 : S.v0; on = true; }
  }
  return on ? [ou, ov] : null;
}

// o[0..2] point, o[3..5] Su, o[6..8] Sv.
function evalSurface(S, u, v, o) {
  u = wrapOrClamp(u, S.u0, S.u1, S.closedU);
  v = wrapOrClamp(v, S.v0, S.v1, S.closedV);
  const p = S.p, q = S.q, nv = S.nv, P = S.P;
  const us = findSpan(S.nu - 1, p, u, S.U);
  dersBasisFunsInto(us, u, p, 1, S.U, S.du);
  const vs = findSpan(nv - 1, q, v, S.V);
  dersBasisFunsInto(vs, v, q, 1, S.V, S.dv);
  const Nu0 = S.du[0], Nu1 = S.du[1], Nv0 = S.dv[0], Nv1 = S.dv[1];
  let x = 0, y = 0, z = 0, w = 0, xu = 0, yu = 0, zu = 0, wu = 0, xv = 0, yv = 0, zv = 0, wv = 0;
  for (let k = 0; k <= p; k++) {
    const row = (us - p + k) * nv;
    const a0 = Nu0[k], a1 = Nu1[k];
    for (let l = 0; l <= q; l++) {
      const o4 = (row + vs - q + l) * 4;
      const b0 = Nv0[l], b1 = Nv1[l];
      const px = P[o4], py = P[o4 + 1], pz = P[o4 + 2], pw = P[o4 + 3];
      const c00 = a0 * b0, c10 = a1 * b0, c01 = a0 * b1;
      x += c00 * px; y += c00 * py; z += c00 * pz; w += c00 * pw;
      xu += c10 * px; yu += c10 * py; zu += c10 * pz; wu += c10 * pw;
      xv += c01 * px; yv += c01 * py; zv += c01 * pz; wv += c01 * pw;
    }
  }
  const X = x / w, Y = y / w, Z = z / w;
  o[0] = X; o[1] = Y; o[2] = Z;
  o[3] = (xu - wu * X) / w; o[4] = (yu - wu * Y) / w; o[5] = (zu - wu * Z) / w;
  o[6] = (xv - wv * X) / w; o[7] = (yv - wv * Y) / w; o[8] = (zv - wv * Z) / w;
}

// Unit Su x Sv into n. Where it vanishes (a pole, a collapsed corner) the
// normal is the limit taken a hundred-thousandth of the domain inward along
// the live direction, so each (u,v) on a pole line gets the normal of its own
// meridian, which is what a cone's apex needs.
const evScratch = new Float64Array(9);
function surfaceNormal(S, u, v, n, o = evScratch) {
  evalSurface(S, u, v, o);
  if (crossInto(o, n)) return;
  const lsu = o[3] * o[3] + o[4] * o[4] + o[5] * o[5];
  const lsv = o[6] * o[6] + o[7] * o[7] + o[8] * o[8];
  const hu = (S.u1 - S.u0) * 1e-5, hv = (S.v1 - S.v0) * 1e-5;
  let uu = u, vv = v;
  if (lsu <= lsv) vv = v - S.v0 < S.v1 - v ? v + hv : v - hv;
  else uu = u - S.u0 < S.u1 - u ? u + hu : u - hu;
  const keep0 = o[0], keep1 = o[1], keep2 = o[2];
  evalSurface(S, uu, vv, o);
  if (!crossInto(o, n)) {
    uu = u - S.u0 < S.u1 - u ? u + hu : u - hu;
    vv = v - S.v0 < S.v1 - v ? v + hv : v - hv;
    evalSurface(S, uu, vv, o);
    if (!crossInto(o, n)) { n[0] = 0; n[1] = 0; n[2] = 0; }
  }
  o[0] = keep0; o[1] = keep1; o[2] = keep2;
}

function crossInto(o, n) {
  const ax = o[3], ay = o[4], az = o[5], bx = o[6], by = o[7], bz = o[8];
  const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
  // Degenerate when |Su x Sv| is negligible against the larger partial
  // squared: at a pole the collapsed partial is rounding noise, and noise
  // crossed with the live partial is not a normal.
  const l2 = cx * cx + cy * cy + cz * cz;
  const m = (ax * ax + ay * ay + az * az) + (bx * bx + by * by + bz * bz);
  if (!(l2 > m * m * 1e-20)) return false;
  const l = Math.sqrt(l2);
  n[0] = cx / l; n[1] = cy / l; n[2] = cz / l;
  return true;
}

function prepCurve(crv) {
  const p = crv.degree, n = crv.ctrlPts.length;
  const P = new Float64Array(n * 4);
  for (let i = 0; i < n; i++) {
    const c = crv.ctrlPts[i], w = c[3];
    P[4 * i] = c[0] * w; P[4 * i + 1] = c[1] * w; P[4 * i + 2] = c[2] * w; P[4 * i + 3] = w;
  }
  const U = Float64Array.from(crv.knots);
  return { p, n, P, U, t0: U[p], t1: U[n], d: [new Float64Array(p + 1), new Float64Array(p + 1)] };
}

// o[0..2] point, o[3..5] derivative.
function evalCurve(C, t, o) {
  if (t < C.t0) t = C.t0; else if (t > C.t1) t = C.t1;
  const p = C.p, P = C.P;
  const s = findSpan(C.n - 1, p, t, C.U);
  dersBasisFunsInto(s, t, p, 1, C.U, C.d);
  const N0 = C.d[0], N1 = C.d[1];
  let x = 0, y = 0, z = 0, w = 0, xd = 0, yd = 0, zd = 0, wd = 0;
  for (let k = 0; k <= p; k++) {
    const o4 = (s - p + k) * 4, a = N0[k], b = N1[k];
    x += a * P[o4]; y += a * P[o4 + 1]; z += a * P[o4 + 2]; w += a * P[o4 + 3];
    xd += b * P[o4]; yd += b * P[o4 + 1]; zd += b * P[o4 + 2]; wd += b * P[o4 + 3];
  }
  const X = x / w, Y = y / w, Z = z / w;
  o[0] = X; o[1] = Y; o[2] = Z;
  o[3] = (xd - wd * X) / w; o[4] = (yd - wd * Y) / w; o[5] = (zd - wd * Z) / w;
}

function interiorKnots(C, t0, t1) {
  const out = [];
  for (let i = C.p + 1; i < C.n; i++) {
    const k = C.U[i];
    if (k > t0 && k < t1 && (!out.length || k > out[out.length - 1])) out.push(k);
  }
  return out;
}

// Projection onto a surface

// Gauss-Newton on |S(u,v) - P|^2 from (u, v), with step halving. A closed
// direction is left unwrapped, so a chain of projections stays continuous
// across the seam; an open one is clamped. Returns [u, v, distance^2].
const projScratch = new Float64Array(9);
function projectOnSurface(S, P, u, v) {
  const o = projScratch;
  evalSurface(S, u, v, o);
  let d2 = sq(o[0] - P[0], o[1] - P[1], o[2] - P[2]);
  const spanU = S.u1 - S.u0, spanV = S.v1 - S.v0;
  for (let it = 0; it < 40; it++) {
    const rx = o[0] - P[0], ry = o[1] - P[1], rz = o[2] - P[2];
    const a = o[3] * o[3] + o[4] * o[4] + o[5] * o[5];
    const b = o[3] * o[6] + o[4] * o[7] + o[5] * o[8];
    const c = o[6] * o[6] + o[7] * o[7] + o[8] * o[8];
    const g1 = o[3] * rx + o[4] * ry + o[5] * rz;
    const g2 = o[6] * rx + o[7] * ry + o[8] * rz;
    const det = a * c - b * b;
    let du, dv;
    if (det > a * c * 1e-12 && det > 0) { du = (-c * g1 + b * g2) / det; dv = (b * g1 - a * g2) / det; }
    else if (a >= c && a > 0) { du = -g1 / a; dv = 0; }
    else if (c > 0) { du = 0; dv = -g2 / c; }
    else break;
    // A trust region of a quarter of the domain: near a singular Jacobian
    // the Gauss-Newton step is huge, and a closed direction would accept it
    // wherever the wrapped point happens to be closer.
    const lim = 0.25;
    if (du > spanU * lim) du = spanU * lim; else if (du < -spanU * lim) du = -spanU * lim;
    if (dv > spanV * lim) dv = spanV * lim; else if (dv < -spanV * lim) dv = -spanV * lim;
    let step = 1, moved = false;
    for (let h = 0; h < 8; h++) {
      let nu = u + du * step, nv = v + dv * step;
      if (!S.closedU) nu = nu < S.u0 ? S.u0 : nu > S.u1 ? S.u1 : nu;
      if (!S.closedV) nv = nv < S.v0 ? S.v0 : nv > S.v1 ? S.v1 : nv;
      evalSurface(S, nu, nv, o);
      const nd2 = sq(o[0] - P[0], o[1] - P[1], o[2] - P[2]);
      if (nd2 < d2) { u = nu; v = nv; d2 = nd2; moved = true; break; }
      step *= 0.5;
    }
    if (!moved) { evalSurface(S, u, v, o); break; }
    const au = du < 0 ? -du : du, av = dv < 0 ? -dv : dv;
    if (au * step <= spanU * 1e-15 && av * step <= spanV * 1e-15) break;
  }
  return [u, v, d2];
}

function sq(x, y, z) { return x * x + y * y + z * z; }

// How far P stands off the chord from A to B: the distance to the segment, so a
// curve whose parameter runs unevenly along a straight stretch is on its chord.
function offChord(P, A, B) {
  const ex = B[0] - A[0], ey = B[1] - A[1], ez = B[2] - A[2], px = P[0] - A[0], py = P[1] - A[1], pz = P[2] - A[2];
  const ee = ex * ex + ey * ey + ez * ez, t = ee > 0 ? Math.max(0, Math.min(1, (px * ex + py * ey + pz * ez) / ee)) : 0;
  return Math.sqrt(sq(px - ex * t, py - ey * t, pz - ez * t));
}

// A seed for projection: the nearest node of a 17 x 17 grid.
function gridSeed(S, P) {
  const o = projScratch;
  let best = Infinity, bu = S.u0, bv = S.v0;
  for (let i = 0; i <= 16; i++) {
    const u = S.u0 + (S.u1 - S.u0) * (i / 16);
    for (let j = 0; j <= 16; j++) {
      const v = S.v0 + (S.v1 - S.v0) * (j / 16);
      evalSurface(S, u, v, o);
      const d2 = sq(o[0] - P[0], o[1] - P[1], o[2] - P[2]);
      if (d2 < best) { best = d2; bu = u; bv = v; }
    }
  }
  return [bu, bv];
}

// Whether (u, v) sits where one partial vanishes: 'u' when moving in u does
// not move the point (a pole line along u), 'v' likewise, or null.
function collapsedDirection(S, u, v) {
  const o = projScratch;
  evalSurface(S, u, v, o);
  const lsu = o[3] * o[3] + o[4] * o[4] + o[5] * o[5];
  const lsv = o[6] * o[6] + o[7] * o[7] + o[8] * o[8];
  if (lsu <= lsv * 1e-16) return 'u';
  if (lsv <= lsu * 1e-16) return 'v';
  return null;
}

// Body preparation: topology, vertices, tolerances

function unionFind(n) {
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const union = (a, b) => { a = find(a); b = find(b); if (a === b) return; if (a < b) parent[b] = a; else parent[a] = b; };
  return { find, union };
}

function prepareBody(body, opts) {
  const nF = body.faces.length, nE = body.edges.length;
  const surfaces = body.surfaces.map(prepSurface);
  const sol = solveTolerance(body);
  const chord = opts.chord ?? sol.chord;
  const angle = opts.angle ?? sol.angle;
  if (!(chord > 0)) throw new Error(`tessellateBrep: chord tolerance must be positive, got ${chord}`);
  if (!(angle > 0 && angle < 90)) throw new Error(`tessellateBrep: angle tolerance must be in (0, 90) degrees, got ${angle}`);
  const faceChord = new Float64Array(nF), faceCos = new Float64Array(nF), faceAngle = new Float64Array(nF), faceCos2 = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    const c = opts.faceChord ? opts.faceChord[f] : chord;
    const a = opts.faceAngle ? opts.faceAngle[f] : angle;
    if (!(c > 0)) throw new Error(`tessellateBrep: faceChord[${f}] must be positive, got ${c}`);
    if (!(a > 0 && a < 90)) throw new Error(`tessellateBrep: faceAngle[${f}] must be in (0, 90) degrees, got ${a}`);
    faceChord[f] = c; faceAngle[f] = a; faceCos[f] = detCosDeg(a); faceCos2[f] = detCosDeg(a < 45 ? 2 * a : 90);
  }

  // Trim uses per edge, and the union-find nodes: two per edge end, one per
  // singular trim, one per explicit vertex.
  const uses = Array.from({ length: nE }, () => []);
  const singularNode = [];
  let nNodes = 2 * nE;
  body.faces.forEach((f, fi) => f.loops.forEach((l, li) => l.trims.forEach((t, ti) => {
    if (t.singular) { singularNode.push({ fi, li, ti, node: nNodes++ }); return; }
    uses[t.edgeIndex].push({ face: fi, loop: li, trim: ti, reversed: !!t.reversed, curve: t.curve || null, domain: t.domain || null, sameParameter: !!(t.curve && t.sameParameter) });
  })));
  const vBase = nNodes;
  const nVerts = body.vertices ? body.vertices.length : 0;
  nNodes += nVerts;
  const uf = unionFind(nNodes);
  const sKey = new Map(singularNode.map((s) => [`${s.fi}/${s.li}/${s.ti}`, s.node]));
  const startNode = (t, fi, li, ti) => t.singular ? sKey.get(`${fi}/${li}/${ti}`) : 2 * t.edgeIndex + (t.reversed ? 1 : 0);
  const endNode = (t, fi, li, ti) => t.singular ? sKey.get(`${fi}/${li}/${ti}`) : 2 * t.edgeIndex + (t.reversed ? 0 : 1);
  body.faces.forEach((f, fi) => f.loops.forEach((l, li) => {
    const k = l.trims.length;
    for (let i = 0; i < k; i++) {
      const a = l.trims[i], b = l.trims[(i + 1) % k];
      uf.union(endNode(a, fi, li, i), startNode(b, fi, li, (i + 1) % k));
    }
    l.trims.forEach((t, ti) => { if (t.singular && Number.isInteger(t.vertex)) uf.union(sKey.get(`${fi}/${li}/${ti}`), vBase + t.vertex); });
  }));
  body.edges.forEach((e, ei) => { if (e.vertices) { uf.union(2 * ei, vBase + e.vertices[0]); uf.union(2 * ei + 1, vBase + e.vertices[1]); } });

  const curves = body.edges.map((e) => (e.curve ? prepCurve(e.curve) : null));
  const edgeEnd = (ei, end) => {
    const e = body.edges[ei];
    const pt = end ? e.end : e.start;
    if (pt) return [pt[0], pt[1], pt[2]];
    const C = curves[ei];
    if (C) { const o = new Float64Array(6); const dom = e.domain || [C.t0, C.t1]; evalCurve(C, end ? dom[1] : dom[0], o); return [o[0], o[1], o[2]]; }
    return null;
  };
  const singularPoint = new Map();
  for (const s of singularNode) singularPoint.set(s.node, body.faces[s.fi].loops[s.li].trims[s.ti].point || null);

  // One position per vertex, numbered by its smallest node.
  const positions = [];
  const nodePos = new Int32Array(nNodes).fill(-1);
  const rootPos = new Map();
  const rootVertex = new Map();
  for (let v = 0; v < nVerts; v++) { const r = uf.find(vBase + v); if (!rootVertex.has(r)) rootVertex.set(r, v); }
  for (let node = 0; node < nNodes; node++) {
    const r = uf.find(node);
    if (r !== node) continue;
    let pt = null;
    if (rootVertex.has(r)) pt = body.vertices[rootVertex.get(r)];
    else if (r < 2 * nE) pt = edgeEnd(r >> 1, r & 1);
    else if (singularPoint.has(r)) pt = singularPoint.get(r);
    if (!pt) {
      // A vertex reached only through an edge end with no point and no curve:
      // take any member that has one.
      for (let m = 0; m < 2 * nE && !pt; m++) if (uf.find(m) === r) pt = edgeEnd(m >> 1, m & 1);
    }
    if (!pt) continue;
    rootPos.set(r, positions.length / 3);
    positions.push(pt[0], pt[1], pt[2]);
  }
  for (let node = 0; node < nNodes; node++) { const r = uf.find(node); nodePos[node] = rootPos.has(r) ? rootPos.get(r) : -1; }

  return {
    body, nF, nE, surfaces, curves, uses, faceChord, faceCos, faceCos2, faceAngle, chord, angle,
    positions, nodePos, sKey,
    edgeStartPos: (ei) => nodePos[2 * ei], edgeEndPos: (ei) => nodePos[2 * ei + 1],
    singularPos: (fi, li, ti) => nodePos[sKey.get(`${fi}/${li}/${ti}`)],
  };
}

// Edge stage

function trimDomain(use) {
  const C = use.C;
  return use.domain ? use.domain : [C.t0, C.t1];
}

// The edge's own parameter domain, its 3-D point function, and the reference
// trim when it has no 3-D curve.
function edgeGeometry(ctx, ei) {
  const e = ctx.body.edges[ei];
  const C = ctx.curves[ei];
  const uses = ctx.uses[ei];
  for (const u of uses) {
    u.S = ctx.surfaces[ctx.body.faces[u.face].surfaceIndex];
    u.C = u.curve ? prepCurve(u.curve) : null;
  }
  const o6 = new Float64Array(6), o9 = new Float64Array(9);
  if (C) {
    const dom = e.domain || [C.t0, C.t1];
    return { T0: dom[0], T1: dom[1], ref: null, knots: interiorKnots(C, dom[0], dom[1]), point: (t) => { evalCurve(C, t, o6); return [o6[0], o6[1], o6[2]]; } };
  }
  const ref = uses.find((u) => u.C);
  const [s0, s1] = trimDomain(ref);
  const sOf = (t) => (ref.reversed ? s0 + s1 - t : t);
  const kn = interiorKnots(ref.C, s0, s1).map(sOf).sort((a, b) => a - b);
  return {
    T0: s0, T1: s1, ref, knots: kn,
    point: (t) => { evalCurve(ref.C, sOf(t), o6); evalSurface(ref.S, o6[0], o6[1], o9); return [o9[0], o9[1], o9[2]]; },
    refUV: (t) => { evalCurve(ref.C, sOf(t), o6); return [o6[0], o6[1]]; },
  };
}

// Maps edge parameter t (and its 3-D point P) into one use's (u, v).
function makeUseMapper(ctx, geo, use) {
  const S = use.S;
  const T0 = geo.T0, T1 = geo.T1;
  if (use === geo.ref) return { uv: (t) => geo.refUV(t), endUV: (t) => geo.refUV(t) };
  if (use.C) {
    const [s0, s1] = trimDomain(use);
    const sOf = (t) => {
      const f = (t - T0) / (T1 - T0);
      return use.reversed ? s1 - f * (s1 - s0) : s0 + f * (s1 - s0);
    };
    const o6 = new Float64Array(6), o9 = new Float64Array(9);
    const at = (s) => { evalCurve(use.C, s, o6); return [o6[0], o6[1]]; };
    // A pcurve on its edge's parameter is read at that parameter: an edge that sits within a loose tolerance of
    // the surface has no nearest point along the pcurve worth searching for where the surface flattens along it.
    if (use.sameParameter) return { endUV: (t) => at(sOf(t)), uv: (t) => at(sOf(t)) };
    const lo = s0 < s1 ? s0 : s1, hi = s0 < s1 ? s1 : s0;
    // Where the proportional parameter is far from the point (a pcurve with
    // its own parametrization), the descent can stop at a fold of the curve or
    // at its end. A sample left further off than the chord starts again from
    // the nearest of these stations.
    const far2 = ctx.faceChord[use.face] * ctx.faceChord[use.face];
    let stations = null;
    const nearestStation = (P) => {
      if (!stations) {
        const m = 16 * use.C.n;
        stations = new Float64Array(4 * (m + 1));
        for (let i = 0; i <= m; i++) {
          const s = lo + (hi - lo) * (i / m);
          evalCurve(use.C, s, o6); evalSurface(S, o6[0], o6[1], o9);
          stations[4 * i] = s; stations[4 * i + 1] = o9[0]; stations[4 * i + 2] = o9[1]; stations[4 * i + 3] = o9[2];
        }
      }
      let best = Infinity, s = lo;
      for (let i = 0; i < stations.length; i += 4) {
        const d = sq(stations[i + 1] - P[0], stations[i + 2] - P[1], stations[i + 3] - P[2]);
        if (d < best) { best = d; s = stations[i]; }
      }
      return s;
    };
    // Gauss-Newton on |S(C2(s)) - P|^2 along the pcurve from s; [s, distance^2].
    const descend = (s, P) => {
      evalCurve(use.C, s, o6); evalSurface(S, o6[0], o6[1], o9);
      let d2 = sq(o9[0] - P[0], o9[1] - P[1], o9[2] - P[2]);
      for (let it = 0; it < 12 && d2 > 0; it++) {
        const tx = o9[3] * o6[3] + o9[6] * o6[4], ty = o9[4] * o6[3] + o9[7] * o6[4], tz = o9[5] * o6[3] + o9[8] * o6[4];
        const tt = tx * tx + ty * ty + tz * tz;
        if (!(tt > 0)) break;
        const ds = -((o9[0] - P[0]) * tx + (o9[1] - P[1]) * ty + (o9[2] - P[2]) * tz) / tt;
        let step = 1, moved = false;
        for (let h = 0; h < 6; h++) {
          let ns = s + ds * step;
          ns = ns < lo ? lo : ns > hi ? hi : ns;
          evalCurve(use.C, ns, o6); evalSurface(S, o6[0], o6[1], o9);
          const nd2 = sq(o9[0] - P[0], o9[1] - P[1], o9[2] - P[2]);
          if (nd2 < d2) { s = ns; d2 = nd2; moved = true; break; }
          step *= 0.5;
        }
        if (!moved) break;
        if ((ds < 0 ? -ds : ds) * step <= (hi - lo) * 1e-15) break;
      }
      return [s, d2];
    };
    return {
      endUV: (t) => at(sOf(t)),
      uv: (t, P) => {
        let r = descend(sOf(t), P);
        if (r[1] > far2) { const q = descend(nearestStation(P), P); if (q[1] < r[1]) r = q; }
        return at(r[0]);
      },
    };
  }
  // No pcurve: project, seeded from a pilot march along the edge so the
  // (u, v) chain is continuous (unwrapped across a seam) and a pole sample
  // takes its free parameter from its neighbor.
  const far2 = ctx.faceChord[use.face] * ctx.faceChord[use.face];
  const M = 32 + 8 * geo.knots.length;
  const pu = new Float64Array(M + 1), pv = new Float64Array(M + 1);
  const pole = new Uint8Array(M + 1);
  for (let i = 0; i <= M; i++) {
    const t = T0 + (T1 - T0) * (i / M);
    const P = geo.point(t);
    const seed = i === 0 ? gridSeed(S, P) : [pu[i - 1], pv[i - 1]];
    let r = projectOnSurface(S, P, seed[0], seed[1]);
    // At a pole the march stands still when the edge leaves at a right angle to
    // the seed's own meridian: the gradient is zero there and the foot is not.
    if (i && pole[i - 1]) {
      const g = gridSeed(S, P), q = projectOnSurface(S, P, g[0], g[1]);
      if (q[2] < 0.25 * r[2]) r = q;
    }
    // A descent seeded from the previous sample can stop short of the foot: at
    // a crease the derivatives are those of one span and the step toward the
    // edge's own span is never taken, so the march carries on along the wrong
    // span with a residual over the chord. Such a sample starts again from the
    // grid and keeps the nearer foot.
    if (i && !(r[2] <= far2)) {
      const g = gridSeed(S, P), q = projectOnSurface(S, P, g[0], g[1]);
      if (q[2] < r[2]) r = q;
    }
    snapToSeedSide(S, r, seed[0], seed[1]);
    pu[i] = r[0]; pv[i] = r[1];
    const cd = collapsedDirection(S, r[0], r[1]);
    pole[i] = cd === 'u' ? 1 : cd === 'v' ? 2 : 0;
  }
  // A sample on a seam is on both of its sides; the side it was seeded from
  // is the previous sample's, and at the start of the march that is a guess.
  // Each takes the side of its nearest sample off the seam, so an edge that
  // leaves a seam runs on the side it leaves toward, not a period away.
  for (const [closed, arr, lo, per] of [[S.closedU, pu, S.u0, S.u1 - S.u0], [S.closedV, pv, S.v0, S.v1 - S.v0]]) {
    if (!closed) continue;
    const onSeam = (x) => { const w = (x - lo) / per; return Math.abs(w - Math.round(w)) < 1e-9; };
    const ons = [];
    for (let i = 0; i <= M; i++) ons.push(onSeam(arr[i]));
    for (let i = 0; i <= M; i++) {
      if (!ons[i]) continue;
      let j = -1;
      for (let d = 1; d <= M && j < 0; d++) {
        if (i + d <= M && !ons[i + d]) j = i + d;
        else if (i - d >= 0 && !ons[i - d]) j = i - d;
      }
      if (j >= 0) arr[i] += per * Math.round((arr[j] - arr[i]) / per);
    }
  }
  for (let i = 0; i <= M; i++) {
    if (!pole[i]) continue;
    let j = -1;
    for (let d = 1; d <= M && j < 0; d++) {
      if (i + d <= M && !pole[i + d]) j = i + d;
      else if (i - d >= 0 && !pole[i - d]) j = i - d;
    }
    if (j < 0) continue;
    if (pole[i] === 1) pu[i] = pu[j]; else pv[i] = pv[j];
  }
  const seedAt = (t) => {
    let f = (t - T0) / (T1 - T0) * M;
    if (f < 0) f = 0; if (f > M) f = M;
    const i = Math.floor(f) >= M ? M - 1 : Math.floor(f);
    const a = f - i;
    return [pu[i] + (pu[i + 1] - pu[i]) * a, pv[i] + (pv[i + 1] - pv[i]) * a];
  };
  const proj = (t, P) => {
    const s = seedAt(t);
    const r = projectOnSurface(S, P, s[0], s[1]);
    snapToSeedSide(S, r, s[0], s[1]);
    const cd = collapsedDirection(S, r[0], r[1]);
    if (cd === 'u') r[0] = s[0]; else if (cd === 'v') r[1] = s[1];
    return [r[0], r[1]];
  };
  return { uv: proj, endUV: null, projected: true };
}

function cutEdge(ctx, ei) {
  const uses = ctx.uses[ei];
  if (!uses.length) return null;
  const geo = edgeGeometry(ctx, ei);
  const mappers = uses.map((u) => makeUseMapper(ctx, geo, u));
  let chord = Infinity;
  for (const u of uses) if (ctx.faceChord[u.face] < chord) chord = ctx.faceChord[u.face];
  const cosT = uses.map((u) => ctx.faceCos[u.face]);
  const cosT2 = uses.map((u) => ctx.faceCos2[u.face]);
  const startPos = ctx.edgeStartPos(ei), endPos = ctx.edgeEndPos(ei);
  const P0 = ctx.positions.slice(3 * startPos, 3 * startPos + 3);
  const P1 = ctx.positions.slice(3 * endPos, 3 * endPos + 3);
  const nTmp = [0, 0, 0];
  const mk = (t, P, pos, end) => {
    const s = { t, P, pos, uv: new Array(uses.length), n: new Array(uses.length), alt: new Array(uses.length) };
    for (let k = 0; k < uses.length; k++) {
      const m = mappers[k];
      const uv = end !== 0 && m.endUV ? m.endUV(t) : m.uv(t, P);
      s.uv[k] = uv;
      surfaceNormal(uses[k].S, uv[0], uv[1], nTmp);
      s.n[k] = [nTmp[0], nTmp[1], nTmp[2]];
      sideNormals(s, k, m.projected);
    }
    return s;
  };
  // The normal of a sample on a seam (projected, side not known yet) or on a
  // crease is two-sided; `alt` holds the other side, and the angle test uses
  // whichever side the segment lies on.
  function sideNormals(s, k, projected) {
    const S = uses[k].S, uv = s.uv[k];
    const cu = onCrease(S, 0, uv[0]), cv = onCrease(S, 1, uv[1]);
    if (cu !== null || cv !== null) {
      const d0 = (S.u1 - S.u0) * 1e-9, d1 = (S.v1 - S.v0) * 1e-9;
      surfaceNormal(S, cu !== null ? cu + d0 : uv[0], cv !== null ? cv + d1 : uv[1], nTmp);
      s.n[k] = [nTmp[0], nTmp[1], nTmp[2]];
      surfaceNormal(S, cu !== null ? cu - d0 : uv[0], cv !== null ? cv - d1 : uv[1], nTmp);
      s.alt[k] = [nTmp[0], nTmp[1], nTmp[2]];
      return;
    }
    const o = projected ? otherSeamSide(S, uv[0], uv[1]) : null;
    if (o) { surfaceNormal(S, o[0], o[1], nTmp); s.alt[k] = [nTmp[0], nTmp[1], nTmp[2]]; }
    else s.alt[k] = s.n[k];
  }
  const nearer = (smp, k, ref) => {
    const x = smp.n[k], y = smp.alt[k];
    if (x === y) return x;
    return x[0] * ref[0] + x[1] * ref[1] + x[2] * ref[2] >= y[0] * ref[0] + y[1] * ref[1] + y[2] * ref[2] ? x : y;
  };
  const A = mk(geo.T0, P0, startPos, -1);
  const B = mk(geo.T1, P1, endPos, 1);
  const inits = [A];
  let params = geo.knots.slice();
  if (startPos === endPos && params.length < 2) {
    // A closed edge needs interior samples to have a chord at all.
    params = [geo.T0 + (geo.T1 - geo.T0) / 3, geo.T0 + 2 * (geo.T1 - geo.T0) / 3];
  }
  for (const t of params) { const P = geo.point(t); inits.push(mk(t, P, -1, 0)); }
  inits.push(B);
  const out = [A];
  const stack = [];
  for (let i = inits.length - 1; i >= 1; i--) stack.push(inits[i - 1], inits[i]);
  const minDt = (geo.T1 - geo.T0) * 1e-10;
  const cap = ctx.maxEdgeSamples;
  let capped = false;
  while (stack.length) {
    const b = stack.pop(), a = stack.pop();
    // A segment a thousandth of the chord long cannot be helped by splitting.
    const seg = Math.sqrt(sq(b.P[0] - a.P[0], b.P[1] - a.P[1], b.P[2] - a.P[2]));
    if (b.t - a.t <= minDt || out.length >= cap || (seg < chord * 1e-3 && a.pos < 0 && b.pos < 0)) { if (out.length >= cap) capped = true; out.push(b); continue; }
    let split = false;
    const tm = 0.5 * (a.t + b.t);
    const Pm = geo.point(tm);
    // Chord, at the midpoint and the quarter points.
    for (const f of [0.5, 0.25, 0.75]) {
      const P = f === 0.5 ? Pm : geo.point(a.t + (b.t - a.t) * f);
      if (offChord(P, a.P, b.P) > chord) { split = true; break; }
    }
    let m = null;
    if (!split) {
      m = mk(tm, Pm, -1, 0);
      for (let k = 0; k < uses.length && !split; k++) {
        // A seam edge (both ends on the seam) is checked on each side of it;
        // an end that only touches a seam takes the side nearer the midpoint.
        const seamA = a.alt[k] !== a.n[k], seamB = b.alt[k] !== b.n[k];
        const variants = seamA && seamB ? [[a.n[k], b.n[k], m.n[k]], [a.alt[k], b.alt[k], m.alt[k]]]
          : [[nearer(a, k, m.n[k]), nearer(b, k, m.n[k]), m.n[k]]];
        for (const [na, nb, nm] of variants) {
          const ix = na[0] + nb[0], iy = na[1] + nb[1], iz = na[2] + nb[2];
          const il = Math.sqrt(ix * ix + iy * iy + iz * iz);
          if (!(il > 0)) { split = true; break; }
          const c = (ix * nm[0] + iy * nm[1] + iz * nm[2]) / il;
          if (c < cosT[k]) { split = true; break; }
          // The two ends' normals within twice the angle of each other: the
          // midpoint alone misses a turn tighter than the segment.
          if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < cosT2[k]) { split = true; break; }
        }
      }
    }
    if (split) {
      if (!m) m = mk(tm, Pm, -1, 0);
      stack.push(m, b, a, m);
    } else out.push(b);
  }
  // A sample wherever a use's (u, v) crosses one of its face's crease lines,
  // so the face can put a crease edge there without splitting this edge.
  for (let k = 0; k < uses.length; k++) {
    const S = uses[k].S;
    if (!S.creaseU.length && !S.creaseV.length) continue;
    for (let i = 0; i + 1 < out.length;) {
      const a = out[i], b = out[i + 1];
      let hit = null;
      for (let dir = 0; dir < 2 && !hit; dir++) {
        const list = dir ? S.creaseV : S.creaseU;
        const per = dir ? S.v1 - S.v0 : S.u1 - S.u0, closed = dir ? S.closedV : S.closedU;
        for (const c of list) {
          const mid = 0.5 * (a.uv[k][dir] + b.uv[k][dir]);
          const cc = closed ? c + per * Math.round((mid - c) / per) : c;
          // A sample within rounding of the crease is ON it (an edge knot at the
          // crease lands a ulp to one side): a second sample cut beside it would
          // be a different vertex at the same (u, v).
          const near = per * 1e-9, da = a.uv[k][dir] - cc, db = b.uv[k][dir] - cc;
          if (da * db < 0 && Math.abs(da) > near && Math.abs(db) > near) { hit = { dir, c: cc }; break; }
        }
      }
      if (!hit) { i++; continue; }
      let lo = a.t, hi = b.t;
      const sideA = a.uv[k][hit.dir] < hit.c;
      for (let it = 0; it < 60; it++) {
        const tm = 0.5 * (lo + hi);
        const uvm = mappers[k].uv(tm, geo.point(tm));
        if ((uvm[hit.dir] < hit.c) === sideA) lo = tm; else hi = tm;
      }
      const tc = 0.5 * (lo + hi);
      const smp = mk(tc, geo.point(tc), -1, 0);
      smp.uv[k] = hit.dir ? [smp.uv[k][0], hit.c] : [hit.c, smp.uv[k][1]];
      sideNormals(smp, k, mappers[k].projected);
      out.splice(i + 1, 0, smp);
    }
  }
  return { ei, samples: out, uses, mappers, capped };
}

// Face stage

function sampleChainFor(ctx, edgeCut, useIdx, reversed) {
  const pts = edgeCut.samples.map((s) => ({ pos: s.pos, P: s.P, u: s.uv[useIdx][0], v: s.uv[useIdx][1], n: s.n[useIdx] }));
  if (reversed) pts.reverse();
  return pts;
}

// With `refit`, each pcurve sample's (u, v) is replaced by its 3-D point's
// projection onto the surface, seeded from the pcurve: a pcurve within its
// edge's tolerance in 3-D can still double back in (u, v) where the surface
// is narrow (a 0.0002-wide strip, a pole), and its loop then crosses itself.
// With refit 2, an interior sample that still turns back along its chain (an
// edge curve folded by tens of microns) takes the (u, v) midway between its
// neighbors; its 3-D position stays.
function unfoldChain(pts, S) {
  const n = [0, 0, 0];
  for (let pass = 0; pass < 8; pass++) {
    let moved = false;
    for (let i = 1; i + 1 < pts.length; i++) {
      const a = pts[i - 1], p = pts[i], b = pts[i + 1];
      const du0 = p.u - a.u, dv0 = p.v - a.v, du1 = b.u - p.u, dv1 = b.v - p.v;
      if (du0 * du1 + dv0 * dv1 >= 0) continue;
      p.u = 0.5 * (a.u + b.u); p.v = 0.5 * (a.v + b.v);
      surfaceNormal(S, p.u, p.v, n);
      p.n = [n[0], n[1], n[2]];
      moved = true;
    }
    if (!moved) return;
  }
}

function buildLoops(ctx, fi, edgeCuts, refit) {
  const face = ctx.body.faces[fi];
  const S = ctx.surfaces[face.surfaceIndex];
  const cosT = ctx.faceCos[fi];
  const loops = [];
  for (let li = 0; li < face.loops.length; li++) {
    const l = face.loops[li];
    const chains = [];
    let anyPcurve = false, anyProjected = false;
    for (let ti = 0; ti < l.trims.length; ti++) {
      const t = l.trims[ti];
      if (t.singular) { chains.push({ singular: true, pos: ctx.singularPos(fi, li, ti), curve: t.curve || null }); continue; }
      const cut = edgeCuts[t.edgeIndex];
      if (!cut) return { refusal: `edge ${t.edgeIndex} has no samples` };
      const k = cut.uses.findIndex((u) => u.face === fi && u.loop === li && u.trim === ti);
      const projected = !!cut.mappers[k].projected;
      if (projected) anyProjected = true; else anyPcurve = true;
      const pts = sampleChainFor(ctx, cut, k, t.reversed);
      if (refit && !projected) {
        const n = [0, 0, 0];
        for (const p of pts) {
          const r = projectOnSurface(S, p.P, p.u, p.v);
          snapToSeedSide(S, r, p.u, p.v);
          const cd = collapsedDirection(S, r[0], r[1]);
          if (cd !== 'u') p.u = r[0];
          if (cd !== 'v') p.v = r[1];
          surfaceNormal(S, p.u, p.v, n);
          p.n = [n[0], n[1], n[2]];
        }
      }
      if (refit === 2) unfoldChain(pts, S);
      chains.push({ pts, projected });
    }
    placeProjectedChains(S, chains, l.loopType === 'outer');
    const perU = S.u1 - S.u0, perV = S.v1 - S.v0;
    // Singular chains run straight in (u, v) from the previous chain's end to
    // the next chain's start, split until the normals along the pole line
    // are within the angle tolerance of their interpolation.
    for (let i = 0; i < chains.length; i++) {
      const c = chains[i];
      if (!c.singular) continue;
      let pi = (i - 1 + chains.length) % chains.length, ni = (i + 1) % chains.length;
      while (chains[pi].singular && pi !== i) pi = (pi - 1 + chains.length) % chains.length;
      while (chains[ni].singular && ni !== i) ni = (ni + 1) % chains.length;
      if (chains[pi].singular || chains[ni].singular) return { refusal: 'a loop of singular trims only' };
      const a = chains[pi].pts[chains[pi].pts.length - 1], b = chains[ni].pts[0];
      c.pts = poleLine(S, a.u, a.v, b.u, b.v, c.pos, cosT);
    }
    // One point list: each chain without its last point, which is the next
    // chain's first.
    const pts = [];
    for (const c of chains) for (let k = 0; k < c.pts.length - 1; k++) pts.push(c.pts[k]);
    if (anyProjected && !anyPcurve) {
      // A loop built only from projections may sit a period away from the
      // domain; bring it in, and refuse one that spans more than a period.
      if (S.closedU) shiftIntoDomain(pts, 'u', S.u0, S.u1);
      if (S.closedV) shiftIntoDomain(pts, 'v', S.v0, S.v1);
      for (const p of pts) {
        if (p.u < S.u0 - perU * 1e-9 || p.u > S.u1 + perU * 1e-9 || p.v < S.v0 - perV * 1e-9 || p.v > S.v1 + perV * 1e-9) return { refusal: 'a projected trim loop does not fit inside the surface domain (it crosses a seam)' };
      }
    }
    // A projected chain's normals were taken before its side of any seam was
    // known; take them again where the chain now lies.
    if (anyProjected) {
      const n = [0, 0, 0];
      for (const c of chains) if (c.projected) for (const p of c.pts) { surfaceNormal(S, p.u, p.v, n); p.n = [n[0], n[1], n[2]]; }
    }
    // Two points bound something only across a pole.
    if (pts.length < 3 && !(pts.length === 2 && chains.some((c) => c.singular))) return { refusal: `loop ${li} has fewer than three boundary points` };
    loops.push(pts);
  }
  return { loops };
}

// Projected chains know their (u, v) only up to whole periods of a closed
// direction. Consecutive chains meet at a vertex, so each is shifted to
// start where the previous one ended. A singular trim breaks that: along a
// pole line the collapsed parameter is free, so the chains on either side of
// a pole are placed as separate groups, and each group after the first takes
// the shift (one period either way, or none) that gives the loop the sign
// its type requires (outer counterclockwise, inner clockwise), keeps it
// within one period, and encloses the most area. A chain with a pcurve is
// never moved, and a group holding one anchors the rest.
function placeProjectedChains(S, chains, outer) {
  if (!S.closedU && !S.closedV) return;
  const perU = S.u1 - S.u0, perV = S.v1 - S.v0;
  const n = chains.length;
  const firstSing = chains.findIndex((c) => c.singular);
  const groups = [];
  let cur = null;
  for (let s = 0; s < n; s++) {
    const i = firstSing < 0 ? s : (firstSing + 1 + s) % n;
    const c = chains[i];
    if (c.singular) { cur = null; continue; }
    if (!cur) { cur = []; groups.push(cur); }
    cur.push(c);
  }
  for (const g of groups) {
    for (let i = 1; i < g.length; i++) {
      const c = g[i];
      if (!c.projected) continue;
      const a = g[i - 1].pts[g[i - 1].pts.length - 1], b = c.pts[0];
      const ku = S.closedU ? Math.round((a.u - b.u) / perU) : 0;
      const kv = S.closedV ? Math.round((a.v - b.v) / perV) : 0;
      if (ku || kv) for (const p of c.pts) { p.u += ku * perU; p.v += kv * perV; }
    }
    // A group whose first chain was projected but a later one carries a
    // pcurve is moved as a whole to that chain.
    const anchor = g.findIndex((c) => !c.projected);
    if (anchor > 0) {
      // Already continuous with the projected chains before it; nothing to do
      // when they were shifted onto it, and they were not, so shift them.
      const ref = g[anchor].pts[0], prev = g[anchor - 1].pts[g[anchor - 1].pts.length - 1];
      const ku = S.closedU ? Math.round((ref.u - prev.u) / perU) : 0;
      const kv = S.closedV ? Math.round((ref.v - prev.v) / perV) : 0;
      if (ku || kv) for (let i = 0; i < anchor; i++) if (g[i].projected) for (const p of g[i].pts) { p.u += ku * perU; p.v += kv * perV; }
    }
  }
  if (groups.length < 2) return;
  const fixedIdx = Math.max(0, groups.findIndex((g) => g.some((c) => !c.projected)));
  const movable = groups.map((g, i) => i !== fixedIdx && g.every((c) => c.projected));
  const moves = [];
  for (const du of S.closedU ? [0, -1, 1] : [0]) for (const dv of S.closedV ? [0, -1, 1] : [0]) moves.push([du, dv]);
  const idx = groups.map((_, i) => i).filter((i) => movable[i]);
  if (!idx.length || idx.length > 4) return;
  const choice = new Array(groups.length).fill(0);
  let best = null, bestKey = -Infinity;
  let total = 1;
  for (let i = 0; i < idx.length; i++) total *= moves.length;
  for (let combo = 0; combo < total; combo++) {
    let c = combo;
    for (const gi of idx) { choice[gi] = c % moves.length; c = Math.floor(c / moves.length); }
    let area = 0, umin = Infinity, umax = -Infinity, vmin = Infinity, vmax = -Infinity;
    let first = null, last = null;
    for (let gi = 0; gi < groups.length; gi++) {
      const [mu, mv] = moves[choice[gi]];
      const ou = mu * perU, ov = mv * perV;
      for (const ch of groups[gi]) for (const p of ch.pts) {
        const u = p.u + ou, v = p.v + ov;
        if (last) area += last[0] * v - u * last[1];
        else first = [u, v];
        last = [u, v];
        if (u < umin) umin = u; if (u > umax) umax = u;
        if (v < vmin) vmin = v; if (v > vmax) vmax = v;
      }
    }
    area += last[0] * first[1] - first[0] * last[1];
    area *= 0.5;
    if (S.closedU && umax - umin > perU * (1 + 1e-9)) continue;
    if (S.closedV && vmax - vmin > perV * (1 + 1e-9)) continue;
    const signed = outer ? area : -area;
    if (!(signed > 0)) continue;
    if (signed > bestKey) { bestKey = signed; best = choice.slice(); }
  }
  if (!best) return;
  for (let gi = 0; gi < groups.length; gi++) {
    const [mu, mv] = moves[best[gi]];
    if (!mu && !mv) continue;
    for (const ch of groups[gi]) for (const p of ch.pts) { p.u += mu * perU; p.v += mv * perV; }
  }
}

function shiftIntoDomain(pts, key, lo, hi) {
  const per = hi - lo;
  let mn = Infinity;
  for (const p of pts) if (p[key] < mn) mn = p[key];
  const k = Math.floor((mn - lo) / per + 1e-9);
  if (k) for (const p of pts) p[key] -= k * per;
}

function poleLine(S, u0, v0, u1, v1, pos, cosT) {
  const n = [0, 0, 0];
  const node = (u, v) => { surfaceNormal(S, u, v, n); return { pos, u, v, n: [n[0], n[1], n[2]] }; };
  const A = node(u0, v0), B = node(u1, v1);
  const out = [A];
  const stack = [A, B];
  let guard = 0;
  while (stack.length) {
    const b = stack.pop(), a = stack.pop();
    const m = node(0.5 * (a.u + b.u), 0.5 * (a.v + b.v));
    const ix = a.n[0] + b.n[0], iy = a.n[1] + b.n[1], iz = a.n[2] + b.n[2];
    const il = Math.sqrt(ix * ix + iy * iy + iz * iz);
    const c = il > 0 ? (ix * m.n[0] + iy * m.n[1] + iz * m.n[2]) / il : -1;
    if (c < cosT && ++guard < 512) stack.push(m, b, a, m);
    else out.push(b);
  }
  return out;
}

// Stations along the crease line dir = c (u = c when dir is 0) from o0 to
// o1: bisection until the line stays within the chord of its chords (at
// 1/4, 1/2, 3/4) and, on both sides, the midpoint normal within the angle
// of the interpolated one. Returns the parameters along the line, ends
// included.
function creaseChain(S, dir, c, o0, o1, chord, cosT) {
  const o = new Float64Array(9);
  const d = ((dir ? S.v1 - S.v0 : S.u1 - S.u0)) * 1e-9;
  const pt = (t) => { if (dir) evalSurface(S, t, c, o); else evalSurface(S, c, t, o); return [o[0], o[1], o[2]]; };
  const nrm = (t, side) => { const n = [0, 0, 0]; if (dir) surfaceNormal(S, t, c + side * d, n); else surfaceNormal(S, c + side * d, t, n); return n; };
  const node = (t) => ({ t, P: pt(t), nl: nrm(t, -1), nr: nrm(t, 1) });
  const A = node(o0), B = node(o1);
  const out = [o0];
  const stack = [A, B];
  let guard = 0;
  while (stack.length) {
    const b = stack.pop(), a = stack.pop();
    let split = false;
    for (const f of [0.5, 0.25, 0.75]) {
      const P = pt(a.t + (b.t - a.t) * f);
      if (offChord(P, a.P, b.P) > chord) { split = true; break; }
    }
    const m = node(0.5 * (a.t + b.t));
    if (!split) {
      for (const [x, y, z] of [[a.nl, b.nl, m.nl], [a.nr, b.nr, m.nr]]) {
        const ix = x[0] + y[0], iy = x[1] + y[1], iz = x[2] + y[2];
        const il = Math.sqrt(ix * ix + iy * iy + iz * iz);
        if (!(il > 0) || (ix * z[0] + iy * z[1] + iz * z[2]) / il < cosT) { split = true; break; }
      }
    }
    if (split && ++guard < 100000 && b.t - a.t > (o1 - o0) * 1e-9) stack.push(m, b, a, m);
    else out.push(b.t);
  }
  return out;
}

const probeO = new Float64Array(9);
const probeN = [0, 0, 0];
const footO = new Float64Array(9), footN = [0, 0, 0], footP = [0, 0, 0];

// A face whose trim loops do not insert as drawn from their pcurves is cut
// again from its boundary's 3-D points, then with folds unfolded; it keeps
// the first refusal if both fail.
function meshFace(ctx, fi, edgeCuts) {
  const r = meshFaceFrom(ctx, fi, edgeCuts, 0);
  if (!ctx.refit || !r.refusal || !(r.refusal === CROSSES || r.refusal === SAME_UV)) return r;
  for (const refit of [1, 2]) {
    const again = meshFaceFrom(ctx, fi, edgeCuts, refit);
    if (!again.refusal) return again;
    if (!(again.refusal === CROSSES || again.refusal === SAME_UV)) break;
  }
  return r;
}
// An edge curve with many knots is sampled at each of them, however close, and
// an intersection of nearly tangent surfaces zigzags there by microns: far
// inside the chord in 3-D, a long way back and forth in (u, v). Every edge of a
// face still refused for its boundary keeps only the samples its chord needs
// (Douglas-Peucker, crease and seam samples kept), and every face on such an
// edge is cut again, so the edge stays one list for all of them. Returns the
// faces to cut again, or null.
function thinRefusedEdges(ctx, faceOut, edgeCuts) {
  const edges = new Set();
  faceOut.forEach((fo, fi) => {
    if (fo.refusal !== CROSSES && fo.refusal !== SAME_UV) return;
    for (const l of ctx.body.faces[fi].loops) for (const t of l.trims) if (!t.singular) edges.add(t.edgeIndex);
  });
  const again = new Set();
  for (const ei of Array.from(edges).sort((a, b) => a - b)) {
    const cut = edgeCuts[ei];
    if (!cut || cut.samples.length < 4) continue;
    let chord = Infinity;
    for (const u of ctx.uses[ei]) if (ctx.faceChord[u.face] < chord) chord = ctx.faceChord[u.face];
    const s = cut.samples, keep = new Uint8Array(s.length);
    keep[0] = keep[s.length - 1] = 1;
    for (let i = 1; i + 1 < s.length; i++) if (s[i].alt.some((a, k) => a !== s[i].n[k])) keep[i] = 1;
    // A closed edge keeps a third point off its one vertex.
    if (s[0].pos === s[s.length - 1].pos) keep[Math.floor(s.length / 3)] = keep[Math.floor(2 * s.length / 3)] = 1;
    const stack = [];
    for (let i = 0, j = 1; j < s.length; j++) if (keep[j]) { stack.push(i, j); i = j; }
    while (stack.length) {
      const j = stack.pop(), i = stack.pop();
      if (j - i < 2) continue;
      const a = s[i].P, b = s[j].P, d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L2 = sq(d[0], d[1], d[2]);
      let worst = -1, at = -1;
      for (let k = i + 1; k < j; k++) {
        const p = s[k].P;
        let f = L2 > 0 ? ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / L2 : 0;
        f = f < 0 ? 0 : f > 1 ? 1 : f;
        const e = sq(a[0] + d[0] * f - p[0], a[1] + d[1] * f - p[1], a[2] + d[2] * f - p[2]);
        if (e > worst) { worst = e; at = k; }
      }
      if (worst > chord * chord) { keep[at] = 1; stack.push(i, at, at, j); }
    }
    const kept = s.filter((_, i) => keep[i]);
    if (kept.length === s.length) continue;
    cut.samples = kept;
    for (const u of ctx.uses[ei]) again.add(u.face);
  }
  return again.size ? again : null;
}
const CROSSES = 'a trim boundary crosses another one in (u, v)';
const SAME_UV = 'two boundary points of different vertices fall on the same (u, v)';

// How much shorter than its length each parametric direction counts, so that
// a triangle is as long each way as the surface lets it be. At each sample the
// bend along u and along v gives the steps a unit of length needs, 1 /
// sqrt(8 chord / bend) for the chord and bend / angle for the turn. One
// proportion p of a triangle's v to its u costs max(nu^2, p^2 nv^2) / p
// triangles per area there, and the p that costs the face least is taken: a
// cone's triangles run the length of its rulings, and a face that bends one way
// here and the other there gets what suits it as a whole.
function bendMetric(S, ua, ub, va, vb, chord, cosT) {
  const K = 12, du = (ub - ua) / K, dv = (vb - va) / K, turn = 4 * Math.sqrt((1 - cosT) / 2);
  const bend = (u0, v0, u1, v1) => {
    surfaceNormal(S, u0, v0, probeN, probeO);
    const x = probeO[0], y = probeO[1], z = probeO[2], nx = probeN[0], ny = probeN[1], nz = probeN[2];
    surfaceNormal(S, u1, v1, probeN, probeO);
    const l = Math.sqrt(sq(probeO[0] - x, probeO[1] - y, probeO[2] - z));
    const k = l > 0 ? Math.sqrt(sq(probeN[0] - nx, probeN[1] - ny, probeN[2] - nz)) / l : 0;
    return { n2: Math.max(k / (8 * chord), (k / turn) * (k / turn)), l };
  };
  const at = [];
  let most = 0;
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) {
    const u = ua + du * (i + 0.5), v = va + dv * (j + 0.5);
    const a = bend(u - du / 4, v, u + du / 4, v), b = bend(u, v - dv / 4, u, v + dv / 4);
    at.push([a.n2, b.n2, a.l * b.l]);
    most = Math.max(most, a.n2, b.n2);
  }
  if (!(most > 0)) return [1, 1];
  let best = 1, least = Infinity, su = 0, sv = 0;
  for (const [nu, nv, area] of at) { su += nu * area; sv += nv * area; }
  // Proportions a factor of sqrt(2) apart. Past 4 a long triangle pays only on
  // a straight face: elsewhere the bend turns from u to v within its length.
  const far = Math.min(su, sv) < 1e-4 * Math.max(su, sv) ? 64 : 4, half = Math.sqrt(2);
  for (let q = 1 / far; q <= far; q *= 2) for (const p of [q, q * half]) {
    if (p > far) continue;
    let cost = 0;
    for (const [nu, nv, area] of at) cost += Math.max(nu, p * p * nv) / p * area;
    if (cost < least) { least = cost; best = p; }
  }
  return best >= 1 ? [1, 1 / best] : [best, 1];
}

function meshFaceFrom(ctx, fi, edgeCuts, refit) {
  const face = ctx.body.faces[fi];
  const S = ctx.surfaces[face.surfaceIndex];
  const chordTol = ctx.faceChord[fi], cosTol = ctx.faceCos[fi], cosTol2 = ctx.faceCos2[fi];
  const built = buildLoops(ctx, fi, edgeCuts, refit);
  if (built.refusal) return { refusal: built.refusal };
  const loops = built.loops;

  // Metric: the face's mean |Su| and |Sv| over its trimmed (u, v) box.
  let ua = Infinity, ub = -Infinity, va = Infinity, vb = -Infinity;
  for (const l of loops) for (const p of l) {
    if (p.u < ua) ua = p.u; if (p.u > ub) ub = p.u;
    if (p.v < va) va = p.v; if (p.v > vb) vb = p.v;
  }
  let su = 0, sv = 0;
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
    evalSurface(S, ua + (ub - ua) * (i + 0.5) / 5, va + (vb - va) * (j + 0.5) / 5, probeO);
    su += Math.sqrt(probeO[3] * probeO[3] + probeO[4] * probeO[4] + probeO[5] * probeO[5]);
    sv += Math.sqrt(probeO[6] * probeO[6] + probeO[7] * probeO[7] + probeO[8] * probeO[8]);
  }
  su /= 25; sv /= 25;
  if (!(su > 0) && !(sv > 0)) return { refusal: 'the surface has no extent over the trimmed region' };
  if (!(su > 0)) su = sv;
  if (!(sv > 0)) sv = su;
  const [stretchU, stretchV] = bendMetric(S, ua, ub, va, vb, chordTol, cosTol);
  su *= stretchU; sv *= stretchV;
  const uc = 0.5 * (ua + ub), vc = 0.5 * (va + vb);
  const toX = (u) => (u - uc) * su, toY = (v) => (v - vc) * sv;

  let nBoundary = 0;
  for (const l of loops) nBoundary += l.length;
  const cdt = new CDT2D(nBoundary + 16);
  cdt.initBox(toX(ua), toY(va), toX(ub), toY(vb));
  // Per CDT vertex: (u, v), position (>= 0 shared, < 0 face-local ~k), normal.
  let attrCap = nBoundary * 4 + 64;
  let AU = new Float64Array(attrCap), AV = new Float64Array(attrCap), AP = new Int32Array(attrCap), AN = new Float64Array(attrCap * 3);
  const growAttr = (n) => {
    if (n <= attrCap) return;
    let c = attrCap * 2; while (c < n) c *= 2;
    const nu = new Float64Array(c); nu.set(AU); AU = nu;
    const nv = new Float64Array(c); nv.set(AV); AV = nv;
    const np = new Int32Array(c); np.set(AP); AP = np;
    const nn = new Float64Array(c * 3); nn.set(AN); AN = nn;
    attrCap = c;
  };
  const setAttr = (id, u, v, pos, n) => { growAttr(id + 1); AU[id] = u; AV[id] = v; AP[id] = pos; AN[3 * id] = n[0]; AN[3 * id + 1] = n[1]; AN[3 * id + 2] = n[2]; };
  const loopIds = [];
  for (const l of loops) {
    const ids = [];
    for (const p of l) {
      const before = cdt.nv;
      const id = cdt.insertPoint(toX(p.u), toY(p.v));
      if (id < before) {
        if (AP[id] !== p.pos) return { refusal: SAME_UV };
      } else setAttr(id, p.u, p.v, p.pos, p.n);
      if (!ids.length || ids[ids.length - 1] !== id) ids.push(id);
    }
    if (ids.length > 1 && ids[0] === ids[ids.length - 1]) ids.pop();
    loopIds.push(ids);
  }
  for (const ids of loopIds) {
    for (let i = 0; i < ids.length; i++) {
      if (!cdt.insertSegment(ids[i], ids[(i + 1) % ids.length])) return { refusal: CROSSES };
    }
  }
  cdt.classify();
  cdt.delaunayAll();

  // Crease lines: each interior C0 knot line of the surface, inside the face,
  // becomes a chain of constrained edges, so no triangle straddles it and
  // each side keeps its own normals. A chain runs between consecutive
  // stations along the line (boundary points on it, which the edge stage put
  // there, and crossings with the other direction's creases) wherever the
  // stretch between them lies inside the face.
  const local = [];                       // face-local positions, xyz
  let AK = new Uint8Array(attrCap);         // bit 0: on a u-crease, bit 1: on a v-crease
  const creaseLines = [];
  for (const c of S.creaseU) if (c > ua && c < ub) creaseLines.push([0, c]);
  for (const c of S.creaseV) if (c > va && c < vb) creaseLines.push([1, c]);
  let creaseEdges = 0;
  if (creaseLines.length) {
    const epsU = (S.u1 - S.u0) * 1e-11, epsV = (S.v1 - S.v0) * 1e-11;
    const n3 = [0, 0, 0];
    const addPoint = (u, v) => {
      const before = cdt.nv;
      const id = cdt.insertPoint(toX(u), toY(v));
      if (id >= before) {
        evalSurface(S, u, v, probeO);
        local.push(probeO[0], probeO[1], probeO[2]);
        surfaceNormal(S, u, v, n3);
        setAttr(id, u, v, ~(local.length / 3 - 1), n3);
      }
      return id;
    };
    for (const [dir, c] of creaseLines) {
      const eps = dir ? epsV : epsU;
      const lo = dir ? ua : va, hi = dir ? ub : vb;
      const stations = [];
      for (let id = 4; id < cdt.nv; id++) {
        if (Math.abs((dir ? AV[id] : AU[id]) - c) <= eps) stations.push(dir ? AU[id] : AV[id]);
      }
      for (const [d2, c2] of creaseLines) if (d2 !== dir && c2 > lo && c2 < hi) stations.push(c2);
      stations.sort((x, y) => x - y);
      for (let i = 0; i + 1 < stations.length; i++) {
        const o0 = stations[i], o1 = stations[i + 1];
        if (!(o1 > o0)) continue;
        const om = 0.5 * (o0 + o1);
        const loc = cdt.locate(toX(dir ? om : c), toY(dir ? c : om));
        if (!loc || !cdt.inside[loc.t] || loc.onVertex) continue;
        if (loc.edge >= 0 && cdt.C[3 * loc.t + loc.edge] === 1) continue;
        const os = creaseChain(S, dir, c, o0, o1, chordTol, cosTol);
        let prev = -1;
        for (const o of os) {
          const id = addPoint(dir ? o : c, dir ? c : o);
          if (prev >= 0 && prev !== id) { if (cdt.insertSegment(prev, id, 2)) creaseEdges++; }
          prev = id;
        }
      }
    }
    growAttr(cdt.nv);
    if (AK.length < attrCap) { const k2 = new Uint8Array(attrCap); k2.set(AK); AK = k2; }
    for (let id = 4; id < cdt.nv; id++) {
      for (const [dir, c] of creaseLines) if (Math.abs((dir ? AV[id] : AU[id]) - c) <= (dir ? epsV : epsU)) AK[id] |= dir ? 2 : 1;
    }
  }
  // The normal of corner `id` as seen from inside a triangle whose centroid
  // is (cu, cv): one-sided across a crease, by a step a millionth of the way
  // toward the centroid.
  const cornerNormal = (id, cu, cv, out) => {
    if (!AK[id]) { out[0] = AN[3 * id]; out[1] = AN[3 * id + 1]; out[2] = AN[3 * id + 2]; return; }
    surfaceNormal(S, AU[id] + (cu - AU[id]) * 1e-6, AV[id] + (cv - AV[id]) * 1e-6, out);
  };
  const na = [0, 0, 0], nb = [0, 0, 0], nc = [0, 0, 0];

  // Refinement.
  let triErr = new Float64Array(cdt.nt + 64), triCos = new Float64Array(cdt.nt + 64);
  const growTri = (n) => {
    if (n <= triErr.length) return;
    let c = triErr.length * 2; while (c < n) c *= 2;
    const a = new Float64Array(c); a.set(triErr); triErr = a;
    const b = new Float64Array(c); b.set(triCos); triCos = b;
  };
  const posOf = (id, out) => {
    const p = AP[id];
    if (p >= 0) { out[0] = ctx.positions[3 * p]; out[1] = ctx.positions[3 * p + 1]; out[2] = ctx.positions[3 * p + 2]; }
    else { const k = 3 * (~p); out[0] = local[k]; out[1] = local[k + 1]; out[2] = local[k + 2]; }
  };
  const pa = [0, 0, 0], pb = [0, 0, 0], pc = [0, 0, 0];
  const queue = [];
  let queued = new Uint8Array(cdt.nt + 64);
  const enqueue = (t) => {
    if (t >= queued.length) { let c = queued.length * 2; while (c <= t) c *= 2; const q = new Uint8Array(c); q.set(queued); queued = q; }
    if (!cdt.inside[t] || queued[t]) return;
    queued[t] = 1; queue.push(t);
  };
  for (let t = 0; t < cdt.nt; t++) enqueue(t);
  const area0 = (toX(ub) - toX(ua)) * (toY(vb) - toY(va));
  const areaFloor = area0 > 0 ? area0 * 1e-14 : 0;
  const maxVerts = ctx.maxFaceVertices;
  const sizeFloor2 = (ctx.thinned && ctx.thinned.has(fi) ? 64 : ctx.closest ? 16 : 0) * chordTol * chordTol;
  let capped = false, floorHits = 0;
  const cand = { kind: 0, edge: -1, u: 0, v: 0, n: [0, 0, 0], p: [0, 0, 0], score: 0 };
  let head = 0;
  while (head < queue.length) {
    const t = queue[head++];
    queued[t] = 0;
    if (!cdt.inside[t]) continue;
    growTri(cdt.nt);
    const k = 3 * t;
    const a = cdt.V[k], b = cdt.V[k + 1], c = cdt.V[k + 2];
    posOf(a, pa); posOf(b, pb); posOf(c, pc);
    const tcu = (AU[a] + AU[b] + AU[c]) / 3, tcv = (AV[a] + AV[b] + AV[c]) / 3;
    const creased = AK[a] || AK[b] || AK[c];
    cornerNormal(a, tcu, tcv, na); cornerNormal(b, tcu, tcv, nb); cornerNormal(c, tcu, tcv, nc);
    let worstErr = 0, worstCos = 1, worstOff = 0;
    cand.score = 0; cand.kind = 0;
    let slides = false;
    if (ctx.closest) {
      const gx = (pb[1] - pa[1]) * (pc[2] - pa[2]) - (pb[2] - pa[2]) * (pc[1] - pa[1]), gy = (pb[2] - pa[2]) * (pc[0] - pa[0]) - (pb[0] - pa[0]) * (pc[2] - pa[2]), gz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
      const gl = Math.sqrt(gx * gx + gy * gy + gz * gz);
      surfaceNormal(S, tcu, tcv, probeN, probeO);
      slides = gl > 0 && gx * probeN[0] + gy * probeN[1] + gz * probeN[2] > 0.5 * gl;
    }
    // Probes: the three edge midpoints, then the centroid.
    for (let e = 0; e < 4; e++) {
      let u, v, lx, ly, lz, ix, iy, iz;
      if (e < 3) {
        const i0 = cdt.V[k + e], i1 = cdt.V[k + (e + 1) % 3];
        const P0 = e === 0 ? pa : e === 1 ? pb : pc, P1 = e === 0 ? pb : e === 1 ? pc : pa;
        u = 0.5 * (AU[i0] + AU[i1]); v = 0.5 * (AV[i0] + AV[i1]);
        lx = 0.5 * (P0[0] + P1[0]); ly = 0.5 * (P0[1] + P1[1]); lz = 0.5 * (P0[2] + P1[2]);
        const N0 = e === 0 ? na : e === 1 ? nb : nc, N1 = e === 0 ? nb : e === 1 ? nc : na;
        ix = N0[0] + N1[0]; iy = N0[1] + N1[1]; iz = N0[2] + N1[2];
      } else {
        u = (AU[a] + AU[b] + AU[c]) / 3; v = (AV[a] + AV[b] + AV[c]) / 3;
        lx = (pa[0] + pb[0] + pc[0]) / 3; ly = (pa[1] + pb[1] + pc[1]) / 3; lz = (pa[2] + pb[2] + pc[2]) / 3;
        ix = na[0] + nb[0] + nc[0]; iy = na[1] + nb[1] + nc[1]; iz = na[2] + nb[2] + nc[2];
      }
      // On a crease edge the probe is one-sided too.
      if (creased) surfaceNormal(S, u + (tcu - u) * 1e-6, v + (tcv - v) * 1e-6, probeN, probeO);
      else surfaceNormal(S, u, v, probeN, probeO);
      if (creased) evalSurface(S, u, v, probeO);
      let err = Math.sqrt(sq(probeO[0] - lx, probeO[1] - ly, probeO[2] - lz));
      if (err > worstOff) worstOff = err;
      const il = Math.sqrt(ix * ix + iy * iy + iz * iz);
      let cs = il > 0 ? (ix * probeN[0] + iy * probeN[1] + iz * probeN[2]) / il : -1;
      // A constrained edge is the edge's own chord, cut by its distance off the
      // curve: where the parameter runs unevenly along it, the probe at the
      // middle parameter is not the nearest place, and the foot is.
      const constrained = e < 3 && cdt.C[k + e];
      if ((slides || constrained) && !creased && (err > chordTol || cs < cosTol)) {
        footP[0] = lx; footP[1] = ly; footP[2] = lz;
        const r = projectOnSurface(S, footP, u, v);
        const d = Math.sqrt(r[2]);
        if (d < err) {
          err = d;
          surfaceNormal(S, r[0], r[1], footN, footO);
          cs = il > 0 ? (ix * footN[0] + iy * footN[1] + iz * footN[2]) / il : -1;
        }
      }
      if (err > worstErr) worstErr = err;
      if (cs < worstCos) worstCos = cs;
      if (constrained) continue;
      const score = Math.max(err / chordTol, (1 - cs) / (1 - cosTol));
      if (score > 1 && score > cand.score) {
        cand.score = score; cand.kind = e < 3 ? 1 : 2; cand.edge = e; cand.u = u; cand.v = v;
        cand.p[0] = probeO[0]; cand.p[1] = probeO[1]; cand.p[2] = probeO[2];
        cand.n[0] = probeN[0]; cand.n[1] = probeN[1]; cand.n[2] = probeN[2];
      }
    }
    triErr[t] = worstErr; triCos[t] = worstCos;
    // Corner normals within twice the angle of each other: four probes miss
    // a turn tighter than the triangle. The edge with the widest turn is
    // split at its midpoint (or the centroid, when that edge is a boundary).
    if (!cand.kind) {
      const dab = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
      const dbc = nb[0] * nc[0] + nb[1] * nc[1] + nb[2] * nc[2];
      const dca = nc[0] * na[0] + nc[1] * na[1] + nc[2] * na[2];
      const dmin = Math.min(dab, dbc, dca);
      if (dmin < cosTol2) {
        const e = dab === dmin ? 0 : dbc === dmin ? 1 : 2;
        const i0 = cdt.V[k + e], i1 = cdt.V[k + (e + 1) % 3];
        if (!cdt.C[k + e]) { cand.kind = 1; cand.edge = e; cand.u = 0.5 * (AU[i0] + AU[i1]); cand.v = 0.5 * (AV[i0] + AV[i1]); }
        else { cand.kind = 2; cand.u = tcu; cand.v = tcv; }
        evalSurface(S, cand.u, cand.v, probeO);
        cand.p[0] = probeO[0]; cand.p[1] = probeO[1]; cand.p[2] = probeO[2];
        surfaceNormal(S, cand.u, cand.v, cand.n);
        if (triCos[t] > dmin) triCos[t] = dmin;
      }
    }
    if (!cand.kind) continue;
    // A probe on the boundary failed only: a point at the centroid is still
    // the right move when the centroid itself failed (score recorded above).
    const X = cdt.X, Y = cdt.Y;
    const ar = 0.5 * Math.abs((X[b] - X[a]) * (Y[c] - Y[a]) - (X[c] - X[a]) * (Y[b] - Y[a]));
    if (ar <= areaFloor) { floorHits++; continue; }
    // Beside a thinned edge the surface turns faster than the border's own
    // samples follow, which no interior point mends: a triangle under eight
    // chords across is left as it is. With `closest` one under four is, on any
    // face: at a cone's tip the normal turns at every size. One that reaches round
    // a closed face from seam to seam is small only in space, and is not left.
    if (sizeFloor2 && worstOff * worstOff < sizeFloor2 && Math.max(sq(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]), sq(pb[0] - pc[0], pb[1] - pc[1], pb[2] - pc[2]), sq(pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])) < sizeFloor2) { floorHits++; continue; }
    if (cdt.nv >= maxVerts) { capped = true; continue; }
    // Delaunay refinement: the metric circumcenter when it lies inside the
    // face, short of every constrained edge and not crowding a vertex;
    // otherwise the failing probe's own point.
    let placed = false;
    {
      const ax = X[a], ay = Y[a], bx = X[b] - ax, by = Y[b] - ay, cx = X[c] - ax, cy = Y[c] - ay;
      const dd = 2 * (bx * cy - by * cx);
      if (dd > 0) {
        const b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
        const ox = (cy * b2 - by * c2) / dd, oy = (bx * c2 - cx * b2) / dd;
        const px = ax + ox, py = ay + oy;
        const loc = cdt.locateFrom(t, px, py);
        if (loc && cdt.inside[loc.t]) {
          const lk = 3 * loc.t;
          const r2 = ox * ox + oy * oy;
          let crowded = false;
          for (let q = 0; q < 3 && !crowded; q++) {
            const w = cdt.V[lk + q];
            const ex = X[w] - px, ey = Y[w] - py;
            if (ex * ex + ey * ey < r2 * 0.0625) crowded = true;
          }
          if (!crowded && !(loc.edge >= 0 && cdt.C[lk + loc.edge])) {
            const u = px / su + uc, v = py / sv + vc;
            surfaceNormal(S, u, v, probeN, probeO);
            const id = cdt.addVertex(px, py);
            local.push(probeO[0], probeO[1], probeO[2]);
            setAttr(id, u, v, ~(local.length / 3 - 1), probeN);
            cdt.touched.length = 0;
            if (loc.edge >= 0) cdt.splitEdge(loc.t, loc.edge, id); else cdt.splitTriangle(loc.t, id);
            placed = true;
          }
        }
      }
    }
    if (!placed) {
      const id = cdt.addVertex(toX(cand.u), toY(cand.v));
      local.push(cand.p[0], cand.p[1], cand.p[2]);
      setAttr(id, cand.u, cand.v, ~(local.length / 3 - 1), cand.n);
      cdt.touched.length = 0;
      if (cand.kind === 2) cdt.splitTriangle(t, id);
      else {
        const e = cand.edge;
        const i0 = cdt.V[k + e], i1 = cdt.V[k + (e + 1) % 3];
        const o = orient2dSign(X[i0], Y[i0], X[i1], Y[i1], X[id], Y[id]);
        if (o === 0) cdt.splitEdge(t, e, id);
        else if (o > 0) cdt.splitTriangle(t, id);
        else {
          // The rounded midpoint fell just across the edge, inside the
          // neighbor, which is inside too: the edge is not constrained.
          cdt.splitTriangle(cdt.N[k + e], id);
        }
      }
    }
    for (const tt of cdt.touched) enqueue(tt);
  }

  // Emission: inside triangles in id order; a triangle with two corners on
  // one position (collapsed onto a pole) is dropped.
  const vmap = new Int32Array(cdt.nv).fill(-1);
  const sideMap = new Map();              // crease corners: id * 4 + side -> vertex
  const verts = [];                      // { id, n } in emission order
  const tris = [];
  const nTmp3 = [0, 0, 0];
  const vertexOf = (id, cu, cv) => {
    if (!AK[id]) {
      if (vmap[id] < 0) { vmap[id] = verts.length; verts.push({ id, n: [AN[3 * id], AN[3 * id + 1], AN[3 * id + 2]] }); }
      return vmap[id];
    }
    const side = (AK[id] & 1 ? (cu > AU[id] ? 1 : 0) : 0) | (AK[id] & 2 ? (cv > AV[id] ? 2 : 0) : 0);
    const key = id * 4 + side;
    if (!sideMap.has(key)) {
      // A sliver along the crease has its centroid on it: the step is taken
      // from the side, never less than a thousandth of the domain.
      const least = (d, range) => (Math.abs(d) >= 1e-3 * range ? d : d > 0 ? 1e-3 * range : -1e-3 * range);
      cornerNormal(id, AK[id] & 1 ? AU[id] + least(cu - AU[id], S.u1 - S.u0) : cu, AK[id] & 2 ? AV[id] + least(cv - AV[id], S.v1 - S.v0) : cv, nTmp3);
      sideMap.set(key, verts.length);
      verts.push({ id, n: [nTmp3[0], nTmp3[1], nTmp3[2]] });
    }
    return sideMap.get(key);
  };
  // At a cone's tip the normal turns with the collapsed parameter: the few
  // vertices at it, or a hair from it, would each shade long triangles of the
  // wall to one side. A corner where that parameter moves the point under a
  // twentieth of what it does at the triangle's widest corner takes the normal
  // halfway between the wide ones. A round pole's normal does not turn with it.
  let tipDir = 0;
  for (let id = 4; id < cdt.nv && !tipDir; id++) if (AP[id] >= 0) { const d = collapsedDirection(S, AU[id], AV[id]); tipDir = d === 'u' ? 1 : d === 'v' ? 2 : 0; }
  const reachOf = tipDir ? new Float64Array(cdt.nv).fill(-1) : null;
  const reach = (id) => {
    if (reachOf[id] < 0) { evalSurface(S, AU[id], AV[id], probeO); const o = tipDir === 1 ? 3 : 6; reachOf[id] = Math.sqrt(probeO[o] * probeO[o] + probeO[o + 1] * probeO[o + 1] + probeO[o + 2] * probeO[o + 2]); }
    return reachOf[id];
  };
  const cornerOf = (id, p, q, cu, cv) => {
    if (tipDir && !AK[id]) {
      const r = reach(id), rp = reach(p), rq = reach(q), wide = Math.max(rp, rq) / 20;
      if (r < wide) {
        const A = tipDir === 1 ? AU : AV, w = rp < wide ? A[q] : rq < wide ? A[p] : (A[p] + A[q]) / 2;
        const u = tipDir === 1 ? w : AU[id], v = tipDir === 2 ? w : AV[id];
        surfaceNormal(S, u, v, nTmp3);
        if (nTmp3[0] * AN[3 * id] + nTmp3[1] * AN[3 * id + 1] + nTmp3[2] * AN[3 * id + 2] < 0.9998) return verts.push({ id, n: [nTmp3[0], nTmp3[1], nTmp3[2]], u, v }) - 1;
      }
    }
    return vertexOf(id, cu, cv);
  };
  let maxErr = 0, minCos = 1;
  for (let t = 0; t < cdt.nt; t++) {
    if (!cdt.inside[t]) continue;
    const k = 3 * t;
    const a = cdt.V[k], b = cdt.V[k + 1], c = cdt.V[k + 2];
    const qa = AP[a], qb = AP[b], qc = AP[c];
    if (qa === qb || qb === qc || qa === qc) continue;
    if (!(triErr[t] <= maxErr)) maxErr = triErr[t];
    if (!(triCos[t] >= minCos)) minCos = triCos[t];
    const cu = (AU[a] + AU[b] + AU[c]) / 3, cv = (AV[a] + AV[b] + AV[c]) / 3;
    tris.push(cornerOf(a, b, c, cu, cv), cornerOf(b, c, a, cu, cv), cornerOf(c, a, b, cu, cv));
  }
  // Loops that run out and back along one line enclose nothing: the face is
  // missing from the mesh, which is a refusal and not an empty success.
  if (!tris.length) return { refusal: 'its loops enclose no area' };
  return {
    verts: verts.map(({ id, n, u = AU[id], v = AV[id] }) => ({ pos: AP[id], u, v, n })),
    tris, local, maxErr, minCos, capped, floorHits, creaseEdges,
  };
}

/**
 * Tessellates one exchange body. Options:
 *   chord, angle            world units and degrees; default `solveTolerance`
 *   faceChord, faceAngle    per-face overrides (arrays indexed by face)
 *   order                   face processing order; never changes the output
 *   maxFaceVertices         cap per face (default 2,000,000)
 *   maxEdgeSamples          cap per edge (default 200,000)
 *   closest                 true: a triangle's error is its distance to the
 *                           surface and the normal there, not to the point at
 *                           its own (u, v): a flat disc or a cone whose (u, v)
 *                           slides along the surface is not cut for the slide.
 *                           A triangle turned from the surface is still judged
 *                           at its own (u, v), so none folds over;
 *                           one under four chords across is left as it is
 *   refit                   false: a face whose pcurve loops cross is refused
 *                           instead of cut again from its 3-D points
 */
export function tessellateBrep(body, opts = {}) {
  const errs = validateExchangeBody(body);
  if (errs.length) throw new Error(`tessellateBrep: refused — ${errs[0]}`);
  const ctx = prepareBody(body, opts);
  ctx.maxFaceVertices = opts.maxFaceVertices ?? 2000000;
  ctx.maxEdgeSamples = opts.maxEdgeSamples ?? 200000;
  ctx.refit = opts.refit !== false;
  ctx.closest = opts.closest === true;

  // Edges, in index order; interior samples get positions in that order.
  const edgeCuts = new Array(ctx.nE).fill(null);
  let edgesCapped = 0;
  for (let ei = 0; ei < ctx.nE; ei++) {
    const cut = cutEdge(ctx, ei);
    if (!cut) continue;
    for (const s of cut.samples) if (s.pos < 0) { s.pos = ctx.positions.length / 3; ctx.positions.push(s.P[0], s.P[1], s.P[2]); }
    if (cut.capped) edgesCapped++;
    edgeCuts[ei] = cut;
  }

  const order = opts.order ? Array.from(opts.order) : Array.from({ length: ctx.nF }, (_, i) => i);
  if (order.length !== ctx.nF || new Set(order).size !== ctx.nF || order.some((i) => !(i >= 0 && i < ctx.nF))) throw new Error('tessellateBrep: order must be a permutation of the face indices');
  const faceOut = new Array(ctx.nF);
  for (const fi of order) faceOut[fi] = meshFace(ctx, fi, edgeCuts);
  const thinned = ctx.refit ? thinRefusedEdges(ctx, faceOut, edgeCuts) : null;
  ctx.thinned = thinned;
  if (thinned) for (const fi of order) if (thinned.has(fi)) faceOut[fi] = meshFace(ctx, fi, edgeCuts);

  // Assemble in face order.
  const basePos = ctx.positions.length / 3;
  let nPos = basePos, nV = 0, nT = 0;
  for (const fo of faceOut) if (!fo.refusal) { nPos += fo.local.length / 3; nV += fo.verts.length; nT += fo.tris.length / 3; }
  const positions = new Float64Array(nPos * 3);
  positions.set(ctx.positions);
  const vertexPosition = new Uint32Array(nV), normals = new Float64Array(nV * 3), uvs = new Float64Array(nV * 2), vertexFace = new Uint32Array(nV);
  const triangles = new Uint32Array(nT * 3), triangleFace = new Uint32Array(nT);
  let pBase = basePos, vBase = 0, tBase = 0;
  let maxChord = 0, minCos = 1, measured = 0;
  const faces = [], refusedFaces = [];
  for (let fi = 0; fi < ctx.nF; fi++) {
    const fo = faceOut[fi];
    if (fo.refusal) { refusedFaces.push({ face: fi, reason: fo.refusal }); faces.push({ triangles: 0, refused: fo.refusal }); continue; }
    positions.set(fo.local, pBase * 3);
    const rev = !!ctx.body.faces[fi].reversed;
    const sgn = rev ? -1 : 1;
    for (let i = 0; i < fo.verts.length; i++) {
      const v = fo.verts[i], o = vBase + i;
      vertexPosition[o] = v.pos >= 0 ? v.pos : pBase + (~v.pos);
      normals[3 * o] = sgn * v.n[0]; normals[3 * o + 1] = sgn * v.n[1]; normals[3 * o + 2] = sgn * v.n[2];
      uvs[2 * o] = v.u; uvs[2 * o + 1] = v.v;
      vertexFace[o] = fi;
    }
    const nt = fo.tris.length / 3;
    for (let i = 0; i < nt; i++) {
      const o = 3 * (tBase + i);
      triangles[o] = vBase + fo.tris[3 * i];
      triangles[o + 1] = vBase + fo.tris[3 * i + (rev ? 2 : 1)];
      triangles[o + 2] = vBase + fo.tris[3 * i + (rev ? 1 : 2)];
      triangleFace[tBase + i] = fi;
    }
    // A face that measured nothing (NaN) makes the whole unmeasured.
    if (!(fo.maxErr <= maxChord)) maxChord = fo.maxErr;
    if (!(fo.minCos >= minCos)) minCos = fo.minCos;
    measured++;
    faces.push({ triangles: nt, vertices: fo.verts.length, maxChord: fo.maxErr, maxAngleDeg: cosToDeg(fo.minCos), capped: fo.capped, floorHits: fo.floorHits, creaseEdges: fo.creaseEdges });
    pBase += fo.local.length / 3; vBase += fo.verts.length; tBase += nt;
  }
  const mesh = { positions, vertexPosition, normals, uvs, vertexFace, triangles, triangleFace };
  const topo = brepMeshTopology(mesh);
  mesh.report = {
    triangles: nT, vertices: nV, positions: nPos, edges: edgeCuts.filter(Boolean).length,
    chord: ctx.chord, angle: ctx.angle,
    maxChord: measured && Number.isFinite(maxChord) ? maxChord : null, maxAngleDeg: measured ? cosToDeg(minCos) : null,
    nakedEdges: topo.nakedEdges, nonManifoldEdges: topo.nonManifoldEdges, misorientedEdges: topo.misorientedEdges,
    refusedFaces, edgesCapped, faces,
    edgeSamples: Uint32Array.from(edgeCuts, (c) => (c ? c.samples.length : 0)),
  };
  return mesh;
}

// Tolerances scaled together: chord by s and angle by sqrt(s), which is one
// refinement level per factor of 4 in s (chord goes as h^2, angle as h).
const ANGLE_CAP = 60;
function scaledOpts(body, opts, s, rs) {
  const sol = solveTolerance(body);
  const chord = (opts.chord ?? sol.chord) * s;
  // Coarsening lifts the angle to the cap at most, and never below what was asked.
  const ang = (a) => { const x = a * rs; return x < ANGLE_CAP ? x : Math.max(a, ANGLE_CAP); };
  const o = { ...opts, chord, angle: ang(opts.angle ?? sol.angle) };
  if (opts.faceChord) o.faceChord = Array.from(opts.faceChord, (c) => c * s);
  if (opts.faceAngle) o.faceAngle = Array.from(opts.faceAngle, ang);
  return o;
}

/**
 * The triangle count expected at the given tolerances, from a cut 16 times
 * coarser in chord and 4 times in angle: both bounds then shrink the
 * triangle count by 16 (chord goes as h^2, angle as h, count as 1/h^2).
 */
export function estimateBrepTriangles(body, opts = {}) {
  const coarse = tessellateBrep(body, scaledOpts(body, opts, 16, 4));
  return coarse.report.triangles * 16;
}

// 2^(1/4): the budget search steps the chord scale by this factor.
const BUDGET_STEP = 1.189207115002721;
const BUDGET_STEP_HALF = 1.0905077326652577;   // 2^(1/8), its square root

/**
 * Tessellates within a triangle budget. Starts from the requested tolerances
 * and coarsens them together in steps of 2^(1/4) in chord until the mesh
 * fits; the step taken is the smallest that fits, found from the estimate
 * and confirmed on real meshes. Never returns more than `budget` triangles:
 * when even the coarsest cut (chord a million times the request) is over, it
 * refuses by name. The report gains `budget`, `toleranceScale` (the chord
 * multiplier; 1 when the request fit) and `estimate`.
 */
export function tessellateBrepToBudget(body, budget, opts = {}) {
  if (!(Number.isInteger(budget) && budget > 0)) throw new Error(`tessellateBrepToBudget: budget must be a positive integer, got ${budget}`);
  const KMAX = 80;
  const scales = [1], halves = [1];
  for (let k = 1; k <= KMAX; k++) { scales.push(scales[k - 1] * BUDGET_STEP); halves.push(halves[k - 1] * BUDGET_STEP_HALF); }
  const memo = new Map();
  const at = (k) => {
    if (!memo.has(k)) memo.set(k, tessellateBrep(body, k ? scaledOpts(body, opts, scales[k], halves[k]) : opts));
    return memo.get(k);
  };
  const estimate = estimateBrepTriangles(body, opts);
  let k = 0;
  while (k < KMAX && estimate > budget * scales[k]) k++;
  const fits = (j) => at(j).report.triangles <= budget;
  if (fits(k)) { while (k > 0 && fits(k - 1)) k--; }
  else { while (k < KMAX && !fits(k)) k++; }
  const mesh = at(k);
  if (mesh.report.triangles > budget) {
    throw new Error(`tessellateBrepToBudget: the coarsest cut has ${mesh.report.triangles} triangles, over the budget of ${budget}`);
  }
  mesh.report.budget = budget;
  mesh.report.toleranceScale = scales[k];
  mesh.report.estimate = estimate;
  return mesh;
}

function cosToDeg(c) {
  if (Number.isNaN(c)) return null;
  if (c >= 1) return 0;
  if (c <= -1) return 180;
  // angle between (1, 0, 0) and (c, sqrt(1 - c^2), 0)
  return detDegrees(detAngleBetween([1, 0, 0], [c, Math.sqrt(1 - c * c), 0]));
}

/** Tessellates every body of an exchange record (see tessellateBrep). */
export function tessellateExchange(rec, opts = {}) {
  return rec.bodies.map((b) => tessellateBrep(b, opts));
}

/**
 * Edge-use counts of a mesh over its shared positions:
 *   nakedEdges         used by one triangle
 *   nonManifoldEdges   used by more than two
 *   misorientedEdges   used twice in the same direction
 *   components         [{ vertices, edges, faces, euler }] per connected
 *                      component of positions; a closed orientable shell of
 *                      genus g has euler = 2 - 2g
 */
export function brepMeshTopology(mesh) {
  const tri = mesh.triangles, vp = mesh.vertexPosition;
  const nT = tri.length / 3;
  const nP = mesh.positions.length / 3;
  const fwd = new Map(), bwd = new Map();
  const key = (a, b) => a * nP + b;
  for (let t = 0; t < nT; t++) {
    for (let e = 0; e < 3; e++) {
      const a = vp[tri[3 * t + e]], b = vp[tri[3 * t + (e + 1) % 3]];
      if (a < b) fwd.set(key(a, b), (fwd.get(key(a, b)) || 0) + 1);
      else bwd.set(key(b, a), (bwd.get(key(b, a)) || 0) + 1);
    }
  }
  let naked = 0, nonManifold = 0, misoriented = 0;
  const allKeys = new Set([...fwd.keys(), ...bwd.keys()]);
  for (const k of allKeys) {
    const f = fwd.get(k) || 0, b = bwd.get(k) || 0;
    const n = f + b;
    if (n === 1) naked++;
    else if (n > 2) nonManifold++;
    else if (n === 2 && (f === 2 || b === 2)) misoriented++;
  }
  // Components over positions joined by triangles.
  const parent = new Int32Array(nP);
  for (let i = 0; i < nP; i++) parent[i] = i;
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const used = new Uint8Array(nP);
  for (let t = 0; t < nT; t++) {
    const a = vp[tri[3 * t]], b = vp[tri[3 * t + 1]], c = vp[tri[3 * t + 2]];
    used[a] = used[b] = used[c] = 1;
    const ra = find(a), rb = find(b), rc = find(c);
    const m = Math.min(ra, rb, rc);
    parent[ra] = m; parent[rb] = m; parent[rc] = m;
  }
  const comp = new Map();
  const get = (r) => { if (!comp.has(r)) comp.set(r, { vertices: 0, edges: 0, faces: 0, euler: 0 }); return comp.get(r); };
  for (let i = 0; i < nP; i++) if (used[i]) get(find(i)).vertices++;
  for (let t = 0; t < nT; t++) get(find(vp[tri[3 * t]])).faces++;
  for (const k of allKeys) get(find(Math.floor(k / nP))).edges++;
  const components = [...comp.keys()].sort((x, y) => x - y).map((r) => { const c = comp.get(r); c.euler = c.vertices - c.edges + c.faces; return c; });
  return { nakedEdges: naked, nonManifoldEdges: nonManifold, misorientedEdges: misoriented, components };
}
