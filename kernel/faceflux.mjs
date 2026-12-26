// The volume a trimmed NURBS face contributes to the solid it bounds, measured
// on the surface itself: one third of the integral of P . N over the face's
// own trimmed region, and the integral of N beside it. Summed over a closed
// shell with every face wound the same way, the first is the enclosed volume
// and the second is zero.
//
// The region is a polygon in (u,v), so the area integral becomes a boundary
// one (Green): with G(u,v) the integral of f from the domain's own u edge to u,
// the integral of f over the region is the loop integral of G dv. Both
// integrals are Gauss sums taken knot span by knot span, where the integrand is
// smooth. What error is left is the trim polygon's own chords, the same
// polygon the face is cut and sewn along.
//
// A flat face needs none of that: its 3D outline gives both numbers exactly.

import { surfacePointAndPartials, surfacePoint } from './surface.mjs';
import { findSpan, dersBasisFunsInto } from './basis.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

// Five-point Gauss rule on 0..1.
const GAUSS_X = [0.04691007703066802, 0.23076534494715845, 0.5, 0.7692346550528415, 0.953089922969332];
const GAUSS_W = [0.11846344252809454, 0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454];
// The three-point rule, for a step short beside its span: its error falls with the
// seventh power of the step, and an outline is mostly such steps.
const SHORT_X = [0.1127016653792583, 0.5, 0.8872983346207417];
const SHORT_W = [0.2777777777777778, 0.4444444444444444, 0.2777777777777778];
const SHORT = 1 / 16; // of the narrowest span

function distinctKnots(knots) {
  const out = [knots[0]];
  for (const k of knots) if (k > out[out.length - 1] + 1e-12 * (Math.abs(k) + 1)) out.push(k);
  return out;
}

// The plane a control net lies in, or null: { point, normal }, the normal along the
// surface's own Su x Sv.
export function surfacePlane(srf, tolerance = 1e-9) {
  const pts = srf.ctrlNet.flat();
  const o = pts[0];
  let far = 0, a = null;
  for (const p of pts) { const d = length(sub(p, o)); if (d > far) { far = d; a = sub(p, o); } }
  if (!(far > 0)) return null;
  const ax = scale(a, 1 / far);
  let n = null, best = 0;
  for (const p of pts) { const c = cross(ax, sub(p, o)), l = length(c); if (l > best) { best = l; n = scale(c, 1 / l); } }
  if (!(best > far * 1e-9)) return null;
  const tol = Math.max(tolerance, far * 1e-12);
  for (const p of pts) if (Math.abs(dot(sub(p, o), n)) > tol) return null;
  const d = [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1], srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
  const e = surfacePointAndPartials(srf, d[0] + (d[1] - d[0]) * 0.47, d[2] + (d[3] - d[2]) * 0.53);
  if (dot(cross(e.su, e.sv), n) < 0) n = scale(n, -1);
  return { point: [o[0], o[1], o[2]], normal: n };
}

/**
 * A right circular cylinder wall as { point, dir, radius, sign }, or null: `dir`
 * along the rulings, `sign` +1 where Su x Sv looks away from the axis.
 */
export function surfaceCylinder(srf, tolerance = 1e-9) {
  const net = srf.ctrlNet;
  for (const turn of [false, true]) {
    // Every section is the first one moved along the axis, whatever the degree of
    // the straight direction.
    const rows = turn ? net[0].map((_, j) => net.map((r) => r[j])) : net;
    const a = rows[0], D = sub(rows[rows.length - 1][0], a[0]), h = length(D);
    if (!(h > 0)) continue;
    const tol = Math.max(tolerance, h * 1e-12), w = (p) => p[3] ?? 1;
    if (rows.some((b) => { const d = sub(b[0], a[0]), k = w(b[0]) / w(a[0]); return length(cross(d, D)) > tol * h || b.some((p, i) => Math.abs(w(p) / w(a[i]) / k - 1) > 1e-12 || length(sub(sub(p, a[i]), d)) > tol); })) continue;
    const dir = scale(D, 1 / h), k = turn ? srf.knotsU : srf.knotsV, k0 = k[0], k1 = k[k.length - 1];
    const ruled = turn ? srf.knotsV[0] : srf.knotsU[0];
    // The section seen along the axis.
    const flat = Array.from({ length: 25 }, (_, i) => { const t = k0 + (k1 - k0) * i / 25; const p = turn ? surfacePoint(srf, t, ruled) : surfacePoint(srf, ruled, t); return sub(p, scale(dir, dot(p, dir))); });
    const p = flat[0], x = sub(flat[8], p), y = sub(flat[17], p), n = cross(x, y), nn = dot(n, n);
    if (!(nn > (dot(x, x) * dot(y, y)) * 1e-12)) continue;
    const c = scale(add(scale(cross(y, n), dot(x, x)), scale(cross(n, x), dot(y, y))), 1 / (2 * nn)), radius = length(c), point = add(p, c);
    if (flat.some((q) => Math.abs(length(sub(q, point)) - radius) > Math.max(tolerance, radius * 1e-10))) continue;
    const e = turn ? surfacePointAndPartials(srf, k0 + (k1 - k0) * 0.47, ruled) : surfacePointAndPartials(srf, ruled, k0 + (k1 - k0) * 0.47);
    const out = sub(sub(e.point, scale(dir, dot(e.point, dir))), point);
    return { point, dir, radius, sign: dot(cross(e.su, e.sv), out) > 0 ? 1 : -1 };
  }
  return null;
}

function domainLoop(srf) {
  const a = srf.knotsU[0], b = srf.knotsU[srf.knotsU.length - 1], c = srf.knotsV[0], d = srf.knotsV[srf.knotsV.length - 1];
  return [[a, c], [b, c], [b, d], [a, d]];
}

function windingArea(loop) {
  let s = 0;
  for (let i = 0; i < loop.length; i++) { const p = loop[i], q = loop[(i + 1) % loop.length]; s += p[0] * q[1] - q[0] * p[1]; }
  return s / 2;
}

// (u, v) => the integrals of P . N / 3 and of N from the u edge to u at v, left in
// `row`. The net is contracted by v's basis once for all the points along u, and
// the basis at a whole span's points is the same at every v, so it is kept.
function integralAlongU(srf, ku, row) {
  const { degU: p, degV: q, knotsU: U, knotsV: V, ctrlNet: net } = srf;
  const rows = (n) => [new Array(n + 1), new Array(n + 1)];
  const atV = rows(q), part = rows(p), whole = [];
  // For each row of the net along u: x, y, z, w of the homogeneous point, then of
  // its v derivative.
  const C = new Float64Array(net.length * 8), made = new Int32Array(net.length);
  let stamp = 0, j0 = 0;
  const contract = (i) => {
    let x = 0, y = 0, z = 0, w = 0, dx = 0, dy = 0, dz = 0, dw = 0;
    for (let l = 0; l <= q; l++) {
      const cp = net[i][j0 - q + l], h = cp[3], N = atV[0][l], D = atV[1][l], X = cp[0] * h, Y = cp[1] * h, Z = cp[2] * h;
      x += N * X; y += N * Y; z += N * Z; w += N * h;
      dx += D * X; dy += D * Y; dz += D * Z; dw += D * h;
    }
    const o = i * 8;
    C[o] = x; C[o + 1] = y; C[o + 2] = z; C[o + 3] = w; C[o + 4] = dx; C[o + 5] = dy; C[o + 6] = dz; C[o + 7] = dw;
    made[i] = stamp;
  };
  const at = (i0, basis, c) => {
    const N = basis[0], D = basis[1];
    let x = 0, y = 0, z = 0, w = 0, ux = 0, uy = 0, uz = 0, uw = 0, vx = 0, vy = 0, vz = 0, vw = 0;
    for (let k = 0; k <= p; k++) {
      const i = i0 - p + k;
      if (made[i] !== stamp) contract(i);
      const o = i * 8, n = N[k], d = D[k];
      x += n * C[o]; y += n * C[o + 1]; z += n * C[o + 2]; w += n * C[o + 3];
      ux += d * C[o]; uy += d * C[o + 1]; uz += d * C[o + 2]; uw += d * C[o + 3];
      vx += n * C[o + 4]; vy += n * C[o + 5]; vz += n * C[o + 6]; vw += n * C[o + 7];
    }
    const px = x / w, py = y / w, pz = z / w;
    const ax = (ux - uw * px) / w, ay = (uy - uw * py) / w, az = (uz - uw * pz) / w;
    const bx = (vx - vw * px) / w, by = (vy - vw * py) / w, bz = (vz - vw * pz) / w;
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    row[0] += c * (px * nx + py * ny + pz * nz) / 3; row[1] += c * nx; row[2] += c * ny; row[3] += c * nz;
  };
  const basisAt = (u, out) => {
    const i0 = findSpan(net.length - 1, p, u, U);
    dersBasisFunsInto(i0, u, p, 1, U, out);
    return i0;
  };
  return (u, v) => {
    row[0] = row[1] = row[2] = row[3] = 0;
    stamp++;
    j0 = findSpan(net[0].length - 1, q, v, V);
    dersBasisFunsInto(j0, v, q, 1, V, atV);
    for (let s = 0; s + 1 < ku.length && ku[s] < u; s++) {
      const a = ku[s];
      if (ku[s + 1] <= u) {
        const w = ku[s + 1] - a;
        const kept = whole[s] ??= GAUSS_X.map((x) => { const basis = rows(p); return { i0: basisAt(a + w * x, basis), basis }; });
        for (let g = 0; g < 5; g++) at(kept[g].i0, kept[g].basis, w * GAUSS_W[g]);
      } else {
        const w = u - a, short = w <= (ku[s + 1] - a) * SHORT;
        const X = short ? SHORT_X : GAUSS_X, W = short ? SHORT_W : GAUSS_W;
        for (let g = 0; g < X.length; g++) at(basisAt(a + w * X[g], part), part, w * W[g]);
      }
    }
    return row;
  };
}

/**
 * { volume, vector } of one face, positive along the surface's own Su x Sv
 * whichever way its loops are wound. `outer` null means the whole domain.
 */
export function faceFlux(srf, outer = null, holes = []) {
  const plane = surfacePlane(srf);
  const loops = [outer ?? domainLoop(srf), ...holes].map((l, i) => ((windingArea(l) > 0) === (i === 0) ? l : l.slice().reverse()));
  if (plane && (srf.degU === 1 || outer) && (srf.degV === 1 || outer)) {
    let vector = [0, 0, 0];
    for (const loop of loops) {
      const p = loop.map(([u, v]) => surfacePoint(srf, u, v));
      for (let i = 1; i + 1 < p.length; i++) vector = add(vector, scale(cross(sub(p[i], p[0]), sub(p[i + 1], p[0])), 0.5));
    }
    return { volume: dot(plane.point, vector) / 3, vector };
  }
  // Five Gauss points are exact for a polynomial span and short of it for a
  // rational one (a quarter circle), whose spans are taken in halves. A direction
  // is rational only if the weights change along it: a cylinder's rulings do not.
  const net = srf.ctrlNet;
  const spans = (k, halve) => distinctKnots(k).flatMap((x, i, all) => (halve && i ? [(all[i - 1] + x) / 2, x] : [x]));
  const ku = spans(srf.knotsU, net.some((r) => r.some((p, j) => p[3] !== net[0][j][3])));
  const kv = spans(srf.knotsV, net.some((r) => r.some((p) => p[3] !== r[0][3])));
  const uLo = ku[0];
  let volume = 0;
  const vector = [0, 0, 0];
  const row = [0, 0, 0, 0];
  const along = integralAlongU(srf, ku, row);
  const narrowest = (k) => k.reduce((least, x, i) => (i ? Math.min(least, x - k[i - 1]) : least), Infinity);
  const shortU = narrowest(ku) * SHORT, shortV = narrowest(kv) * SHORT;
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const p = loop[i], q = loop[(i + 1) % loop.length];
      const dv = q[1] - p[1];
      if (Math.abs(dv) < 1e-14 || (p[0] <= uLo && q[0] <= uLo)) continue;
      const du = q[0] - p[0];
      const cuts = [0, 1];
      for (const k of kv) { const t = (k - p[1]) / dv; if (t > 1e-9 && t < 1 - 1e-9) cuts.push(t); }
      if (Math.abs(du) > 1e-14) for (const k of ku) { const t = (k - p[0]) / du; if (t > 1e-9 && t < 1 - 1e-9) cuts.push(t); }
      cuts.sort((x, y) => x - y);
      const short = Math.abs(du) <= shortU && Math.abs(dv) <= shortV;
      const X = short ? SHORT_X : GAUSS_X, W = short ? SHORT_W : GAUSS_W;
      for (let c = 0; c + 1 < cuts.length; c++) {
        const t0 = cuts[c], w = cuts[c + 1] - t0;
        for (let g = 0; g < X.length; g++) {
          const t = t0 + w * X[g];
          const r = along(p[0] + du * t, Math.max(kv[0], Math.min(kv[kv.length - 1], p[1] + dv * t)));
          const k = dv * w * W[g];
          volume += k * r[0]; vector[0] += k * r[1]; vector[1] += k * r[2]; vector[2] += k * r[3];
        }
      }
    }
  }
  return { volume, vector };
}
