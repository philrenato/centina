/*
   A curvature-continuous setback corner where three blends meet, as one trimmed,
   non-rational B-spline face.

   Circular blends disagree about curvature where two of them would share a point
   on a face, so each is stopped short of that point (the setback) and the corner
   is six-sided: three blend ends and three short curves on the flat faces.

   The patch is a height field over the plane across the mean face normal n:
   S(U, V) = origin + U e1 + V e2 + h(U, V) n. The control points sit at the
   Greville abscissae, so U and V are reproduced exactly and only h is unknown.
   On each side the neighbor fixes h, its gradient and (for G2) its Hessian, all
   linear in the control heights, so the face is one linear least-squares solve,
   with a third-derivative thin-plate energy holding what the sides do not, and
   rows against any upward bend of h so the face does not hollow between them;
   one that still dents past G2_CORNER_LIMITS.dent is refused. The
   trim loop is the projection of the six boundary curves.

   n is the direction whose largest angle to the three face normals is smallest.
   The height field needs every boundary normal well within a right angle of it.
   Three faces and the blends between them keep their outward normals in the
   cone of the three face normals, whichever way each edge turns, so a corner
   mixing concave and convex edges is carried too, as a saddle.
*/

import { findSpan, dersBasisFuns } from './basis.mjs';
import { surfaceDerivs2, surfaceCurvature } from './curvature.mjs';
import { surfacePoint, closestPointOnSurface } from './surface.mjs';
import { smoothSectionArc } from './fillet.mjs';
import { trimLoopsValid } from './trim.mjs';

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const l = len(a); return l > 1e-12 ? mul(a, 1 / l) : null; };

const BEZIER6 = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];

function bezierPoint(P, t) {
  let row = P;
  while (row.length > 1) {
    const next = [];
    for (let i = 0; i + 1 < row.length; i++) next.push(add(mul(row[i], 1 - t), mul(row[i + 1], t)));
    row = next;
  }
  return row[0];
}

/* ------------------------------------------------------------------ corner */

// The direction whose largest angle to the three face normals is smallest: the
// plane across it sees the steepest side of the corner as shallowly as any
// plane can. Blend normals lie between the face normals, so they are covered.
function heightDirection([p, q, s]) {
  const candidates = [unit(add(p, q)), unit(add(q, s)), unit(add(s, p))];
  const c = unit(cross(sub(p, q), sub(q, s)));
  if (c) candidates.push(dot(c, add(add(p, q), s)) < 0 ? mul(c, -1) : c);
  let best = null, least = -Infinity;
  for (const x of candidates) {
    if (!x) continue;
    const m = Math.min(dot(x, p), dot(x, q), dot(x, s));
    if (m > least) { least = m; best = x; }
  }
  return best;
}

/**
 * The geometry of a three-edge corner: the set-back blends, the flat faces and
 * the six curves bounding the hole.
 *
 * `edges` are the three edge directions leaving the vertex, `radii` the blend
 * radius on each, `profile` 'smooth' or 'arc', one for all or one per edge. `setback` is how far past the last crossing of the tangency
 * lines each blend stops, in units of the largest radius. `faceFill` (0..0.5)
 * places the inner control points of the face curves, whose curvature is zero at
 * both ends.
 */
export function g2CornerGeometry({
  vertex = [0, 0, 0], edges, radii, profile = 'smooth', setback = 1, faceFill = 0.3, length = null, concave = false,
} = {}) {
  if (!Array.isArray(edges) || edges.length !== 3 || !Array.isArray(radii) || radii.length !== 3) {
    return { ok: false, reason: 'a corner needs three edges and three radii' };
  }
  const cuts = [0, 1, 2].map((i) => [profile].flat()[[profile].flat().length === 3 ? i : 0]);
  const unknown = cuts.find((x) => x !== 'smooth' && x !== 'arc');
  if (unknown !== undefined) return { ok: false, reason: `no "${unknown}" profile — use smooth or arc` };
  if (!radii.every((r) => r > 0)) return { ok: false, reason: 'every radius must be above zero' };
  const back = Array.isArray(setback) ? setback : [setback, setback, setback];
  if (!back.every((x) => x > 0)) return { ok: false, reason: 'the setback must be above zero — lengthen it' };
  const a = edges.map(unit);
  if (a.some((x) => !x)) return { ok: false, reason: 'an edge has no direction' };
  const det = dot(a[0], cross(a[1], a[2]));
  if (!(Math.abs(det) > 1e-3)) return { ok: false, reason: 'the three edges lie in one plane, so there is no corner' };
  const rMax = Math.max(...radii);

  // Where one edge is concave and two convex, or the other way round, the face
  // the two like edges share turns the reflex way at the vertex: its material
  // lies away from the other edge, not toward it.
  const bent = [0, 1, 2].map((i) => !![concave].flat()[[concave].flat().length === 3 ? i : 0]);
  const odd = [0, 1, 2].findIndex((i) => bent[i] !== bent[(i + 1) % 3] && bent[i] !== bent[(i + 2) % 3]);
  const reflex = (i, j) => odd >= 0 && i !== odd && j !== odd;
  // In the face (i, j): the direction across edge i into the face.
  const across = (i, j) => unit(mul(sub(a[j], mul(a[i], dot(a[j], a[i]))), reflex(i, j) ? -1 : 1));
  // The dihedral angle at edge i, and how far each tangency line sits off it.
  const dihedral = [0, 1, 2].map((i) => {
    const m = across(i, (i + 1) % 3), k = across(i, (i + 2) % 3);
    return Math.acos(Math.max(-1, Math.min(1, dot(m, k))));
  });
  const off = [0, 1, 2].map((i) => radii[i] / Math.tan(dihedral[i] / 2));

  // Where the two tangency lines on face (i, j) cross, as a distance along each edge.
  const reach = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    const mi = across(i, j), mj = across(j, i);
    // off_i mi + t a_i = off_j mj + s a_j, two unknowns in the face plane.
    const rhs = sub(mul(mj, off[j]), mul(mi, off[i]));
    const c = dot(a[i], a[j]), p = dot(rhs, a[i]), q = dot(rhs, a[j]);
    const d = 1 - c * c;
    const t = (p - c * q) / d, s = (c * p - q) / d;
    reach[i] = Math.max(reach[i], t);
    reach[j] = Math.max(reach[j], s);
  }
  const X = reach.map((t, i) => t + back[i] * rMax);
  const L = length ?? 4 * rMax + Math.max(...X);

  const fillets = [];
  for (let i = 0; i < 3; i++) {
    const prev = (i + 2) % 3, next = (i + 1) % 3;
    const station = add(vertex, mul(a[i], X[i]));
    const A = add(station, mul(across(i, prev), off[i]));
    const B = add(station, mul(across(i, next), off[i]));
    const bis = unit(add(across(i, prev), across(i, next)));
    const centre = add(station, mul(bis, radii[i] / Math.sin(dihedral[i] / 2)));
    let section, degU, knotsU;
    if (cuts[i] === 'smooth') {
      const arc = smoothSectionArc({ ok: true, centre, tangencyA: A, tangencyB: B, radius: radii[i] });
      if (!arc) return { ok: false, reason: 'a smooth section could not be built on an edge of this corner' };
      section = arc.ctrlPts; degU = arc.degree; knotsU = arc.knots;
    } else {
      section = [[...A, 1], [...station, Math.sin(dihedral[i] / 2)], [...B, 1]];
      degU = 2; knotsU = [0, 0, 0, 1, 1, 1];
    }
    const run = mul(a[i], L);
    const srf = {
      degU, degV: 1, knotsU, knotsV: [0, 0, 1, 1],
      ctrlNet: section.map((p) => [[p[0], p[1], p[2], p[3]], [p[0] + run[0], p[1] + run[1], p[2] + run[2], p[3]]]),
    };
    fillets.push({ srf, radius: radii[i] });
  }

  // Faces (0,1), (1,2), (2,0), each a plane patch covering the corner.
  const faces = [];
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    const behind = reflex(i, j) ? 2 * Math.max(...off) + rMax : 0;
    const origin = sub(vertex, mul(add(a[i], a[j]), behind));
    const ex = mul(a[i], X[i] + L + behind), ey = mul(a[j], X[j] + L + behind);
    faces.push({
      srf: {
        degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1],
        ctrlNet: [
          [[...origin, 1], [...add(origin, ey), 1]],
          [[...add(origin, ex), 1], [...add(add(origin, ex), ey), 1]],
        ],
      },
      origin, ex, ey,
    });
  }
  const faceUV = (f, p) => {
    const d = sub(p, f.origin);
    const xx = dot(f.ex, f.ex), xy = dot(f.ex, f.ey), yy = dot(f.ey, f.ey);
    const dx = dot(d, f.ex), dy = dot(d, f.ey), den = xx * yy - xy * xy;
    return [(dx * yy - dy * xy) / den, (dy * xx - dx * xy) / den];
  };

  // The six sides in order round the hole. Fillet i's end runs from face
  // (i-1, i) to face (i, i+1); face (i, i+1)'s curve carries on to fillet i+1.
  const sides = [];
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    const fil = fillets[i];
    sides.push({
      kind: 'fillet', order: 2, radius: radii[i], surface: fil.srf,
      uvAt: (t) => [t, 0],
      point: (t) => surfacePoint(fil.srf, t, 0),
    });
    const P0 = add(add(vertex, mul(a[i], X[i])), mul(across(i, j), off[i]));
    const P1 = add(add(vertex, mul(a[j], X[j])), mul(across(j, i), off[j]));
    // The crossing of the two tangency lines: P0 - l0 a_i = P1 - l1 a_j.
    const d = sub(P0, P1), c = dot(a[i], a[j]), den = 1 - c * c;
    const l0 = (dot(d, a[i]) - c * dot(d, a[j])) / den;
    const l1 = c * l0 - dot(d, a[j]);
    // Round a reflex face the curve has further to stay off the far side; on the
    // other two faces of a saddle a shorter curve keeps the Smooth face's peak down.
    const k = Math.max(0.05, Math.min(0.5, odd < 0 ? faceFill : reflex(i, j) ? Math.max(faceFill, 0.4) : Math.min(faceFill, 0.25)));
    const poles = [
      P0, sub(P0, mul(a[i], k * l0)), sub(P0, mul(a[i], 2 * k * l0)),
      sub(P1, mul(a[j], 2 * k * l1)), sub(P1, mul(a[j], k * l1)), P1,
    ];
    const face = faces[i];
    sides.push({
      // A circular round leaves a flat face with curvature, so the face beside one is met tangentially only.
      kind: 'face', order: cuts[i] === 'smooth' && cuts[j] === 'smooth' ? 2 : 1, radius: Math.max(radii[i], radii[j]), surface: face.srf,
      uvAt: (t) => faceUV(face, bezierPoint(poles, t)),
      point: (t) => bezierPoint(poles, t),
      curve: { degree: 5, knots: BEZIER6, ctrlPts: poles.map((p) => [...p, 1]) },
    });
  }

  // The side of each face the next face over leaves it on: at a convex edge the
  // neighbor falls away behind the face. At an all-concave corner this answers
  // the material side, and the face is reversed where it is placed.
  const outward = [0, 1, 2].map((i) => {
    const j = (i + 1) % 3, k = (i + 2) % 3;
    const nn = unit(cross(a[i], a[j]));
    const away = dot(nn, across(i, k)) > 0;
    return away !== (odd >= 0 && bent[i]) ? mul(nn, -1) : nn;
  });
  const n = heightDirection(outward);
  return { ok: true, sides, n, radiusMax: rMax, reach, ends: X, vertex, edges: a, radii, mixed: odd >= 0, dihedral: dihedral.map((t) => (t * 180) / Math.PI) };
}

/*
   The same height field domes a three-sided corner between blends that stop on
   their own end curves, tangent to them. `sides` run round the hole, side i's
   end being side i+1's start; each is a blend `surface` and `uvAt(t)` along its
   cut end. `settle(p)` answers the dome's point over `p`, so another patch with
   the same boundary can take its shape and keep its own parameters.

   The dome's side is read off the corners: there each blend's tangent plane is
   a face's, and the rest of the boundary lies under it.
*/
export function cornerDome(sides, { count = 16 } = {}) {
  if (!Array.isArray(sides) || sides.length !== 3) return { ok: false, reason: 'a corner dome needs three sides' };
  const boundary = sides.map((s) => ({
    kind: 'fillet', order: 1, surface: s.surface, uvAt: s.uvAt,
    point: (t) => surfacePoint(s.surface, ...s.uvAt(t)),
  }));
  const loop = [];
  for (const side of boundary) for (let k = 0; k < 16; k++) loop.push(side.point(k / 16));
  const corners = boundary.map((s) => s.point(0));
  const normals = [];
  for (let i = 0; i < 3; i++) {
    const d = surfaceDerivs2(boundary[i].surface, ...boundary[i].uvAt(0));
    let N = unit(cross(d.Su, d.Sv));
    if (!N) return { ok: false, reason: 'a corner of this dome has no tangent plane' };
    if (loop.reduce((sum, p) => sum + dot(sub(p, corners[i]), N), 0) > 0) N = mul(N, -1);
    normals.push(N);
  }
  const radii = boundary.map((s) => len(sub(s.point(1), s.point(0))) / Math.SQRT2);
  for (let i = 0; i < 3; i++) boundary[i].radius = radii[i];
  const geometry = {
    ok: true, sides: boundary, n: heightDirection(normals), radii, radiusMax: Math.max(...radii),
    vertex: mul(add(add(corners[0], corners[1]), corners[2]), 1 / 3),
  };
  // A wide triangle wants the finer net to reach its ends.
  let built = null, meter = null;
  const meets = () => meter.gap <= G2_CORNER_LIMITS.gap && meter.normalDeg <= 1;
  for (const net of [count, count * 1.5, count * 2]) {
    built = g2CornerSolve(geometry, { count: net });
    if (!built.ok) return built;
    meter = measureG2Corner(built.face, geometry, { stations: 24 });
    if (meets()) break;
  }
  if (!meets()) return { ok: false, reason: 'the corner dome does not meet its blends' };
  const dent = g2CornerDent(built.face, geometry, { samples: 24 });
  if (!(dent <= G2_CORNER_LIMITS.dent)) return { ok: false, reason: 'the corner dome would dent' };
  return { ok: true, settle: cornerDomeSettle(built), face: built.face, frame: built.frame, meter, dent };
}

/* `settle` of a solved dome, from its face and frame, which are plain data. */
export function cornerDomeSettle({ face, frame }) {
  const { e1, e2, vertex, lo, span } = frame;
  return (p) => {
    const d = sub(p, vertex);
    const at = (x, k) => Math.max(0, Math.min(1, (x - lo[k]) / span[k]));
    return surfacePoint(face.srf, at(dot(d, e1), 0), at(dot(d, e2), 1));
  };
}

/*
   A dome's sides as plain data, so the solve can run elsewhere: each side's
   surface and its cut end's (u, v) at `count` + 1 even steps, read back by a
   cubic through them.
*/
export function cornerDomeSpec(sides, { count = 128 } = {}) {
  return {
    sides: sides.map(({ surface, uvAt }) => ({
      surface, uv: Array.from({ length: count + 1 }, (_, i) => uvAt(i / count)),
    })),
  };
}

// Catmull-Rom through even samples, the two end neighbors continued as parabolas.
function sampled(list) {
  const n = list.length - 1;
  const at = (i, k) => {
    if (i < 0) return 3 * list[0][k] - 3 * list[1][k] + list[2][k];
    if (i > n) return 3 * list[n][k] - 3 * list[n - 1][k] + list[n - 2][k];
    return list[i][k];
  };
  return (t) => {
    const x = Math.max(0, Math.min(1, t)) * n, i = Math.min(n - 1, Math.floor(x)), f = x - i;
    return [0, 1].map((k) => {
      const a = at(i - 1, k), b = at(i, k), c = at(i + 1, k), d = at(i + 2, k);
      return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)));
    });
  };
}

/* `cornerDome` from a `cornerDomeSpec`, answering plain data. */
export function cornerDomePlain({ sides }) {
  const dome = cornerDome(sides.map(({ surface, uv }) => ({ surface, uvAt: sampled(uv) })));
  if (!dome.ok) return { ok: false, reason: dome.reason };
  return { ok: true, face: dome.face, frame: dome.frame };
}

/* --------------------------------------------------------- the neighbor's graph */

// The neighbor at (u, v) read as a height field over the plane (e1, e2):
// position, h, its gradient and its Hessian.
function graphData(srf, u, v, origin, e1, e2, n) {
  const d = surfaceDerivs2(srf, u, v);
  let N = unit(cross(d.Su, d.Sv));
  if (!N) return null;
  if (dot(N, n) < 0) N = mul(N, -1);
  const c = dot(N, n);
  if (!(c > 0.15)) return null;
  const rel = sub(d.S, origin);
  const hU = -dot(N, e1) / c, hV = -dot(N, e2) / c;
  const W = 1 / c;
  const E = dot(d.Su, d.Su), F = dot(d.Su, d.Sv), G = dot(d.Sv, d.Sv), den = E * G - F * F;
  const coords = (t) => {
    const p = dot(t, d.Su), q = dot(t, d.Sv);
    return [(p * G - q * F) / den, (q * E - p * F) / den];
  };
  const L = dot(d.Suu, N), M = dot(d.Suv, N), P = dot(d.Svv, N);
  const x = coords(add(e1, mul(n, hU))), y = coords(add(e2, mul(n, hV)));
  const II = (s, t) => L * s[0] * t[0] + M * (s[0] * t[1] + s[1] * t[0]) + P * s[1] * t[1];
  return {
    U: dot(rel, e1), V: dot(rel, e2), h: dot(rel, n), hU, hV,
    hUU: W * II(x, x), hUV: W * II(x, y), hVV: W * II(y, y),
  };
}

/* --------------------------------------------- banded least squares by Givens */

// Rows are { at: first column, val: Float64Array, rhs }. Every row's nonzeros
// lie within `bw` columns of its first, so R stays in that band. An incoming row
// is held at its columns' own offsets, `w[t]` being column row.at + t, and the
// rotation is unrolled by four: this loop is nearly all of a corner solve.
function bandedTriangle(rows, n, bw) {
  rows.sort((p, q) => p.at - q.at);
  const R = new Float64Array(n * bw), z = new Float64Array(n), used = new Uint8Array(n);
  const w = new Float64Array(n + 2 * bw);
  for (const row of rows) {
    w.set(row.val);
    let rhs = row.rhs, end = bw;
    while (end > 0 && w[end - 1] === 0) end--;
    // `last` is one past the row's last offset that can be nonzero.
    let last = end, head = 0;
    for (let k = row.at; head < last && k < n; k++, head++) {
      const x = w[head];
      if (x === 0) continue;
      const o = k * bw;
      if (!used[k]) {
        for (let t = 0; t < bw; t++) R[o + t] = head + t < last ? w[head + t] : 0;
        z[k] = rhs; used[k] = 1;
        break;
      }
      let wide = bw;
      const reach = last - head;
      while (wide > reach && R[o + wide - 1] === 0) wide--;
      last = head + wide;
      const d = R[o], h = Math.sqrt(d * d + x * x), c = d / h, s = x / h;
      R[o] = h;
      let t = 1, i = o + 1, j = head + 1;
      for (; t + 3 < wide; t += 4, i += 4, j += 4) {
        const p0 = R[i], q0 = w[j], p1 = R[i + 1], q1 = w[j + 1], p2 = R[i + 2], q2 = w[j + 2], p3 = R[i + 3], q3 = w[j + 3];
        R[i] = c * p0 + s * q0; w[j] = c * q0 - s * p0;
        R[i + 1] = c * p1 + s * q1; w[j + 1] = c * q1 - s * p1;
        R[i + 2] = c * p2 + s * q2; w[j + 2] = c * q2 - s * p2;
        R[i + 3] = c * p3 + s * q3; w[j + 3] = c * q3 - s * p3;
      }
      for (; t < wide; t++, i++, j++) {
        const p = R[i], q = w[j];
        R[i] = c * p + s * q;
        w[j] = c * q - s * p;
      }
      const p = z[k];
      z[k] = c * p + s * rhs;
      rhs = c * rhs - s * p;
    }
    w.fill(0, 0, last);
  }
  return { R, z, used };
}

function bandedLeastSquares(rows, n, bw) {
  return backSubstitute(bandedTriangle(rows, n, bw), n, bw);
}

// The triangle as rows again: the same normal equations in at most n rows.
function triangleRows({ R, z, used }, n, bw) {
  const rows = [];
  for (let k = 0; k < n; k++) if (used[k]) rows.push({ at: k, val: R.subarray(k * bw, (k + 1) * bw), rhs: z[k] });
  return rows;
}

function backSubstitute({ R, z, used }, n, bw) {
  const out = new Float64Array(n);
  for (let k = n - 1; k >= 0; k--) {
    if (!used[k] || !(Math.abs(R[k * bw]) > 1e-14)) return null;
    let s = z[k];
    for (let t = 1; t < bw && k + t < n; t++) s -= R[k * bw + t] * out[k + t];
    out[k] = s / R[k * bw];
  }
  return out;
}

/* ------------------------------------------------------------------ solve */

const GAUSS5 = [
  [-0.906179845938664, 0.2369268850561891], [-0.5384693101056831, 0.4786286704993665], [0, 0.5688888888888889],
  [0.5384693101056831, 0.4786286704993665], [0.906179845938664, 0.2369268850561891],
];

// A clamped knot vector on [0, 1] with `count` control points, its interior
// knots spaced evenly or, above zero `pull`, drawn toward the given values.
function knotVector(count, degree, at, pull, ranges = []) {
  const spans = count - degree;
  const M = 2000, cdf = new Float64Array(M + 1);
  for (let i = 0; i < M; i++) {
    const x = (i + 0.5) / M;
    let density = 1;
    for (const c of at) density += pull * Math.exp(-(((x - c) / 0.08) ** 2));
    for (const [lo, hi, w] of ranges) {
      const d = Math.max(0, lo - x, x - hi);
      density += w * Math.exp(-((d / 0.04) ** 2));
    }
    cdf[i + 1] = cdf[i] + density;
  }
  const knots = new Array(degree + 1).fill(0);
  for (let s = 1, i = 0; s < spans; s++) {
    const want = (s / spans) * cdf[M];
    while (cdf[i + 1] < want) i++;
    knots.push((i + (want - cdf[i]) / (cdf[i + 1] - cdf[i])) / M);
  }
  for (let i = 0; i <= degree; i++) knots.push(1);
  return knots;
}

// For each derivative order 0..3, the rows of a triangular factor of the Gram
// matrix of that derivative of the basis over [0, 1].
function derivativeFactors(knots, degree, count) {
  const breaks = knots.slice(degree, count + 1);
  const rows = [[], [], [], []];
  for (let s = 0; s + 1 < breaks.length; s++) {
    const half = (breaks[s + 1] - breaks[s]) / 2, mid = breaks[s] + half;
    for (const [x, w] of GAUSS5) {
      const t = mid + half * x, i = findSpan(count - 1, degree, t, knots);
      const d = dersBasisFuns(i, t, degree, 3, knots);
      for (let k = 0; k < 4; k++) {
        const val = new Float64Array(degree + 1);
        for (let a = 0; a <= degree; a++) val[a] = d[k][a] * Math.sqrt(w * half);
        rows[k].push({ at: i - degree, val, rhs: 0 });
      }
    }
  }
  return rows.map((list) => {
    const { R, used } = bandedTriangle(list, count, degree + 1);
    const out = [];
    for (let k = 0; k < count; k++) if (used[k]) out.push({ at: k, val: R.slice(k * (degree + 1), (k + 1) * (degree + 1)) });
    return out;
  });
}

/**
 * Solve the corner face for `geometry` (from g2CornerGeometry).
 *
 * `count` control points each way, `stations` constraint stations per side,
 * `convex` rounds of re-solving against hollow bends (weighted `convexWeight`),
 * `energy` the weight of the thin-plate term, `pull` how strongly knots gather
 * at the six vertices. Returns the face with its trim loop.
 */
export function g2CornerSolve(geometry, {
  degree = 7, count = 24, stations = null, energy = null, pull = 2, grade = null, margin = 0.01, loopSamples = 96,
  convex = 4, convexWeight = 0.15, convexSamples = 48, holdIf = null,
} = {}) {
  if (!geometry?.ok) return { ok: false, reason: geometry?.reason || 'no corner geometry' };
  const { sides, n, radiusMax: r, vertex } = geometry;
  // Unequal radii want knots gathered over the finer ends and a lighter fairing:
  // the heavier one trades seam curvature for smoothness the short end cannot give.
  const unequal = r > Math.min(...sides.map((s) => s.radius)) * (1 + 1e-6);
  const fair = energy ?? (unequal ? 1e-6 : 1e-5);
  const finer = grade ?? 5;
  const e1 = unit(cross(Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], n));
  const e2 = cross(n, e1);
  const m = stations ?? 3 * count;

  const data = [];
  for (const side of sides) {
    for (let k = 0; k < m; k++) {
      const t = (1 - Math.cos((Math.PI * k) / (m - 1))) / 2;
      const [u, v] = side.uvAt(t);
      const g = graphData(side.surface, u, v, vertex, e1, e2, n);
      if (!g) return { ok: false, reason: 'a side of this corner faces too far from the others to carry one patch — use a sharper dihedral or a smaller radius' };
      g.order = side.order; g.end = k === 0 || k === m - 1;
      data.push(g);
    }
  }
  const loop3 = [];
  for (const side of sides) for (let k = 0; k < loopSamples; k++) loop3.push(side.point(k / loopSamples));
  const loopUV = loop3.map((p) => [dot(sub(p, vertex), e1), dot(sub(p, vertex), e2)]);
  const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
  for (const p of loopUV) for (let k = 0; k < 2; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  const side0 = Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  const lo2 = [lo[0] - margin * side0, lo[1] - margin * side0];
  const span = [hi[0] - lo[0] + 2 * margin * side0, hi[1] - lo[1] + 2 * margin * side0];
  const toUV = ([U, V]) => [(U - lo2[0]) / span[0], (V - lo2[1]) / span[1]];

  const vertexUV = sides.map((s) => toUV([dot(sub(s.point(0), vertex), e1), dot(sub(s.point(0), vertex), e2)]));
  // Each blend end asks for knots over the range it covers, by how much finer
  // it is than the widest.
  const ranges = sides.filter((s) => s.kind === 'fillet' && s.radius < r).map((s) => {
    const uv = [0, 0.25, 0.5, 0.75, 1].map((t) => toUV([dot(sub(s.point(t), vertex), e1), dot(sub(s.point(t), vertex), e2)]));
    return { weight: finer * (r / s.radius - 1), at: [0, 1].map((k) => [Math.min(...uv.map((p) => p[k])), Math.max(...uv.map((p) => p[k]))]) };
  });
  const knotsU = knotVector(count, degree, vertexUV.map((p) => p[0]), pull, ranges.map((g) => [...g.at[0], g.weight]));
  const knotsV = knotVector(count, degree, vertexUV.map((p) => p[1]), pull, ranges.map((g) => [...g.at[1], g.weight]));

  const N = count * count, bw = degree * count + degree + 1;
  const rows = [];
  const basisAt = (u, knots, order) => {
    const i = findSpan(count - 1, degree, u, knots);
    return { first: i - degree, d: dersBasisFuns(i, u, degree, order, knots) };
  };
  // One row: a sum of derivative terms [du, dv, coefficient].
  const row = (bu, bv, terms, rhs) => {
    const val = new Float64Array(bw);
    for (let a = 0; a <= degree; a++) {
      for (let b = 0; b <= degree; b++) {
        let x = 0;
        for (const [du, dv, c] of terms) x += c * bu.d[du][a] * bv.d[dv][b];
        val[a * count + b] = x;
      }
    }
    rows.push({ at: bu.first * count + bv.first, val, rhs });
  };

  // Heights in units of r, so the weights mean the same at every size.
  const sx = r / span[0], sy = r / span[1];
  const hScale = 1 / r;
  for (const g of data) {
    const [u, v] = toUV([g.U, g.V]);
    const bu = basisAt(u, knotsU, 2), bv = basisAt(v, knotsV, 2);
    const boost = g.end ? 10 : 1;
    const w0 = 30 * boost, w1 = 10 * boost, w2 = 1 * boost;
    row(bu, bv, [[0, 0, w0]], w0 * g.h * hScale);
    row(bu, bv, [[1, 0, w1 * sx]], w1 * g.hU);
    row(bu, bv, [[0, 1, w1 * sy]], w1 * g.hV);
    if (g.order >= 2) {
      row(bu, bv, [[2, 0, w2 * sx * sx]], w2 * g.hUU * r);
      row(bu, bv, [[1, 1, w2 * sx * sy]], w2 * g.hUV * r);
      row(bu, bv, [[0, 2, w2 * sy * sy]], w2 * g.hVV * r);
    }
  }
  // Third-derivative thin plate over the whole square. The square is a tensor
  // product, so each term is a Kronecker product of two one-dimensional Gram
  // matrices, entered as the product of their triangular factors.
  const fu = derivativeFactors(knotsU, degree, count), fv = derivativeFactors(knotsV, degree, count);
  const area = (span[0] / r) * (span[1] / r);
  const s3 = Math.sqrt(3);
  const plate = [[3, 0, sx ** 3], [2, 1, s3 * sx * sx * sy], [1, 2, s3 * sx * sy * sy], [0, 3, sy ** 3]];
  for (const [du, dv, scale] of plate) {
    const c = Math.sqrt(fair * area) * scale;
    for (const a of fu[du]) {
      for (const b of fv[dv]) {
        const val = new Float64Array(bw);
        for (let k = 0; k <= degree; k++) for (let l = 0; l <= degree; l++) val[k * count + l] = c * a.val[k] * b.val[l];
        rows.push({ at: a.at * count + b.at, val, rhs: 0 });
      }
    }
  }
  // The face a set of heights makes, or why it makes none.
  function faceOf(h) {
    const greville = (knots, i) => { let s = 0; for (let k = 1; k <= degree; k++) s += knots[i + k]; return s / degree; };
    const ctrlNet = [];
    for (let i = 0; i < count; i++) {
      const Ui = lo2[0] + span[0] * greville(knotsU, i);
      const rowPts = [];
      for (let j = 0; j < count; j++) {
        const Vj = lo2[1] + span[1] * greville(knotsV, j);
        const p = add(add(add(vertex, mul(e1, Ui)), mul(e2, Vj)), mul(n, h[i * count + j] / hScale));
        rowPts.push([p[0], p[1], p[2], 1]);
      }
      ctrlNet.push(rowPts);
    }
    const srf = { degU: degree, degV: degree, knotsU, knotsV, ctrlNet };
    let trimLoop = loopUV.map(toUV);
    let area2 = 0;
    for (let i = 0; i < trimLoop.length; i++) {
      const p = trimLoop[i], q = trimLoop[(i + 1) % trimLoop.length];
      area2 += p[0] * q[1] - q[0] * p[1];
    }
    if (area2 < 0) trimLoop = trimLoop.reverse();
    if (!trimLoopsValid([trimLoop]).ok) return { ok: false, reason: 'the corner outline crosses itself from this direction — lengthen the setback' };
    return { ok: true, face: { srf, trimLoop, trimHoles: [] }, frame: { e1, e2, vertex, lo: lo2, span } };
  }
  // Sides that meet as a dome can still be filled by a hollow height field: the
  // fairing term does not know the sign of the bend. Where the Hessian has a
  // positive eigenvalue (h grows along n, outward), a row asks for none in that
  // direction and the system is solved again.
  const loopXY = loopUV.map(toUV);
  let triangle = bandedTriangle(rows, N, bw);
  let h = backSubstitute(triangle, N, bw);
  if (!h) return { ok: false, reason: 'the corner system is singular — use fewer control points or a longer setback' };
  if (convex > 0 && !geometry.mixed && (!holdIf || holdIf(faceOf(h).face))) {
    const at = [];
    for (let i = 0; i <= convexSamples; i++) {
      for (let j = 0; j <= convexSamples; j++) {
        const u = i / convexSamples, v = j / convexSamples;
        if (inLoop(u, v, loopXY)) at.push([basisAt(u, knotsU, 2), basisAt(v, knotsV, 2)]);
      }
    }
    const second = [[2, 0, sx * sx], [1, 1, sx * sy], [0, 2, sy * sy]];
    const read = (bu, bv, du, dv) => {
      let x = 0;
      for (let a = 0; a <= degree; a++) for (let b = 0; b <= degree; b++) x += bu.d[du][a] * bv.d[dv][b] * h[(bu.first + a) * count + bv.first + b];
      return x;
    };
    for (let round = 0; round < convex; round++) {
      rows.length = 0;
      for (const [bu, bv] of at) {
        const [a, b, c] = second.map(([du, dv, k]) => k * read(bu, bv, du, dv));
        const top = (a + c) / 2 + Math.hypot((a - c) / 2, b);
        if (!(top > 1e-4)) continue;
        const angle = Math.atan2(2 * b, a - c) / 2, x = Math.cos(angle), y = Math.sin(angle);
        const w = convexWeight;
        row(bu, bv, [[2, 0, w * x * x * sx * sx], [1, 1, w * 2 * x * y * sx * sy], [0, 2, w * y * y * sy * sy]], 0);
      }
      if (!rows.length) break;
      triangle = bandedTriangle(triangleRows(triangle, N, bw).concat(rows), N, bw);
      const next = backSubstitute(triangle, N, bw);
      if (!next) break;
      h = next;
    }
  }
  return faceOf(h);

}

/* ------------------------------------------------------------------ meter */

// The height at (x, y) of the upper side of the convex hull of `points`
// ([x, y, h]): a simplex walk over triangles that hold (x, y), started on three
// points far below and outside everything.
function hullHeight(points, x, y, reach) {
  const floor = -1e3 * reach;
  let tri = [[x - 40 * reach, y - 20 * reach, floor], [x + 40 * reach, y - 20 * reach, floor], [x, y + 40 * reach, floor]];
  const area = (a, b, px, py) => (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
  const holds = (t) => {
    const det = area(t[0], t[1], t[2][0], t[2][1]), s = Math.sign(det);
    return Math.abs(det) > 1e-8 * reach * reach && [0, 1, 2].every((k) => area(t[k], t[(k + 1) % 3], x, y) * s >= -1e-12 * reach * reach);
  };
  for (let step = 0; ; step++) {
    const [a, b, c] = tri;
    const det = area(a, b, c[0], c[1]);
    const gx = ((b[2] - a[2]) * (c[1] - a[1]) - (c[2] - a[2]) * (b[1] - a[1])) / det;
    const gy = ((c[2] - a[2]) * (b[0] - a[0]) - (b[2] - a[2]) * (c[0] - a[0])) / det;
    let best = null, over = 1e-9 * reach;
    for (const q of points) {
      const d = q[2] - (a[2] + gx * (q[0] - a[0]) + gy * (q[1] - a[1]));
      if (d > over) { over = d; best = q; }
    }
    const here = a[2] + gx * (x - a[0]) + gy * (y - a[1]);
    if (!best || step >= 100) return here;
    const next = [0, 1, 2].map((k) => tri.map((p, i) => (i === k ? best : p))).find(holds);
    if (!next) return here;
    tri = next;
  }
}

/**
 * How deep the face hollows: the furthest any point inside its trim loop lies
 * below the convex hull of the face and its six sides, measured along n, in
 * units of the smallest radius. A dome reads zero.
 */
export function g2CornerDent(face, geometry, { samples = 40 } = {}) {
  const { n, vertex, sides } = geometry;
  const e1 = unit(cross(Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0], n));
  const e2 = cross(n, e1);
  const local = (p) => { const d = sub(p, vertex); return [dot(d, e1), dot(d, e2), dot(d, n)]; };
  const inside = [];
  for (let i = 0; i <= samples; i++) {
    for (let j = 0; j <= samples; j++) {
      const u = i / samples, v = j / samples;
      if (inLoop(u, v, face.trimLoop)) inside.push(local(surfacePoint(face.srf, u, v)));
    }
  }
  const points = inside.slice();
  for (const side of sides) for (let k = 0; k <= 32; k++) points.push(local(side.point(k / 32)));
  let depth = 0;
  for (const p of inside) depth = Math.max(depth, hullHeight(points, p[0], p[1], geometry.radiusMax) - p[2]);
  return depth / Math.min(...geometry.radii);
}

// Normal and second fundamental form of `srf` at (u, v), in the tangent frame
// (t1, t2) after projecting it into this surface's own tangent plane.
function formInFrame(srf, u, v, frame) {
  const d = surfaceDerivs2(srf, u, v);
  const N = unit(cross(d.Su, d.Sv));
  if (!N) return null;
  const t1 = unit(sub(frame, mul(N, dot(frame, N))));
  const t2 = cross(N, t1);
  const E = dot(d.Su, d.Su), F = dot(d.Su, d.Sv), G = dot(d.Sv, d.Sv), den = E * G - F * F;
  const coords = (t) => {
    const p = dot(t, d.Su), q = dot(t, d.Sv);
    return [(p * G - q * F) / den, (q * E - p * F) / den];
  };
  const L = dot(d.Suu, N), M = dot(d.Suv, N), P = dot(d.Svv, N);
  const x = coords(t1), y = coords(t2);
  const II = (s, t) => L * s[0] * t[0] + M * (s[0] * t[1] + s[1] * t[0]) + P * s[1] * t[1];
  return { N, t1, II: [II(x, x), II(x, y), II(y, y)] };
}

// `bulge` is how many times as hard as its own blends a corner may curve.
export const G2_CORNER_LIMITS = Object.freeze({ gap: 1e-4, normalDeg: 0.05, curvature: 0.01, dent: 0.005, bulge: 1.25 });

/**
 * Read one seam of a corner face against its neighbor, at `stations` even
 * stations and at insets of 1%, 0.1% and 0.01% from each end.
 *
 * Both surfaces are read at their own closest point to the seam point. `gap` is
 * in units of `r`, `normalDeg` the angle between normals, `curvature` r times
 * the largest difference of the three second-form components in one frame.
 */
export function measureG2Seam(patch, neighbor, seamPoint, { r, stations = 64, neighborUV = null } = {}) {
  const ts = [];
  for (let k = 0; k < stations; k++) ts.push({ t: (k + 0.5) / stations, inset: null });
  for (const inset of [1e-2, 1e-3, 1e-4]) ts.push({ t: inset, inset }, { t: 1 - inset, inset });
  const worst = { gap: 0, normalDeg: 0, curvature: 0 };
  const insets = { 0.01: 0, 0.001: 0, 0.0001: 0 };
  let at = 0, unmeasured = 0;
  for (const { t, inset } of ts) {
    const p = seamPoint(t);
    const a = closestPointOnSurface(patch, p);
    const b = neighborUV ? { u: neighborUV(t)[0], v: neighborUV(t)[1] } : closestPointOnSurface(neighbor, p);
    const Sa = surfacePoint(patch, a.u, a.v), Sb = surfacePoint(neighbor, b.u, b.v);
    const gap = len(sub(Sa, Sb)) / r;
    const db = surfaceDerivs2(neighbor, b.u, b.v);
    const fb = formInFrame(neighbor, b.u, b.v, db.Su);
    if (!fb) { unmeasured++; continue; }
    const fa = formInFrame(patch, a.u, a.v, fb.t1);
    if (!fa) { unmeasured++; continue; }
    let N = fa.N, II = fa.II;
    // Opposite parameterizations flip the normal, the second form with it, and t2.
    if (dot(N, fb.N) < 0) { N = mul(N, -1); II = [-II[0], II[1], -II[2]]; }
    const normalDeg = (Math.atan2(len(cross(N, fb.N)), dot(N, fb.N)) * 180) / Math.PI;
    const curvature = r * Math.max(...II.map((x, i) => Math.abs(x - fb.II[i])));
    worst.gap = Math.max(worst.gap, gap);
    worst.normalDeg = Math.max(worst.normalDeg, normalDeg);
    if (curvature > worst.curvature) { worst.curvature = curvature; at = t; }
    if (inset) insets[inset] = Math.max(insets[inset], curvature);
  }
  // A seam with no station read has no reading.
  if (unmeasured === ts.length) return { gap: null, normalDeg: null, curvature: null, insets: null, worstAt: null, unmeasured };
  return { ...worst, insets, worstAt: at, unmeasured };
}

/** Every seam of a solved corner, and the worst of each reading. */
export function measureG2Corner(face, geometry, opts = {}) {
  const r = geometry.radiusMax;
  const seams = geometry.sides.map((s) => ({
    kind: s.kind, order: s.order,
    ...measureG2Seam(face.srf, s.surface, s.point, { r, neighborUV: s.uvAt, ...opts }),
  }));
  const pick = (key, list) => Math.max(...list.map((s) => s[key]));
  const gap = pick('gap', seams), normalDeg = pick('normalDeg', seams);
  const curvature = pick('curvature', seams.filter((s) => s.order >= 2));
  const pass = seams.every((s) => s.unmeasured === 0) && gap <= G2_CORNER_LIMITS.gap && normalDeg <= G2_CORNER_LIMITS.normalDeg && curvature <= G2_CORNER_LIMITS.curvature;
  return { pass, gap, normalDeg, curvature, seams };
}

function inLoop(u, v, loop) {
  let inside = false;
  for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
    const a = loop[i], b = loop[j];
    if ((a[1] > v) !== (b[1] > v) && u < ((b[0] - a[0]) * (v - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}

// Setback, net size and knot grading, tried in order. Equal radii pass early; a
// small radius beside a large one wants a finer net, graded harder; sharp and
// wide corners want a shorter setback.
const LADDER = [[1, 28], [1, 32], [1, 36, 8], [0.5, 36], [0.25, 44], [0.5, 44]];
// Tried ahead of the ladder's finer nets once a face there curves too hard: the
// peak moves a great deal with the setback and net, and no one pair is best.
const LADDER_BULGE = [[1, 44], [0.5, 32]];
// A saddle curves least between blends that stop barely past their crossings.
const LADDER_MIXED = [[0.25, 44], [0.1, 52], [0.5, 36], [1, 36]];

/**
 * The sharpest principal curvature the three blends carry beside the corner,
 * times the largest radius: read off each blend surface over the strip that runs
 * from its end station a tenth of the way along. A circular blend reads r over
 * its own radius; a Smooth one about 1.36 times that.
 */
export function g2CornerBlendPeak(geometry, { samples = 64, strip = 0.1 } = {}) {
  let peak = 0;
  for (const side of geometry.sides) {
    if (side.kind !== 'fillet') continue;
    for (let k = 0; k <= samples; k++) {
      for (let j = 0; j <= 4; j++) {
        const c = surfaceCurvature(side.surface, k / samples, (strip * j) / 4);
        if (c.ok) peak = Math.max(peak, Math.abs(c.k1), Math.abs(c.k2));
      }
    }
  }
  return peak * geometry.radiusMax;
}

// The six orders of three edges.
const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
const R0 = 10;

/*
   A corner is the same shape wherever it stands, however it is turned or
   mirrored and at any size, so it is solved once in its own frame: the edges
   ordered by radius (widest first) and angle, the first along x, the second in the xy plane,
   the third above it, the largest radius R0. `map` takes that frame back.
*/
function canonicalCorner(spec) {
  const { vertex = [0, 0, 0], edges, radii, setback = null, length = null } = spec;
  const a = edges.map(unit);
  const rMax = Math.max(...radii);
  const snap = (x) => Math.round(x * 1e9) / 1e9 + 0;
  const back = Array.isArray(setback) ? setback : null;
  const flags = [spec.concave ?? false].flat();
  const unlike = flags.some((x) => !!x !== !!flags[0]) ? flags.map(Number) : null;
  const cuts = [spec.profile ?? 'smooth'].flat();
  const two = cuts.some((x) => x !== cuts[0]) ? cuts.map((x) => Number(x === 'smooth')) : null;
  let best = null;
  for (const o of ORDERS) {
    const [p, q, s] = o.map((i) => a[i]);
    const key = [
      ...o.map((i) => -snap(radii[i] / rMax)), snap(dot(p, q)), snap(dot(p, s)), snap(dot(q, s)),
      ...(back ? o.map((i) => back[i]) : []),
      ...(unlike ? o.map((i) => unlike[i]) : []),
      ...(two ? o.map((i) => two[i]) : []),
    ];
    let less = !best;
    for (let i = 0; !less && i < key.length; i++) {
      if (key[i] !== best.key[i]) { less = key[i] < best.key[i]; break; }
    }
    if (less) best = { key, order: o };
  }
  const { key, order } = best;
  const [p, q, s] = order.map((i) => a[i]);
  const f0 = p, f1 = unit(sub(q, mul(p, dot(q, p))));
  const det = dot(p, cross(q, s));
  const f2 = mul(cross(f0, f1), det < 0 ? -1 : 1);
  const [, , , pq, ps, qs] = key;
  const sq = Math.sqrt(1 - pq * pq);
  const y = (qs - pq * ps) / sq;
  const local = [[1, 0, 0], [pq, sq, 0], [ps, y, Math.sqrt(Math.max(0, 1 - ps * ps - y * y))]];
  const scale = rMax / R0;
  return {
    key,
    spec: {
      ...spec, vertex: [0, 0, 0], edges: local, radii: order.map((i) => (radii[i] / rMax) * R0),
      setback: back ? order.map((i) => back[i]) : setback, length: length == null ? null : length / scale,
      concave: unlike ? order.map((i) => !!unlike[i]) : false,
      profile: two ? order.map((i) => cuts[i]) : cuts[0],
    },
    mirrored: det < 0,
    map: (x) => [0, 1, 2].map((k) => vertex[k] + scale * (x[0] * f0[k] + x[1] * f1[k] + x[2] * f2[k])),
  };
}

// The canonical face in the caller's frame. `flip` reverses the u direction,
// which reverses the face normal.
function placeFace(face, map, flip) {
  const { srf, trimLoop } = face;
  let ctrlNet = srf.ctrlNet.map((row) => row.map((c) => [...map(c), c[3]]));
  let knotsU = [...srf.knotsU];
  let loop = trimLoop.map((p) => [p[0], p[1]]);
  if (flip) {
    ctrlNet = ctrlNet.reverse();
    knotsU = knotsU.map((k) => 1 - k).reverse();
    loop = loop.map(([u, v]) => [1 - u, v]).reverse();
  }
  return { srf: { degU: srf.degU, degV: srf.degV, knotsU, knotsV: [...srf.knotsV], ctrlNet }, trimLoop: loop, trimHoles: [] };
}

const solved = new Map();
const SOLVED_MAX = 64;

// One setback and net, tried. A rung is often on more than one ladder, so the
// answers are kept; `grade` only counts where the radii differ.
const tried = new Map();
function solveRung(spec, setback, count, grade, peakCap, solve) {
  const graded = spec.radii.some((x) => x !== spec.radii[0]) ? grade : null;
  const key = JSON.stringify([spec, setback, count, graded, peakCap, solve]);
  let hit = tried.get(key);
  if (hit) return hit;
  hit = judgeRung(spec, setback, count, grade, peakCap, solve);
  tried.set(key, hit);
  if (tried.size > 4 * SOLVED_MAX) tried.delete(tried.keys().next().value);
  return hit;
}

function judgeRung(spec, setback, count, grade, peakCap, solve) {
  const geometry = g2CornerGeometry({ ...spec, setback });
  if (!geometry.ok) return { ok: false, reason: geometry.reason, final: true };
  // The dome is held only on a face that already meets its seams and is not
  // far past the bulge limit: holding costs several solves and mends neither.
  const blend = g2CornerBlendPeak(geometry), cap = peakCap * blend;
  const holdIf = (face) => measureG2Corner(face, geometry).pass && g2CornerPeakCurvature(face, geometry.radiusMax).peak <= 3 * Math.max(1, blend);
  let built = g2CornerSolve(geometry, { grade, holdIf, ...solve, count });
  if (!built.ok) return { ok: false, reason: built.reason };
  let meter = measureG2Corner(built.face, geometry);
  // Where holding the dome costs the seams their G2, the unheld face may still pass.
  if (!meter.pass && solve.convex !== 0 && !geometry.mixed) {
    const free = g2CornerSolve(geometry, { grade, ...solve, count, convex: 0 });
    const read = free.ok ? measureG2Corner(free.face, geometry) : null;
    if (read?.pass) { built = free; meter = read; }
  }
  if (!meter.pass) {
    return { ok: false, reason: `the corner misses the G2 limits (curvature mismatch ${meter.curvature.toFixed(3)}, ${meter.normalDeg.toFixed(3)} degrees) — bring the three radii closer` };
  }
  let { peak } = g2CornerPeakCurvature(built.face, geometry.radiusMax);
  // A saddle, or a corner of two sections, peaks between the coarse samples by a
  // hundredth: near the limit it is read again three times as finely.
  const uneven = geometry.mixed || [spec.profile ?? 'smooth'].flat().some((x, _, all) => x !== all[0]);
  if (uneven && peak <= cap && peak > 0.97 * cap) peak = g2CornerPeakCurvature(built.face, geometry.radiusMax, 240).peak;
  if (!(peak <= cap)) return { ok: false, over: peak / blend };
  // A corner of unlike edges is a saddle: it has no dome to fall short of.
  const dent = geometry.mixed ? 0 : g2CornerDent(built.face, geometry);
  if (!(dent <= G2_CORNER_LIMITS.dent)) {
    return { ok: false, reason: `the corner would dent (${(dent * 100).toFixed(1)}% of the smallest radius, limit ${G2_CORNER_LIMITS.dent * 100}%) — bring the three radii closer` };
  }
  return { ok: true, face: built.face, meter, peak, blendPeak: blend, dent, setback, count };
}

function solveCanonical(spec, ladder, peakCap, solve) {
  let why = null, least = Infinity;
  const rungs = ladder.slice();
  for (let i = 0; i < rungs.length; i++) {
    const [setback, count, grade] = rungs[i];
    const hit = solveRung(spec, setback, count, grade, peakCap, solve);
    if (hit.ok || hit.final) return hit;
    if (hit.over === undefined) { why = hit.reason; continue; }
    least = Math.min(least, hit.over);
    // The further rungs go next, ahead of the ladder's own finer nets.
    if (ladder === LADDER && rungs.length === ladder.length) rungs.splice(i + 1, 0, ...LADDER_BULGE);
  }
  if (least === Infinity) return { ok: false, reason: why };
  const change = spec.radii.every((x) => x === spec.radii[0]) ? 'keep the standard corner' : 'bring the three radii closer';
  return { ok: false, reason: `the corner would bulge (${(Math.ceil(least * 100) / 100).toFixed(2)} times its blends' curvature, limit ${peakCap}) — ${change}` };
}

/* Corners no setback or net has closed, over dihedrals of 20 to 170 degrees,
   both profiles and radius ratios to 8:1: faces meeting under 39 degrees; up to
   45.5 degrees three equal rounds, whose every face curves past the bulge limit,
   or a round of half the largest radius or less on that sharp edge. Refused
   before any solve, which would spend some twenty seconds to say so. */
function tooSharp({ dihedral, radii }) {
  const rMax = Math.max(...radii);
  const equal = radii.every((r) => r > rMax * (1 - 1e-9));
  if (dihedral.some((deg) => deg < 39 || (equal && deg <= 45.5))) return 'the faces meet too sharply for a G2 corner — keep the standard corner';
  if (dihedral.some((deg, i) => deg <= 45.5 && radii[i] <= rMax / 2)) return 'the small radius sits on a sharp edge — bring the three radii closer';
  return null;
}

/**
 * A corner face that reads within the G2 limits on every seam without bulging or denting,
 * or a refusal. A `setback` in `spec` (one number, or one per edge) is kept and
 * only the net is refined. The face may curve `peakCap` times as hard as the
 * sharpest curvature measured on its three blends beside it, and no harder.
 *
 * `concave` marks the concave edges, one flag or one per edge. All three give
 * the same face with its normal reversed; a mix gives a saddle, whose reflex
 * face is the one the two like edges share.
 */
export function g2CornerPatch(spec, { ladder: given = null, peakCap = G2_CORNER_LIMITS.bulge, ...solve } = {}) {
  const concave = [spec?.concave ?? false].flat();
  const mixed = concave.some((x) => !!x !== !!concave[0]);
  const probe = g2CornerGeometry({ ...spec, setback: spec.setback ?? 1 });
  if (!probe.ok) return { ok: false, reason: probe.reason };
  // A caller trying its own ladder or solver settings is not held to the bound.
  const sharp = !given && peakCap === G2_CORNER_LIMITS.bulge && !Object.keys(solve).length ? tooSharp(probe) : null;
  if (sharp) return { ok: false, reason: sharp };
  const canon = canonicalCorner(spec);
  const ladder = given ?? (spec.setback == null ? (mixed ? LADDER_MIXED : LADDER)
    : [[24], [32], [36, 8], [44]].map(([count, grade]) => [canon.spec.setback, count, grade]));
  const key = JSON.stringify([canon.key, canon.spec.profile, canon.spec.setback, canon.spec.faceFill, canon.spec.length, ladder, peakCap, solve]);
  let hit = solved.get(key);
  const cached = !!hit;
  if (hit) solved.delete(key);
  else hit = solveCanonical(canon.spec, ladder, peakCap, solve);
  solved.set(key, hit);
  if (solved.size > SOLVED_MAX) solved.delete(solved.keys().next().value);
  if (!hit.ok) return { ok: false, reason: hit.reason };
  return {
    ...hit,
    cached,
    face: placeFace(hit.face, canon.map, canon.mirrored !== (!mixed && !!concave[0])),
    geometry: g2CornerGeometry({ ...spec, setback: spec.setback ?? hit.setback }),
  };
}

/**
 * The largest principal curvature inside the trimmed face, times r, and the
 * smallest (negative where the face saddles).
 */
export function g2CornerPeakCurvature(face, r, samples = 80) {
  let peak = 0, least = 0;
  for (let i = 0; i <= samples; i++) {
    for (let j = 0; j <= samples; j++) {
      const u = i / samples, v = j / samples;
      if (!inLoop(u, v, face.trimLoop)) continue;
      const d = surfaceDerivs2(face.srf, u, v);
      let N = unit(cross(d.Su, d.Sv));
      const E = dot(d.Su, d.Su), F = dot(d.Su, d.Sv), G = dot(d.Sv, d.Sv);
      // Sign the curvature positive where the face is convex toward its normal's back.
      const L = -dot(d.Suu, N), M = -dot(d.Suv, N), P = -dot(d.Svv, N);
      const den = E * G - F * F;
      const H = (E * P - 2 * F * M + G * L) / (2 * den), K = (L * P - M * M) / den;
      const s = Math.sqrt(Math.max(0, H * H - K));
      peak = Math.max(peak, r * Math.max(Math.abs(H + s), Math.abs(H - s)));
      least = Math.min(least, r * (H - s));
    }
  }
  return { peak, least };
}

/**
 * `g2CornerPatch` as plain data, so it can cross a worker boundary: the face,
 * how far along each edge its blend stops, and the control points of the three
 * curves on the flat faces — curve i on the face of edges i and i+1, running
 * from blend i to blend i+1.
 */
export function g2CornerPlain(spec) {
  const built = g2CornerPatch(spec);
  if (!built.ok) return { ok: false, reason: built.reason };
  return {
    ok: true,
    face: built.face,
    ends: built.geometry.ends.slice(),
    curves: built.geometry.sides.filter((s) => s.kind === 'face').map((s) => s.curve.ctrlPts.map((p) => [p[0], p[1], p[2]])),
  };
}
