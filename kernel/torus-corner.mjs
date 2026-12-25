// The corner where two equal rounds roll on round a third. Three straight edges meet, the third
// square to the face the other two share. The pair's ball, reaching the third's rounding cylinder,
// keeps touching both it and the shared face as it turns about the cylinder's axis, so the piece
// is a torus, exact and tangent to all four neighbors.
//   · all three edges of one convexity, the third larger: the ball runs inside the cylinder,
//     major radius R - r;
//   · the third of unlike convexity (an inside upright under a rim, a boss upright over its
//     foot), at any radii: the ball runs outside it, major radius R + r.
// Where the pair's radii differ the ball grows from one to the other as it turns, and the piece
// is the canal surface of that ball: still tangent to the shared face and the cylinder all
// along, and, the radius being stationary at both ends, tangent to both rounds it joins.
import { revolve } from './primitives.mjs';

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));

// spans of the cubic that carries a changing radius: within 1e-6 of a unit radius change
const CANAL_SPANS = 24;

/** vertex: where the three edges meet. a, b: unit directions of the paired edges away from it; d: of the third.
 *  R: the third edge's radius; r: the pair's at a, rb at b. mixed: the third is of unlike convexity. Null
 *  where the paired edges are parallel, or the ball does not fit inside the cylinder of a same-convexity corner. */
export function torusCornerPlan({ vertex, a, b, d, R, r, rb = r, mixed }) {
  const phi = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  if (!(phi > 1e-3 && phi < Math.PI - 1e-3) || !(r > 0 && rb > 0 && R > 0) || (!mixed && !(R > Math.max(r, rb)))) return null;
  const side = mixed ? 1 : -1, back = R / Math.tan(phi / 2);
  const centre = add(vertex, mul(norm(add(a, b)), R / Math.sin(phi / 2)));
  const out = norm(sub(add(vertex, mul(a, back)), centre)), outB = norm(sub(add(vertex, mul(b, back)), centre));
  const axis = dot(cross(out, outB), d) > 0 ? d : mul(d, -1);
  return { R, r, rb, side, phi, back, d, centre, out, outB, axis, sweep: Math.PI - phi };
}

const even = (plan) => Math.abs(plan.rb - plan.r) <= 1e-12 * Math.max(plan.r, plan.rb);
// the ball's radius and its rate over t in [0, 1]; the rate is zero at both ends
const ball = ({ r, rb }, t) => [r + (rb - r) * t * t * (3 - 2 * t), (rb - r) * 6 * t * (1 - t)];
// the unit radial at t and its derivative
const radial = ({ out, axis, sweep }, t) => {
  const q = sweep * t, side = cross(axis, out);
  return [add(mul(out, Math.cos(q)), mul(side, Math.sin(q))), mul(sub(mul(side, Math.cos(q)), mul(out, Math.sin(q))), sweep)];
};

/** The ball's radius where `point` stands round the third edge's cylinder. */
export function torusCornerRadius(plan, point) {
  const { centre, out, axis, sweep } = plan, v = sub(point, centre);
  const q = Math.atan2(dot(v, cross(axis, out)), dot(v, out));
  return ball(plan, Math.max(0, Math.min(1, q / sweep)))[0];
}

/* The characteristic circle of the moving ball at t, from the shared face to the cylinder, as
   a rational quadratic in homogeneous points. Both contact points satisfy (X-C).C' = -r r'
   exactly, so the piece meets face and cylinder along its borders. */
function canalSection(plan, t) {
  const { centre, d, R, side } = plan, [r, dr] = ball(plan, t), [u, du] = radial(plan, t);
  const c = add(add(centre, mul(u, R + side * r)), mul(d, r));
  const dc = add(add(mul(du, R + side * r), mul(u, side * dr)), mul(d, dr));
  const onFace = sub(c, mul(d, r)), onCyl = sub(c, mul(u, side * r));
  const m = sub(c, mul(dc, r * dr / dot(dc, dc)));
  const e1 = sub(onFace, m), e2 = sub(onCyl, m), rho2 = dot(e1, e1), c12 = dot(e1, e2);
  const mid = add(m, mul(add(e1, e2), rho2 / (rho2 + c12)));
  const w = Math.sqrt((1 + c12 / rho2) / 2);
  return [[...onFace, 1], [...mul(mid, w), w], [...onCyl, 1]];
}

/* Piecewise cubic Hermite through the sections, on homogeneous points: exact at every station,
   C1 between them and tangent to the exact surface at both ends. */
function canalSurface(plan) {
  const n = CANAL_SPANS, h = 1 / n, e = 1e-6;
  const at = [], rate = [];
  for (let i = 0; i <= n; i++) {
    at.push(canalSection(plan, i * h));
    const lo = canalSection(plan, i * h - e), hi = canalSection(plan, i * h + e);
    rate.push(hi.map((p, k) => p.map((x, j) => (x - lo[k][j]) / (2 * e))));
  }
  const rows = [0, 1, 2].map((k) => {
    const lead = (i, s) => at[i][k].map((x, j) => x + s * h / 3 * rate[i][k][j]);
    const row = [at[0][k], lead(0, 1)];
    for (let i = 1; i < n; i++) row.push(lead(i, -1), lead(i, 1));
    row.push(lead(n, -1), at[n][k]);
    return row.map(([x, y, z, w]) => [x / w, y / w, z / w, w]);
  });
  const knotsV = [0, 0, 0, 0];
  for (let i = 1; i < n; i++) knotsV.push(i * h, i * h);
  knotsV.push(1, 1, 1, 1);
  return { degU: 2, knotsU: [0, 0, 0, 1, 1, 1], degV: 3, knotsV, ctrlNet: rows };
}

/** The piece itself: the quarter circle from the shared face to the third's cylinder, turned about its axis. */
export function torusCornerSurface(plan) {
  if (!even(plan)) return canalSurface(plan);
  const { centre, d, out, axis, R, r, side, sweep } = plan;
  const ring = add(add(centre, mul(out, R + side * r)), mul(d, r));
  const at = (x, z) => add(add(ring, mul(out, -side * x * r)), mul(d, -z * r));
  const ctrlPts = [[0, 1, 1], [1, 1, Math.SQRT1_2], [1, 0, 1]].map(([x, z, k]) => [...at(x, z), k]);
  return revolve({ degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrlPts }, centre, axis, 0, sweep);
}

/** The arc the piece leaves on the shared face, t from the first paired edge to the second. */
export function torusCornerArc(plan, t) {
  const { centre, R, side } = plan;
  return add(centre, mul(radial(plan, t)[0], R + side * ball(plan, t)[0]));
}
