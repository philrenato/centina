// The corner where two equal rounds roll on round a third. Three straight edges meet, the third
// square to the face the other two share. The pair's ball, reaching the third's rounding cylinder,
// keeps touching both it and the shared face as it turns about the cylinder's axis, so the piece
// is a torus, exact and tangent to all four neighbors.
//   · all three edges of one convexity, the third larger: the ball runs inside the cylinder,
//     major radius R - r;
//   · the third of unlike convexity (an inside upright under a rim, a boss upright over its
//     foot), at any radii: the ball runs outside it, major radius R + r.
import { revolve } from './primitives.mjs';

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));

/** vertex: where the three edges meet. a, b: unit directions of the paired edges away from it; d: of the third.
 *  R: the third edge's radius; r: the pair's. mixed: the third is of unlike convexity. Null where the
 *  paired edges are parallel, or the ball does not fit inside the cylinder of a same-convexity corner. */
export function torusCornerPlan({ vertex, a, b, d, R, r, mixed }) {
  const phi = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  if (!(phi > 1e-3 && phi < Math.PI - 1e-3) || !(r > 0 && R > 0) || (!mixed && !(R > r))) return null;
  const side = mixed ? 1 : -1, back = R / Math.tan(phi / 2);
  const centre = add(vertex, mul(norm(add(a, b)), R / Math.sin(phi / 2)));
  const out = norm(sub(add(vertex, mul(a, back)), centre)), outB = norm(sub(add(vertex, mul(b, back)), centre));
  const axis = dot(cross(out, outB), d) > 0 ? d : mul(d, -1);
  return { R, r, side, phi, back, d, centre, out, outB, axis, sweep: Math.PI - phi };
}

/** The piece itself: the quarter circle from the shared face to the third's cylinder, turned about its axis. */
export function torusCornerSurface(plan) {
  const { centre, d, out, axis, R, r, side, sweep } = plan;
  const ring = add(add(centre, mul(out, R + side * r)), mul(d, r));
  const at = (x, z) => add(add(ring, mul(out, -side * x * r)), mul(d, -z * r));
  const ctrlPts = [[0, 1, 1], [1, 1, Math.SQRT1_2], [1, 0, 1]].map(([x, z, k]) => [...at(x, z), k]);
  return revolve({ degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrlPts }, centre, axis, 0, sweep);
}

/** The arc the piece leaves on the shared face, t from the first paired edge to the second. */
export function torusCornerArc(plan, t) {
  const { centre, out, axis, R, r, side, sweep } = plan, q = sweep * t;
  return add(centre, mul(add(mul(out, Math.cos(q)), mul(cross(axis, out), Math.sin(q))), R + side * r));
}
