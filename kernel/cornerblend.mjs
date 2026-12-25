// Corner blend — closing a valence-3 corner whose three edges have different
// fillet radii.
//
// When the three radii are equal there is a ball tangent to all three faces,
// every blend's end arc is a great circle on it, and the corner closes as a
// spherical triangle that needs no fitting at all (see filletCornerPatch in the
// app). That construction has no answer when the radii differ: no single sphere
// is tangent to three faces at three different distances, and on an orthogonal
// corner the two adjacent blends leave a gap of |r1 - r2| * sqrt(2).
//
// What replaces it has to be built from what the three blends leave
// behind, so this module starts there — with the corners of the region to be
// filled, which have a closed form, and the curves that bound it.
//
// With unequal radii the blends do not end on a plane, which the equal-radius
// case hides. A blend along one edge is a tube about that edge;
// with equal radii it stops at a plane perpendicular to itself and its end is a
// circle. With unequal radii its two tangency curves have to stop at different
// distances from the corner — one where it meets its neighbor on one shared
// face, the other where it meets a different neighbor on the other — so its
// end is a skew curve across the tube, not a planar section.

import { networkCorrectionSurface } from './loft.mjs';

const EPS = 1e-12;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
function norm(a) { const L = len(a); return L > EPS ? [a[0] / L, a[1] / L, a[2] / L] : null; }

/* Convex and concave edges share one setback, and the signed formula does not.

   phi is the interior dihedral — the angle measured through the material. A
   convex edge has phi < pi, a concave one phi > pi. The blend's rolling ball
   does not care which: it rolls in whichever of the two wedges at the edge is
   convex, which is the material for a convex edge and the void for a concave
   one, and that wedge always subtends

       psi = phi        (convex)          psi = 2*pi - phi   (concave)

   i.e. psi = the angle between the two co-normals, which is what an unsigned
   `acos(dot(cA, cB))` returns and is never more than pi. A ball of radius r
   inscribed in a wedge of angle psi touches each face at r/tan(psi/2) from the
   edge, so

       setback = r / tan(psi/2) = r / |tan(phi/2)|

   and it is positive along the co-normal in both cases, because the co-normal
   points into the face and the tangency is on the face.

   The unsigned value is the geometry. Writing r/tan(phi/2) makes tan negative
   for every concave edge, which flips the setback and puts the tangency line
   on the far side of the edge — off the face the ball touches, by twice the
   setback. The magnitude is right at every radius, so nothing downstream
   detects it until the corner lands outside the material.

   The consequence for everything below: a corner of the patch depends on phi
   only through psi, so the crossings are blind to convexity. An all-concave
   corner and the convex corner on the same three face planes return the same
   three points — they are point-set complements of one another, the rolling
   balls run in the same wedges, and the blend tubes are congruent. Which side
   the material is on lives in the boundary curves and normals a caller hands to
   the patch, not here. */
function wedgeAngle(phi) { return phi <= Math.PI ? phi : 2 * Math.PI - phi; }
function setbackFor(radius, phi) { return radius / Math.tan(wedgeAngle(phi) / 2); }

/* Below this the setback is under 1e-9 of the radius: the two tangency lines
   and the edge are one line, and there is no corner region to build. */
const FLAT_TOL = 2e-9;

function dihedralOutOfRange(phi) {
  if (!Number.isFinite(phi) || !(phi > 0) || !(phi < 2 * Math.PI)) return true;
  return Math.abs(phi - Math.PI) < FLAT_TOL;
}
const DIHEDRAL_RANGE_NOTE = 'an interior dihedral runs (0, pi) convex or (pi, 2*pi) concave; pi itself is two faces meeting flat, with no edge to blend';

/** Where a blend's tangency curve runs on one of its two faces.
 *
 *  A rolling ball of radius r along an edge touches each adjacent face along a
 *  line offset from the edge by the setback r/|tan(phi/2)|, measured into that
 *  face along its co-normal. On a face shared by two filleted edges there are
 *  two such lines, one per edge, and where they cross is a corner of the region
 *  the corner patch has to fill. That crossing is the closed form this module
 *  is built on — it needs no solver and it is exact.
 *
 *  A radius that VARIES along the edge tilts the line: `slope` is dr/ds, the
 *  change of radius per unit length walked along `edgeDir` away from
 *  `edgePoint`, and the setback grows by slope/|tan(phi/2)| per unit along the
 *  edge. Read as parallel, a ramped edge's line misses its true crossing with a
 *  neighbour by that growth times the neighbour's own setback.
 */
export function tangencyLineOnFace({ edgePoint, edgeDir, coNormal, radius, phi, slope = 0 }) {
  const d = norm(edgeDir), c = norm(coNormal);
  if (!d || !c) return { ok: false, reason: 'an edge direction or co-normal has no direction' };
  if (!(radius > 0)) return { ok: false, reason: 'radius must be positive' };
  if (dihedralOutOfRange(phi)) {
    return { ok: false, reason: `the dihedral angle is out of range; got phi=${phi} — ${DIHEDRAL_RANGE_NOTE}` };
  }
  if (!Number.isFinite(slope)) return { ok: false, reason: 'the radius slope along the edge is not a number' };
  const setback = setbackFor(radius, phi);
  const along = slope ? norm(add(d, mul(c, slope / Math.tan(wedgeAngle(phi) / 2)))) : d;
  return { ok: true, point: add(edgePoint, mul(c, setback)), dir: along, setback, wedge: wedgeAngle(phi) };
}

/** The corner of the patch on a face shared by two filleted edges: where those
 *  two edges' tangency lines cross on that face.
 *
 *  Refuses a near-parallel crossing rather than returning a distant point.
 *  Two lines that nearly agree in direction meet a very long way off, and the
 *  answer is numerically meaningless well before it is geometrically wrong —
 *  which reads downstream as a corner patch stretched across the model.
 */
export function tangencyCrossing(lineA, lineB, opts = {}) {
  const minAngle = opts.minAngleRad ?? (1 * Math.PI / 180);
  const { point: pA, dir: dA } = lineA, { point: pB, dir: dB } = lineB;
  const cosT = Math.abs(dot(dA, dB));
  if (cosT > Math.cos(minAngle)) {
    return { ok: false, reason: 'the two tangency lines on this face are within a degree of parallel — where they cross is not a usable point' };
  }
  // Least-squares crossing of two lines: exact where they intersect, and the
  // midpoint of the shortest connecting segment where float has moved them
  // apart. The residual is reported, so a caller can refuse a pair that does
  // not meet rather than be handed their near-miss.
  const w0 = sub(pA, pB);
  const a = dot(dA, dA), b = dot(dA, dB), c = dot(dB, dB);
  const d = dot(dA, w0), e = dot(dB, w0);
  const den = a * c - b * b;
  if (!(Math.abs(den) > EPS)) return { ok: false, reason: 'the two tangency lines are degenerate' };
  const sA = (b * e - c * d) / den, sB = (a * e - b * d) / den;
  const qA = add(pA, mul(dA, sA)), qB = add(pB, mul(dB, sB));
  const gap = len(sub(qA, qB));
  return { ok: true, point: mul(add(qA, qB), 0.5), gap, tA: sA, tB: sB };
}

/** The three corners of a valence-3 corner patch, from the three edges'
 *  radii and the three faces they share.
 *
 *  `edges` is three records in cyclic order; each names its direction away from
 *  the vertex, its radius, and its two co-normals — one into each adjacent
 *  face — together with the dihedral there. Faces are identified by index so
 *  the two edges sharing a face can be paired without geometry matching.
 *
 *  Any mix of convex and concave edges is allowed, because this construction
 *  never asks for a ball tangent to all three faces.
 *  There is none at a mixed corner: such a ball would have to sit inside the
 *  material for the convex edges and outside it for the concave ones at the
 *  same time, which is why the rounding of a convex edge and the filleting of a
 *  concave one are different operations (Rossignac & Requicha, "Offsetting
 *  operations in solid modeling", CAGD 3(2):129-148, 1986), and
 *  why a spherical corner exists only where the three concavities agree. What
 *  is crossed here is the blends' own tangency lines, each of which needs only
 *  its own edge's rolling ball, so the mixed corner has three of them and no
 *  need of a fourth.
 *
 *  Two facts about a mixed corner follow, and both hold at every radius:
 *
 *  · At a face shared by two edges of unlike convexity the two blends roll on
 *    opposite sides of that face, so their axes are exactly rA + rB apart at
 *    the point over the crossing and nowhere closer. The tubes are externally
 *    tangent there — they touch at the crossing and do not overlap, where two
 *    edges of like convexity give tubes that interpenetrate and have to be
 *    trimmed against each other. Either way the crossing is the corner.
 *  · At every crossing, convex or concave or mixed, both adjacent blends are
 *    tangent to the shared face along their own tangency lines, so the corner
 *    lies on both tubes and the patch's tangent plane there is the face plane.
 *
 *  What a mixed corner does not come with is a guarantee that one patch can
 *  span the triangle: pushing the crossing on the third face behind the vertex
 *  makes the triangle long and thin whenever the convex edge's radius is small
 *  against the concave ones. That is the same limit `cornerPatchFolds`
 *  checks for convex corners, with the same measure, and it is a
 *  question about the triangle rather than about the convexities.
 */
export function cornerPatchCorners(vertex, edges, opts = {}) {
  if (!Array.isArray(edges) || edges.length !== 3) {
    return { ok: false, reason: `a valence-3 corner needs exactly three edges; got ${edges ? edges.length : 0}` };
  }
  const lines = [];
  for (let i = 0; i < 3; i++) {
    const e = edges[i];
    for (const side of ['a', 'b']) {
      const c = side === 'a' ? e.coNormalA : e.coNormalB;
      const face = side === 'a' ? e.faceA : e.faceB;
      const L = tangencyLineOnFace({ edgePoint: vertex, edgeDir: e.dir, coNormal: c, radius: e.radius, phi: e.phi, slope: e.slope || 0 });
      if (!L.ok) return { ok: false, reason: `edge ${i}: ${L.reason}` };
      lines.push({ edge: i, face, ...L });
    }
  }
  // Pair the lines by the face they lie on. Each face carries exactly two.
  const byFace = new Map();
  for (const L of lines) {
    if (!byFace.has(L.face)) byFace.set(L.face, []);
    byFace.get(L.face).push(L);
  }
  if (byFace.size !== 3) {
    return { ok: false, reason: `three edges at a corner touch three faces; these name ${byFace.size}` };
  }
  const corners = [];
  for (const [face, pair] of byFace) {
    if (pair.length !== 2) return { ok: false, reason: `face ${face} carries ${pair.length} tangency line(s) at this corner, not two` };
    const x = tangencyCrossing(pair[0], pair[1], opts);
    if (!x.ok) return { ok: false, reason: `face ${face}: ${x.reason}` };
    corners.push({ face, point: x.point, edges: [pair[0].edge, pair[1].edge], gap: x.gap, tA: x.tA, tB: x.tB });
  }
  const worstGap = corners.reduce((m, c) => Math.max(m, c.gap), 0);
  /* The gap is refused on, not only reported. Swapped face labels on one
     edge, or a co-normal half a degree out of its face (as measured geometry
     gives), produce corners that lie on neither of the lines that made them.
     The gap is the distance between two lines that are supposed to meet, so
     anything above the tolerance means they do not, and there is no corner
     there to build. */
  const gapTol = opts.gapTolerance ?? 1e-6;
  const scale = Math.max(...edges.map((e) => e.radius), 1);
  if (worstGap > gapTol * scale) {
    const bad = corners.filter((c) => c.gap > gapTol * scale).map((c) => c.face);
    return { ok: false, reason: `the two tangency lines on face(s) ${bad.join(', ')} do not meet — they pass ${worstGap.toExponential(3)} apart, so there is no crossing to put a corner at. Check that each edge's co-normals and dihedral describe the same faces.`, worstGap, corners };
  }
  /* A gap of zero is not proof the input agrees with itself. Two lines
     can intersect while the geometry that produced them is
     inconsistent: give an orthogonal corner a dihedral of 60 degrees on one
     edge and both its lines still lie in their faces, so they cross exactly —
     at a corner 3.7 units from the right one, with a residual of zero. The
     dihedral and the co-normals are two descriptions of the same wedge, so
     they are required to agree: dot(coNormalA, coNormalB) = cos(psi), with psi
     the wedge angle the setback is taken from.

     That is all they can say. `acos` returns [0, pi], so two co-normals
     90 degrees apart are equally consistent with a 90-degree convex edge and a
     270-degree concave one. The two are indistinguishable from an
     edge direction and two in-face directions — nothing in this input names
     which side the material is on — so phi's half of the range is a declaration
     the co-normals cannot corroborate. It costs nothing here, because the
     crossings do not depend on it; a caller that needs the material side reads
     phi itself. */
  for (let i = 0; i < 3; i++) {
    const e = edges[i];
    const cA = norm(e.coNormalA), cB = norm(e.coNormalB);
    if (!cA || !cB) continue;
    const implied = Math.acos(Math.max(-1, Math.min(1, dot(cA, cB))));
    const psi = wedgeAngle(e.phi);
    if (Math.abs(implied - psi) > (opts.phiTolerance ?? 1e-6)) {
      return { ok: false, reason: `edge ${i}: its co-normals are ${(implied * 180 / Math.PI).toFixed(4)} degrees apart while its dihedral says ${(psi * 180 / Math.PI).toFixed(4)} (an interior angle of ${(e.phi * 180 / Math.PI).toFixed(4)}) — the two describe the same wedge and disagree, so the setback is being measured from a face the co-normal is not on` };
    }
  }
  return { ok: true, corners, worstGap };
}

/* Where a blend stops when its neighbors disagree — the approximate form.

   With equal radii a blend ends on a plane perpendicular to itself. With
   unequal radii its two tangency curves stop at different distances from the
   vertex, so its end runs skew across the tube.

   This is not the curve `blendEndPlane` cuts. A plane through the two
   corners meets the tube in a conic, whose trace in (u, v) is a sinusoid and
   not a line — on an ordinary corner the two differ by far more than a weld
   tolerance. Trimming the face with this loop while taking
   the corner patch's boundary from the plane leaves a sliver along every
   corner.

   `blendEndTrimLoopFromPlane` below is the one that agrees with the patch.
   This is for a caller that wants the straight-line approximation, and is
   named so it cannot be reached by accident.

   u runs across the section, from the tangency on one face to the tangency on
   the other; v runs along the spine. */
export function blendEndTrimLoopApprox({ vStartAtU0, vStartAtU1, vEndAtU0, vEndAtU1, uMin = 0, uMax = 1 }) {
  const vs = [vStartAtU0, vStartAtU1, vEndAtU0, vEndAtU1];
  if (!vs.every((v) => Number.isFinite(v))) return { ok: false, reason: 'a blend end parameter is not a number' };
  if (!(vEndAtU0 > vStartAtU0) || !(vEndAtU1 > vStartAtU1)) {
    return { ok: false, reason: 'the blend ends before it starts on at least one side — the two corners have eaten the whole edge' };
  }
  return {
    ok: true,
    loop: [[uMin, vStartAtU0], [uMax, vStartAtU1], [uMax, vEndAtU1], [uMin, vEndAtU0]],
  };
}

/* The corner patch itself — Nielson's side-vertex interpolant over the
   triangle bounded by the three blend end curves.

   For each corner V_i, a ray from V_i through the evaluation point meets the
   opposite boundary at a single parameter, and interpolating along that ray
   gives a surface that reproduces that one boundary exactly. Blending the three
   with weights that vanish on the other two sides makes all three exact at
   once. The weights are (b_j*b_k)^2: on side i both other barycentric
   coordinates are non-zero and the two rival weights carry a factor of b_i = 0,
   so the sum collapses to that side's own interpolant.

   The three corners are 0/0 and have to be handled explicitly. Every weight carries a
   factor that vanishes at a vertex, so the blend is undefined there and float
   noise decides it otherwise. The corner value is known exactly — it is the
   vertex — so it is returned outright rather than approached.

   G0 by construction, which is what watertightness needs. Tangent continuity
   across the three boundaries is a further condition on the ray interpolant:
   with the optional `tangent` input, each ray is a cubic Hermite carrying the
   adjacent blend's cross-boundary derivative rather than a straight line.
*/
/* The cross-tangent magnitude is 1/4 of the ray, a measured value.
   It sets how far the Hermite reaches before the vertex takes over, so it
   controls interior shape and not the tangent plane — tangency is exact at
   every value.

   What it does control is folding. At full ray length the patch folds once the
   radii differ by about 3:1; at a quarter it is clean through 5:1 and beyond,
   and only isolated reversals appear past 8:1 — where the corner region is
   geometrically extreme anyway. Chosen by sweeping radius ratios. */
const CORNER_TANGENT_SCALE = 0.25;
export function sideVertexPatch({ corners, boundary, tangent, tangentScale = CORNER_TANGENT_SCALE }) {
  if (!Array.isArray(corners) || corners.length !== 3) return { ok: false, reason: 'a triangular patch needs exactly three corners' };
  if (!Array.isArray(boundary) || boundary.length !== 3) return { ok: false, reason: 'a triangular patch needs exactly three boundary curves' };
  for (let i = 0; i < 3; i++) if (typeof boundary[i] !== 'function') return { ok: false, reason: `boundary ${i} is not an evaluable curve` };
  /* Without a cross-boundary tangent this is G0 only. A straight ray
     from the vertex to the boundary carries no information about how the
     neighboring surface leaves that boundary, so the patch meets it at
     whatever angle the geometry gives — tens of degrees on an unequal-radius
     corner, which is a visible crease.

     `tangent[i](s)` supplies the direction the adjacent blend leaves boundary i
     at parameter s. With it, each ray becomes a cubic Hermite whose derivative
     at the boundary end is that direction; the (b_j*b_k)^2 weights make the
     blend reduce to that ray to first order on the boundary, so the patch's
     tangent plane there is spanned by the boundary tangent and this vector —
     which is the adjacent blend's tangent plane exactly.

     The vector only has to lie in that plane and point inward: its magnitude
     and any component along the boundary change the interior shape, not the
     tangent plane. It is rescaled to the ray length here so a caller does not
     have to guess a magnitude, and flipped if it points the wrong way, because
     a reversed cross-tangent everts the patch without any other failure. */
  const hasTangent = Array.isArray(tangent) && tangent.length === 3 && tangent.every((t) => typeof t === 'function');
  /* The orientation is decided once per side, not once per sample; per-sample
     flipping folds the patch past a radius ratio of about 2.5:1.

     The cross-tangent field is already smooth: it is the blend's normal crossed
     with the boundary tangent, and both of those vary smoothly along the
     boundary. Flipping it per sample to point at the opposite vertex injects a
     discontinuity the field never had — on an asymmetric triangle the chord to
     that vertex swings past perpendicular partway along, the test changes its
     answer there, and the ray family reverses mid-boundary.

     One decision per side, then applied to the whole side. */
  const sideSign = new Array(3).fill(1);
  const sideNote = [];
  if (hasTangent) {
    for (let i = 0; i < 3; i++) {
      /* Polled across the side rather than decided at the midpoint alone. A
         single mid-side sample is stable for an ordinary boundary and
         arbitrary for one where the chord to the opposite vertex swings past
         perpendicular — the mid sample then sits on a knife edge where an
         input difference of 1e-9 everts that whole side. */
      let plus = 0, minus = 0, weakest = Infinity;
      for (let k = 1; k < 8; k++) {
        const s2 = k / 8;
        const dm = norm(tangent[i](s2));
        if (!dm) continue;
        const chord = sub(corners[i], boundary[i](s2));
        const L = len(chord);
        if (!(L > 0)) continue;
        const proj = dot(dm, chord) / L;
        if (proj >= 0) plus += 1; else minus += 1;
        weakest = Math.min(weakest, Math.abs(proj));
      }
      if (plus === 0 && minus === 0) { sideNote.push(`side ${i}: no usable cross-tangent anywhere along it`); continue; }
      /* A split vote is not itself a refusal. The chord to the opposite vertex
         swings past perpendicular on an asymmetric triangle, so the test
         disagrees with itself along the side without the resulting patch
         being wrong. The majority is taken. Whether the patch is sound is
         `cornerPatchFolds`'s question, asked separately. */
      sideSign[i] = plus >= minus ? 1 : -1;
      void weakest;
    }
  }
  if (sideNote.length) return { ok: false, reason: sideNote.join('; ') };
  // boundary[i](s) runs from corners[(i+1)%3] at s=0 to corners[(i+2)%3] at
  // s=1 — the side opposite corner i, which is what the ray from corner i hits.
  const evaluate = (b0, b1, b2) => {
    /* Off-simplex input returns null. b_i is the Hermite's own parameter, so
       coordinates that do not sum to one — or that are negative — put it
       outside the curve it was built from and the point returned means
       nothing. A drift of a few ulps is accepted; gross denormalization is a
       caller bug. */
    if (!Number.isFinite(b0) || !Number.isFinite(b1) || !Number.isFinite(b2)) return null;
    if (Math.abs(b0 + b1 + b2 - 1) > 1e-6) return null;
    if (b0 < -1e-9 || b1 < -1e-9 || b2 < -1e-9) return null;
    const b = [b0, b1, b2];
    // A vertex: every weight is zero and the answer is not a limit, it is known.
    for (let i = 0; i < 3; i++) if (b[i] >= 1 - 1e-12) return corners[i].slice();
    let acc = [0, 0, 0], wsum = 0;
    for (let i = 0; i < 3; i++) {
      const j = (i + 1) % 3, k = (i + 2) % 3;
      const denom = b[j] + b[k];
      if (!(denom > 1e-15)) continue; // on the ray through the opposite vertex
      const s = b[k] / denom;              // where the ray from V_i lands on side i
      const Q = boundary[i](s);
      let P;
      if (!hasTangent) {
        P = [
          b[i] * corners[i][0] + (1 - b[i]) * Q[0],
          b[i] * corners[i][1] + (1 - b[i]) * Q[1],
          b[i] * corners[i][2] + (1 - b[i]) * Q[2],
        ];
      } else {
        // Cubic Hermite along the ray, with rho = b_i running 0 (boundary) to
        // 1 (vertex). Position and cross-derivative are pinned at the boundary
        // end; the vertex end takes the chord, which constrains nothing there.
        const chord = sub(corners[i], Q);
        const L = len(chord);
        let D = tangent[i](s);
        const dn = norm(D);
        if (!dn || !(L > 0)) {
          P = [b[i] * corners[i][0] + (1 - b[i]) * Q[0], b[i] * corners[i][1] + (1 - b[i]) * Q[1], b[i] * corners[i][2] + (1 - b[i]) * Q[2]];
        } else {
          const m0 = mul(mul(dn, sideSign[i]), L * tangentScale);
          const m1 = chord;
          const r = b[i], r2 = r * r, r3 = r2 * r;
          const h00 = 2 * r3 - 3 * r2 + 1, h10 = r3 - 2 * r2 + r, h01 = -2 * r3 + 3 * r2, h11 = r3 - r2;
          P = [
            h00 * Q[0] + h10 * m0[0] + h01 * corners[i][0] + h11 * m1[0],
            h00 * Q[1] + h10 * m0[1] + h01 * corners[i][1] + h11 * m1[1],
            h00 * Q[2] + h10 * m0[2] + h01 * corners[i][2] + h11 * m1[2],
          ];
        }
      }
      const w = (b[j] * b[k]) * (b[j] * b[k]);
      acc = [acc[0] + w * P[0], acc[1] + w * P[1], acc[2] + w * P[2]];
      wsum += w;
    }
    if (!(wsum > 0)) return null;
    return [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum];
  };
  return { ok: true, evaluate };
}

/* Where along a blend a corner falls.

   The corners above are 3D points that lie, by construction, on a blend's own
   tangency curves — the u = uMin and u = uMax borders of its surface. Turning
   one into the v parameter where the blend has to stop is therefore a search
   along a single curve, not on a surface, which is why it can be done by
   a coarse sweep and then a golden-section search on the distance rather
   than by a general inversion.

   The answer is checked, not assumed. A corner that does not lie on
   the border — because the edge it belongs to was never filleted, or because
   the crossing was computed against the wrong face — still yields a nearest
   parameter, and that parameter is meaningless. The residual distance is
   returned and a caller that ignores it will place a blend end anywhere. */
export function blendParamAtCorner({ evalBorder, corner, vMin = 0, vMax = 1, samples = 64, refine = 40, ...opts }) {
  if (typeof evalBorder !== 'function') return { ok: false, reason: 'the blend border is not evaluable' };
  const d2 = (v) => {
    const p = evalBorder(v);
    if (!p) return Infinity;
    const dx = p[0] - corner[0], dy = p[1] - corner[1], dz = p[2] - corner[2];
    return dx * dx + dy * dy + dz * dz;
  };
  let bestV = vMin, best = Infinity;
  for (let i = 0; i <= samples; i++) {
    const v = vMin + (vMax - vMin) * (i / samples);
    const d = d2(v);
    if (d < best) { best = d; bestV = v; }
  }
  // Golden-section on the bracketing interval: the distance to a point along a
  // smooth curve is unimodal near its minimum, and the coarse sweep above is
  // what makes that true here rather than assumed globally.
  let lo = Math.max(vMin, bestV - (vMax - vMin) / samples);
  let hi = Math.min(vMax, bestV + (vMax - vMin) / samples);
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
  let fc = d2(c), fd = d2(d);
  for (let i = 0; i < refine; i++) {
    if (fc < fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = d2(c); }
    else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = d2(d); }
  }
  const v = (lo + hi) / 2;
  const residual = Math.sqrt(d2(v));
  /* The coarse sweep brackets the refinement, and it can still miss a basin
     narrower than its own spacing. A caller cannot tell a wrong basin from a
     right one by looking, so the residual is compared here against what the
     caller says "on the curve" means. Without a tolerance it is only
     reported. */
  if (opts.tolerance != null && residual > opts.tolerance) {
    return { ok: false, reason: `the corner is ${residual.toExponential(3)} from this blend's border, past the ${opts.tolerance} it was given — either it belongs to a different edge, or the border doubles back inside one sweep step`, v, residual };
  }
  return { ok: true, v, residual };
}

/* The plane a blend ends on, when its two ends disagree.

   A blend has to reach one corner on one of its faces and a different corner on
   the other, and with unequal radii those sit at different distances from the
   vertex. Cutting the tube with a plane through both of them keeps the end
   curve an exact conic — a circle when the plane is perpendicular to the axis,
   an ellipse when it is tilted — which this kernel represents exactly, rather
   than a curve that has to be sampled and fitted.

   The planes through two points form a pencil, and the choice tunes how full
   the corner looks. Taken here as the member whose normal is closest to the
   axis: it is the unique plane through the
   chord that tilts as little as possible away from the section a blend would
   have used anyway. It reduces exactly to the perpendicular section when the
   two radii agree, so the equal-radius case is recovered rather than
   approximated — the same requirement the corner points themselves meet.
*/
export function blendEndPlane({ axisDir, cornerA, cornerB }) {
  const d = norm(axisDir);
  if (!d) return { ok: false, reason: 'the blend axis has no direction' };
  const chord = sub(cornerB, cornerA);
  const e = norm(chord);
  if (!e) return { ok: false, reason: 'the two corners of this blend end are the same point' };
  // Remove the chord component from the axis: what is left is the normal of the
  // least-tilted plane containing the chord.
  const n = norm(sub(d, mul(e, dot(d, e))));
  if (!n) {
    return { ok: false, reason: 'the two corners lie along the blend axis — every plane through them cuts it lengthwise, so there is no end section' };
  }
  const tilt = Math.acos(Math.max(-1, Math.min(1, Math.abs(dot(n, d)))));
  return { ok: true, normal: n, offset: dot(n, cornerA), tiltRad: tilt };
}

/** Does the corner region fit on the faces it needs?
 *
 *  The crossing can fall off the face. Two tangency lines always meet
 *  somewhere; whether they meet within the face is a different question, and
 *  when they do not there is no corner to build — the ball has rolled off the
 *  rails, at a vertex rather than along an edge. Refused by name, in the same
 *  terms `maxRadiusForSetback` refuses the edge case.
 */
export function cornerFitsOnFaces(cornerResult, faceExtents) {
  if (!cornerResult || !cornerResult.ok) return cornerResult;
  const bad = [];
  for (const c of cornerResult.corners) {
    const ext = faceExtents && faceExtents[c.face];
    if (!ext) continue; // nothing declared for this face; nothing to check against
    const [lo, hi] = ext;
    if (!(c.tA >= lo[0] && c.tA <= hi[0] && c.tB >= lo[1] && c.tB <= hi[1])) {
      bad.push(c.face);
    }
  }
  if (bad.length) {
    return { ok: false, reason: `the corner falls outside face(s) ${bad.join(', ')} — at these radii the blends meet past the edge of the material they are cut into` };
  }
  return cornerResult;
}

/* The exact case: two radii equal.
   Three distinct radii have no closed form. Two equal ones do, and it gets
   its own path rather than being handed to a fitter, because the answer is a
   torus and two spherical lunes — all rational, all exactly tangent.

   The construction. Edges A and B share a face and carry the same radius a;
   edge C carries c. A ball of radius a tangent to that shared face can roll
   from where the A-blend leaves it to where the B-blend picks it up, and while
   it rolls it must also stay tangent to the C-blend — so its center sits at
   distance a + c from C's axis. Center path = (plane parallel to the shared
   face at height a) INTERSECT (cylinder of radius a + c about C's axis).

   That intersection is a circle only when C's axis is perpendicular to the
   shared face, and that is the condition for the exact answer. It holds
   on a box and it does not hold in general: tilt the third edge and the
   intersection becomes an ellipse, the swept surface a general canal rather
   than a torus, and no rational form survives. Checked, not assumed.

   The handoff station falls out of the same condition. The A-blend's own axis
   is the path of that ball (a ball of radius a tangent to both of A's faces has
   its center on A's axis), so the handoff is where that axis first reaches
   distance a + c from C's axis:
       offset^2 = (a + c)^2 - (a - c)^2 = 4ac   ->   offset = 2*sqrt(ac)
   measured along the edge from the foot of C's axis. At exactly that station
   the ball is tangent to both of A's faces and to the C-blend at once — a
   triple tangency — and the piece of it between the two envelopes' contact
   circles is a spherical lune, which is the corner representation already
   built for the equal-radius case.
*/
export function twoEqualRadiiCorner({ vertex, sharedFaceNormal, edgeA, edgeB, edgeC, tol = 1e-9, ...opts }) {
  const nF = norm(sharedFaceNormal);
  if (!nF) return { ok: false, reason: 'the shared face has no normal' };
  const dA = norm(edgeA.dir), dB = norm(edgeB.dir), dC = norm(edgeC.dir);
  if (!dA || !dB || !dC) return { ok: false, reason: 'an edge has no direction' };
  const a = edgeA.radius, c = edgeC.radius;
  if (!(a > 0) || !(c > 0) || !(edgeB.radius > 0)) return { ok: false, reason: 'every radius must be positive' };
  if (Math.abs(edgeB.radius - a) > tol * Math.max(1, a)) {
    return { ok: false, reason: `this path needs the two edges sharing the face to have EQUAL radii; got ${a} and ${edgeB.radius}` };
  }
  for (const [nm, e] of [['first', edgeA], ['second', edgeB], ['third', edgeC]]) {
    if (dihedralOutOfRange(e.phi)) {
      return { ok: false, reason: `the ${nm} edge's dihedral angle is out of range; got phi=${e.phi} — ${DIHEDRAL_RANGE_NOTE}` };
    }
  }
  /* This path is a rolling ball, and a rolling ball cannot change sides.
     The whole construction is one ball of radius a that stays tangent to the
     shared face while it travels from the first blend to the second, and the
     side of that face it rides on is the side its edge's convex wedge is on —
     the material at a convex edge, the void at a concave one. Two edges of
     unlike convexity therefore need it on both sides of the same plane at
     once, and there is no such path.

     The third edge fails differently. The center path is the
     circle at distance a + c from that edge's axis; when the third edge's
     convexity disagrees with the other two, its axis sits a + c from the first
     blend's axis already, so the handoff offset 2*sqrt(ac) collapses — the two
     axes are exactly a + c apart everywhere along, the ball touches the third
     blend at one station instead of crossing it, and the torus would meet the
     first blend at a point rather than along a curve. It would close nothing.

     `cornerPatchCorners` has no such restriction: it crosses the blends' own
     tangency lines and never asks for a ball tangent to all three faces. */
  const convexA = edgeA.phi < Math.PI, convexB = edgeB.phi < Math.PI, convexC = edgeC.phi < Math.PI;
  if (!(convexA === convexB && convexB === convexC)) {
    const deg = (x) => (x * 180 / Math.PI).toFixed(2);
    return {
      ok: false,
      reason: `this corner mixes convex and concave edges (interior angles ${deg(edgeA.phi)}, ${deg(edgeB.phi)}, ${deg(edgeC.phi)} degrees) — the rolling ball rides the material side of the shared face at a convex edge and the void side at a concave one, so no one ball travels between these blends, and a third edge of unlike convexity touches its path at a single station rather than crossing it`,
    };
  }
  // The condition that makes this exact rather than approximately right.
  /* The tolerance is an angle, not a cosine. `1 - 1e-9` in a dot product is
     0.0026 degrees, which refuses any face normal fitted from measured
     geometry while still accepting a tilt big enough to put the torus a weld
     tolerance out of place. Stated in radians so it can be read against the
     accuracy the input has. */
  const alignTolRad = opts && opts.alignToleranceRad != null ? opts.alignToleranceRad : 1e-4;
  const align = Math.abs(dot(dC, nF));
  if (align < Math.cos(alignTolRad)) {
    return {
      ok: false,
      reason: `the third edge is ${(Math.acos(Math.min(1, align)) * 180 / Math.PI).toFixed(3)} degrees off the shared face's normal — the rolling ball's center traces an ellipse rather than a circle, so the corner is a general canal surface and not a torus`,
    };
  }
  // C's axis: offset from the vertex into each of its two faces by its own
  // setback, which on the shared face is what puts the torus center in place.
  const axisPoint = add(vertex, add(mul(norm(edgeC.coNormalA), setbackFor(c, edgeC.phi)),
    mul(norm(edgeC.coNormalB), setbackFor(c, edgeC.phi))));
  /* The torus: center on C's axis, one ball-radius off the shared face on the
     side the ball rolls, with C's axis for its own. Which side that is comes
     from a co-normal rather than from the face normal's stored sign, which
     depends on the recipe that produced the face.

     A co-normal points from an edge into one of its faces, so the pair spans
     the wedge the ball rolls in — the material for a convex corner and the
     void for a concave one. The test below therefore needs no convexity flag:
     it reads the rolling side directly, and gives the same torus for a corner
     and for its point-set complement, which is what the two share. */
  /* Pick the co-normal by which one is off the shared face, not by a fixed
     threshold. One of edge A's two co-normals lies in the shared face
     (dot with its normal ~ 0) and the other leans out of it by sin(phi_A). A
     `> 0.5` test would fail for any dihedral under 30 degrees, fall through
     to the in-plane one, and its dot being exactly 0 would make the sign test
     false — putting the torus a full radius on the wrong side of the face.
     Comparing the two and taking the larger needs no threshold. */
  const cnA = norm(edgeA.coNormalA), cnB = norm(edgeA.coNormalB);
  if (!cnA || !cnB) return { ok: false, reason: 'the first edge has no usable co-normals' };
  const outward = Math.abs(dot(cnB, nF)) >= Math.abs(dot(cnA, nF)) ? cnB : cnA;
  const lean = Math.abs(dot(outward, nF));
  if (!(lean > 1e-6)) {
    return { ok: false, reason: 'neither co-normal of the first edge leans out of the shared face, so which side the ball rolls on cannot be decided' };
  }
  const rollSide = dot(outward, nF) > 0 ? nF : mul(nF, -1);
  const torusCentre = add(axisPoint, mul(rollSide, a));
  const offset = 2 * Math.sqrt(a * c);
  return {
    ok: true,
    torus: {
      centre: torusCentre,
      axis: dC,
      majorRadius: a + c,   // where the rolling ball's center goes
      minorRadius: a,       // the ball itself
    },
    handoff: { offsetAlongEdge: offset, note: '2*sqrt(a*c) from the foot of the third edge\'s axis' },
    // Both handoff balls, which the two spherical lunes are cut from.
    lunes: [
      { centre: add(add(vertex, mul(norm(edgeA.coNormalA), setbackFor(a, edgeA.phi))), mul(norm(edgeA.coNormalB), setbackFor(a, edgeA.phi))), radius: a, alongEdge: dA },
      { centre: add(add(vertex, mul(norm(edgeB.coNormalA), setbackFor(a, edgeB.phi))), mul(norm(edgeB.coNormalB), setbackFor(a, edgeB.phi))), radius: a, alongEdge: dB },
    ],
  };
}

/* Would this patch fold? Sampled, because the scheme has no closed-form answer.

   A fold is a local reversal of the surface normal, so it is found by comparing
   adjacent samples — a patch that wraps a corner sweeps its normal through
   ninety degrees or more quite legitimately, and comparing everything to one
   reference calls that a failure.

   The differences must stay inside the triangle. The normal is taken by
   stepping one barycentric coordinate down and the others up; at a coordinate
   of zero that samples a negative one, where the interpolant is extrapolating
   and would report spurious reversals on the boundary. Samples are kept a few
   steps clear.
*/
export function cornerPatchFolds(patch, opts = {}) {
  if (!patch || typeof patch.evaluate !== 'function') return { ok: false, reason: 'not an evaluable patch' };
  const N = opts.grid ?? 14;
  const h = opts.step ?? 1e-5;
  const guard = 4 * h;
  const nrm3 = (v) => { const L = Math.hypot(v[0], v[1], v[2]); return L > 0 ? [v[0] / L, v[1] / L, v[2] / L] : null; };
  const normalAt = (b0, b1, b2) => {
    const p = patch.evaluate(b0, b1, b2);
    const pu = patch.evaluate(b0 - h, b1 + h, b2), pv = patch.evaluate(b0 - h, b1, b2 + h);
    if (!p || !pu || !pv) return null;
    return nrm3(cross([pu[0] - p[0], pu[1] - p[1], pu[2] - p[2]], [pv[0] - p[0], pv[1] - p[1], pv[2] - p[2]]));
  };
  /* A uniform grid misses the folds. The interpolant is exact on the boundary
     and blends hardest just inside it, so a fold lives in a thin ribbon at
     small barycentric coordinate — and a 14-step grid's first sample sits at
     1/14 = 0.071, past it.

     So the sweep is a coarse interior grid plus a dense ribbon hugging each
     boundary, down to the guard the finite difference itself imposes. Cost is
     linear in the ribbon and this runs once per corner, not per frame. */
  const grid = new Map();
  const put = (b0, b1, b2, key) => {
    if (b0 < guard || b1 < guard || b2 < guard) return;
    const n = normalAt(b0, b1, b2);
    if (n) grid.set(key, n);
  };
  for (let i = 0; i <= N; i++) for (let j = 0; i + j <= N; j++) put(i / N, j / N, 1 - i / N - j / N, `g${i},${j}`);
  // The ribbon: for each side, walk along it and step inward through the band
  // the uniform grid never reaches.
  const RIB = opts.ribbon ?? 48;
  const depths = [guard * 1.5, 2e-4, 6e-4, 2e-3, 6e-3, 0.015, 0.03, 0.05];
  for (let side = 0; side < 3; side++) {
    for (let k = 0; k <= RIB; k++) {
      const t = k / RIB;
      for (let d = 0; d < depths.length; d++) {
        const b = [0, 0, 0];
        b[(side + 1) % 3] = (1 - t) * (1 - depths[d]);
        b[(side + 2) % 3] = t * (1 - depths[d]);
        b[side] = depths[d];
        put(b[0], b[1], b[2], `r${side},${k},${d}`);
      }
    }
  }
  let reversals = 0, worstDeg = 0;
  const neighbours = (key) => {
    if (key[0] === 'g') { const [i, j] = key.slice(1).split(',').map(Number); return [`g${i + 1},${j}`, `g${i},${j + 1}`]; }
    const [sd, k, d] = key.slice(1).split(',').map(Number);
    return [`r${sd},${k + 1},${d}`, `r${sd},${k},${d + 1}`];
  };
  for (const [key, n] of grid) {
    for (const nk of neighbours(key)) {
      const m = grid.get(nk);
      if (!m) continue;
      const dd = n[0] * m[0] + n[1] * m[1] + n[2] * m[2];
      worstDeg = Math.max(worstDeg, Math.acos(Math.max(-1, Math.min(1, dd))) * 180 / Math.PI);
      if (dd < 0) reversals += 1;
    }
  }
  /* A sign flip is not the only way to fail. A patch creased at eighty-nine
     degrees between neighboring samples has not reversed and is still not a
     usable surface, so a crease limit applies too. */
  const creaseLimit = opts.creaseLimitDeg ?? 75;
  const folds = reversals > 0 || worstDeg > creaseLimit;
  return {
    ok: !folds, folds, reversals, worstAdjacentDeg: worstDeg, samples: grid.size,
    reason: folds
      ? (reversals > 0
        ? `the corner patch folds over itself — ${reversals} adjacent normal reversal(s), worst turn ${worstDeg.toFixed(1)} degrees. At these radii the region between the three blends is too distorted for one patch to span.`
        : `the corner patch creases — neighboring samples turn ${worstDeg.toFixed(1)} degrees, past the ${creaseLimit} degree limit, so it is not folded but it is not a fillet either.`)
      : null,
  };
}

/** The blend's end trim loop taken from the planes that cut it, so the
 *  face's boundary and the corner patch's boundary are one curve.
 *
 *  Sampled, because a planar cut of a tube is not a line in (u, v). Every
 *  sample is solved against the same plane the corner patch is built from, so
 *  the two cannot drift apart the way the straight-line form does.
 *
 *  `stationAt(u, plane)` returns the v where that plane cuts the blend at
 *  cross-parameter u — one linear solve for a straight-axis tube, and the only
 *  thing here that needs to know what the blend is.
 */
export function blendEndTrimLoopFromPlane({ startPlane, endPlane, stationAt, uMin = 0, uMax = 1, samples = 24 }) {
  if (typeof stationAt !== 'function') return { ok: false, reason: 'no way to locate a plane on the blend' };
  const side = (plane, forward) => {
    const out = [];
    for (let i = 0; i <= samples; i++) {
      const t = forward ? i / samples : 1 - i / samples;
      const u = uMin + (uMax - uMin) * t;
      const v = stationAt(u, plane);
      if (!Number.isFinite(v)) return null;
      out.push([u, v]);
    }
    return out;
  };
  const lo = side(startPlane, true);
  const hi = side(endPlane, false);
  if (!lo || !hi) return { ok: false, reason: 'a blend end plane does not cut the blend across its whole width' };
  for (let i = 0; i < lo.length; i++) {
    if (!(hi[hi.length - 1 - i][1] > lo[i][1])) {
      return { ok: false, reason: 'the blend ends before it starts somewhere across its width — the two corners have eaten the whole edge' };
    }
  }
  return { ok: true, loop: lo.concat(hi) };
}
/* A triangle with one very short side. Where one edge at a corner turns only a
   few degrees its round is a sliver a fraction of a millimeter wide, and the
   rays of `sideVertexPatch` run almost along the two long sides and fold. Here
   the two long sides are the rails: cubic Hermite sections cross from one to the
   other, growing from the vertex between them, and a correction carries the
   surface onto the short side with that neighbor's tangent plane.

   `corners[0]` must be the vertex opposite the short side. Same conventions as
   `sideVertexPatch`, and the same `evaluate(b0, b1, b2)`. */
export function shortSidePatch({ corners, boundary, tangent }) {
  if (!Array.isArray(corners) || corners.length !== 3) return { ok: false, reason: 'a triangular patch needs exactly three corners' };
  if (!Array.isArray(boundary) || boundary.length !== 3 || boundary.some((f) => typeof f !== 'function')) return { ok: false, reason: 'a triangular patch needs exactly three boundary curves' };
  if (!Array.isArray(tangent) || tangent.length !== 3 || tangent.some((f) => typeof f !== 'function')) return { ok: false, reason: 'this patch needs the three neighbors\' tangents' };
  const comb = (...terms) => [0, 1, 2].map((k) => terms.reduce((q, [v, w]) => q + v[k] * w, 0));
  const unit = (v) => norm(v) || [0, 0, 0];
  const L = (s) => boundary[2](s), R = (s) => boundary[1](1 - s), E = (t) => boundary[0](t);
  const h = 1e-4;
  // Second order everywhere, one sided at the two ends.
  const d = (f, x) => (x + h > 1 ? comb([f(x), 1.5 / h], [f(x - h), -2 / h], [f(x - 2 * h), 0.5 / h])
    : x - h < 0 ? comb([f(x), -1.5 / h], [f(x + h), 2 / h], [f(x + 2 * h), -0.5 / h])
      : comb([f(x + h), 0.5 / h], [f(x - h), -0.5 / h]));
  // Which way is inward, decided once per side.
  const facing = (cross, toward) => {
    let v = 0;
    for (let k = 1; k < 8; k++) v += dot(unit(cross(k / 8)), unit(toward(k / 8)));
    const sign = v >= 0 ? 1 : -1;
    return (s) => mul(unit(cross(s)), sign);
  };
  const inL = facing((s) => tangent[2](s), (s) => sub(R(s), L(s)));
  const inR = facing((s) => tangent[1](1 - s), (s) => sub(L(s), R(s)));
  /* Each section leaves a rail at a fixed mix of the rail's cross tangent and
     its own direction, so it stays in that neighbor's tangent plane; the mix is
     read where the section has to run along the short side. */
  const width = len(sub(E(1), E(0)));
  const mix = (v, inward, rail) => {
    const x = unit(inward), a = unit(rail), g = dot(x, a), vx = dot(v, x), va = dot(v, a);
    const den = 1 - g * g;
    if (!(den > 1e-9) || !(width > 0)) return null;
    return [(vx - g * va) / den / width, (va - g * vx) / den / width];
  };
  const cL = mix(d(E, 0), inL(1), d(L, 1)), cR = mix(mul(d(E, 1), -1), inR(1), d(R, 1));
  if (!cL || !cR) return { ok: false, reason: 'the short side runs along its neighbor, so no patch can leave it' };
  const leaving = (rail, inward, c, s) => {
    const l = len(sub(R(s), L(s)));
    return comb([inward(s), l * c[0]], [unit(d(rail, s)), l * c[1]]);
  };
  const m0 = (s) => leaving(L, inL, cL, s);
  const m1 = (s) => mul(leaving(R, inR, cR, s), -1);
  const hermite = (p0, v0, p1, v1, t) => {
    const t2 = t * t, t3 = t2 * t;
    return comb([p0, 2 * t3 - 3 * t2 + 1], [v0, t3 - 2 * t2 + t], [p1, -2 * t3 + 3 * t2], [v1, t3 - t2]);
  };
  const H = (s, t) => hermite(L(s), m0(s), R(s), m1(s), t);
  const endL = d(L, 1), endR = d(R, 1), endM0 = d(m0, 1), endM1 = d(m1, 1);
  const at = (s, t) => {
    const top = H(1, t);
    const slope = d((x) => H(x, t), 1);
    return comb([H(s, t), 1], [sub(E(t), top), s * s * (3 - 2 * s)],
      [sub(hermite(endL, endM0, endR, endM1, t), slope), s * s * s - s * s]);
  };
  const evaluate = (b0, b1, b2) => {
    if (!Number.isFinite(b0) || !Number.isFinite(b1) || !Number.isFinite(b2)) return null;
    if (Math.abs(b0 + b1 + b2 - 1) > 1e-6 || b0 < -1e-9 || b1 < -1e-9 || b2 < -1e-9) return null;
    const s = 1 - b0;
    if (s < 1e-12) return corners[0].slice();
    return at(Math.min(1, s), Math.max(0, Math.min(1, b2 / s)));
  };
  return { ok: true, evaluate };
}

/* The patch as a surface the rest of a modeler can hold.

   `sideVertexPatch` returns an evaluator over barycentric coordinates, which is
   the right thing for a triangular patch and the wrong shape for everything
   downstream: a closure classifier, a trim splice and a `.3dm` export all read
   a tensor-product surface with a trim loop. So the evaluator is sampled and
   interpolated, never approximated by a fit that refits its own boundary — the
   neighboring blends carry the boundary points, and a patch that merely comes
   close to them opens the corner it was built to close.

   The triangle becomes a square by collapsing one corner, and the map is
   chosen so the other three sides are exact isocurves:

       b0 = 1 - v      b1 = v(1 - u)      b2 = v*u

   v = 0 collapses the whole row onto corner 0 — a pole, and the closing edge a
   seam. v = 1 runs along the side opposite corner 0, u = 0 and u = 1 along the
   other two. On each of those the evaluator reduces to the boundary curve
   exactly (the two rays whose weights vanish there contribute nothing), so the
   interpolated surface reproduces all three boundaries at every station.

   A pole and a seam are what the equal-radius corner fill also produces, and
   the classifier reads both natively.

   Sampling is uniform in (u, v), not chord-length. The collapsed row has zero
   chord length along it, so a chord-length parameterization of this grid is
   degenerate by construction — it is not a tuning choice. */
export function cornerPatchSurface({ corners, boundary, tangent, uSamples = 13, vSamples = 13, degU = 3, degV = 3, spacing = 'uniform', shortSide = false, settle = null, ...opts }) {
  let patch;
  if (shortSide) {
    // Turned so the vertex opposite the shortest side is the surface's pole; a cyclic turn keeps the winding.
    const across = [0, 1, 2].map((i) => len(sub(corners[(i + 1) % 3], corners[(i + 2) % 3])));
    const first = across.indexOf(Math.min(...across));
    const turn = (a) => Array.isArray(a) && [0, 1, 2].map((i) => a[(first + i) % 3]);
    patch = shortSidePatch({ corners: turn(corners), boundary: turn(boundary), tangent: turn(tangent) });
  } else patch = sideVertexPatch({ corners, boundary, tangent, ...opts });
  if (!patch.ok) return patch;
  // `settle` moves every point, so it must leave the three sides where they are
  // to within the tolerance the caller holds the seams to.
  if (typeof settle === 'function') {
    const loose = patch.evaluate;
    patch = {
      ...patch,
      evaluate: (b0, b1, b2) => {
        const p = loose(b0, b1, b2);
        return p && settle(p);
      },
    };
  }
  if (!(uSamples >= 2 && vSamples >= 2)) return { ok: false, reason: 'a patch needs at least two samples in each direction' };
  /* Uniform by default; clustering the stations at the boundaries is less
     accurate. The three ray terms are weighted by (b_j*b_k)^2, which vanish
     at the sides, which suggests clustering there, but on a bowed triangle at
     13 stations the worst boundary deviation is 1.06e-4 uniform against
     2.08e-4 Chebyshev-Lobatto, and the gap holds at 9, 13, 25 and 41
     stations. Uniform also converges at fourth order — 1.06e-4, 3.34e-6,
     2.74e-7 — as a cubic interpolant of a smooth boundary should, so a slower
     rate at a given corner comes from the boundary curve handed in, not from
     this grid. */
  const node = (i, n) => (spacing === 'chebyshev' ? (1 - Math.cos(Math.PI * i / (n - 1))) / 2 : i / (n - 1));
  const uParams = Array.from({ length: uSamples }, (_, i) => node(i, uSamples));
  const vParams = Array.from({ length: vSamples }, (_, j) => node(j, vSamples));
  const grid = [];
  for (const u of uParams) {
    const row = [];
    for (const v of vParams) {
      const P = patch.evaluate(1 - v, v * (1 - u), v * u);
      if (!P) return { ok: false, reason: `the patch has no value at (u, v) = (${u.toFixed(3)}, ${v.toFixed(3)})` };
      row.push(P);
    }
    grid.push(row);
  }
  let srf = null;
  try { srf = networkCorrectionSurface(grid, uParams, vParams, degU, degV); }
  catch (e) { return { ok: false, reason: `the patch grid would not interpolate: ${e && e.message ? e.message : e}` }; }
  return {
    ok: true,
    srf,
    // The whole domain: the triangle is the square under the collapse map, so
    // there is nothing to trim away and the loop is the domain's own corners.
    trimLoop: [[0, 0], [1, 0], [1, 1], [0, 1]],
    trimHoles: [],
    poleCorner: 0,
    evaluate: patch.evaluate,
  };
}
