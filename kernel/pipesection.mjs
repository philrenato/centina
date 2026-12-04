// Pipe sections that are not round. A section is a closed curve in its frame's
// plane (local x, y; z = 0), counter-clockwise about +z, carried along the rail
// by the sweep. Kinds:
//
//   round     makeCircle, the section Pipe has always had.
//   teardrop  a circle with two tangent lines meeting at a 90-degree tip on +x,
//             at radius * sqrt(2) from the center: every point of the outline is
//             at most 45 degrees from vertical when +x points up, so a channel
//             built along the build direction needs no support inside. Degree 2,
//             exact: a 270-degree arc and two lines. A teardrop of radius r - w
//             is the inward offset of one of radius r by w (the lines stay
//             tangent and the tip stays a corner), so a thick teardrop's wall is
//             even.
//   lobes     r (1 + depth cos(n theta)), n lobes, one on +x; cubic, interpolated
//             with matching end tangents so the start is not a seam.
//   drawn     a closed planar curve, centered on its area centroid and turned
//             into the frame's plane (pipeDrawnSectionLocal).
//   oval      an exact ellipse, the circle scaled by 1/sqrt(ratio) along x and
//             sqrt(ratio) along y (ratio = width : length, long axis on x).
//   rect      a rectangle, height : width = ratio, long side on x, its corners
//             rounded by exact quarter circles of radius softness * half the
//             height. Softness 0 is four sharp corners, 1 a stadium (a circle
//             at ratio 1).
//   triangle  an equilateral triangle, one corner on +y, its corners rounded
//             by exact arcs of radius softness * its inradius: 0 is sharp, 1 a
//             circle.
//   almond    a uniform cubic over an eight-point cage, smooth all the way
//             round, tapered toward +x and -x, its height scaled to give `ratio`
//             (width : length) exactly.
//
// A radius means one thing for round, oval, rect, triangle and almond: the
// section's area is pi r^2, the area of the round section of that radius, so a
// switch between those kinds keeps the tube's area (and its volume), and a
// ratio or softness change neither swells nor shrinks it. Teardrop and lobes
// keep their own radius (the circle's, the mean's). A sharp corner is a C0
// knot (doubled, degree 2), as a teardrop's tip is; the sweep carries it as a
// crease and a cap's tensor product carries it to the center.
//
// The ring a SuperB pipe builds its cage from is the section sampled at even
// arc length from its start (pipeSectionRing). Caps for any section are tensor
// products of the section with a meridian curve drawn in (t, a): t blends each
// outer control point toward its inner partner (or the center), a lifts along
// the cap axis (pipeSectionCapSurface). For a circle this is exactly a revolve.

import { makeArc, makeCircle } from './primitives.mjs';
import { insertKnotOnce } from './knots.mjs';
import { globalCurveInterpWithEndDerivs } from './interpolate.mjs';
import { curvePoint, buildArcLengthTable, paramAtArcLength } from './curve.mjs';
import { curvePlane } from './fiber.mjs';
import { offsetCurve2D } from './offsetcurve.mjs';
import { pipeBlendCapProfile } from './sweep.mjs';

export const PIPE_SECTION_KINDS = ['round', 'teardrop', 'lobes', 'drawn', 'oval', 'rect', 'triangle', 'almond'];
export const PIPE_SECTION_LOBES_MIN = 2, PIPE_SECTION_LOBES_MAX = 12;
export const PIPE_SECTION_DEPTH_MIN = 0.05, PIPE_SECTION_DEPTH_MAX = 0.6;
export const PIPE_SECTION_RATIO_MIN = 0.15, PIPE_SECTION_RATIO_MAX = 1;
export const PIPE_SECTION_SOFTNESS_MIN = 0, PIPE_SECTION_SOFTNESS_MAX = 1;
export const PIPE_SECTION_RATIO_DEFAULT = 0.6, PIPE_SECTION_SOFTNESS_DEFAULT = 0.3;
// Which shape parameters each kind reads; a kind not listed reads none.
export const PIPE_SECTION_KIND_PARAMS = { lobes: ['lobes', 'depth'], oval: ['ratio'], rect: ['ratio', 'softness'], triangle: ['softness'], almond: ['ratio'] };
const ALMOND_CAGE = [[0.8968, -0.2191], [1.0516, 0], [0.8968, 0.2191], [0, 0.4810], [-0.8968, 0.2191], [-1.0516, 0], [-0.8968, -0.2191], [0, -0.4810]]; // counter-clockwise
// The width : length of the almond cage's own curve: its tip on the x axis and
// its flank on the y axis are each (P0 + 4 P1 + P2) / 6 of three cage points.
export const PIPE_SECTION_ALMOND_RATIO = (2 * 0.2191 + 4 * 0.4810) / (2 * 0.8968 + 4 * 1.0516);

export function pipeSectionKind(spec) {
  const k = spec && spec.kind;
  return PIPE_SECTION_KINDS.includes(k) ? k : 'round';
}

// The section of a given kind and radius, in local coordinates. 'drawn' has no
// radius of its own: pipeDrawnSectionLocal makes it.
export function pipeSectionCurve(spec, radius) {
  if (!(radius > 0)) throw new Error(`a pipe section needs a positive radius (got ${radius})`);
  const kind = pipeSectionKind(spec);
  if (kind === 'teardrop') return teardropSection(radius);
  if (kind === 'lobes') {
    const n = Math.round(clamp(spec.lobes ?? 3, PIPE_SECTION_LOBES_MIN, PIPE_SECTION_LOBES_MAX));
    return lobedSection(radius, n, clamp(spec.depth ?? 0.25, PIPE_SECTION_DEPTH_MIN, PIPE_SECTION_DEPTH_MAX));
  }
  if (kind === 'oval') {
    const q = pipeSectionRatio(spec);
    return scaleSection(makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], 1), radius / Math.sqrt(q), radius * Math.sqrt(q));
  }
  if (kind === 'rect' || kind === 'triangle' || kind === 'almond') {
    const soft = pipeSectionSoftness(spec);
    let unit, area;
    if (kind === 'rect') ({ crv: unit, area } = roundedRectSection(pipeSectionRatio(spec), soft));
    else if (kind === 'triangle') ({ crv: unit, area } = roundedTriangleSection(soft));
    else { unit = almondSection(pipeSectionRatio(spec) / PIPE_SECTION_ALMOND_RATIO); area = sectionArea(unit); }
    const k = radius * Math.sqrt(Math.PI / area);
    return scaleSection(unit, k, k);
  }
  return makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], radius);
}

// The width : length a section of this spec is built at; 1 for a kind with no
// ratio of its own.
export function pipeSectionRatio(spec) {
  if (!(PIPE_SECTION_KIND_PARAMS[pipeSectionKind(spec)] || []).includes('ratio')) return 1;
  const r = Number(spec.ratio);
  return Number.isFinite(r) ? clamp(r, PIPE_SECTION_RATIO_MIN, PIPE_SECTION_RATIO_MAX) : PIPE_SECTION_RATIO_DEFAULT;
}
function pipeSectionSoftness(spec) {
  const s = Number(spec.softness);
  return Number.isFinite(s) ? clamp(s, PIPE_SECTION_SOFTNESS_MIN, PIPE_SECTION_SOFTNESS_MAX) : PIPE_SECTION_SOFTNESS_DEFAULT;
}

// The farthest any control point of this spec's section stands from its
// center, per unit radius: the reach a rail's tightest bend must clear. Null
// for a drawn section, which has no radius.
export function pipeSectionReachPerRadius(spec) {
  if (pipeSectionKind(spec) === 'drawn') return null;
  let m = 0;
  for (const q of pipeSectionCurve(spec, 1).ctrlPts) m = Math.max(m, Math.hypot(q[0], q[1]));
  return m;
}

function scaleSection(crv, sx, sy) {
  return { degree: crv.degree, knots: crv.knots.slice(), ctrlPts: crv.ctrlPts.map((p) => [p[0] * sx, p[1] * sy, 0, p.length > 3 ? p[3] : 1]) };
}

// A closed degree-2 curve of straight runs and exact circular arcs joined end
// to start, every span ending on a doubled knot as makeArc's own spans do. A
// piece shorter than `eps` is left out, so softness 0 or 1 drops the
// zero-length arc or run instead of leaving coincident control points.
function piecewiseSection(pieces, eps) {
  const ctrlPts = [];
  let spans = 0;
  const push = (pts) => { if (ctrlPts.length === 0) ctrlPts.push(pts[0]); for (let i = 1; i < pts.length; i++) ctrlPts.push(pts[i]); };
  for (const pc of pieces) {
    if (pc.line) {
      const [a, b] = pc.line;
      if (!(Math.hypot(b[0] - a[0], b[1] - a[1]) > eps)) continue;
      push([[a[0], a[1], 0, 1], [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0, 1], [b[0], b[1], 0, 1]]);
      spans += 1;
    } else {
      if (!(pc.radius > eps)) continue;
      const arc = makeArc([pc.center[0], pc.center[1], 0], [1, 0, 0], [0, 1, 0], pc.radius, pc.start, pc.sweep);
      push(arc.ctrlPts.map((q) => [q[0], q[1], 0, q[3]]));
      spans += (arc.ctrlPts.length - 1) / 2;
    }
  }
  const first = ctrlPts[0], last = ctrlPts[ctrlPts.length - 1];
  ctrlPts[ctrlPts.length - 1] = [first[0], first[1], 0, last[3]];
  const knots = [0, 0, 0];
  for (let k = 1; k < spans; k++) knots.push(k, k);
  knots.push(spans, spans, spans);
  return { degree: 2, knots, ctrlPts };
}

// The rounded rectangle and triangle are each a core polygon grown by a disc
// of radius rho (corner arcs of rho, sides pushed out by rho). Its area is the
// core's, plus the core's perimeter times rho, plus pi rho^2; its inward offset
// by w <= rho is the same core grown by rho - w, exactly.
//
// The rectangle at half-width 1: core half-sizes 1 - rho and ratio - rho,
// rho = softness * ratio (half the height).
function rectCore(spec) {
  const ratio = pipeSectionRatio(spec), rho = pipeSectionSoftness(spec) * ratio;
  return { rho, cw: 1 - rho, ch: ratio - rho };
}
// The triangle at inradius 1: core inradius 1 - rho, rho = softness.
function triangleCore(spec) {
  const rho = pipeSectionSoftness(spec);
  return { rho, ri: 1 - rho };
}
function roundedRectSection(ratio, softness) {
  const c = rectCore({ kind: 'rect', ratio, softness });
  return rectFromCore(c.cw, c.ch, c.rho);
}
function roundedTriangleSection(softness) {
  const c = triangleCore({ kind: 'triangle', softness });
  return triangleFromCore(c.ri, c.rho);
}
// Starts on +x, mid-side.
function rectFromCore(cw, ch, rho) {
  const hw = cw + rho, hh = ch + rho;
  const pieces = [
    { line: [[hw, 0], [hw, ch]] },
    { center: [cw, ch], radius: rho, start: 0, sweep: Math.PI / 2 },
    { line: [[cw, hh], [-cw, hh]] },
    { center: [-cw, ch], radius: rho, start: Math.PI / 2, sweep: Math.PI / 2 },
    { line: [[-hw, ch], [-hw, -ch]] },
    { center: [-cw, -ch], radius: rho, start: Math.PI, sweep: Math.PI / 2 },
    { line: [[-cw, -hh], [cw, -hh]] },
    { center: [cw, -ch], radius: rho, start: 1.5 * Math.PI, sweep: Math.PI / 2 },
    { line: [[hw, -ch], [hw, 0]] },
  ];
  return { crv: piecewiseSection(pieces, 1e-9), area: 4 * cw * ch + 4 * (cw + ch) * rho + Math.PI * rho * rho };
}

// An equilateral core of inradius ri, a corner on +y, grown by rho. Starts
// mid-side, on the side facing 30 degrees above +x. Each corner's arc turns
// 120 degrees.
function triangleFromCore(ri, rho) {
  const R = 2 * ri; // an equilateral triangle's circumradius is twice its inradius
  const ang = [-Math.PI / 6, Math.PI / 2, (7 * Math.PI) / 6];
  const core = ang.map((a) => [R * Math.cos(a), R * Math.sin(a)]);
  const nrm = [Math.PI / 6, (5 * Math.PI) / 6, (3 * Math.PI) / 2].map((a) => [Math.cos(a), Math.sin(a)]); // outward normal of side i, from core[i] to core[i + 1]
  const off = (p, n) => [p[0] + n[0] * rho, p[1] + n[1] * rho];
  const mid = [(core[0][0] + core[1][0]) / 2, (core[0][1] + core[1][1]) / 2];
  const pieces = [{ line: [off(mid, nrm[0]), off(core[1], nrm[0])] }];
  for (const i of [1, 2, 0]) {
    const nIn = nrm[(i + 2) % 3], nOut = nrm[i];
    pieces.push({ center: core[i], radius: rho, start: Math.atan2(nIn[1], nIn[0]), sweep: (2 * Math.PI) / 3 });
    pieces.push({ line: [off(core[i], nOut), off(i === 0 ? mid : core[(i + 1) % 3], nOut)] });
  }
  const side = 2 * Math.sqrt(3) * ri;
  return { crv: piecewiseSection(pieces, 1e-9), area: (Math.sqrt(3) / 4) * side * side + 3 * side * rho + Math.PI * rho * rho };
}

// The almond cage under a uniform periodic cubic, its y scaled by `yScale`,
// clamped into one closed period: the cage is wrapped round 1 + 4p / n times
// so the period sits clear of the unclamped ends, the period's two ends are
// raised to full multiplicity by knot insertion (the shape does not change)
// and the period is cut out. It starts at the +x tip, and its seam is as
// smooth as everywhere else.
function almondSection(yScale) {
  const p = 3, n = ALMOND_CAGE.length, M = n + 4 * p;
  const ctrlPts = [];
  for (let i = 0; i < M; i++) { const q = ALMOND_CAGE[((i - p) % n + n) % n]; ctrlPts.push([q[0], q[1] * yScale, 0, 1]); }
  const knots = [];
  for (let i = 0; i < M + p + 1; i++) knots.push(i);
  let c = { degree: p, knots, ctrlPts };
  const a = p + 3, b = a + n; // at knot j the curve passes (P[j-3] + 4 P[j-2] + P[j-1]) / 6: cage points 0..2 at j = p + 3, the tip
  for (let r = 0; r < p; r++) c = insertKnotOnce(c, a);
  for (let r = 0; r < p; r++) c = insertKnotOnce(c, b);
  const i0 = c.knots.indexOf(a), i1 = c.knots.lastIndexOf(b);
  const subKnots = c.knots.slice(i0, i1 + 1);
  const ctrl = c.ctrlPts.slice(i0, i0 + subKnots.length - p - 1).map((q) => [q[0], q[1], 0, 1]);
  ctrl[ctrl.length - 1] = ctrl[0].slice();
  return { degree: p, knots: subKnots.map((v) => v - a), ctrlPts: ctrl };
}

// The area of a closed, counter-clockwise, non-rational local section, by
// Green's theorem: x y' - y x' over each knot span is a polynomial of degree
// 2p - 1, which five-point Gauss-Legendre integrates exactly for p <= 5. The
// derivative is the hodograph, from the control points.
function sectionArea(crv) {
  const g = [[-0.9061798459386640, 0.2369268850561891], [-0.5384693101056831, 0.4786286704993665], [0, 0.5688888888888889], [0.5384693101056831, 0.4786286704993665], [0.9061798459386640, 0.2369268850561891]];
  const p = crv.degree, U = crv.knots, P = crv.ctrlPts;
  const hod = { degree: p - 1, knots: U.slice(1, -1), ctrlPts: [] };
  for (let i = 0; i + 1 < P.length; i++) {
    const s = p / (U[i + p + 1] - U[i + 1]);
    hod.ctrlPts.push([(P[i + 1][0] - P[i][0]) * s, (P[i + 1][1] - P[i][1]) * s, 0, 1]);
  }
  let A = 0;
  for (let i = p; i < U.length - p - 1; i++) {
    const u0 = U[i], u1 = U[i + 1];
    if (!(u1 > u0)) continue;
    const h = (u1 - u0) / 2, m = (u0 + u1) / 2;
    for (const [x, w] of g) {
      const q = curvePoint(crv, m + h * x), d = curvePoint(hod, m + h * x);
      A += (w * h * (q[0] * d[1] - q[1] * d[0])) / 2;
    }
  }
  return A;
}

function teardropSection(r) {
  const s = Math.SQRT1_2;
  const tip = [r * Math.SQRT2, 0, 0];
  const a = [r * s, r * s, 0], d = [r * s, -r * s, 0];
  const arc = makeArc([0, 0, 0], [1, 0, 0], [0, 1, 0], r, Math.PI / 4, (3 * Math.PI) / 2, 3);
  const mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 0, 1];
  const ctrlPts = [[...tip, 1], mid(tip, a), ...arc.ctrlPts, mid(d, tip), [...tip, 1]];
  return { degree: 2, knots: [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5], ctrlPts };
}

function lobedSection(r, n, depth) {
  const m = Math.max(32, 12 * n);
  const pts = [];
  for (let k = 0; k <= m; k++) {
    const th = (2 * Math.PI * k) / m;
    const rr = r * (1 + depth * Math.cos(n * th));
    pts.push([rr * Math.cos(th), rr * Math.sin(th), 0]);
  }
  pts[m] = pts[0].slice();
  // The tangent at theta = 0 (where the lobe sits, dR/dtheta = 0) is +y; the
  // end derivative is that direction times the chord length, the length of
  // the normalized-chord parameter's derivative.
  let L = 0;
  for (let k = 1; k <= m; k++) L += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]);
  const crv = globalCurveInterpWithEndDerivs(pts, [0, L, 0], [0, L, 0]);
  crv.ctrlPts = crv.ctrlPts.map((p) => [p[0], p[1], 0, p.length > 3 ? p[3] : 1]);
  return crv;
}

// A closed planar world curve as a section in `frame`: its area centroid on the
// frame origin, its plane turned onto the frame's plane by the smallest
// rotation (so it keeps the orientation it was drawn in), counter-clockwise
// about +z. Its own size is kept. Null when the curve is not closed and planar.
export function pipeDrawnSectionLocal(crv, frame) {
  const plane = curvePlane(crv);
  if (!plane) return null;
  let n = plane.normal;
  if (psDot(n, frame.zAxis) < 0) n = psScale(n, -1);
  const poly = sampleClosed(crv, 256);
  const c = polygonCentroid(poly, n);
  const toLocal = (p) => {
    const q = rotateMinimally3(psSub(p, c), n, frame.zAxis);
    return [psDot(q, frame.xAxis), psDot(q, frame.yAxis), 0];
  };
  let local = { degree: crv.degree, knots: crv.knots.slice(), ctrlPts: crv.ctrlPts.map((p) => [...toLocal(p), p.length > 3 ? p[3] : 1]) };
  if (psSignedArea(sampleClosed(local, 256)) < 0) local = psReverse(local);
  return local;
}

// The mean distance of a local section from its center: the radius a dome or a
// fitted cage reads for a section that has no radius parameter.
export function pipeSectionMeanRadius(local) {
  const pts = sampleClosed(local, 256);
  return pts.reduce((s, p) => s + Math.hypot(p[0], p[1]), 0) / pts.length;
}

// `facets` points on the section at even arc length from its start, as [x, y].
// For a teardrop the first is the tip.
export function pipeSectionRing(local, facets) {
  const tbl = buildArcLengthTable(local, local.knots[0], local.knots[local.knots.length - 1]);
  const out = [];
  for (let i = 0; i < facets; i++) {
    const u = paramAtArcLength(tbl, (tbl.total * i) / facets);
    const p = curvePoint(local, u);
    out.push([p[0], p[1]]);
  }
  return out;
}

// The inner wall of a thick section: a teardrop or circle of the smaller radius
// (an exact offset); a rectangle or triangle the same core grown by rho - w
// (exact while w <= rho; past that the core is inset by the rest and its
// corners keep an arc of rho / 1000, so the inner wall has the outer one's
// control structure, as a blend cap between them needs); any other kind
// offset inward along its normals (offsetCurve2D moves a point along n x
// tangent, inward on a counter-clockwise section, for a positive distance).
export function pipeSectionInner(local, spec, radius, wall) {
  const kind = pipeSectionKind(spec);
  if ((kind === 'round' || kind === 'teardrop') && radius - wall > 0) return pipeSectionCurve(spec, radius - wall);
  if (kind === 'rect' || kind === 'triangle') {
    const unit = kind === 'rect' ? roundedRectSection(pipeSectionRatio(spec), pipeSectionSoftness(spec)) : roundedTriangleSection(pipeSectionSoftness(spec));
    const k = radius * Math.sqrt(Math.PI / unit.area), w = wall / k;
    const c = kind === 'rect' ? rectCore(spec) : triangleCore(spec);
    const rhoIn = c.rho > 1e-9 ? Math.max(c.rho - w, c.rho * 1e-3) : 0;
    const inset = w - c.rho + rhoIn;
    const built = kind === 'rect'
      ? (c.cw - inset > 0 && c.ch - inset >= 0 ? rectFromCore(c.cw - inset, c.ch - inset, rhoIn) : null)
      : (c.ri - inset > 0 ? triangleFromCore(c.ri - inset, rhoIn) : null);
    if (built && built.crv.ctrlPts.length === unit.crv.ctrlPts.length) return scaleSection(built.crv, k, k);
  }
  const inner = offsetCurve2D(local, wall, [0, 0, 1]);
  inner.ctrlPts = inner.ctrlPts.map((p) => [p[0], p[1], 0, p.length > 3 ? p[3] : 1]);
  return inner;
}

// The frame options a section is swept with. Round keeps Pipe's own frames;
// any other section is carried on a rotation-minimizing frame, and a teardrop's
// tip is held toward `up`.
export function pipeSectionFrameOpts(spec) {
  const kind = pipeSectionKind(spec);
  if (kind === 'round') return {};
  if (kind === 'teardrop') return { transport: 'rmf', up: unitOr(spec.up, [0, 0, 1]) };
  return { transport: 'rmf' };
}

// A cap on a section's end. `outer` and `inner` are local sections with the
// same knots (inner null: the cap closes to the center). `meridian` is a curve
// whose control points are [t, a, 0, w]: t = 0 is the outer wall, t = 1 the
// inner one (or the center), a the height along `axisDir`.
export function pipeSectionCapSurface(frame, outer, inner, meridian, axisDir) {
  if (inner && inner.ctrlPts.length !== outer.ctrlPts.length) throw new Error('a section cap needs inner and outer sections with the same control points');
  const ctrlNet = outer.ctrlPts.map((o, i) => {
    const q = inner ? inner.ctrlPts[i] : [0, 0, 0, o[3]];
    return meridian.ctrlPts.map(([t, a, , wm]) => {
      const x = o[0] * (1 - t) + q[0] * t, y = o[1] * (1 - t) + q[1] * t;
      const p = psAdd(frame.origin, psAdd(psAdd(psScale(frame.xAxis, x), psScale(frame.yAxis, y)), psScale(axisDir, a)));
      return [...p, (o[3] ?? 1) * (wm ?? 1)];
    });
  });
  return { degU: outer.degree, knotsU: outer.knots.slice(), degV: meridian.degree, knotsV: meridian.knots.slice(), ctrlNet };
}

// A quarter-circle meridian: the dome over a section, `height` tall.
export function pipeDomeMeridian(height) {
  return { degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrlPts: [[0, 0, 0, 1], [0, height, 0, Math.SQRT1_2], [1, height, 0, 1]] };
}

// The Blend cap's meridian between an outer and an inner wall, with the same
// fillets pipeBlendCapSurface revolves: its profile drawn in (r, a), then r
// mapped to t across the wall.
export function pipeBlendMeridian(outerRadius, innerRadius, outerFilletRadius, innerFilletRadius) {
  const wall = outerRadius - innerRadius;
  if (!(wall > 0)) throw new Error('a blend cap needs an inner wall inside the outer one');
  const res = pipeBlendCapProfile({ origin: [0, 0, 0], xAxis: [1, 0, 0] }, outerRadius, innerRadius, [0, 0, 1], outerFilletRadius, innerFilletRadius);
  const meridian = { degree: res.profile.degree, knots: res.profile.knots.slice(), ctrlPts: res.profile.ctrlPts.map((p) => [(outerRadius - p[0]) / wall, p[2], 0, p[3] ?? 1]) };
  return { meridian, appliedOuterFilletRadius: res.appliedOuterFilletRadius, appliedInnerFilletRadius: res.appliedInnerFilletRadius };
}

function sampleClosed(crv, n) {
  const u0 = crv.knots[0], u1 = crv.knots[crv.knots.length - 1];
  const out = [];
  for (let i = 0; i < n; i++) out.push(curvePoint(crv, u0 + ((u1 - u0) * i) / n));
  return out;
}
function psSignedArea(pts) {
  let s = 0;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) s += pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1];
  return s / 2;
}
// The area centroid of a planar polygon with normal n (fan from the first point).
function polygonCentroid(pts, n) {
  let A = 0, c = [0, 0, 0];
  for (let i = 1; i + 1 < pts.length; i++) {
    const a = psDot(psCross(psSub(pts[i], pts[0]), psSub(pts[i + 1], pts[0])), n) / 2;
    const g = psScale(psAdd(psAdd(pts[0], pts[i]), pts[i + 1]), 1 / 3);
    A += a; c = psAdd(c, psScale(g, a));
  }
  return Math.abs(A) > 1e-12 ? psScale(c, 1 / A) : psScale(pts.reduce((s, p) => psAdd(s, p), [0, 0, 0]), 1 / pts.length);
}
function psReverse(crv) {
  const k = crv.knots, a = k[0], b = k[k.length - 1];
  return { degree: crv.degree, knots: k.map((x) => a + b - x).reverse(), ctrlPts: crv.ctrlPts.slice().reverse() };
}
function rotateMinimally3(r, a, b) {
  const k = psCross(a, b), s2 = psDot(k, k), c = psDot(a, b);
  if (s2 < 1e-24) return r;
  return psAdd(psAdd(psScale(r, c), psCross(k, r)), psScale(k, (psDot(k, r) * (1 - c)) / s2));
}
function unitOr(v, fallback) {
  if (!Array.isArray(v) || v.length < 3 || !v.every(Number.isFinite)) return fallback;
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : fallback;
}
function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, Number(x))); }
function psAdd(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function psSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function psScale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function psDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function psCross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
