// .3dm interchange — conversion between this kernel's own P&T-standard NURBS
// representation and rhino3dm/OpenNURBS's representation. It lives
// OUTSIDE kernel/: everything under kernel/ is implemented from the
// published literature — Piegl & Tiller above all, and alongside it Catmull
// & Clark, Stam, Loop & Schaefer, Halstead/Kass/DeRose, Sederberg & Parry,
// Patrikalakis & Maekawa, Pharr/Jakob/Humphreys and the others each module
// cites by name — with no code derived from another implementation. This
// module, by contrast, is attributed, vendored MIT infrastructure
// (rhino3dm, McNeel), the same relationship vendor/three has to the app.
//
// Every function here takes a `rhino` instance as its first argument
// (the awaited rhino3dm() module object) rather than importing rhino3dm
// itself — this keeps the module isomorphic between a Node test environment
// (rhino3dm installed as a non-shipped devDependency) and the app's own
// worker (the vendored vendor/rhino3dm/rhino3dm.module.js), with one
// implementation, not two.
//
// Two conversion rules this module rests on, verified against rhino3dm's
// behavior (its .d.ts is incomplete; the comments below say what was
// verified):
//
// 1. Knot vector length. Our clamped knot vector has length n+p+1
//    (n = control point count, p = degree) — the P&T convention.
//    rhino3dm/OpenNURBS's internal knot vector has length n+p-1: it drops
//    the first and last entry of our array (both of which, on a clamped
//    curve, are exact duplicates of their neighbor, so no information is
//    lost). Export: `ourKnots.slice(1, -1)`. Import: prepend the reduced
//    array's first element again and append its last element again.
//
// 2. Control point weight convention. Our ctrlPts[i] = [x,y,z,w] stores the
//    Euclidean (dehomogenized) position plus a separate weight:
//    kernel/curve.mjs's curvePoint calls toHomogeneous() to convert to the
//    homogeneous form before evaluating. rhino3dm's
//    NurbsCurvePointList/NurbsSurfacePointList .get()/.set() instead use the
//    pre-multiplied homogeneous form (X,Y,Z,W) = (w*x, w*y, w*z, w).
//    Export: `[x*w, y*w, z*w, w]`. Import: `[X/W, Y/W, Z/W, W]`.

export function ourKnotsToRhino(knots) {
  return knots.slice(1, knots.length - 1);
}

export function rhinoKnotsToOurs(reduced) {
  return [reduced[0], ...reduced, reduced[reduced.length - 1]];
}

// Unclamped knots
//
// A periodic Rhino curve or surface (a torus, a circle drawn periodic, any
// closed freeform Rhino stores as "periodic") carries a uniform knot vector
// with no end multiplicity: its first and last control points are not the
// ends of the curve, the last `degree` points repeat the first `degree`, and
// a closure test on the end points or end rows reads it as open. Every
// consumer here assumes the clamped convention of rule 1, so an unclamped
// direction is clamped on import: the domain's two ends are inserted (Boehm)
// until each has multiplicity p, the parts outside the domain are dropped,
// and the result is the identical curve over [U[p], U[n]] with p+1 equal
// knots at each end. A periodic input comes out closed with a seam: its first
// and last points coincide.

function knotsClamped(knots, p) {
  const m = knots.length - 1;
  const span = Math.abs(knots[m] - knots[0]) || 1;
  const eps = 1e-12 * span;
  for (let i = 1; i <= p; i++) {
    if (Math.abs(knots[i] - knots[0]) > eps) return false;
    if (Math.abs(knots[m - i] - knots[m]) > eps) return false;
  }
  return true;
}

// One Boehm insertion of `u` into homogeneous points `P` ([wx, wy, wz, w]).
function insertKnotOnce(p, U, P, u) {
  const n = P.length - 1;
  let k = p;
  while (k + 1 < U.length - 1 && U[k + 1] <= u) k++;
  let s = 0;
  for (let i = 0; i < U.length; i++) if (U[i] === u) s++;
  const Q = [];
  for (let i = 0; i <= n + 1; i++) {
    if (i <= k - p) Q.push(P[i].slice());
    else if (i > k - s) Q.push(P[i - 1].slice());
    else {
      const a = (u - U[i]) / (U[i + p] - U[i]);
      Q.push(P[i].map((c, d) => a * c + (1 - a) * P[i - 1][d]));
    }
  }
  const V = [...U.slice(0, k + 1), u, ...U.slice(k + 1)];
  return { U: V, P: Q };
}

function multiplicity(U, u) { let s = 0; for (const x of U) if (x === u) s++; return s; }

// Clamp one direction: `P` homogeneous, returns { U, P } clamped on [U[p], U[n]].
function clampHomogeneous(p, U, P) {
  const a = U[p], b = U[P.length];
  let cur = { U: U.slice(), P: P.map((x) => x.slice()) };
  while (multiplicity(cur.U, a) < p) cur = insertKnotOnce(p, cur.U, cur.P, a);
  while (multiplicity(cur.U, b) < p) cur = insertKnotOnce(p, cur.U, cur.P, b);
  const r = cur.U.indexOf(a);
  const t = cur.U.indexOf(b);
  return {
    U: [a, ...cur.U.slice(r, t + p), b],
    P: cur.P.slice(r - 1, t),
  };
}

const toH = ([x, y, z, w]) => [x * w, y * w, z * w, w];
const fromH = ([X, Y, Z, W]) => [X / W, Y / W, Z / W, W];

export function clampCurveKnots(crv) {
  const { degree: p, knots, ctrlPts } = crv;
  if (knotsClamped(knots, p)) return crv;
  const c = clampHomogeneous(p, knots, ctrlPts.map(toH));
  return { degree: p, knots: c.U, ctrlPts: c.P.map(fromH) };
}

export function clampSurfaceKnots(srf) {
  let { degU, degV, knotsU, knotsV, ctrlNet } = srf;
  if (!knotsClamped(knotsV, degV)) {
    let outV = null;
    ctrlNet = ctrlNet.map((row) => { const c = clampHomogeneous(degV, knotsV, row.map(toH)); outV = c.U; return c.P.map(fromH); });
    knotsV = outV;
  }
  if (!knotsClamped(knotsU, degU)) {
    const nv = ctrlNet[0].length;
    const cols = [];
    let outU = null;
    for (let j = 0; j < nv; j++) {
      const c = clampHomogeneous(degU, knotsU, ctrlNet.map((row) => toH(row[j])));
      outU = c.U; cols.push(c.P.map(fromH));
    }
    ctrlNet = cols[0].map((_, i) => cols.map((col) => col[i]));
    knotsU = outU;
  }
  return { degU, degV, knotsU, knotsV, ctrlNet };
}

// Curve

// Our curve: { degree, knots, ctrlPts: [[x,y,z,w], ...] }
export function curveToRhino(rhino, crv) {
  const n = crv.ctrlPts.length;
  const nc = new rhino.NurbsCurve(3, true, crv.degree + 1, n);
  const knots = nc.knots();
  const reduced = ourKnotsToRhino(crv.knots);
  for (let i = 0; i < reduced.length; i++) knots.set(i, reduced[i]);
  const pts = nc.points();
  for (let i = 0; i < n; i++) {
    const [x, y, z, w] = crv.ctrlPts[i];
    pts.set(i, [x * w, y * w, z * w, w]);
  }
  return nc;
}

// Our control point is Euclidean plus a weight, never the premultiplied
// homogeneous form rhino3dm's point lists use (see rule 2 at the top of this
// file; confusing the two writes a file that opens and is subtly the wrong
// shape). So a control point's position is its first three components, with
// no division.
function euclideanCtrlPt(cp) {
  return [cp[0], cp[1], cp[2]];
}

// rhinoCrv: a rhino.NurbsCurve (or any rhino.Curve exposing .toNurbsCurve() —
// the caller is responsible for that cast; this function only reads a
// NurbsCurve's knots()/points()).
export function curveFromRhino(rhinoCrv) {
  const degree = rhinoCrv.degree;
  const knotList = rhinoCrv.knots();
  const reduced = [];
  for (let i = 0; i < knotList.count; i++) reduced.push(knotList.get(i));
  const knots = rhinoKnotsToOurs(reduced);
  const ptList = rhinoCrv.points();
  const ctrlPts = [];
  for (let i = 0; i < ptList.count; i++) {
    const [X, Y, Z, W] = ptList.get(i);
    ctrlPts.push([X / W, Y / W, Z / W, W]);
  }
  return clampCurveKnots({ degree, knots, ctrlPts });
}

// Analytic curve kinds
//
// A Circle, an Arc, a Line and a Polyline are four different objects in this
// app. Written as a plain NurbsCurve the geometry is exact but the kind is
// lost: a circle comes back with no center and no radius, as a freeform curve
// that happens to close, and Rhino reads it the same way.
//
// What OpenNURBS can and cannot carry, measured against rhino3dm 8.17.0 rather
// than read off the .d.ts (which is wrong in both directions here):
//   · ON_LineCurve and ON_PolylineCurve author directly and survive the file.
//   · ON_ArcCurve carries a circle and an arc — one class, the sweep is the
//     only difference, which is exactly how this app models the pair. Its
//     factories `ArcCurve.createFromArc` / `createFromCircle` exist and are
//     absent from the .d.ts entirely; the only ArcCurve constructor the
//     bindings expose is a copy constructor, so without those two statics an
//     arc could not be authored.
//   · `objects().addCircle` / `addArc` do not keep the kind — both convert to
//     an ON_NurbsCurve on the way in, verified by reading the written bytes
//     back. Every analytic kind here is therefore built as geometry and added
//     with `addCurve`, which is one route rather than two.
//   · An ellipse cannot make this trip. `addEllipse` exists, but the binding
//     exposes `isEllipse()` and no tryGetEllipse at all, so an ellipse's own
//     center and two radii cannot be recovered from a curve — ours or Rhino's.
//     An Ellipse and a Squircle stay plain NURBS curves, and are reported as
//     such (curveKind null) rather than being passed off as circles.
//
// An arc is a circle with a sweep, and getting that backwards writes closed
// circles where arcs belong. The sweep is the only test: a full turn is a
// circle, anything else is an arc. It is asked of the angle domain the arc
// itself declares, never of whether the two ends happen to meet — no tolerance
// on the endpoints separates a small arc from a circle drawn imprecisely.
const FULL_TURN_TOLERANCE = 1e-9; // radians; the same bound the app's own circleSweepIsFullTurn uses

/* A near-zero tolerance, not the document tolerance. The model tolerance is
   the wrong one to hand OpenNURBS's IsArc/IsCircle: at 0.001 mm a hand-drawn
   curve that passes near a circle is rewritten as that circle, moving the
   geometry by up to the tolerance and handing the modeler back a center and
   a radius nobody drew. A curve within 1e-9 mm of a
   circle is a circle for every purpose, and nothing reaches that by accident. */
const ANALYTIC_TOLERANCE = 1e-9;

// What kind of curve this is, asked of OpenNURBS. Takes any rhino Curve
// (an ON_ArcCurve straight out of a Rhino file, or the NurbsCurve this module
// built from our own control points — the answer is the same either way,
// because it is a question about the geometry and not about the object class
// the file happened to store).
//
// Returns null for anything that is not one of the four, plus, for the ones
// that are, both the OpenNURBS analytic object (so the export side can write it
// without re-deriving a plane from numbers, which is where a tilted frame gets
// silently flattened) and the plain-data fields the import side reports.
//
// The field names mirror the app's own object fields one for one —
// circleCenter/circleAxes/circleRadius/circleStart/circleEnd, lineStart/
// lineEnd, polylinePoints/polylineClosed — so nothing has to translate a
// second vocabulary on the way in.
function analyticCurveOf(crv, tolerance = ANALYTIC_TOLERANCE) {
  if (!crv || typeof crv.tryGetArc !== 'function') return null;
  try {
    const arc = crv.tryGetArc(tolerance);
    if (arc) {
      const [a0, a1] = arc.angleDomain;
      const sweep = a1 - a0;
      const fullTurn = Math.abs(Math.abs(sweep) - Math.PI * 2) <= FULL_TURN_TOLERANCE;
      const plane = arc.plane;
      return {
        curveKind: fullTurn ? 'circle' : 'arc',
        arc,
        fields: {
          circleCenter: [arc.center[0], arc.center[1], arc.center[2]],
          circleAxes: { xAxis: plane.xAxis.slice(0, 3), yAxis: plane.yAxis.slice(0, 3) },
          circleRadius: arc.radius,
          circleStart: a0,
          circleEnd: a1,
        },
      };
    }
    const pl = crv.tryGetPolyline();
    if (pl && pl.count >= 2) {
      const points = [];
      for (let i = 0; i < pl.count; i++) { const p = pl.get(i); points.push([p[0], p[1], p[2]]); }
      /* A closed polyline's control polygon repeats its first point at the end;
         the app's own `polylinePoints` stores each vertex once. Handing the
         repeat back would grow one duplicate vertex per save/open cycle. Three
         distinct vertices is the floor for a closed loop — below that a
         first-equals-last chain is a degenerate there-and-back, not a polygon. */
      const closed = points.length >= 4 && samePoint3(points[0], points[points.length - 1]);
      if (closed) points.pop();
      return {
        curveKind: points.length === 2 && !closed ? 'line' : 'polyline',
        polyline: pl,
        fields: points.length === 2 && !closed
          ? { lineStart: points[0], lineEnd: points[1] }
          : { polylinePoints: points, polylineClosed: closed },
      };
    }
  } catch {
    /* A detector that throws must not cost the curve — the caller falls back
       to the plain NURBS path, which every curve can always take. */
    return null;
  }
  return null;
}

// The analytic kind as OpenNURBS geometry, ready for objects().addCurve.
// A circle, an arc and a polyline are built from the analytic object the
// detector already holds rather than from its plain fields: rebuilding a plane
// out of a center and two axes is exactly where a tilted frame turns into a
// world-XY one. A line has no frame to lose — two endpoints are the line.
function analyticCurveToRhino(rhino, analytic) {
  if (!analytic) return null;
  if (analytic.curveKind === 'circle' || analytic.curveKind === 'arc') {
    // One call for both. A full-turn ON_Arc makes an ON_ArcCurve that reports
    // isCompleteCircle, so the circle/arc distinction lives in the sweep and
    // nowhere else — the same single object the app models them as.
    return rhino.ArcCurve.createFromArc(analytic.arc);
  }
  if (analytic.curveKind === 'line') {
    return new rhino.LineCurve(analytic.fields.lineStart, analytic.fields.lineEnd);
  }
  if (analytic.curveKind === 'polyline') {
    return new rhino.PolylineCurve(analytic.polyline);
  }
  return null;
}

/* The parameterization is part of what was sent. Each analytic form has its own
   natural domain — a line and an arc by arc length, a polyline by vertex index
   — so writing one re-bases the curve's knots even though its shape and its
   analytic parameters are untouched. That is a silent change to a field the
   caller can read back, so the source curve's own domain is restored: adding
   the kind takes nothing away. */
function curveDomain(crv) {
  const knots = crv && crv.knots;
  const d = crv && crv.degree;
  if (!Array.isArray(knots) || !Number.isFinite(d)) return null;
  const u0 = knots[d], u1 = knots[knots.length - 1 - d];
  return Number.isFinite(u0) && Number.isFinite(u1) && u1 > u0 ? [u0, u1] : null;
}

// PolyCurve

/* A PolyCurve's segments in order, a nested one's in its place. Each arrives as its NURBS form plus the kind the app
   holds it as: 'Line', 'Polyline', or 'SketchCurve' for an arc or a freeform span. */
function polyCurveSegments(rhino, pc, out = []) {
  for (let i = 0; i < pc.segmentCount; i++) {
    const seg = pc.segmentCurve(i), name = seg.constructor.name;
    if (name === 'PolyCurve') { polyCurveSegments(rhino, seg, out); continue; }
    const crv = curveFromRhino(seg.toNurbsCurve());
    let type = 'SketchCurve';
    if (name === 'LineCurve') type = 'Line';
    else if (name === 'PolylineCurve') type = 'Polyline';
    out.push({ type, ...crv });
  }
  return out;
}

/* A segment as the curve class its kind names: a line, a polyline, an arc where the points still make one, else NURBS. */
function segmentToRhino(rhino, seg) {
  const at = (p) => [p[0], p[1], p[2]];
  if (seg.type === 'Line' && seg.ctrlPts.length === 2) return new rhino.LineCurve(at(seg.ctrlPts[0]), at(seg.ctrlPts[1]));
  if (seg.type === 'Polyline' && seg.degree === 1) return polylineCurveOf(rhino, seg.ctrlPts.map(at));
  const nc = curveToRhino(rhino, seg);
  const analytic = analyticCurveOf(nc);
  const geo = analytic && (analytic.curveKind === 'arc' || analytic.curveKind === 'circle') ? analyticCurveToRhino(rhino, analytic) : nc;
  const domain = curveDomain(seg);
  if (domain) geo.domain = domain;
  return geo;
}
function polylineCurveOf(rhino, points) {
  const pl = new rhino.Polyline();
  for (const p of points) pl.add(p[0], p[1], p[2]);
  return new rhino.PolylineCurve(pl);
}

// The segments as one ON_PolyCurve, or null where OpenNURBS will not chain them.
function polyCurveToRhino(rhino, segments) {
  const pc = new rhino.PolyCurve();
  for (const seg of segments) if (!pc.appendSegment(segmentToRhino(rhino, seg))) return null;
  return pc;
}

// Surface

// Our surface: { degU, degV, knotsU, knotsV, ctrlNet: [i][j] = [x,y,z,w] }
export function surfaceToRhino(rhino, srf) {
  const nu = srf.ctrlNet.length;
  const nv = srf.ctrlNet[0].length;
  const ns = rhino.NurbsSurface.create(3, true, srf.degU + 1, srf.degV + 1, nu, nv);
  const knotsU = ns.knotsU();
  const redU = ourKnotsToRhino(srf.knotsU);
  for (let i = 0; i < redU.length; i++) knotsU.set(i, redU[i]);
  const knotsV = ns.knotsV();
  const redV = ourKnotsToRhino(srf.knotsV);
  for (let i = 0; i < redV.length; i++) knotsV.set(i, redV[i]);
  const pts = ns.points();
  for (let i = 0; i < nu; i++) {
    for (let j = 0; j < nv; j++) {
      const [x, y, z, w] = srf.ctrlNet[i][j];
      pts.set(i, j, [x * w, y * w, z * w, w]);
    }
  }
  return ns;
}

// rhinoSrf: a rhino.NurbsSurface (or any rhino.Surface exposing a cast
// the caller has already performed — same convention as curveFromRhino).
export function surfaceFromRhino(rhinoSrf) {
  const degU = rhinoSrf.orderU - 1;
  const degV = rhinoSrf.orderV - 1;
  const knotsUList = rhinoSrf.knotsU();
  const redU = [];
  for (let i = 0; i < knotsUList.count; i++) redU.push(knotsUList.get(i));
  const knotsU = rhinoKnotsToOurs(redU);
  const knotsVList = rhinoSrf.knotsV();
  const redV = [];
  for (let i = 0; i < knotsVList.count; i++) redV.push(knotsVList.get(i));
  const knotsV = rhinoKnotsToOurs(redV);
  const ptList = rhinoSrf.points();
  const nu = ptList.countU;
  const nv = ptList.countV;
  const ctrlNet = [];
  for (let i = 0; i < nu; i++) {
    const row = [];
    for (let j = 0; j < nv; j++) {
      const [X, Y, Z, W] = ptList.get(i, j);
      row.push([X / W, Y / W, Z / W, W]);
    }
    ctrlNet.push(row);
  }
  return clampSurfaceKnots({ degU, degV, knotsU, knotsV, ctrlNet });
}

// Brep trim boundaries

// A face's trim loops: each trim's 3-D edge as a polyline, and beside it the
// trim's own 2-D curve sampled in the surface's (u,v) (BrepTrim.uvSamples,
// vendor/rhino3dm/brep_authoring.patch; absent from the stock build). The 2-D
// curve says which side of a seam and which parameter at a pole a point is on,
// which the 3-D edge alone cannot.
//
// Joining the two is not done here. It needs
// closestPointOnSurface, which lives in the kernel — and this module runs
// inside the I/O worker, whose module graph is precached by sw.js and contains
// no kernel modules at all. Importing one would add an offline-breaking fetch
// to satisfy a computation the main thread can already do, where the kernel is
// inlined. So this stays what the rest of the file is: format reading.
//
// Sampling is driven by deviation, not by span count. The polyline this
// produces becomes the face's boundary, so its error is a permanent property
// of the imported geometry — and a polyline inscribed in a curve always
// under-measures the region it bounds. A count derived from spans gets that
// silently wrong: a radius-5 circle sampled at 12 points encloses exactly
// 75.0000 against the disc's 78.5398, a 4.5% shortfall that looks like a
// plausible boundary.
//
// So each segment is bisected while its midpoint sits further from the chord
// than the file's own model tolerance, which ties the error to the number the
// file itself declares as meaningful. A straight edge terminates immediately
// at two points; a circle refines until it is a circle. A span is split while
// its midpoint leaves the chord's midpoint, or a quarter point leaves the chord
// (an S-shaped span passes through the middle of its own chord) or one of the
// curve's knots inside it does, so no knot span hides between samples. The point
// cap only bounds pathological input; reaching it refuses the edge.
const MAX_EDGE_POINTS = 1 << 17;
function distanceToSegment(p, a, b) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], len = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const t = len > 0 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / len)) : 0;
  return Math.hypot(p[0] - a[0] - t * d[0], p[1] - a[1] - t * d[1], p[2] - a[2] - t * d[2]);
}
function knotsInside(edge, t0, t1) {
  try {
    const list = edge.toNurbsCurve().knots(), out = [];
    for (let i = 0; i < list.count; i++) {
      const k = list.get(i);
      if (k > t0 + (t1 - t0) * 1e-9 && k < t1 - (t1 - t0) * 1e-9 && k !== out[out.length - 1]) out.push(k);
    }
    return out;
  } catch { return []; }
}
function sampleRhinoEdge(edge, reversed, tolerance) {
  const dom = edge.domain;
  const t0 = dom[0], t1 = dom[1];
  const at = (t) => { const p = edge.pointAt(t); return [p[0], p[1], p[2]]; };
  const tol = Math.max(tolerance || 0, 1e-9);
  const knots = knotsInside(edge, t0, t1).map((t) => ({ t, p: at(t) }));
  const pts = [at(t0)];
  // Explicit stack rather than recursion: a near-degenerate edge can subdivide
  // deeply, and blowing the call stack inside an import is a worse failure
  // than a coarse curve.
  const stack = [[t0, t1]];
  while (stack.length && pts.length < MAX_EDGE_POINTS) {
    const [a, b] = stack.pop();
    const pa = pts[pts.length - 1];
    const pb = at(b);
    const m = 0.5 * (a + b);
    const pm = at(m);
    // Distance from the true midpoint to the chord's own midpoint — the
    // sagitta. Cheaper than a point-to-segment distance and identical to it
    // for the shallow arcs subdivision converges to.
    const cx = 0.5 * (pa[0] + pb[0]), cy = 0.5 * (pa[1] + pb[1]), cz = 0.5 * (pa[2] + pb[2]);
    const flat = Math.hypot(pm[0] - cx, pm[1] - cy, pm[2] - cz) <= tol
      && distanceToSegment(at(0.5 * (a + m)), pa, pb) <= tol && distanceToSegment(at(0.5 * (m + b)), pa, pb) <= tol
      && knots.every((k) => k.t <= a || k.t >= b || distanceToSegment(k.p, pa, pb) <= tol);
    if (!flat && (b - a) > 1e-12) { stack.push([m, b], [a, m]); }
    else { pts.push(pb); }
  }
  // Hitting the cap means the walk stopped before the edge's end, so the
  // polyline does not reach the next trim's start and the loop it belongs to
  // would close across a gap — a boundary that is wrong rather than coarse.
  if (stack.length) return null;
  return reversed ? pts.reverse() : pts;
}

// Every loop of one face, in the order Rhino stores them, each as a closed 3-D
// polyline plus the loop's own kind. Returns null when the face has no
// readable loop structure at all (an old rhino3dm build with no trim API is
// that case, and the caller falls back to the untrimmed panel rather than
// throwing).
//
// `outer` is taken from Rhino's own loopType and not inferred from area:
// a face whose outer loop is the full parametric rectangle and a face trimmed
// down to a sliver are both legitimate, and area-ranking guesses wrong exactly
// where a hole approaches the size of its face.
function spansSurface(face, points, tolerance) {
  const box = face.underlyingSurface?.()?.getBoundingBox?.();
  if (!box || !points.length) return false;
  const size = Math.hypot(...[0, 1, 2].map((k) => box.max[k] - box.min[k]));
  const reach = Math.hypot(...[0, 1, 2].map((k) => Math.max(...points.map((p) => p[k])) - Math.min(...points.map((p) => p[k]))));
  return size <= reach + 10 * (tolerance || 0);
}
// How far the file records each vertex standing off the edges that end on it, by edge index.
const cornerTolerances = new WeakMap();
function cornerToleranceOf(brep, edgeIndex) {
  let at = cornerTolerances.get(brep);
  if (!at) {
    cornerTolerances.set(brep, at = new Map());
    const vertices = brep.vertices?.();
    for (let i = 0; i < (vertices?.count || 0); i++) {
      const v = vertices.get(i), own = v.tolerance;
      if (own > 0) for (const e of v.edgeIndices || []) at.set(e, Math.max(at.get(e) || 0, own));
    }
  }
  return at.get(edgeIndex) || 0;
}
export function faceTrimLoopsFromRhino(brep, face, tolerance, withFine = false) {
  const loops = face.loops;
  if (!loops || typeof loops.count !== 'number') return null;
  const edges = brep.edges();
  const out = [];
  for (let i = 0; i < loops.count; i++) {
    const loop = loops.get(i);
    const trims = loop.trims;
    if (!trims || !trims.count) continue;
    const kindName = loop.loopType && loop.loopType.constructor ? loop.loopType.constructor.name : '';
    const kind = kindName.replace('BrepLoopType_', '').toLowerCase() || 'unknown';
    const polyline = [];
    const parts = [];
    const used = new Set();
    let readable = true, traced = true, seam = false, loosest = 0, corner = 0;
    for (let j = 0; j < trims.count; j++) {
      const trim = trims.get(j);
      const flat = typeof trim.uvSamples === 'function' ? trim.uvSamples(32) : [];
      const uv = [];
      for (let k = 0; k + 1 < flat.length; k += 2) uv.push([flat[k], flat[k + 1]]);
      if (uv.length < 2) traced = false;
      // A singular trim (a pole, where a whole surface edge collapses to one
      // point) names no edge: no 3-D curve to walk, but its 2-D curve is the
      // stretch of the loop along the collapsed side.
      if (trim.edgeIndex < 0 || trim.edgeIndex >= edges.count) { parts.push({ points: null, uv }); continue; }
      // An edge the loop walks twice is the surface's seam.
      if (used.has(trim.edgeIndex)) seam = true;
      used.add(trim.edgeIndex);
      let pts, own = 0;
      try {
        const edge = edges.get(trim.edgeIndex);
        // How far the file records this edge standing off its faces; unset is negative.
        own = edge.tolerance > 0 ? edge.tolerance : 0;
        pts = sampleRhinoEdge(edge, !!trim.isReversed, tolerance);
      }
      catch (e) { readable = `an edge could not be read (${(e && e.message) || e})`; break; }
      if (!pts) { readable = 'an edge is too long for the file tolerance to be sampled'; break; }
      // The same edge at half the tolerance, for a solid that does not close on
      // these: each face draws its own straight step in (u,v) between two
      // samples, and the two have to stay within the tolerance of one another.
      let fine = null;
      if (withFine) { try { fine = sampleRhinoEdge(edges.get(trim.edgeIndex), !!trim.isReversed, tolerance / 2); } catch { fine = null; } }
      parts.push({ points: pts, uv, ...(fine && fine.length > pts.length ? { fine } : {}), ...(own ? { tolerance: own } : {}) });
      loosest = Math.max(loosest, own);
      corner = Math.max(corner, cornerToleranceOf(brep, trim.edgeIndex));
      // Drop the joint duplicate: consecutive trims share a vertex, and two
      // edges' own ends meet there only to within the file's tolerance. Keeping
      // both leaves a segment shorter than that tolerance, pointing anywhere,
      // and it crosses its neighbor.
      const start = polyline.length && nearPoint3(polyline[polyline.length - 1], pts[0], tolerance) ? 1 : 0;
      for (let k = start; k < pts.length; k++) polyline.push(pts[k]);
    }
    // A loop that cannot be read refuses its face by name; without it a hole would fill.
    if (readable !== true) { out.push({ kind, polyline: [], unread: readable }); continue; }
    // Closed by convention everywhere else in this project's loop handling —
    // so the repeated last point is dropped rather than carried.
    if (polyline.length > 2 && nearPoint3(polyline[0], polyline[polyline.length - 1], tolerance)) polyline.pop();
    // An outer boundary that comes to nothing would leave the face whole without a
    // word. On a sliver thinner than the tolerance it spans the whole surface, and
    // whole is what the face is.
    if (polyline.length < 3 && kind === 'outer' && !spansSurface(face, polyline, tolerance)) out.push({ kind, polyline: [], unread: 'its edges come to fewer than three places' });
    if (polyline.length >= 3) out.push({ kind, polyline, ...(traced ? { trims: parts } : {}), ...(seam ? { seam } : {}), ...(loosest ? { tolerance: loosest } : {}), ...(corner ? { cornerTolerance: corner } : {}) });
  }
  return out.length ? out : null;
}

// One Brep as an exchange body (kernel/exchange.mjs), with its real
// topology: every face's surface, every edge's 3-D curve, the trims of each
// loop by edge index and direction, singular trims at poles, the vertices,
// and each face's orientation. No pcurve goes in the record: every trim
// carries `curve: null` and the tessellator projects the shared 3-D edge
// onto each face instead. That is what keeps the result watertight by
// construction: the edge is cut once and both faces use its points.
// Returns { body } or { body: null, reason } when the Brep has no readable
// loop structure.
export function exchangeBodyFromRhinoBrep(brep, opts = {}) {
  const tolerance = opts.tolerance ?? null;
  const faces = brep.faces(), edges = brep.edges(), verts = brep.vertices();
  if (!faces || !edges || !verts) return { body: null, reason: 'this rhino3dm build exposes no Brep topology' };
  const vertices = [];
  for (let i = 0; i < verts.count; i++) { const p = verts.get(i).location; vertices.push([p[0], p[1], p[2]]); }
  const edgeOut = [];
  for (let i = 0; i < edges.count; i++) {
    const e = edges.get(i);
    const nc = e.toNurbsCurve();
    const curve = curveFromRhino(nc);
    const out = { curve, start: null, end: null };
    if (tolerance != null) out.tolerance = tolerance;
    edgeOut.push(out);
  }
  const surfaces = [], faceOut = [];
  for (let fi = 0; fi < faces.count; fi++) {
    const f = faces.get(fi);
    const ns = f.underlyingSurface().toNurbsSurface();
    if (!ns) return { body: null, reason: `face ${fi} has no NURBS form` };
    surfaces.push(surfaceFromRhino(ns));
    const loops = f.loops;
    if (!loops || typeof loops.count !== 'number') return { body: null, reason: 'this rhino3dm build exposes no trim loops' };
    const outLoops = [];
    for (let li = 0; li < loops.count; li++) {
      const loop = loops.get(li);
      const kindName = loop.loopType && loop.loopType.constructor ? loop.loopType.constructor.name : '';
      const kind = kindName.replace('BrepLoopType_', '').toLowerCase();
      if (kind !== 'outer' && kind !== 'inner') continue;
      const trims = [];
      for (let ti = 0; ti < loop.trims.count; ti++) {
        const t = loop.trims.get(ti);
        if (t.edgeIndex < 0 || t.edgeIndex >= edges.count) {
          trims.push({ singular: true, vertex: t.startVertexIndex, point: vertices[t.startVertexIndex], curve: null });
          continue;
        }
        const reversed = !!t.isReversed;
        const e = edgeOut[t.edgeIndex];
        // An edge's vertices, read off the first trim that uses it.
        if (!e.vertices) e.vertices = reversed ? [t.endVertexIndex, t.startVertexIndex] : [t.startVertexIndex, t.endVertexIndex];
        trims.push({ edgeIndex: t.edgeIndex, reversed, curve: null });
      }
      if (trims.length) outLoops.push({ loopType: kind, trims });
    }
    // The outer loop first, as the exchange record requires.
    outLoops.sort((a, b) => (a.loopType === 'outer' ? 0 : 1) - (b.loopType === 'outer' ? 0 : 1));
    if (!outLoops.length || outLoops[0].loopType !== 'outer') return { body: null, reason: `face ${fi} has no outer loop` };
    faceOut.push({ surfaceIndex: fi, reversed: !!f.orientationIsReversed, loops: outLoops });
  }
  for (const e of edgeOut) {
    if (!e.vertices) e.vertices = null;
    if (!e.vertices) {
      // An edge no trim uses still needs its two ends.
      const c = e.curve, a = c.ctrlPts[0], b = c.ctrlPts[c.ctrlPts.length - 1];
      e.start = [a[0], a[1], a[2]]; e.end = [b[0], b[1], b[2]];
      delete e.vertices;
    } else { delete e.start; delete e.end; }
  }
  return { body: { surfaces, vertices, edges: edgeOut, faces: faceOut } };
}

function nearPoint3(a, b, tolerance) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= Math.max(tolerance || 0, 1e-9);
}

function samePoint3(a, b) {
  return Math.abs(a[0] - b[0]) < 1e-9 && Math.abs(a[1] - b[1]) < 1e-9 && Math.abs(a[2] - b[2]) < 1e-9;
}

// Point

// What kind of geometry this is. rhino3dm's objectType is an embind enum value
// — an opaque object, not a number — so `===` against rhino.ObjectType.X is an
// identity comparison that only holds while both sides come from the same
// module instance, and String()-ing one yields the useless "[object Object]"
// that a skip report should never show. The constructor name is carried by the
// instance itself and survives both, so it is the primary test, with the enum
// identity kept as a secondary that costs nothing when it does work.
export function describeRhinoGeometry(geo) {
  const ctor = geo && geo.constructor && geo.constructor.name;
  if (ctor && ctor !== 'Object') return ctor;
  return 'unrecognized geometry';
}
export function isLinearDimension(rhino, geo) {
  return describeRhinoGeometry(geo) === 'DimLinear' && typeof geo.measurement === 'number';
}
export function isRhinoSubD(rhino, geo) {
  if (describeRhinoGeometry(geo) === 'SubD') return true;
  return rhino.ObjectType && rhino.ObjectType.SubD !== undefined && geo.objectType === rhino.ObjectType.SubD;
}
// A Rhino SubD arrives as its own control net, the cage. Read from the SubD's
// own components so the edge tags travel with it: faces by vertex id, edges by
// their two vertex ids with the tag and sharpness. Component iterators are
// walked with their first/next cursor, dropping the empty id-0 component the
// cursor yields before the first real one (ids start at 1), and bounding the
// walk by count because the cursor aborts when stepped past the end.
//
// Crease weights follow the app's cage convention (cage.creases, keyed
// "lo_hi"): a Crease-tagged edge shared by two faces is a full crease
// (`fullCrease`, the cage's top level); a smooth edge with sharpness s keeps s,
// clamped below the full level. A naked edge is a crease in OpenNURBS by
// definition and needs no entry; vertex tags (corner, dart) are not carried.
//
// The control-net mesh is the fallback for a build whose SubD exposes no
// component readers. It is welded (the second argument true returns 4
// vertices per quad, a cage whose faces share no vertices) and reports
// `creasesLost`.
function cursorAll(it) {
  const out = [];
  // first() lands on the empty id-0 slot; stepping past the last real
  // component aborts the module, so the walk is bounded by count, not by null.
  let c = it.first();
  for (let step = 0; c && step <= it.count; step++) {
    if (c.id > 0) out.push(c);
    if (step < it.count) c = it.next();
  }
  return out;
}
export function subdCageFromRhino(rhino, subd, fullCrease = 3) {
  if (typeof subd.vertices === 'function' && typeof subd.edges === 'function' && typeof subd.faces === 'function') {
    const index = new Map();
    const vertices = cursorAll(subd.vertices()).map((v, i) => { index.set(v.id, i); const p = v.controlNetPoint; return [p[0], p[1], p[2]]; });
    const faces = cursorAll(subd.faces()).map((f) => {
      const loop = [];
      for (let k = 0; k < f.edgeCount; k++) loop.push(index.get(f.vertex(k).id));
      return loop;
    });
    if (!vertices.length || !faces.length) throw new Error('subdCageFromRhino: SubD has no faces');
    if (faces.some((f) => f.some((x) => x === undefined))) throw new Error('subdCageFromRhino: a face names a vertex the SubD lacks');
    const creases = {};
    for (const e of cursorAll(subd.edges())) {
      if (e.faceCount !== 2) continue;
      const a = index.get(e.vertexId(0)), b = index.get(e.vertexId(1));
      if (a === undefined || b === undefined || a === b) continue;
      const w = e.isCrease ? fullCrease : Math.min(Math.max(e.endSharpness(0), e.endSharpness(1)), fullCrease - 0.001);
      if (w > 0) creases[a < b ? `${a}_${b}` : `${b}_${a}`] = w;
    }
    return { cage: { vertices, faces, creases }, creasesLost: false };
  }
  const mesh = rhino.Mesh.createFromSubDControlNet(subd, false);
  if (!mesh) throw new Error('subdCageFromRhino: rhino3dm returned no control net for this SubD');
  const mv = mesh.vertices(), mf = mesh.faces();
  const vertices = [];
  for (let i = 0; i < mv.count; i++) { const p = mv.get(i); vertices.push([p[0], p[1], p[2]]); }
  const faces = [];
  for (let i = 0; i < mf.count; i++) {
    const f = mf.get(i);
    // A mesh face is [a,b,c,d]; a triangle is encoded with its last index
    // repeated, which is a legal cage face only if collapsed to 3.
    faces.push(f[2] === f[3] ? [f[0], f[1], f[2]] : [f[0], f[1], f[2], f[3]]);
  }
  if (!vertices.length || !faces.length) throw new Error('subdCageFromRhino: control net came back empty');
  return { cage: { vertices, faces, creases: {} }, creasesLost: true };
}

export function pointToRhino(p) {
  return [p[0], p[1], p[2]];
}

export function pointFromRhino(p) {
  return [p[0], p[1], p[2]];
}

// Trimmed surface -> ON_Brep

// A trimmed face written as an ON_Brep, using the Brep authoring bindings
// this project adds to rhino3dm (see vendor/rhino3dm/brep_authoring.patch).
// Stock rhino3dm has no way to write a trimmed face.
//
// The trim boundary goes out as a curve when one was fitted, and as a
// polyline when none was. This kernel stores a trim loop as a (u,v) polyline —
// that is what marching produces and what trims, sews and tessellates — so a
// polyline is what can always be written. `kernel/fitcurve.mjs` recovers the
// exact form of such a boundary, but it lives in the kernel and this module
// imports nothing at all: it is reachable from the app and the
// I/O worker both, and the worker's precached module graph contains no kernel.
//
// So the fit happens above, and arrives here as plain data alongside the
// polyline it was fitted to (`fit: { pcurve, edge, tolerance }`). A caller
// with no fitter still gets a valid trimmed Brep; a caller with one gets a
// boundary Rhino re-reads as a curve rather than as facets. Neither path can
// silently become the other, because the polyline is always carried too.
//
// A fitted pcurve and a fitted edge are two independent approximations of
// one boundary, and they do not agree exactly: the surface image of the pcurve
// is not the edge curve, for the same reason a NURBS surface's isocurve image
// of an arbitrary parameter path is not itself a NURBS curve. That disagreement
// is what an ON_Edge's tolerance means, and it is passed in measured rather
// than assumed — see the caller. This is ordinary B-rep practice; every Brep
// Rhino writes carries the same pair.
//
// On the polyline path the 3-D edge is evaluated through rhino3dm itself,
// not through our kernel: `NurbsSurface.pointAt` is available, so the edge
// curve and the pcurve describe the same points without this module
// importing a surface evaluator.
function polylineCurve(rhino, points) {
  const pl = new rhino.Polyline();
  // A zero-length segment makes the whole ON_PolylineCurve invalid, so a point
  // equal to the one before it is not added. Equal to rounding: a run along a
  // pole evaluates to one point many times over, never bit for bit.
  const same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], (a.length > 2 ? a[2] : 0) - (b.length > 2 ? b[2] : 0)) <= 1e-9;
  let last = null;
  for (const p of points) { if (last && same(p, last)) continue; pl.add(p[0], p[1], p.length > 2 ? p[2] : 0); last = p; }
  // Closed loops are stored without the repeated first point everywhere in
  // this project; a trim curve must actually close, so it is added here.
  if (!same(points[0], last)) pl.add(points[0][0], points[0][1], points[0].length > 2 ? points[0][2] : 0);
  return pl.toPolylineCurve ? pl.toPolylineCurve() : new rhino.PolylineCurve(pl);
}

// A loop is a chain of runs, not one curve, and that is forced by geometry. A
// single smooth curve cannot represent a boundary with a corner in it: asked
// for a square at a 1e-3 bound the fitter refuses, closest 3.1e-1 at its full
// control-point ceiling — correctly, since no spline of any count rounds a
// right angle to within a thousandth. So a fitted loop arrives split at its
// corners, one run per smooth stretch, which is also the edge structure a B-rep
// is supposed to have; the single-curve closed case is just the one-run
// degenerate of the same shape.
//
// A fit is used only if it is structurally complete. A half-supplied run — a
// pcurve with no edge curve — would build a Brep whose trim and edge describe
// different boundaries, which OpenNURBS may accept and Rhino would then draw
// wrong. The fallback is the polyline, and it is per-loop rather than
// per-face: a face whose outer boundary fitted and whose
// hole did not still exports its outer boundary as curves.
function usableFit(fit) {
  const curveOk = (c) => !!c && Array.isArray(c.knots) && Array.isArray(c.ctrlPts)
    && c.ctrlPts.length >= 2 && Number.isFinite(c.degree) && c.degree >= 1;
  const runs = fit && Array.isArray(fit.runs) ? fit.runs : null;
  if (!runs || !runs.length) return null;
  return runs.every((r) => r && curveOk(r.pcurve) && curveOk(r.edge)) ? fit : null;
}

// The ON_Surface::ISO side (W=3, S=4, E=5, N=6) a (u,v) run lies along, or null.
function domainSideOf(srf, curve) {
  const a = curve.ctrlPts[0], b = curve.ctrlPts[curve.ctrlPts.length - 1];
  const sides = [[3, 0, srf.knotsU[0]], [4, 1, srf.knotsV[0]], [5, 0, srf.knotsU[srf.knotsU.length - 1]], [6, 1, srf.knotsV[srf.knotsV.length - 1]]];
  const found = sides.find(([, k, at]) => {
    const eps = Math.max(Math.abs(at), 1) * 1e-6;
    return Math.abs(a[k] - at) <= eps && Math.abs(b[k] - at) <= eps;
  });
  return found ? found[0] : null;
}

// Whether every sample of one curve lies on the other within `tol`.
function sameCurvePlace(rhino, a, b, tol) {
  const at = (crv, n) => {
    const c = curveToRhino(rhino, crv), [t0, t1] = c.domain;
    return Array.from({ length: n + 1 }, (_, i) => c.pointAt(t0 + (t1 - t0) * (i / n)));
  };
  const line = at(b, 256);
  return at(a, 8).every((p) => line.some((q, i) => {
    if (!i) return false;
    const o = line[i - 1], d = [q[0] - o[0], q[1] - o[1], q[2] - o[2]];
    const l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const s = l2 > 0 ? Math.max(0, Math.min(1, ((p[0] - o[0]) * d[0] + (p[1] - o[1]) * d[1] + (p[2] - o[2]) * d[2]) / l2)) : 0;
    return Math.hypot(p[0] - o[0] - s * d[0], p[1] - o[1] - s * d[1], p[2] - o[2] - s * d[2]) <= tol;
  }));
}

export function trimmedSurfaceToRhinoBrep(rhino, obj, tolerance) {
  const ns = surfaceToRhino(rhino, obj);
  const loops = [];
  if (obj.trimLoop && obj.trimLoop.length >= 3) {
    loops.push({ uv: obj.trimLoop, kind: 1, fit: usableFit(obj.trimLoopFit) });
  }
  const holeFits = obj.trimHoleFits || [];
  (obj.trimHoles || []).forEach((hole, i) => {
    if (hole && hole.length >= 3) loops.push({ uv: hole, kind: 2, fit: usableFit(holeFits[i]) });
  });
  if (!loops.length) return null;

  const brep = new rhino.Brep();
  const si = brep.addSurface(ns);
  if (si < 0) return null;
  const fi = brep.newFace(si);
  if (fi < 0) return null;
  const tol = Number.isFinite(tolerance) && tolerance > 0 ? tolerance : 1e-3;

  // One vertex per place: a closed run starts and ends on it, and so does
  // whatever meets the run there. Two vertices at one point make OpenNURBS
  // refuse the closed edge between them.
  const places = [];
  const vertexAt = (p) => {
    const found = places.find((q) => Math.hypot(q.p[0] - p[0], q.p[1] - p[1], q.p[2] - p[2]) <= tol);
    if (found) return found.v;
    const v = brep.newVertex([p[0], p[1], p[2]], tol);
    places.push({ p, v });
    return v;
  };

  // The edges written along a side of the domain: a closed surface's seam is
  // one edge used by the trims on both sides, which OpenNURBS insists on.
  const sideEdges = [];

  for (const loop of loops) {
    const li = brep.newLoop(fi, loop.kind);
    if (li < 0) return null;

    if (!loop.fit) {
      // The polyline path: one edge, one trim, one vertex used at
      // both ends — exactly the shape createTrimmedPlane produces for a closed
      // boundary. A polyline absorbs corners, so it needs no splitting.
      const pts3d = loop.uv.map(([u, v]) => {
        const p = ns.pointAt(u, v);
        return [p[0], p[1], p[2]];
      });
      const c3 = brep.addEdgeCurve(polylineCurve(rhino, pts3d));
      const c2 = brep.addTrimCurve(polylineCurve(rhino, loop.uv));
      if (c3 < 0 || c2 < 0) return null;
      const v0 = vertexAt(pts3d[0]);
      const e = brep.newEdge(v0, v0, c3, tol);
      if (v0 < 0 || e < 0) return null;
      if (brep.newTrim(li, e, false, c2, tol) < 0) return null;
      continue;
    }

    // The vertices come from the curves that were actually written, not from
    // the polyline they were fitted to. A fitted run interpolates its own
    // endpoints exactly — the fitter is asked for that precisely so a boundary
    // still meets its neighbors at the corners topology already agreed on —
    // so the two agree; reading it off the written curve makes that an
    // invariant this code holds rather than one it assumes holds elsewhere.
    // One vertex per corner, shared by the run that ends there and the run that
    // starts there, so the loop is closed topologically and not merely
    // geometrically.
    const runs = loop.fit.runs;
    const verts = runs.map((r) => vertexAt(euclideanCtrlPt(r.edge.ctrlPts[0])));
    if (verts.some((v) => v < 0)) return null;

    for (const [ri, run] of runs.entries()) {
      // A run that goes nowhere in space along a side of the domain is a pole:
      // a singular trim, with no edge.
      const from = euclideanCtrlPt(run.edge.ctrlPts[0]);
      const side = run.edge.ctrlPts.every((c) => {
        const q = euclideanCtrlPt(c);
        return Math.hypot(q[0] - from[0], q[1] - from[1], q[2] - from[2]) <= tol;
      }) ? domainSideOf(obj, run.pcurve) : null;
      if (side != null && typeof brep.newSingularTrim === 'function') {
        const c2s = brep.addTrimCurve(curveToRhino(rhino, run.pcurve));
        if (c2s < 0 || brep.newSingularTrim(li, verts[ri], side, c2s, tol) < 0) return null;
        continue;
      }
      const c2 = brep.addTrimCurve(curveToRhino(rhino, run.pcurve));
      if (c2 < 0) return null;
      // The edge's own tolerance is how far the surface image of the pcurve can
      // sit from the edge curve — two independent approximations of one
      // boundary. Supplied measured by whoever made the fit, and never allowed
      // below the document tolerance, which is the floor everything else here
      // is written to.
      const edgeTol = Number.isFinite(run.tolerance) && run.tolerance > 0
        ? Math.max(run.tolerance, tol) : tol;
      const v0 = verts[ri], v1 = verts[(ri + 1) % runs.length];
      const on = domainSideOf(obj, run.pcurve);
      const seam = on == null ? null : sideEdges.find((x) => !x.used && Math.abs(x.side - on) === 2
        && x.v0 === v1 && x.v1 === v0 && sameCurvePlace(rhino, run.edge, x.curve, edgeTol));
      let e = seam ? seam.e : -1;
      if (seam) seam.used = true;
      else {
        const c3 = brep.addEdgeCurve(curveToRhino(rhino, run.edge));
        if (c3 < 0) return null;
        e = brep.newEdge(v0, v1, c3, edgeTol);
        if (on != null) sideEdges.push({ side: on, v0, v1, e, curve: run.edge, used: false });
      }
      if (e < 0) return null;
      if (brep.newTrim(li, e, !!seam, c2, tol) < 0) return null;
    }
  }
  brep.setTrimIsoFlags();
  brep.setVertexTolerances(true);
  brep.setEdgeTolerances(true);
  brep.setTrimTolerances(true);
  brep.compact();
  // Ask OpenNURBS rather than assume. A brep that assembled without a refused
  // index can still be invalid, and writing an invalid one into a .3dm is how
  // a file opens wrong in Rhino with nothing to point at. An invalid result is
  // reported to the caller so the object can be named as skipped instead.
  const [valid, log] = brep.isValidWithLog;
  return valid ? { brep, log: '' } : { brep: null, log: String(log || 'invalid brep') };
}

// A whole solid as one ON_Brep
//
// ON_Brep has no join and needs none. A multi-face solid is not N breps
// stuck together afterwards — it is one brep whose faces share their edges,
// authored that way from the start. Exporting a boolean as N separate trimmed
// faces produces a file that looks right and is a pile of loose surfaces:
// Rhino reports it as open, `SelBadObjects` finds nothing to complain about,
// and nothing downstream that needs a closed solid (a shell, a boolean, an
// STL) will work.
//
// The record arrives already flattened (kernel/breprecord.mjs) because the
// half-edge solid that knows this topology is cyclic and cannot be carried.
// Everything here is index-following.
//
// A vertex is minted per distinct point, not per edge end. Two edges meeting
// at a corner must reference one vertex or the brep is not closed there.
// Matched by position within tolerance, because that is what "the same
// corner" means after two independent fits have each landed on it.
// A face's own color is '#rrggbb' here and per-face color in the file (version 7 and later archives).
function faceColorToRhino(brep, fi, hex) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(String(hex).slice(i, i + 2), 16));
  if ([r, g, b].every(Number.isFinite)) brep.faces().get(fi).perFaceColor = { r, g, b, a: 255 };
}
function faceColorFromRhino(face) {
  const c = face.perFaceColor;
  return c ? `#${[c.r, c.g, c.b].map((v) => v.toString(16).padStart(2, '0')).join('')}` : null;
}

// `objectColor` ('#rrggbb' or null) is what the object's uncolored faces show: a face of that color carries none.
export function brepRecordToRhino(rhino, record, tolerance, objectColor = null) {
  if (!record || !record.ok || !record.faces || !record.faces.length) return null;
  const tol = Number.isFinite(tolerance) && tolerance > 0 ? tolerance : 1e-3;
  const brep = new rhino.Brep();

  const surfaceIndex = record.surfaces.map((s) => brep.addSurface(surfaceToRhino(rhino, s)));
  if (surfaceIndex.some((i) => i < 0)) return { brep: null, log: 'a surface was refused' };

  // Welded by tolerance, not by a rounded key. Two edges meeting at one
  // corner arrive from two independent fits, so their endpoints agree to about
  // the fit's accuracy and not to six decimals — and a rounded key then mints
  // two vertices at one point. A loop built across them is open, and OpenNURBS
  // says so in its own terms: "loop has trim vertex mismatch: m_T[75].m_vi[1] =
  // 24 != m_T[76].m_vi[0] = 25", two indices for one place.
  //
  // The tolerance is the document's, which is the number everything else here
  // is written to; a corner is "the same corner" at exactly the scale the file
  // claims to be accurate to. Linear search because a brep's vertex count is in
  // the tens and the alternative is a spatial index for no measurable gain.
  // A record that numbers its own vertices is taken at its word, since two of
  // them may stand nearer each other than the tolerance.
  const vertexPoints = [];
  const own = Array.isArray(record.vertices) ? record.vertices : null;
  if (own) for (const p of own) { brep.newVertex([p[0], p[1], p[2]], tol); vertexPoints.push(p); }
  const vertexFor = (p) => {
    for (let i = 0; i < vertexPoints.length; i++) {
      const q = vertexPoints[i];
      if (Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) <= tol) return i;
    }
    const idx = brep.newVertex([p[0], p[1], p[2]], tol);
    if (idx !== vertexPoints.length) {
      // The array index is the brep vertex index by construction.
      vertexPoints.push([p[0], p[1], p[2]]);
      return idx;
    }
    vertexPoints.push([p[0], p[1], p[2]]);
    return idx;
  };

  // Edges first and once each — this is the shared part, and fitting or adding
  // it per adjacent face pulls a solid apart into loose faces.
  // The two vertices each edge runs between are kept alongside it, because a
  // loop is a directed walk and every trim's end vertex has to be the next
  // trim's start vertex. A singular trim in particular has no edge to take one
  // from, so it must reuse whatever the previous trim ended at.
  const edgeVerts = [];
  const edgeIndex = record.edges.map((e) => {
    if (!e) { edgeVerts.push(null); return -1; }
    const c3 = brep.addEdgeCurve(curveToRhino(rhino, e.curve));
    if (c3 < 0) { edgeVerts.push(null); return -1; }
    const a = own ? e.vertices[0] : vertexFor(e.start);
    const b = own ? e.vertices[1] : e.closed ? a : vertexFor(e.end);
    edgeVerts.push({ a, b });
    return brep.newEdge(a, b, c3, Number.isFinite(e.deviation) && e.deviation > 0 ? Math.max(e.deviation, tol) : tol);
  });

  let trimCount = 0;
  for (const f of record.faces) {
    const fi = brep.newFace(surfaceIndex[f.surfaceIndex]);
    if (fi < 0) return { brep: null, log: 'a face was refused' };
    if (f.color && String(f.color).toLowerCase() !== objectColor) faceColorToRhino(brep, fi, f.color);
    for (const loop of f.loops) {
      const li = brep.newLoop(fi, loop.loopType === 'inner' ? 2 : 1);
      if (li < 0) return { brep: null, log: 'a loop was refused' };
      let walkVertex = -1; // where the directed walk currently stands
      // Trims in loop-traversal order, each with its own orientation. OpenNURBS
      // rejects them in edge order or without `reversed`: the loop is a
      // directed walk, and an edge shared by two faces is traversed one way by
      // each of them.
      for (const t of loop.trims) {
        // A singular trim is a loop member with no edge. It is how ON
        // represents a pole — a stretch of the parametric rectangle where the
        // surface collapses to a single point, as a revolved disc does along
        // its center. It has a pcurve and no 3-D length, so it takes a
        // vertex rather than an edge, and it closes a loop that would otherwise
        // have a hole where the sew could not carry it.
        if (t.singular) {
          const c2s = brep.addTrimCurve(curveToRhino(rhino, t.curve));
          if (c2s < 0) continue;
          // The vertex comes from the walk, not from the pole's coordinates.
          // Minting one at the pole's own evaluated position is not
          // equivalent: the adjacent edge ends at that pole too, via a fitted
          // curve whose endpoint differs in the last decimals, so the two round
          // to different keys and become two vertices at one point. OpenNURBS
          // reports it as "loop has trim vertex mismatch: m_T[72].m_vi[1]
          // = 25 != m_T[73].m_vi[0] = 24". Reusing the vertex the previous trim
          // ended at makes them the same by construction.
          const v = own ? t.vertex : walkVertex >= 0 ? walkVertex : vertexFor(t.point);
          if (v < 0) continue;
          if (typeof brep.newSingularTrim !== 'function') continue; // an older vendored build; the loop then refuses below rather than silently opening
          if (brep.newSingularTrim(li, v, t.iso, c2s, tol) >= 0) trimCount++;
          continue; // a pole has no length, so the walk stays where it was
        }
        const ei = edgeIndex[t.edgeIndex];
        if (ei == null || ei < 0) continue;
        const c2 = brep.addTrimCurve(curveToRhino(rhino, t.curve));
        if (c2 < 0) continue;
        if (brep.newTrim(li, ei, !!t.reversed, c2, tol) >= 0) trimCount++;
        const ev = edgeVerts[t.edgeIndex];
        if (ev) walkVertex = t.reversed ? ev.a : ev.b;
      }
    }
  }
  if (!trimCount) return { brep: null, log: 'no trim could be built' };

  brep.setTrimIsoFlags();
  brep.setVertexTolerances(true);
  brep.setEdgeTolerances(true);
  brep.setTrimTolerances(true);
  brep.compact();
  // Ask OpenNURBS rather than assume, as the single-face path does; its
  // validator is the only independent check in this pipeline.
  const [valid, log] = brep.isValidWithLog;
  return valid
    ? { brep, log: '', counts: { faces: record.faces.length, edges: edgeIndex.filter((i) => i >= 0).length, vertices: vertexPoints.length, trims: trimCount } }
    : { brep: null, log: String(log || 'invalid brep') };
}

// Document export
//
// Builds a complete .3dm file from a plain-data payload — no live
// document/THREE.js objects touch this module at all (worker.js translates
// the app's objectTable into this shape and back).
//
/* Named views. A saved view is {name, kind:'persp'|'parallel', position:[x,y,z],
   direction:[x,y,z], up:[x,y,z], fov (vertical, degrees; persp), height (the
   vertical extent in mm at the camera plane; parallel), dist (optional orbit
   distance, never in the file)}. Positions and the height are millimetres here
   and the file's own unit there. Rhino's frustum holds the field of view as the
   near-plane window: tan(fov/2) = (top - bottom) / 2 / near, and a parallel
   view's window is its extent at the camera plane. The window's width is a
   screen shape the app does not keep, so it is written at 3:2. */
const NAMED_VIEW_ASPECT = 1.5;
function writeNamedViews(rhino, doc, views, mmPer) {
  if (!Array.isArray(views) || typeof doc.namedViews !== 'function') return;
  const k = 1 / mmPer;
  for (const v of views) {
    if (!v || !v.name || !Array.isArray(v.position) || !Array.isArray(v.direction)) continue;
    const vi = new rhino.ViewInfo();
    vi.name = String(v.name);
    const vp = vi.getViewport();
    const persp = v.kind !== 'parallel';
    if (persp) vp.changeToPerspectiveProjection(100, false, 50); else vp.changeToParallelProjection(false);
    vp.setCameraLocation(v.position.map((c) => c * k));
    vp.setCameraDirection(v.direction);
    vp.setCameraUp(Array.isArray(v.up) ? v.up : [0, 0, 1]);
    if (persp) {
      const near = 0.1, t = near * Math.tan((Number.isFinite(v.fov) ? v.fov : 35) * Math.PI / 360);
      vp.setFrustum(-NAMED_VIEW_ASPECT * t, NAMED_VIEW_ASPECT * t, -t, t, near, 1e6);
    } else {
      const h = (Number.isFinite(v.height) && v.height > 0 ? v.height : 100) * k / 2;
      vp.setFrustum(-NAMED_VIEW_ASPECT * h, NAMED_VIEW_ASPECT * h, -h, h, 0.1, 1e6);
    }
    vi.setViewport(vp);
    doc.namedViews().add(vi);
  }
}
function readNamedViews(doc, mmPerUnit) {
  const out = [];
  if (typeof doc.namedViews !== 'function') return out;
  const nv = doc.namedViews();
  for (let i = 0; i < nv.count; i++) {
    const vi = nv.get(i), vp = vi.getViewport();
    if (!vp || !vi.name) continue;
    const fr = vp.getFrustum();
    const persp = !!vp.isPerspectiveProjection;
    const rec = { name: vi.name, kind: persp ? 'persp' : 'parallel',
      position: [...vp.cameraLocation].map((c) => c * mmPerUnit), direction: [...vp.cameraDirection], up: [...vp.cameraUp] };
    if (persp) rec.fov = 2 * Math.atan((fr.top - fr.bottom) / 2 / fr.near) * 180 / Math.PI;
    else rec.height = (fr.top - fr.bottom) * mmPerUnit;
    if ([...rec.position, ...rec.direction, ...rec.up].some((c) => !Number.isFinite(c)) || !(persp ? rec.fov > 0 && rec.fov < 179 : rec.height > 0)) continue;
    out.push(rec);
  }
  return out;
}

// payload = {
//   tolerance: number (mm),
//   layers: [{id, name, color:{r,g,b}, parentId}],   // parent must
//     appear earlier in the array than any child referencing it — true by
//     construction for this app's `layers` array (a child's parentId
//     always names an already-existing layer at creation time).
//   objects: [
//     {kind:'point', layerId, name, point:[x,y,z]},
//     {kind:'curve', layerId, name, degree, knots, ctrlPts},
//     {kind:'surface', layerId, name, degU, degV, knotsU, knotsV, ctrlNet},
//   ],
// }
//
// A RuledLoft/PolySurface/Split/MultiPipe container's N panels are not a
// special case here — the caller emits N separate 'surface' entries sharing
// a name prefix (e.g. "RuledLoft04 panel 1", "...panel 2"). History never
// travels: every exported object is a plain baked leaf, and there is no
// HistoryRecord field in this payload shape.
// A SubD from an authored cage: { vertices: [[x,y,z]], faces: [[i,…]],
// creases: [[v0, v1, w]] } where w < 0 is a full crease and w > 0 an edge
// sharpness. Faces of 3 to 64 sides go in as authored. Returns { subd } or
// { reason } — a cage OpenNURBS will not accept is refused by name.
export function subdToRhino(rhino, obj) {
  if (!rhino.SubD || typeof rhino.SubD.prototype.addFace !== 'function') return { reason: 'this rhino3dm build cannot author a SubD' };
  const subd = new rhino.SubD();
  const verts = obj.vertices || [];
  for (const v of verts) {
    if (subd.addVertex([v[0], v[1], v[2]]) < 0) return { reason: 'a cage vertex was refused' };
  }
  for (let i = 0; i < (obj.faces || []).length; i++) {
    const f = obj.faces[i];
    if (!Array.isArray(f) || f.length < 3 || f.length > 64 || f.some((x) => !(x >= 0 && x < verts.length))) return { reason: `face ${i} is not a 3- to 64-sided face of this cage` };
    if (subd.addFace(f.slice()) < 0) return { reason: `face ${i} was refused` };
  }
  for (const [a, b, w] of obj.creases || []) {
    if (w < 0) subd.setEdgeCrease(a, b, true);
    else subd.setEdgeSharpness(a, b, Math.min(w, 4));
  }
  if (typeof subd.updateUnsetTagsAndSectorCoefficients === 'function') subd.updateUnsetTagsAndSectorCoefficients();
  if (subd.isValid === false) return { reason: 'OpenNURBS reports the cage invalid' };
  return { subd };
}
// A mesh of triangles and quads in world space: { vertices: [[x,y,z]],
// faces: [[a,b,c] | [a,b,c,d]] }.
/* A polygon of more than four corners as triangles with its own winding: ears are clipped in the plane its normal
   leans on least, so a concave face is not covered outside its outline. */
function earClip(face, vertices) {
  const P = face.map((i) => vertices[i]), n = [0, 0, 0];
  P.forEach((p, i) => {
    const q = P[(i + 1) % P.length];
    n[0] += (p[1] - q[1]) * (p[2] + q[2]); n[1] += (p[2] - q[2]) * (p[0] + q[0]); n[2] += (p[0] - q[0]) * (p[1] + q[1]);
  });
  const k = n.map(Math.abs).indexOf(Math.max(...n.map(Math.abs))), i = (k + 1) % 3, j = (k + 2) % 3, sign = Math.sign(n[k]) || 1;
  const turn = (a, b, c) => sign * ((b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i]));
  const left = face.map((_, at) => at), out = [];
  while (left.length > 3) {
    let ear = left.findIndex((b, at) => {
      const a = left[(at + left.length - 1) % left.length], c = left[(at + 1) % left.length];
      return turn(P[a], P[b], P[c]) > 0 && !left.some((m) => m !== a && m !== b && m !== c
        && turn(P[a], P[b], P[m]) >= 0 && turn(P[b], P[c], P[m]) >= 0 && turn(P[c], P[a], P[m]) >= 0);
    });
    if (ear < 0) ear = 0;   // an outline crossing itself has no ear: every corner still gets its triangle
    out.push([face[left[(ear + left.length - 1) % left.length]], face[left[ear]], face[left[(ear + 1) % left.length]]]);
    left.splice(ear, 1);
  }
  out.push(left.map((at) => face[at]));
  return out;
}

export function meshToRhino(rhino, obj) {
  const mesh = new rhino.Mesh();
  const mv = mesh.vertices(), mf = mesh.faces();
  for (const v of obj.vertices || []) mv.add(v[0], v[1], v[2]);
  for (const f of obj.faces || []) {
    if (f.length === 3) mf.addTriFace(f[0], f[1], f[2]);
    else if (f.length === 4) mf.addQuadFace(f[0], f[1], f[2], f[3]);
    else if (f.length > 4) for (const [a, b, c] of earClip(f, obj.vertices)) mf.addTriFace(a, b, c);
  }
  if (!mf.count) return { reason: 'no faces' };
  if (typeof mesh.normals === 'function') { try { mesh.normals().computeNormals(); } catch { /* normals are derived, the mesh stands without them */ } }
  if (typeof mesh.compact === 'function') mesh.compact();
  return { mesh };
}

/* MATERIALS. An object's look leaves as a Rhino render material: a physically
   based one (base colour, metallic, roughness, opacity and its IOR, clear coat),
   which Rhino, KeyShot and Enscape read, with the plain diffuse colour and
   transparency beside it for anything that reads only those. The spec the app
   sent rides along as user text, so the app reads its own file back exactly;
   a material from anywhere else is read from its physically based half.
   A spec: { name, color: '#rrggbb' (sRGB), metallic, roughness, ior,
   transmission, clearcoat, clearcoatRoughness }. */
const MATERIAL_KEY = 'unreason.material';
const hexToRgb = (hex) => { const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || '')); const n = m ? parseInt(m[1], 16) : 0x969ba1; return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
const clamp01 = (v, d) => (Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : d);
export function materialToRhino(rhino, spec) {
  const m = new rhino.Material();
  const [r, g, b] = hexToRgb(spec.color);
  const transmission = clamp01(spec.transmission, 0), ior = Number.isFinite(spec.ior) && spec.ior >= 1 ? spec.ior : 1.5;
  m.name = spec.name || `Unreason ${String(spec.color || '').replace('#', '')}`;
  m.diffuseColor = { r, g, b, a: 255 };
  m.transparency = transmission;
  m.indexOfRefraction = ior;
  if (typeof m.toPhysicallyBased === 'function') {
    m.toPhysicallyBased();
    const pb = m.physicallyBased();
    if (pb && pb.supported) {
      pb.baseColor = { r: r / 255, g: g / 255, b: b / 255, a: 1 };
      pb.metallic = clamp01(spec.metallic, 0);
      pb.roughness = clamp01(spec.roughness, 0.5);
      pb.opacity = 1 - transmission;
      pb.opacityIOR = ior;
      pb.clearcoat = clamp01(spec.clearcoat, 0);
      pb.clearcoatRoughness = clamp01(spec.clearcoatRoughness, 0);
    }
  }
  m.setUserString(MATERIAL_KEY, JSON.stringify(spec));
  return m;
}
export function materialFromRhino(m) {
  if (!m) return null;
  try { const own = m.getUserString(MATERIAL_KEY); if (own) return JSON.parse(own); } catch { /* read the material itself */ }
  const hex = (r, g, b) => `#${[r, g, b].map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, '0')).join('')}`;
  const pb = typeof m.physicallyBased === 'function' ? m.physicallyBased() : null;
  if (pb && pb.supported) {
    const c = pb.baseColor;
    return { name: m.name || null, color: hex(c.r * 255, c.g * 255, c.b * 255), metallic: clamp01(pb.metallic, 0), roughness: clamp01(pb.roughness, 0.5),
      ior: Number.isFinite(pb.opacityIOR) && pb.opacityIOR >= 1 ? pb.opacityIOR : 1.5, transmission: 1 - clamp01(pb.opacity, 1),
      clearcoat: clamp01(pb.clearcoat, 0), clearcoatRoughness: clamp01(pb.clearcoatRoughness, 0) };
  }
  const c = m.diffuseColor;
  if (!c) return null;
  // A legacy material: shine (0..255) is the nearest thing it has to gloss.
  return { name: m.name || null, color: hex(c.r, c.g, c.b), metallic: 0, roughness: 1 - clamp01((m.shine || 0) / 255, 0),
    ior: m.indexOfRefraction >= 1 ? m.indexOfRefraction : 1.5, transmission: clamp01(m.transparency, 0), clearcoat: 0, clearcoatRoughness: 0 };
}

// A linear dimension written as an aligned ON_DimLinear. `dim.plane` carries the
// dimension's normal (x cross y); the extension points and the dimension-line
// point arrive in millimetres and are written in the file's unit (mmPer
// millimetres to one unit), as every other kind is.
// An empty override leaves Rhino's "<>" default, meaning the measured value.
// Needs the annotation authoring bindings (vendor/rhino3dm/annotation_authoring.patch).
export function dimensionToRhino(doc, obj, attrs, mmPer = 1) {
  const d = obj.dim;
  if (!d || d.style !== 'aligned') return { reason: 'only aligned dimensions are written' };
  if (typeof doc.objects().addLinearDimension !== 'function') return { reason: 'this rhino3dm build cannot author a dimension' };
  const x = d.plane.xaxis, y = d.plane.yaxis;
  const normal = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  const len = p01(d);
  if (!(len > 0)) return { reason: 'the two points coincide' };
  const text = typeof d.text === 'string' && d.text !== '' ? d.text : '';
  // Text height follows the measured length so a small part and a large one
  // both read at a legible size; the style is made once per file from the first.
  const u = (p) => [p[0] / mmPer, p[1] / mmPer, p[2] / mmPer];
  const id = doc.objects().addLinearDimension(u(d.p0), u(d.p1), u(d.line), normal, text, Math.max(len / 20, 1e-3) / mmPer, attrs);
  if (!id || /^0{8}-/.test(String(id))) return { reason: 'OpenNURBS rejected it' };
  return {};
}
function p01(d) { return Math.hypot(d.p1[0] - d.p0[0], d.p1[1] - d.p0[1], d.p1[2] - d.p0[2]); }

// A Rhino linear dimension (aligned or rotated) in the shape exportDocument
// takes. `plane` is the dimension's own plane, whose x axis runs along the
// measured direction; `value` is Rhino's measurement.
export function dimensionFromRhino(rhino, geo) {
  const pts = geo.points;
  if (!pts) return null;
  const pl = geo.plane;
  const v = (a) => (Array.isArray(a) ? [a[0], a[1], a[2]] : [a.X, a.Y, a.Z]);
  const o = pl.origin, xa = pl.xAxis, ya = pl.yAxis;
  const raw = typeof geo.userText === 'string' ? geo.userText : '';
  return {
    style: 'aligned',
    plane: { origin: v(o), xaxis: v(xa), yaxis: v(ya) },
    p0: v(pts.defpt1), p1: v(pts.defpt2), line: v(pts.dimline),
    text: raw === '' || raw === '<>' ? null : raw,
    value: geo.measurement,
  };
}

/* RENDER MESHES. Rhino writes each Brep face's render mesh into the file unless
   "Save small" is on, so a viewer that cannot mesh a Brep (three.js's 3DMLoader,
   rhino3dm-based web viewers) still has something to draw. The mesh is the one
   the app tessellates a Brep with (kernel/brepmesh.mjs, edges cut once so
   neighbouring faces meet by index), read off the finished ON_Brep so every
   face of every path (loose trimmed face, joined solid, fallback face) is
   covered the same way. Returns { meshes, unmeshed } or null when the Brep
   cannot be meshed at all: a mesh is an addition and never costs the object.
   `meshes` holds one rhino.Mesh per face in face order, null for a face that is
   left without one; `unmeshed` lists those face indices. `scale` carries the
   millimetre mesh into the file's unit. The tessellator is passed in, like
   rhino3dm, so this module imports nothing; without one no mesh is written.

   The cut is a viewer's, not a machine's: a chord of a five-hundredth of the
   Brep's diagonal and a 20 degree turn per triangle, which keeps a sphere round
   to the eye at a tenth of the size the modelling tolerance (a two-thousandth,
   15 degrees) writes. And it is bounded: no face takes more than
   RENDER_MESH_FACE_VERTICES vertices and no edge more than
   RENDER_MESH_EDGE_SAMPLES samples, counts that depend on nothing but the
   geometry, so the time is too. A face the bound stops short of is a mesh with
   holes in it, so it is dropped whole and the file carries that face as its
   exact Brep alone. */
export const RENDER_MESH_FACE_VERTICES = 20000;
export const RENDER_MESH_EDGE_SAMPLES = 2000;
export const RENDER_MESH_CHORD_PER_DIAGONAL = 1 / 500;
export const RENDER_MESH_ANGLE = 20;
export function renderMeshesOfBrep(rhino, brep, tolerance, scale = 1, tessellateBrep = null) {
  if (typeof tessellateBrep !== 'function') return null;
  try {
    const { body } = exchangeBodyFromRhinoBrep(brep, { tolerance });
    if (!body) return null;
    const bb = brep.getBoundingBox ? brep.getBoundingBox() : null;
    let diag = 0;
    if (bb && bb.min && bb.max) diag = Math.hypot(bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]);
    const opts = { angle: RENDER_MESH_ANGLE, maxFaceVertices: RENDER_MESH_FACE_VERTICES, maxEdgeSamples: RENDER_MESH_EDGE_SAMPLES };
    if (diag > 0) opts.chord = diag * RENDER_MESH_CHORD_PER_DIAGONAL;
    const m = tessellateBrep(body, opts);
    const nF = body.faces.length;
    const faceReport = (m.report && m.report.faces) || [];
    const dropped = new Set();
    for (let f = 0; f < nF; f++) if (!faceReport[f] || faceReport[f].capped) dropped.add(f);
    const local = Array.from({ length: nF }, () => ({ map: new Map(), mesh: new rhino.Mesh() }));
    for (let t = 0; t < m.triangles.length; t += 3) {
      const fi = m.triangleFace[t / 3];
      if (dropped.has(fi)) continue;
      const L = local[fi];
      const ids = [0, 1, 2].map((k) => {
        const vi = m.triangles[t + k];
        let id = L.map.get(vi);
        if (id === undefined) {
          const pi = 3 * m.vertexPosition[vi];
          id = L.mesh.vertices().count;
          L.mesh.vertices().add(m.positions[pi] * scale, m.positions[pi + 1] * scale, m.positions[pi + 2] * scale);
          L.map.set(vi, id);
        }
        return id;
      });
      L.mesh.faces().addTriFace(ids[0], ids[1], ids[2]);
    }
    const meshes = [], unmeshed = [];
    local.forEach((L, f) => {
      if (dropped.has(f) || !L.mesh.faces().count) { meshes.push(null); unmeshed.push(f); return; }
      if (typeof L.mesh.normals === 'function') { try { L.mesh.normals().computeNormals(); } catch { /* derived data */ } }
      if (typeof L.mesh.compact === 'function') L.mesh.compact();
      meshes.push(L.mesh);
    });
    return { meshes, unmeshed };
  } catch { return null; }
}

/* An unedited import is written as the file held it: `obj.geo` is that geometry's own OpenNURBS archive (geometryAsFiled), in the
   unit of the file it came from (`obj.mm` millimeters each). `obj.xform` is the similarity the object has been
   moved, turned or uniformly scaled by since, row-major 3x4 in millimeters, or null. With no transform and the
   same unit nothing is applied to it. */
export function keptToRhino(rhino, obj, mmPer = 1) {
  let geometry = null;
  try { geometry = geometryFromFiled(rhino, obj.geo); } catch (e) { return { geometry: null, reason: `it could not be read: ${e.message}` }; }
  if (!geometry) return { geometry: null, reason: 'it could not be read' };
  const x = obj.xform, unit = (obj.mm || 1) / mmPer;
  if (x || unit !== 1) {
    const T = rhino.Transform.identity();
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) T[`m${r}${c}`] = (x ? x[r * 4 + c] : (r === c ? 1 : 0)) * unit;
      T[`m${r}3`] = x ? x[r * 4 + 3] / mmPer : 0;
    }
    if (!geometry.transform(T)) return { geometry: null, reason: 'its transform was refused' };
  }
  return { geometry, reason: null };
}

export function exportDocument(rhino, payload, { tessellateBrep = null } = {}) {
  const doc = new rhino.File3dm();
  /* The file's unit is the document's choice; the numbers here are millimetres.
     Every piece is built in millimetres, as everywhere else, and scaled into the
     chosen unit as it is added, the tolerance with it; the reader does the
     reverse, so a file in inches goes out and comes back the same size. A name
     rhino3dm does not know writes millimetres. */
  const unitKey = Object.keys(rhino.UnitSystem || {}).find((k) => k.toLowerCase() === String(payload.units || 'millimeters'));
  const mmPer = unitKey && MM_PER_UNIT[unitKey.toLowerCase()] ? MM_PER_UNIT[unitKey.toLowerCase()] : 1;
  doc.settings().modelUnitSystem = mmPer === 1 ? rhino.UnitSystem.Millimeters : rhino.UnitSystem[unitKey];
  const toUnit = (g) => { if (mmPer !== 1 && g && typeof g.scale === 'function') g.scale(1 / mmPer); return g; };
  // `fileTolerance` is the one the document's file came with, when it is not the one the geometry is built at.
  const stated = Number.isFinite(payload.fileTolerance) ? payload.fileTolerance : payload.tolerance;
  if (Number.isFinite(stated)) doc.settings().modelAbsoluteTolerance = stated / mmPer;
  // The document's note, as Rhino's document text (Document User Text) under "Note".
  if (typeof doc.strings === 'function') for (const [key, value] of Object.entries(payload.docStrings || {})) doc.strings().set(key, String(value));
  if (typeof payload.note === 'string' && payload.note.trim() && typeof doc.strings === 'function') doc.strings().set('Note', payload.note);

  const layerIdToIndex = new Map();
  const layerIdToGuid = new Map();
  for (const layer of parentsFirst(payload.layers || [])) {
    const rlayer = new rhino.Layer();
    rlayer.name = layer.name;
    /* Alpha must be set, or Rhino cannot shade the layer. rhino3dm's color
       setter takes {r,g,b,a} and a missing `a` writes zero — a fully
       transparent layer color. A file Rhino itself writes has its Default
       layer at 0,0,0,255. */
    const lc = layer.color || { r: 140, g: 141, b: 144 };
    rlayer.color = { r: lc.r, g: lc.g, b: lc.b, a: lc.a == null ? 255 : lc.a };
    /* A hidden layer stays hidden, and a locked one stays locked. Both default
       to the visible, unlocked state a layer has when the caller says
       nothing. */
    if (layer.visible != null) rlayer.visible = !!layer.visible;
    if (layer.locked != null) rlayer.locked = !!layer.locked;
    /* Print settings ride through unedited: print colour (alpha 0 = follows the
       layer colour), print width in mm, and the linetype table index. */
    if (layer.plotColor) rlayer.plotColor = { r: layer.plotColor.r, g: layer.plotColor.g, b: layer.plotColor.b, a: layer.plotColor.a == null ? 255 : layer.plotColor.a };
    if (Number.isFinite(layer.plotWeight)) rlayer.plotWeight = layer.plotWeight;
    if (Number.isInteger(layer.linetypeIndex)) rlayer.linetypeIndex = layer.linetypeIndex;
    if (layer.parentId != null && layerIdToGuid.has(layer.parentId)) {
      rlayer.parentLayerId = layerIdToGuid.get(layer.parentId);
    }
    const idx = doc.layers().add(rlayer);
    layerIdToIndex.set(layer.id, idx);
    layerIdToGuid.set(layer.id, doc.layers().get(idx).id);
  }

  writeNamedViews(rhino, doc, payload.namedViews, mmPer);

  const skipped = [];
  // Joined solids written with their faces in the sew's pieces, the joined faces having been refused: [{ name, why }].
  const split = [];
  // Breps written with a face lacking its render mesh, the face's tessellation having outgrown the bound: [{ name, faces }].
  const unmeshed = [];
  /* Groups by name, made on first use. A Rhino group selects its members as
     one and Ungroup takes it apart; an object may sit in several. */
  const groupIndexByName = new Map();
  const groupIndex = (gname) => {
    if (groupIndexByName.has(gname)) return groupIndexByName.get(gname);
    const g = new rhino.Group();
    g.name = gname;
    doc.groups().add(g);
    const idx = doc.groups().count - 1;
    groupIndexByName.set(gname, idx);
    return idx;
  };
  const materialIndexOf = new Map();
  const materialIndex = (spec) => {
    const key = JSON.stringify(spec);
    if (!materialIndexOf.has(key)) materialIndexOf.set(key, doc.materials().add(materialToRhino(rhino, spec)));
    return materialIndexOf.get(key);
  };
  const fromObject = rhino.ObjectMaterialSource && rhino.ObjectMaterialSource.MaterialFromObject;
  const attrsOf = (obj) => {
    const attrs = new rhino.ObjectAttributes();
    if (obj.name && !obj.unnamed) attrs.name = obj.name;
    setExtraAttributes(rhino, attrs, obj.extra);
    if (obj.material && fromObject != null) { const mi = materialIndex(obj.material); if (mi >= 0) { attrs.materialIndex = mi; attrs.materialSource = fromObject; } }
    for (const gname of obj.groups || []) attrs.addToGroup(groupIndex(String(gname)));
    for (const [key, value] of Object.entries(obj.userStrings || {})) attrs.setUserString(key, String(value));
    if (obj.hidden) attrs.mode = rhino.ObjectMode.Hidden;
    else if (obj.locked) attrs.mode = rhino.ObjectMode.Locked;
    if (obj.layerId != null && layerIdToIndex.has(obj.layerId)) {
      attrs.layerIndex = layerIdToIndex.get(obj.layerId);
    }
    /* The color needs its source set, not just its value. An
       ObjectAttributes carries both an objectColor and a colorSource saying
       whether to use it; writing the color alone leaves the source at
       "by layer" and Rhino draws the layer's color, so the object's own
       color is present in the file and invisible in the viewport. */
    if (obj.color) {
      const oc = obj.color;
      attrs.objectColor = { r: oc.r, g: oc.g, b: oc.b, a: oc.a == null ? 255 : oc.a };
      if (rhino.ObjectColorSource && rhino.ObjectColorSource.ColorFromObject != null) {
        attrs.colorSource = rhino.ObjectColorSource.ColorFromObject;
      }
    }
    return attrs;
  };
  /* A Brep goes in at the file's unit, with its render meshes when asked (default
     on; `renderMeshes: false` writes none). The meshes are made in millimetres
     from the Brep as built, then scaled with it. */
  const addBrep = (sink, brep, attrs) => {
    const made = payload.renderMeshes === false ? null : renderMeshesOfBrep(rhino, brep, payload.tolerance, 1 / mmPer, tessellateBrep);
    toUnit(brep);
    if (made) {
      const faces = brep.faces();
      made.meshes.forEach((m, i) => { if (m) { try { faces.get(i).setMesh(m, rhino.MeshType.Render); } catch { /* the Brep stands without it */ } } });
      if (made.unmeshed.length) unmeshed.push({ name: attrs && attrs.name || null, faces: made.unmeshed.slice() });
    }
    sink.add(brep, attrs);
  };
  const writeLeaf = (obj, attrs, sink) => {
    if (obj.kind === 'kept') {
      const built = keptToRhino(rhino, obj, mmPer);
      if (built.geometry) sink.add(built.geometry, attrs);
      else skipped.push({ name: obj.name || null, kind: `kept geometry (${built.reason})` });
    } else if (obj.kind === 'point') {
      sink.addPoint(pointToRhino(obj.point).map((v) => v / mmPer), attrs);
    } else if (obj.kind === 'curve') {
      const nc = curveToRhino(rhino, obj);
      /* The kind is derived from the geometry, not declared by the caller. A
         declared kind would have to be trusted, and a payload saying "circle"
         over control points that are not one writes a file whose analytic
         parameters and whose curve disagree. Asking OpenNURBS makes the two
         ends of this module symmetric — export and import ask the same
         question of the same evaluator — and it costs the caller nothing. */
      const chain = obj.segments && obj.segments.length ? polyCurveToRhino(rhino, obj.segments) : null;
      const analytic = chain ? null : analyticCurveOf(nc);
      const analyticGeo = analytic ? analyticCurveToRhino(rhino, analytic) : null;
      if (chain) {
        sink.addCurve(toUnit(chain), attrs);
      } else if (analyticGeo) {
        const domain = curveDomain(obj);
        if (domain) analyticGeo.domain = domain;
        sink.addCurve(toUnit(analyticGeo), attrs);
      } else {
        sink.addCurve(toUnit(nc), attrs);
      }
    } else if (obj.kind === 'surface') {
      const ns = surfaceToRhino(rhino, obj);
      sink.addSurface(toUnit(ns), attrs);
    } else if (obj.kind === 'trimmedsurface') {
      const built = trimmedSurfaceToRhinoBrep(rhino, obj, payload.tolerance);
      if (built && built.brep) addBrep(sink, built.brep, attrs);
      else skipped.push({ name: obj.name || null, kind: `trimmed surface (OpenNURBS rejected it: ${built ? built.log.split('\n')[0] : 'could not be built'})` });
    } else if (obj.kind === 'brep') {
      // A whole solid as one brep, and a refusal here must not cost the object.
      // The record is an attempt at a better representation of geometry the
      // caller can also express as loose trimmed faces, so it sends those along
      // as `fallback` and a rejected join degrades to them: worse, named, and
      // still every face in the file. Without the fallback a validator refusal
      // would write nothing for the object.
      const shownColor = obj.material?.color ? String(obj.material.color).toLowerCase()
        : obj.color ? `#${[obj.color.r, obj.color.g, obj.color.b].map((v) => v.toString(16).padStart(2, '0')).join('')}` : null;
      let built = brepRecordToRhino(rhino, obj.record, payload.tolerance, shownColor);
      // `recordSplit` is the same solid with each face in the pieces it was sewn as: still one joined
      // solid when OpenNURBS refuses a face joined from its pieces, and named as written that way.
      if (!(built && built.brep) && obj.recordSplit) {
        const again = brepRecordToRhino(rhino, obj.recordSplit, payload.tolerance, shownColor);
        if (again && again.brep) {
          split.push({ name: obj.name || null, why: built ? built.log.split('\n')[0] : 'could not be built' });
          built = again;
        }
      }
      if (built && built.brep) {
        addBrep(sink, built.brep, attrs);
      } else {
        const why = built ? built.log.split('\n')[0] : 'could not be built';
        let wrote = 0;
        for (const face of obj.fallback || []) {
          const fb = trimmedSurfaceToRhinoBrep(rhino, face, payload.tolerance);
          if (fb && fb.brep) {
            if (face.faceColor) faceColorToRhino(fb.brep, 0, face.faceColor);
            const fattrs = new rhino.ObjectAttributes();
            if (face.name) fattrs.name = face.name;
            fattrs.layerIndex = attrs.layerIndex;
            if (obj.hidden) fattrs.mode = rhino.ObjectMode.Hidden;
            else if (obj.locked) fattrs.mode = rhino.ObjectMode.Locked;
            if (fromObject != null && attrs.materialSource === fromObject) { fattrs.materialIndex = attrs.materialIndex; fattrs.materialSource = fromObject; }
            addBrep(sink, fb.brep, fattrs);
            wrote++;
          }
        }
        skipped.push({
          name: obj.name || null,
          kind: `joined solid (OpenNURBS rejected it: ${why})`
            + (wrote ? ` — written as ${wrote} loose trimmed face(s) instead` : ', and it has no loose faces to fall back on'),
        });
      }
    } else if (obj.kind === 'subd') {
      const built = subdToRhino(rhino, obj);
      if (built.subd) sink.add(toUnit(built.subd), attrs);
      else skipped.push({ name: obj.name || null, kind: `SubD (${built.reason})` });
    } else if (obj.kind === 'dimension') {
      const built = dimensionToRhino(doc, obj, attrs, mmPer);
      if (built.reason) skipped.push({ name: obj.name || null, kind: `dimension (${built.reason})` });
    } else if (obj.kind === 'mesh') {
      const built = meshToRhino(rhino, obj);
      if (built.mesh) sink.addMesh(toUnit(built.mesh), attrs);
      else skipped.push({ name: obj.name || null, kind: `mesh (${built.reason})` });
    } else {
      skipped.push({ name: obj.name || null, kind: obj.kind });
    }
  };
  /* A block is one definition and one reference per placement. Its members are
     written exactly as loose objects are (same geometry paths, same attributes),
     but into the definition, at the origin the placements are measured from. A
     member `{ kind: 'ref', key, xf }` places an earlier block (by its `key`) inside
     this one. A placement is a 4x4 row-major transform in millimetres, as an array
     or as `{ xf, name, layerId, ... }` with its own attributes; without them it
     takes the block's. The translation is divided by mmPer here as the geometry
     is, and the rotation part is unit-free. A member the writer refuses is named
     in `skipped`; a block left with no member writes no definition. */
  const defSink = (geos, atts) => ({
    add: (g, a) => { geos.push(g); atts.push(a); },
    addCurve: (g, a) => { geos.push(g); atts.push(a); },
    addSurface: (g, a) => { geos.push(g); atts.push(a); },
    addMesh: (g, a) => { geos.push(g); atts.push(a); },
    addPoint: (xyz, a) => { geos.push(new rhino.Point(xyz)); atts.push(a); },
  });
  const xformOf = (row) => {
    const xf = rhino.Transform.identity();
    const set = ['m00', 'm01', 'm02', 'm03', 'm10', 'm11', 'm12', 'm13', 'm20', 'm21', 'm22', 'm23', 'm30', 'm31', 'm32', 'm33'];
    for (let i = 0; i < row.length; i++) xf[set[i]] = (i === 3 || i === 7 || i === 11) ? row[i] / mmPer : row[i];
    return xf;
  };
  // Colour and material "by parent" are set on a definition's member or nested reference, never on a loose object.
  const memberAttrsOf = (m) => {
    const a = attrsOf(m);
    // A definition member's mode says it is a definition member; hiding it is its visibility.
    if (m.hidden) a.visible = false;
    if (m.colorFromParent && rhino.ObjectColorSource) a.colorSource = rhino.ObjectColorSource.ColorFromParent;
    if (m.materialFromParent && rhino.ObjectMaterialSource) a.materialSource = rhino.ObjectMaterialSource.MaterialFromParent;
    return a;
  };
  const defIdByKey = new Map(), defNames = new Set();
  const writeBlock = (blk) => {
    const geos = [], atts = [];
    const sink = defSink(geos, atts);
    for (const m of blk.members || []) {
      if (m.kind !== 'ref') { writeLeaf(m, memberAttrsOf(m), sink); continue; }
      const id = defIdByKey.get(m.key);
      if (id) sink.add(new rhino.InstanceReference(id, xformOf(m.xf)), memberAttrsOf(m));
      else skipped.push({ name: m.name || null, kind: 'block reference (its definition was not written)' });
    }
    if (!geos.length) return;
    // Definition names are unique in a file.
    const base = blk.name || 'Block';
    let name = base;
    for (let n = 2; defNames.has(name.toLowerCase()); n++) name = `${base} ${n}`;
    defNames.add(name.toLowerCase());
    const defIndex = doc.instanceDefinitions().add(name, blk.description || '', '', '', [0, 0, 0], geos, atts);
    if (defIndex < 0) { skipped.push({ name: blk.name || null, kind: 'block (OpenNURBS refused the definition)' }); return; }
    const defId = doc.instanceDefinitions().get(defIndex).id;
    if (blk.key != null) defIdByKey.set(blk.key, defId);
    for (const p of blk.placements || []) {
      const own = Array.isArray(p) ? blk : p;
      doc.objects().add(new rhino.InstanceReference(defId, xformOf(Array.isArray(p) ? p : p.xf)), attrsOf(own));
    }
  };
  const docSink = { add: (g, a) => doc.objects().add(g, a), addCurve: (g, a) => doc.objects().addCurve(g, a), addSurface: (g, a) => doc.objects().addSurface(g, a), addMesh: (g, a) => doc.objects().addMesh(g, a), addPoint: (p, a) => doc.objects().addPoint(p, a) };
  for (const obj of payload.objects || []) {
    if (obj.kind === 'block') writeBlock(obj);
    else writeLeaf(obj, attrsOf(obj), docSink);
  }

  const bytes = doc.toByteArray();
  return { bytes, skipped, split, unmeshed };
}

// Document import
//
// Reads a .3dm file back into the plain-data shape exportDocument()
// consumes, plus a `skipped` array naming (never silently dropping) anything
// it cannot read at all. A Brep of any face count
// imports — a single-face Brep as one plain surface, a multi-face Brep as one
// panel per face, each carrying its own trim loops as 3-D polylines under
// `trimEdges3d`. Turning those into the (u,v) the app stores is the caller's
// job and can fail; a panel whose boundary is not recovered arrives at its
// full untrimmed extent, and the app says so. Each panel is named with a
// "face N" suffix. worker.js turns these plain objects back into table
// entries (a curve/surface imports as a plain baked leaf, no history, the
// same as Bake).
// Millimetres per unit for every unit system openNURBS names. The app is millimetre-only, so a file in any of these
// is converted on import. A file that declares no unit (None, Unset, or a custom unit with no size) is read as
// millimetres and the reader says so (`unitsUnknown`).
export const MM_PER_UNIT = {
  angstroms: 1e-7, nanometers: 1e-6, microns: 1e-3, millimeters: 1, centimeters: 10, decimeters: 100, meters: 1000,
  dekameters: 1e4, hectometers: 1e5, kilometers: 1e6, megameters: 1e9, gigameters: 1e12,
  microinches: 25.4e-6, mils: 0.0254, inches: 25.4, feet: 304.8, yards: 914.4, miles: 1609344,
  printerpoints: 25.4 / 72, printerpicas: 25.4 / 6, nauticalmiles: 1852000,
  astronomicalunits: 1.495978707e14, lightyears: 9.4607304725808e18, parsecs: 3.08567758149137e19,
};

/* A custom unit's size, which the binding does not expose: meters per unit from the model units chunk of the file
   (chunk version, unit system, three tolerances, display mode, precision, then the double). Null when not found. */
function customMmPerUnit(bytes) {
  const u = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const view = new DataView(u.buffer, u.byteOffset, u.byteLength);
  const CUSTOM = 11, HEAD = 4 + 4 + 3 * 8 + 4 + 4;
  for (let i = 0; i + 80 < u.length; i++) {
    if (u[i] !== 0x31 || u[i + 1] !== 0x80 || u[i + 2] !== 0 || u[i + 3] !== 0x20) continue;
    for (const at of [i + 12, i + 8]) {   // 8-byte chunk lengths from archive version 50, 4 before
      const version = view.getInt32(at, true);
      if (version < 101 || version > 199 || view.getInt32(at + 4, true) !== CUSTOM) continue;
      const meters = view.getFloat64(at + HEAD, true);
      return meters > 0 && Number.isFinite(meters) ? meters * 1000 : null;
    }
  }
  return null;
}

// Object user strings as a plain {key: value}, or null when the object carries none.
function userStringsOf(attrs) {
  try {
    const list = typeof attrs.getUserStrings === 'function' ? attrs.getUserStrings() : null;
    if (!list || !list.length) return null;
    const out = {};
    for (const kv of list) if (kv && kv[0] != null) out[String(kv[0])] = String(kv[1] == null ? '' : kv[1]);
    return Object.keys(out).length ? out : null;
  } catch { return null; }
}
// The document's user strings as a plain {key: value}, or null when it has none.
function docStringsOf(doc) {
  try {
    const t = typeof doc.strings === 'function' ? doc.strings() : null;
    if (!t) return null;
    const out = {};
    for (let i = 0; i < t.count; i++) { const kv = t.get(i); if (kv && kv[0] != null) out[String(kv[0])] = String(kv[1] == null ? '' : kv[1]); }
    return Object.keys(out).length ? out : null;
  } catch { return null; }
}

/* What the app cannot draw or edit still travels: a light, a hatch, a morph control, a text dot and any other
   kind arrives as { kind: 'passenger', what, points, label } carrying its own geometry (`kept`), so the caller can
   stand something in its place and write it back. `points` is where it is, in millimeters: one point for a dot, a
   light or anything without size, else a path round its bounding box (a closed rectangle when flat). */
function passengerFromRhino(rhino, geo, what) {
  const xyz = (p) => [p[0], p[1], p[2]];
  const kind = describeRhinoGeometry(geo);
  if (kind === 'TextDot') return { what: 'Text dot', points: [xyz(geo.point)], label: String(geo.text || '') };
  if (kind === 'Light') return { what: 'Light', points: [xyz(geo.location)], label: 'Light' };
  const type = geo.objectType;
  const name = type === rhino.ObjectType.MorphControl ? 'Morph control' : type === rhino.ObjectType.Hatch ? 'Hatch' : type === rhino.ObjectType.Annotation ? 'Annotation' : what || kind;
  let lo = [0, 0, 0], hi = [0, 0, 0];
  try { const b = geo.getBoundingBox(); if (b.min.every((v, k) => v <= b.max[k])) { lo = xyz(b.min); hi = xyz(b.max); } } catch { /* no extent: a point at the origin */ }
  const span = Math.max(...hi.map((v, k) => v - lo[k]));
  const axes = [0, 1, 2].filter((k) => hi[k] - lo[k] > span * 1e-9);
  const at = (...on) => lo.map((v, k) => (on.includes(k) ? hi[k] : v));
  const [i, j, k] = axes;
  const points = axes.length === 0 ? [lo] : axes.length === 1 ? [lo, at(i)]
    : axes.length === 2 ? [lo, at(i), at(i, j), at(j), lo]
      : [lo, at(i), at(i, j), at(j), lo, at(k), at(i, k), at(i), at(i, k), at(i, j, k), at(i, j), at(i, j, k), at(j, k), at(j), at(j, k), at(k)];
  return { what: name, points };
}

/* One object's geometry as text, losing nothing. `encode()` writes the Rhino 6 archive, which drops what came
   later (a SubD's edge sharpness among it), so a face-bearing object from a newer file travels as a file holding it
   alone; curves and points are the same in every version, and the small form is kept for them. */
function geometryAsFiled(rhino, geo, fileVersion) {
  const OT = rhino.ObjectType;
  if (fileVersion <= 60 || geo.objectType === OT.Curve || geo.objectType === OT.Point) return JSON.stringify(geo.encode());
  const alone = new rhino.File3dm();
  alone.objects().add(geo, new rhino.ObjectAttributes());
  const bytes = alone.toByteArray();
  alone.delete();   // the binding frees nothing by itself, and a large file makes thousands of these
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(text);
}
function geometryFromFiled(rhino, text) {
  if (text[0] === '{') return rhino.CommonObject.decode(JSON.parse(text));
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const alone = rhino.File3dm.fromByteArray(bytes), object = alone.objects().get(0);
  const geometry = object ? object.geometry().duplicate() : null;
  alone.delete();
  return geometry;
}

// Layers with every parent ahead of its children, which is what adding them one at a time needs; the file may list
// them in any order. A parent missing from the list, or a cycle, leaves the layer where it falls.
function parentsFirst(list) {
  const byId = new Map(list.map((l) => [l.id, l])), done = new Set(), out = [];
  const put = (l, open) => {
    if (done.has(l.id) || open.has(l.id)) return;
    open.add(l.id);
    const parent = l.parentId != null ? byId.get(l.parentId) : null;
    if (parent) put(parent, open);
    done.add(l.id);
    out.push(l);
  };
  for (const l of list) put(l, new Set());
  return out;
}

/* A parent listed after its child in the layer table reads back as no parent: the binding's reader only resolves one
   it has already met. A layer record stores its id and then its parent's, so the parent is taken from the file: the
   16 bytes after a layer's id, when they are another layer's id. Returns child id to parent id. */
function filedLayerParents(bytes, ids) {
  const u = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const view = new DataView(u.buffer, u.byteOffset, u.byteLength);
  const stored = (id) => {
    const h = id.replaceAll('-', '').match(/../g).map((x) => parseInt(x, 16));
    return [h[3], h[2], h[1], h[0], h[5], h[4], h[7], h[6], ...h.slice(8)];
  };
  const byHead = new Map();
  for (const id of ids) {
    const b = stored(id);
    byHead.set((b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)) >>> 0, { id, b });
  }
  const at = (i, b) => { for (let k = 0; k < 16; k++) if (u[i + k] !== b[k]) return false; return true; };
  const out = new Map(), seen = new Set();
  // The layer table comes before the objects, so the walk ends once every layer's record has been passed.
  for (let i = 0; i + 32 <= u.length && seen.size < byHead.size; i++) {
    const own = byHead.get(view.getUint32(i, true));
    if (!own || !at(i, own.b)) continue;
    const next = byHead.get(view.getUint32(i + 16, true));
    if (next && next.id !== own.id && at(i + 16, next.b)) { out.set(own.id, next.id); seen.add(own.id); i += 31; }
    else if (u.subarray(i + 16, i + 32).every((x) => x === 0)) { seen.add(own.id); i += 31; }
  }
  return out;
}

/* Object attributes the app has no control for, carried as { name: value } when a file sets one away from its
   default, and written back as they were. Enumerations travel as their numbers. */
const EXTRA_ATTRIBUTES = ['wireDensity', 'plotWeight', 'displayOrder', 'url', 'castsShadows', 'receivesShadows'];
const EXTRA_ENUMS = { colorSource: 'ObjectColorSource', plotWeightSource: 'ObjectPlotWeightSource', linetypeSource: 'ObjectLinetypeSource', plotColorSource: 'ObjectPlotColorSource', objectDecoration: 'ObjectDecoration' };
function extraAttributesOf(rhino, attrs, plain) {
  const out = {};
  for (const k of EXTRA_ATTRIBUTES) if (attrs[k] !== plain[k]) out[k] = attrs[k];
  for (const k of Object.keys(EXTRA_ENUMS)) if (k !== 'colorSource' && attrs[k] != null && attrs[k].value !== plain[k]?.value) out[k] = attrs[k].value;
  if (out.plotColorSource != null && attrs.plotColor) out.plotColor = attrs.plotColor;
  // A color of the object's own travels as `color`; only the other sources (material, parent) are an attribute.
  const source = attrs.colorSource, CS = rhino.ObjectColorSource;
  if (CS && source != null && source.value !== CS.ColorFromLayer.value && source.value !== CS.ColorFromObject.value) out.colorSource = source.value;
  return Object.keys(out).length ? out : null;
}
function setExtraAttributes(rhino, attrs, extra) {
  for (const [k, v] of Object.entries(extra || {})) {
    if (!EXTRA_ENUMS[k]) { attrs[k] = v; continue; }
    const member = Object.values(rhino[EXTRA_ENUMS[k]] || {}).find((m) => m && m.value === v);
    if (member) attrs[k] = member;
  }
}

export function importDocument(rhino, bytes) {
  const doc = rhino.File3dm.fromByteArray(bytes);
  const fileVersion = Number(doc.archiveVersion) || 80;

  /* The units the file claims. A file authored in inches carries raw numbers
     25.4x off in a millimeter-only app, so every object is scaled into
     millimetres as it is read (and the tolerance with it), and the caller is
     told the unit and the factor so the conversion is said, never silent. */
  const units = (() => {
    const us = doc.settings().modelUnitSystem;
    const table = rhino.UnitSystem;
    if (us == null || !table) return null;
    /* rhino3dm's enums are emscripten objects, not numbers — `UnitSystem` is a
       function whose properties are singleton instances carrying a `.value`.
       A `typeof v === 'number'` match therefore never fires. Identity works
       because the binding hands back the same singleton; `.value` is the
       fallback. */
    for (const k of Object.keys(table)) {
      if (k === 'values') continue;
      const v = table[k];
      if (v === us || (v && us && v.value != null && v.value === us.value)) return String(k).toLowerCase();
    }
    return null;
  })();
  const unitSize = units === 'customunits' ? customMmPerUnit(bytes) : MM_PER_UNIT[units] || null;
  const mmPerUnit = unitSize || 1;
  const tolerance = doc.settings().modelAbsoluteTolerance * mmPerUnit;

  const layerGuidToId = new Map();
  const layers = [];
  const rlayers = doc.layers();
  for (let i = 0; i < rlayers.count; i++) {
    const l = rlayers.get(i);
    layerGuidToId.set(l.id, i);
  }
  const NIL_GUID = '00000000-0000-0000-0000-000000000000';
  const filed = rlayers.count > 1 ? filedLayerParents(bytes, [...layerGuidToId.keys()].map(String)) : new Map();
  for (let i = 0; i < rlayers.count; i++) {
    const l = rlayers.get(i);
    const own = l.parentLayerId && l.parentLayerId !== NIL_GUID ? l.parentLayerId : filed.get(String(l.id));
    const parentId = own && layerGuidToId.has(own) ? layerGuidToId.get(own) : null;
    // visible/locked ride back too.
    layers.push({ id: i, name: l.name || `Layer${i}`, color: l.color, parentId,
      visible: l.visible !== false, locked: !!l.locked,
      plotColor: l.plotColor, plotWeight: l.plotWeight, linetypeIndex: l.linetypeIndex });
  }

  let brepGroupSeq = 0;

  const groupNames = [];
  for (let i = 0; i < doc.groups().count; i++) {
    const g = doc.groups().get(i);
    groupNames.push((g && g.name) || `Group ${i + 1}`);
  }
  const objects = [];
  const skipped = [];
  const robjs = doc.objects();
  /* Blocks arrive placed. A block's own geometry lives in the file once, inside
     its definition (object mode InstanceDefinitionObject), at the definition's
     origin; what the model shows are its placements, each a reference with a
     transform. Read as ordinary objects, the definition's pieces came in as
     loose parts at the origin and every placement was missing. So the
     definition's objects are skipped where they stand, and each placement is
     expanded into copies of them moved into place (nested blocks compose their
     transforms, outer applied last), grouped as one, named for the block. A
     member that takes its colour or material from its parent takes the
     placement's. */
  const OT = rhino.ObjectType, MODE = rhino.ObjectMode, MS = rhino.ObjectMaterialSource, CS = rhino.ObjectColorSource;
  const idefById = new Map();
  try { const t = doc.instanceDefinitions(); for (let k = 0; k < t.count; k++) { const d = t.get(k); idefById.set(String(d.id), d); } } catch { /* a build without the table reads no blocks */ }
  const items = [];
  let placements = 0;
  const memberAttrs = (ma, ra, blockName) => {
    const own = { name: ma.name || blockName };
    // A part of a hidden or locked placement is hidden or locked with it.
    if (MODE && (ra.mode === MODE.Hidden || ra.mode === MODE.Locked)) own.mode = ra.mode;
    if (CS && ma.colorSource === CS.ColorFromParent) { own.colorSource = ra.colorSource; own.objectColor = ra.objectColor; }
    if (MS && ma.materialSource === MS.MaterialFromParent) { own.materialSource = ra.materialSource; own.materialIndex = ra.materialIndex; }
    return new Proxy(ma, { get: (t, k) => (k in own ? own[k] : (typeof t[k] === 'function' ? t[k].bind(t) : t[k])) });
  };
  /* What the placements were, for writing them back as blocks: per leaf, the chain of references that reached it
     (definition, member index, transform, the reference's own attributes) and the member as the definition holds it.
     The definition's key is unique to this read, so two files' blocks never merge. */
  const readKey = Math.random().toString(36).slice(2, 10);
  let placed = 0;
  const layerOfAttrs = (a) => (a.layerIndex >= 0 && a.layerIndex < layers.length ? a.layerIndex : null);
  const materialOfAttrs = (a) => {
    try { return MS && a.materialSource === MS.MaterialFromObject && a.materialIndex >= 0 && a.materialIndex < doc.materials().count ? materialFromRhino(doc.materials().get(a.materialIndex)) : null; } catch { return null; }
  };
  const blockAttrs = (a) => {
    const c = a.objectColor, us = userStringsOf(a), material = materialOfAttrs(a);
    return {
      name: a.name || null, layerId: layerOfAttrs(a), ...flagsOf(a),
      ...(CS && a.colorSource === CS.ColorFromObject && c ? { color: { r: c.r, g: c.g, b: c.b, a: c.a == null ? 255 : c.a } } : {}),
      ...(CS && a.colorSource === CS.ColorFromParent ? { colorFromParent: true } : {}),
      ...(MS && a.materialSource === MS.MaterialFromParent ? { materialFromParent: true } : {}),
      ...(material ? { material } : {}), ...(us ? { userStrings: us } : {}),
      groups: (typeof a.getGroupList === 'function' ? (a.getGroupList() || []) : []).map((gi) => groupNames[gi]).filter((g) => g != null),
    };
  };
  const flagsOf = (a) => ({
    ...((MODE && a.mode === MODE.Hidden) || a.visible === false ? { hidden: true } : {}),
    ...(MODE && a.mode === MODE.Locked ? { locked: true } : {}),
  });
  const rowsOf = (t) => ['m00', 'm01', 'm02', 'm03', 'm10', 'm11', 'm12', 'm13', 'm20', 'm21', 'm22', 'm23'].map((k, i) => t[k] * (i % 4 === 3 ? mmPerUnit : 1));
  const place = (ref, refAttrs, outer, depth, label, chain, own, out) => {
    const idef = idefById.get(String(ref.parentIdefId));
    if (!idef || depth > 8) { skipped.push({ name: refAttrs.name || null, objectType: idef ? 'Block (nested too deep)' : 'Block (its definition is missing)' }); return; }
    const xf = outer ? rhino.Transform.multiply(outer, ref.xform) : ref.xform;
    const ids = idef.getObjectIds() || [];
    // A placement of one part is that part; a group of one would only be noise.
    const several = ids.length > 1 || ids.some((id) => { const m = doc.objects().findId(id); return m && OT && m.geometry().objectType === OT.InstanceReference; });
    const group = label || (several ? `${idef.name || 'Block'} ${++placements}` : null);
    for (let i = 0; i < ids.length; i++) {
      const m = doc.objects().findId(ids[i]);
      if (!m) { out.lost = true; continue; }
      const mg = m.geometry(), raw = m.attributes(), ma = memberAttrs(raw, refAttrs, idef.name || 'Block');
      const step = { def: `${readKey}:${idef.id}`, name: idef.name || 'Block', description: idef.description || '', n: ids.length, i, xf: rowsOf(ref.xform), attrs: own };
      if (OT && mg.objectType === OT.InstanceReference) { place(mg, ma, xf, depth + 1, group, [...chain, step], blockAttrs(raw), out); continue; }
      let filed = null;
      try { filed = geometryAsFiled(rhino, mg, fileVersion); } catch { filed = null; }
      const g = mg.duplicate();
      if (!g.transform(xf)) { out.lost = true; skipped.push({ name: ma.name, objectType: 'Block part (its transform was refused)' }); continue; }
      const item = { attrs: ma, geo: g, extraGroups: group ? [group] : [] };
      if (filed) item.block = { chain: [...chain, step], geo: filed, mm: mmPerUnit, leaf: blockAttrs(raw) };
      else out.lost = true;
      items.push(item);
      out.leaves.push(item);
    }
  };
  for (let i = 0; i < robjs.count; i++) {
    const o = robjs.get(i), attrs = o.attributes();
    if (MODE && attrs.mode === MODE.InstanceDefinitionObject) continue;
    const geo = o.geometry();
    if (OT && geo && geo.objectType === OT.InstanceReference) {
      const out = { leaves: [], lost: false }, at = `${readKey}:${++placed}`;
      place(geo, attrs, null, 0, null, [], blockAttrs(attrs), out);
      // A placement missing a part cannot be rebuilt as its block: its parts stay loose.
      for (const item of out.leaves) if (item.block) { if (out.lost) delete item.block; else Object.assign(item.block, { at, leaves: out.leaves.length }); }
    } else items.push({ attrs, geo, extraGroups: [] });
  }
  const plain = new rhino.ObjectAttributes();
  // One object that fails to convert is named in `skipped`; the rest still arrive.
  for (const item of items) try {
    const attrs = item.attrs;
    // The object's geometry as the file holds it, taken before any conversion or unit scaling touches it: an
    // object nobody edits is written back from this (kind 'kept' in exportDocument).
    let asFiled = null;
    try { asFiled = geometryAsFiled(rhino, item.geo, fileVersion); } catch { asFiled = null; }
    // The groups this object belongs to, by name, so a caller can put a
    // grouped set back together; a block placement's group first.
    const groups = [...item.extraGroups, ...(typeof attrs.getGroupList === 'function' ? (attrs.getGroupList() || []) : [])
      .map((gi) => groupNames[gi]).filter((g) => g != null)];
    const objectsBefore = objects.length;
    // Set by a branch that can make nothing of the whole object: it travels as a passenger instead.
    let unread = null;
    // attrs.layerIndex is already a plain index into rlayers, and `layers`
    // above was built in that same index order — so the index is the id, no
    // GUID lookup needed here (layerGuidToId above is only for resolving
    // parent relationships between layers).
    const layerId = attrs.layerIndex >= 0 && attrs.layerIndex < layers.length ? attrs.layerIndex : (layers.length ? 0 : null);
    /* The object's own color, and only when the file says to use it. An
       ObjectAttributes always carries an objectColor; what decides whether it
       means anything is colorSource, so reporting the value unconditionally
       would hand every by-layer object a spurious black. */
    const objColor = (() => {
      const c = attrs.objectColor;
      if (!c) return null;
      const fromObject = rhino.ObjectColorSource && rhino.ObjectColorSource.ColorFromObject != null
        ? attrs.colorSource === rhino.ObjectColorSource.ColorFromObject
        : (c.r || c.g || c.b);
      if (!fromObject) return null;
      return { r: c.r, g: c.g, b: c.b, a: c.a == null ? 255 : c.a };
    })();
    /* An extrusion is a brep Rhino has not expanded. ON_Extrusion is the
       lightweight form Rhino stores many ordinary solids in — most of what a
       box, a boss or a rib is — so it is converted rather than skipped.
       `toBrep` is OpenNURBS's own conversion, so the result takes the ordinary
       Brep path below and a converted extrusion imports exactly as the same
       shape saved as a Brep would. */
    let geo = item.geo;
    if (geo && geo.objectType === rhino.ObjectType.Extrusion && typeof geo.toBrep === 'function') {
      let asBrep = null;
      try { asBrep = geo.toBrep(true); } catch { asBrep = null; }
      if (asBrep) geo = asBrep;
    }
    if (geo && mmPerUnit !== 1 && typeof geo.scale === 'function') geo.scale(mmPerUnit);
    const name = attrs.name || null;
    if (geo.objectType === rhino.ObjectType.Point) {
      objects.push({ kind: 'point', layerId, name, color: objColor, point: pointFromRhino(geo.location) });
    } else if (geo.objectType === rhino.ObjectType.Curve) {
      const nc = geo.toNurbsCurve();
      /* A curve arrives with its kind, and the plain NURBS form arrives with
         it — `kind` stays 'curve' for all four, so a caller that reads only
         degree/knots/ctrlPts keeps working unchanged and one that reads
         `curveKind` rebuilds the Circle, Arc, Line or Polyline it was.
         Reported for every curve, explicitly null for a freeform one: an
         absent field cannot be told apart from a build that does not report
         kinds at all. */
      const analytic = analyticCurveOf(geo);
      objects.push({ kind: 'curve', layerId, name, color: objColor, ...curveFromRhino(nc),
        curveKind: analytic ? analytic.curveKind : null,
        ...(analytic ? analytic.fields : {}),
        ...(geo.constructor.name === 'PolyCurve' ? { segments: polyCurveSegments(rhino, geo) } : {}) });
    } else if (geo.objectType === rhino.ObjectType.Surface) {
      const ns = geo.toNurbsSurface();
      objects.push({ kind: 'surface', layerId, name, color: objColor, ...surfaceFromRhino(ns) });
    } else if (geo.objectType === rhino.ObjectType.Brep) {
      // A single-face Brep with trivial trimming is its own untrimmed
      // surface, and imports as one plain editable surface with no naming
      // suffix.
      //
      // A multi-face Brep (a mechanical part — a fillet, a counterbore, an
      // arm) brings each face's untrimmed underlying surface in as a panel,
      // with its trim loops as 3-D polylines under `trimEdges3d` for the
      // caller to recover. A face whose boundary is not recovered comes back
      // at its full untrimmed extent, which can be larger than the part
      // showed at that spot. Each panel's name gets a "face N" suffix.
      const faces = geo.faces();
      const faceCount = faces.count;
      if (faceCount === 1 && geo.isSurface) {
        const face = faces.get(0);
        const ns = face.underlyingSurface().toNurbsSurface();
        const faceColor = faceColorFromRhino(face);
        objects.push({ kind: 'surface', layerId, name, color: objColor, ...surfaceFromRhino(ns), ...(faceColor ? { faceColor } : {}) });
      } else {
        /* A multi-face brep is one object. The faces convert one at a time,
           each carrying the index of the brep it came from (`brepGroup`), and
           the caller assembles them back into the one object they were;
           without that grouping a solid would arrive as loose sheets with no
           topology for a command that needs a solid to act on. `isSolid`
           travels too, because whether a thing is closed is a fact the file
           already knows. */
        let anyFaceFailed = false;
        const brepGroup = brepGroupSeq++;
        for (let f = 0; f < faceCount; f++) {
          try {
            const face = faces.get(f);
            const ns = face.underlyingSurface().toNurbsSurface();
            const panelName = name ? `${name} face ${f + 1}` : null;
            const trimEdges3d = faceTrimLoopsFromRhino(geo, face, tolerance, !!geo.isSolid);
            const faceColor = faceColorFromRhino(face);
            objects.push({ kind: 'surface', layerId, name: panelName, color: objColor, ...surfaceFromRhino(ns), trimEdges3d, ...(faceColor ? { faceColor } : {}),
              brepGroup, brepName: name || null, brepIsSolid: !!geo.isSolid, brepFaceCount: faceCount });
          } catch (err) {
            anyFaceFailed = true;
          }
        }
        if (anyFaceFailed && objects.length === objectsBefore) unread = 'Brep (its faces failed to convert)';
        else if (anyFaceFailed) skipped.push({ name, objectType: 'Brep (one or more faces failed to convert)' });
      }
    } else if (isRhinoSubD(rhino, geo)) {
      // A Rhino SubD arrives as a SuperB cage — see subdCageFromRhino.
      // Refuses by name rather than degrading to a mesh if the control net
      // cannot be read: a mesh that looks right and edits wrong is the one
      // outcome the SubD design rules out.
      try {
        const { cage, creasesLost } = subdCageFromRhino(rhino, geo);
        objects.push({ kind: 'subd', layerId, name, color: objColor, cage, creasesLost });
      } catch (err) {
        unread = `SubD (${err && err.message ? err.message : 'control net unreadable'})`;
      }
    } else if (isLinearDimension(rhino, geo)) {
      const dim = dimensionFromRhino(rhino, geo);
      if (dim) objects.push({ kind: 'dimension', layerId, name, color: objColor, dim });
      else unread = 'Dimension (points unreadable)';
    } else if (geo.objectType === rhino.ObjectType.Mesh) {
      const mv = geo.vertices(), mf = geo.faces();
      const vertices = [], faces = [];
      for (let k = 0; k < mv.count; k++) { const p = mv.get(k); vertices.push([p[0], p[1], p[2]]); }
      for (let k = 0; k < mf.count; k++) { const f = mf.get(k); faces.push(f[2] === f[3] ? [f[0], f[1], f[2]] : [f[0], f[1], f[2], f[3]]); }
      if (vertices.length && faces.length) objects.push({ kind: 'mesh', layerId, name, color: objColor, vertices, faces });
      else unread = 'Mesh (empty)';
    } else {
      unread = describeRhinoGeometry(geo);
    }
    const passenger = unread !== null || describeRhinoGeometry(geo) === 'TextDot';
    if (passenger && asFiled) objects.push({ kind: 'passenger', layerId, name, color: objColor, ...passengerFromRhino(rhino, geo, unread) });
    // Without its geometry there is nothing to write back: named, never silently dropped.
    else if (passenger) skipped.push({ name, objectType: unread || 'Text dot' });
    // Once per file object, on its first record; a dimension is rebuilt from its recipe, its style living in the document.
    if (asFiled && objects.length > objectsBefore && objects[objectsBefore].kind !== 'dimension') objects[objectsBefore].kept = { geo: asFiled, mm: mmPerUnit, ...(objects.slice(objectsBefore).some((o) => o.faceColor) ? { inked: true } : {}) };
    if (item.block && objects.length > objectsBefore) objects[objectsBefore].block = item.block;
    if (groups.length) for (let k = objectsBefore; k < objects.length; k++) objects[k].groups = groups;
    const extra = extraAttributesOf(rhino, attrs, plain);
    for (let k = objectsBefore; k < objects.length; k++) Object.assign(objects[k], flagsOf(attrs), extra ? { extra } : null);
    // The object's own user strings and id travel with what it became, so a caller can read who wrote it.
    if (objects.length > objectsBefore) {
      const us = userStringsOf(attrs);
      let oid = null;
      try { oid = attrs.id ? String(attrs.id) : null; } catch { oid = null; }
      // Its material: its own, or its layer's when it takes the layer's.
      let material = null;
      try {
        const src = attrs.materialSource, MS = rhino.ObjectMaterialSource;
        let mi = -1;
        if (MS && src === MS.MaterialFromObject) mi = attrs.materialIndex;
        else if (MS && src === MS.MaterialFromLayer && attrs.layerIndex >= 0 && attrs.layerIndex < rlayers.count) mi = rlayers.get(attrs.layerIndex).renderMaterialIndex;
        if (mi >= 0 && mi < doc.materials().count) material = materialFromRhino(doc.materials().get(mi));
      } catch { material = null; }
      for (let k = objectsBefore; k < objects.length; k++) {
        if (us) objects[k].userStrings = us;
        if (oid) objects[k].objectId = oid;
        if (material) objects[k].material = material;
      }
    }
  } catch (err) {
    skipped.push({ name: item.attrs.name || null, objectType: `Unreadable object (${(err && err.message) || err})` });
  }

  return { tolerance, units, mmPerUnit, ...(unitSize ? {} : { unitsUnknown: true }), layers: parentsFirst(layers), objects, skipped, docStrings: docStringsOf(doc), namedViews: readNamedViews(doc, mmPerUnit) };
}
