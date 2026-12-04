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

// A face's trim loops, read out as 3-D polylines rather than as (u,v) curves,
// because rhino3dm exposes no 2-D pcurve at all: BrepTrim carries only
// edgeIndex/isReversed/startVertexIndex/endVertexIndex, and Brep has no
// curves2D list (measured, and pinned by a test). What is
// exact is the 3-D edge behind each trim, so that is what comes out here.
//
// Turning those into (u,v) is not done here. Inversion needs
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
// at two points; a circle refines until it is a circle. The cap is a bound on
// pathological input, not a target, and it is stated in the refusal path
// rather than silently truncating.
function sampleRhinoEdge(edge, reversed, tolerance) {
  const dom = edge.domain;
  const t0 = dom[0], t1 = dom[1];
  const at = (t) => { const p = edge.pointAt(t); return [p[0], p[1], p[2]]; };
  const tol = Math.max(tolerance || 0, 1e-9);
  const MAX_POINTS = 2048;
  const pts = [at(t0)];
  // Explicit stack rather than recursion: a near-degenerate edge can subdivide
  // deeply, and blowing the call stack inside an import is a worse failure
  // than a coarse curve.
  const stack = [[t0, t1]];
  while (stack.length && pts.length < MAX_POINTS) {
    const [a, b] = stack.pop();
    const pa = pts[pts.length - 1];
    const pb = at(b);
    const m = 0.5 * (a + b);
    const pm = at(m);
    // Distance from the true midpoint to the chord's own midpoint — the
    // sagitta. Cheaper than a point-to-segment distance and identical to it
    // for the shallow arcs subdivision converges to.
    const cx = 0.5 * (pa[0] + pb[0]), cy = 0.5 * (pa[1] + pb[1]), cz = 0.5 * (pa[2] + pb[2]);
    const sag = Math.hypot(pm[0] - cx, pm[1] - cy, pm[2] - cz);
    if (sag > tol && (b - a) > 1e-12) { stack.push([m, b], [a, m]); }
    else { pts.push(pb); }
  }
  // Hitting the cap means the walk stopped before the edge's end, so the
  // polyline does not reach the next trim's start and the loop it belongs to
  // would close across a gap — a boundary that is wrong rather than coarse.
  // Refuse the loop instead: the caller falls back to the untrimmed face and
  // the app names it.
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
export function faceTrimLoopsFromRhino(brep, face, tolerance) {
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
    let readable = true;
    for (let j = 0; j < trims.count; j++) {
      const trim = trims.get(j);
      // A singular trim (a pole, where a whole surface edge collapses to one
      // point) names no edge. It is a real part of the loop's topology but it
      // contributes no 3-D curve to walk, so it is skipped rather than
      // treated as a failure — a sphere's or revolve's cap is normal.
      if (trim.edgeIndex < 0 || trim.edgeIndex >= edges.count) continue;
      let pts;
      try { pts = sampleRhinoEdge(edges.get(trim.edgeIndex), !!trim.isReversed, tolerance); }
      catch { readable = false; break; }
      if (!pts) { readable = false; break; } // the walk hit its point cap short of the edge's end
      // Drop the joint duplicate: consecutive trims share a vertex, and two
      // coincident points in a row make a zero-length segment that every
      // downstream winding and self-intersection test has to special-case.
      const start = polyline.length && samePoint3(polyline[polyline.length - 1], pts[0]) ? 1 : 0;
      for (let k = start; k < pts.length; k++) polyline.push(pts[k]);
    }
    if (!readable || polyline.length < 3) continue;
    // Closed by convention everywhere else in this project's loop handling —
    // so the repeated last point is dropped rather than carried.
    if (samePoint3(polyline[0], polyline[polyline.length - 1])) polyline.pop();
    if (polyline.length >= 3) out.push({ kind, polyline });
  }
  return out.length ? out : null;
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
export function isRhinoSubD(rhino, geo) {
  if (describeRhinoGeometry(geo) === 'SubD') return true;
  return rhino.ObjectType && rhino.ObjectType.SubD !== undefined && geo.objectType === rhino.ObjectType.SubD;
}
// A Rhino SubD arrives as its own control net — the cage, which is the
// object, never a refined mesh standing in for it.
//
// Why via Mesh.createFromSubDControlNet and not the SubD itself: the
// rhino3dm JS binding exposes SubD as an opaque handle — isSolid,
// subdivide, clearEvaluationCache, updateAllTagsAndSectorCoefficients,
// and nothing that reads a vertex, an edge or a face (checked against
// rhino3dm 8.17.0 and 8.32.0). This one static hands back the control net as
// a mesh, which for our purposes is exactly the cage.
//
// The second argument matters, though the .d.ts declares this function
// taking none; verified against a Rhino-authored file: false returns the
// welded net (one vertex per cage vertex, which is what a cage means), true
// returns an unwelded per-face copy (4 vertices per quad — the same 108-face
// cage read as 110 vertices welded and 432 unwelded). Welded is the only
// correct reading; an unwelded net would import as a cage whose faces share
// no vertices and therefore subdivide into disconnected pieces.
//
// Known limitation: creases do not survive. A mesh carries no crease weights
// and the SubD handle exposes none, so a creased Rhino SubD imports smooth.
// That is reported through `creasesLost`.
export function subdCageFromRhino(rhino, subd) {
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
    const loop = f[2] === f[3] ? [f[0], f[1], f[2]] : [f[0], f[1], f[2], f[3]];
    faces.push(loop);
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
  // equal to the one before it is not added.
  const same = (a, b) => a[0] === b[0] && a[1] === b[1] && (a.length > 2 ? a[2] : 0) === (b.length > 2 ? b[2] : 0);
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
      const v0 = brep.newVertex(pts3d[0], tol);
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
    // geometrically. A one-run loop shares its single vertex with itself, which
    // is the polyline path's shape reached by the same rule.
    const runs = loop.fit.runs;
    const verts = runs.map((r) => brep.newVertex(euclideanCtrlPt(r.edge.ctrlPts[0]), tol));
    if (verts.some((v) => v < 0)) return null;

    for (const [ri, run] of runs.entries()) {
      const c3 = brep.addEdgeCurve(curveToRhino(rhino, run.edge));
      const c2 = brep.addTrimCurve(curveToRhino(rhino, run.pcurve));
      if (c3 < 0 || c2 < 0) return null;
      // The edge's own tolerance is how far the surface image of the pcurve can
      // sit from the edge curve — two independent approximations of one
      // boundary. Supplied measured by whoever made the fit, and never allowed
      // below the document tolerance, which is the floor everything else here
      // is written to.
      const edgeTol = Number.isFinite(run.tolerance) && run.tolerance > 0
        ? Math.max(run.tolerance, tol) : tol;
      const e = brep.newEdge(verts[ri], verts[(ri + 1) % runs.length], c3, edgeTol);
      if (e < 0) return null;
      if (brep.newTrim(li, e, false, c2, tol) < 0) return null;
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
export function brepRecordToRhino(rhino, record, tolerance) {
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
  const vertexPoints = [];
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
    const a = vertexFor(e.start);
    const b = e.closed ? a : vertexFor(e.end);
    edgeVerts.push({ a, b });
    return brep.newEdge(a, b, c3, Number.isFinite(e.deviation) && e.deviation > 0 ? Math.max(e.deviation, tol) : tol);
  });

  let trimCount = 0;
  for (const f of record.faces) {
    const fi = brep.newFace(surfaceIndex[f.surfaceIndex]);
    if (fi < 0) return { brep: null, log: 'a face was refused' };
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
          const v = walkVertex >= 0 ? walkVertex : vertexFor(t.point);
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
export function meshToRhino(rhino, obj) {
  const mesh = new rhino.Mesh();
  const mv = mesh.vertices(), mf = mesh.faces();
  for (const v of obj.vertices || []) mv.add(v[0], v[1], v[2]);
  for (const f of obj.faces || []) {
    if (f.length === 3) mf.addTriFace(f[0], f[1], f[2]);
    else if (f.length === 4) mf.addQuadFace(f[0], f[1], f[2], f[3]);
  }
  if (!mf.count) return { reason: 'no faces' };
  if (typeof mesh.normals === 'function') { try { mesh.normals().computeNormals(); } catch { /* normals are derived, the mesh stands without them */ } }
  if (typeof mesh.compact === 'function') mesh.compact();
  return { mesh };
}

export function exportDocument(rhino, payload) {
  const doc = new rhino.File3dm();
  doc.settings().modelUnitSystem = rhino.UnitSystem.Millimeters;
  if (Number.isFinite(payload.tolerance)) {
    doc.settings().modelAbsoluteTolerance = payload.tolerance;
  }
  // The document's note, as Rhino's document text (Document User Text) under "Note".
  if (typeof payload.note === 'string' && payload.note.trim() && typeof doc.strings === 'function') doc.strings().set('Note', payload.note);

  const layerIdToIndex = new Map();
  const layerIdToGuid = new Map();
  for (const layer of payload.layers || []) {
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
    if (layer.parentId != null && layerIdToGuid.has(layer.parentId)) {
      rlayer.parentLayerId = layerIdToGuid.get(layer.parentId);
    }
    const idx = doc.layers().add(rlayer);
    layerIdToIndex.set(layer.id, idx);
    layerIdToGuid.set(layer.id, doc.layers().get(idx).id);
  }

  const skipped = [];
  // Joined solids written with their faces in the sew's pieces, the joined faces having been refused: [{ name, why }].
  const split = [];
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
  for (const obj of payload.objects || []) {
    const attrs = new rhino.ObjectAttributes();
    if (obj.name) attrs.name = obj.name;
    for (const gname of obj.groups || []) attrs.addToGroup(groupIndex(String(gname)));
    for (const [key, value] of Object.entries(obj.userStrings || {})) attrs.setUserString(key, String(value));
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
    if (obj.kind === 'point') {
      doc.objects().addPoint(pointToRhino(obj.point), attrs);
    } else if (obj.kind === 'curve') {
      const nc = curveToRhino(rhino, obj);
      /* The kind is derived from the geometry, not declared by the caller. A
         declared kind would have to be trusted, and a payload saying "circle"
         over control points that are not one writes a file whose analytic
         parameters and whose curve disagree. Asking OpenNURBS makes the two
         ends of this module symmetric — export and import ask the same
         question of the same evaluator — and it costs the caller nothing. */
      const analytic = analyticCurveOf(nc);
      const analyticGeo = analytic ? analyticCurveToRhino(rhino, analytic) : null;
      if (analyticGeo) {
        const domain = curveDomain(obj);
        if (domain) analyticGeo.domain = domain;
        doc.objects().addCurve(analyticGeo, attrs);
      } else {
        doc.objects().addCurve(nc, attrs);
      }
    } else if (obj.kind === 'surface') {
      const ns = surfaceToRhino(rhino, obj);
      doc.objects().addSurface(ns, attrs);
    } else if (obj.kind === 'trimmedsurface') {
      const built = trimmedSurfaceToRhinoBrep(rhino, obj, payload.tolerance);
      if (built && built.brep) doc.objects().add(built.brep, attrs);
      else skipped.push({ name: obj.name || null, kind: `trimmed surface (OpenNURBS rejected it: ${built ? built.log.split('\n')[0] : 'could not be built'})` });
    } else if (obj.kind === 'brep') {
      // A whole solid as one brep, and a refusal here must not cost the object.
      // The record is an attempt at a better representation of geometry the
      // caller can also express as loose trimmed faces, so it sends those along
      // as `fallback` and a rejected join degrades to them: worse, named, and
      // still every face in the file. Without the fallback a validator refusal
      // would write nothing for the object.
      let built = brepRecordToRhino(rhino, obj.record, payload.tolerance);
      // `recordSplit` is the same solid with each face in the pieces it was sewn as: still one joined
      // solid when OpenNURBS refuses a face joined from its pieces, and named as written that way.
      if (!(built && built.brep) && obj.recordSplit) {
        const again = brepRecordToRhino(rhino, obj.recordSplit, payload.tolerance);
        if (again && again.brep) {
          split.push({ name: obj.name || null, why: built ? built.log.split('\n')[0] : 'could not be built' });
          built = again;
        }
      }
      if (built && built.brep) {
        doc.objects().add(built.brep, attrs);
      } else {
        const why = built ? built.log.split('\n')[0] : 'could not be built';
        let wrote = 0;
        for (const face of obj.fallback || []) {
          const fb = trimmedSurfaceToRhinoBrep(rhino, face, payload.tolerance);
          if (fb && fb.brep) {
            const fattrs = new rhino.ObjectAttributes();
            if (face.name) fattrs.name = face.name;
            fattrs.layerIndex = attrs.layerIndex;
            doc.objects().add(fb.brep, fattrs);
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
      if (built.subd) doc.objects().add(built.subd, attrs);
      else skipped.push({ name: obj.name || null, kind: `SubD (${built.reason})` });
    } else if (obj.kind === 'mesh') {
      const built = meshToRhino(rhino, obj);
      if (built.mesh) doc.objects().addMesh(built.mesh, attrs);
      else skipped.push({ name: obj.name || null, kind: `mesh (${built.reason})` });
    } else {
      skipped.push({ name: obj.name || null, kind: obj.kind });
    }
  }

  const bytes = doc.toByteArray();
  return { bytes, skipped, split };
}

// Document import
//
// Reads a .3dm file back into the plain-data shape exportDocument()
// consumes, plus a `skipped` array naming (never silently dropping) anything
// this module has no mapping for, such as a Mesh. A Brep of any face count
// imports — a single-face Brep as one plain surface, a multi-face Brep as one
// panel per face, each carrying its own trim loops as 3-D polylines under
// `trimEdges3d`. Turning those into the (u,v) the app stores is the caller's
// job and can fail; a panel whose boundary is not recovered arrives at its
// full untrimmed extent, and the app says so. Each panel is named with a
// "face N" suffix. worker.js turns these plain objects back into table
// entries (a curve/surface imports as a plain baked leaf, no history, the
// same as Bake).
// Millimetres per unit for the unit systems a model is authored in. The app is millimetre-only, so a file in any of
// these is converted on import; a file with no unit system (None, Unset, Custom) is read as millimetres, as before.
const MM_PER_UNIT = {
  angstroms: 1e-7, nanometers: 1e-6, microns: 1e-3, millimeters: 1, centimeters: 10, decimeters: 100, meters: 1000,
  kilometers: 1e6, microinches: 25.4e-6, mils: 0.0254, inches: 25.4, feet: 304.8, yards: 914.4,
};

export function importDocument(rhino, bytes) {
  const doc = rhino.File3dm.fromByteArray(bytes);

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
  const mmPerUnit = (units && MM_PER_UNIT[units]) || 1;
  const tolerance = doc.settings().modelAbsoluteTolerance * mmPerUnit;

  const layerGuidToId = new Map();
  const layers = [];
  const rlayers = doc.layers();
  for (let i = 0; i < rlayers.count; i++) {
    const l = rlayers.get(i);
    layerGuidToId.set(l.id, i);
  }
  const NIL_GUID = '00000000-0000-0000-0000-000000000000';
  for (let i = 0; i < rlayers.count; i++) {
    const l = rlayers.get(i);
    const parentId = l.parentLayerId && l.parentLayerId !== NIL_GUID && layerGuidToId.has(l.parentLayerId)
      ? layerGuidToId.get(l.parentLayerId)
      : null;
    // visible/locked ride back too.
    layers.push({ id: i, name: l.name || `Layer${i}`, color: l.color, parentId,
      visible: l.visible !== false, locked: !!l.locked });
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
  for (let i = 0; i < robjs.count; i++) {
    const o = robjs.get(i);
    const attrs = o.attributes();
    // The groups this object belongs to, by name, so a caller can put a
    // grouped set back together.
    const groups = (typeof attrs.getGroupList === 'function' ? (attrs.getGroupList() || []) : [])
      .map((gi) => groupNames[gi]).filter((g) => g != null);
    const objectsBefore = objects.length;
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
    let geo = o.geometry();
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
        ...(analytic ? analytic.fields : {}) });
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
        objects.push({ kind: 'surface', layerId, name, color: objColor, ...surfaceFromRhino(ns) });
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
            const trimEdges3d = faceTrimLoopsFromRhino(geo, face, tolerance);
            objects.push({ kind: 'surface', layerId, name: panelName, color: objColor, ...surfaceFromRhino(ns), trimEdges3d,
              brepGroup, brepName: name || null, brepIsSolid: !!geo.isSolid, brepFaceCount: faceCount });
          } catch (err) {
            anyFaceFailed = true;
          }
        }
        if (anyFaceFailed) skipped.push({ name, objectType: 'Brep (one or more faces failed to convert)' });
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
        skipped.push({ name, objectType: `SubD (${err && err.message ? err.message : 'control net unreadable'})` });
      }
    } else if (geo.objectType === rhino.ObjectType.Mesh) {
      const mv = geo.vertices(), mf = geo.faces();
      const vertices = [], faces = [];
      for (let k = 0; k < mv.count; k++) { const p = mv.get(k); vertices.push([p[0], p[1], p[2]]); }
      for (let k = 0; k < mf.count; k++) { const f = mf.get(k); faces.push(f[2] === f[3] ? [f[0], f[1], f[2]] : [f[0], f[1], f[2], f[3]]); }
      if (vertices.length && faces.length) objects.push({ kind: 'mesh', layerId, name, color: objColor, vertices, faces });
      else skipped.push({ name, objectType: 'Mesh (empty)' });
    } else {
      // Anything else — an extrusion that did not convert, other object
      // types — is skipped by name, never silently dropped.
      skipped.push({ name, objectType: describeRhinoGeometry(geo) });
    }
    if (groups.length) for (let k = objectsBefore; k < objects.length; k++) objects[k].groups = groups;
  }

  return { tolerance, units, mmPerUnit, layers, objects, skipped };
}
