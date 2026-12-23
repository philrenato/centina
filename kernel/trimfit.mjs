// The exact form of a trimmed face's boundary
//
// Turns one face's (u,v) trim loop — a polyline, which is what marching and
// splitting produce — into the runs of real NURBS curves a B-rep trim loop is
// made of, each with the 3-D edge curve that goes with it.
//
// Why this is not `fitCurveToPoints` called once: a single smooth curve cannot
// represent a boundary that has a corner in it. Asked for a square at a 1e-3
// bound the fitter refuses — closest 3.1e-1 at its full control-point ceiling
// — because no spline of any control-point count rounds a right angle to
// within a thousandth. A loop must therefore be split at its corners first,
// one run per smooth stretch. That is also the edge structure a B-rep is
// supposed to have: a corner of a face boundary is a vertex, and the stretches
// between vertices are its edges.
//
// A smooth join is not a corner, and this does not split at one.
// A stadium — two straight sides closed by two semicircular ends — is a single
// tangent-continuous loop, and it comes back as one run: there is no
// vertex there for a B-rep to have. It costs control points (35 for a 50-point
// loop) and buys a boundary with no false vertices in it. Splitting at
// curvature discontinuities as well would give the tighter description; it is
// not done here because a false vertex is a topology claim, and this module
// would be making it up.
//
// The pcurve and the edge are two independent approximations of one
// boundary, and they cannot be made to agree exactly: the surface image of a
// NURBS curve in (u,v) is not itself a NURBS curve, for the same reason a
// surface's isocurve along an arbitrary parameter path is not one. The
// disagreement between them is precisely what an edge's tolerance means in a
// B-rep, so it is measured here (`consistency`) rather than assumed, and
// handed on to whoever writes the file. Every Brep Rhino writes carries the
// same pair and the same measurement.
import { fitCurveToPoints, maxDeviationFromCurve } from './fitcurve.mjs';
import { surfacePoint } from './surface.mjs';
import { curvePoint, reverseCurve } from './curve.mjs';

// Above this turn between the incoming and outgoing segment, a loop vertex is
// a corner. In radians, and it is a shape question rather than a tolerance
// question — parameter space has no units, so no distance bound could serve.
//
// The value is a discriminator, not a tuned constant. It has to sit above
// the turn a smooth loop's own sampling shows and below the shallowest real
// corner. A closed loop of N samples turns 360/N degrees per step, so 25
// degrees admits any smooth loop sampled at 15 points or more, while the
// shallowest corner it can miss is a 155-degree one. Sampling far coarser than
// that is not a smooth loop being under-described, it is a polygon.
const DEFAULT_CORNER_ANGLE = 25 * Math.PI / 180;

function unitStep(a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const L = Math.hypot(dx, dy);
  return L > 0 ? [dx / L, dy / L] : null;
}

// The loop is stored without its repeated first point, the convention
// everywhere in this project, so index arithmetic wraps.
// Returns { runs, cornerIndices } where each run is a (u,v) point list that
// starts at one corner and ends at the next — adjacent runs therefore share
// their meeting point, which is what makes the fitted curves meet exactly.
// A loop with no corner comes back as one run carrying the repeated first
// point, so it closes.
export function splitLoopAtCorners(uv, opts = {}) {
  const cornerAngle = opts.cornerAngle ?? DEFAULT_CORNER_ANGLE;
  const n = uv.length;
  if (n < 3) return { runs: [], cornerIndices: [] };

  const cornerIndices = [];
  for (let i = 0; i < n; i++) {
    const into = unitStep(uv[(i - 1 + n) % n], uv[i]);
    const outOf = unitStep(uv[i], uv[(i + 1) % n]);
    // A repeated point has no direction and cannot be judged a corner; it is
    // not a corner, it is a duplicate, and the fitter drops it either way.
    if (!into || !outOf) continue;
    const cos = Math.min(1, Math.max(-1, into[0] * outOf[0] + into[1] * outOf[1]));
    if (Math.acos(cos) > cornerAngle) cornerIndices.push(i);
  }

  // One corner is not a split. A loop with a single corner is still one run —
  // it just happens to have a known place to start and end, which is exactly
  // where a closed run wants its seam anyway.
  if (cornerIndices.length < 2) {
    const start = cornerIndices.length === 1 ? cornerIndices[0] : 0;
    const run = [];
    for (let k = 0; k <= n; k++) run.push(uv[(start + k) % n]);
    return { runs: [run], cornerIndices };
  }

  const runs = [];
  for (let k = 0; k < cornerIndices.length; k++) {
    const a = cornerIndices[k], b = cornerIndices[(k + 1) % cornerIndices.length];
    const run = [];
    let i = a;
    for (;;) {
      run.push(uv[i]);
      if (i === b) break;
      i = (i + 1) % n;
    }
    runs.push(run);
  }
  return { runs, cornerIndices };
}

// How far the surface image of the fitted pcurve sits from the fitted edge
// curve — the number an ON_Edge's tolerance is supposed to be. Sampled along
// the pcurve's own domain and measured against the edge curve by the same
// conservative rule every other deviation here uses, so it can only
// over-report.
function pcurveEdgeConsistency(srf, pcurve, edge, samples = 64) {
  const U = pcurve.knots, p = pcurve.degree;
  const t0 = U[p], t1 = U[U.length - 1 - p];
  const imaged = [];
  for (let i = 0; i <= samples; i++) {
    const [u, v] = curvePoint(pcurve, t0 + (t1 - t0) * (i / samples));
    imaged.push(surfacePoint(srf, u, v));
  }
  return maxDeviationFromCurve(imaged, edge);
}

// A side of the loop given by its two ends alone is straight in (u, v), and on
// a curved surface its image is not the chord between them (the end of a
// cylinder's side is an arc). Such a side is halved in (u, v) until every
// midpoint lies within the tolerance of its own chord, so the edge fitted to it
// lies on the surface.
function alongSurface(srf, a, b, tolerance, depth = 0) {
  const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const A = surfacePoint(srf, a[0], a[1]), B = surfacePoint(srf, b[0], b[1]), M = surfacePoint(srf, m[0], m[1]);
  const off = Math.hypot(M[0] - (A[0] + B[0]) / 2, M[1] - (A[1] + B[1]) / 2, M[2] - (A[2] + B[2]) / 2);
  // The first halvings are unconditional: an S bend crosses its chord at the middle.
  if (depth >= 8 || (depth >= 2 && off <= tolerance)) return [a, b];
  return [...alongSurface(srf, a, m, tolerance, depth + 1).slice(0, -1), ...alongSurface(srf, m, b, tolerance, depth + 1)];
}
function sampledSide(srf, run, tolerance) {
  if (run.length !== 2) return run;
  const dense = alongSurface(srf, run[0], run[1], tolerance);
  const A = surfacePoint(srf, run[0][0], run[0][1]), B = surfacePoint(srf, run[1][0], run[1][1]);
  const d = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], L2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const straight = dense.every(([u, v]) => {
    const q = surfacePoint(srf, u, v);
    const t = L2 > 0 ? ((q[0] - A[0]) * d[0] + (q[1] - A[1]) * d[1] + (q[2] - A[2]) * d[2]) / L2 : 0;
    return Math.hypot(q[0] - A[0] - t * d[0], q[1] - A[1] - t * d[1], q[2] - A[2] - t * d[2]) <= tolerance;
  });
  return straight ? run : dense;
}

// A side of the loop that runs one whole side of the surface's domain is that
// boundary curve itself: the control points of the outer row or column, exact
// however long or kinked, with the pcurve a line on the same parameter. Null
// for any other run. A side collapsed to a point has no edge to give.
function domainSide(srf, run, tolerance) {
  if (run.length !== 2) return null;
  const U = srf.knotsU, V = srf.knotsV, net = srf.ctrlNet;
  const dom = [[U[0], U[U.length - 1]], [V[0], V[V.length - 1]]];
  const same = (x, y, k) => Math.abs(x - y) <= (dom[k][1] - dom[k][0]) * 1e-9;
  for (const fixed of [0, 1]) {
    const along = 1 - fixed, [a, b] = run;
    const end = [0, 1].find((e) => same(a[fixed], dom[fixed][e], fixed) && same(b[fixed], dom[fixed][e], fixed));
    if (end === undefined) continue;
    const up = same(a[along], dom[along][0], along) && same(b[along], dom[along][1], along);
    if (!up && !(same(a[along], dom[along][1], along) && same(b[along], dom[along][0], along))) continue;
    const i = end * ((fixed === 0 ? net.length : net[0].length) - 1);
    const row = fixed === 0 ? net[i] : net.map((r) => r[i]);
    let edge = { degree: fixed === 0 ? srf.degV : srf.degU, knots: (fixed === 0 ? V : U).slice(), ctrlPts: row.map((q) => q.slice()) };
    if (row.every((q) => Math.hypot(q[0] - row[0][0], q[1] - row[0][1], q[2] - row[0][2]) <= tolerance)) return null;
    if (!up) edge = reverseCurve(edge);
    const t0 = edge.knots[0], t1 = edge.knots[edge.knots.length - 1];
    const pcurve = { degree: 1, knots: [t0, t0, t1, t1], ctrlPts: [[a[0], a[1], 0, 1], [b[0], b[1], 0, 1]] };
    return { pcurve, edge };
  }
  return null;
}

// opts: { tolerance, cornerAngle, consistencySamples }
// Returns { ok, runs, stats } where each run is
//   { pcurve, edge, tolerance, kind, pcurveDeviation, edgeDeviation, consistency }
// or { ok: false, reason } — never a boundary that missed its bound. A refusal
// is a real outcome here and the caller is expected to keep the polyline,
// which describes the same boundary and is never wrong, only faceted.
export function fitTrimLoop(srf, uv, opts = {}) {
  const tolerance = opts.tolerance ?? 1e-3;
  if (!srf || !srf.ctrlNet) return { ok: false, reason: 'fitTrimLoop needs a surface' };
  if (!Array.isArray(uv) || uv.length < 3) return { ok: false, reason: 'fitTrimLoop needs a loop of at least 3 points' };
  if (!(tolerance > 0)) return { ok: false, reason: 'fitTrimLoop needs a positive tolerance' };

  const { runs: runsUV, cornerIndices } = splitLoopAtCorners(uv, opts);
  if (!runsUV.length) return { ok: false, reason: 'the loop has no run to fit' };

  const runs = [];
  let worstPcurve = 0, worstEdge = 0, worstConsistency = 0, exactRuns = 0;
  for (const run of runsUV) {
    if (run.length < 2) continue;
    const side = domainSide(srf, run, tolerance);
    if (side) {
      exactRuns++;
      runs.push({ ...side, tolerance, kind: 'boundary', pcurveDeviation: 0, edgeDeviation: 0, consistency: 0 });
      continue;
    }
    const runUV = sampledSide(srf, run, tolerance);
    // Exact endpoints, always. A fitted run has to start and end exactly
    // where its neighbors do, or the loop does not close and OpenNURBS
    // rejects it for not joining — a gap at a shared corner is a naked edge
    // wherever it appears. The fitter fixes its end control points to the
    // first and last input point for exactly this, at the cost of a marginally
    // higher residual, and adjacent runs are handed the same shared point.
    const pcurveFit = fitCurveToPoints(runUV.map(([u, v]) => [u, v, 0]), { tolerance, closed: false, exactEndpoints: true });
    if (!pcurveFit.ok) return { ok: false, reason: `the (u,v) boundary did not fit: ${pcurveFit.reason}` };

    const points3d = runUV.map(([u, v]) => surfacePoint(srf, u, v));
    const edgeFit = fitCurveToPoints(points3d, { tolerance, closed: false, exactEndpoints: true });
    if (!edgeFit.ok) return { ok: false, reason: `the 3-D edge did not fit: ${edgeFit.reason}` };

    const consistency = pcurveEdgeConsistency(srf, pcurveFit.curve, edgeFit.curve, opts.consistencySamples);
    if (!Number.isFinite(consistency)) return { ok: false, reason: 'the pcurve and the edge curve could not be compared' };

    if (pcurveFit.kind === 'line' || pcurveFit.kind === 'circle' || pcurveFit.kind === 'ellipse') exactRuns++;
    worstPcurve = Math.max(worstPcurve, pcurveFit.maxDeviation);
    worstEdge = Math.max(worstEdge, edgeFit.maxDeviation);
    worstConsistency = Math.max(worstConsistency, consistency);

    runs.push({
      pcurve: pcurveFit.curve,
      edge: edgeFit.curve,
      // The edge's tolerance is the measured disagreement, never below the
      // bound the curves were fitted to — a tolerance tighter than the fit it
      // describes would be a claim the geometry does not support.
      tolerance: Math.max(consistency, tolerance),
      kind: pcurveFit.kind,
      pcurveDeviation: pcurveFit.maxDeviation,
      edgeDeviation: edgeFit.maxDeviation,
      consistency,
    });
  }
  if (!runs.length) return { ok: false, reason: 'every run of the loop was degenerate' };

  return {
    ok: true,
    runs,
    stats: {
      inputPoints: uv.length,
      corners: cornerIndices.length,
      runs: runs.length,
      exactRuns,
      controlPoints: runs.reduce((s, r) => s + r.pcurve.ctrlPts.length, 0),
      worstPcurveDeviation: worstPcurve,
      worstEdgeDeviation: worstEdge,
      worstConsistency,
    },
  };
}
