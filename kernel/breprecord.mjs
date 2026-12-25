// A sewn solid, reduced to plain data a file writer can use.
//
// The half-edge solid a boolean sews is the only thing that knows which faces
// share which edge, and it is the one thing that cannot be kept: it is cyclic
// (a half-edge points at its twin, its next, and its vertex, and they point
// back), so it cannot be serialized, cloned, or carried through an autosave.
// This flattens it once, into ordinary arrays and numbers, while the topology
// is still available to be read.
//
// The topology cannot be recovered later. Rebuilding it from the kept
// fragments by matching their boundaries in 3-D does not work: each face's
// boundary is split at its own corners, found in its own parameters, and a
// corner in one face's (u,v) is not a corner in its neighbor's, so most runs
// find no partner. The subdivision the two sides of an edge agree on exists
// only in the sew.
//
// What the record is for: ON_Brep has no join. A multi-face solid is one brep
// whose faces share their edges, so an exporter needs an edge list, a face
// list, and — per trim — which edge it runs along and in which direction. That
// is this shape, and nothing in it is specific to .3dm.
import { fitSolidEdgeCurves, fitFaceLoops } from './brepfit.mjs';
import { surfacePoint, surfacePointAndPartials } from './surface.mjs';
import { curvePoint } from './curve.mjs';
import { degreeElevateCurve, extractSubCurve } from './knots.mjs';
import { surfaceCreaseParams, splitSurfaceAtC0Lines } from './split.mjs';
import { makeArc } from './primitives.mjs';

// A gap in a trim loop is sometimes a pole, and a pole is a loop member.
//
// A revolved disc (a cylinder cap) collapses its whole u=0 edge to one point.
// The sew builds face boundaries from 3-D points and welds consecutive
// duplicates — correctly, since a run of identical points is not an edge — so
// the stretch along that pole vanishes from the half-edge structure and the
// face's loop arrives here with a hole in it, missing the run along u=0.
//
// ON represents this as a singular trim: a loop member with (u,v) extent and
// no 3-D length, sitting on one side of the parametric rectangle. So the gap
// is not damage to be refused — it is a boundary the sew could not express,
// and it can be recovered here because the surface still has it.
//
// The test: walk the straight (u,v) path across the gap and ask whether the
// surface collapses to a single point along all of it. Anything else is a
// hole and still refuses.
function poleAcrossGap(srf, fromUV, toUV, tolerance, samples = 8) {
  const p0 = surfacePoint(srf, fromUV[0], fromUV[1]);
  let worst = 0;
  for (let i = 1; i <= samples; i++) {
    const t = i / samples;
    const u = fromUV[0] + (toUV[0] - fromUV[0]) * t;
    const v = fromUV[1] + (toUV[1] - fromUV[1]) * t;
    const p = surfacePoint(srf, u, v);
    worst = Math.max(worst, Math.hypot(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]));
  }
  if (worst > Math.max(tolerance, 1e-9)) return null;
  return { point: [p0[0], p0[1], p0[2]], deviation: worst };
}

// Which side of the parametric rectangle a degenerate stretch runs along, in
// ON_Surface::ISO terms (W=3, S=4, E=5, N=6). ON needs this because it cannot
// infer it, and a wrong answer is a trim that claims to be somewhere it is not.
// Returns null when the stretch is not on a domain edge at all — which would
// mean an interior degeneracy, which this kernel does not produce and this
// function does not describe.
function isoSideFor(srf, fromUV, toUV) {
  const uMin = srf.knotsU[0], uMax = srf.knotsU[srf.knotsU.length - 1];
  const vMin = srf.knotsV[0], vMax = srf.knotsV[srf.knotsV.length - 1];
  const uEps = (uMax - uMin) * 1e-6, vEps = (vMax - vMin) * 1e-6;
  const constU = Math.abs(fromUV[0] - toUV[0]) <= uEps;
  const constV = Math.abs(fromUV[1] - toUV[1]) <= vEps;
  if (constU) {
    if (Math.abs(fromUV[0] - uMin) <= uEps) return 3; // W_iso
    if (Math.abs(fromUV[0] - uMax) <= uEps) return 5; // E_iso
  }
  if (constV) {
    if (Math.abs(fromUV[1] - vMin) <= vEps) return 4; // S_iso
    if (Math.abs(fromUV[1] - vMax) <= vEps) return 6; // N_iso
  }
  return null;
}

// A pcurve's point at u, by de Boor in homogeneous (u, v, w).
function pcurvePoint(crv, u) {
  const { degree: p, knots: U, ctrlPts: P } = crv;
  const n = P.length - 1;
  let k = p;
  while (k < n && U[k + 1] <= u) k++;
  const d = [];
  for (let j = 0; j <= p; j++) { const c = P[k - p + j]; const w = c.length > 3 ? c[3] : 1; d.push([c[0] * w, c[1] * w, w]); }
  for (let r = 1; r <= p; r++) {
    for (let j = p; j >= r; j--) {
      const i = k - p + j;
      const den = U[i + p - r + 1] - U[i];
      const a = den > 0 ? (u - U[i]) / den : 0;
      d[j] = [0, 1, 2].map((c) => (1 - a) * d[j - 1][c] + a * d[j][c]);
    }
  }
  return [d[p][0] / d[p][2], d[p][1] / d[p][2]];
}

// Signed area of a loop in (u, v), from its trims sampled in order. Positive is
// counter-clockwise, which is what ON requires of an outer loop.
function loopSignedAreaUV(loop, samples = 16) {
  const pts = [];
  for (const t of loop.trims) {
    const c = t.curve;
    if (!c || !Array.isArray(c.knots)) continue;
    const a = c.knots[c.degree], b = c.knots[c.knots.length - 1 - c.degree];
    for (let i = 0; i < samples; i++) pts.push(pcurvePoint(c, a + (b - a) * (i / samples)));
  }
  let area = 0;
  for (let i = 0; i < pts.length; i++) { const p = pts[i], q = pts[(i + 1) % pts.length]; area += p[0] * q[1] - q[0] * p[1]; }
  return area / 2;
}

// The same surface with u running the other way, and a face's loops carried
// across: u -> (uMin + uMax) - u. The mirror turns the surface's normal over
// and every loop's winding with it; each trim still runs the same way along
// its edge, so no trim's `reversed` changes. A pole's iso side swaps W/E.
function flipFaceInU(srf, loops) {
  const a = srf.knotsU[0], b = srf.knotsU[srf.knotsU.length - 1];
  const m = srf.knotsU.length - 1;
  const knotsU = [];
  for (let j = 0; j <= m; j++) knotsU.push(a + b - srf.knotsU[m - j]);
  const flipped = { ...srf, knotsU, ctrlNet: srf.ctrlNet.slice().reverse().map((row) => row.map((cp) => cp.slice())) };
  const mirror = (crv) => ({ ...crv, ctrlPts: crv.ctrlPts.map((cp) => { const q = cp.slice(); q[0] = a + b - cp[0]; return q; }) });
  const outLoops = loops.map((loop) => ({
    ...loop,
    trims: loop.trims.map((t) => ({ ...t, curve: mirror(t.curve), ...(t.singular ? { iso: t.iso === 3 ? 5 : t.iso === 5 ? 3 : t.iso } : {}) })),
  }));
  return { srf: flipped, loops: outLoops };
}

function samePoint(a, b, tol) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= tol;
}

// Traverse the same point set from the other end — control point order and the
// knot vector flip together, re-based onto the same domain so span lookups stay
// valid (P&T's own reversal; kernel/curve.mjs states the identity in full).
// Named apart from `reverseCurve` because this returns a new curve and never
// touches the one it was given, which the fitted record depends on.
function reverseCurveInPlace(crv) {
  const { degree, knots, ctrlPts } = crv;
  const m = knots.length - 1;
  const a = knots[0], b = knots[m];
  const newKnots = [];
  for (let j = 0; j <= m; j++) newKnots.push(a + b - knots[m - j]);
  return { degree, knots: newKnots, ctrlPts: ctrlPts.slice().reverse().map((cp) => cp.slice()) };
}

// Each edge a sew welded across more than its tolerance carries the distance,
// as `tolerance` and as `deviation`, the figure the file writers give the edge.
function noteEdgeGaps(edges, { over, at }) {
  for (const e of edges) {
    if (!e) continue;
    const on = (t) => curvePoint(e.curve, t);
    const lo = [0, 1, 2].map((k) => Math.min(...e.curve.ctrlPts.map((q) => q[k]))), hi = [0, 1, 2].map((k) => Math.max(...e.curve.ctrlPts.map((q) => q[k])));
    let worst = 0;
    for (const { p, gap } of at) {
      const near = gap + Math.max(e.deviation || 0, over);
      if (gap <= worst || [0, 1, 2].some((k) => p[k] < lo[k] - near || p[k] > hi[k] + near)) continue;
      if (gapBetween(on(nearestParam(e.curve, on, p, 64)), p) <= near) worst = gap;
    }
    if (worst) { e.tolerance = worst; e.deviation = Math.max(e.deviation || 0, worst); }
  }
}

// opts: { tolerance, vertexTolerance, gaps }
// Returns { ok, surfaces, edges, faces, stats } or { ok: false, reason }.
//
//   surfaces  [srf, ...]                       — plain NURBS surfaces, one per face
//   edges     [{ curve, start, end, closed, deviation }]
//   faces     [{ surfaceIndex, loops: [{ loopType, trims: [{ edgeIndex, reversed, curve }] }] }]
//
// Every curve is `{ degree, knots, ctrlPts }`; every point is `[x, y, z]`.
// There is not one object reference in the result, by construction, so it
// can be stored.
export function solidToBrepRecord(solid, opts = {}) {
  const record = solidRecordAt(solid, opts);
  const widest = (opts.gaps?.at || []).reduce((w, g) => Math.max(w, 1.1 * g.gap), 0);
  if (record.ok || !widest) return record;
  // A trim on an edge sewn across a gap may lie that far off its surface.
  const loose = solidRecordAt(solid, opts, widest);
  return loose.ok ? loose : record;
}

function solidRecordAt(solid, opts, reach) {
  const tolerance = opts.tolerance ?? 1e-3;
  // Every field the merge reads is checked, including `vertices`, which
  // `fitSolidEdgeCurves` reads. A refusal is a return value in this kernel; a
  // throw out of a flattening step reaches the app as an unexplained failure of
  // whatever called it.
  if (!solid || !Array.isArray(solid.edges) || !Array.isArray(solid.shells) || !Array.isArray(solid.vertices)) {
    return { ok: false, reason: 'solidToBrepRecord needs a sewn solid with edges, vertices and shells' };
  }
  // How close two chain ends must be to be the same vertex. Looser than the
  // fit bound: this is an identity question about points the
  // sew already welded, not an accuracy one.
  const vertexTolerance = opts.vertexTolerance ?? Math.max(tolerance, 1e-9) * 10;

  const fitted = fitSolidEdgeCurves(solid, { tolerance });
  if (!fitted || !Array.isArray(fitted.edges)) {
    return { ok: false, reason: `the solid's edges could not be merged: ${fitted && fitted.reason}` };
  }
  const loops = fitFaceLoops(solid, fitted, { tolerance, projectTolerance: Math.max(tolerance, reach ?? 0) });
  if (!loops || !Array.isArray(loops.faces)) {
    return { ok: false, reason: `the face loops could not be built: ${loops && loops.reason}` };
  }

  // An edge without a curve is not an edge a file can carry, and dropping it
  // would leave the trims that run along it pointing at nothing. The index is
  // kept stable by emitting null and refusing any trim that lands on one, so a
  // partial fit degrades to a named refusal rather than to a brep with a hole
  // in its topology.
  // The edge curve must run the way its chain does, and the fit does not
  // guarantee that. A trim's `reversed` flag is computed against the chain's
  // traversal order, so an edge curve running the other way makes every trim
  // on it point at the wrong end — and a B-rep validator reports that as a
  // trim sitting a full edge-length away from its own edge.
  //
  // It happens because `fitSolidEdgeCurves` does not ask for exact endpoints,
  // and a straight chain is recognized by `fitLine`, which canonicalizes its
  // direction (largest component positive) so that near-identical input cannot
  // flicker between opposite directions. A chain traveling the other way
  // therefore comes back as a line running backwards. Curved chains are
  // unaffected; straight edges are.
  const chainLength = (pts) => { let n = 0; for (let i = 1; i < pts.length; i++) n += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]); return n; };
  const edges = fitted.edges.map((e) => {
    if (!e.curve) return null;
    const pts = e.points;
    const first = pts[0], last = pts[pts.length - 1];
    const cps = e.curve.ctrlPts;
    const c0 = cps[0], cN = cps[cps.length - 1];
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    // Only an unambiguously reversed curve is turned — an ambiguous one (a closed
    // chain, whose ends are the same point) is left exactly as it is.
    const backwards = dist(c0, first) > dist(c0, last) && dist(cN, last) > dist(cN, first);
    const curve = backwards ? reverseCurveInPlace(e.curve) : e.curve;
    return {
      curve,
      // Read off the curve that will be written, not off the chain it was
      // fitted from: the vertex a B-rep hangs on the edge has to be where the
      // edge geometry starts.
      start: [curve.ctrlPts[0][0], curve.ctrlPts[0][1], curve.ctrlPts[0][2]],
      end: [curve.ctrlPts[curve.ctrlPts.length - 1][0], curve.ctrlPts[curve.ctrlPts.length - 1][1], curve.ctrlPts[curve.ctrlPts.length - 1][2]],
      // A chain whose ends meet is closed only if it goes somewhere first: a
      // sliver a few microns long (a round meeting a hole's rim leaves them)
      // also has its ends within the vertex tolerance, and called closed it is
      // written as an edge from a vertex to itself, which a B-rep refuses.
      closed: !!e.closed || (samePoint(first, last, vertexTolerance) && chainLength(pts) > 4 * vertexTolerance),
      deviation: e.maxDeviation ?? null,
    };
  });
  const unfittedEdges = edges.filter((e) => !e).length;
  // The reason the first unfittable edge gave. An edge with no curve takes every
  // trim that runs along it out of its face's loop, so the loop then has a hole
  // the width of that edge — and the refusal downstream describes the hole while
  // this describes what made it.
  const firstEdgeFailure = (fitted.edges.find((e) => !e.curve) || {}).reason || null;

  const surfaces = [];
  const faces = [];
  let droppedTrims = 0, trimCount = 0, refusedFaces = 0, singularTrims = 0, flippedFaces = 0;
  let unclosedGaps = 0, worstUnclosed = 0;
  // The per-face reason is the only useful part of a total refusal. Every
  // face failing for the same reason reads as "this does not work"; the
  // reason `fitFaceLoops` gave for the first one names a way forward.
  let firstRefusal = null;
  for (const rec of loops.faces) {
    if (!rec.loops || !rec.loops.length) {
      refusedFaces++;
      if (!firstRefusal) {
        // Name the surface, not just the complaint. "Curve is not on the
        // surface" is true of a projection failure on any surface at all, and
        // a reader cannot tell a pole from a coarse net from a wrong face
        // without knowing what the surface is. Degree and net size are
        // the two numbers that separate those cases, and they are free here.
        const s = rec.srf;
        const shape = s
          ? ` [face surface: degree ${s.degU}x${s.degV}, net ${s.ctrlNet.length}x${s.ctrlNet[0].length}]`
          : '';
        firstRefusal = (rec.reason || (s ? 'the face produced no loop' : 'the face carries no surface')) + shape;
      }
    }
    if (!rec.srf || !rec.loops || !rec.loops.length) continue;
    const surfaceIndex = surfaces.length;
    surfaces.push(rec.srf);
    const outLoops = [];
    for (const loop of rec.loops) {
      const trims = [];
      const sourceUV = [];
      for (const t of loop.trims) {
        if (t.chainIndex == null || !edges[t.chainIndex] || !t.curve) { droppedTrims++; continue; }
        trims.push({ edgeIndex: t.chainIndex, reversed: !!t.reversed, curve: t.curve });
        sourceUV.push(t.uv);   // the (u,v) the pole check needs; not carried into the record itself, which stays minimal
        trimCount++;
      }
      // Close the loop with its poles before anything downstream judges it. A
      // gap that the surface itself collapses across is a singular trim the sew
      // could not carry, not a defect — recovered here while the surface is
      // still in hand, and left alone otherwise so a hole still refuses.
      const closed = [];
      for (let i = 0; i < trims.length; i++) {
        closed.push(trims[i]);
        const mine = sourceUV[i], nextUV = sourceUV[(i + 1) % trims.length];
        if (!mine || !nextUV) continue;
        const endUV = mine[mine.length - 1];
        const startUV = nextUV[0];
        const gap = Math.hypot(endUV[0] - startUV[0], endUV[1] - startUV[1]);
        if (gap <= 1e-9) continue;
        const pole = poleAcrossGap(rec.srf, endUV, startUV, tolerance);
        const iso = pole ? isoSideFor(rec.srf, endUV, startUV) : null;
        if (!pole || iso == null) {
          // A hole: the surface does not collapse across it, so no singular
          // trim can describe it. Counted, and named below.
          unclosedGaps++;
          worstUnclosed = Math.max(worstUnclosed, gap);
          continue;
        }
        closed.push({
          singular: true,
          iso,
          point: pole.point,
          // A straight run along the domain edge, which is what the stretch
          // is: the pcurve has extent even though the 3-D edge is a point.
          curve: { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[endUV[0], endUV[1], 0, 1], [startUV[0], startUV[1], 0, 1]] },
          deviation: pole.deviation,
        });
        singularTrims++;
      }
      if (closed.length) outLoops.push({ loopType: loop.loopType === 'inner' ? 'inner' : 'outer', trims: closed });
    }
    if (!outLoops.length) { surfaces.pop(); continue; }
    // ON reads an outer loop as counter-clockwise in (u, v) and the face as
    // facing along its surface's normal. The sew winds loops by the solid's
    // outside, so a clockwise outer loop is a surface whose normal points in:
    // flipped in u, both come right. Written as it was, Rhino holds such a face
    // valid and can neither mesh it nor measure its area.
    const outer = outLoops.find((l) => l.loopType === 'outer');
    if (outer && loopSignedAreaUV(outer) < 0) {
      const f = flipFaceInU(rec.srf, outLoops);
      surfaces[surfaceIndex] = f.srf;
      faces.push({ surfaceIndex, loops: f.loops });
      flippedFaces++;
      continue;
    }
    faces.push({ surfaceIndex, loops: outLoops });
  }

  if (!faces.length) {
    return {
      ok: false,
      reason: `no face of the solid produced a usable trim loop (${refusedFaces} of ${loops.faces.length} refused`
        + (firstRefusal ? `; the first says: ${firstRefusal}` : '') + ')',
    };
  }

  // A partial join is worse than no join. A brep missing even one face is
  // still valid by OpenNURBS' own check — it is open, and an open brep looks
  // like a solid on screen while failing everything a solid is for: another
  // boolean, a shell, an STL, a volume.
  //
  // So an incomplete record refuses, and the caller falls back to exporting
  // the loose trimmed faces — worse geometry, labeled as such, rather than a
  // solid that is not one.
  //
  // A dropped degenerate trim leaves a hole this code cannot see.
  // `fitFaceLoops` removes a trim whose (u,v) run collapses to a point. When the
  // 3-D run collapses with it that is a pole, and a cylinder cap (a revolved
  // disc) has one at its center. Dropping it is right for the fitter and wrong
  // for a B-rep: ON represents a pole as a singular trim, a member of the
  // loop with no 3-D length, and a loop that omits it does not close
  // ("brep.m_L[10] loop is not valid").
  //
  // Those drops happen inside fitFaceLoops, so they never reach `droppedTrims`
  // below and the record arrives looking complete. Counted from its own stats
  // instead, and refused — writing a loop with a hole is the "valid but
  // wrong" outcome this path exists to avoid.
  //
  // The pole recovery above emits `singular: true` members and
  // `brepRecordToRhino` writes them through `ON_Brep::NewSingularTrim`, which
  // vendor/rhino3dm/brep_authoring.patch binds. What it cannot recover is a
  // trim the fitter already removed. That recovery reads the (u,v) gap between
  // the trims that survived, and two thresholds make it blind here:
  // `fitFaceLoops` drops a run spanning 1e-12 or less, and the recovery
  // ignores a gap of 1e-9 or less. A dropped run is three orders of magnitude
  // inside that floor, so the hole it leaves is indistinguishable from a loop
  // that closes, and there is nothing left to author a singular trim across.
  // The solid refuses here and exports as loose trimmed faces.
  //
  // The two counts are not the same defect. `degenerateTrimsDropped` is a
  // run that collapses in 3-D as well — a pole. `collapsedInUV` has 3-D
  // length and squashes only in parameters, so it is not a pole and no
  // singular trim would describe it.
  const poleDrops = (loops.stats && (loops.stats.degenerateTrimsDropped || 0));
  const uvDrops = (loops.stats && (loops.stats.collapsedInUV || 0));
  const lostTrims = poleDrops + uvDrops;
  if (lostTrims > 0) {
    return {
      ok: false,
      reason: `${lostTrims} trim(s) were removed by the loop fitter for collapsing in (u,v) `
        + `(${poleDrops} collapse in 3-D as well, which is a POLE; ${uvDrops} keep real 3-D length and are not), `
        + 'so a loop is missing a boundary the face has. The pole recovery here works from the gap between the '
        + 'trims that survived, and a collapsed run leaves no measurable gap, so there is nothing left to author '
        + 'a singular trim across. Exported as loose trimmed faces instead of a solid with a hole in it.',
    };
  }

  // A loop that does not close cannot become a brep. Handing a broken loop to
  // OpenNURBS produces "brep.m_L[14] loop is not valid ... end of m_T[72]=
  // (1.1e-16, 1.33333) and start of m_T[70]=(0,0) do not match", which
  // describes a defect upstream and reads like a bug in the writer.
  //
  // Known limitation: `splitAtSeam`'s own internal cut line at v = span/3
  // emits a loop that is missing the stretch that cut line should have
  // contributed (1.33333 above is that cut line's v). It is not a pole and
  // this module cannot repair it, so this refuses by name and the caller
  // exports loose trimmed faces instead of a solid with a hole in its
  // topology.
  // Judged on the loops built here, not on `fitFaceLoops`'s own
  // `loopJoinBreaks`, which is measured before the pole recovery above and
  // would report a loop closed here as broken.
  if (unclosedGaps > 0) {
    return {
      ok: false,
      reason: `${unclosedGaps} trim loop gap(s) could not be closed — the worst is ${worstUnclosed.toPrecision(6)} in (u,v), `
        + (unfittedEdges
          ? `and ${unfittedEdges} edge(s) of ${edges.length} could not be fitted at all, which is what takes their trims out of the loop${firstEdgeFailure ? ` — the first says: ${String(firstEdgeFailure).slice(0, 200)}` : ''}. `
          : `${droppedTrims} trim(s) were dropped for want of an edge. `)
        + 'and the surface does NOT collapse across it, so it is a real hole rather than a pole. '
        + 'A loop with a gap cannot be a Brep face, so this is refused here rather than written and rejected by OpenNURBS.',
    };
  }

  if (refusedFaces > 0 || droppedTrims > 0) {
    return {
      ok: false,
      reason: `the solid would be incomplete — ${faces.length} of ${loops.faces.length} faces usable`
        + (refusedFaces ? `, ${refusedFaces} refused` : '')
        + (droppedTrims ? `, ${droppedTrims} trims dropped` : '')
        + (firstRefusal ? `; the first says: ${firstRefusal}` : '')
        + '. A brep missing a face is valid but OPEN, which is not a solid.',
    };
  }

  if (opts.gaps?.at.length) noteEdgeGaps(edges, opts.gaps);
  return {
    ok: true,
    surfaces,
    edges,
    faces,
    stats: {
      sourceEdges: solid.edges.length,
      edges: edges.length,
      unfittedEdges,
      faces: faces.length,
      refusedFaces,
      trims: trimCount,
      singularTrims,
      flippedFaces,
      droppedTrims,
      worstEdgeDeviation: fitted.stats ? fitted.stats.worstDeviation ?? null : null,
      worstLoopJoin: loops.stats ? loops.stats.worstLoopJoin ?? null : null,
    },
  };
}

// A record is geometry in world coordinates, so a container carrying a rigid
// mesh transform has to bake it before the record can be written — the same
// affine-invariance identity the boolean and .3dm export paths rely on
// (a NURBS point is an affine combination of its own control points, and an
// affine map commutes with an affine combination; the weight is untouched and
// only the euclidean position moves).
//
// The pcurves are not transformed, and must not be: a trim lives in its own
// face's parameters, which a rigid motion of the face does not change. Moving
// them would shift every boundary within its own surface.
export function transformBrepRecord(record, applyToPoint) {
  if (!record || !record.ok) return record;
  const cp = (p) => { const q = applyToPoint([p[0], p[1], p[2]]); return p.length > 3 ? [q[0], q[1], q[2], p[3]] : [q[0], q[1], q[2]]; };
  // A gap an edge was sewn across grows with the solid.
  const o = applyToPoint([0, 0, 0]);
  const stretch = Math.max(...[[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((axis) => gapBetween(applyToPoint(axis), o)));
  return {
    ...record,
    surfaces: record.surfaces.map((s) => ({
      degU: s.degU, degV: s.degV,
      knotsU: [...s.knotsU], knotsV: [...s.knotsV],
      ctrlNet: s.ctrlNet.map((row) => row.map(cp)),
    })),
    edges: record.edges.map((e) => (e ? {
      ...e,
      ...(e.tolerance ? { tolerance: e.tolerance * stretch, deviation: e.deviation * stretch } : {}),
      curve: { degree: e.curve.degree, knots: [...e.curve.knots], ctrlPts: e.curve.ctrlPts.map(cp) },
      start: applyToPoint(e.start),
      end: applyToPoint(e.end),
    } : null)),
    ...(record.vertices ? { vertices: record.vertices.map(applyToPoint) } : {}),
    faces: record.faces.map((f) => ({
      ...(f.lump !== undefined ? { lump: f.lump } : {}),
      ...(f.color !== undefined ? { color: f.color } : {}),
      surfaceIndex: f.surfaceIndex,
      loops: f.loops.map((l) => ({
        loopType: l.loopType,
        // A singular trim keeps its side and its pole, moved with the solid.
        trims: l.trims.map((t) => (t.singular
          ? { singular: true, iso: t.iso, point: applyToPoint(t.point), ...(t.vertex !== undefined ? { vertex: t.vertex } : {}), curve: t.curve, deviation: t.deviation ?? null }
          : { edgeIndex: t.edgeIndex, reversed: t.reversed, curve: t.curve })),
      })),
    })),
  };
}

// A model face the sew took as several pieces, given back as one record face.
//
// The sew builds from simple faces: a face with holes is cut into simple
// pieces by straight (u,v) bridges between its loops, and a face closed on
// itself is cut into two halves at its seam and half way round. Each piece is
// a face of the record, so a file written from it shows every cut as a seam
// across one face of the model. `faceSource[i]` names the model face record
// face i came from (null where nothing is known); the pieces of one model face
// are joined here into one face on their one surface:
//  - an edge whose two trims are both in the group and run over one (u,v) path,
//    in opposite directions, is a cut inside the face and goes;
//  - an edge whose two trims are both in the group at different (u,v) is the
//    surface's seam and stays, used twice by the one face;
//  - the trims left are walked into loops, each trim's end to the next trim's
//    start at the same vertex and the same (u,v); the one counter-clockwise loop
//    is the outer and every clockwise one a hole, and together they enclose the
//    area the pieces did.
// A group that does not come apart that way keeps its pieces and is listed in
// `kept` with the reason. Edges no trim uses any more are dropped and the rest
// renumbered, surfaces likewise.
function trimEndsUV(t) {
  const c = t.curve;
  const a = c.knots[c.degree], b = c.knots[c.knots.length - 1 - c.degree];
  return [pcurvePoint(c, a), pcurvePoint(c, b)];
}

function trimSamplesUV(t, n) {
  const c = t.curve;
  const a = c.knots[c.degree], b = c.knots[c.knots.length - 1 - c.degree];
  const out = [];
  for (let i = 0; i <= n; i++) out.push(pcurvePoint(c, a + (b - a) * (i / n)));
  return out;
}

function distanceToPolyline2D(p, pts) {
  let best = Infinity;
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], b = pts[i + 1];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const l2 = dx * dx + dy * dy;
    const s = l2 > 0 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2)) : 0;
    best = Math.min(best, Math.hypot(p[0] - a[0] - s * dx, p[1] - a[1] - s * dy));
  }
  return best;
}

function sameSurfaceData(a, b) {
  if (a === b) return true;
  if (!a || !b || a.degU !== b.degU || a.degV !== b.degV) return false;
  const sameList = (x, y) => x.length === y.length && x.every((v, i) => v === y[i]);
  if (!sameList(a.knotsU, b.knotsU) || !sameList(a.knotsV, b.knotsV)) return false;
  if (a.ctrlNet.length !== b.ctrlNet.length) return false;
  return a.ctrlNet.every((row, i) => row.length === b.ctrlNet[i].length && row.every((cp, j) => sameList(cp, b.ctrlNet[i][j])));
}

function mergeFaceGroup(record, faceIdx, vertexTolerance) {
  const srf = record.surfaces[record.faces[faceIdx[0]].surfaceIndex];
  for (const fi of faceIdx) {
    if (!sameSurfaceData(record.surfaces[record.faces[fi].surfaceIndex], srf)) return { reason: 'its pieces do not lie on one surface as written' };
  }
  const uSpan = srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0];
  const vSpan = srf.knotsV[srf.knotsV.length - 1] - srf.knotsV[0];
  // One (u,v) path, or one place: fitted pcurves of one boundary agree to far
  // less than this, and a seam's two copies are a whole period apart.
  const pathTol = Math.hypot(uSpan, vSpan) * 1e-3;
  // Trims that share a vertex as written meet to rounding. A trim shorter than
  // `pathTol` puts its two ends both within reach of its neighbor, and only
  // the exact one is the continuation.
  const samePlace = Math.hypot(uSpan, vSpan) * 1e-9;
  const trims = [];
  let pieceArea = 0;
  for (const fi of faceIdx) {
    for (const loop of record.faces[fi].loops) {
      pieceArea += loopSignedAreaUV(loop);
      for (const t of loop.trims) {
        const e = t.singular ? null : record.edges[t.edgeIndex];
        const p3 = e ? (t.reversed ? [e.end, e.start] : [e.start, e.end]) : [t.point, t.point];
        trims.push({ t, uv: trimEndsUV(t), p3 });
      }
    }
  }
  const byEdge = new Map();
  trims.forEach((x, i) => {
    if (x.t.singular) return;
    if (!byEdge.has(x.t.edgeIndex)) byEdge.set(x.t.edgeIndex, []);
    byEdge.get(x.t.edgeIndex).push(i);
  });
  const drop = new Set();
  for (const uses of byEdge.values()) {
    if (uses.length === 1) continue;
    if (uses.length > 2) return { reason: 'an edge is used more than twice inside the face' };
    const [a, b] = uses.map((i) => trims[i]);
    const rb = trimSamplesUV(b.t, 64);
    const together = trimSamplesUV(a.t, 8).every((p) => distanceToPolyline2D(p, rb) <= pathTol);
    if (a.t.reversed === b.t.reversed) return { reason: `a ${together ? 'cut inside the face' : 'seam'} is walked the same way from both sides` };
    if (together) { drop.add(uses[0]); drop.add(uses[1]); }
  }
  const rest = trims.filter((_, i) => !drop.has(i));
  if (!rest.length) return { reason: 'no boundary is left once the cuts go' };
  const d3 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  const d2 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const used = new Array(rest.length).fill(false);
  const loops = [];
  for (let s = 0; s < rest.length; s++) {
    if (used[s]) continue;
    const walk = [s];
    used[s] = true;
    for (let guard = 0; ; guard++) {
      if (guard > rest.length) return { reason: 'a loop does not close' };
      const cur = rest[walk[walk.length - 1]];
      const meets = (x) => d3(cur.p3[1], x.p3[0]) <= vertexTolerance;
      const first = rest[walk[0]];
      const closeD = meets(first) ? d2(cur.uv[1], first.uv[0]) : Infinity;
      let best = -1, bestD = Infinity, nextD = Infinity;
      for (let j = 0; j < rest.length; j++) {
        if (used[j] || !meets(rest[j])) continue;
        const d = d2(cur.uv[1], rest[j].uv[0]);
        if (d < bestD) { nextD = bestD; bestD = d; best = j; } else if (d < nextD) nextD = d;
      }
      // Two ways on (the loop's own start counts as one) are a shared corner,
      // unless one is exact and the other is not.
      const clear = (d, other) => other > pathTol || (d <= samePlace && other > samePlace);
      if (closeD <= pathTol && clear(closeD, bestD)) break;
      if (best < 0 || bestD > pathTol) return { reason: 'a loop does not close' };
      if (!clear(bestD, nextD) || (closeD <= pathTol && !clear(bestD, closeD))) return { reason: 'two boundaries meet at one corner of the face' };
      walk.push(best);
      used[best] = true;
    }
    loops.push({ trims: walk.map((i) => rest[i].t) });
  }
  const areas = loops.map((l) => loopSignedAreaUV(l));
  const outers = areas.filter((a) => a > 0).length;
  if (outers !== 1) return { reason: `the joined boundary has ${outers} counter-clockwise loops where a face has one` };
  const total = areas.reduce((a, b) => a + b, 0);
  if (!(Math.abs(total - pieceArea) <= Math.abs(pieceArea) * 1e-2)) return { reason: 'the joined loops do not enclose the area the pieces did' };
  const order = loops.map((_, i) => i).sort((i, j) => areas[j] - areas[i]);
  return {
    face: {
      surfaceIndex: record.faces[faceIdx[0]].surfaceIndex,
      loops: order.map((i, k) => ({ loopType: k === 0 ? 'outer' : 'inner', trims: loops[i].trims })),
    },
  };
}

// Returns { record, merged, kept: [{ source, pieces, reason }] }; `merged`
// counts the model faces now one record face that were several.
export function mergeRecordFacesBySource(record, faceSource, opts = {}) {
  if (!record || !record.ok || !Array.isArray(faceSource) || faceSource.length !== record.faces.length) {
    return { record, merged: 0, kept: [] };
  }
  const tolerance = opts.tolerance ?? 1e-3;
  const vertexTolerance = opts.vertexTolerance ?? Math.max(tolerance, 1e-9) * 10;
  const groups = new Map();
  faceSource.forEach((s, i) => {
    if (s == null) return;
    if (!groups.has(s)) groups.set(s, []);
    groups.get(s).push(i);
  });
  const replaced = new Map();   // a merged group's first face -> the joined face; its others -> null
  const kept = [];
  let merged = 0;
  for (const [source, idx] of groups) {
    if (idx.length < 2) continue;
    let res;
    try { res = mergeFaceGroup(record, idx, vertexTolerance); } catch (err) { res = { reason: `the join failed: ${(err && err.message) || err}` }; }
    if (!res.face) { kept.push({ source, pieces: idx.length, reason: res.reason }); continue; }
    const { color } = record.faces[idx[0]];
    replaced.set(idx[0], color === undefined ? res.face : { ...res.face, color });
    for (const i of idx.slice(1)) replaced.set(i, null);
    merged++;
  }
  if (!merged) return { record, merged, kept };
  const faces0 = [], sources = [];
  record.faces.forEach((f, i) => {
    const r = replaced.has(i) ? replaced.get(i) : f;
    if (r) { faces0.push(r); sources.push(faceSource[i]); }
  });
  const edgeMap = new Map(), srfMap = new Map();
  const edges = [], surfaces = [];
  for (const f of faces0) {
    if (!srfMap.has(f.surfaceIndex)) { srfMap.set(f.surfaceIndex, surfaces.length); surfaces.push(record.surfaces[f.surfaceIndex]); }
    for (const l of f.loops) {
      for (const t of l.trims) {
        if (t.singular || edgeMap.has(t.edgeIndex)) continue;
        edgeMap.set(t.edgeIndex, edges.length);
        edges.push(record.edges[t.edgeIndex]);
      }
    }
  }
  const faces = faces0.map((f) => ({
    ...(f.color !== undefined ? { color: f.color } : {}),
    surfaceIndex: srfMap.get(f.surfaceIndex),
    loops: f.loops.map((l) => ({ loopType: l.loopType, trims: l.trims.map((t) => (t.singular ? t : { ...t, edgeIndex: edgeMap.get(t.edgeIndex) })) })),
  }));
  return {
    record: { ...record, surfaces, edges, faces, faceSource: sources, stats: { ...(record.stats || {}), faces: faces.length, edges: edges.length, mergedFaces: merged } },
    merged,
    kept,
  };
}

// One edge where the sew left several along one smooth run.
//
// The sew cuts a boundary wherever a bridge or a seam half met it, and the
// face join above takes the cuts away but not the vertices they left: a round
// hole's rim arrives as four arcs on both its sides, and a reader picking it in
// another program gets one arc per click. Two edges are one edge when the point
// between them is theirs alone (no third edge and no pole there), both separate
// the same two faces, they run on through it without a corner, and every loop
// that walks one walks the other straight after it. Such runs are joined:
//  - the 3-D curve is the pieces end to end (exact), replaced by an exact
//    circle when a closed run lies on one within the tolerance, and by a line
//    when an open run lies on one;
//  - each face's trims along the run become one trim whose pcurve is theirs
//    end to end, in the loop's own order;
//  - the run keeps the vertex it starts at; the ones inside it go.
// A run that will not join that way keeps its pieces. Edges are renumbered.
//
// A corner is read off the faces, not off the edge curves. Two surfaces that are
// smooth where they cross meet along a smooth curve, so a run between the same
// two faces turns a corner at a vertex only where one of the faces is creased
// there: an extrusion of a profile with corners is one surface with a crease up
// each corner. The crease is the jump in that face's normal across the vertex,
// read just either side of it along the two trims. The edge curves cannot answer
// this: a fitted edge can hook in the last few hundredths of a millimetre
// before its end, where the sampled boundary it was fitted to cuts inside the
// outline by a tenth of a millimetre, and that turns its end tangent by tens of
// degrees on a rim that is smooth. EDGE_RUN_CREASE_DEG is the jump that is a crease.
const EDGE_RUN_CREASE_DEG = 5;

function curveDomainOf(c) { return [c.knots[c.degree], c.knots[c.knots.length - 1 - c.degree]]; }
function isPolynomialCurve(c) { return c.ctrlPts.every((p) => p.length < 4 || Math.abs(p[3] - 1) <= 1e-12); }

// A curve's length, along a polyline of its samples.
function sampledCurveLength(c, n = 64) {
  const [a, b] = curveDomainOf(c);
  let total = 0, prev = curvePoint(c, a);
  for (let i = 1; i <= n; i++) {
    const q = curvePoint(c, a + (b - a) * (i / n));
    total += Math.hypot(q[0] - prev[0], q[1] - prev[1], q[2] - prev[2]);
    prev = q;
  }
  return total;
}
// The unit normal of a surface at (u, v), from central differences small
// against the domain, kept inside it.
function surfaceNormalAt(srf, u, v) {
  const u0 = srf.knotsU[0], u1 = srf.knotsU[srf.knotsU.length - 1];
  const v0 = srf.knotsV[0], v1 = srf.knotsV[srf.knotsV.length - 1];
  const hu = (u1 - u0) * 1e-6, hv = (v1 - v0) * 1e-6;
  const cu = Math.min(u1 - hu, Math.max(u0 + hu, u)), cv = Math.min(v1 - hv, Math.max(v0 + hv, v));
  const a = surfacePoint(srf, cu + hu, cv), b = surfacePoint(srf, cu - hu, cv);
  const c = surfacePoint(srf, cu, cv + hv), d = surfacePoint(srf, cu, cv - hv);
  const su = [a[0] - b[0], a[1] - b[1], a[2] - b[2]], sv = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
  const n = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
  const l = Math.hypot(n[0], n[1], n[2]);
  return l > 0 ? n.map((x) => x / l) : null;
}

// How far a face's normal turns across the vertex where trim `tin` ends and
// trim `tout` begins, in degrees: read a ten-thousandth of the domain from the
// vertex along each trim. Null when it cannot be read.
function creaseAcross(srf, tin, tout) {
  const span = Math.hypot(srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0], srf.knotsV[srf.knotsV.length - 1] - srf.knotsV[0]);
  const step = span * 1e-4;
  const vIn = trimEndsUV(tin)[1], vOut = trimEndsUV(tout)[0];
  const at = [(vIn[0] + vOut[0]) / 2, (vIn[1] + vOut[1]) / 2];
  const toward = (t, back) => {
    const [a, b] = curveDomainOf(t.curve);
    const q = pcurvePoint(t.curve, back ? b - (b - a) * 0.01 : a + (b - a) * 0.01);
    const d = [q[0] - at[0], q[1] - at[1]];
    const l = Math.hypot(d[0], d[1]);
    return l > 0 ? [at[0] + (d[0] / l) * step, at[1] + (d[1] / l) * step] : null;
  };
  const pa = toward(tin, true), pb = toward(tout, false);
  if (!pa || !pb) return null;
  const na = surfaceNormalAt(srf, pa[0], pa[1]), nb = surfaceNormalAt(srf, pb[0], pb[1]);
  if (!na || !nb) return null;
  const cos = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
  return Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
}

// Curves meeting end to start, as one: piece i over its share spans[i] of the
// parameter (1 each when not given), the lower degrees raised to the highest,
// the joints at full multiplicity. A
// rational piece is taken only at the chain's own degree (raising one is not
// exact in this form), and is reweighted so the joint weights agree.
function joinCurvesEndToEnd(curves, spans = null) {
  const p = Math.max(...curves.map((c) => c.degree));
  let at = 0;
  const H = (cp) => { const w = cp.length > 3 ? cp[3] : 1; return [cp[0] * w, cp[1] * w, cp[2] * w, w]; };
  let knots = null, pts = null;
  for (let i = 0; i < curves.length; i++) {
    let c = curves[i];
    if (c.degree < p) {
      if (!isPolynomialCurve(c)) return null;
      c = degreeElevateCurve({ degree: c.degree, knots: c.knots.slice(), ctrlPts: c.ctrlPts.map((q) => [q[0], q[1], q[2], 1]) }, p);
    }
    const [a, b] = [c.knots[0], c.knots[c.knots.length - 1]];
    if (!(b > a)) return null;
    const w = spans ? spans[i] : 1;
    if (!(w > 0)) return null;
    const k = c.knots.map((x) => at + w * (x - a) / (b - a));
    at += w;
    let h = c.ctrlPts.map(H);
    if (!pts) { knots = k; pts = h; continue; }
    const last = pts[pts.length - 1];
    const s = last[3] / h[0][3];
    h = h.map((q) => q.map((x) => x * s));
    // the joint, where the two pieces agree to the loop's own tolerance, is their mean
    pts[pts.length - 1] = last.map((x, j) => (x + h[0][j]) / 2);
    knots = knots.slice(0, knots.length - 1).concat(k.slice(p + 1));
    pts = pts.concat(h.slice(1));
  }
  return { degree: p, knots, ctrlPts: pts.map((q) => [q[0] / q[3], q[1] / q[3], q[2] / q[3], q[3]]) };
}

// A degree-1 run whose points all sit on its own chord is that chord.
function straightenPolyline(c, tol) {
  if (c.degree !== 1 || c.ctrlPts.length <= 2 || !isPolynomialCurve(c)) return c;
  const a = c.ctrlPts[0], b = c.ctrlPts[c.ctrlPts.length - 1];
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const L = Math.hypot(d[0], d[1], d[2]);
  if (!(L > 0)) return c;
  let last = 0;
  for (const q of c.ctrlPts) {
    const t = ((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1] + (q[2] - a[2]) * d[2]) / (L * L);
    const off = Math.hypot(q[0] - a[0] - t * d[0], q[1] - a[1] - t * d[1], q[2] - a[2] - t * d[2]);
    if (off > tol || t < last - 1e-12) return c;
    last = t;
  }
  const [k0, k1] = [c.knots[0], c.knots[c.knots.length - 1]];
  return { degree: 1, knots: [k0, k0, k1, k1], ctrlPts: [a.slice(), b.slice()] };
}

// A closed run that lies on one circle, as that circle: through the run's own
// start, turning the way the run turns. Null when any sample misses it by more
// than `tol`.
function closedRunAsCircle(curve, tol) {
  const [a, b] = curveDomainOf(curve);
  const N = 96;
  const pts = [];
  for (let i = 0; i < N; i++) pts.push(curvePoint(curve, a + (b - a) * (i / N)));
  const P0 = pts[0];
  const c0 = [0, 0, 0];
  for (const q of pts) for (let k = 0; k < 3; k++) c0[k] += q[k] / N;
  // Newell's normal of the sampled ring
  const n = [0, 0, 0];
  for (let i = 0; i < N; i++) {
    const p = pts[i], q = pts[(i + 1) % N];
    n[0] += (p[1] - q[1]) * (p[2] + q[2]);
    n[1] += (p[2] - q[2]) * (p[0] + q[0]);
    n[2] += (p[0] - q[0]) * (p[1] + q[1]);
  }
  const nl = Math.hypot(n[0], n[1], n[2]);
  if (!(nl > 0)) return null;
  for (let k = 0; k < 3; k++) n[k] /= nl;
  const dotn = (q) => (q[0] - c0[0]) * n[0] + (q[1] - c0[1]) * n[1] + (q[2] - c0[2]) * n[2];
  // the plane through the run's start, so the circle passes through it exactly
  const w0 = dotn(P0);
  const ref = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let ex = [ref[1] * n[2] - ref[2] * n[1], ref[2] * n[0] - ref[0] * n[2], ref[0] * n[1] - ref[1] * n[0]];
  const exl = Math.hypot(ex[0], ex[1], ex[2]);
  ex = ex.map((x) => x / exl);
  const ey = [n[1] * ex[2] - n[2] * ex[1], n[2] * ex[0] - n[0] * ex[2], n[0] * ex[1] - n[1] * ex[0]];
  const uv = pts.map((q) => {
    const d = [q[0] - c0[0], q[1] - c0[1], q[2] - c0[2]];
    return [d[0] * ex[0] + d[1] * ex[1] + d[2] * ex[2], d[0] * ey[0] + d[1] * ey[1] + d[2] * ey[2]];
  });
  // algebraic circle x^2 + y^2 + D x + E y + F = 0, least squares
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r = [0, 0, 0];
  for (const [x, y] of uv) {
    const row = [x, y, 1], z = -(x * x + y * y);
    for (let i = 0; i < 3; i++) { r[i] += row[i] * z; for (let j = 0; j < 3; j++) M[i][j] += row[i] * row[j]; }
  }
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D0 = det(M);
  if (!(Math.abs(D0) > 0)) return null;
  const sol = [0, 1, 2].map((c) => det(M.map((row, i) => row.map((x, j) => (j === c ? r[i] : x)))) / D0);
  const cx = -sol[0] / 2, cy = -sol[1] / 2;
  const center = [0, 1, 2].map((k) => c0[k] + cx * ex[k] + cy * ey[k] + w0 * n[k]);
  const toStart = [P0[0] - center[0], P0[1] - center[1], P0[2] - center[2]];
  const R = Math.hypot(toStart[0], toStart[1], toStart[2]);
  if (!(R > tol)) return null;
  const xAxis = toStart.map((x) => x / R);
  let yAxis = [n[1] * xAxis[2] - n[2] * xAxis[1], n[2] * xAxis[0] - n[0] * xAxis[2], n[0] * xAxis[1] - n[1] * xAxis[0]];
  // the way the run turns: an eighth of the way round from its start
  const q = pts[N / 8];
  if ((q[0] - P0[0]) * yAxis[0] + (q[1] - P0[1]) * yAxis[1] + (q[2] - P0[2]) * yAxis[2] < 0) yAxis = yAxis.map((x) => -x);
  let worst = 0;
  for (const q of pts) {
    const d = [q[0] - center[0], q[1] - center[1], q[2] - center[2]];
    const h = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
    const radial = Math.hypot(d[0] - h * n[0], d[1] - h * n[1], d[2] - h * n[2]) - R;
    worst = Math.max(worst, Math.hypot(radial, h));
  }
  if (!(worst <= tol)) return null;
  const circle = makeArc(center, xAxis, yAxis, R, 0, 2 * Math.PI, 4);
  // start and end exactly on the run's vertex
  circle.ctrlPts[0] = [P0[0], P0[1], P0[2], circle.ctrlPts[0][3]];
  circle.ctrlPts[circle.ctrlPts.length - 1] = [P0[0], P0[1], P0[2], circle.ctrlPts[circle.ctrlPts.length - 1][3]];
  return { curve: circle, deviation: worst };
}

// An edge within the tolerance in length is a vertex. The sew leaves them where
// two faces' samples of one corner miss each other by microns; written out, one
// is an edge from a vertex to itself, it ends the run either side of it, and a
// mesher projecting it onto a face crosses the boundary over itself. Its trims
// leave their loops and the trim after each starts where the one before ends.
// A cluster of them collapses only while it stays within the tolerance across,
// and a loop keeps at least two edges. A record that numbers its own vertices
// keeps every edge. Returns { record, collapsed }.
function collapseShortEdges(record, tol) {
  if (Array.isArray(record.vertices)) return { record, collapsed: 0 };
  const apart = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  const clusters = [];
  const short = new Set();
  record.edges.forEach((e, i) => {
    if (!e || !e.curve || e.closed) return;
    let len = 0;
    const c = e.curve.ctrlPts;   // the control polygon is never shorter than the curve
    for (let k = 1; k < c.length; k++) len += apart(c[k - 1], c[k]);
    if (!(len <= tol)) return;
    const touching = clusters.filter((g) => g.some((p) => apart(p, e.start) <= tol || apart(p, e.end) <= tol));
    const points = [e.start, e.end, ...touching.flat()];
    if (points.some((p) => points.some((q) => apart(p, q) > tol))) return;
    for (const g of touching) clusters.splice(clusters.indexOf(g), 1);
    clusters.push(points);
    short.add(i);
  });
  if (!short.size) return { record, collapsed: 0 };
  for (const f of record.faces) {
    for (const l of f.loops) {
      const left = l.trims.filter((t) => !t.singular && !short.has(t.edgeIndex));
      if (left.length < 2) for (const t of l.trims) if (!t.singular) short.delete(t.edgeIndex);
    }
  }
  const edgeMap = new Map(), edges = [];
  record.edges.forEach((e, i) => { if (!short.has(i)) { edgeMap.set(i, edges.length); edges.push(e); } });
  const faces = record.faces.map((f) => ({
    ...f,
    loops: f.loops.map((l) => {
      const n = l.trims.length;
      const gone = (t) => !t.singular && short.has(t.edgeIndex);
      const trims = [];
      l.trims.forEach((t, i) => {
        if (gone(t)) return;
        const next = { ...t };
        if (!t.singular) next.edgeIndex = edgeMap.get(t.edgeIndex);
        if (gone(l.trims[(i - 1 + n) % n])) {
          let k = (i - 1 + n) % n;
          while (gone(l.trims[k])) k = (k - 1 + n) % n;
          const end = trimEndsUV(l.trims[k])[1], cps = t.curve.ctrlPts.slice();
          cps[0] = [end[0], end[1], ...cps[0].slice(2)];
          next.curve = { ...t.curve, ctrlPts: cps };
        }
        trims.push(next);
      });
      return { ...l, trims };
    }),
  }));
  return { record: { ...record, edges, faces }, collapsed: short.size };
}

// Returns { record, joined, collapsed, runs: [{ pieces, kind }], kept: [{ pieces, reason }] };
// `joined` counts the edges that went into a longer one, `collapsed` the ones
// within the tolerance in length that became a vertex.
export function mergeRecordEdgeRuns(record, opts = {}) {
  if (!record || !record.ok || !Array.isArray(record.edges) || !Array.isArray(record.faces)) {
    return { record, joined: 0, collapsed: 0, runs: [], kept: [] };
  }
  const tol = opts.tolerance ?? 1e-3;
  const short = collapseShortEdges(record, tol), collapsed = short.collapsed;
  record = short.record;
  const creaseDeg = opts.creaseDeg ?? EDGE_RUN_CREASE_DEG;
  const edges = record.edges;
  // vertices as the writer mints them: one per distinct point within the tolerance
  const vpts = [];
  const vid = (p) => {
    for (let i = 0; i < vpts.length; i++) if (samePoint(vpts[i], p, tol)) return i;
    vpts.push(p);
    return vpts.length - 1;
  };
  // A record that numbers its own vertices is taken at its word: two of them may stand nearer than the tolerance.
  const named = Array.isArray(record.vertices);
  const ends = edges.map((e) => {
    if (!e || !e.curve) return null;
    if (named) return { a: e.vertices[0], b: e.vertices[1] };
    const a = vid(e.start);
    return { a, b: e.closed ? a : vid(e.end) };
  });
  const poles = new Set();
  const uses = edges.map(() => []);
  record.faces.forEach((f, fi) => f.loops.forEach((l, li) => l.trims.forEach((t, ti) => {
    if (t.singular) { poles.add(named ? t.vertex : vid(t.point)); return; }
    if (uses[t.edgeIndex]) uses[t.edgeIndex].push({ fi, li, ti });
  })));
  const atVertex = new Map();
  ends.forEach((en, ei) => {
    if (!en) return;
    for (const [v, end] of [[en.a, false], [en.b, true]]) {
      if (!atVertex.has(v)) atVertex.set(v, []);
      atVertex.get(v).push({ ei, end });
    }
  });
  const facesOf = (ei) => uses[ei].map((u) => u.fi).sort((x, y) => x - y).join(',');
  // A vertex the run goes straight through: two ends of two different edges,
  // the same two faces either side, no turn.
  const through = new Map();
  for (const [v, list] of atVertex) {
    if (list.length !== 2 || poles.has(v)) continue;
    const [x, y] = list;
    if (x.ei === y.ei) continue;
    if (uses[x.ei].length !== 2 || uses[y.ei].length !== 2 || facesOf(x.ei) !== facesOf(y.ei)) continue;
    // in each of the two faces, the trim that arrives at the vertex and the one that leaves it
    let worst = 0;
    for (const u of uses[x.ei]) {
      const trims = record.faces[u.fi].loops[u.li].trims;
      const n = trims.length;
      const prev = trims[(u.ti - 1 + n) % n], next = trims[(u.ti + 1) % n];
      const pair = !prev.singular && prev.edgeIndex === y.ei ? [prev, trims[u.ti]]
        : !next.singular && next.edgeIndex === y.ei ? [trims[u.ti], next] : null;
      const c = pair ? creaseAcross(record.surfaces[record.faces[u.fi].surfaceIndex], pair[0], pair[1]) : null;
      if (c == null) { worst = Infinity; break; }
      worst = Math.max(worst, c);
    }
    if (!(worst <= creaseDeg)) continue;
    through.set(v, list);
  }
  if (!through.size) return { record, joined: 0, collapsed, runs: [], kept: [] };
  // Walk the runs. Each is a list of { ei, forward } end to end.
  const taken = new Set();
  const runs = [];
  const nextAcross = (v, fromEi) => {
    const list = through.get(v);
    if (!list) return null;
    const o = list[0].ei === fromEi ? list[1] : list[0];
    return o.ei === fromEi ? null : o;
  };
  const walkFrom = (ei, forward) => {
    const run = [{ ei, forward }];
    taken.add(ei);
    for (;;) {
      const cur = run[run.length - 1];
      const v = cur.forward ? ends[cur.ei].b : ends[cur.ei].a;
      const o = nextAcross(v, cur.ei);
      if (!o || taken.has(o.ei)) break;
      taken.add(o.ei);
      run.push({ ei: o.ei, forward: !o.end });
    }
    return run;
  };
  // runs that start at a vertex the run does not go through
  ends.forEach((en, ei) => {
    if (!en || taken.has(ei)) return;
    const aThrough = through.has(en.a), bThrough = through.has(en.b);
    if (aThrough && bThrough) return;
    if (!aThrough && !bThrough) return;
    runs.push(walkFrom(ei, !aThrough));
  });
  // rings with no such vertex: start at the first edge
  ends.forEach((en, ei) => {
    if (!en || taken.has(ei) || !through.has(en.a) || !through.has(en.b)) return;
    runs.push(walkFrom(ei, true));
  });
  const newEdges = edges.slice();
  const loopsOut = record.faces.map((f) => f.loops.map((l) => l.trims.slice()));
  const replace = [];
  const kept = [];
  const done = [];
  // Each piece takes a share of the joined parameter equal to its length, on
  // the edge and on every pcurve along it alike, so a trim and its edge still
  // agree piece for piece about where along the run a parameter is.
  const pieceLength = new Map();
  for (const run of runs) if (run.length > 1) for (const r of run) pieceLength.set(r.ei, sampledCurveLength(edges[r.ei].curve));
  for (const run of runs) {
    if (run.length < 2) continue;
    const startV = run[0].forward ? ends[run[0].ei].a : ends[run[0].ei].b;
    const last = run[run.length - 1];
    const endV = last.forward ? ends[last.ei].b : ends[last.ei].a;
    const closed = startV === endV;
    // each loop the run passes through: its trims along the run, consecutive
    const runEdges = new Set(run.map((r) => r.ei));
    const loopKeys = new Set();
    for (const r of run) for (const u of uses[r.ei]) loopKeys.add(`${u.fi}:${u.li}`);
    const plans = [];
    let reason = null;
    for (const key of loopKeys) {
      const [fi, li] = key.split(':').map(Number);
      const trims = record.faces[fi].loops[li].trims;
      const n = trims.length;
      const on = trims.map((t) => !t.singular && runEdges.has(t.edgeIndex));
      const count = on.filter(Boolean).length;
      // A seam's run is walked twice by its one loop, once each way: each walk
      // becomes its own trim.
      const firsts = [];
      trims.forEach((t, i) => { if (on[i] && t.edgeIndex === run[0].ei) firsts.push(i); });
      if (count !== run.length * firsts.length) { reason = 'a loop walks part of the run again'; break; }
      for (const firstPos of firsts) {
        // the run's first trim in this walk: chain order walked forward, or backward
        const along = trims[firstPos].reversed !== run[0].forward;
        const order = along ? run : run.slice().reverse();
        const startPos = along ? firstPos : (firstPos - (run.length - 1) + n) % n;
        let ok = true;
        for (let k = 0; k < order.length; k++) {
          const t = trims[(startPos + k) % n];
          if (t.singular || t.edgeIndex !== order[k].ei || (t.reversed !== order[k].forward) !== along) { ok = false; break; }
        }
        if (!ok) { reason = 'the run\'s trims are not consecutive in a loop'; break; }
        const pc = joinCurvesEndToEnd(order.map((r, k) => trims[(startPos + k) % n].curve), order.map((r) => pieceLength.get(r.ei)));
        if (!pc) { reason = 'a pcurve along the run could not be joined'; break; }
        plans.push({ fi, li, startPos, count: order.length, reversed: !along, curve: pc });
      }
      if (reason) break;
    }
    if (!reason && plans.length !== 2) reason = `the run is walked ${plans.length} times where an edge has two`;
    let curve3 = null, kind = 'joined', deviation = 0;
    if (!reason) {
      const pieces = run.map((r) => (r.forward ? edges[r.ei].curve : reverseCurveInPlace(edges[r.ei].curve)));
      curve3 = joinCurvesEndToEnd(pieces, run.map((r) => pieceLength.get(r.ei)));
      if (!curve3) reason = 'the edge curves along the run could not be joined';
      for (const r of run) deviation = Math.max(deviation, edges[r.ei].deviation || 0);
    }
    if (reason) { kept.push({ pieces: run.length, reason }); continue; }
    const straight = straightenPolyline(curve3, tol);
    if (straight !== curve3) { curve3 = straight; kind = 'line'; }
    else if (closed) {
      const circ = closedRunAsCircle(curve3, tol);
      if (circ) { curve3 = circ.curve; kind = 'circle'; deviation = Math.max(deviation, circ.deviation); }
    }
    const cps = curve3.ctrlPts;
    const newIndex = run[0].ei;
    newEdges[newIndex] = {
      curve: curve3,
      start: [cps[0][0], cps[0][1], cps[0][2]],
      end: [cps[cps.length - 1][0], cps[cps.length - 1][1], cps[cps.length - 1][2]],
      closed,
      deviation: deviation || null,
      ...(run.some((x) => edges[x.ei].tolerance) ? { tolerance: Math.max(...run.map((x) => edges[x.ei].tolerance || 0)) } : {}),
      ...(named ? { vertices: [startV, endV] } : {}),
    };
    for (const r of run.slice(1)) newEdges[r.ei] = undefined;
    for (const p of plans) replace.push({ ...p, edgeIndex: newIndex });
    done.push({ pieces: run.length, kind });
  }
  if (!done.length) return { record, joined: 0, collapsed, runs: [], kept };
  // rewrite the loops: each run's trims become one, the loop turned so the run does not wrap past its end
  const byLoop = new Map();
  for (const p of replace) {
    const key = `${p.fi}:${p.li}`;
    if (!byLoop.has(key)) byLoop.set(key, []);
    byLoop.get(key).push(p);
  }
  for (const [key, plans] of byLoop) {
    const [fi, li] = key.split(':').map(Number);
    const trims = loopsOut[fi][li];
    const n = trims.length;
    const replacedAt = new Map(); // position -> new trim, or null to drop
    for (const p of plans) {
      for (let k = 0; k < p.count; k++) replacedAt.set((p.startPos + k) % n, null);
      replacedAt.set(p.startPos, { edgeIndex: p.edgeIndex, reversed: p.reversed, curve: p.curve });
    }
    // begin the walk at a position no run continues into, so each run is written whole
    let begin = 0;
    for (let s = 0; s < n; s++) {
      const prevDropped = replacedAt.has(s) && replacedAt.get(s) === null;
      if (!prevDropped) { begin = s; break; }
    }
    const out = [];
    for (let k = 0; k < n; k++) {
      const pos = (begin + k) % n;
      if (!replacedAt.has(pos)) out.push(trims[pos]);
      else if (replacedAt.get(pos)) out.push(replacedAt.get(pos));
    }
    loopsOut[fi][li] = out;
  }
  // renumber the edges that are left
  const remap = new Map();
  const finalEdges = [];
  newEdges.forEach((e, i) => { if (e !== undefined) { remap.set(i, finalEdges.length); finalEdges.push(e); } });
  const faces = record.faces.map((f, fi) => ({
    ...f,
    loops: f.loops.map((l, li) => ({
      ...l,
      trims: loopsOut[fi][li].map((t) => (t.singular ? t : { ...t, edgeIndex: remap.get(t.edgeIndex) })),
    })),
  }));
  const joined = done.reduce((a, d) => a + d.pieces - 1, 0);
  return {
    record: { ...record, edges: finalEdges, faces, stats: { ...(record.stats || {}), edges: finalEdges.length, joinedEdges: joined } },
    joined,
    runs: done,
    kept,
  };
}

// ---- A record from a boolean's own faces
//
// A boolean cuts every face in its own (u,v) with one number per place, so its
// kept faces already say what a B-rep needs: two faces share an edge where they
// name the same two nodes, a closed face runs along its seam twice, and a step
// between two copies of one node is a pole. Nothing is projected, welded or
// matched here, and a face with holes or a seam is one face as it stands.
//
//   edges   the longest runs of nodes walked by the same two loops, ending where a
//           third edge, a pole or a corner is
//   curves  a line or a circle where the run is one, else a cubic through the
//           nodes; the two pcurves take the same parameter at every node, so a trim
//           and its edge agree along their whole length and not only at its ends

const RUN_TURN = 0.35;          // a run's polyline turning more than this, and far more than beside it, has a corner
const RUN_STATIONS = 400;       // an edge is never fitted through more places than this
const RUN_LEAST = 1e-3;         // nor are places added nearer each other than this

const gap3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// The parameters where a surface's pieces join: an interior knot as full as the degree.
function jointKnots(knots, degree) {
  const lo = knots[0], hi = knots[knots.length - 1], out = [];
  for (const k of knots) if (k > lo && k < hi && !out.includes(k) && knots.filter((x) => x === k).length >= degree) out.push(k);
  return out;
}

// The C2 cubic through `rows` at parameters `t`, end slopes from the nearest four rows; rows are plain vectors.
function cubicThrough(t, rows) {
  const n = t.length - 1, dim = rows[0].length;
  const slope = (at) => {
    const ix = at === 0 ? [0, 1, 2, 3].filter((i) => i <= n) : [n, n - 1, n - 2, n - 3].filter((i) => i >= 0), d = new Array(dim).fill(0);
    for (const i of ix) {
      let c;
      if (i === ix[0]) c = ix.slice(1).reduce((s, j) => s + 1 / (t[i] - t[j]), 0);
      else { c = 1 / (t[i] - t[ix[0]]); for (const j of ix) if (j !== i && j !== ix[0]) c *= (t[ix[0]] - t[j]) / (t[i] - t[j]); }
      for (let k = 0; k < dim; k++) d[k] += c * rows[i][k];
    }
    return d;
  };
  const knots = [t[0], t[0], t[0], ...t, t[n], t[n], t[n]], P = new Array(n + 3), U = knots;
  const d0 = slope(0), d1 = slope(n);
  P[0] = rows[0].slice(); P[n + 2] = rows[n].slice();
  P[1] = rows[0].map((x, k) => x + d0[k] * (t[1] - t[0]) / 3);
  P[n + 1] = rows[n].map((x, k) => x - d1[k] * (t[n] - t[n - 1]) / 3);
  if (n > 1) {
    // the three cubic basis functions alive at knot t[i] (index i + 3)
    const A = [], B = [], C = [], R = [];
    for (let i = 1; i < n; i++) {
      const j = i + 3, a = U[j + 1] - U[j], b = U[j] - U[j - 1], l2 = U[j - 2], r2 = U[j + 2];
      const x = a * a / ((U[j + 1] - l2) * (U[j + 1] - U[j - 1])), z = b * b / ((r2 - U[j - 1]) * (U[j + 1] - U[j - 1]));
      A.push(x); C.push(z); B.push(1 - x - z); R.push(rows[i].slice());
    }
    const m = n - 1;
    for (let k = 0; k < dim; k++) { R[0][k] -= A[0] * P[1][k]; R[m - 1][k] -= C[m - 1] * P[n + 1][k]; }
    for (let i = 1; i < m; i++) { const w = A[i] / B[i - 1]; B[i] -= w * C[i - 1]; for (let k = 0; k < dim; k++) R[i][k] -= w * R[i - 1][k]; }
    for (let i = m - 1; i >= 0; i--) P[i + 2] = R[i].map((x, k) => (x - (i < m - 1 ? C[i] * P[i + 3][k] : 0)) / B[i]);
  }
  // A coordinate the rows hold still, a seam or a border, is held exactly.
  for (let k = 0; k < dim; k++) if (rows.every((r) => r[k] === rows[0][k])) for (const p of P) p[k] = rows[0][k];
  return { degree: 3, knots, P };
}

function splineAt(c, u) {
  const { degree: p, knots: U, P } = c, n = P.length - 1;
  let k = p;
  if (n > 24) { let a = p, b = n; while (a < b) { const m = (a + b + 1) >> 1; if (U[m] <= u) a = m; else b = m - 1; } k = a; } else while (k < n && U[k + 1] <= u) k++;
  const d = [];
  for (let j = 0; j <= p; j++) d.push(P[k - p + j].slice());
  for (let r = 1; r <= p; r++) for (let j = p; j >= r; j--) {
    const i = k - p + j, den = U[i + p - r + 1] - U[i], a = den > 0 ? (u - U[i]) / den : 0;
    for (let q = 0; q < d[j].length; q++) d[j][q] = (1 - a) * d[j - 1][q] + a * d[j][q];
  }
  return d[p];
}

// Pieces of one spline end to end, each joint as full as the degree.
function splicedCubics(parts) {
  const out = { degree: 3, knots: parts[0].knots.slice(), P: parts[0].P.map((p) => p.slice()) };
  for (const s of parts.slice(1)) { out.knots = out.knots.slice(0, -1).concat(s.knots.slice(4)); out.P = out.P.concat(s.P.slice(1)); }
  return out;
}

// The foot on a surface of a point near S(u, v): Gauss-Newton from there, a coordinate in `hold` kept.
function footNear(srf, uv, p, hold) {
  const lo = [srf.knotsU[0], srf.knotsV[0]], hi = [srf.knotsU[srf.knotsU.length - 1], srf.knotsV[srf.knotsV.length - 1]];
  let best = uv.slice(), bd = gap3(surfacePoint(srf, uv[0], uv[1]), p), q = uv.slice();
  for (let k = 0; k < 12; k++) {
    const { point, su, sv } = surfacePointAndPartials(srf, q[0], q[1]);
    const r = [0, 1, 2].map((i) => p[i] - point[i]), d = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const uu = hold[0] ? 0 : d(su, su), vv = hold[1] ? 0 : d(sv, sv), m = hold[0] || hold[1] ? 0 : d(su, sv), ru = hold[0] ? 0 : d(su, r), rv = hold[1] ? 0 : d(sv, r);
    const det = uu * vv - m * m;
    const step = !hold[0] && !hold[1] && det > 1e-14 * uu * vv ? [(ru * vv - rv * m) / det, (rv * uu - ru * m) / det] : [uu > 0 ? ru / uu : 0, vv > 0 ? rv / vv : 0];
    q = [0, 1].map((i) => Math.max(lo[i], Math.min(hi[i], q[i] + step[i])));
    const e = gap3(surfacePoint(srf, q[0], q[1]), p);
    if (e < bd - 1e-15) { bd = e; best = q.slice(); } else break;
  }
  return { uv: best, point: surfacePoint(srf, best[0], best[1]), off: bd };
}

// A place on both surfaces near `p`: the two feet drawn together.
function placeBetween(sides, uvs, p, hold) {
  let at = p, f = null;
  for (let k = 0; k < 24; k++) {
    f = sides.map((s, i) => footNear(s.srf, f ? f[i].uv : uvs[i], at, hold[i]));
    const m = [0, 1, 2].map((i) => (f[0].point[i] + f[1].point[i]) / 2);
    const moved = gap3(m, at);
    at = m;
    if (moved < 1e-9) break;
  }
  f = sides.map((s, i) => footNear(s.srf, f[i].uv, at, hold[i]));
  return { p: at, uv: f.map((x) => x.uv) };
}

// The circle an open or closed run lies on within `tol`, through its ends, as { curve, param(p) }; null when it is on none.
function circleOfRun(P, tol) {
  const n = P.length - 1, closed = gap3(P[0], P[n]) < 1e-12;
  if (n < 4) return null;
  const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], sb = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  // three places a third of the run's length apart
  const far = [0]; for (let i = 1; i <= n; i++) far.push(far[i - 1] + gap3(P[i], P[i - 1]));
  const atLen = (s) => { let i = 1; while (i < n && far[i] < s) i++; return P[i]; };
  const a = P[0], b = atLen(far[n] * (closed ? 1 / 3 : 1 / 2)), c = closed ? atLen(far[n] * 2 / 3) : P[n];
  const ab = sb(b, a), ac = sb(c, a), N = cr(ab, ac), nn = dt(N, N);
  if (!(nn > 1e-20) || !(Math.sqrt(nn) > tol * Math.max(gap3(a, b), gap3(a, c)))) return null;
  const w1 = cr(N, ab), w2 = cr(ac, N), o = [0, 1, 2].map((k) => a[k] + (w1[k] * dt(ac, ac) + w2[k] * dt(ab, ab)) / (2 * nn));
  const R = gap3(o, a), z = N.map((x) => x / Math.sqrt(nn)), x = sb(a, o).map((q) => q / R), y = cr(z, x);
  if (!(R < 1e6)) return null;
  // angles that go on round, so a run past half a turn reads straight
  const angle = []; let last = 0;
  for (const p of P) {
    const d = sb(p, o), h = dt(d, z), r = Math.hypot(dt(d, x), dt(d, y));
    if (Math.hypot(h, r - R) > tol) return null;
    let t = Math.atan2(dt(d, y), dt(d, x));
    while (t < last - Math.PI) t += 2 * Math.PI;
    while (t > last + Math.PI) t -= 2 * Math.PI;
    if (t < last - 1e-9 || t - last > 2) return null;
    angle.push(t); last = t;
  }
  const sweep = closed ? 2 * Math.PI : angle[n];
  if (closed ? Math.abs(angle[n] - sweep) > 1e-6 : !(sweep > 0.02)) return null;
  const curve = makeArc(o, x, y, R, 0, sweep, closed ? 4 : 1), m = (curve.ctrlPts.length - 1) / 2, part = sweep / m;
  curve.ctrlPts[0] = [...P[0], 1]; curve.ctrlPts[curve.ctrlPts.length - 1] = [...P[n], 1];
  // a quadratic arc's own parameter at an angle into it
  const U = curve.knots, param = (t) => { const i = Math.max(0, Math.min(m - 1, Math.floor(t / part))), f = t - i * part, s0 = Math.sin(f / 2), s1 = Math.sin((part - f) / 2), s = s0 / (s0 + s1), k0 = U[1 + 2 * i], k1 = U[3 + 2 * i]; return k0 + (k1 - k0) * s; };
  return { curve, t: angle.map((q, i) => (i === 0 ? U[0] : i === n ? U[U.length - 1] : param(q))), joints: Array.from({ length: m - 1 }, (_, i) => U[3 + 2 * i]) };
}

// One run as an edge curve and a pcurve on each side, all in one parameter.
// `P` are the nodes' places, `sides` the two { srf, uv } beside them.
function fitRun(P0, sides0, tolerance) {
  const n0 = P0.length - 1, dim = [3, 5, 7];
  const joints = sides0.map((s) => [jointKnots(s.srf.knotsU, s.srf.degU), jointKnots(s.srf.knotsV, s.srf.degV)]);
  const span = sides0.map((s) => [s.srf.knotsU[s.srf.knotsU.length - 1] - s.srf.knotsU[0], s.srf.knotsV[s.srf.knotsV.length - 1] - s.srf.knotsV[0]]);
  const atJoint = (uvs) => uvs.some((q, s) => [0, 1].some((ax) => joints[s][ax].some((k) => Math.abs(q[ax] - k) < 1e-9 * span[s][ax])));
  const held = (a, b, s) => [0, 1].map((ax) => a[s][ax] === b[s][ax]);
  const rowOf = (x) => [...x.p, ...x.uv[0], ...x.uv[1]];

  const attempt = (e) => {
    const X = P0.map((p, i) => ({ p, uv: sides0.map((s) => s.uv[i].slice()), hard: i === 0 || i === n0 }));
    for (const x of X) if (!x.hard && atJoint(x.uv)) x.hard = true;
    // The 3-D curve where it has a form of its own, with each node's parameter on it.
    let form = null;
    const a = P0[0], b = P0[n0], L = gap3(a, b), dir = L > 0 ? b.map((v, k) => (v - a[k]) / L) : null;
    if (dir) {
      const t = P0.map((p) => (p[0] - a[0]) * dir[0] + (p[1] - a[1]) * dir[1] + (p[2] - a[2]) * dir[2]);
      t[0] = 0; t[n0] = L;
      if (t.every((x, i) => (!i || x > t[i - 1]) && gap3(P0[i], a.map((v, k) => v + dir[k] * x)) <= e)) form = { curve: { degree: 1, knots: [0, 0, L, L], ctrlPts: [[...a, 1], [...b, 1]] }, t };
    }
    if (!form) form = circleOfRun(P0, Math.min(e, 1e-4));
    if (form) X.forEach((x, i) => { x.t = form.t[i]; });
    else { let s = 0; X.forEach((x, i) => { if (i) s += Math.max(gap3(x.p, X[i - 1].p), 1e-12); x.t = s; }); }
    if (X.some((x, i) => i && !(x.t > X[i - 1].t))) return null;
    const at3 = (c, t) => (form ? curvePoint(form.curve, t) : splineAt(c, t).slice(0, 3));
    X.forEach((x) => { x.on = x.hard; });
    let fit = null, worst = Infinity;
    for (let round = 0; round < 60; round++) {
      const on = X.filter((x) => x.on), parts = [];
      for (let i = 0, from = 0; i < on.length; i++) if (i && on[i].hard) { const g = on.slice(from, i + 1); parts.push(cubicThrough(g.map((x) => x.t), g.map(rowOf))); from = i; }
      fit = splicedCubics(parts);
      // Off at a node passed over, or half way between two used: use another.
      worst = 0; let grew = false;
      let i = 0;
      while (i < X.length - 1) {
        let j = i + 1; while (!X[j].on) j++;
        let bad = e, pick = -1;
        for (let k = i + 1; k < j; k++) {
          const q = splineAt(fit, X[k].t), c = at3(fit, X[k].t);
          const off = Math.max(gap3(c, X[k].p), ...sides0.map((s, m) => gap3(surfacePoint(s.srf, q[dim[m]], q[dim[m] + 1]), c)));
          worst = Math.max(worst, off);
          if (off > bad) { bad = off; pick = k; }
        }
        if (pick >= 0) { X[pick].on = true; grew = true; i = j; continue; }
        for (const f of j - i > 1 ? [0.5] : [0.5, 0.21]) {
          const t = X[i].t + (X[j].t - X[i].t) * f, q = splineAt(fit, t), c = at3(fit, t);
          const uvs = sides0.map((s, m) => [q[dim[m]], q[dim[m] + 1]]), hold = sides0.map((_, m) => held(X[i].uv, X[j].uv, m));
          const off = Math.max(...sides0.map((s, m) => gap3(surfacePoint(s.srf, uvs[m][0], uvs[m][1]), c)));
          worst = Math.max(worst, off);
          if (!(off > e) || X[j].t - X[i].t === 0 || gap3(X[i].p, X[j].p) < RUN_LEAST * 2 || X.length > RUN_STATIONS) continue;
          if (j - i > 1) { X[i + ((j - i) >> 1)].on = true; grew = true; break; }
          // Nothing between the two to use: a new place where the surfaces cross.
          const x = form ? { p: c, uv: sides0.map((s, m) => footNear(s.srf, uvs[m], c, hold[m]).uv) } : placeBetween(sides0, uvs, c, hold);
          if (form && sides0.some((s, m) => gap3(surfacePoint(s.srf, ...x.uv[m]), c) > Math.max(e, 1e-4) * 2) && form.curve.degree === 2) { return null; }
          if (gap3(x.p, X[i].p) < RUN_LEAST / 2 || gap3(x.p, X[j].p) < RUN_LEAST / 2) break;
          X.splice(j, 0, { ...x, t, on: true, hard: false }); j++; grew = true;
          break;
        }
        i = j;
      }
      if (!grew) break;
    }
    const pick = (from, len, w) => fit.P.map((p) => (len === 3 ? [p[0], p[1], p[2], 1] : [p[from], p[from + 1], 0, w]));
    const straight = (m) => {
      const c = { degree: 1, knots: [X[0].t, X[0].t, X[X.length - 1].t, X[X.length - 1].t], ctrlPts: [[...X[0].uv[m], 0, 1], [...X[X.length - 1].uv[m], 0, 1]] }, s = sides0[m].srf, T0 = X[0].t, T1 = X[X.length - 1].t;
      for (let i = 0; i + 1 < X.length; i++) for (const f of [0.5, 1]) {
        const t = X[i].t + (X[i + 1].t - X[i].t) * f, h = (t - T0) / (T1 - T0), q = [0, 1].map((k) => X[0].uv[m][k] + (X[X.length - 1].uv[m][k] - X[0].uv[m][k]) * h);
        if (gap3(surfacePoint(s, q[0], q[1]), at3(fit, t)) > Math.max(e * 0.1, worst)) return null;
      }
      return c;
    };
    return { curve: form ? form.curve : { degree: 3, knots: fit.knots, ctrlPts: pick(0, 3) }, pcurves: [0, 1].map((m) => straight(m) || { degree: 3, knots: fit.knots, ctrlPts: pick(dim[m], 2, 1) }), deviation: worst };
  };
  let best = null;
  for (const e of [0.1, 0.3, 1]) {
    const r = attempt(tolerance * e);
    if (r && (!best || r.deviation < best.deviation)) best = r;
    if (best && best.deviation <= tolerance * e) break;
  }
  return best;
}

/**
 * The record of a boolean's answer, read off its kept faces: `fragments` with
 * `outer`/`holes` in (u,v), `outerIds`/`holeIds` beside them and `sense`, and
 * `points`, the place of each node. Faces come out in the order given.
 * `opts.lumps` lists the faces of each separate body; each face then carries its
 * body's number as `lump`.
 */
export function fragmentsToBrepRecord(fragments, points, opts = {}) {
  const tolerance = opts.tolerance ?? 1e-3, refuse = (reason) => ({ ok: false, reason });
  if (!Array.isArray(fragments) || !fragments.length || !Array.isArray(points)) return refuse('no faces to read');
  if (fragments.some((f) => !f.outerIds || f.outerIds.length !== f.outer.length)) return refuse('the faces carry no shared corners');
  // Each loop wound by the solid's outside, as steps: along an edge, or across a pole.
  const loops = [];
  for (const [fi, f] of fragments.entries()) for (const [li, l] of [f.outer, ...(f.holes || [])].entries()) {
    const ids = li ? f.holeIds[li - 1] : f.outerIds;
    let at = l.map((uv, i) => ({ uv, id: ids[i] }));
    if (f.sense < 0) at.reverse();
    const small = [f.srf.knotsU[f.srf.knotsU.length - 1] - f.srf.knotsU[0], f.srf.knotsV[f.srf.knotsV.length - 1] - f.srf.knotsV[0]].map((x) => x * 1e-6);
    const same = (a, b) => Math.abs(a[0] - b[0]) <= small[0] && Math.abs(a[1] - b[1]) <= small[1];
    const pole = (a, b) => !same(a.uv, b.uv) && isoSideFor(f.srf, a.uv, b.uv) != null && !!poleAcrossGap(f.srf, a.uv, b.uv, tolerance);
    // Begin where the place changes, so no pole is split over the list's end.
    const start = at.findIndex((x, i) => x.id !== at[(i + at.length - 1) % at.length].id);
    if (start < 0) return refuse(`face ${fi}: a loop stays at one place`);
    at = at.slice(start).concat(at.slice(0, start));
    const stops = [];
    for (let i = 0; i < at.length;) {
      let j = i; while (j + 1 < at.length && at[j + 1].id === at[i].id) j++;
      const across = j > i && pole(at[i], at[j]);
      stops.push({ id: at[i].id, in: at[i].uv, out: across ? at[j].uv : at[i].uv, pole: across });
      i = j + 1;
    }
    // Out and straight back along one edge bounds nothing.
    for (let again = true; again && stops.length > 2;) {
      again = false;
      for (let i = 0; i < stops.length; i++) {
        const n = stops.length, x = stops[i], y = stops[(i + 1) % n], z = stops[(i + 2) % n];
        if (x.id !== z.id || x.pole || y.pole || z.pole || !same(x.out, z.in)) continue;
        const gone = [(i + 1) % n, (i + 2) % n].sort((p, q) => q - p); gone.forEach((k) => stops.splice(k, 1)); again = true; break;
      }
    }
    if (stops.length < 2) { if (li) continue; return refuse(`face ${fi}: its outline has no width`); }
    loops.push({ fi, li, stops });
  }
  const uses = new Map(), key = (x, y) => (x < y ? `${x}|${y}` : `${y}|${x}`);
  loops.forEach((l, k) => { l.steps = l.stops.map((s, i) => { const t = l.stops[(i + 1) % l.stops.length], u = { l: k, i, x: s.id, y: t.id, a: s.out, b: t.in, srf: fragments[l.fi].srf }; const at = key(u.x, u.y); if (uses.has(at)) uses.get(at).push(u); else uses.set(at, [u]); return u; }); });
  for (const u of uses.values()) {
    if (u.length !== 2 || u[0].x !== u[1].y) return refuse(`an edge has ${u.length} face${u.length === 1 ? '' : 's'}${u.length === 2 ? ' that run along it one way' : ''}`);
    u[0].twin = u[1]; u[1].twin = u[0];
  }
  // Where an edge ends: anything but two steps of the same two loops, running on smoothly.
  const steps = new Map(), corner = new Set();
  for (const [k, u] of uses) for (const id of [u[0].x, u[0].y]) { if (!steps.has(id)) steps.set(id, new Set()); steps.get(id).add(k); }
  for (const [id, s] of steps) if (s.size !== 2) corner.add(id);
  for (const l of loops) for (const s of l.stops) if (s.pole) corner.add(s.id);
  const prior = (u) => loops[u.l].steps[(u.i + loops[u.l].steps.length - 1) % loops[u.l].steps.length], following = (u) => loops[u.l].steps[(u.i + 1) % loops[u.l].steps.length];
  const turn = (a, b, c) => { const p = points[a], q = points[b], r = points[c], x = [0, 1, 2].map((k) => q[k] - p[k]), y = [0, 1, 2].map((k) => r[k] - q[k]), l = Math.hypot(...x) * Math.hypot(...y); return l > 0 ? Math.acos(Math.max(-1, Math.min(1, (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / l))) : 0; };
  const creased = (u, v) => {
    const s = u.srf, w = Math.hypot(s.knotsU[s.knotsU.length - 1] - s.knotsU[0], s.knotsV[s.knotsV.length - 1] - s.knotsV[0]) * 1e-4, to = (p, q) => { const d = [q[0] - p[0], q[1] - p[1]], l = Math.hypot(d[0], d[1]), h = l > 0 ? Math.min(w, l) / l : 0; return [p[0] + d[0] * h, p[1] + d[1] * h]; };
    const p = to(u.b, u.a), q = to(v.a, v.b), m = surfaceNormalAt(s, p[0], p[1]), n = surfaceNormalAt(s, q[0], q[1]);
    return !!m && !!n && Math.acos(Math.max(-1, Math.min(1, m[0] * n[0] + m[1] * n[1] + m[2] * n[2]))) * 180 / Math.PI > EDGE_RUN_CREASE_DEG;
  };
  for (const l of loops) for (const u of l.steps) {
    const v = following(u), id = u.y;
    if (corner.has(id)) continue;
    if (v.twin.l !== u.twin.l || following(v.twin) !== u.twin) { corner.add(id); continue; }
    const t = turn(u.x, id, v.y);
    if (t < 0.05) continue;
    if (creased(u, v) || (t > RUN_TURN && t > 3 * Math.max(turn(prior(u).x, u.x, id), turn(id, v.y, following(v).y)))) corner.add(id);
  }
  // The runs, each fitted once and walked by its two loops.
  const edges = [], vertex = new Map(), places = [], vid = (id) => { if (!vertex.has(id)) { vertex.set(id, places.length); places.push(points[id].slice(0, 3)); } return vertex.get(id); };
  let worst = 0;
  for (const l of loops) for (const first of [...l.steps.filter((u) => corner.has(u.x)), ...l.steps]) {
    if (first.edge !== undefined) continue;
    const run = [first];
    for (let u = first; !corner.has(u.y);) { u = following(u); if (u === first) break; run.push(u); }
    const P = [points[first.x], ...run.map((u) => points[u.y])].map((p) => p.slice(0, 3));
    const sides = [{ srf: first.srf, uv: [first.a, ...run.map((u) => u.b)] }, { srf: first.twin.srf, uv: [first.twin.b, ...run.map((u) => u.twin.a)] }];
    const fit = fitRun(P, sides, tolerance);
    if (!fit) return refuse(`face ${l.fi}: an edge of ${P.length} places took no curve`);
    const index = edges.length, closed = first.x === run[run.length - 1].y;
    edges.push({ curve: fit.curve, start: P[0], end: P[P.length - 1], closed, deviation: fit.deviation, vertices: [vid(first.x), vid(run[run.length - 1].y)] });
    worst = Math.max(worst, fit.deviation);
    for (const u of run) { u.edge = u.twin.edge = index; }
    first.trim = { edgeIndex: index, reversed: false, curve: fit.pcurves[0] };
    run[run.length - 1].twin.trim = { edgeIndex: index, reversed: true, curve: reverseCurveInPlace(fit.pcurves[1]) };
  }
  const surfaces = [], faces = [], lumpOf = [];
  if (opts.lumps && opts.lumps.length > 1) opts.lumps.forEach((l, k) => l.forEach((i) => { lumpOf[i] = k; }));
  for (const [fi, f] of fragments.entries()) {
    const out = [];
    for (const l of loops) {
      if (l.fi !== fi) continue;
      const trims = [];
      for (const [i, s] of l.stops.entries()) {
        if (s.pole) trims.push({ singular: true, iso: isoSideFor(f.srf, s.in, s.out), point: points[s.id].slice(0, 3), vertex: vid(s.id), curve: { degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...s.in, 0, 1], [...s.out, 0, 1]] }, deviation: 0 });
        if (l.steps[i].trim) trims.push(l.steps[i].trim);
      }
      out.push({ loopType: l.li ? 'inner' : 'outer', trims });
    }
    const turned = f.sense < 0 ? flipFaceInU(f.srf, out) : { srf: f.srf, loops: out };
    surfaces.push(turned.srf);
    faces.push({ surfaceIndex: fi, loops: turned.loops, ...(lumpOf.length ? { lump: lumpOf[fi] ?? 0 } : {}) });
  }
  return {
    ok: true, surfaces, edges, faces, vertices: places,
    stats: { edges: edges.length, unfittedEdges: 0, faces: faces.length, refusedFaces: 0, droppedTrims: 0, worstEdgeDeviation: worst },
  };
}

/**
 * A record of several separate bodies as one record each, in order; a record of one
 * body comes back as it is. Other programs hold one connected body to a solid.
 */
export function splitRecordLumps(record) {
  const lumps = record && record.ok ? [...new Set(record.faces.map((f) => f.lump ?? 0))].sort((a, b) => a - b) : [];
  if (lumps.length < 2) return [record];
  return lumps.map((k) => {
    const surfaces = [], edges = [], vertices = [], e = new Map(), v = new Map();
    const vid = (i) => { if (!v.has(i)) { v.set(i, vertices.length); vertices.push(record.vertices[i]); } return v.get(i); };
    const eid = (i) => { if (!e.has(i)) { e.set(i, edges.length); const x = record.edges[i]; edges.push(record.vertices ? { ...x, vertices: x.vertices.map(vid) } : x); } return e.get(i); };
    const faces = record.faces.filter((f) => (f.lump ?? 0) === k).map((f) => {
      surfaces.push(record.surfaces[f.surfaceIndex]);
      return { ...(f.color !== undefined ? { color: f.color } : {}), surfaceIndex: surfaces.length - 1, loops: f.loops.map((l) => ({ ...l, trims: l.trims.map((t) => (t.singular ? (record.vertices ? { ...t, vertex: vid(t.vertex) } : t) : { ...t, edgeIndex: eid(t.edgeIndex) })) })) };
    });
    return { ok: true, surfaces, edges, faces, ...(record.vertices ? { vertices } : {}), stats: { ...(record.stats || {}), faces: faces.length, edges: edges.length } };
  });
}

// A face creased along a knot line, given as the faces either side of it.
//
// An extrusion of a profile with corners is one surface with a crease up each
// corner, and the corners are no edges: a program reading the file cannot pick
// them. Each creased face of a record is cut along its creases into faces on
// exact sub-surfaces (knot insertion only, so every (u, v) keeps its meaning):
// the boundary edges crossing a crease are cut there, for both faces that use
// them, and the crease inside the face becomes an edge the two new faces share.
// The pieces of a face carry its `faceSource` and `lump`. A face that cannot
// be cut this way is left whole.
//
// Returns { record, split }; `split` counts the faces added.
export function splitRecordCreases(record, opts = {}) {
  if (!record || !record.ok || !Array.isArray(record.faces) || !Array.isArray(record.edges)) return { record, split: 0 };
  const tol = opts.tolerance ?? 1e-3;
  const angle = { angleTolRad: (opts.creaseDeg ?? EDGE_RUN_CREASE_DEG) * Math.PI / 180 };
  let out = record, split = 0;
  const left = new Set();
  for (let guard = 0; guard < 2000; guard++) {
    let cut = null;
    for (let fi = 0; fi < out.faces.length && !cut; fi++) {
      const srf = out.surfaces[out.faces[fi].surfaceIndex];
      if (left.has(srf)) continue;
      for (const [dir, axis] of [['u', 0], ['v', 1]]) {
        const ks = surfaceCreaseParams(srf, dir, angle);
        if (ks.length) { cut = { fi, srf, dir, axis, k: ks[0] }; break; }
      }
    }
    if (!cut) break;
    const next = cutFaceAtCrease(out, cut, tol);
    if (!next) { left.add(cut.srf); continue; }
    split += next.faces.length - out.faces.length;
    out = next;
  }
  return { record: out, split };
}

const gapBetween = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

// The parameter of a curve whose image under `at` lies nearest P.
function nearestParam(curve, at, P, n = 400) {
  const [a, b] = curveDomainOf(curve);
  let best = a, bd = Infinity;
  const knots = curve.knots.filter((x) => x >= a && x <= b);
  const stations = [...knots];
  for (let i = 0; i <= n; i++) stations.push(a + (b - a) * (i / n));
  for (const x of stations) { const d = gapBetween(at(x), P); if (d < bd) { bd = d; best = x; } }
  let lo = Math.max(a, best - (b - a) / n), hi = Math.min(b, best + (b - a) / n);
  for (let i = 0; i < 60; i++) {
    const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
    if (gapBetween(at(m1), P) < gapBetween(at(m2), P)) hi = m2; else lo = m1;
  }
  const x = (lo + hi) / 2;
  return gapBetween(at(x), P) < bd ? x : best;
}

// A curve cut at the parameters `ts` (rising, inside its domain).
function curvePieces(curve, ts) {
  const [a, b] = curveDomainOf(curve);
  const stops = [a, ...ts, b];
  return stops.slice(1).map((x, i) => extractSubCurve(curve, stops[i], x));
}

// Where a pcurve crosses the line (u or v) = k: its parameters, rising.
function crossingParams(pc, axis, k, eps) {
  const [a, b] = curveDomainOf(pc);
  const stations = pc.knots.filter((x) => x >= a && x <= b);
  for (let i = 0; i <= 256; i++) stations.push(a + (b - a) * (i / 256));
  stations.sort((x, y) => x - y);
  const off = (x) => curvePoint(pc, x)[axis] - k;
  const out = [];
  let side = 0, last = a;
  for (const x of stations) {
    const d = off(x), s = d > eps ? 1 : d < -eps ? -1 : 0;
    if (!s) continue;
    if (side && s !== side) {
      let lo = last, hi = x;
      for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (off(m) * side > 0) lo = m; else hi = m; }
      out.push((lo + hi) / 2);
    }
    side = s; last = x;
  }
  return out;
}

function cutFaceAtCrease(record, { fi, srf, dir, axis, k }, tol) {
  const other = 1 - axis;
  const knots = axis === 0 ? srf.knotsU : srf.knotsV, cross = axis === 0 ? srf.knotsV : srf.knotsU;
  const eps = (knots[knots.length - 1] - knots[0]) * 1e-9;
  const face = record.faces[fi];
  const image = (uv) => surfacePoint(srf, uv[0], uv[1]);

  // where each boundary edge of the face crosses the crease, on the edge
  const cuts = new Map();
  for (const l of face.loops) for (const t of l.trims) {
    for (const x of crossingParams(t.curve, axis, k, eps)) {
      if (t.singular) return null;
      const P = image(curvePoint(t.curve, x));
      const e = record.edges[t.edgeIndex];
      if (gapBetween(P, e.start) <= tol || gapBetween(P, e.end) <= tol) continue;
      const s = nearestParam(e.curve, (y) => curvePoint(e.curve, y), P);
      if (!cuts.has(t.edgeIndex)) cuts.set(t.edgeIndex, []);
      const list = cuts.get(t.edgeIndex);
      if (!list.some((c) => gapBetween(c.point, P) <= tol)) list.push({ t: s, point: P });
    }
  }

  // cut those edges, in every face that uses them
  const edges = record.edges.slice();
  const vertices = Array.isArray(record.vertices) ? record.vertices.slice() : null;
  const parts = new Map();
  for (const [ei, list] of cuts) {
    list.sort((p, q) => p.t - q.t);
    const e = record.edges[ei];
    const curves = curvePieces(e.curve, list.map((c) => c.t));
    const pts = [e.start, ...list.map((c) => c.point), e.end];
    const ids = vertices ? [e.vertices[0], ...list.map((c) => vertices.push(c.point.slice()) - 1), e.vertices[1]] : null;
    const at = curves.map((curve, i) => {
      const piece = { ...e, curve, start: pts[i].slice(), end: pts[i + 1].slice(), closed: false, ...(ids ? { vertices: [ids[i], ids[i + 1]] } : {}) };
      if (i === 0) { edges[ei] = piece; return ei; }
      return edges.push(piece) - 1;
    });
    parts.set(ei, { at, cuts: list });
  }
  const recut = (f) => ({
    ...f,
    loops: f.loops.map((l) => ({
      ...l,
      trims: l.trims.flatMap((t) => {
        const p = t.singular ? null : parts.get(t.edgeIndex);
        if (!p) return [t];
        const s = record.surfaces[f.surfaceIndex];
        const xs = p.cuts.map((c) => nearestParam(t.curve, (y) => { const uv = curvePoint(t.curve, y); return surfacePoint(s, uv[0], uv[1]); }, c.point));
        if (t.reversed) xs.reverse();
        const pcs = curvePieces(t.curve, xs);
        // on the face being cut, a cut lies on the crease line exactly
        if (s === srf) pcs.forEach((pc, i) => {
          for (const [end, has] of [[0, i > 0], [pc.ctrlPts.length - 1, i < pcs.length - 1]]) {
            if (has && Math.abs(pc.ctrlPts[end][axis] - k) <= (knots[knots.length - 1] - knots[0]) * 1e-3) {
              const q = pc.ctrlPts[end].slice(); q[axis] = k; pc.ctrlPts[end] = q;
            }
          }
        });
        return pcs.map((curve, i) => ({ edgeIndex: p.at[t.reversed ? p.at.length - 1 - i : i], reversed: t.reversed, curve }));
      }),
    })),
  });
  const faces = record.faces.map((f) => (f.loops.some((l) => l.trims.some((t) => !t.singular && parts.has(t.edgeIndex))) ? recut(f) : f));

  // the face's trims, each to its side of the crease
  const lower = [], upper = [], onLine = [];
  for (const l of faces[fi].loops) for (const t of l.trims) {
    const samples = trimSamplesUV(t, 8);
    const far = samples.reduce((m, p) => (Math.abs(p[axis] - k) > Math.abs(m) ? p[axis] - k : m), 0);
    if (Math.abs(far) > eps * 1e3) { (far < 0 ? lower : upper).push(t); continue; }
    // along the line itself: the face is to the left of its walk
    const [from, to] = trimEndsUV(t);
    const up = to[other] > from[other];
    onLine.push([Math.min(from[other], to[other]), Math.max(from[other], to[other])]);
    ((axis === 0 ? up : !up) ? lower : upper).push(t);
  }
  if (!lower.length || !upper.length) return null;

  // the crease inside the face: between neighboring boundary points on the
  // line, where the line runs through the face and no edge already follows it
  const span = cross[cross.length - 1] - cross[0];
  const on = [];
  for (const t of [...lower, ...upper]) {
    for (const uv of trimEndsUV(t)) {
      if (Math.abs(uv[axis] - k) <= eps * 1e3 && !on.some((w) => Math.abs(w - uv[other]) <= span * 1e-7)) on.push(uv[other]);
    }
  }
  on.sort((p, q) => p - q);
  const rings = faces[fi].loops.map((l) => l.trims.flatMap((t) => trimSamplesUV(t, 64)));
  const inside = (uv) => {
    let n = 0;
    for (const ring of rings) for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const p = ring[i], q = ring[j];
      if ((p[other] > uv[other]) !== (q[other] > uv[other]) && uv[axis] < p[axis] + (uv[other] - p[other]) / (q[other] - p[other]) * (q[axis] - p[axis])) n++;
    }
    return n % 2 === 1;
  };
  const half = splitSurfaceAtC0Lines(srf, dir, { angleTolRad: 0, allCandidates: true });
  const lowSrf = joinedRange(half, axis, (lo, hi) => hi <= k + eps), highSrf = joinedRange(half, axis, (lo) => lo >= k - eps);
  if (!lowSrf || !highSrf) return null;
  // the crease curve: the lower surface's last row of control points
  const row = axis === 0 ? lowSrf.ctrlNet[lowSrf.ctrlNet.length - 1] : lowSrf.ctrlNet.map((r) => r[r.length - 1]);
  const line = { degree: axis === 0 ? lowSrf.degV : lowSrf.degU, knots: cross.slice(), ctrlPts: row.map((q) => q.slice()) };
  const uvAt = (w) => (axis === 0 ? [k, w] : [w, k]);
  const pcurve = (a, b) => ({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...uvAt(a), 0, 1], [...uvAt(b), 0, 1]] });
  for (let i = 0; i + 1 < on.length; i++) {
    const a = on[i], b = on[i + 1], m = (a + b) / 2;
    if (onLine.some(([p, q]) => m > p && m < q) || !inside(uvAt(m))) continue;
    const lo = Math.max(cross[0], a), hi = Math.min(cross[cross.length - 1], b);
    const curve = lo <= cross[0] && hi >= cross[cross.length - 1] ? line : extractSubCurve(line, lo, hi);
    const start = image(uvAt(a)), end = image(uvAt(b));
    let ends = null;
    if (vertices) {
      const idOf = (P) => { let j = vertices.findIndex((v) => gapBetween(v, P) <= tol); if (j < 0) j = vertices.push(P.slice()) - 1; return j; };
      ends = [idOf(start), idOf(end)];
    }
    // a crease that shrinks to a point is a pole, not an edge
    if (curve.ctrlPts.every((q) => gapBetween(q, start) <= tol)) return null;
    const ei = edges.push({ curve, start, end, closed: false, deviation: null, ...(ends ? { vertices: ends } : {}) }) - 1;
    // the lower side walks a u-line upward and a v-line backward
    const lowUp = axis === 0;
    lower.push({ edgeIndex: ei, reversed: !lowUp, curve: lowUp ? pcurve(a, b) : pcurve(b, a) });
    upper.push({ edgeIndex: ei, reversed: lowUp, curve: lowUp ? pcurve(b, a) : pcurve(a, b) });
  }

  const surfaces = record.surfaces.slice();
  const made = [], sources = [];
  for (const [trims, s] of [[lower, lowSrf], [upper, highSrf]]) {
    const loops = walkLoops(trims, span + (knots[knots.length - 1] - knots[0]));
    if (!loops) return null;
    const areas = loops.map((l) => loopSignedAreaUV(l));
    const outers = loops.filter((_, i) => areas[i] > 0).map((l) => ({ outer: l, holes: [] }));
    if (!outers.length) return null;
    for (let i = 0; i < loops.length; i++) {
      if (areas[i] > 0) continue;
      const p = trimSamplesUV(loops[i].trims[0], 2)[1];
      const home = outers.find((o) => pointInRing(p, o.outer.trims.flatMap((t) => trimSamplesUV(t, 64)))) || (outers.length === 1 ? outers[0] : null);
      if (!home) return null;
      home.holes.push(loops[i]);
    }
    const surfaceIndex = surfaces.push(s) - 1;
    for (const o of outers) {
      made.push({
        ...(face.lump !== undefined ? { lump: face.lump } : {}),
        ...(face.color !== undefined ? { color: face.color } : {}),
        surfaceIndex,
        loops: [{ loopType: 'outer', trims: o.outer.trims }, ...o.holes.map((h) => ({ loopType: 'inner', trims: h.trims }))],
      });
    }
  }
  const all = [...faces.slice(0, fi), ...made, ...faces.slice(fi + 1)];
  if (Array.isArray(record.faceSource)) sources.push(...record.faceSource.slice(0, fi), ...made.map(() => record.faceSource[fi]), ...record.faceSource.slice(fi + 1));
  const used = [], remap = new Map();
  for (const f of all) if (!remap.has(f.surfaceIndex)) { remap.set(f.surfaceIndex, used.length); used.push(surfaces[f.surfaceIndex]); }
  return {
    ...record,
    surfaces: used,
    edges,
    ...(vertices ? { vertices } : {}),
    ...(Array.isArray(record.faceSource) ? { faceSource: sources } : {}),
    faces: all.map((f) => ({ ...f, surfaceIndex: remap.get(f.surfaceIndex) })),
  };
}

// The pieces of a surface on one side of a line, as one surface again: their
// control rows end to end, the shared row once.
function joinedRange(pieces, axis, keep) {
  const key = axis === 0 ? 'knotsU' : 'knotsV';
  const mine = pieces.filter((s) => keep(s[key][0], s[key][s[key].length - 1]));
  if (!mine.length) return null;
  return mine.reduce((a, b) => {
    const knots = [...a[key].slice(0, -1), ...b[key].slice((axis === 0 ? b.degU : b.degV) + 1)];
    const ctrlNet = axis === 0 ? [...a.ctrlNet, ...b.ctrlNet.slice(1)] : a.ctrlNet.map((r, i) => [...r, ...b.ctrlNet[i].slice(1)]);
    return { ...a, [key]: knots, ctrlNet };
  });
}

function pointInRing(p, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i], b = ring[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])) inside = !inside;
  }
  return inside;
}

// Trims walked into loops, each trim's end to the next one's start in (u, v).
function walkLoops(trims, size) {
  const reach = size * 1e-3;
  const used = new Array(trims.length).fill(false);
  const loops = [];
  const gap = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  for (let s = 0; s < trims.length; s++) {
    if (used[s]) continue;
    used[s] = true;
    const walk = [trims[s]];
    for (;;) {
      const end = trimEndsUV(walk[walk.length - 1])[1];
      let best = -1, bd = gap(end, trimEndsUV(trims[s])[0]);
      for (let j = 0; j < trims.length; j++) {
        if (used[j]) continue;
        const d = gap(end, trimEndsUV(trims[j])[0]);
        if (d < bd) { bd = d; best = j; }
      }
      if (best < 0) { if (bd > reach) return null; break; }
      if (bd > reach) return null;
      used[best] = true;
      walk.push(trims[best]);
    }
    loops.push({ trims: walk });
  }
  return loops;
}
