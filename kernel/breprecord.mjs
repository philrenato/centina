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
import { surfacePoint } from './surface.mjs';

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

// opts: { tolerance, vertexTolerance }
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
  const loops = fitFaceLoops(solid, fitted, { tolerance });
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
      closed: !!e.closed || samePoint(first, last, vertexTolerance),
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
  return {
    ...record,
    surfaces: record.surfaces.map((s) => ({
      degU: s.degU, degV: s.degV,
      knotsU: [...s.knotsU], knotsV: [...s.knotsV],
      ctrlNet: s.ctrlNet.map((row) => row.map(cp)),
    })),
    edges: record.edges.map((e) => (e ? {
      ...e,
      curve: { degree: e.curve.degree, knots: [...e.curve.knots], ctrlPts: e.curve.ctrlPts.map(cp) },
      start: applyToPoint(e.start),
      end: applyToPoint(e.end),
    } : null)),
    faces: record.faces.map((f) => ({
      surfaceIndex: f.surfaceIndex,
      loops: f.loops.map((l) => ({
        loopType: l.loopType,
        // A singular trim keeps its side and its pole, moved with the solid.
        trims: l.trims.map((t) => (t.singular
          ? { singular: true, iso: t.iso, point: applyToPoint(t.point), curve: t.curve, deviation: t.deviation ?? null }
          : { edgeIndex: t.edgeIndex, reversed: t.reversed, curve: t.curve })),
      })),
    })),
  };
}
