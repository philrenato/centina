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
import { curvePoint } from './curve.mjs';
import { degreeElevateCurve } from './knots.mjs';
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
      if (closeD <= pathTol && bestD > pathTol) break;
      if (best < 0 || bestD > pathTol) return { reason: 'a loop does not close' };
      if (nextD <= pathTol || closeD <= pathTol) return { reason: 'two boundaries meet at one corner of the face' };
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
    replaced.set(idx[0], res.face);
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

// Returns { record, joined, runs: [{ pieces, kind }], kept: [{ pieces, reason }] };
// `joined` counts the edges that went into a longer one.
export function mergeRecordEdgeRuns(record, opts = {}) {
  if (!record || !record.ok || !Array.isArray(record.edges) || !Array.isArray(record.faces)) {
    return { record, joined: 0, runs: [], kept: [] };
  }
  const tol = opts.tolerance ?? 1e-3;
  const creaseDeg = opts.creaseDeg ?? EDGE_RUN_CREASE_DEG;
  const edges = record.edges;
  // vertices as the writer mints them: one per distinct point within the tolerance
  const vpts = [];
  const vid = (p) => {
    for (let i = 0; i < vpts.length; i++) if (samePoint(vpts[i], p, tol)) return i;
    vpts.push(p);
    return vpts.length - 1;
  };
  const ends = edges.map((e) => {
    if (!e || !e.curve) return null;
    const a = vid(e.start);
    return { a, b: e.closed ? a : vid(e.end) };
  });
  const poles = new Set();
  const uses = edges.map(() => []);
  record.faces.forEach((f, fi) => f.loops.forEach((l, li) => l.trims.forEach((t, ti) => {
    if (t.singular) { poles.add(vid(t.point)); return; }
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
  if (!through.size) return { record, joined: 0, runs: [], kept: [] };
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
      // A loop that walks the run twice (a seam) cannot be one trim per side here.
      if (count !== run.length) { reason = 'a loop walks the run more than once'; break; }
      // the run's first trim in this loop: chain order walked forward, or backward
      const posOf = (ei) => trims.findIndex((t) => !t.singular && t.edgeIndex === ei);
      const firstPos = posOf(run[0].ei);
      const t0 = trims[firstPos];
      const along = t0.reversed !== run[0].forward;
      const startPos = along ? firstPos : posOf(last.ei);
      const order = along ? run : run.slice().reverse();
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
    if (!reason && plans.length !== 2) reason = `the run is walked by ${plans.length} loops where an edge has two`;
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
    };
    for (const r of run.slice(1)) newEdges[r.ei] = undefined;
    for (const p of plans) replace.push({ ...p, edgeIndex: newIndex });
    done.push({ pieces: run.length, kind });
  }
  if (!done.length) return { record, joined: 0, runs: [], kept };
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
