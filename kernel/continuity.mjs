// Continuity across every edge of a body.
//
// The two-surface GCon asks one question of one seam. A solid has dozens of
// seams, and a student judging G1 and G2 wants one readout rather than reading
// zebra stripes edge by edge. This module is the arithmetic of that readout:
// where to sample along an edge, what to measure on the two faces there, and
// how a run of stations becomes one grade.
//
// Pure, with no imports: the evaluators it needs (a surface's derivatives, and
// the inverse that finds the parameters of a point) are handed in, so the same
// text runs in the kernel and in the app without either owning the other's
// surface code. The thresholds are handed in too, so the one place that names
// them (the two-surface GCon's constants) is the only place.

export const CONTINUITY_STATIONS = 16;

const cnSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cnDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cnCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const cnLen = (a) => Math.hypot(a[0], a[1], a[2]);
const cnUnit = (a) => { const l = cnLen(a); return l > 1e-14 ? [a[0] / l, a[1] / l, a[2] / l] : null; };

// The grade a pair earns from the two readings. The one place that decides it,
// so the two-surface report and the every-edge report cannot drift apart.
// G0 is the floor: a seam that meets is at least G0 whatever else is unreadable.
export function continuityGrade(breakDeg, curvature, thresholds) {
  const g1 = Number.isFinite(breakDeg) && breakDeg <= thresholds.tangentDeg;
  const g2 = g1 && Number.isFinite(curvature) && curvature <= thresholds.curvatureRel;
  return g2 ? 'G2' : g1 ? 'G1' : 'G0';
}

// n stations strictly inside a polyline, evenly by arc length, at interval
// midpoints. Never at an end: an end is a vertex, where a third face may own
// the nearest point and the reading would be about the wrong pair.
export function continuityStations(points, n = CONTINUITY_STATIONS) {
  if (!Array.isArray(points) || points.length < 2) return [];
  const cum = [0];
  for (let i = 1; i < points.length; i++) cum.push(cum[i - 1] + cnLen(cnSub(points[i], points[i - 1])));
  const total = cum[cum.length - 1];
  if (!(total > 0)) return [];
  const out = [];
  let k = 1;
  for (let s = 0; s < n; s++) {
    const target = ((s + 0.5) / n) * total;
    while (k < cum.length - 1 && cum[k] < target) k++;
    const seg = cum[k] - cum[k - 1];
    const f = seg > 0 ? (target - cum[k - 1]) / seg : 0;
    const a = points[k - 1], b = points[k];
    const tangent = cnUnit(cnSub(b, a));
    out.push({
      point: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f],
      tangent,
    });
  }
  return out;
}

// What one face says at the station: the point on its surface nearest the
// station, the unit normal there, its curvature in the direction that crosses
// the edge, and which way across is into the face. Null where the surface has
// no tangent plane there (a pole) or cannot be evaluated.
function continuityFaceReading(face, station, ev) {
  let uv = null;
  // A face may carry its own `project` (a surface's seam, where the nearest point is one of two
  // equal answers and each side must read its own).
  try { uv = face.project ? face.project(station.point) : ev.project(face.srf, station.point); } catch { uv = null; }
  if (!uv || !Number.isFinite(uv.u) || !Number.isFinite(uv.v)) return null;
  let d = null;
  try { d = ev.derivs2(face.srf, uv.u, uv.v); } catch { d = null; }
  if (!d) return null;
  const n = cnCross(d.Su, d.Sv);
  const N = cnUnit(n);
  if (!N || !station.tangent) return null;
  // The way across the edge, in the tangent plane.
  let c = cnUnit(cnCross(N, station.tangent));
  if (!c) return null;
  // c in the surface's own directions: the (u,v) step that moves one unit along it.
  const E = cnDot(d.Su, d.Su), F = cnDot(d.Su, d.Sv), G = cnDot(d.Sv, d.Sv);
  const det = E * G - F * F;
  let du = null, dv = null;
  if (Math.abs(det) > 1e-18) {
    const cu = cnDot(c, d.Su), cv = cnDot(c, d.Sv);
    du = (G * cu - F * cv) / det; dv = (E * cv - F * cu) / det;
  }
  // Which way along c is into the face. A seam's side says it in (u,v)
  // (`into`); a trimmed face is asked which of the two steps lands in its
  // region (`contains`, over `steps` of growing length, since a station sits off
  // the region's polygon by its chord error); otherwise toward a point known to
  // lie in the face. A centroid is not such a point for a face with a hole.
  let sideKnown = false, sign = 0;
  if (face.into && du != null) sign = du * face.into[0] + dv * face.into[1];
  if (!sign && face.contains && du != null) {
    for (const h of face.steps) {
      const ahead = face.contains(uv.u + du * h, uv.v + dv * h), behind = face.contains(uv.u - du * h, uv.v - dv * h);
      if (ahead !== behind) { sign = ahead ? 1 : -1; break; }
    }
  }
  if (!sign && face.inside) {
    const toward = cnDot(c, cnSub(face.inside, d.S));
    if (Math.abs(toward) > 1e-9) sign = toward;
  }
  if (sign) { sideKnown = true; if (sign < 0) { c = [-c[0], -c[1], -c[2]]; if (du != null) { du = -du; dv = -dv; } } }
  // Normal curvature along c: the second fundamental form over the first.
  let kn = null;
  if (du != null) {
    const L = cnDot(d.Suu, N), M = cnDot(d.Suv, N), Nn = cnDot(d.Svv, N);
    const second = L * du * du + 2 * M * du * dv + Nn * dv * dv;
    const first = E * du * du + 2 * F * du * dv + G * dv * dv;
    if (first > 1e-18) kn = second / first;
  }
  return { S: d.S, N, c, sideKnown, kn: Number.isFinite(kn) ? kn : null };
}

// Whether (u,v) lies in the region the loops bound: even-odd over all of them,
// so inside the outline and outside every hole.
export function uvInLoops(u, v, loops) {
  let inside = false;
  for (const loop of loops) {
    for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) {
      const a = loop[i], b = loop[j];
      if ((a[1] > v) !== (b[1] > v) && u < a[0] + ((v - a[1]) / (b[1] - a[1])) * (b[0] - a[0])) inside = !inside;
    }
  }
  return inside;
}

// The parameter ('u' or 'v') that crosses an edge which is an interior seam of
// its face, or null. A seam is where both ends of that parameter's domain come to
// the edge within `tol` and the face covers the surface on both sides of it. A
// boundary that only runs along a seam, the side of a slot, has face on one side
// and is a real edge. `face` is { srf, domain: [u0, u1, v0, v1], contains?,
// reach }, `reach` being the model length stepped off the edge to ask
// `contains`.
export function seamDirection(face, stations, ev, tol) {
  if (!stations.length) return null;
  const [u0, u1, v0, v1] = face.domain;
  const found = stations.map((s) => {
    const uv = ev.project(face.srf, s.point);
    return uv && { uv, on: ev.derivs2(face.srf, uv.u, uv.v) };
  });
  if (found.some((f) => !f || !f.on)) return null;
  for (const [dir, k, along, ends] of [['u', 0, 'Su', [u0, u1]], ['v', 1, 'Sv', [v0, v1]]]) {
    const seam = found.every(({ uv, on }) => ends.every((end, side) => {
      const at = [uv.u, uv.v];
      at[k] = end;
      const d = ev.derivs2(face.srf, at[0], at[1]);
      if (!d || cnLen(cnSub(d.S, on.S)) > tol) return false;
      if (!face.contains) return true;
      const speed = cnLen(d[along]);
      if (!(speed > 0)) return false;
      at[k] += ((side ? -1 : 1) * face.reach) / speed;
      return face.contains(at[0], at[1]);
    }));
    if (seam) return dir;
  }
  return null;
}

// The two sides of a seam as two faces to measure between. The nearest point on
// a seam is one of two equal answers, so each side is pinned to its own end of
// the domain and looks into the surface from there.
export function seamSides(face, dir, ev) {
  const [u0, u1, v0, v1] = face.domain;
  return (dir === 'u' ? [u0, u1] : [v0, v1]).map((end, side) => ({
    srf: face.srf,
    into: dir === 'u' ? [side ? -1 : 1, 0] : [0, side ? -1 : 1],
    project: (p) => {
      const uv = ev.project(face.srf, p);
      return uv && (dir === 'u' ? { u: end, v: uv.v } : { u: uv.u, v: end });
    },
  }));
}

// One station: the gap between the faces, the break between their tangent
// planes in degrees, and how far apart their curvature across the edge is as a
// fraction of the larger (never smaller than `curvatureFloor`, so two near-flat
// readings do not divide noise by noise). Each reading is a number or null.
export function measureContinuityStation(faceA, faceB, station, ev, curvatureFloor) {
  const a = continuityFaceReading(faceA, station, ev), b = continuityFaceReading(faceB, station, ev);
  if (!a || !b) return { gap: null, breakDeg: null, curvatureRel: null };
  const gap = cnLen(cnSub(a.S, b.S));
  let breakDeg;
  const cosAcross = Math.max(-1, Math.min(1, cnDot(a.c, b.c)));
  if (a.sideKnown && b.sideKnown) {
    // Into each face, a smooth join points opposite ways: 180 degrees apart.
    breakDeg = Math.abs(180 - (Math.acos(cosAcross) * 180) / Math.PI);
  } else {
    // No side to read from: the angle between the two planes, which cannot tell
    // a fold from a flat join but never calls a crease smooth.
    breakDeg = (Math.acos(Math.min(1, Math.abs(cnDot(a.N, b.N)))) * 180) / Math.PI;
  }
  let curvatureRel = null;
  if (a.kn != null && b.kn != null) {
    const kb = cnDot(a.N, b.N) < 0 ? -b.kn : b.kn;
    const scale = Math.max(Math.abs(a.kn), Math.abs(kb), curvatureFloor);
    const rel = Math.abs(a.kn - kb) / scale;
    if (Number.isFinite(rel)) curvatureRel = rel;
  }
  return { gap: Number.isFinite(gap) ? gap : null, breakDeg: Number.isFinite(breakDeg) ? breakDeg : null, curvatureRel };
}

// A run of stations to one edge's verdict, by the worst station. An edge whose
// stations measured nothing has no grade (null), never a number. Faces that do
// not meet within the gap tolerance are not a seam: the grade is null and the
// gap says why.
export function gradeContinuityEdge(stations, thresholds) {
  const maxOf = (key) => {
    let worst = null;
    for (const s of stations) if (Number.isFinite(s[key])) worst = worst == null ? s[key] : Math.max(worst, s[key]);
    return worst;
  };
  const gapMax = maxOf('gap'), breakDegMax = maxOf('breakDeg'), curvRelMax = maxOf('curvatureRel');
  const measured = stations.filter((s) => Number.isFinite(s.breakDeg) && Number.isFinite(s.gap)).length;
  const base = { gapMax, breakDegMax, curvRelMax, stations: measured };
  if (!measured) return { grade: null, ...base };
  if (gapMax > thresholds.gapTol) return { grade: null, apart: true, ...base };
  return { grade: continuityGrade(breakDegMax, curvRelMax, thresholds), ...base };
}

// Counts per grade over a report's edges: { G2, G1, G0, open, unmeasured }.
export function continuityCounts(edges) {
  const c = { G2: 0, G1: 0, G0: 0, open: 0, unmeasured: 0 };
  for (const e of edges) {
    if (e.open) c.open++;
    else if (e.grade === 'G2' || e.grade === 'G1' || e.grade === 'G0') c[e.grade]++;
    else c.unmeasured++;
  }
  return c;
}

// The status line. Short by construction; the worst edge's break follows only
// when the whole still fits `maxChars`.
export function continuityLine(edges, maxChars = 71) {
  const c = continuityCounts(edges);
  const total = edges.length;
  if (!total) return 'GCon — no edges to read';
  let line = `GCon — ${total} ${total === 1 ? 'edge' : 'edges'}: ${c.G2} G2 · ${c.G1} G1 · ${c.G0} G0 · ${c.open} open`;
  if (c.unmeasured) line += ` · ${c.unmeasured} unread`;
  let worst = null;
  for (const e of edges) {
    if (e.open || (e.grade !== 'G0' && e.grade !== 'G1') || !Number.isFinite(e.breakDegMax)) continue;
    if (!worst || e.breakDegMax > worst.breakDegMax) worst = e;
  }
  if (worst) {
    const more = ` · worst ${worst.breakDegMax.toFixed(1)}°`;
    if ((line + more).length <= maxChars) line += more;
  }
  return line;
}
