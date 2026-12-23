// Push or pull one flat face of a closed solid along its normal.
//
// The face moves rigidly. Every face that meets it along an edge is lengthened
// or shortened so the edge stays shared, and that is exact, with no boolean and
// no re-intersection, because a neighbour that meets the face at a right angle
// is ruled along the push direction: a control row on the shared edge slides
// along the rulings (an untrimmed wall, a cylinder wall, a box side), and a
// flat trimmed neighbour (a cap) has the vertices of its outline on the edge
// slid the same way and is given a flat patch that covers the new outline.
//
// A flat neighbour that is slanted against the push is re-intersected instead:
// the shared edge moves to the line where the neighbour's plane meets the moved
// plane, every vertex on the rim slides along the line its neighbours share
// there, and the pushed face is re-outlined to match.
//
// A trimmed wall ruled along the push (the wall of a hole, a round running toward the face, mitred
// or not) is rebuilt straight in that direction over the heights its outline then spans; the trim
// keeps its other parameter and its vertex count, and only the vertices on the face move.
//
// Several faces move together: each is analysed on its own against the solid as it stands, and
// the moves are applied one after the other. A flat face is analysed again on the solid the moves
// before it left, so faces that share an edge or a round offset together; a move leaves every
// face's index where it was.
//
// A curved face moves along its own normal too, when it is the wall of a cylinder or a
// cone that closes round its axis and only flat faces square to the axis meet it: the
// offset of such a wall is the same kind of wall, so its control net is scaled about the
// axis (a cone keeps its slope and its apex slides along the axis), and each flat end
// has the vertices of its outline on the wall scaled the same way in its own plane and
// is given a flat patch that covers the new outline.
//
// A round between two flat faces (part of a cylinder, as the Fillet command makes it) moves
// the same way: its offset is the cylinder of radius r + d on the same axis, cut by the two
// planes it met. Each plane keeps its place and is extended up to the offset cylinder, the arc
// is the part of the offset circle between the two lines where the planes cut it, and the flat
// ends have the outline vertices on the round moved along. A round that shrinks away from planes
// it was tangent to stops meeting them, and is refused.
//
// A sphere, whole or cut by flat faces through its centre, is offset about its centre: the net is
// scaled, the trims stay where they are, and each flat face has the outline points on the sphere
// moved radially.
//
// A neighbour that is curved and trimmed, or touches the face at a corner only,
// has no such answer, and is refused by name.
//
// The push ends where a straight edge running from the face along the push ends: the far side of a
// wall, the floor of a pocket, the top a floor is pushed toward.
//
// Faces are { srf, trimLoop?, trimHoles? } in world space, the solid's faces in
// the order its owner lists them. `triangles` is the solid drawn, [[a, b, c], ...]
// with each corner [x, y, z]; it decides which way is out and how far the face
// can travel before it meets the solid again.

import { surfacePoint, surfacePointAndPartials } from './surface.mjs';
import { surfacePlane, surfaceCylinder } from './faceflux.mjs';
import { pointInUVPolygon } from './trim.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const unit = (a) => scale(a, 1 / length(a));
const GRID = 9;                 // interior samples per direction on each face moved
const RIM_STEPS = 16;           // samples along each side of an untrimmed face's outline
const ISO_SAMPLES = 12;         // samples along a neighbour's border row, tested against the rim
const SKEW = [0.0123, 0.0217, -0.0171]; // keeps a parity ray off the edges of a box-aligned mesh

function domainOf(srf) {
  return [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1], srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
}

// The solid's size, for tolerances that follow it.
function sizeOf(faces) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const f of faces) for (const row of f.srf.ctrlNet) for (const p of row) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
  return Math.max(1e-9, length(sub(hi, lo)));
}

// The outline of a face as closed runs of 3D points, outer first, holes after.
function ringsOf(face) {
  const { srf } = face, [u0, u1, v0, v1] = domainOf(srf);
  const at = (loop) => loop.map(([u, v]) => surfacePoint(srf, u, v));
  if (face.trimLoop) return [at(face.trimLoop), ...(face.trimHoles || []).map(at)];
  const edge = [];
  for (let i = 0; i < RIM_STEPS; i++) edge.push([u0 + (u1 - u0) * i / RIM_STEPS, v0]);
  for (let i = 0; i < RIM_STEPS; i++) edge.push([u1, v0 + (v1 - v0) * i / RIM_STEPS]);
  for (let i = 0; i < RIM_STEPS; i++) edge.push([u1 - (u1 - u0) * i / RIM_STEPS, v1]);
  for (let i = 0; i < RIM_STEPS; i++) edge.push([u0, v1 - (v1 - v0) * i / RIM_STEPS]);
  return [at(edge)];
}

function distToSegment(p, a, b) {
  const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / (dot(ab, ab) || 1)));
  return length(sub(p, add(a, scale(ab, t))));
}
function distToRings(p, rings) {
  let best = Infinity;
  for (const r of rings) for (let i = 0; i < r.length; i++) best = Math.min(best, distToSegment(p, r[i], r[(i + 1) % r.length]));
  return best;
}

function newellArea(ring) {
  let n = [0, 0, 0];
  for (let i = 0; i < ring.length; i++) n = add(n, cross(ring[i], ring[(i + 1) % ring.length]));
  return length(n) / 2;
}

function inFace(face, u, v) {
  if (face.trimLoop && pointInUVPolygon(face.trimLoop, u, v) !== 'inside') return false;
  for (const h of face.trimHoles || []) if (pointInUVPolygon(h, u, v) !== 'outside') return false;
  return true;
}

// Points inside the face: a grid of its domain kept where the trim holds them.
function interiorSamples(face) {
  const { srf } = face, [u0, u1, v0, v1] = domainOf(srf), out = [];
  for (const g of [GRID, 4 * GRID]) {
    for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) {
      const u = u0 + (u1 - u0) * (i + 0.5) / g, v = v0 + (v1 - v0) * (j + 0.5) / g;
      if (inFace(face, u, v)) out.push(surfacePoint(srf, u, v));
    }
    if (out.length) break;
  }
  return out;
}

// Where a ray first meets the triangles beyond `least`, or null. Counts crossings
// when `all` is set.
function rayHits(triangles, o, d, least, all) {
  const hits = [];
  for (const [a, b, c] of triangles) {
    const e1 = sub(b, a), e2 = sub(c, a), p = cross(d, e2), det = dot(e1, p);
    if (Math.abs(det) < 1e-14) continue;
    const inv = 1 / det, s = sub(o, a), u = dot(s, p) * inv;
    if (u < -1e-9 || u > 1 + 1e-9) continue;
    const q = cross(s, e1), v = dot(d, q) * inv;
    if (v < -1e-9 || u + v > 1 + 1e-9) continue;
    const t = dot(e2, q) * inv;
    if (t > least) hits.push(t);
  }
  if (all) return hits.length;
  return hits.length ? Math.min(...hits) : null;
}

function translateNet(net, mv) { return net.map((row) => row.map((p) => [p[0] + mv[0], p[1] + mv[1], p[2] + mv[2], ...p.slice(3)])); }
function translateSrf(srf, mv) { return { ...srf, ctrlNet: translateNet(srf.ctrlNet, mv) }; }

const refuse = (kind, reason, extra = {}) => ({ ok: false, kind, reason, ...extra });

// The heights along `n` at which the straight runs leaving the marked vertices of a ring end: how
// far the outline can give before a marked vertex reaches the next corner.
function runReach(ring, mark, n, tol) {
  const m = ring.length, out = [];
  for (let k = 0; k < m; k++) {
    if (!mark[k]) continue;
    for (const dir of [1, -1]) {
      let h = 0;
      for (let j = (k + dir + m) % m; j !== k && !mark[j]; j = (j + dir + m) % m) {
        const q = sub(ring[j], ring[k]);
        if (length(cross(q, n)) > tol) break;
        const t = dot(q, n);
        if (Math.abs(t) + tol < Math.abs(h) || t * h < 0) break;
        h = t;
      }
      if (Math.abs(h) > tol) out.push(h);
    }
  }
  return out;
}

// The area a closed run of points encloses in the plane square to `n`, its sign the way it turns;
// a step between two points of one of the circles in `arcs` counts the circular segment it cuts off.
function ringArea(ring, n, arcs, tol) {
  let v = [0, 0, 0];
  for (let k = 0; k < ring.length; k++) v = add(v, cross(sub(ring[k], ring[0]), sub(ring[(k + 1) % ring.length], ring[0])));
  let area = dot(v, n) / 2;
  if (!arcs.length) return area;
  for (let k = 0; k < ring.length; k++) {
    const p = ring[k], q = ring[(k + 1) % ring.length];
    for (const c of arcs) {
      const rp = sub(p, c.c), rq = sub(q, c.c), a = sub(rp, scale(n, dot(rp, n))), b = sub(rq, scale(n, dot(rq, n)));
      if (Math.abs(length(a) - c.r) > tol || Math.abs(length(b) - c.r) > tol) continue;
      const d = Math.atan2(dot(cross(a, b), n), dot(a, b));
      if (Math.abs(d) > 0.5) continue;
      area += c.r * c.r * (d - Math.sin(d)) / 2;
      break;
    }
  }
  return area;
}

// A surface ruled along `n`: one parameter direction whose control lines all run along `n`, between
// two end rows each at one height. { byU, first, last } or null.
function sweptOf(srf, n, size) {
  const net = srf.ctrlNet;
  for (const byU of [true, false]) {
    const rows = byU ? net : net[0].map((_, j) => net.map((r) => r[j]));
    const first = rows[0], last = rows[rows.length - 1];
    const h0 = dot(first[0], n), h1 = dot(last[0], n);
    if (!(Math.abs(h1 - h0) > 1e-9 * size)) continue;
    if (first.some((p) => Math.abs(dot(p, n) - h0) > 1e-9 * size) || last.some((p) => Math.abs(dot(p, n) - h1) > 1e-9 * size)) continue;
    const straight = rows.every((row) => row.every((p, j) => {
      const d = sub(p, first[j]);
      return length(cross(d, n)) <= 1e-7 * size && Math.abs((p[3] ?? 1) - (first[j][3] ?? 1)) <= 1e-12;
    }));
    if (straight) return { byU, first, last };
  }
  return null;
}

// The outline loops of a face in its parameters, an untrimmed face's being the corners of its domain.
function loopsOf(face) {
  const [u0, u1, v0, v1] = domainOf(face.srf);
  return [face.trimLoop || [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], ...(face.trimHoles || [])];
}

// Which unmarked points of a ring the marked ones pass: those on the line a marked point slides
// along, between where it was and where it goes. Kept, the outline would fold back on itself.
function passedBy(ring, mark, n, distance, tol) {
  const m = ring.length, drop = new Array(m).fill(false);
  for (let k = 0; k < m; k++) {
    if (!mark[k]) continue;
    for (const dir of [1, -1]) {
      for (let j = (k + dir + m) % m; j !== k && !mark[j]; j = (j + dir + m) % m) {
        const q = sub(ring[j], ring[k]), t = dot(q, n), l = length(q);
        if (!(l > 0) || length(cross(q, n)) > tol || !(t * distance > 0 && Math.abs(t) <= Math.abs(distance) + tol)) break;
        drop[j] = true;
      }
    }
  }
  return drop;
}

// A ring with its marked points moved by `mv`, `distance` along `n`, less the points they pass.
function slideOutline(ring, mark, mv, n, distance, tol) {
  const drop = passedBy(ring, mark, n, distance, tol);
  return ring.map((p, k) => (mark[k] ? add(p, mv) : p)).filter((_, k) => !drop[k]);
}

// The ruled face with its marked outline vertices moved `distance` along `n`, straight in that
// direction over the heights the outline then spans.
function stretchSwept(face, sw, mark, n, distance, tol) {
  const { srf } = face;
  const kept = loopsOf(face).map((loop, r) => {
    const drop = passedBy(loop.map(([u, v]) => surfacePoint(srf, u, v)), mark[r], n, distance, tol);
    return { loop: loop.filter((_, k) => !drop[k]), mark: mark[r].filter((_, k) => !drop[k]) };
  });
  const loops = kept.map((k) => k.loop);
  const heights = loops.map((loop, r) => loop.map(([u, v], k) => dot(surfacePoint(srf, u, v), n) + (kept[r].mark[k] ? distance : 0)));
  const lo = Math.min(...heights.flat()), hi = Math.max(...heights.flat());
  const h0 = dot(sw.first[0], n), h1 = dot(sw.last[0], n), a = h0 < h1 ? lo : hi, b = h0 < h1 ? hi : lo;
  const at = (row, h, h0) => row.map((p) => [...add(p, scale(n, h - h0)), p[3] ?? 1]);
  const rows = [at(sw.first, a, h0), at(sw.last, b, h1)];
  const net = sw.byU ? rows : rows[0].map((_, j) => rows.map((r) => r[j]));
  const other = sw.byU ? { deg: srf.degV, knots: srf.knotsV } : { deg: srf.degU, knots: srf.knotsU };
  const out = sw.byU
    ? { ...srf, degU: 1, knotsU: [0, 0, 1, 1], degV: other.deg, knotsV: other.knots, ctrlNet: net }
    : { ...srf, degV: 1, knotsV: [0, 0, 1, 1], degU: other.deg, knotsU: other.knots, ctrlNet: net };
  const uv = loops.map((loop, r) => loop.map(([u, v], k) => { const t = (heights[r][k] - a) / (b - a); return sw.byU ? [t, v] : [u, t]; }));
  const whole = !face.trimLoop && !(face.trimHoles || []).length;
  return { ...face, srf: out, trimLoop: whole ? null : uv[0], trimHoles: whole ? [] : uv.slice(1) };
}

// How a point on the rim moves when its face moves `distance` along `n`: along the line the
// neighbour planes through it share, reaching the moved plane; along `n` when none holds it;
// the in-plane way square to the edge when one does. null where the neighbours share no line,
// or the line lies along the face.
function slideMove(nb, n, q, distance, tol) {
  const at = nb.filter((pl) => Math.abs(dot(sub(q, pl.point), pl.normal)) <= tol);
  let dir = null;
  if (at.length >= 2) {
    let best = null, bw = 1e-6;
    for (let i = 0; i < at.length; i++) for (let j = i + 1; j < at.length; j++) {
      const c = cross(at[i].normal, at[j].normal), l = length(c);
      if (l > bw) { bw = l; best = c; }
    }
    if (best) {
      dir = unit(best);
      for (const pl of at) if (Math.abs(dot(pl.normal, dir)) > 1e-6) return null;
    }
  }
  if (!dir && at.length) {
    const m = at[0].normal, d = sub(n, scale(m, dot(n, m))), l = length(d);
    if (l < 1e-9) return null;
    dir = scale(d, 1 / l);
  }
  if (!dir) return scale(n, distance);
  const k = dot(dir, n);
  if (Math.abs(k) < 1e-6) return null;
  return scale(dir, distance / k);
}

// The area of the group's outline after moving `s` along the normal, signed so a face turned
// inside out reads negative; null where a rim point has no single slide.
function areaAfter(faces, an, s) {
  let total = 0;
  for (const i of an.group) {
    const at = ringsOf(faces[i]);
    const rings = at.map((ring) => ring.map((q) => { const m = slideMove(an.nb, an.normal, q, s, an.tolP); return m && add(q, m); }));
    if (rings.some((r) => r.some((p) => !p))) return null;
    const signed = (ring) => { let c = [0, 0, 0]; for (let k = 0; k < ring.length; k++) c = add(c, cross(ring[k], ring[(k + 1) % ring.length])); return dot(c, an.normal) / 2; };
    const turn = signed(at[0]) < 0 ? -1 : 1;
    total += turn * signed(rings[0]) - rings.slice(1).reduce((acc, r) => acc + Math.abs(signed(r)), 0);
  }
  return total;
}

// The nearest distance in `sign`'s direction at which the moved outline collapses to nothing, or null.
function collapseLimit(faces, an, sign) {
  const a0 = areaAfter(faces, an, 0);
  if (!(a0 > 0)) return null;
  const bad = (s) => { const a = areaAfter(faces, an, sign * s); return a === null || a <= 1e-9 * a0; };
  const top = 4 * an.size, steps = 400;
  let lo = 0;
  for (let k = 1; k <= steps; k++) {
    const s = top * k / steps;
    if (bad(s)) {
      let hi = s;
      for (let it = 0; it < 60; it++) { const mid = (lo + hi) / 2; if (bad(mid)) hi = mid; else lo = mid; }
      return hi;
    }
    lo = s;
  }
  return null;
}

// One face (with the flat faces joined to it in its plane): which way is out, which
// neighbours stretch, and how far it can go in and out.
function analyzeOne(faces, triangles, fi, opts = {}) {
  const size = sizeOf(faces), tolP = opts.planeTolerance ?? 1e-6 * Math.max(1, size), tolR = opts.rimTolerance ?? Math.max(1e-3, 5e-4 * size);
  const tolT = 1e-7 * size;
  const face = faces[fi];
  if (!face) return refuse('curved', 'no such face');
  const plane = surfacePlane(face.srf, tolP);
  if (!plane) return analyzeWall(faces, triangles, fi, { size, tolP, tolR, tolT });

  // The flat faces joined to it in its own plane move as one.
  const planes = faces.map((f, i) => (i === fi ? plane : surfacePlane(f.srf, tolP)));
  const rings = faces.map((f, i) => (planes[i] ? ringsOf(f) : null));
  const coplanar = (i) => planes[i] && Math.abs(dot(planes[i].normal, plane.normal)) > 1 - 1e-9 && Math.abs(dot(sub(planes[i].point, plane.point), plane.normal)) <= tolP;
  const touches = (i, j) => rings[i][0].some((p) => distToRings(p, rings[j]) <= tolR) || rings[j][0].some((p) => distToRings(p, rings[i]) <= tolR);
  const group = [fi];
  for (let k = 0; k < group.length; k++) {
    for (let i = 0; i < faces.length; i++) if (!group.includes(i) && coplanar(i) && touches(group[k], i)) group.push(i);
  }
  group.sort((a, b) => a - b);
  const rim = group.flatMap((i) => rings[i]);

  // Which way is out: a ray leaving the solid crosses its surface an even number of times.
  const samples = group.flatMap((i) => interiorSamples(faces[i]));
  if (!samples.length) return refuse('orient', 'the face is too small to measure');
  const dir = unit(add(plane.normal, dot(plane.normal, SKEW) > 0 ? SKEW : scale(SKEW, -1)));
  let evenVotes = 0, votes = 0;
  if (!opts.out) for (const p of samples.slice(0, 5)) { votes++; if (rayHits(triangles, p, dir, tolT, true) % 2 === 0) evenVotes++; }
  if (!opts.out && evenVotes * 2 === votes) return refuse('orient', 'which side of the face is outside could not be told');
  const out = opts.out || (evenVotes * 2 > votes ? plane.normal : scale(plane.normal, -1));

  // A face meeting it that has no answer of its own may be one of the rounds around it.
  const roundedOr = (refusal) => (group.length === 1 ? analyzeRounded(faces, triangles, fi, { plane, out, samples, size, tolP, tolR, tolT }) : null) || refusal;

  // The neighbours: every face outside the group with a border on the rim.
  const plans = [], arcs = [];
  let cone = null;
  for (let i = 0; i < faces.length; i++) {
    if (group.includes(i)) continue;
    const g = faces[i], { srf } = g, net = srf.ctrlNet;
    const onPlane = (p) => Math.abs(dot(sub(p, plane.point), plane.normal)) <= tolP;
    if (!g.trimLoop) {
      // Border rows of the net that lie in the face's plane and along its rim.
      const nU = net.length, nV = net[0].length;
      const rows = [
        { side: 'u0', pts: net[0], iso: (t) => surfacePoint(srf, srf.knotsU[0], srf.knotsV[0] + (srf.knotsV[srf.knotsV.length - 1] - srf.knotsV[0]) * t), next: net[1] },
        { side: 'u1', pts: net[nU - 1], iso: (t) => surfacePoint(srf, srf.knotsU[srf.knotsU.length - 1], srf.knotsV[0] + (srf.knotsV[srf.knotsV.length - 1] - srf.knotsV[0]) * t), next: net[nU - 2] },
        { side: 'v0', pts: net.map((r) => r[0]), iso: (t) => surfacePoint(srf, srf.knotsU[0] + (srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0]) * t, srf.knotsV[0]), next: net.map((r) => r[1]) },
        { side: 'v1', pts: net.map((r) => r[nV - 1]), iso: (t) => surfacePoint(srf, srf.knotsU[0] + (srf.knotsU[srf.knotsU.length - 1] - srf.knotsU[0]) * t, srf.knotsV[srf.knotsV.length - 1]), next: net.map((r) => r[nV - 2]) },
      ];
      const hit = rows.filter((r) => r.pts.every(onPlane) && Array.from({ length: ISO_SAMPLES + 1 }, (_, k) => r.iso(k / ISO_SAMPLES)).every((p) => distToRings(p, rim) <= tolR));
      if (!hit.length) {
        // A corner of the net on the rim with no border along it is a touch at a point.
        const corners = [net[0][0], net[0][nV - 1], net[nU - 1][0], net[nU - 1][nV - 1]];
        if (corners.some((p) => onPlane(p) && distToRings(p, rim) <= tolR)) return roundedOr(refuse('corner', 'a face meets this one at a corner only', { face: i }));
        continue;
      }
      // Ruled along the push: every step from one row of the net to the next runs along it.
      const along = (a, b) => { const d = sub(a, b), l = length(d); return l > 0 && length(cross(d, plane.normal)) <= 1e-7 * l; };
      const rowsOf = (side) => (side[0] === 'u' ? net : net[0].map((_, j) => net.map((r) => r[j])));
      const ruled = hit.every((h) => {
        const lines = rowsOf(h.side);
        for (let r = 0; r + 1 < lines.length; r++) for (let j = 0; j < lines[r].length; j++) if (!along(lines[r][j], lines[r + 1][j])) return false;
        return true;
      });
      // Not ruled along the push: a flat neighbour whose every control column is a straight line still has an answer.
      const fromBorder = (side) => (side[1] === '1' ? rowsOf(side).slice().reverse() : rowsOf(side));
      const straight = (side) => {
        const lines = fromBorder(side);
        for (let j = 0; j < lines[0].length; j++) {
          const d = sub(lines[1][j], lines[0][j]), l = length(d);
          if (!(l > 0)) return false;
          for (let r = 2; r < lines.length; r++) if (length(cross(d, sub(lines[r][j], lines[0][j]))) > 1e-7 * l * size) return false;
        }
        return true;
      };
      const own = planes[i];
      if (!ruled && !(own && hit.every((h) => straight(h.side)))) {
        // The end of a cone or a frustum: the wall goes on along its slope.
        const rw = revolvedWall(g, size);
        if (rw && !own && cone === null && Math.abs(dot(rw.a, plane.normal)) > 1 - 1e-9) { cone = { index: i, w: rw }; continue; }
        return roundedOr(refuse('slanted', 'a neighbouring face is not square to this one', { face: i }));
      }
      // How far above the plane each border control point's next row stands: the face cannot reach it.
      const reach = hit.flatMap((h) => { const lines = fromBorder(h.side); return lines[0].map((p, j) => dot(sub(lines[1][j], p), plane.normal)); });
      const run = ruled ? hit.flatMap((h) => { const lines = fromBorder(h.side), far = lines[lines.length - 1]; return lines[0].map((p, j) => dot(sub(far[j], p), plane.normal)); }) : [];
      const cyl = !own && surfaceCylinder(srf, 1e-9 * Math.max(1, size));
      if (cyl && Math.abs(dot(cyl.dir, plane.normal)) > 1 - 1e-9) arcs.push({ c: cyl.point, r: cyl.radius });
      plans.push({ index: i, kind: 'net', sides: hit.map((h) => h.side), plane: own, slant: !ruled, reach, run });
      continue;
    }
    // A trimmed neighbour: the vertices of its outline on the rim slide, and it must be flat and square to the push.
    const verts = [g.trimLoop, ...(g.trimHoles || [])].map((loop) => loop.map(([u, v]) => surfacePoint(srf, u, v)));
    const mark = verts.map((ring) => ring.map((p) => onPlane(p) && distToRings(p, rim) <= tolR));
    if (!mark.some((m) => m.some(Boolean))) continue;
    const own = planes[i];
    if (!own) {
      const sw = mark.flat().filter(Boolean).length >= 2 ? sweptOf(srf, plane.normal, size) : null;
      if (!sw) return roundedOr(refuse('slanted', 'a neighbouring face is curved and trimmed', { face: i }));
      const cyl = surfaceCylinder(srf, 1e-9 * Math.max(1, size));
      if (cyl && Math.abs(dot(cyl.dir, plane.normal)) > 1 - 1e-9) arcs.push({ c: cyl.point, r: cyl.radius });
      plans.push({ index: i, kind: 'sweep', mark, sw, reach: [], run: verts.flatMap((ring, r) => runReach(ring, mark[r], plane.normal, tolR)), slant: false });
      continue;
    }
    if (mark[0].filter(Boolean).length < 2 && mark.slice(1).every((m) => !m.some(Boolean))) return refuse('corner', 'a face meets this one at a corner only', { face: i });
    const reach = [];
    verts.forEach((ring, r) => ring.forEach((p, k) => {
      if (!mark[r][k]) return;
      for (const kk of [(k + ring.length - 1) % ring.length, (k + 1) % ring.length]) if (!mark[r][kk]) reach.push(dot(sub(ring[kk], p), plane.normal));
    }));
    plans.push({ index: i, kind: 'loop', mark, plane: own, reach, run: verts.flatMap((ring, r) => runReach(ring, mark[r], plane.normal, tolR)), slant: Math.abs(dot(own.normal, plane.normal)) > 1e-7 });
  }

  if (cone) {
    if (plans.length || group.length > 1) return refuse('slanted', 'other faces meet this end; push the cone wall instead');
    return analyzeConeEnd(faces, fi, { cone, plane, out, samples, size, tolP, tolR });
  }

  // Slanted neighbours need every neighbour flat, so each shared corner has one line to slide along.
  const slanted = plans.some((p) => p.slant);
  if (slanted) {
    if (plans.some((p) => !p.plane)) return refuse('slanted', 'a curved neighbour meets a slanted one on this face');
    if (group.length > 1) return refuse('slanted', 'the joined faces have slanted neighbours; push one at a time');
  }
  const nb = slanted ? plans.map((p) => p.plane) : [];

  const draft = { group, normal: out, nb, tolP, size };
  // How far the face can go each way before it meets the solid again. A slanted neighbour's own
  // triangles are left out of the rays: the face slides along them, and only a collapse ends it.
  const rayTris = slanted ? triangles.filter((t) => !t.every((v) => nb.some((pl) => Math.abs(dot(sub(v, pl.point), pl.normal)) <= tolP))) : triangles;
  const nearest = (d) => { let best = null; for (const p of samples) { const t = rayHits(rayTris, p, d, tolT, false); if (t !== null && (best === null || t < best)) best = t; } return best; };
  let inward = nearest(scale(out, -1)), outward = nearest(out);
  const rayIn = inward, rayOut = outward;
  const lim = (a, b) => (a === null ? b : b === null ? a : Math.min(a, b));
  const nearestOf = (list) => (list.length ? Math.min(...list) : null);
  if (!slanted) {
    const run = plans.flatMap((p) => p.run).map((h) => h * dot(out, plane.normal)).filter((h) => Math.abs(h) > 1e-9 * size);
    outward = lim(outward, nearestOf(run.filter((h) => h > 0)));
    inward = lim(inward, nearestOf(run.filter((h) => h < 0).map((h) => -h)));
  }
  if (slanted) {
    inward = lim(inward, collapseLimit(faces, draft, -1));
    outward = lim(outward, collapseLimit(faces, draft, 1));
    const heights = plans.flatMap((p) => p.reach).map((h) => h * dot(out, plane.normal)).filter((h) => Math.abs(h) > 1e-9 * size);
    outward = lim(outward, nearestOf(heights.filter((h) => h > 0)));
    inward = lim(inward, nearestOf(heights.filter((h) => h < 0).map((h) => -h)));
  }

  let area = 0;
  const enclosed = (ring) => Math.abs(ringArea(ring, plane.normal, arcs, 1e-5 * size));
  for (const i of group) { const r = rings[i]; area += enclosed(r[0]) - r.slice(1).reduce((s, h) => s + enclosed(h), 0); }
  return { ok: true, group, normal: out, point: samples[0], samples: samples.length, plans, inward, outward, rayIn, rayOut, area, size, slanted, nb, tolP, plane };
}

/**
 * What pushing face \`fi\` would involve, apart from how far; \`fi\` may be a list of faces that
 * move together by the same distance along their own normals. { ok: true, ... } or
 * { ok: false, kind, reason }. Refusals by kind:
 *   'curved'   the face is not flat
 *   'slanted'  a neighbour is curved and trimmed, or the slanted ones have no shared line
 *   'corner'   a face meets it at a corner only
 *   'orient'   no way out could be told
 *   'adjacent' two of the listed faces meet along an edge and one is curved
 */
export function analyzePushFace(faces, triangles, fi, opts = {}) {
  if (!Array.isArray(fi)) return analyzeOne(faces, triangles, fi, opts);
  const parts = [];
  for (const f of fi) {
    if (parts.some((p) => p.group.includes(f))) continue;
    const a = analyzeOne(faces, triangles, f, opts);
    if (!a.ok) return a;
    parts.push(a);
  }
  if (parts.length === 1) return parts[0];
  const flat = (p) => !!p.plane && !p.coneEnd;
  for (const a of parts) for (const b of parts) {
    if (a !== b && !(flat(a) && flat(b)) && a.plans.some((p) => b.group.includes(p.index))) return refuse('adjacent', 'a flat and a curved face meet; push them one at a time');
  }
  // Two faces that move toward each other meet in the middle.
  for (const key of ['rayIn', 'rayOut']) for (const a of parts) for (const b of parts) {
    if (a === b || dot(a.normal, b.normal) > -1 + 1e-9 || !flat(a) || !flat(b)) continue;
    const gap = Math.abs(dot(sub(b.point, a.point), a.normal));
    if (a[key] != null && Math.abs(a[key] - gap) <= 1e-6 * a.size) { a[key] = gap / 2; b[key] = Math.min(b[key] ?? Infinity, gap / 2); }
  }
  const first = parts[0];
  return {
    ok: true, multi: parts, group: parts.flatMap((p) => p.group).sort((x, y) => x - y), normal: first.normal, point: first.point,
    samples: parts.reduce((n, p) => n + p.samples, 0), plans: [], inward: null, outward: null, area: parts.reduce((n, p) => n + p.area, 0), size: first.size, slanted: parts.some((p) => p.slanted),
  };
}

// The listed faces moved one after another, with the volume each step adds. What another part of the
// solid stands in the way of was measured on the solid as it was; where a face's own walls end is
// measured again on the solid the steps before it left.
function pushEach(faces, multi, distance) {
  let cur = faces, volume = 0;
  const tol = 1e-6 * multi[0].size;
  for (let k = 0; k < multi.length; k++) {
    const part = multi[k], flat = !!part.plane && !part.coneEnd;
    if (flat && distance < 0 && part.rayIn != null && -distance >= part.rayIn - tol) return refuse('limit', 'the solid is not thick enough', { limit: part.rayIn, direction: 'in' });
    if (flat && distance > 0 && part.rayOut != null && distance >= part.rayOut - tol) return refuse('limit', 'the face would run into the solid', { limit: part.rayOut, direction: 'out' });
    const an = k && flat ? analyzeOne(cur, [], part.group[0], { out: part.normal }) : part;
    if (!an.ok) return an;
    const r = buildPushFace(cur, an, distance);
    if (!r.ok) {
      // A wall two facing faces both shorten gives each of them half.
      if (r.kind === 'limit' && r.direction === 'in' && part.inward != null && r.limit < part.inward - tol && multi.slice(0, k).some((q) => dot(q.normal, part.normal) < -1 + 1e-9)) return { ...r, limit: (r.limit - distance) / 2 };
      return r;
    }
    const v = pushVolumeChange(cur, an, distance);
    volume = v === null || volume === null ? null : volume + v;
    cur = r.faces;
  }
  return { ok: true, faces: cur, volume };
}

// ---- the wall of a cylinder or a cone

const WALL_SAMPLES = 25;

// The circle through the points of one section: { c, r, n }, a point (r 0) when they coincide, or null.
function sectionCircle(pts, size) {
  const spread = Math.max(...pts.map((p) => length(sub(p, pts[0]))));
  if (spread <= 1e-9 * size) return { c: pts[0], r: 0, n: null };
  const p = pts[0], x = sub(pts[8], p), y = sub(pts[17], p), n = cross(x, y), nn = dot(n, n);
  if (!(nn > dot(x, x) * dot(y, y) * 1e-12)) return null;
  const c = add(p, scale(add(scale(cross(y, n), dot(x, x)), scale(cross(n, x), dot(y, y))), 1 / (2 * nn))), r = length(sub(p, c));
  if (pts.some((q) => Math.abs(length(sub(q, c)) - r) > Math.max(1e-9, r * 1e-9))) return null;
  return { c, r, n: unit(n) };
}

/**
 * A whole untrimmed wall that closes round an axis and is straight along it, with flat sections
 * square to the axis: { a0, a, h, r0, r1, k } where `a0` is the centre of the first section, `a`
 * the unit axis to the second, `h` the distance between them, `r0`, `r1` the section radii (0 at
 * an apex) and `k` the slope of the radius along the axis. null for anything else.
 */
function revolvedWall(face, size) {
  if (face.trimLoop) return null;
  const { srf } = face, [u0, u1, v0, v1] = domainOf(srf);
  const at = (turn, e, t) => (turn ? surfacePoint(srf, u0 + (u1 - u0) * t, e ? v1 : v0) : surfacePoint(srf, e ? u1 : u0, v0 + (v1 - v0) * t));
  for (const turn of [false, true]) {
    if ((turn ? srf.degV : srf.degU) !== 1 || (turn ? srf.ctrlNet[0].length : srf.ctrlNet.length) !== 2) continue;
    const sec = (e) => sectionCircle(Array.from({ length: WALL_SAMPLES }, (_, i) => at(turn, e, i / WALL_SAMPLES)), size);
    const s0 = sec(0), s1 = sec(1);
    if (!s0 || !s1 || (s0.r === 0 && s1.r === 0)) continue;
    const A = sub(s1.c, s0.c), h = length(A);
    if (!(h > 1e-9 * size)) continue;
    const a = scale(A, 1 / h);
    if ([s0, s1].some((q) => q.n && Math.abs(dot(q.n, a)) < 1 - 1e-9)) continue;
    // Closed round, and straight between the two sections (the middle one has the mean radius, on the axis).
    if (length(sub(at(turn, 0, 0), at(turn, 0, 1))) > 1e-9 * size) continue;
    const mid = sectionCircle(Array.from({ length: WALL_SAMPLES }, (_, i) => { const t = i / WALL_SAMPLES, a0 = turn ? surfacePoint(srf, u0 + (u1 - u0) * t, (v0 + v1) / 2) : surfacePoint(srf, (u0 + u1) / 2, v0 + (v1 - v0) * t); return a0; }), size);
    if (!mid || Math.abs(mid.r - (s0.r + s1.r) / 2) > 1e-9 * size || length(sub(mid.c, add(s0.c, scale(a, h / 2)))) > 1e-9 * size) continue;
    return { a0: s0.c, a, h, r0: s0.r, r1: s1.r, k: (s1.r - s0.r) / h, turn };
  }
  // A cylinder wall made of more rows along the axis.
  const cyl = surfaceCylinder(srf, 1e-9 * Math.max(1, size));
  if (!cyl) return null;
  let lo = Infinity, hi = -Infinity;
  for (const row of srf.ctrlNet) for (const q of row) { const z = dot(sub(q, cyl.point), cyl.dir); if (z < lo) lo = z; if (z > hi) hi = z; }
  const m = (u0 + u1) / 2, n2 = (v0 + v1) / 2;
  const closed = length(sub(surfacePoint(srf, u0, n2), surfacePoint(srf, u1, n2))) <= 1e-9 * size || length(sub(surfacePoint(srf, m, v0), surfacePoint(srf, m, v1))) <= 1e-9 * size;
  if (!closed || !(hi - lo > 1e-9 * size)) return null;
  return { a0: add(cyl.point, scale(cyl.dir, lo)), a: cyl.dir, h: hi - lo, r0: cyl.radius, r1: cyl.radius, k: 0, turn: null };
}

const frustumVolume = (ra, rb, h) => Math.PI * h * (ra * ra + ra * rb + rb * rb) / 3;
const radiusAt = (w, z) => w.r0 + w.k * z;

// The wall's ends after moving by `distance` along the outward normal: the radius shift `delta`
// along the section, and the section radii and height of the wall that stands there.
function wallAfter(w, distance) {
  const delta = w.sign * distance * Math.sqrt(1 + w.k * w.k);
  let z0 = 0, z1 = w.h, r0 = w.r0 + delta, r1 = w.r1 + delta;
  // An end that was a point stays a point: the apex slides along the axis to where the radius is again 0.
  if (w.r1 === 0) { z1 = w.h * (w.r0 + delta) / w.r0; r1 = 0; }
  if (w.r0 === 0) { z0 = -delta * w.h / w.r1; r0 = 0; }
  return { delta, z0, z1, r0, r1 };
}

function wallVolumeChange(w, distance) {
  const e = wallAfter(w, distance);
  return w.sign * (frustumVolume(e.r0, e.r1, e.z1 - e.z0) - frustumVolume(w.r0, w.r1, w.h));
}

function analyzeWall(faces, triangles, fi, tols) {
  const { size, tolR, tolT } = tols;
  const face = faces[fi];
  const w0 = revolvedWall(face, size);
  if (!w0) {
    const band = bandOf(face, size);
    if (band) return analyzeBand(faces, triangles, fi, tols, band);
    const ball = sphereOf(face, size);
    if (ball) return analyzeSphere(faces, triangles, fi, tols, ball);
    return refuse('curved', face.trimLoop ? 'that curved face is trimmed; push a whole wall or a flat face'
      : 'only a cylinder or cone wall, a round between flat faces, or a sphere moves; pick one, or a flat face');
  }
  const w = { ...w0 };
  const zOf = (p) => dot(sub(p, w.a0), w.a);
  const radOf = (p) => length(sub(p, add(w.a0, scale(w.a, zOf(p)))));
  const onWall = (p) => { const z = zOf(p); return z >= -tolR && z <= w.h + tolR && Math.abs(radOf(p) - radiusAt(w, z)) <= tolR; };

  // The flat faces that meet the wall: square to the axis, round an end, the whole outline there.
  const plans = [];
  for (let i = 0; i < faces.length; i++) {
    if (i === fi) continue;
    const g = faces[i], rings = ringsOf(g);
    const mark = rings.map((ring) => ring.map(onWall));
    if (!mark.some((m) => m.some(Boolean))) continue;
    const own = surfacePlane(g.srf, tols.tolP);
    if (!own || Math.abs(dot(own.normal, w.a)) < 1 - 1e-9 || !g.trimLoop) return refuse('slanted', 'only flat faces square to its axis can meet this wall', { face: i });
    if (mark.some((m) => m.some(Boolean) && !m.every(Boolean))) return refuse('corner', 'a flat face meets only part of this wall', { face: i });
    const z = zOf(rings.find((_, r) => mark[r][0])[0]);
    const end = Math.abs(z) <= tolR ? 0 : Math.abs(z - w.h) <= tolR ? 1 : -1;
    if (end < 0 || (end === 0 ? w.r0 : w.r1) <= tolR) return refuse('slanted', 'a face meets this wall away from its ends', { face: i });
    plans.push({ index: i, kind: 'loop', mark, plane: own, end });
  }

  // Which way is out: a point just off the wall one way is inside the solid, the other way outside.
  const samples = interiorSamples(face);
  if (!samples.length) return refuse('orient', 'the face is too small to measure');
  const wide = samples.slice().sort((p, q) => radOf(q) - radOf(p)).slice(0, 5);
  const probe = unit([0.5731, 0.3917, 0.7219]), eps = 2e-3 * size;
  const radial = (p) => { const f = add(w.a0, scale(w.a, zOf(p))); return unit(sub(p, f)); };
  let outer = 0, inner = 0;
  for (const p of wide) {
    const q = add(p, scale(radial(p), eps)), o = rayHits(triangles, q, probe, tolT, true) % 2;
    const b = rayHits(triangles, sub(p, scale(radial(p), eps)), probe, tolT, true) % 2;
    if (o === 0 && b === 1) outer++; else if (o === 1 && b === 0) inner++;
  }
  if (outer === inner) return refuse('orient', 'which side of the face is outside could not be told');
  w.sign = outer > inner ? 1 : -1;
  const p0 = wide[0], normal = scale(unit(sub(radial(p0), scale(w.a, w.k))), w.sign);

  // How far it can go: a wall closing in stops where a section of it vanishes; rays along the
  // normal from the wall stop at any other face (the wall's own triangles are left out).
  const ends = [w.r0, w.r1].filter((r) => r > tolR);
  const shrink = Math.min(...ends) / Math.sqrt(1 + w.k * w.k);
  const rayTris = triangles.filter((t) => !t.every(onWall));
  const nearest = (sgn) => { let best = null; for (const p of samples) { const nn = scale(unit(sub(radial(p), scale(w.a, w.k))), w.sign * sgn); const t = rayHits(rayTris, p, nn, tolT, false); if (t !== null && (best === null || t < best)) best = t; } return best; };
  const lim = (a, b) => (a === null ? b : b === null ? a : Math.min(a, b));
  const inward = lim(nearest(-1), w.sign > 0 ? shrink : null), outward = lim(nearest(1), w.sign < 0 ? shrink : null);
  const area = Math.PI * (w.r0 + w.r1) * Math.sqrt(w.h * w.h + (w.r1 - w.r0) ** 2);
  return { ok: true, group: [fi], normal, point: p0, samples: samples.length, plans, inward, outward, area, size, slanted: false, nb: [], tolP: tols.tolP, plane: null, wall: w };
}

function buildWall(faces, an, distance) {
  const w = an.wall, e = wallAfter(w, distance), next = faces.slice();
  const fi = an.group[0], g = faces[fi];
  const zOf = (p) => dot(sub(p, w.a0), w.a);
  const foot = (p) => add(w.a0, scale(w.a, zOf(p)));
  const apexTol = 1e-9 * an.size;
  // Every control point moves in its own section: scaled about the axis, or put at the new apex.
  const net = g.srf.ctrlNet.map((row) => row.map((p) => {
    const z = zOf(p), r = radiusAt(w, z);
    if (Math.abs(r) <= apexTol) {
      const zz = Math.abs(z) <= apexTol ? e.z0 : e.z1, q = add(w.a0, scale(w.a, zz));
      return [q[0], q[1], q[2], ...p.slice(3)];
    }
    const f = foot(p), q = add(f, scale(sub(p, f), (r + e.delta) / r));
    return [q[0], q[1], q[2], ...p.slice(3)];
  }));
  next[fi] = { ...g, srf: { ...g.srf, ctrlNet: net } };
  for (const plan of an.plans) {
    const c = faces[plan.index], loops = [c.trimLoop, ...(c.trimHoles || [])];
    const re = plan.end === 0 ? e.r0 / w.r0 : e.r1 / w.r1;
    const pts = loops.map((loop, r) => loop.map(([u, v], k) => {
      const p = surfacePoint(c.srf, u, v);
      if (!plan.mark[r][k]) return p;
      const f = foot(p);
      return add(f, scale(sub(p, f), re));
    }));
    const all = patchOver(c.srf, plan.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[plan.index] = { ...c, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  return { ok: true, faces: next };
}

// ---- a round between flat faces: part of a cylinder

const TAU = 2 * Math.PI;
const wrapPi = (x) => { let y = x % TAU; if (y > Math.PI) y -= TAU; if (y <= -Math.PI) y += TAU; return y; };
const turnFrom = (ang, lo) => { let t = (ang - lo) % TAU; if (t < 0) t += TAU; return t; };
const clampUnit = (x) => Math.max(-1, Math.min(1, x));
// Where a point stands round the band's axis, and the point at a height, angle and radius.
const bandPolar = (b, p) => {
  const q = sub(p, b.c), z = dot(q, b.a), rel = sub(q, scale(b.a, z));
  return { z, rad: length(rel), ang: Math.atan2(dot(rel, b.e2), dot(rel, b.e1)) };
};
const bandPoint = (b, ang, rad, z) => add(add(b.c, scale(b.a, z)), add(scale(b.e1, rad * Math.cos(ang)), scale(b.e2, rad * Math.sin(ang))));

function axisFrame(a) {
  const t = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], e1 = unit(sub(t, scale(a, dot(t, a))));
  return { e1, e2: cross(a, e1) };
}

/**
 * A face that is part of a cylinder wall between two straight edges along the axis and two arcs
 * square to it: { c, a, e1, e2, r, lo, hi, z0, z1, sgn } with `c` on the axis, `e1`, `e2`, `a` a
 * right-handed frame, the arc running from angle `lo` to `hi` (less than a turn) and the
 * straight side from height `z0` to `z1`; `sgn` is +1 where Su x Sv looks away from the axis.
 * A trim must be the whole of a rectangle of the domain; with `mitred` it may be any outline, and
 * the frame and extents are those of the rectangle round it. null for anything else.
 */
function bandOf(face, size, mitred = false) {
  const { srf } = face, cyl = surfaceCylinder(srf, 1e-9 * Math.max(1, size));
  if (!cyl) return null;
  let [u0, u1, v0, v1] = domainOf(srf);
  if (face.trimLoop) {
    if ((face.trimHoles || []).length) return null;
    const us = face.trimLoop.map((q) => q[0]), vs = face.trimLoop.map((q) => q[1]);
    const a0 = Math.min(...us), a1 = Math.max(...us), b0 = Math.min(...vs), b1 = Math.max(...vs);
    if (!mitred && face.trimLoop.some(([u, v]) => (Math.abs(u - a0) > 1e-9 && Math.abs(u - a1) > 1e-9) || (Math.abs(v - b0) > 1e-9 && Math.abs(v - b1) > 1e-9))) return null;
    if (!(a1 - a0 > 1e-9) || !(b1 - b0 > 1e-9)) return null;
    [u0, u1, v0, v1] = [a0, a1, b0, b1];
  }
  const a = cyl.dir, { e1, e2 } = axisFrame(a), b = { c: cyl.point, a, e1, e2, r: cyl.radius, sgn: cyl.sign };
  const N = 32, at = (u, v) => surfacePoint(srf, u, v);
  // The angle round the axis along the middle of each parameter direction, unwrapped as it goes.
  const trace = (byU) => {
    const out = []; let prev = null, off = 0;
    for (let i = 0; i <= N; i++) {
      const t = i / N, q = bandPolar(b, byU ? at(u0 + (u1 - u0) * t, (v0 + v1) / 2) : at((u0 + u1) / 2, v0 + (v1 - v0) * t));
      let ang = q.ang + off;
      if (prev !== null) { while (ang - prev > Math.PI) { ang -= TAU; off -= TAU; } while (ang - prev < -Math.PI) { ang += TAU; off += TAU; } }
      prev = ang; out.push({ ...q, ang });
    }
    return out;
  };
  const tu = trace(true), tv = trace(false), spread = (s) => Math.max(...s.map((q) => q.ang)) - Math.min(...s.map((q) => q.ang));
  const su = spread(tu), sv = spread(tv), tol = 1e-9 * Math.max(1, size);
  if (Math.min(su, sv) > 1e-9 || Math.max(su, sv) < 1e-6 || Math.max(su, sv) > TAU - 1e-6) return null;
  const arc = su > sv ? tu : tv, line = su > sv ? tv : tu;
  if (arc.some((q) => Math.abs(q.rad - b.r) > Math.max(tol, b.r * 1e-9) || Math.abs(q.z - arc[0].z) > tol) || line.some((q) => Math.abs(q.rad - b.r) > Math.max(tol, b.r * 1e-9))) return null;
  const zs = line.map((q) => q.z), z0 = Math.min(...zs), z1 = Math.max(...zs);
  if (!(z1 - z0 > 1e-9 * size)) return null;
  return { ...b, lo: Math.min(...arc.map((q) => q.ang)), hi: Math.max(...arc.map((q) => q.ang)), z0, z1 };
}

// The axis of a band as a wall's axis (a0, a, k), for naming it by a point and the normal there.
function bandAxis(face, size) {
  const b = bandOf(face, size);
  return b ? { a0: b.c, a: b.a, k: 0 } : null;
}

// Where the circle of radius R meets one flat face's plane, as an angle round the axis, or null
// where it does not (|h| >= R). `side` holds the plane's normal angle `nu` and offset `h` from the
// axis, the angle `phi` of the edge it holds, and `sign`, which of the two crossings is the edge's.
function sideAngle(side, R) {
  const q = side.h / R;
  if (!(Math.abs(q) < 1 - 1e-12)) return null;
  return side.phi + wrapPi(side.nu + side.sign * Math.acos(q) - side.phi);
}
function bandEnds(b, R) {
  const lo = sideAngle(b.sides[0], R), hi = sideAngle(b.sides[1], R);
  return lo === null || hi === null || !(hi - lo > 1e-12) ? null : { lo, hi };
}

function analyzeBand(faces, triangles, fi, tols, b0) {
  const { size, tolR, tolT, tolP } = tols;
  const b = { ...b0 }, face = faces[fi], span = b.hi - b.lo, dAng = tolR / b.r;
  const onBand = (p) => {
    const q = bandPolar(b, p);
    if (q.z < b.z0 - tolR || q.z > b.z1 + tolR || Math.abs(q.rad - b.r) > tolR) return false;
    const t = turnFrom(q.ang, b.lo);
    return t <= span + dAng || t >= TAU - dAng;
  };
  // The flat faces that meet it: one along each straight edge (parallel to the axis), and the
  // ones that close the ends (square to the axis), each with its outline points on the band.
  const edges = [null, null], caps = [];
  for (let i = 0; i < faces.length; i++) {
    if (i === fi) continue;
    const g = faces[i], rings = ringsOf(g), mark = rings.map((ring) => ring.map(onBand));
    if (!mark.some((m) => m.some(Boolean))) continue;
    const own = surfacePlane(g.srf, tolP);
    if (!own) {
      if (bandOf(g, size) || sphereOf(g, size)) return refuse('slanted', 'a round between rounded corners has no exact way to grow; push a flat face, or fillet again with a new radius', { face: i });
      return refuse('slanted', 'a curved face meets the round; push a flat face, or the curved one', { face: i });
    }
    const turn = Math.abs(dot(own.normal, b.a)), hits = rings.flatMap((ring, r) => ring.filter((_, k) => mark[r][k]));
    if (turn > 1 - 1e-9) {
      const zs = hits.map((p) => bandPolar(b, p).z);
      if (!zs.every((z) => Math.abs(z - b.z0) <= tolR) && !zs.every((z) => Math.abs(z - b.z1) <= tolR)) return refuse('slanted', 'a flat face meets the round away from its ends', { face: i });
      caps.push({ index: i, mark, plane: own });
    } else if (turn < 1e-9) {
      const at = hits.map((p) => turnFrom(bandPolar(b, p).ang, b.lo));
      const end = at.every((t) => t <= dAng || t >= TAU - dAng) ? 0 : at.every((t) => Math.abs(t - span) <= dAng) ? 1 : -1;
      if (end < 0) return refuse('slanted', 'a flat face meets the round away from its edges', { face: i });
      if (edges[end]) return refuse('slanted', 'two flat faces meet one edge of the round', { face: i });
      edges[end] = { index: i, mark, plane: own };
    } else return refuse('slanted', 'only flat faces square or parallel to its axis can meet the round', { face: i });
  }
  if (!edges[0] || !edges[1]) return refuse('slanted', 'the round needs a flat face along each edge; push a flat face instead');
  b.sides = edges.map((s, k) => {
    const n = unit([dot(s.plane.normal, b.e1), dot(s.plane.normal, b.e2), 0]), nu = Math.atan2(n[1], n[0]);
    const h = dot(s.plane.normal, sub(s.plane.point, b.c)), phi = k === 0 ? b.lo : b.hi, q = h / b.r;
    // a plane tangent to the round: the crossing that moves toward the middle of the arc as the radius grows
    let sign = (k === 0 ? 1 : -1) * (h < 0 ? -1 : 1);
    if (Math.abs(q) <= 1 - 1e-9) {
      const d = wrapPi(phi - nu);
      if (Math.abs(Math.abs(d) - Math.acos(clampUnit(q))) > 1e-6) return null;
      sign = d > 0 ? 1 : -1;
    }
    return { nu, h, phi, sign, dir: [-n[1], n[0]] };
  });
  if (b.sides.some((s) => !s)) return refuse('slanted', 'a flat face does not meet the round along its edge', { face: edges[0].index });

  // Which way is out: a point just off the band one way is inside the solid, the other way outside.
  const samples = interiorSamples(face);
  if (!samples.length) return refuse('orient', 'the face is too small to measure');
  const radial = (p) => { const q = sub(p, b.c); return unit(sub(q, scale(b.a, dot(q, b.a)))); };
  const probe = unit([0.5731, 0.3917, 0.7219]), eps = 2e-3 * size;
  let outer = 0, inner = 0;
  for (const p of samples.slice(0, 5)) {
    const o = rayHits(triangles, add(p, scale(radial(p), eps)), probe, tolT, true) % 2, n = rayHits(triangles, sub(p, scale(radial(p), eps)), probe, tolT, true) % 2;
    if (o === 0 && n === 1) outer++; else if (o === 1 && n === 0) inner++;
  }
  if (outer === inner) return refuse('orient', 'which side of the face is outside could not be told');
  b.sigma = outer > inner ? 1 : -1;
  const point = samples[Math.floor(samples.length / 2)], normal = scale(radial(point), b.sigma);

  // How far the radius can change each way before the circle stops cutting a span between the two
  // planes, and how far rays along the normal go before another face.
  const okAt = (R) => R > 1e-9 * size && bandEnds(b, R) !== null;
  const reach = (up) => {
    let last = b.r;
    for (let k = 1; k <= 1200; k++) {
      const R = b.r * (up ? 1.01 ** k : 0.99 ** k);
      if (!okAt(R)) { let good = last, bad = R; for (let j = 0; j < 80; j++) { const m = (good + bad) / 2; if (okAt(m)) good = m; else bad = m; } return Math.abs(good - b.r); }
      last = R;
    }
    return up ? null : b.r;
  };
  const grows = okAt(b.r * (1 + 1e-6)), shrinks = okAt(b.r * (1 - 1e-6));
  const grow = grows ? reach(true) : null, shrink = shrinks ? reach(false) : null;
  const rayTris = triangles.filter((t) => !t.every(onBand));
  const nearest = (sgn) => { let best = null; for (const p of samples) { const t = rayHits(rayTris, p, scale(radial(p), b.sigma * sgn), tolT, false); if (t !== null && (best === null || t < best)) best = t; } return best; };
  const lim = (x, y) => (x === null ? y : y === null ? x : Math.min(x, y));
  // A face moved out (distance > 0) grows the radius when the normal looks away from the axis.
  const outward = lim(nearest(1), b.sigma > 0 ? grow : shrink), inward = lim(nearest(-1), b.sigma > 0 ? shrink : grow);
  return { ok: true, group: [fi], normal, point, samples: samples.length, plans: [], inward, outward, area: span * b.r * (b.z1 - b.z0), size, slanted: false, nb: [], tolP, plane: null,
    band: { ...b, edges, caps } };
}

// The radius after moving `distance` along the outward normal.
const bandRadius = (b, distance) => b.r + b.sigma * distance;

// The solid's section changes where the round's outline does: each plane's line is lengthened or
// shortened from the old edge to the new, and the arc is another. The area is half the integral
// of x dy - y dx round the outline, the axis being the origin; an arc of radius R over an angle
// D adds R^2 D / 2, and a straight piece from Q to X adds the cross product of Q and X over 2,
// with Q a point further along the same plane so that only the ends differ.
function bandVolumeChange(b, distance) {
  const R = bandRadius(b, distance), e = R > 0 ? bandEnds(b, R) : null;
  if (!e) return null;
  const at = (ang, rad) => [rad * Math.cos(ang), rad * Math.sin(ang)], cr = (p, q) => p[0] * q[1] - p[1] * q[0];
  let dI = 0.5 * R * R * (e.hi - e.lo) - 0.5 * b.r * b.r * (b.hi - b.lo);
  for (const [k, from, to] of [[0, b.lo, e.lo], [1, b.hi, e.hi]]) {
    const s = b.sides[k], T = at(from, b.r), A = at(to, R), Q = [T[0] + s.dir[0], T[1] + s.dir[1]];
    dI += (k === 0 ? 0.5 : -0.5) * (cr(Q, A) - cr(Q, T));
  }
  return b.sigma * (b.z1 - b.z0) * dI;
}

// One rational arc of radius R about the band's axis from angle lo to hi, swept straight along the axis
// from height z0 to z1, facing the way the band did.
function bandSurface(b, R, lo, hi, z0, z1) {
  const n = Math.max(1, Math.ceil((hi - lo) / (Math.PI / 2) - 1e-9)), d = (hi - lo) / n, half = Math.cos(d / 2);
  const rowAt = (ang, rad, w) => [z0, z1].map((z) => { const q = bandPoint(b, ang, rad, z); return [q[0], q[1], q[2], w]; });
  const rows = [rowAt(lo, R, 1)];
  for (let k = 0; k < n; k++) { rows.push(rowAt(lo + (k + 0.5) * d, R / half, half)); rows.push(rowAt(lo + (k + 1) * d, R, 1)); }
  const knotsU = [0, 0, 0]; for (let k = 1; k < n; k++) knotsU.push(k, k); knotsU.push(n, n, n);
  return { degU: 2, degV: 1, knotsU, knotsV: [0, 0, 1, 1], ctrlNet: b.sgn > 0 ? rows : rows.map((r) => r.slice().reverse()) };
}

function buildBand(faces, an, distance) {
  const b = an.band, R = bandRadius(b, distance), next = faces.slice(), fi = an.group[0], g = faces[fi];
  const e = R > 0 ? bandEnds(b, R) : null;
  if (!e) return refuse('curved', R < b.r ? 'a round pulled in leaves its flat faces behind; push it the other way, or change its radius' : 'the round would not meet its flat faces; go out by less');
  // Every outline point on the round goes to the same place along the new arc.
  const span = b.hi - b.lo;
  const moved = (p) => {
    const q = bandPolar(b, p), t = turnFrom(q.ang, b.lo), u = (t > TAU - 1e-6 ? 0 : t) / span;
    return bandPoint(b, e.lo + u * (e.hi - e.lo), R, q.z);
  };
  next[fi] = { ...g, srf: bandSurface(b, R, e.lo, e.hi, b.z0, b.z1), trimLoop: null, trimHoles: [] };
  for (const plan of [...b.edges, ...b.caps]) {
    const c = faces[plan.index], pts = ringsOf(c).map((ring, r) => ring.map((p, k) => (plan.mark[r][k] ? moved(p) : p)));
    const all = patchOver(c.srf, plan.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[plan.index] = { ...c, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  return { ok: true, faces: next };
}

// ---- a sphere

// Gauss-Legendre nodes and weights on 0..1, twelve points: a sphere's rational integrand needs more than five.
const GL = (() => {
  const n = 12, xs = [], ws = [];
  for (let i = 0; i < n; i++) {
    let x = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), dp = 1;
    for (let it = 0; it < 100; it++) {
      let p0 = 1, p1 = x;
      for (let k = 2; k <= n; k++) { const p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
      dp = n * (x * p1 - p0) / (x * x - 1);
      const dx = p1 / dp; x -= dx;
      if (Math.abs(dx) < 1e-16) break;
    }
    xs.push((1 - x) / 2); ws.push(1 / ((1 - x * x) * dp * dp));
  }
  return { xs, ws };
})();

/** The sphere a face lies on, { c, r }, or null: a least-squares fit to a grid of the surface that every sample must meet. */
function sphereOf(face, size) {
  const { srf } = face, [u0, u1, v0, v1] = domainOf(srf), pts = [];
  for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) pts.push(surfacePoint(srf, u0 + (u1 - u0) * (i + 0.5) / 9, v0 + (v1 - v0) * (j + 0.5) / 9));
  // |p|^2 = 2 p.c + k, k = r^2 - |c|^2: four unknowns, normal equations by elimination.
  const m = Array.from({ length: 4 }, () => new Array(5).fill(0));
  for (const p of pts) { const row = [2 * p[0], 2 * p[1], 2 * p[2], 1, dot(p, p)]; for (let i = 0; i < 4; i++) for (let j = 0; j < 5; j++) m[i][j] += row[i] * row[j]; }
  for (let i = 0; i < 4; i++) {
    let piv = i; for (let k = i + 1; k < 4; k++) if (Math.abs(m[k][i]) > Math.abs(m[piv][i])) piv = k;
    if (!(Math.abs(m[piv][i]) > 1e-12 * (1 + Math.abs(m[0][0])))) return null;
    [m[i], m[piv]] = [m[piv], m[i]];
    for (let k = 0; k < 4; k++) if (k !== i) { const f = m[k][i] / m[i][i]; for (let j = i; j < 5; j++) m[k][j] -= f * m[i][j]; }
  }
  const c = [m[0][4] / m[0][0], m[1][4] / m[1][1], m[2][4] / m[2][2]], r2 = m[3][4] / m[3][3] + dot(c, c);
  if (!(r2 > 0)) return null;
  const r = Math.sqrt(r2);
  if (!(r > 1e-9 * size) || pts.some((p) => Math.abs(length(sub(p, c)) - r) > 1e-9 * Math.max(1, size))) return null;
  return { c, r };
}

// The volume of the cone from `c` over a face on a sphere about `c`, a third of the integral of P . N
// over the trimmed region (Green, knot span by knot span, twelve Gauss points each).
function sectorVolume(face, c) {
  const { srf } = face, ku = [...new Set(srf.knotsU)].sort((x, y) => x - y), kv = [...new Set(srf.knotsV)].sort((x, y) => x - y);
  const domain = [[ku[0], kv[0]], [ku[ku.length - 1], kv[0]], [ku[ku.length - 1], kv[kv.length - 1]], [ku[0], kv[kv.length - 1]]];
  const wind = (l) => { let s = 0; for (let i = 0; i < l.length; i++) { const p = l[i], q = l[(i + 1) % l.length]; s += p[0] * q[1] - q[0] * p[1]; } return s; };
  const loops = [face.trimLoop || domain, ...(face.trimHoles || [])].map((l, i) => ((wind(l) > 0) === (i === 0) ? l : l.slice().reverse()));
  const along = (u, v) => {
    let s = 0;
    for (let k = 0; k + 1 < ku.length && ku[k] < u; k++) {
      const a = ku[k], w = Math.min(ku[k + 1], u) - a;
      for (let g = 0; g < GL.xs.length; g++) { const e = surfacePointAndPartials(srf, a + w * GL.xs[g], v); s += w * GL.ws[g] * dot(sub(e.point, c), cross(e.su, e.sv)) / 3; }
    }
    return s;
  };
  let volume = 0;
  for (const loop of loops) for (let i = 0; i < loop.length; i++) {
    const p = loop[i], q = loop[(i + 1) % loop.length], dv = q[1] - p[1];
    if (Math.abs(dv) < 1e-14 || (p[0] <= ku[0] && q[0] <= ku[0])) continue;
    const du = q[0] - p[0], cuts = [0, 1];
    for (const k of kv) { const t = (k - p[1]) / dv; if (t > 1e-9 && t < 1 - 1e-9) cuts.push(t); }
    if (Math.abs(du) > 1e-14) for (const k of ku) { const t = (k - p[0]) / du; if (t > 1e-9 && t < 1 - 1e-9) cuts.push(t); }
    cuts.sort((x, y) => x - y);
    for (let k = 0; k + 1 < cuts.length; k++) {
      const t0 = cuts[k], w = cuts[k + 1] - t0;
      for (let g = 0; g < GL.xs.length; g++) { const t = t0 + w * GL.xs[g]; volume += dv * w * GL.ws[g] * along(p[0] + du * t, Math.max(kv[0], Math.min(kv[kv.length - 1], p[1] + dv * t))); }
    }
  }
  return Math.abs(volume);
}

function analyzeSphere(faces, triangles, fi, tols, ball) {
  const { size, tolR, tolT, tolP } = tols, { c, r } = ball, face = faces[fi];
  const onBall = (p) => Math.abs(length(sub(p, c)) - r) <= tolR;
  const plans = [];
  for (let i = 0; i < faces.length; i++) {
    if (i === fi) continue;
    const g = faces[i], rings = ringsOf(g), mark = rings.map((ring) => ring.map(onBall));
    if (!mark.some((m) => m.some(Boolean))) continue;
    const own = surfacePlane(g.srf, tolP);
    if (!own) {
      if (bandOf(g, size)) return refuse('slanted', 'a rounded corner has no exact way to grow; push a flat face, or fillet again with a new radius', { face: i });
      return refuse('slanted', 'a curved face meets this sphere; push the flat faces, or the whole sphere', { face: i });
    }
    if (Math.abs(Math.abs(dot(sub(c, own.point), own.normal)) - r) <= tolR) return refuse('slanted', 'a rounded corner has no exact way to grow; push a flat face, or fillet again with a new radius', { face: i });
    if (Math.abs(dot(sub(c, own.point), own.normal)) > tolR) return refuse('slanted', 'a flat face that misses the sphere\'s center meets it; push that flat face', { face: i });
    if (mark.flat().filter(Boolean).length < 2) return refuse('corner', 'a face meets this one at a corner only', { face: i });
    plans.push({ index: i, mark, plane: own });
  }
  // Which way is out: a point just off the sphere one way is inside the solid, the other way outside.
  const samples = interiorSamples(face);
  if (!samples.length) return refuse('orient', 'the face is too small to measure');
  const radial = (p) => unit(sub(p, c)), probe = unit([0.5731, 0.3917, 0.7219]), eps = 2e-3 * size;
  let outer = 0, inner = 0;
  for (const p of samples.slice(0, 5)) {
    const o = rayHits(triangles, add(p, scale(radial(p), eps)), probe, tolT, true) % 2, n = rayHits(triangles, sub(p, scale(radial(p), eps)), probe, tolT, true) % 2;
    if (o === 0 && n === 1) outer++; else if (o === 1 && n === 0) inner++;
  }
  if (outer === inner) return refuse('orient', 'which side of the face is outside could not be told');
  const sigma = outer > inner ? 1 : -1, point = samples[Math.floor(samples.length / 2)], normal = scale(radial(point), sigma);
  const rayTris = triangles.filter((t) => !t.every(onBall));
  const nearest = (sgn) => { let best = null; for (const p of samples) { const t = rayHits(rayTris, p, scale(radial(p), sigma * sgn), tolT, false); if (t !== null && (best === null || t < best)) best = t; } return best; };
  const lim = (x, y) => (x === null ? y : y === null ? x : Math.min(x, y));
  const inward = lim(nearest(-1), sigma > 0 ? r : null), outward = lim(nearest(1), sigma < 0 ? r : null);
  const sector = sectorVolume(face, c);
  return { ok: true, group: [fi], normal, point, samples: samples.length, plans: [], inward, outward, area: 3 * sector / r, size, slanted: false, nb: [], tolP, plane: null,
    ball: { c, r, sigma, sector, flats: plans } };
}

const sphereRadius = (s, distance) => s.r + s.sigma * distance;

// The part of the ball between the sphere and its centre, cut by planes through the centre, is a
// sector of volume sector * (R / r)^3; the solid gains or loses what lies between the two radii.
function sphereVolumeChange(s, distance) {
  const R = sphereRadius(s, distance);
  return s.sigma * s.sector * ((R / s.r) ** 3 - 1);
}

function buildSphere(faces, an, distance) {
  const s = an.ball, R = sphereRadius(s, distance), f = R / s.r, next = faces.slice(), fi = an.group[0], g = faces[fi];
  const grow = (p) => add(s.c, scale(sub(p, s.c), f));
  next[fi] = { ...g, srf: { ...g.srf, ctrlNet: g.srf.ctrlNet.map((row) => row.map((p) => { const q = grow(p); return [q[0], q[1], q[2], ...p.slice(3)]; })) } };
  for (const plan of s.flats) {
    const c = faces[plan.index], pts = ringsOf(c).map((ring, r) => ring.map((p, k) => (plan.mark[r][k] ? grow(p) : p)));
    const all = patchOver(c.srf, plan.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[plan.index] = { ...c, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  return { ok: true, faces: next };
}

// ---- a flat face whose edges are rounded

// The faces that move with a flat face F when every neighbour is a round tangent to it: the rounds along
// its edges (cylinder bands with the axis square to the push) and the sphere pieces at their ends touch
// F's plane, so they translate with it. What meets them beyond is ruled along the push and stretches: a
// flat face square to F has the outline points on the moving faces slid with them, and a band whose axis
// lies along the push, mitred or not, has the outline points on the moving faces slid with them. The solid's section
// across the stretching faces does not change, so the volume changes by distance * section area.
// null where the neighbours are not of that kind.
function analyzeRounded(faces, triangles, fi, c) {
  const { plane, out: n, samples, size, tolP, tolR, tolT } = c, tolM = 1e-4 * size, hF = dot(plane.point, n);
  const planes = faces.map((f, i) => (i === fi ? plane : surfacePlane(f.srf, tolP)));
  const rings = faces.map((f) => ringsOf(f));
  const touches = (i, set) => rings[i][0].some((p) => set.some((j) => distToRings(p, rings[j]) <= tolR));
  const top = (i) => Math.max(...rings[i].flat().map((p) => dot(p, n)), ...interiorSamples(faces[i]).map((p) => dot(p, n)));
  const kinds = new Map();
  const kindOf = (i) => {
    if (!kinds.has(i)) {
      let k = null;
      const b = bandOf(faces[i], size, true);
      if (b) k = { band: b, along: Math.abs(dot(b.a, n)) > 1 - 1e-9, across: Math.abs(dot(b.a, n)) < 1e-9 };
      else { const ball = sphereOf(faces[i], size); if (ball) k = { ball }; }
      kinds.set(i, k);
    }
    return kinds.get(i);
  };

  // The rounds and sphere pieces that touch F's plane and each other, from F outward.
  const moving = [];
  for (let grew = true; grew;) {
    grew = false;
    for (let i = 0; i < faces.length; i++) {
      if (i === fi || planes[i] || moving.includes(i)) continue;
      const k = kindOf(i);
      if (!k || k.along || (k.band && !k.across)) continue;
      if (Math.abs(top(i) - hF) > tolR || !touches(i, [fi, ...moving])) continue;
      moving.push(i); grew = true;
    }
  }
  if (!moving.length) return null;

  const onMoving = (p) => {
    if (Math.abs(dot(sub(p, plane.point), n)) <= tolM && distToRings(p, rings[fi]) <= tolR) return true;
    for (const j of moving) {
      const k = kindOf(j);
      if (k.band) {
        const b = k.band, q = bandPolar(b, p), t = turnFrom(q.ang, b.lo);
        if (q.z >= b.z0 - tolM && q.z <= b.z1 + tolM && Math.abs(q.rad - b.r) <= tolM && (t <= b.hi - b.lo + tolM / b.r || t >= TAU - tolM / b.r)) return true;
      } else if (distToRings(p, rings[j]) <= tolM) return true;
    }
    return false;
  };

  // What stretches: every other face that touches the moving ones.
  const w1 = axisFrame(n).e1, w2 = cross(n, w1), flat2 = (p) => [dot(p, w1), dot(p, w2)];
  const flats = [], bands = [], pieces = [], reachIn = [];
  for (let i = 0; i < faces.length; i++) {
    if (i === fi || moving.includes(i) || !touches(i, [fi, ...moving])) continue;
    const g = faces[i];
    if (planes[i]) {
      if (Math.abs(dot(planes[i].normal, n)) > 1e-9) return null;
      const mark = rings[i].map((ring) => ring.map(onMoving)), hit = rings[i].flatMap((ring, r) => ring.filter((_, k) => mark[r][k]));
      if (hit.length < 2) return null;
      reachIn.push(...rings[i].flatMap((ring, r) => runReach(ring, mark[r], n, tolR)).filter((h) => h < 0).map((h) => -h));
      const t = unit(cross(n, planes[i].normal)), at = hit.map((p) => dot(p, t)), lo = hit[at.indexOf(Math.min(...at))], hi = hit[at.indexOf(Math.max(...at))];
      pieces.push({ A: flat2(lo), B: flat2(hi), delta: 0, c: [0, 0] });
      flats.push({ index: i, mark, plane: planes[i] });
      continue;
    }
    const k = kindOf(i);
    if (!k || !k.band || !k.along) return null;
    const b = k.band, g3 = loopsOf(g).map((loop) => loop.map(([u, v]) => surfacePoint(g.srf, u, v)));
    const mark = g3.map((ring) => ring.map(onMoving)), sw = sweptOf(g.srf, n, size);
    if (!sw || mark.flat().filter(Boolean).length < 2) return null;
    const run = g3.flatMap((ring, r) => runReach(ring, mark[r], n, tolR));
    if (!run.length || run.some((h) => h > 0)) return null;
    reachIn.push(...run.map((h) => -h));
    const A = bandPoint(b, b.lo, b.r, b.z0), B = bandPoint(b, b.hi, b.r, b.z0);
    pieces.push({ A: flat2(A), B: flat2(B), delta: (dot(b.a, n) > 0 ? 1 : -1) * (b.hi - b.lo), c: flat2(bandPoint(b, 0, 0, b.z0)) });
    bands.push({ index: i, mark, sw });
  }
  if (!flats.length && !bands.length) return null;

  // The section round the stretching faces, chained end to end, as the area enclosed (Green's theorem, an arc
  // of radius r over a signed angle D from P to Q adds c x (Q - P) / 2 + r^2 D / 2).
  const cr = (p, q) => p[0] * q[1] - p[1] * q[0], d2 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const left = pieces.slice(), first = left.shift();
  let cur = first.B, area = 0;
  const arcArea = (pc, from, to, D) => (D === 0 ? cr(from, to) / 2 : (cr(pc.c, [to[0] - from[0], to[1] - from[1]]) + pc.r2 * D) / 2);
  for (const pc of pieces) pc.r2 = pc.delta === 0 ? 0 : d2(pc.A, pc.c) ** 2;
  area += arcArea(first, first.A, first.B, first.delta);
  while (left.length) {
    const at = left.findIndex((pc) => d2(pc.A, cur) <= tolR || d2(pc.B, cur) <= tolR);
    if (at < 0) return null;
    const pc = left.splice(at, 1)[0], fwd = d2(pc.A, cur) <= tolR;
    area += arcArea(pc, fwd ? pc.A : pc.B, fwd ? pc.B : pc.A, fwd ? pc.delta : -pc.delta);
    cur = fwd ? pc.B : pc.A;
  }
  if (d2(cur, first.A) > tolR) return null;
  area = Math.abs(area);

  const rayTris = triangles;
  const nearest = (d) => { let best = null; for (const p of samples) { const t = rayHits(rayTris, p, d, tolT, false); if (t !== null && (best === null || t < best)) best = t; } return best; };
  const inRay = nearest(scale(n, -1)), inward = Math.min(...reachIn, inRay === null ? Infinity : inRay);
  const outward = nearest(n);
  return { ok: true, group: [fi], normal: n, point: samples[0], samples: samples.length, plans: [], inward, outward, rayIn: inRay, rayOut: outward, area: newellArea(rings[fi][0]), size, slanted: false, nb: [], tolP, plane,
    rounded: { moving, flats, bands, section: area } };
}

function buildRounded(faces, an, distance) {
  const r = an.rounded, mv = scale(an.normal, distance), next = faces.slice();
  for (const i of [an.group[0], ...r.moving]) next[i] = { ...faces[i], srf: translateSrf(faces[i].srf, mv) };
  for (const s of r.flats) {
    const g = faces[s.index], pts = ringsOf(g).map((ring, k) => slideOutline(ring, s.mark[k], mv, an.normal, distance, 1e-4 * an.size));
    const all = patchOver(g.srf, s.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[s.index] = { ...g, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  for (const v of r.bands) next[v.index] = stretchSwept(faces[v.index], v.sw, v.mark, an.normal, distance, 1e-4 * an.size);
  return { ok: true, faces: next };
}

// ---- a flat end of a cone or frustum pushed along its axis

// The end the face is, and how the wall follows: moving the end by `distance` along the axis
// puts it on a circle of radius r + k * (shift along the axis) on the same slope.
function analyzeConeEnd(faces, fi, c) {
  const { cone, plane, out, samples, size, tolR } = c, w = cone.w;
  const zc = dot(sub(plane.point, w.a0), w.a);
  const end = Math.abs(zc) <= tolR ? 0 : Math.abs(zc - w.h) <= tolR ? 1 : -1;
  if (end < 0) return refuse('slanted', 'the flat face is not at an end of the cone wall', { face: cone.index });
  const along = dot(out, w.a), re = end === 0 ? w.r0 : w.r1;
  if (!(re > tolR)) return refuse('slanted', 'the flat face is not at an end of the cone wall', { face: cone.index });
  // Where the end circle shrinks to a point, and where the cone would be flat.
  const rate = w.k * along;                 // radius gained per unit moved out
  const outward = rate < 0 ? re / -rate : null, inward = rate > 0 ? Math.min(w.h, re / rate) : w.h;
  const e = { w, end, along, re, rate, plane, out };
  const faceArea = newellArea(ringsOf(faces[fi])[0]);
  return { ok: true, group: [fi], normal: out, point: samples[0], samples: samples.length, plans: [], inward, outward, area: faceArea, size, slanted: false, nb: [], tolP: c.tolP, plane, coneEnd: { ...e, index: cone.index } };
}

function coneEndAfter(e, distance) {
  const dz = e.along * distance, rr = e.re + e.rate * distance;
  const h = e.w.h + distance;
  const r0 = e.end === 0 ? rr : e.w.r0, r1 = e.end === 1 ? rr : e.w.r1;
  return { dz, rr, h, r0, r1 };
}

function coneEndVolumeChange(e, distance) {
  const a = coneEndAfter(e, distance);
  return frustumVolume(a.r0, a.r1, a.h) - frustumVolume(e.w.r0, e.w.r1, e.w.h);
}

function buildConeEnd(faces, an, distance) {
  const e = an.coneEnd, w = e.w, a = coneEndAfter(e, distance), next = faces.slice();
  const apexTol = 1e-9 * an.size, zOf = (p) => dot(sub(p, w.a0), w.a);
  const zEnd = e.end === 0 ? 0 : w.h, scaleEnd = a.rr / e.re;
  const moved = (p) => {
    const f = add(w.a0, scale(w.a, zOf(p))), q = add(add(f, scale(w.a, a.dz)), scale(sub(p, f), scaleEnd));
    return q;
  };
  const wall = faces[e.index];
  const net = wall.srf.ctrlNet.map((row) => row.map((p) => {
    if (Math.abs(zOf(p) - zEnd) > apexTol) return p;
    const q = moved(p);
    return [q[0], q[1], q[2], ...p.slice(3)];
  }));
  next[e.index] = { ...wall, srf: { ...wall.srf, ctrlNet: net } };
  const fi = an.group[0], g = faces[fi];
  const pts = ringsOf(g).map((ring) => ring.map(moved));
  const own = { normal: e.plane.normal, point: add(e.plane.point, scale(an.normal, distance)) };
  const all = patchOver(g.srf, own, pts.flat());
  let at = 0;
  const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
  next[fi] = { ...g, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  return { ok: true, faces: next };
}

// A flat patch over a set of points in the plane `own`, turned the way `srf` is, and where each point stands in it.
function patchOver(srf, own, pts) {
  const [u0, u1, v0, v1] = domainOf(srf);
  const su = surfacePointAndPartials(srf, (u0 + u1) / 2, (v0 + v1) / 2).su;
  const eu = unit(sub(su, scale(own.normal, dot(su, own.normal)))), ev = cross(own.normal, eu);
  const xs = pts.map((p) => dot(sub(p, own.point), eu)), ys = pts.map((p) => dot(sub(p, own.point), ev));
  const x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, h = Math.max(...ys) - y0;
  const at = (i, j) => [...add(own.point, add(scale(eu, x0 + w * i), scale(ev, y0 + h * j))), 1];
  return {
    srf: { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]] },
    uv: (k) => [(xs[k] - x0) / w, (ys[k] - y0) / h],
  };
}

/**
 * The faces with the analysed face moved `distance` along its outward normal
 * (negative goes in). Refuses a distance the solid cannot hold: in, no further
 * than the solid is thick there; out, no further than it meets itself.
 *   { ok: true, faces } | { ok: false, kind: 'limit', limit, direction, reason }
 */
export function buildPushFace(faces, analysis, distance) {
  if (analysis.multi) {
    const r = pushEach(faces, analysis.multi, distance);
    return r.ok ? { ok: true, faces: r.faces } : r;
  }
  const { group, normal, plans, inward, outward, size } = analysis;
  const tol = 1e-6 * size;
  if (!Number.isFinite(distance)) return refuse('zero', 'the distance is not a number');
  if (distance < 0 && inward !== null && -distance >= inward - tol) return refuse('limit', 'the solid is not thick enough', { limit: inward, direction: 'in' });
  if (distance > 0 && outward !== null && distance >= outward - tol) return refuse('limit', 'the face would run into the solid', { limit: outward, direction: 'out' });
  if (analysis.wall) return buildWall(faces, analysis, distance);
  if (analysis.band) return buildBand(faces, analysis, distance);
  if (analysis.ball) return buildSphere(faces, analysis, distance);
  if (analysis.coneEnd) return buildConeEnd(faces, analysis, distance);
  if (analysis.rounded) return buildRounded(faces, analysis, distance);
  const mv = scale(normal, distance);
  const next = faces.slice();
  if (analysis.slanted) return buildSlanted(faces, analysis, distance, mv);
  for (const i of group) next[i] = { ...faces[i], srf: translateSrf(faces[i].srf, mv) };
  for (const plan of plans) {
    const g = faces[plan.index];
    if (plan.kind === 'sweep') {
      next[plan.index] = stretchSwept(g, plan.sw, plan.mark, normal, distance, 1e-4 * size);
      continue;
    }
    if (plan.kind === 'net') {
      const net = g.srf.ctrlNet.map((row) => row.slice());
      const nU = net.length, nV = net[0].length;
      for (const side of plan.sides) {
        const byU = side[0] === 'u', far = side[1] === '1', count = byU ? nU : nV, lines = byU ? nV : nU;
        for (let j = 0; j < lines; j++) {
          // Each control row of the line moves by its share of the way to the far end, which stays.
          const at = (r) => { const i = far ? count - 1 - r : r; return byU ? [i, j] : [j, i]; };
          const get = ([a, b]) => net[a][b], h = (r) => dot(sub(get(at(r)), get(at(0))), normal), span = h(count - 1);
          const shares = Array.from({ length: count - 1 }, (_, r) => 1 - h(r) / span);
          shares.forEach((s, r) => { const [a, b] = at(r), p = net[a][b]; net[a][b] = [p[0] + s * mv[0], p[1] + s * mv[1], p[2] + s * mv[2], ...p.slice(3)]; });
        }
      }
      next[plan.index] = { ...g, srf: { ...g.srf, ctrlNet: net } };
      continue;
    }
    // The outline as it stands afterwards, in one flat patch that covers it.
    const loops = [g.trimLoop, ...(g.trimHoles || [])];
    const pts = loops.map((loop, r) => slideOutline(loop.map(([u, v]) => surfacePoint(g.srf, u, v)), plan.mark[r], mv, normal, distance, 1e-4 * size));
    const all = patchOver(g.srf, plan.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[plan.index] = { ...g, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  return { ok: true, faces: next };
}

// The push when a neighbour is slanted: the face and every neighbour on its rim are re-outlined
// so each shared edge lies where the neighbour's plane meets the moved plane.
function buildSlanted(faces, an, distance, mv) {
  const { group, normal, plans, nb, tolP, size, plane } = an;
  const moved = { normal: plane.normal, point: add(plane.point, mv) };
  let stuck = false;
  const slide = (q) => { const m = slideMove(nb, normal, q, distance, tolP); if (!m) { stuck = true; return mv; } return m; };
  const next = faces.slice();
  const i0 = group[0], g0 = faces[i0], net0 = g0.srf.ctrlNet;
  if (!g0.trimLoop && net0.length === 2 && net0[0].length === 2) {
    next[i0] = { ...g0, srf: { ...g0.srf, ctrlNet: net0.map((row) => row.map((p) => { const m = slide(p); return [p[0] + m[0], p[1] + m[1], p[2] + m[2], ...p.slice(3)]; })) } };
  } else {
    const pts = ringsOf(g0).map((ring) => ring.map((p) => add(p, slide(p))));
    const all = patchOver(g0.srf, moved, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[i0] = { ...g0, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  for (const plan of plans) {
    const g = faces[plan.index];
    if (plan.kind === 'net') {
      const net = g.srf.ctrlNet.map((row) => row.slice());
      const nU = net.length, nV = net[0].length;
      const ends = [];
      for (const side of plan.sides) {
        if (side === 'u0' || side === 'u1') for (let j = 0; j < nV; j++) ends.push(side === 'u0' ? [[0, j], [1, j]] : [[nU - 1, j], [nU - 2, j]]);
        else for (let r = 0; r < nU; r++) ends.push(side === 'v0' ? [[r, 0], [r, 1]] : [[r, nV - 1], [r, nV - 2]]);
      }
      for (const [[a, b], [c, d]] of ends) {
        const p = net[a][b], q = g.srf.ctrlNet[c][d], dv = sub(q, p), k = dot(dv, normal);
        if (Math.abs(k) < 1e-9 * size) { stuck = true; continue; }
        const t = dot(sub(moved.point, p), normal) / k;
        net[a][b] = [p[0] + t * dv[0], p[1] + t * dv[1], p[2] + t * dv[2], ...p.slice(3)];
      }
      next[plan.index] = { ...g, srf: { ...g.srf, ctrlNet: net } };
      continue;
    }
    const loops = [g.trimLoop, ...(g.trimHoles || [])];
    const pts = loops.map((loop, r) => loop.map(([u, v], k) => { const p = surfacePoint(g.srf, u, v); return plan.mark[r][k] ? add(p, slide(p)) : p; }));
    const all = patchOver(g.srf, plan.plane, pts.flat());
    let at = 0;
    const uv = pts.map((ring) => { const l = ring.map((_, k) => all.uv(at + k)); at += ring.length; return l; });
    next[plan.index] = { ...g, srf: all.srf, trimLoop: uv[0], trimHoles: uv.slice(1) };
  }
  if (stuck) return refuse('slanted', 'a corner of the face has no single line to slide along');
  return { ok: true, faces: next };
}

/**
 * How much the solid's volume changes when the analysed face(s) move \`distance\`:
 * the swept slab, whose section is the outline at each offset. A slanted side makes
 * that section change linearly in each edge, so its area is quadratic in the offset
 * and Simpson's rule is exact. null where a rim point has no single slide.
 */
export function pushVolumeChange(faces, analysis, distance) {
  if (analysis.multi) {
    const r = pushEach(faces, analysis.multi, distance);
    return r.ok ? r.volume : null;
  }
  if (analysis.wall) return wallVolumeChange(analysis.wall, distance);
  if (analysis.band) return bandVolumeChange(analysis.band, distance);
  if (analysis.ball) return sphereVolumeChange(analysis.ball, distance);
  if (analysis.coneEnd) return coneEndVolumeChange(analysis.coneEnd, distance);
  if (analysis.rounded) return distance * analysis.rounded.section;
  if (!analysis.slanted) return distance * analysis.area;
  const a0 = areaAfter(faces, analysis, 0), a1 = areaAfter(faces, analysis, distance / 2), a2 = areaAfter(faces, analysis, distance);
  if (a0 === null || a1 === null || a2 === null) return null;
  return distance * (a0 + 4 * a1 + a2) / 6;
}

/** analyse, then build: the whole push in one call. */
export function pushFace(faces, triangles, fi, distance, opts = {}) {
  const a = analyzePushFace(faces, triangles, fi, opts);
  if (!a.ok) return a;
  const r = buildPushFace(faces, a, distance);
  return { ...r, analysis: a };
}

/**
 * The face of `faces` a mark `{ at, normal }` names: flat, facing the same way
 * (either sense), and nearest `at` by its own interior. The face index is tried
 * first so an unchanged solid gives the same face back; null when none is flat
 * and aligned.
 */
export function findPushFace(faces, mark, hint = null) {
  const size = sizeOf(faces), tolP = 1e-6 * Math.max(1, size);
  const want = unit(mark.normal);
  let best = null, bestD = Infinity;
  faces.forEach((f, i) => {
    const pl = surfacePlane(f.srf, tolP);
    if (!pl) {
      // A curved wall is named by a point on it and the normal there.
      const w = revolvedWall(f, size) || bandAxis(f, size);
      if (!w) {
        const ball = sphereOf(f, size);
        if (!ball) return;
        const off = sub(mark.at, ball.c), ol = length(off);
        if (!(ol > 1e-9 * size) || Math.abs(dot(scale(off, 1 / ol), want)) < 1 - 1e-6) return;
        const ds = Math.min(...interiorSamples(f).map((p) => length(sub(p, mark.at))), Infinity) + (i === hint ? 0 : 1e-9);
        if (ds < bestD) { bestD = ds; best = i; }
        return;
      }
      const rad = sub(mark.at, add(w.a0, scale(w.a, dot(sub(mark.at, w.a0), w.a))));
      const rl = length(rad);
      if (!(rl > 1e-9 * size)) return;
      const nrm = unit(sub(scale(rad, 1 / rl), scale(w.a, w.k)));
      if (Math.abs(dot(nrm, want)) < 1 - 1e-6) return;
      const dw = Math.min(...interiorSamples(f).map((p) => length(sub(p, mark.at))), Infinity) + (i === hint ? 0 : 1e-9);
      if (dw < bestD) { bestD = dw; best = i; }
      return;
    }
    if (Math.abs(dot(pl.normal, want)) < 1 - 1e-6) return;
    const d = Math.min(...interiorSamples(f).map((p) => length(sub(p, mark.at))), Infinity) + (i === hint ? 0 : 1e-9);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

/** The outline of every face that moves, as closed runs of 3D points, for drawing which face is held. */
export function pushFaceOutline(faces, analysis) {
  return analysis.group.flatMap((i) => ringsOf(faces[i]));
}

/** A point inside face `face`, or null. */
export function faceInteriorPoint(face) {
  const s = interiorSamples(face);
  return s.length ? s[Math.floor(s.length / 2)] : null;
}
