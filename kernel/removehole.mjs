// Remove a hole from a closed solid: the faces of the hole are dropped, the rims
// they left are dropped from the faces round them, and those close over. Only
// trims change; every surface that stays is the one that was there, so the answer
// is exact.
//
// Faces are { srf, trimLoop?, trimHoles? } in world space; `triangles` is the
// solid drawn, which decides which way is out.
//
// The hole is the run of faces reached from a picked one without stepping into a
// face through one of its rims: a face round the hole meets it along an inner
// loop, or along a notch in a straight side of its outline, while walls, floors
// and countersinks meet each other along plain outer ones.
// A round step (a counterbore floor) has the narrower bore in an inner loop of its
// own, so it joins when it is square to the axis and everything round its outline
// is a wall of the same axis facing in.
//
// A rim that crosses a surface's seam, or an edge of the solid, is such a notch:
// the outline leaves a line of constant u or v and comes back to it further on.
// It is replaced by the straight (u,v) segment between its ends.
//
// Holes that cross each other are one cluster of walls turned about different
// axes, and the walls of one cannot be closed over without the others. The whole
// cluster goes, and the holes that were not picked are drilled again from their
// own axis, radius and ends.
//
// A fillet is removed the same way round: a band (a cylinder wall tangent along
// its length to two flat faces that are not parallel), with every band and ball
// corner joined to it, is dropped, and each flat face round them is drawn again
// with its corners where its plane meets the planes now beside it. A face that
// runs along a band takes the band's other plane for that side; a face a band
// ends on just loses the arc.
//
// A round fillet (a torus, where a flat face meets a cylinder square to it, round
// a boss, a cylinder's end or a hole's rim) is dropped too: the flat face's rim
// is drawn again as the circle of the cylinder's radius and the cylinder's wall
// is carried on to the flat face's plane.
//
// The result is kept only when it sews into one closed solid holding more than
// the solid did.

import { outlineSolid, orientFaces } from './solidcut.mjs';
import { closeFaces, measureKept, solidBoolean, bodyVolume } from './solidbool.mjs';
import { makeCircle, extrude } from './primitives.mjs';
import { tessellateTrimmedSurface } from './trimtess.mjs';
import { outwardSense } from './solidsweep.mjs';
import { modelUnit, frameSolid, scaleSurface } from './modelframe.mjs';
import { surfaceCylinder, surfacePlane } from './faceflux.mjs';
import { surfacePoint, surfacePointAndPartials, closestPointOnSurface } from './surface.mjs';
import { representativeInteriorPoint } from './facesplit.mjs';
import { trivialTrimLoop, pointInUVPolygon, polylineSelfIntersects, segmentsIntersect, signedArea2D } from './trim.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const WORDS = {
  open: 'pick a face of a closed solid',
  none: 'no hole there; click the wall inside a hole',
  leak: 'the hole runs into a round or an edge; remove that first',
  boss: 'that stands out of the solid; click the wall inside a hole',
  close: 'the faces round the hole would not close; nothing changed',
  crossing: 'it meets a hole that cannot be drilled again; remove both',
  never: 'the faces beside the fillet never meet',
  partway: 'the fillet stops partway round; pick one that goes all the way round',
};

const refuse = (kind) => ({ ok: false, kind, reason: WORDS[kind] });

// Each outline step that joins two places, as [face, loop, step], by its edge.
function edgesOf(out) {
  const { nodes, faces } = out, uses = new Map(), across = faces.map((f) => f.loops.map((l) => l.map(() => null)));
  faces.forEach((f, i) => f.loops.forEach((l, li) => l.forEach((x, k) => {
    const a = nodes.root(x.id), b = nodes.root(l[(k + 1) % l.length].id);
    if (a === b) return;
    const key = a < b ? `${a}|${b}` : `${b}|${a}`;
    if (!uses.has(key)) uses.set(key, []);
    uses.get(key).push([i, li, k]);
  })));
  const notched = faces.map((f) => notches(f.srf, f.loops[0]));
  for (const u of uses.values()) {
    if (u.length !== 2) continue;
    for (const [x, y] of [[u[0], u[1]], [u[1], u[0]]]) across[x[0]][x[1]][x[2]] = { face: y[0], rim: y[0] !== x[0] && (y[1] > 0 || notched[y[0]][y[2]]) };
  }
  return across;
}

const tolerancesOf = (srf) => [1e-7 * spanOf(srf.knotsU), 1e-7 * spanOf(srf.knotsV)];

// The steps of an outline that lie in a notch: between two steps along one iso
// line, both heading the way the line is rejoined.
function notches(srf, loop) {
  const tol = tolerancesOf(srf), n = loop.length, out = new Array(n).fill(false);
  const at = (i) => loop[i % n].uv;
  for (const axis of [0, 1]) {
    const along = 1 - axis, on = [];
    for (let i = 0; i < n; i++) {
      const p = at(i), q = at(i + 1);
      if (Math.abs(p[axis] - q[axis]) <= tol[axis] && Math.abs(p[along] - q[along]) > tol[along]) on.push(i);
    }
    for (const [a, i] of on.entries()) {
      const line = at(i)[axis];
      // The next step along this same line.
      let j = null;
      for (let k = 1; k < on.length && j === null; k++) { const x = on[(a + k) % on.length]; if (Math.abs(at(x)[axis] - line) <= tol[axis]) j = x; }
      if (j === null) continue;
      const way = Math.sign(at(i + 1)[along] - at(i)[along]);
      if (Math.sign(at(j + 1)[along] - at(j)[along]) !== way || !((at(j)[along] - at(i + 1)[along]) * way > tol[along])) continue;
      const gap = [];
      for (let k = (i + 1) % n; k !== j; k = (k + 1) % n) gap.push(k);
      if (gap.some((k) => Math.abs(at(k)[axis] - line) > tol[axis])) for (const k of gap) out[k] = true;
    }
  }
  return out;
}

function flood(across, from, held) {
  if (held.has(from)) return;
  held.add(from);
  const todo = [from];
  while (todo.length) {
    const f = todo.pop();
    for (const loop of across[f]) for (const n of loop) {
      if (!n || n.rim || held.has(n.face)) continue;
      held.add(n.face);
      todo.push(n.face);
    }
  }
}

const offAxis = (p, axis) => { const d = sub(p, axis.point); return sub(d, scale(axis.dir, dot(d, axis.dir))); };

// Whether a face is a wall turned about `axis` that looks in toward it.
function facesIn(face, outline, sense, axis, size) {
  const uvs = outline.loops.flatMap((l) => l.map((x) => x.uv));
  const mid = representativeInteriorPoint(face.trimLoop ?? trivialTrimLoop(face.srf), face.trimHoles ?? []);
  if (mid) uvs.push(mid);
  let seen = 0;
  for (const [u, v] of uvs) {
    const e = surfacePointAndPartials(face.srf, u, v), c = cross(e.su, e.sv), l = length(c);
    const r = offAxis(e.point, axis), rl = length(r);
    if (!(l > 0) || !(rl > 1e-9 * size)) continue;
    const n = scale(c, sense / l), out = scale(r, 1 / rl);
    if (dot(n, out) > -1e-6 || Math.abs(dot(n, cross(axis.dir, out))) > 1e-6) return false;
    seen++;
  }
  return seen > 0;
}

// The faces that meet face `i` along its own rims, as `across` lists them.
const rimmed = (across, i, held) => across.some((loop, f) => f !== i && held.has(f) && loop.some((l) => l.some((n) => n && n.face === i && n.rim)));

// Adds the round steps of the held bores, and what they lead to, until none is left.
function takeSteps(faces, out, sense, across, held, size) {
  for (let grew = true; grew;) {
    grew = false;
    let axis = null;
    for (const i of held) if ((axis = surfaceCylinder(faces[i].srf, 1e-9 * size))) break;
    if (!axis) return;
    for (let i = 0; i < faces.length; i++) {
      if (held.has(i) || !rimmed(across, i, held)) continue;
      const plane = surfacePlane(faces[i].srf, 1e-9 * size);
      if (!plane || length(cross(plane.normal, axis.dir)) > 1e-6) continue;
      const round = new Set(across[i][0].filter(Boolean).map((n) => n.face));
      if (!round.size || ![...round].every((j) => facesIn(faces[j], out.faces[j], sense[j], axis, size))) continue;
      flood(across, i, held);
      grew = true;
    }
  }
}

// The wall of each face that is one: its cylinder, when it looks in toward the axis.
function holeWalls(faces, out, sense, size) {
  return faces.map((f, i) => {
    const axis = surfaceCylinder(f.srf, 1e-9 * size);
    return axis && facesIn(f, out.faces[i], sense[i], axis, size) ? axis : null;
  });
}

const sameAxis = (a, b, size) => length(cross(a.dir, b.dir)) < 1e-6 && length(offAxis(b.point, a)) < 1e-6 * size;

const neighbors = (across, i) => new Set(across[i].flat().filter(Boolean).map((n) => n.face).filter((j) => j !== i));

// The walls joined to `seeds` through walls of any axis, grouped by axis; null
// when no two of them cross. Holes cross where walls of two axes meet at an edge;
// the round ends of one slot stand apart or run smoothly into each other.
function crossingHoles(faces, out, across, walls, seeds, size) {
  const seen = new Set([...seeds].filter((i) => walls[i])), todo = [...seen];
  while (todo.length) {
    for (const j of neighbors(across, todo.pop())) if (walls[j] && !seen.has(j)) { seen.add(j); todo.push(j); }
  }
  const groups = [];
  for (const i of [...seen].sort((a, b) => a - b)) {
    const g = groups.find((x) => sameAxis(x.axis, walls[i], size));
    if (g) g.walls.push(i); else groups.push({ axis: walls[i], walls: [i] });
  }
  const meet = [...seen].some((i) => [...neighbors(across, i)].some((j) => seen.has(j) && !sameAxis(walls[i], walls[j], size) && !runsInto(faces, out, across, i, j)));
  return meet ? groups : null;
}

// The rods that drill group `g` again, one for each radius, the widest first; null
// when an end of one is neither a mouth, a step nor a flat floor.
function rodsOf(faces, out, across, walls, held, g, size) {
  const tol = 1e-6 * size, { point, dir } = g.axis, rods = [];
  const radii = [];
  for (const i of g.walls) if (!radii.some((r) => Math.abs(r - walls[i].radius) < tol)) radii.push(walls[i].radius);
  for (const radius of radii.sort((a, b) => b - a)) {
    const own = g.walls.filter((i) => Math.abs(walls[i].radius - radius) < tol), steps = [];
    for (const i of own) out.faces[i].loops.forEach((loop, li) => loop.forEach((x, k) => {
      const t = dot(sub(surfacePoint(faces[i].srf, x.uv[0], x.uv[1]), point), dir), n = across[i][li][k];
      steps.push({ t, face: n ? n.face : null });
    }));
    const lo = Math.min(...steps.map((s) => s.t)), hi = Math.max(...steps.map((s) => s.t));
    const ends = [];
    for (const [t, way] of [[lo, -1], [hi, 1]]) {
      let floor = false, open = false;
      for (const s of steps) {
        const j = s.face;
        if (j === null || own.includes(j) || Math.abs(s.t - t) > tol) continue;
        if (!held.has(j) || (walls[j] && sameAxis(g.axis, walls[j], size))) { open = true; continue; }
        const plane = surfacePlane(faces[j].srf, 1e-9 * size);
        if (!plane || length(cross(plane.normal, dir)) > 1e-6) continue;
        if (out.faces[j].loops.length > 1) open = true; else floor = true;
      }
      if (!floor && !open) return null;
      ends.push(floor ? t : t + way * 0.05 * radius);
    }
    const start = surfacePoint(faces[own[0]].srf, faces[own[0]].srf.knotsU[0], faces[own[0]].srf.knotsV[0]);
    const off = offAxis(start, g.axis), x = scale(off, 1 / length(off));
    const center = add(point, scale(dir, ends[0]));
    rods.push(rodSolid(center, x, cross(dir, x), dir, radius, ends[1] - ends[0]));
  }
  return rods;
}

const trianglesOf = (faces) => faces.flatMap((f) => tessellateTrimmedSurface(f.srf, f.trimLoop ?? trivialTrimLoop(f.srf), 16, 16, f.trimHoles ?? []).map((t) => t.map((v) => v.position)));

const DISC = Array.from({ length: 128 }, (_, i) => [0.5 + 0.5 * Math.cos(i * Math.PI / 64), 0.5 + 0.5 * Math.sin(i * Math.PI / 64)]);

// A closed rod's three faces, its caps trimmed round out of squares.
function rodSolid(center, x, y, dir, radius, length_) {
  const cap = (t) => {
    const at = (i, j) => [...add(add(center, scale(dir, t)), add(scale(x, radius * i), scale(y, radius * j))), 1];
    return { srf: { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(-1, -1), at(-1, 1)], [at(1, -1), at(1, 1)]] }, trimLoop: DISC, trimHoles: [] };
  };
  return [{ srf: extrude(makeCircle(center, x, y, radius), dir, length_), trimLoop: null, trimHoles: [] }, cap(0), cap(length_)];
}

// `plain` with each rod taken out of it, or null.
function drilledAgain(plain, rods) {
  let faces = plain;
  for (const rod of rods) {
    const r = solidBoolean({ faces, triangles: trianglesOf(faces) }, { faces: rod, triangles: trianglesOf(rod) }, 'difference');
    if (!r.ok) return null;
    const from = (f) => (f.from ? f.from[0] : f);
    faces = r.fragments.map((f) => {
      const src = (from(f).side === 'a' ? faces : rod)[from(f).faceIndex];
      return { srf: f.srf, trimLoop: f.outer ?? null, trimHoles: f.holes || [], ...(src?.color ? { color: src.color } : {}) };
    });
  }
  return faces;
}

const spanOf = (knots) => knots[knots.length - 1] - knots[0];

// The face without the rims it shares with the held faces; null when one of them
// is neither a whole inner loop nor a notch between two points of one parameter.
function healed(face, outline, across, held) {
  const [tolU, tolV] = tolerancesOf(face.srf);
  const same = (a, b) => Math.abs(a[0] - b[0]) <= tolU && Math.abs(a[1] - b[1]) <= tolV;
  let trimLoop = face.trimLoop ?? null;
  const holes = [];
  for (let li = 0; li < across.length; li++) {
    const loop = outline.loops[li], n = loop.length;
    const steps = across[li].map((x) => !!x && held.has(x.face));
    // A step that goes nowhere belongs with whatever stands before it.
    const real = across[li].map((x) => !!x);
    if (!steps.some(Boolean)) { if (li) holes.push(face.trimHoles[li - 1]); continue; }
    if (steps.every((s, k) => s || !real[k])) { if (!li) return null; continue; }
    if (!trimLoop) return null;
    let own = li ? face.trimHoles[li - 1] : trimLoop;
    const start = steps.findIndex((s, k) => !s && real[k]);
    for (let j = 0; j < n; j++) {
      const k = (start + j) % n;
      if (!steps[k]) continue;
      const inner = [];
      let end = (k + 1) % n;
      while (steps[end] || !real[end]) { inner.push(loop[end].uv); end = (end + 1) % n; j++; }
      const p = loop[k].uv, q = loop[end].uv;
      if (Math.abs(p[0] - q[0]) > tolU && Math.abs(p[1] - q[1]) > tolV) return null;
      own = own.filter((v) => !inner.some((w) => same(v, w)));
      own = straightened(own, [p, q], same, tolU, tolV);
    }
    if (own.length < 3) return null;
    if (li) holes.push(own); else trimLoop = own;
  }
  return { ...face, trimLoop, trimHoles: holes };
}

// The loop without those of `ends` that now stand in the middle of one iso line.
function straightened(loop, ends, same, tolU, tolV) {
  let out = loop;
  for (const e of ends) {
    const i = out.findIndex((v) => same(v, e));
    if (i < 0 || out.length <= 3) continue;
    const a = out[(i - 1 + out.length) % out.length], b = out[(i + 1) % out.length];
    const onLine = (k, t) => Math.abs(a[k] - e[k]) <= t && Math.abs(b[k] - e[k]) <= t && (a[1 - k] - e[1 - k]) * (b[1 - k] - e[1 - k]) < 0;
    if (onLine(0, tolU) || onLine(1, tolV)) out = out.filter((_, j) => j !== i);
  }
  return out;
}

// The sphere a face lies on, or null.
function surfaceSphere(srf, tolerance) {
  const [u0, u1] = [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1]], [v0, v1] = [srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
  const at = (a, b) => surfacePoint(srf, u0 + (u1 - u0) * a, v0 + (v1 - v0) * b);
  const o = at(0.13, 0.17), others = [at(0.87, 0.23), at(0.29, 0.81), at(0.71, 0.67)];
  const rows = others.map((p) => sub(p, o)), rhs = others.map((p) => (dot(p, p) - dot(o, o)) / 2);
  const center = solve3(rows, rhs);
  if (!center) return null;
  const radius = length(sub(o, center));
  for (let i = 0; i <= 4; i++) for (let j = 0; j <= 4; j++) if (Math.abs(length(sub(at(i / 4, j / 4), center)) - radius) > Math.max(tolerance, radius * 1e-8)) return null;
  return { center, radius };
}

// The point where rows[k] . p = rhs[k] for three planes; null when they share none.
function solve3([a, b, c], rhs) {
  const bc = cross(b, c), det = dot(a, bc);
  if (!(Math.abs(det) > 1e-9 * length(a) * length(b) * length(c))) return null;
  return scale(add(add(scale(bc, rhs[0]), scale(cross(c, a), rhs[1])), scale(cross(a, b), rhs[2])), 1 / det);
}

const unitNormal = (srf, uv) => { const e = surfacePointAndPartials(srf, uv[0], uv[1]), n = cross(e.su, e.sv), l = length(n); return l > 0 ? scale(n, 1 / l) : null; };

// The cylinder or ball each face lies on, for the faces that could be a fillet.
const roundOf = (faces, size) => faces.map((f) => {
  const cyl = surfaceCylinder(f.srf, 1e-9 * size);
  if (cyl) return cyl;
  return surfacePlane(f.srf, 1e-9 * size) ? null : surfaceSphere(f.srf, 1e-9 * size);
});

// Whether face `j` runs on smoothly from the round face `i` along every step they share.
function tangent(faces, out, across, rounds, i, j) {
  const r = rounds[i];
  let seen = false;
  for (let li = 0; li < across[i].length; li++) for (let k = 0; k < across[i][li].length; k++) {
    if (across[i][li][k]?.face !== j) continue;
    const loop = out.faces[i].loops[li];
    for (const x of [loop[k], loop[(k + 1) % loop.length]]) {
      const p = surfacePoint(faces[i].srf, x.uv[0], x.uv[1]), from = r.center ? sub(p, r.center) : offAxis(p, r), own = scale(from, 1 / length(from));
      const q = closestOn(faces[j].srf, p), n = q && unitNormal(faces[j].srf, q);
      if (!n || Math.abs(dot(n, own)) < 1 - 1e-6) return false;
      seen = true;
    }
  }
  return seen;
}

const closestOn = (srf, p) => { const c = closestPointOnSurface(srf, p); return c ? [c.u, c.v] : null; };

/**
 * The fillets the round faces `picks` belong to: { chain, partners } where
 * `partners[i]` are the flat faces round face `i` runs into smoothly; null when
 * a pick is no fillet; { curved: j } when face `j` beside one is not flat.
 */
function filletOf(faces, out, across, picks, size) {
  const rounds = roundOf(faces, size), planes = faces.map((f) => surfacePlane(f.srf, 1e-9 * size));
  const memo = new Map();
  const smooth = (i) => {
    if (!memo.has(i)) memo.set(i, rounds[i] ? [...neighbors(across, i)].filter((j) => tangent(faces, out, across, rounds, i, j)) : []);
    return memo.get(i);
  };
  // A band has flat faces on two planes that meet, or one such and a curved one;
  // a ball corner runs smoothly into bands only.
  const skew = (a, b) => length(cross(planes[a].normal, planes[b].normal)) > 1e-6;
  const isBand = (i) => !!rounds[i]?.dir && smooth(i).some((a) => planes[a] && smooth(i).some((b) => planes[b] && skew(a, b)));
  const isCorner = (i) => !!rounds[i]?.center && smooth(i).filter(isBand).length >= 2;
  const isBlend = (i) => isBand(i) || isCorner(i);
  for (const p of picks) if (!isBlend(p)) {
    const s = smooth(p), flat = s.filter((j) => planes[j]), bent = s.filter((j) => !planes[j]);
    return rounds[p]?.dir && flat.length === 1 && bent.length ? { curved: bent[0] } : null;
  }
  const chain = new Set(picks), todo = [...picks];
  while (todo.length) {
    for (const j of neighbors(across, todo.pop())) if (!chain.has(j) && isBlend(j)) { chain.add(j); todo.push(j); }
  }
  const partners = new Map();
  for (const i of chain) {
    const bent = smooth(i).find((j) => !chain.has(j) && !planes[j]);
    if (bent !== undefined) return { curved: bent };
    partners.set(i, smooth(i).filter((j) => !chain.has(j)));
  }
  return { chain, partners, planes, smooth };
}

// One loop of flat face `f` with the fillets taken away: the new corner points,
// the loop's own when it meets none, or { refuse, face }.
function sharpLoop(faces, out, across, fillet, f, li) {
  const { chain, partners, planes, smooth } = fillet, loop = out.faces[f].loops[li], F = planes[f];
  const point = (x) => surfacePoint(faces[f].srf, x.uv[0], x.uv[1]);
  const steps = [];
  let touched = false;
  for (let k = 0; k < loop.length; k++) {
    const n = across[f][li][k];
    if (!n || n.face === f) continue;
    let side = n.face;
    if (chain.has(n.face)) {
      touched = true;
      if (!smooth(n.face).includes(f)) continue;
      side = partners.get(n.face).find((j) => length(cross(planes[j].normal, F.normal)) > 1e-6);
      if (side === undefined) return { refuse: 'never', face: n.face };
    }
    steps.push({ side, own: !chain.has(n.face), from: point(loop[k]), to: point(loop[(k + 1) % loop.length]) });
  }
  if (!touched) return { points: loop.map(point), touched };
  if (!steps.length) return { refuse: 'never', face: f };
  // Runs of one plane are one side.
  const same = (a, b) => a === b || (!!planes[a] && !!planes[b] && length(cross(planes[a].normal, planes[b].normal)) < 1e-6 && Math.abs(dot(sub(planes[b].point, planes[a].point), planes[a].normal)) < 1e-6);
  const runs = [];
  for (const s of steps) { const last = runs[runs.length - 1]; if (last && same(last.side, s.side)) last.steps.push(s); else runs.push({ side: s.side, steps: [s] }); }
  if (runs.length > 1 && same(runs[0].side, runs[runs.length - 1].side)) runs[0].steps = [...runs.pop().steps, ...runs[0].steps];
  if (li === 0 && runs.length < 2) return { refuse: 'never', face: f };
  const points = [];
  for (let r = 0; r < runs.length; r++) {
    const a = runs[(r + runs.length - 1) % runs.length], b = runs[r], end = a.steps[a.steps.length - 1], start = b.steps[0];
    let corner;
    if (end.own && start.own && length(sub(end.to, start.from)) < 1e-9 * (1 + length(start.from))) corner = start.from;
    else {
      const flat = [a.side, b.side].find((j) => !planes[j]);
      if (flat !== undefined) return { refuse: 'curved', face: flat };
      const p = planes[a.side], q = planes[b.side];
      corner = solve3([F.normal, p.normal, q.normal], [dot(F.normal, F.point), dot(p.normal, p.point), dot(q.normal, q.point)]);
      if (!corner) return { refuse: 'never', face: a.side };
    }
    points.push(corner);
    // A side against a curved face keeps the points it had.
    if (!planes[b.side]) points.push(...b.steps.slice(1).map((s) => s.from));
  }
  return { points, touched };
}

// A flat face on the plane of `plane` bounded by `loops` of points, outer first, in the color of the face it redraws.
function flatFace(plane, loops, color) {
  const n = plane.normal, a = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], c = cross(a, n), x = scale(c, 1 / length(c)), y = cross(n, x);
  const flat = loops.map((l) => l.map((p) => [dot(sub(p, plane.point), x), dot(sub(p, plane.point), y)]));
  const us = flat.flat().map((p) => p[0]), vs = flat.flat().map((p) => p[1]);
  const u0 = Math.min(...us), v0 = Math.min(...vs), w = Math.max(...us) - u0, h = Math.max(...vs) - v0;
  const at = (i, j) => [...add(plane.point, add(scale(x, u0 + w * i), scale(y, v0 + h * j))), 1];
  const uv = flat.map((l) => l.map((p) => [(p[0] - u0) / w, (p[1] - v0) / h]));
  return { srf: { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]] }, trimLoop: uv[0], trimHoles: uv.slice(1), ...(color ? { color } : {}) };
}

// Whether every hole still stands inside the outline and clear of the other
// holes. A corner of each is not enough: an edge can cross between corners that
// are all on the right side.
function holesClear(outer, holes) {
  const boxed = (l) => l.map((p, i) => { const q = l[(i + 1) % l.length]; return { p, q, x0: Math.min(p[0], q[0]), x1: Math.max(p[0], q[0]), y0: Math.min(p[1], q[1]), y1: Math.max(p[1], q[1]) }; });
  const loops = [outer, ...holes].map(boxed);
  const cross = (a, b) => a.some((s) => b.some((t) => s.x0 <= t.x1 && t.x0 <= s.x1 && s.y0 <= t.y1 && t.y0 <= s.y1 && segmentsIntersect(s.p, s.q, t.p, t.q)));
  if (loops.some((a, i) => loops.some((b, j) => j > i && cross(a, b)))) return false;
  return holes.every((h, a) => h.every((p) => pointInUVPolygon(outer, p[0], p[1]) !== 'outside') && holes.every((g, b) => a === b || h.every((p) => pointInUVPolygon(g, p[0], p[1]) !== 'inside')));
}

// The solid without the fillets `fillet` names. `unit` scales the faces drawn again.
function unfillet(faces, framed, out, across, turn, fillet, unit) {
  const next = [], kept = [], sense = [];
  for (let i = 0; i < faces.length; i++) {
    if (fillet.chain.has(i)) continue;
    let face = faces[i];
    if ([...neighbors(across, i)].some((j) => fillet.chain.has(j))) {
      if (!fillet.planes[i]) return refuseAt('curved', i);
      const loops = [];
      for (let li = 0; li < across[i].length; li++) {
        const c = sharpLoop(framed, out, across, fillet, i, li);
        if (c.refuse) return refuseAt(c.refuse, c.face);
        loops.push(c.points);
      }
      face = flatFace(fillet.planes[i], loops, faces[i].color);
      const [outer, ...holes] = [face.trimLoop, ...face.trimHoles];
      // The new outline must keep its winding and not cross itself, and its holes must stay clear.
      const was = out.faces[i].loops[0].map((x) => x.uv);
      if (polylineSelfIntersects(outer) || !(signedArea2D(outer) * signedArea2D(was) > 0)) return refuseAt('never', i);
      if (!holesClear(outer, holes)) return refuseAt('hole', i);
      if (unit !== 1) face = { ...face, srf: scaleSurface(face.srf, unit) };
    }
    next.push(face);
    kept.push(i);
    sense.push(turn.sense[i]);
  }
  const fragment = (f, k) => ({ srf: f.srf, outer: f.trimLoop ?? null, holes: f.trimHoles || [], sense: sense[k] });
  return sewnWithout(faces, turn, next, kept, sense, fillet.chain);
}

// The result of dropping `chain`, when the faces left close into one solid.
function sewnWithout(faces, turn, next, kept, sense, chain) {
  const fragment = (f, k) => ({ srf: f.srf, outer: f.trimLoop ?? null, holes: f.trimHoles || [], sense: sense[k] });
  const sewn = closeFaces(next.map(fragment));
  if (!sewn.ok) return refuse('close');
  const before = measureKept(faces.map((f, i) => ({ srf: f.srf, outer: f.trimLoop ?? null, holes: f.trimHoles || [], sense: turn.sense[i] }))).volume;
  const volume = measureKept(next.map(fragment)).volume;
  return { ok: true, faces: next, removed: [...chain].sort((a, b) => a - b), kept, volume, before };
}

// ---- round fillets ----

// Whether faces `i` and `j` share a normal along the steps they share.
function runsInto(faces, out, across, i, j) {
  let seen = false;
  for (let li = 0; li < across[i].length; li++) for (let k = 0; k < across[i][li].length; k++) {
    if (across[i][li][k]?.face !== j) continue;
    const loop = out.faces[i].loops[li];
    for (const x of [loop[k], loop[(k + 1) % loop.length]]) {
      const own = unitNormal(faces[i].srf, x.uv), q = closestOn(faces[j].srf, surfacePoint(faces[i].srf, x.uv[0], x.uv[1])), n = q && unitNormal(faces[j].srf, q);
      if (!own || !n) continue;
      if (Math.abs(dot(n, own)) < 1 - 1e-5) return false;
      seen = true;
    }
  }
  return seen;
}

// The distance from the axis and the height along it of points all over face `i`.
function meridianOf(face, outline, axis) {
  const { srf } = face, uvs = outline.loops.flatMap((l) => l.map((x) => x.uv));
  const [u0, u1] = [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1]], [v0, v1] = [srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
  for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) uvs.push([u0 + (u1 - u0) * i / 8, v0 + (v1 - v0) * j / 8]);
  return uvs.map(([u, v]) => { const p = surfacePoint(srf, u, v); return [length(offAxis(p, axis)), dot(sub(p, axis.point), axis.dir)]; });
}

/**
 * The torus face `i` lies on between a flat face and a cylinder square to it,
 * among its neighbors: { axis, wall, level, radius, out, up } — the cylinder's
 * radius, the flat face's height on the axis, the tube radius, and the sides of
 * the wall and of the plane the tube is on — or null. A swept blend is within
 * 5e-4 of its radius of the torus.
 */
function torusBetween(faces, out, across, i, size) {
  const near = [...neighbors(across, i)];
  for (const c of near) {
    const axis = surfaceCylinder(faces[c].srf, 1e-9 * size);
    if (!axis) continue;
    let samples = null;
    for (const p of near) {
      const plane = surfacePlane(faces[p].srf, 1e-9 * size);
      if (!plane || length(cross(plane.normal, axis.dir)) > 1e-6) continue;
      samples ??= meridianOf(faces[i], out.faces[i], axis);
      const level = dot(sub(plane.point, axis.point), axis.dir), wall = axis.radius;
      const far = (values) => values.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0);
      const dr = far(samples.map(([r]) => r - wall)), dh = far(samples.map(([, h]) => h - level));
      const radius = Math.abs(dh), tol = Math.max(1e-7 * size, 5e-4 * radius);
      if (!(radius > 1e-6 * size) || Math.abs(Math.abs(dr) - radius) > tol) continue;
      const rc = wall + Math.sign(dr) * radius, hc = level + Math.sign(dh) * radius;
      if (samples.every(([r, h]) => Math.abs(Math.hypot(r - rc, h - hc) - radius) <= tol)) return { axis, wall, level, radius, out: Math.sign(dr), up: Math.sign(dh) };
    }
  }
  return null;
}

const sameRing = (a, b, size) => sameAxis(a.axis, b.axis, size) && Math.abs(a.wall - b.wall) < 1e-6 * size && Math.abs(a.radius - b.radius) < 1e-3 * a.radius && a.out === b.out
  && Math.abs(dot(sub(add(b.axis.point, scale(b.axis.dir, b.level)), a.axis.point), a.axis.dir) - a.level) < 1e-6 * size;

/**
 * The round fillets the picks belong to: { chain, rings }; { refuse, face } when
 * a pick is a blend of some other kind; null when a pick is no blend.
 */
function ringFilletOf(faces, out, across, picks, size) {
  const plane = (i) => surfacePlane(faces[i].srf, 1e-9 * size);
  const bent = (i) => !plane(i) && !surfaceCylinder(faces[i].srf, 1e-9 * size) && !surfaceSphere(faces[i].srf, 1e-9 * size);
  const chain = new Set(), rings = [], todo = [];
  const hold = (i, ring) => {
    let found = rings.find((r) => sameRing(r, ring, size));
    if (!found) rings.push(found = { ...ring, faces: new Set() });
    found.faces.add(i);
    chain.add(i);
    todo.push([i, found]);
  };
  for (const p of picks) {
    if (!bent(p)) return null;
    const ring = torusBetween(faces, out, across, p, size);
    if (ring) { hold(p, ring); continue; }
    const smooth = [...neighbors(across, p)].filter((j) => runsInto(faces, out, across, p, j));
    if (!smooth.length) return null;
    const other = smooth.find((j) => !plane(j) && !surfaceCylinder(faces[j].srf, 1e-9 * size)) ?? smooth.find((j) => !plane(j)) ?? smooth[0];
    return { refuse: 'round', face: other };
  }
  while (todo.length) {
    const [i, ring] = todo.pop();
    for (const j of neighbors(across, i)) {
      if (chain.has(j) || !bent(j)) continue;
      const next = torusBetween(faces, out, across, j, size);
      if (next && sameRing(ring, next, size)) hold(j, next);
    }
  }
  return { chain, rings };
}

// The cylinder wall carried along its axis so that the edge at `from` stands at `to`.
function carriedWall(face, axis, moves, size) {
  const { srf } = face, height = (p) => dot(sub(p, axis.point), axis.dir);
  const [u0, u1] = [srf.knotsU[0], srf.knotsU[srf.knotsU.length - 1]], [v0, v1] = [srf.knotsV[0], srf.knotsV[srf.knotsV.length - 1]];
  const along = Math.abs(height(surfacePoint(srf, u1, v0)) - height(surfacePoint(srf, u0, v0))) > 1e-6 * size ? 0 : 1;
  const rows = along ? srf.ctrlNet[0].map((_, j) => srf.ctrlNet.map((r) => r[j])) : srf.ctrlNet;
  const [k0, k1] = along ? [v0, v1] : [u0, u1];
  const h0 = height(rows[0][0]), h1 = height(rows[rows.length - 1][0]);
  const levels = [h0, h1, ...moves.map((m) => m.to)], lo = Math.min(...levels), hi = Math.max(...levels);
  const [a, b] = h0 < h1 ? [lo, hi] : [hi, lo];
  const moved = (h) => rows[0].map((p) => [...add(p.slice(0, 3), scale(axis.dir, h - h0)), p[3] ?? 1]);
  const ends = [moved(a), moved(b)];
  const wall = along
    ? { ...srf, degV: 1, knotsV: [k0, k0, k1, k1], ctrlNet: ends[0].map((p, i) => [p, ends[1][i]]) }
    : { ...srf, degU: 1, knotsU: [k0, k0, k1, k1], ctrlNet: ends };
  const carried = (loop) => loop.map((uv) => {
    let h = height(surfacePoint(srf, uv[0], uv[1]));
    const m = moves.find((x) => Math.abs(h - x.from) <= 1e-3 * x.radius);
    if (m) h = m.to;
    const out = [uv[0], uv[1]];
    out[along] = k0 + (k1 - k0) * (h - a) / (b - a);
    return out;
  });
  return { ...face, srf: wall, trimLoop: carried(face.trimLoop ?? trivialTrimLoop(srf)), trimHoles: (face.trimHoles || []).map(carried) };
}

const RING_STEPS = 1024;

// The solid without the round fillets `ring` names. `unit` scales the faces drawn again.
function unring(faces, framed, out, across, turn, ring, unit, size) {
  const next = [], kept = [], sense = [];
  for (let i = 0; i < faces.length; i++) {
    if (ring.chain.has(i)) continue;
    let face = faces[i];
    const touched = ring.rings.filter((r) => [...r.faces].some((t) => neighbors(across, t).has(i)));
    if (touched.length) {
      const plane = surfacePlane(framed[i].srf, 1e-9 * size), cyl = surfaceCylinder(framed[i].srf, 1e-9 * size);
      if (plane) {
        const loops = [];
        for (let li = 0; li < across[i].length; li++) {
          const trim = li ? framed[i].trimHoles[li - 1] : framed[i].trimLoop ?? trivialTrimLoop(framed[i].srf);
          const points = trim.map(([u, v]) => surfacePoint(framed[i].srf, u, v));
          const beside = across[i][li].filter(Boolean);
          const on = touched.find((r) => beside.some((n) => r.faces.has(n.face)));
          if (!on) { loops.push(points); continue; }
          if (!beside.every((n) => on.faces.has(n.face))) return refuseAt('partway', [...on.faces][0]);
          const center = add(on.axis.point, scale(on.axis.dir, on.level));
          const off = sub(points[0], center), x = scale(off, 1 / length(off)), y = cross(on.axis.dir, x);
          let turned = 0;
          for (let k = 0; k < points.length; k++) turned += dot(on.axis.dir, cross(sub(points[k], center), sub(points[(k + 1) % points.length], center)));
          const way = Math.sign(turned);
          loops.push(Array.from({ length: RING_STEPS }, (_, k) => {
            const t = way * 2 * Math.PI * k / RING_STEPS;
            return add(center, add(scale(x, on.wall * Math.cos(t)), scale(y, on.wall * Math.sin(t))));
          }));
        }
        face = flatFace(plane, loops, faces[i].color);
        const [outer, ...holes] = [face.trimLoop, ...face.trimHoles];
        // The flat face's other holes must still lie inside its outline and clear of the new rim.
        if (!holesClear(outer, holes)) return refuseAt('hole', i);
      } else if (cyl && touched.every((r) => sameAxis(r.axis, cyl, size) && Math.abs(r.wall - cyl.radius) < 1e-6 * size)) {
        const height = (r, h) => dot(sub(add(r.axis.point, scale(r.axis.dir, h)), cyl.point), cyl.dir);
        face = carriedWall(framed[i], cyl, touched.map((r) => ({ from: height(r, r.level + r.up * r.radius), to: height(r, r.level), radius: r.radius })), size);
      } else return refuseAt('round', i);
      if (unit !== 1) face = { ...face, srf: scaleSurface(face.srf, unit) };
    }
    next.push(face);
    kept.push(i);
    sense.push(turn.sense[i]);
  }
  return sewnWithout(faces, turn, next, kept, sense, ring.chain);
}

// A refusal that names the face, counted from 1.
function refuseAt(kind, i) {
  const why = kind === 'curved' ? `face ${i + 1} beside the fillet is not flat; only a round fillet meets a cylinder`
    : kind === 'round' ? `face ${i + 1} must be flat, or a cylinder square to the flat face, to remove that fillet`
      : kind === 'never' ? `face ${i + 1} and its neighbor never meet; pick a fillet between faces at an angle`
        : kind === 'hole' ? `the outline of face ${i + 1} would cross a hole in it; remove that hole first`
        : `face ${i + 1}: ${WORDS[kind]}`;
  return { ok: false, kind, face: i, reason: why };
}

/**
 * The solid without the fillets or the holes `picks` (face indices) belong to:
 * { ok, faces, removed, kept, volume, before } — `kept[k]` the old index of new
 * face k, null for one made by drilling a crossing hole again — or { ok: false, kind, reason }.
 */
export function removeHole(faces, triangles, picks) {
  const list = Array.isArray(picks) ? picks : [picks];
  if (!list.length || list.some((i) => !faces[i])) return refuse('none');
  const body = { faces, triangles };
  const framed = frameSolid(body, modelUnit(body)).solid, out = outlineSolid(framed);
  if (out.naked.length) return refuse('open');
  const turn = orientFaces(out, (i) => outwardSense(framed, i));
  if (!turn.ok) return refuse('open');
  const across = edgesOf(out);
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const f of framed.faces) for (const row of f.srf.ctrlNet) for (const p of row) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  const size = length(sub(hi, lo));

  const fillet = filletOf(framed.faces, out, across, list, size);
  if (fillet && fillet.curved === undefined) return unfillet(faces, framed.faces, out, across, turn, fillet, modelUnit(body));
  // A wall in pieces round a slot's end runs smoothly into a flat side and a
  // round neighbor, as a fillet against a round face does: a hole that closes is
  // the reading taken.
  if (fillet) {
    const hole = unhole(faces, framed, body, out, across, turn, list, size);
    return hole.ok ? hole : refuseAt('curved', fillet.curved);
  }
  const ring = ringFilletOf(framed.faces, out, across, list, size);
  if (ring) return ring.refuse ? refuseAt(ring.refuse, ring.face) : unring(faces, framed.faces, out, across, turn, ring, modelUnit(body), size);
  return unhole(faces, framed, body, out, across, turn, list, size);
}

// The solid without the holes `list` picks into, or why not.
function unhole(faces, framed, body, out, across, turn, list, size) {

  const held = new Set();
  const take = (p) => {
    const own = new Set();
    flood(across, p, own);
    takeSteps(framed.faces, out, turn.sense, across, own, size);
    for (const i of own) held.add(i);
    return own;
  };
  const picked = new Set();
  for (const p of list) for (const i of take(p)) picked.add(i);
  const walls = holeWalls(framed.faces, out, turn.sense, size);
  // Faces a picked wall floods into may belong to the other hole, so the axes
  // picked are the ones of the faces clicked, or of what a clicked floor leads to.
  const seeds = list.flatMap((p) => (walls[p] ? [p] : [...picked].filter((i) => walls[i] && neighbors(across, p).has(i))));
  const groups = crossingHoles(framed.faces, out, across, walls, picked, size);
  let survivors = [];
  if (groups) {
    survivors = groups.filter((g) => !seeds.some((i) => sameAxis(g.axis, walls[i], size)));
    for (const g of groups) for (const i of g.walls) take(i);
  }
  const rods = [];
  for (const g of survivors) {
    const own = rodsOf(framed.faces, out, across, walls, held, g, size);
    if (!own) return refuse('crossing');
    const { color } = faces[[...g.walls][0]];
    rods.push(...(color ? own.map((f) => ({ ...f, color })) : own));
  }
  const flat = (i) => !!surfacePlane(framed.faces[i].srf, 1e-9 * size);
  // A flat face, or one with holes in it, is round a hole and not the wall of one.
  const host = (i) => flat(i) || out.faces[i].loops.length > 1;
  if (held.size === faces.length) return refuse(list.every(host) ? 'none' : 'leak');

  const kept = [], next = [];
  for (let i = 0; i < faces.length; i++) {
    if (held.has(i)) continue;
    const f = healed({ ...faces[i], trimHoles: faces[i].trimHoles || [] }, out.faces[i], across[i], held);
    if (!f) return refuse('leak');
    kept.push(i);
    next.push(f);
  }
  const fragment = (f, i) => ({ srf: f.srf, outer: f.trimLoop ?? null, holes: f.trimHoles || [], sense: turn.sense[i] });
  const sewn = closeFaces(next.map((f, k) => fragment(f, kept[k])));
  if (!sewn.ok) return refuse(list.every(host) ? 'none' : 'close');
  const before = measureKept(faces.map(fragment)).volume;
  let result = next, from = kept, volume = measureKept(next.map((f, k) => fragment(f, kept[k]))).volume;
  if (rods.length) {
    const unit = modelUnit(body);
    result = drilledAgain(next, unit === 1 ? rods : rods.map((rod) => rod.map((f) => ({ ...f, srf: scaleSurface(f.srf, unit) }))));
    if (!result) return refuse('crossing');
    from = result.map(() => null);
    volume = bodyVolume({ faces: result, triangles: trianglesOf(result) }).volume;
  }
  if (!(volume > before + 1e-12 * Math.abs(before))) return refuse('boss');
  return { ok: true, faces: result, removed: [...held].sort((a, b) => a - b), kept: from, volume, before };
}
