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
// The result is kept only when it sews into one closed solid holding more than
// the solid did.

import { outlineSolid, orientFaces } from './solidcut.mjs';
import { closeFaces, measureKept } from './solidbool.mjs';
import { outwardSense } from './solidsweep.mjs';
import { modelUnit, frameSolid } from './modelframe.mjs';
import { surfaceCylinder, surfacePlane } from './faceflux.mjs';
import { surfacePoint, surfacePointAndPartials } from './surface.mjs';
import { representativeInteriorPoint } from './facesplit.mjs';
import { trivialTrimLoop } from './trim.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const WORDS = {
  open: 'pick a face of a closed solid',
  none: 'no hole there; click the wall inside a hole',
  leak: 'the hole runs into a round or an edge; remove that first',
  boss: 'that stands out of the solid; click the wall inside a hole',
  close: 'the faces round the hole would not close; nothing changed',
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

/**
 * The solid without the holes `picks` (face indices) belong to:
 * { ok, faces, removed, kept, volume, before } — `kept[k]` the old index of new
 * face k — or { ok: false, kind, reason }.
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

  const held = new Set();
  for (const p of list) {
    const own = new Set();
    flood(across, p, own);
    takeSteps(framed.faces, out, turn.sense, across, own, size);
    for (const i of own) held.add(i);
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
  const volume = measureKept(next.map((f, k) => fragment(f, kept[k]))).volume;
  if (!(volume > before + 1e-12 * Math.abs(before))) return refuse('boss');
  return { ok: true, faces: next, removed: [...held].sort((a, b) => a - b), kept, volume, before };
}
