// Two solids cut along their shared curves, with one point per place.
//
// A face is cut in its own parameters, and a place where three faces meet is
// then computed once per face: three answers, each a chord's sag or a projection
// apart, that a sew has to guess back together. Here every boundary point is a
// node with one position and one number. A face's outline, a curve of
// intersection and a seam are lists of node numbers with a (u,v) beside each, and
// two faces meet along an edge when they name the same two nodes. Nothing is
// welded afterwards, so nothing depends on how close is close enough.
//
//   outlines   each solid's faces agree on their own shared edges first: the
//              two samplings of one rim are merged, whichever face they came from
//   ends       the curves ending at one place on an edge end at one node, and
//              the edge carries that node in both its faces
//   seams      a closed surface is its own rectangle of parameters. A curve
//              crossing the seam is divided there by a node that both copies of
//              the seam carry, so a loop that winds around is an ordinary cut
//              from border to border

import { domainOf } from './ssi.mjs';
import { surfacePoint, surfacePointAndPartials, surfaceClosure, closestPointOnSurface } from './surface.mjs';
import { trivialTrimLoop, signedArea2D, pointInUVPolygon } from './trim.mjs';
import { refineUVLoop, splitHoledRegion } from './booleansew.mjs';
import { splitFaceByCurves, representativeInteriorPoint } from './facesplit.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

export const NODE_WELD = 3e-5;   // two points this close are one node
const CURVE_SAG = 2e-3;          // a curve bows no further than this off the chord between two samples
export const EDGE_WELD = 1e-4;          // a point this close to an edge lies on it
const HEAL_STEPS = [1e-4, 1e-4, 1e-4, 3e-4, 3e-4, 1e-3, 1e-3, 2e-3, 2e-3, 4e-3, 4e-3];
const END_REACH = 5e-3;          // how far apart two curves may end on one rim and still be one corner
const SLIDE_REACH = 5e-2;        // and how far where the rim between them runs along both solids
const SAG_TURN = 0.4;            // a corner sharper than this is a corner, not a sampled curve

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// `find` looks only in the cells its reach touches, so cells several times that
// wide leave one or two to open along each axis.
// `most` is the document's tolerance in the frame's units: no two places further apart
// than that are made one. `applied` is the furthest anything has been moved.
function nodeTable(most = Infinity) {
  const weld = Math.min(NODE_WELD, most), cell = weld * 4;
  const points = [], grid = new Map(), alias = [], members = new Map(), allowed = new Map();
  const root = (i) => { while (alias[i] !== i) i = alias[i] = alias[alias[i]]; return i; };
  // Two cells may share a number: every answer is by distance, so a shared bucket
  // only holds a few more points to measure.
  const key = (x, y, z) => Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791);
  const table = {
    points, root, most, applied: 0,
    moved(d) { if (d > table.applied) table.applied = d; },
    // A node on a face whose file records looser edges may be moved as far as those say.
    widest: most,
    allow(i, far) { const r = root(i); if (far > (allowed.get(r) ?? most)) { allowed.set(r, far); table.widest = Math.max(table.widest, far); } },
    limit: (i) => allowed.get(root(i)) ?? most,
    find(p, tol = weld) {
      let best = -1, d = tol;
      const x0 = Math.floor((p[0] - tol) / cell), x1 = Math.floor((p[0] + tol) / cell), y0 = Math.floor((p[1] - tol) / cell), y1 = Math.floor((p[1] + tol) / cell), z0 = Math.floor((p[2] - tol) / cell), z1 = Math.floor((p[2] + tol) / cell);
      for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) {
        const held = grid.get(key(x, y, z));
        if (held) for (const i of held) { const r = root(i), e = dist(points[r], p); if (e <= d) { d = e; best = r; } }
      }
      return best;
    },
    create(p) {
      const i = points.length;
      points.push(p.slice()); alias.push(i);
      const k = key(Math.floor(p[0] / cell), Math.floor(p[1] / cell), Math.floor(p[2] / cell));
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(i);
      return i;
    },
    at(p) { const i = this.find(p); return i < 0 ? this.create(p) : i; },
    // False, and nothing changed, where a corner would end further than `most` from where it was.
    merge(a, b) {
      a = root(a); b = root(b);
      if (a === b) return true;
      const keep = Math.min(a, b), gone = Math.max(a, b), moving = members.get(gone) ?? [gone];
      let far = 0;
      for (const i of moving) far = Math.max(far, dist(points[i], points[keep]));
      const limit = Math.max(table.limit(a), table.limit(b));
      if (far > limit) return false;
      table.moved(far);
      alias[gone] = keep;
      table.allow(keep, limit);
      members.set(keep, [...(members.get(keep) ?? [keep]), ...moving]);
      return true;
    },
  };
  return table;
}

const edgeKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);

// Which borders of a surface's rectangle are one place: a closed direction's two
// ends are one seam, and a border with no length is a pole.
function cutFrame(srf) {
  const d = domainOf(srf), c = surfaceClosure(srf);
  const flat = (fixed, isU) => {
    const p0 = surfacePoint(srf, isU ? fixed : d.uMin, isU ? d.vMin : fixed);
    for (let i = 1; i <= 8; i++) { const t = i / 8; if (dist(p0, surfacePoint(srf, isU ? fixed : d.uMin + (d.uMax - d.uMin) * t, isU ? d.vMin + (d.vMax - d.vMin) * t : fixed)) > 1e-9) return false; }
    return true;
  };
  return {
    lo: [d.uMin, d.vMin], hi: [d.uMax, d.vMax], closed: [c.closedU, c.closedV],
    poles: [[flat(d.uMin, true), flat(d.uMax, true)], [flat(d.vMin, false), flat(d.vMax, false)]],
  };
}

// ---- A solid's own edges

// The steps two faces of a solid already take between the same two nodes while
// their surfaces part between them: a cut's own samples. A point put into one
// face's copy lies on its straight line in (u,v), not on the curve, and the other
// face would have to leave its surface to take it.
function agreedSteps(solid, most) {
  const ids = nodeTable(most), uses = new Map(), steps = [];
  for (const f of solid.faces) for (const loop of [f.trimLoop, ...(f.trimHoles || [])]) {
    if (!loop) continue;
    const id = loop.map((p) => ids.at(surfacePoint(f.srf, p[0], p[1])));
    loop.forEach((a, i) => {
      const j = (i + 1) % loop.length, b = loop[j];
      if (id[i] === id[j]) return;
      const k = edgeKey(id[i], id[j]);
      if (!uses.has(k)) uses.set(k, []);
      uses.get(k).push(surfacePoint(f.srf, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2));
      steps.push([a, k]);
    });
  }
  return new Set(steps.filter(([, k]) => { const m = uses.get(k); return m.length === 2 && dist(m[0], m[1]) > EDGE_WELD; }).map(([a]) => a));
}

function prepareFace(face, index, nodes, agreed) {
  const srf = face.srf, frame = cutFrame(srf);
  const raw = [face.trimLoop ?? trivialTrimLoop(srf), ...(face.trimHoles || [])];
  const loops = raw.map((loop, li) => {
    let uv = loop.slice();
    if (uv.length > 1 && Math.hypot(uv[0][0] - uv[uv.length - 1][0], uv[0][1] - uv[uv.length - 1][1]) < 1e-12) uv.pop();
    // Middle of each closed direction, so the rectangle can be halved there.
    for (const ax of [0, 1]) if (frame.closed[ax]) uv = withLine(uv, ax, (frame.lo[ax] + frame.hi[ax]) / 2, agreed);
    // Points are added to every step but the agreed ones.
    const given = new Set(uv);
    let keep = true;
    // The surface's own shape decides where its points go: samples noted on it while it
    // was made are not in a saved file, and the same cut must come out of both.
    const { boundarySampleParams, ...shape } = srf;
    const full = followSurface(srf, refineUVLoop(shape, uv, EDGE_WELD));
    uv = full.filter((p) => { if (given.has(p)) { keep = !agreed.has(p); return true; } return keep; }).map((p) => p.slice());
    if ((signedArea2D(uv) > 0) !== (li === 0)) uv = uv.slice().reverse();
    return uv.map((p) => ({ uv: p, id: nodes.at(surfacePoint(srf, p[0], p[1])) }));
  });
  return { srf, index, frame, loops, trimmed: !!face.trimLoop };
}

// A straight step in (u,v) is a curve on a curved face. One that bows further off
// its own chord than an edge is wide gets points until it does not.
function followSurface(srf, uv) {
  const out = [];
  const put = (a, A, b, B, deep) => {
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], M = surfacePoint(srf, m[0], m[1]);
    const ab = sub(B, A), l2 = dot(ab, ab), t = l2 > 0 ? Math.max(0, Math.min(1, dot(sub(M, A), ab) / l2)) : 0;
    if (deep > 9 || dist(M, add(A, scale(ab, t))) <= EDGE_WELD) return;
    put(a, A, m, M, deep + 1); out.push(m); put(m, M, b, B, deep + 1);
  };
  const P = uv.map((p) => surfacePoint(srf, p[0], p[1]));
  uv.forEach((a, i) => { const j = (i + 1) % uv.length; out.push(a); put(a, P[i], uv[j], P[j], 0); });
  return out;
}

// A loop with a point wherever it crosses one parameter line.
function withLine(uv, ax, value, agreed = null) {
  const out = [];
  uv.forEach((p, i) => {
    const q = uv[(i + 1) % uv.length];
    out.push(p);
    const a = p[ax] - value, b = q[ax] - value;
    if ((a < 0 && b > 0) || (a > 0 && b < 0)) { const t = a / (a - b), x = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]; x[ax] = value; if (agreed && agreed.has(p)) agreed.add(x); out.push(x); }
  });
  return out;
}

// Every edge of a solid by its two nodes, and how many times faces run along it.
function edgeUses(faces, nodes) {
  const uses = new Map();
  faces.forEach((f) => f.loops.forEach((loop, li) => loop.forEach((a, i) => {
    const b = loop[(i + 1) % loop.length], x = nodes.root(a.id), y = nodes.root(b.id);
    if (x === y) return;
    const k = edgeKey(x, y);
    if (!uses.has(k)) uses.set(k, []);
    uses.get(k).push({ f, li, i });
  })));
  return uses;
}

// How far a sampled curve may bow off the chord of edge i, read from how much the
// outline turns at its two ends. A sharp corner is not a bow.
function sagOf(loop, i, nodes) {
  const n = loop.length, P = (k) => nodes.points[nodes.root(loop[(k + n) % n].id)];
  const turn = (a, b, c) => { const x = sub(b, a), y = sub(c, b), l = length(x) * length(y); return l > 0 ? Math.acos(Math.max(-1, Math.min(1, dot(x, y) / l))) : 0; };
  const t = [turn(P(i - 1), P(i), P(i + 1)), turn(P(i), P(i + 1), P(i + 2))].filter((x) => x < SAG_TURN);
  return t.length ? Math.max(...t) * dist(P(i), P(i + 1)) / 8 : 0;
}

// The (u,v) of a point on one edge of a face: on the edge's own chord in (u,v)
// when the point lies on that chord's image, else its nearest surface point.
function onEdgeUV(face, a, b, p) {
  const at = (t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const d = (t) => { const q = at(t); return dist(surfacePoint(face.srf, q[0], q[1]), p); };
  // The foot of the perpendicular, from the chord's own guess.
  const foot = (t0) => {
    let t = t0;
    for (let k = 0; k < 8; k++) {
      const h = 1e-6, x = Math.max(0, t - h), y = Math.min(1, t + h), P0 = surfacePoint(face.srf, ...at(x)), T = scale(sub(surfacePoint(face.srf, ...at(y)), P0), 1 / (y - x));
      const step = dot(sub(p, surfacePoint(face.srf, ...at(t))), T) / dot(T, T);
      if (!Number.isFinite(step)) return null;
      const next = Math.max(0, Math.min(1, t + step));
      if (Math.abs(next - t) < 1e-13) return next;
      t = next;
      if (k > 1 && Math.abs(step) < 1e-10) return t;
    }
    return null;
  };
  const A = surfacePoint(face.srf, a[0], a[1]), AB = sub(surfacePoint(face.srf, b[0], b[1]), A), g = dot(sub(p, A), AB) / dot(AB, AB);
  let t = Number.isFinite(g) ? foot(Math.max(0, Math.min(1, g))) : null;
  if (t === null || d(t) > EDGE_WELD * 30) {
    // A long or folded edge: look along all of it.
    let best = 0, bd = Infinity;
    for (let i = 0; i <= 16; i++) { const e = d(i / 16); if (e < bd) { bd = e; best = i / 16; } }
    let lo = Math.max(0, best - 1 / 16), hi = Math.min(1, best + 1 / 16);
    for (let k = 0; k < 44; k++) { const x = lo + (hi - lo) * 0.382, y = lo + (hi - lo) * 0.618; if (d(x) < d(y)) hi = y; else lo = x; }
    t = foot((lo + hi) / 2) ?? (lo + hi) / 2;
  }
  const e = d(t), q = at(t);
  const onBorder = [0, 1].some((ax) => a[ax] === b[ax] && (a[ax] === face.frame.lo[ax] || a[ax] === face.frame.hi[ax]));
  if (onBorder || e <= 1e-7) return { t, uv: q, off: e };
  const c = closestPointOnSurface(face.srf, p), uv = [c.u, c.v];
  // The two sides of a closed direction are one place: the point stays on the edge's.
  for (const k of [0, 1]) if (face.frame.closed[k] && Math.abs(uv[k] - q[k]) > (face.frame.hi[k] - face.frame.lo[k]) / 2) uv[k] = uv[k] - face.frame.lo[k] < face.frame.hi[k] - uv[k] ? face.frame.hi[k] : face.frame.lo[k];
  return { t, uv, off: e };
}

function insertNodes(faces, adds, nodes) {
  if (!adds.size) return;
  // A face takes a node only where its own surface passes through it, and an edge
  // takes it in every face beside it or in none.
  const off = new Set(), taken = new Map();
  const loops = faces.map((f) => f.loops.map((loop) => loop.map((a, i) => {
    const b = loop[(i + 1) % loop.length], x = nodes.root(a.id), y = nodes.root(b.id);
    const key = x === y ? null : edgeKey(x, y), list = key && adds.get(key);
    if (!list) return null;
    const put = [];
    for (const id of list) {
      const r = nodes.root(id);
      if (r === x || r === y || put.some((q) => q.id === r)) continue;
      const at = onEdgeUV(f, a.uv, b.uv, nodes.points[r]), gap = dist(surfacePoint(f.srf, at.uv[0], at.uv[1]), nodes.points[r]);
      if (gap > Math.max(nodes.most, f.reach ?? 0)) off.add(`${key}:${r}`);
      else put.push({ id: r, gap, ...at });
    }
    return { key, put: put.sort((q, r) => q.t - r.t) };
  })));
  faces.forEach((f, n) => {
    f.loops = f.loops.map((loop, li) => {
      const out = [];
      loop.forEach((a, i) => {
        out.push(a);
        const step = loops[n][li][i];
        if (step) for (const q of step.put) if (!off.has(`${step.key}:${q.id}`)) { nodes.moved(q.gap); out.push({ uv: q.uv, id: q.id }); }
      });
      return unfolded(out, f.frame, nodes);
    });
  });
}

// A corner healed onto the one beside it is there twice, a rounding apart, and the
// outline would cross itself between the two. A pole's copies stand apart in (u,v).
function once(loop, frame, nodes) {
  const eps = [0, 1].map((k) => 1e-9 * (frame.hi[k] - frame.lo[k]));
  const out = loop.filter((b, i) => { const a = loop[(i + loop.length - 1) % loop.length]; return nodes.root(a.id) !== nodes.root(b.id) || Math.abs(a.uv[0] - b.uv[0]) > eps[0] || Math.abs(a.uv[1] - b.uv[1]) > eps[1]; });
  return out.length > 2 && out.length < loop.length ? out : loop;
}

// An outline that steps to a node and straight back to the same place runs along
// one edge twice and bounds nothing there. A seam's two copies stand apart in (u,v).
function unfolded(loop, frame, nodes) {
  const eps = [0, 1].map((k) => 1e-6 * (frame.hi[k] - frame.lo[k]));
  let out = loop;
  for (let again = true; again && out.length > 4;) {
    again = false;
    for (let i = 0; i < out.length && out.length > 4; i++) {
      const n = out.length, a = out[i], c = out[(i + 2) % n];
      if (nodes.root(a.id) !== nodes.root(c.id) || Math.abs(a.uv[0] - c.uv[0]) > eps[0] || Math.abs(a.uv[1] - c.uv[1]) > eps[1]) continue;
      const x = (i + 1) % n, y = (i + 2) % n;
      out = out.filter((_, k) => k !== x && k !== y);
      again = true; i--;
      if (x < i || y < i) break;
    }
  }
  return out;
}

/**
 * A solid's faces with outlines that agree: every edge named by the same two
 * nodes in both faces beside it. `naked` lists edges that still have no partner,
 * empty for a closed solid; `gape` is how far apart two faces' copies of one
 * edge were allowed to be.
 */
function prepareSolid(solid, nodes, follow = false, stretch = false, flush = 0) {
  const agreed = follow ? new Set() : agreedSteps(solid, nodes.most), keeps = agreed.size > 0, faces = solid.faces.map((f, i) => prepareFace(f, i, nodes, agreed));
  // `reach` on a face is in flushes: how far its own file says its edges stand off.
  if (flush) solid.faces.forEach((face, i) => {
    const far = (face.reach ?? 0) * flush;
    if (!(far > nodes.most)) return;
    faces[i].reach = far;
    stretch = true;
    for (const loop of faces[i].loops) for (const c of loop) nodes.allow(c.id, far);
  });
  let naked = [], gape = Math.min(EDGE_WELD, nodes.most);
  // A face fitted to another's rim misses it by its fitting error, so what is still
  // unpaired is tried again a little wider, never wider than a solid may gape.
  // The last round only counts what the one before it left open.
  // Two points next to each other on one face are two places: each goes to its own
  // mate on the face beside, and only where that closes nothing are they one.
  // A tolerant sew goes on to the widest gap it was given.
  const steps = stretch && nodes.widest > HEAL_STEPS.at(-1) ? [...HEAL_STEPS, nodes.most, nodes.most] : HEAL_STEPS;
  for (const [weld, apart] of [...steps.flatMap((w) => [[Math.min(w, nodes.most), true], [Math.min(w, nodes.most), false]]), [0, false]]) {
    const uses = edgeUses(faces, nodes);
    naked = [...uses].filter(([, u]) => u.length === 1).map(([k, u]) => ({ key: k, ...u[0] }));
    if (!naked.length || !weld) break;
    gape = weld;
    // Only the ends of unpaired edges can be what an unpaired edge is missing.
    const ends = new Map();
    for (const e of naked) for (const k of [0, 1]) {
      const id = nodes.root(e.f.loops[e.li][(e.i + k) % e.f.loops[e.li].length].id);
      if (!ends.has(id)) ends.set(id, new Set());
      ends.get(id).add(`${e.f.index}`);
    }
    const list = [...ends.keys()].map((id) => ({ id, p: nodes.points[id] })).sort((a, b) => a.p[0] - b.p[0]);
    const adds = new Map(), next = new Set(), members = new Map(), pairs = [];
    if (apart) for (const e of naked) { const l = e.f.loops[e.li]; next.add(edgeKey(nodes.root(l[e.i].id), nodes.root(l[(e.i + 1) % l.length].id))); }
    const held = (id) => members.get(nodes.root(id)) ?? [nodes.root(id)];
    const canJoin = (x, y) => nodes.root(x) !== nodes.root(y) && !held(x).some((i) => held(y).some((j) => next.has(edgeKey(i, j))));
    let merged = 0;
    for (const e of naked) {
      const loop = e.f.loops[e.li], a = loop[e.i], b = loop[(e.i + 1) % loop.length];
      const ia = nodes.root(a.id), ib = nodes.root(b.id), A = nodes.points[ia], B = nodes.points[ib];
      // The last, widest rounds reach as far as the face's own file does.
      const own = stretch && weld >= nodes.most ? e.f.reach ?? 0 : 0;
      const sag = sagOf(loop, e.i, nodes), tol = Math.max(weld, sag * 2, own);
      const lo = Math.min(A[0], B[0]) - tol, hi = Math.max(A[0], B[0]) + tol, ab = sub(B, A), l2 = dot(ab, ab);
      let s = 0, t = list.length;
      while (s < t) { const m = (s + t) >> 1; if (list[m].p[0] < lo) s = m + 1; else t = m; }
      for (; s < list.length && list[s].p[0] <= hi; s++) {
        const { id, p } = list[s];
        if (id === ia || id === ib || nodes.root(id) !== id) continue;
        // Two faces' copies of one corner may miss each other by a chord's sag: put
        // beside each other on the rim they would leave an edge of that length.
        const dA = dist(p, A), dB = dist(p, B);
        const copy = (q, d) => d <= Math.min(tol, Math.max(weld * 3, own), Math.max(nodes.most, own)) && ![...(ends.get(q) ?? [])].some((x) => ends.get(id).has(x));
        const atA = dA <= Math.max(weld, own) || copy(ia, dA), atB = dB <= Math.max(weld, own) || copy(ib, dB);
        if (atA || atB) {
          if (!apart) { if (nodes.merge(id, dA <= dB ? ia : ib)) merged++; continue; }
          if (atA) pairs.push([dA, id, ia]);
          if (atB) pairs.push([dB, id, ib]);
          continue;
        }
        const h = dot(sub(p, A), ab) / l2;
        if (h <= 0 || h >= 1) continue;
        const off = dist(p, add(A, scale(ab, h)));
        if (off > tol && (off > 0.3 * Math.sqrt(l2) || onEdgeUV(e.f, a.uv, b.uv, p).off > tol)) continue;
        // Off the chord, so the point must belong to another face's copy of it.
        if (off > weld && [...ends.get(id)].every((x) => x === `${e.f.index}`)) continue;
        if (!adds.has(e.key)) adds.set(e.key, []);
        adds.get(e.key).push(id);
      }
    }
    for (const [, x, y] of pairs.sort((p, q) => p[0] - q[0])) {
      if (!canJoin(x, y)) continue;
      const all = [...held(x), ...held(y)];
      if (!nodes.merge(x, y)) continue;
      merged++;
      members.set(nodes.root(y), all);
    }
    if (!adds.size && !merged) continue;
    insertNodes(faces, adds, nodes);
  }
  const open = naked.map((e) => { const l = e.f.loops[e.li]; const run = [nodes.points[nodes.root(l[e.i].id)], nodes.points[nodes.root(l[(e.i + 1) % l.length].id)]]; run.face = e.f.index; return run; });
  for (const f of faces) f.loops = f.loops.map((l) => once(l, f.frame, nodes));
  return { faces, gape, keeps, naked: open };
}

const BOUNDARY_STEPS = 12;       // pieces a boundary step is looked along where the other face's edge bends
const MEET_ROUNDS = 80;          // alternating projections before two surfaces are said not to meet

// A point on every one of `surfaces`, found from `from` by projecting onto each in
// turn; null where they pass each other by more than `near`.
function onEvery(surfaces, from, near) {
  let p = from;
  for (let k = 0; k < MEET_ROUNDS; k++) {
    let moved = 0;
    for (const srf of surfaces) { const c = closestPointOnSurface(srf, p), q = surfacePoint(srf, c.u, c.v); moved = Math.max(moved, dist(p, q)); p = q; }
    if (moved <= near * 1e-3) break;
  }
  return surfaces.every((srf) => closestPointOnSurface(srf, p).distance <= near) ? p : null;
}

/**
 * Faces whose outlines stop short of each other, brought together along their own
 * surfaces: a corner of one outline lying within `reach` of another face's outline
 * moves, on its own surface, to where those surfaces meet. A corner moves only
 * where every surface beside it passes within `most` of the new place, so faces
 * that truly stand apart stay apart. Returns the faces, or null where none moved.
 */
export function bringTogether(faces, reach, most) {
  const rect = (srf) => { const d = domainOf(srf); return [[d.uMin, d.vMin], [d.uMax, d.vMin], [d.uMax, d.vMax], [d.uMin, d.vMax]]; };
  const at = (srf, uv) => surfacePoint(srf, uv[0], uv[1]);
  const outlines = faces.map((f) => {
    const loops = [f.trimLoop ?? rect(f.srf), ...(f.trimHoles || [])];
    const segments = [], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const loop of loops) loop.forEach((a, i) => {
      const b = loop[(i + 1) % loop.length];
      let p = at(f.srf, a);
      for (let k = 1; k <= BOUNDARY_STEPS; k++) {
        const q = at(f.srf, [a[0] + (b[0] - a[0]) * k / BOUNDARY_STEPS, a[1] + (b[1] - a[1]) * k / BOUNDARY_STEPS]);
        segments.push([p, q]);
        for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], p[c], q[c]); hi[c] = Math.max(hi[c], p[c], q[c]); }
        p = q;
      }
    });
    // Boxes over runs of segments, so a point is measured only against those near it.
    const runs = [];
    for (let s = 0; s < segments.length; s += BOUNDARY_STEPS) {
      const run = segments.slice(s, s + BOUNDARY_STEPS), low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
      for (const seg of run) for (const p of seg) for (let c = 0; c < 3; c++) { low[c] = Math.min(low[c], p[c]); high[c] = Math.max(high[c], p[c]); }
      runs.push({ run, lo: low, hi: high });
    }
    return { loops, runs, lo, hi };
  });
  const nearestOn = (o, p) => {
    const clear = (box) => p[0] < box.lo[0] - reach || p[0] > box.hi[0] + reach || p[1] < box.lo[1] - reach || p[1] > box.hi[1] + reach || p[2] < box.lo[2] - reach || p[2] > box.hi[2] + reach;
    if (clear(o)) return null;
    let best = null;
    for (const r of o.runs) {
      if (clear(r)) continue;
      for (const [a, b] of r.run) {
        const ab = sub(b, a), l = dot(ab, ab), t = l > 0 ? Math.max(0, Math.min(1, dot(sub(p, a), ab) / l)) : 0, q = add(a, scale(ab, t)), d = dist(p, q);
        if (d <= reach && (!best || d < best.d)) best = { d, q };
      }
    }
    return best;
  };
  let moved = 0;
  const out = faces.map((f, i) => {
    const { srf } = f, d = domainOf(srf), c = surfaceClosure(srf), span = [d.uMax - d.uMin, d.vMax - d.vMin], lo = [d.uMin, d.vMin], hi = [d.uMax, d.vMax];
    let changed = false;
    const loops = outlines[i].loops.map((loop) => loop.map((uv) => {
      const p = at(srf, uv), beside = [];
      outlines.forEach((o, j) => { if (j === i) return; const n = nearestOn(o, p); if (n) beside.push({ j, ...n }); });
      beside.sort((a, b) => a.d - b.d);
      if (!beside.length || beside[beside.length - 1].d <= NODE_WELD) return uv;
      // A corner is on three surfaces where three faces are within reach; where
      // they do not all meet, it is the edge it shares with the nearest.
      let target = null, mate = null;
      for (const n of [Math.min(beside.length, 2), 1]) {
        const others = beside.slice(0, n);
        const from = others.reduce((m, o) => add(m, scale(sub(o.q, p), 1 / (n + 1))), p);
        target = onEvery([srf, ...others.map((o) => faces[o.j].srf)], from, most);
        if (target && dist(target, p) <= reach) { mate = others; break; }
      }
      if (!mate || dist(target, p) <= NODE_WELD) return uv;
      const hit = closestPointOnSurface(srf, target), to = [hit.u, hit.v];
      // Across a closed direction the two sides are one place: stay on this one.
      [c.closedU, c.closedV].forEach((closed, k) => { if (closed && Math.abs(to[k] - uv[k]) > span[k] / 2) to[k] = uv[k] - lo[k] < hi[k] - uv[k] ? lo[k] : hi[k]; });
      if (!(dist(at(srf, to), target) <= most)) return uv;
      changed = true;
      return to;
    }));
    if (!changed) return f;
    moved++;
    return { ...f, trimLoop: loops[0], trimHoles: loops.slice(1) };
  });
  return moved ? out : null;
}


/** One solid's outlines on a node table of their own: { nodes, faces, gape, naked }. */
export function outlineSolid(solid, most, stretch, flush) {
  const nodes = nodeTable(most);
  return { nodes, ...prepareSolid(solid, nodes, false, stretch, flush) };
}

/**
 * Which way out each face of an outlined solid looks (+1 along Su x Sv): two faces
 * beside one edge run along it opposite ways, so one face of a shell settles the
 * rest. `ask(i)` answers for the one, +1 or -1 or null.
 * Returns { ok, sense, shells, uses, key } or { ok: false, reason, edges }.
 */
export function orientFaces(out, ask) {
  const { nodes, faces } = out, uses = edgeUses(faces, nodes), next = faces.map(() => []);
  const many = [];
  for (const [k, u] of uses) {
    if (u.length !== 2) { if (u.length > 2) many.push(k); continue; }
    if (u[0].f === u[1].f) continue;
    const start = (x) => nodes.root(x.f.loops[x.li][x.i].id), along = start(u[0]) === start(u[1]) ? -1 : 1;
    next[u[0].f.index].push([u[1].f.index, along]); next[u[1].f.index].push([u[0].f.index, along]);
  }
  if (many.length) return { ok: false, reason: `${many.length} of its edges have more than two faces`, edges: many.map((k) => k.split('|').map((i) => nodes.points[i])) };
  const sense = faces.map(() => 0), shells = [];
  for (let s = 0; s < faces.length; s++) {
    if (sense[s]) continue;
    const group = [s], rel = new Map([[s, 1]]);
    for (let h = 0; h < group.length; h++) for (const [j, way] of next[group[h]]) {
      const w = rel.get(group[h]) * way;
      if (!rel.has(j)) { rel.set(j, w); group.push(j); } else if (rel.get(j) !== w) return { ok: false, reason: 'its faces cannot all look outward', edges: [] };
    }
    let first = null;
    for (const i of group) { const a = ask(i); if (a) { first = a * rel.get(i); break; } }
    if (!first) return { ok: false, reason: 'which way its faces look could not be told', edges: [] };
    for (const i of group) sense[i] = first * rel.get(i);
    shells.push(group);
  }
  return { ok: true, sense, shells, uses, key: edgeKey };
}

/** The rims an outlined body is open at: closed runs of points, each along edges with one face, and how many runs do not close. */
export function openRims(out) {
  const { nodes } = out, next = new Map(), rims = [];
  for (const u of edgeUses(out.faces, nodes).values()) if (u.length === 1) {
    const l = u[0].f.loops[u[0].li], a = nodes.root(l[u[0].i].id), b = nodes.root(l[(u[0].i + 1) % l.length].id);
    if (a === b) continue;
    for (const [p, q] of [[a, b], [b, a]]) { if (!next.has(p)) next.set(p, []); next.get(p).push(q); }
  }
  let loose = 0;
  const seen = new Set();
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const run = [start]; let shut = next.get(start).length === 2;
    seen.add(start);
    for (let at = start; ;) { const to = next.get(at).find((x) => !seen.has(x)); if (to === undefined) { shut = shut && next.get(at).includes(start) && run.length > 2; break; } if (next.get(to).length !== 2) shut = false; seen.add(to); run.push(to); at = to; }
    if (shut) rims.push(run.map((i) => nodes.points[i])); else loose++;
  }
  return { rims, loose };
}

/** Faces whose outlines are node lists already, [{ srf, loops: [[{ uv, id }]], whole }], in the shape `outlineSolid` gives. */
export function outlineFrom(nodes, list) {
  return { nodes, naked: [], faces: list.map((f, index) => ({ srf: f.srf, index, frame: cutFrame(f.srf), loops: f.loops, trimmed: !f.whole })) };
}

/** Outlined faces with their simple node loops, as `cutSolids` gives them, uncut. */
export function wholeFragments(out) {
  const list = [];
  for (const f of out.faces) { const c = cutFace(f, [], out.nodes); if (!c.ok) return { ok: false, reason: c.reason }; list.push(...c.fragments.map((fr) => ({ ...fr, faceIndex: f.index }))); }
  return { ok: true, fragments: list };
}

/** Both solids' outlines on one node table. `follow` puts points on the steps their faces share too. */
export function prepareSolids(solidA, solidB, follow = false, most) {
  const nodes = nodeTable(most);
  const a = prepareSolid(solidA, nodes, follow), b = prepareSolid(solidB, nodes, follow);
  const asFace = (f) => {
    const loops = f.loops.map((l) => l.map((x) => x.uv));
    const outline = f.loops.map((l) => l.map((x) => ({ uv: x.uv, p: nodes.points[nodes.root(x.id)] })));
    return f.trimmed ? { srf: f.srf, trimLoop: loops[0], trimHoles: loops.slice(1), outline } : { srf: f.srf, outline };
  };
  return { nodes, a, b, facesA: a.faces.map(asFace), facesB: b.faces.map(asFace) };
}

// The nearest edge of a face's outline to a point: { a, b, d, sag, id } where id
// is the node at that place if there is one already.
function nearestEdge(face, p, nodes) {
  let best = null;
  face.loops.forEach((loop) => loop.forEach((x, i) => {
    const y = loop[(i + 1) % loop.length], ia = nodes.root(x.id), ib = nodes.root(y.id), A = nodes.points[ia], B = nodes.points[ib];
    let d, t = 0;
    if (ia === ib) d = dist(p, A);
    else { const ab = sub(B, A); t = Math.max(0, Math.min(1, dot(sub(p, A), ab) / dot(ab, ab))); d = dist(p, add(A, scale(ab, t))); }
    if (!best || d < best.d) best = { d, loop, i, a: ia, b: ib, A, B };
  }));
  if (best) { best.key = edgeKey(best.a, best.b); best.sag = sagOf(best.loop, best.i, nodes); best.len = dist(best.A, best.B); }
  return best;
}

// ---- Curves as node lists


// Divide a run wherever it passes a closed direction's seam or middle line, and
// through a pole. `side` is 0 for the first surface's (u,v), 1 for the second's.
function divideAtLines(run, side, frame, srf, between, most) {
  const nodeWeld = Math.min(NODE_WELD, most);
  const get = (s) => (side === 0 ? [s.u1, s.v1] : [s.u2, s.v2]);
  const set = (s, ax, v) => { const k = `${'uv'[ax]}${side + 1}`; s[k] = v; };
  // Samples on a line already are put on it exactly.
  const settle = (ax) => {
    const lo = frame.lo[ax], hi = frame.hi[ax], span = hi - lo;
    for (const s of run) {
      const x = get(s)[ax];
      for (const v of [lo, hi, (lo + hi) / 2]) if (x !== v && Math.abs(x - v) < 1e-2 * span) {
        const uv = get(s); uv[ax] = v;
        // An end already stands on a shared node, up to a chord's sag off the line.
        if (dist(surfacePoint(srf, uv[0], uv[1]), s.point) <= (s.id === undefined ? nodeWeld : Math.min(EDGE_WELD * 4, most))) set(s, ax, v);
      }
    }
  };
  for (const ax of [0, 1]) {
    if (!frame.closed[ax]) continue;
    const lo = frame.lo[ax], hi = frame.hi[ax], span = hi - lo, mid = (lo + hi) / 2, o = 1 - ax;
    const atPole = (s) => { const v = get(s)[o]; return (frame.poles[o][0] && Math.abs(v - frame.lo[o]) < 1e-9 * (frame.hi[o] - frame.lo[o])) || (frame.poles[o][1] && Math.abs(v - frame.hi[o]) < 1e-9 * (frame.hi[o] - frame.lo[o])); };
    // Close to a pole the parameter swings between two samples. Halve such a step
    // until it is small or the pole itself is on it.
    for (let i = 0, guard = 0; i + 1 < run.length && guard < 4000; guard++) {
      const a = run[i], b = run[i + 1];
      if (atPole(a) || atPole(b)) { i++; continue; }
      const raw = Math.abs(get(a)[ax] - get(b)[ax]), step = Math.min(raw, span - raw);
      if (step < span * 0.12) { i++; continue; }
      let hit = null;
      for (const e of [0, 1]) if (frame.poles[o][e]) {
        const uv = [lo, lo]; uv[o] = e ? frame.hi[o] : frame.lo[o]; uv[ax] = lo;
        const P = surfacePoint(srf, uv[0], uv[1]), ab = sub(b.point, a.point), t = dot(sub(P, a.point), ab) / dot(ab, ab);
        if (t > 0 && t < 1 && dist(P, add(a.point, scale(ab, t))) < Math.max(nodeWeld, 0.02 * length(ab)) && dist(P, nearestOn(a, b, P, between)) <= nodeWeld) hit = { P, uv };
      }
      if (hit) {
        const m = { ...a, ...between(a, b, 0.5), point: hit.P };
        if (side === 0) [m.u1, m.v1] = hit.uv; else [m.u2, m.v2] = hit.uv;
        run.splice(i + 1, 0, m); i += 2; continue;
      }
      const m = dist(a.point, b.point) > 1e-7 ? between(a, b, 0.5) : null;
      if (!m) { i++; continue; }
      run.splice(i + 1, 0, m);
    }
    const put = (i, value, f) => {
      let p = run[i], q = run[i + 1], s = null;
      for (let k = 0; k < 60; k++) {
        const m = between(p, q, 0.5);
        if (!m) break;
        s = m;
        const e = f(get(m)[ax]);
        if (Math.abs(e) < 1e-13 * span) break;
        if (e < 0 === f(get(p)[ax]) < 0) p = m; else q = m;
        if (dist(p.point, q.point) < 1e-11) break;
      }
      if (!s) return 0;
      s = { ...s };
      set(s, ax, value);
      const uv = get(s);
      s.point = surfacePoint(srf, uv[0], uv[1]);
      if (dist(s.point, run[i].point) <= nodeWeld) { set(run[i], ax, value); return 0; }
      if (dist(s.point, run[i + 1].point) <= nodeWeld) { set(run[i + 1], ax, value); return 0; }
      run.splice(i + 1, 0, s);
      return 1;
    };
    settle(ax);
    const onSeam = (x) => x === lo || x === hi;
    for (let i = 0; i + 1 < run.length; i++) {
      const x = get(run[i])[ax], y = get(run[i + 1])[ax];
      if (onSeam(x) || onSeam(y) || atPole(run[i]) || atPole(run[i + 1])) continue;
      if (Math.abs(x - y) > span / 2) { const up = (v) => { let w = v - lo; if (w > span / 2) w -= span; return w; }; i += put(i, lo, up); continue; }
      if ((x - mid) * (y - mid) < 0) i += put(i, mid, (v) => v - mid);
    }
  }
  // A point put on one direction's line may stand on the other's as well.
  if (frame.closed[0] && frame.closed[1]) settle(0);
  return run;
}

// Where a surface's pieces join (a knot as full as the degree, a line meeting an
// arc in a profile) its curvature may jump, and so may a curve's that crosses
// there: a sample stands at every such place, so no step spans two pieces.
function stopAtJoints(run, side, srf, between) {
  const at = (s, ax) => (side === 0 ? [s.u1, s.v1] : [s.u2, s.v2])[ax];
  for (const ax of [0, 1]) {
    const knots = ax ? srf.knotsV : srf.knotsU, deg = ax ? srf.degV : srf.degU, lo = knots[0], hi = knots[knots.length - 1], span = hi - lo;
    const joints = [...new Set(knots)].filter((k) => k > lo && k < hi && knots.filter((x) => x === k).length >= deg);
    for (const k of joints) for (let i = 0; i + 1 < run.length; i++) {
      const x = at(run[i], ax) - k, y = at(run[i + 1], ax) - k;
      if (!(x * y < 0) || Math.abs(x - y) > span / 2 || Math.min(Math.abs(x), Math.abs(y)) < 1e-9 * span) continue;
      let p = run[i], q = run[i + 1], s = null;
      for (let n = 0; n < 60; n++) {
        const m = between(p, q, 0.5);
        if (!m) break;
        s = m;
        const e = at(m, ax) - k;
        if (Math.abs(e) < 1e-12 * span || dist(p.point, q.point) < 1e-10) break;
        if (e < 0 === x < 0) p = m; else q = m;
      }
      if (!s || dist(s.point, run[i].point) <= EDGE_WELD || dist(s.point, run[i + 1].point) <= EDGE_WELD) continue;
      run.splice(++i, 0, { ...s });
    }
  }
}

// A run with samples close enough that its chords read as the curve: a file takes
// its edges from them, and an edge has to lie on both faces.
function tightenRun(run, between) {
  const bow = (a, b, c) => { const x = sub(b.point, a.point), y = sub(c.point, b.point), l = length(x) * length(y); return l > 0 ? Math.acos(Math.max(-1, Math.min(1, dot(x, y) / l))) : 0; };
  const closed = run.length > 2 && dist(run[0].point, run[run.length - 1].point) < NODE_WELD, n = run.length - 1;
  const turn = run.map((s, i) => (i > 0 && i < n ? bow(run[i - 1], s, run[i + 1]) : closed ? bow(run[n - 1], run[0], run[1]) : null));
  const out = [];
  const put = (a, b, deep) => {
    const m = deep < 6 && dist(a.point, b.point) > 1e-6 ? between(a, b, 0.5) : null;
    if (!m || dist(m.point, scale(add(a.point, b.point), 0.5)) <= CURVE_SAG) return;
    put(a, m, deep + 1); out.push(m); put(m, b, deep + 1);
  };
  run.forEach((a, i) => {
    out.push(a);
    if (i === n) return;
    // Both ends barely turning means the step is flat enough without asking.
    const t = Math.max(turn[i] ?? turn[i + 1] ?? Infinity, turn[i + 1] ?? 0);
    if (t * dist(a.point, run[i + 1].point) / 8 > CURVE_SAG / 4) put(a, run[i + 1], 0);
  });
  return out;
}

function nearestOn(a, b, P, between) {
  let p = a, q = b, best = dist(a.point, P) < dist(b.point, P) ? a.point : b.point;
  for (let k = 0; k < 40; k++) {
    const m = between(p, q, 0.5);
    if (!m) break;
    if (dist(m.point, P) < dist(best, P)) best = m.point;
    if (dist(p.point, P) < dist(q.point, P)) q = m; else p = m;
    if (dist(p.point, q.point) < 1e-9) break;
  }
  return best;
}

// One run as it lies in one face: pieces of [{ uv, id }], broken where it leaves
// by one copy of a seam and comes back by the other. A stretch along a border is
// part of the outline and cuts nothing.
function piecesInFace(run, face, side, borders, root) {
  const { lo, hi, closed, poles } = face.frame, uvOf = (s) => (side === 0 ? [s.u1, s.v1] : [s.u2, s.v2]);
  const pieces = [];
  let cur = null;
  for (let i = 0; i + 1 < run.length; i++) {
    if (borders.has(edgeKey(root(run[i].id), root(run[i + 1].id)))) { cur = null; continue; }
    const a = uvOf(run[i]), b = uvOf(run[i + 1]);
    let along = false;
    for (const ax of [0, 1]) {
      const o = 1 - ax;
      // A pole has every value of the other parameter: take the neighbor's.
      const pole = (p) => (poles[o][0] && p[o] === lo[o]) || (poles[o][1] && p[o] === hi[o]);
      if (pole(a) && !pole(b)) a[ax] = b[ax]; else if (pole(b) && !pole(a)) b[ax] = a[ax];
      if (closed[ax]) {
        const sa = a[ax] === lo[ax] || a[ax] === hi[ax], sb = b[ax] === lo[ax] || b[ax] === hi[ax], mid = (lo[ax] + hi[ax]) / 2;
        if (sa && sb) along = true;
        else if (sa) a[ax] = b[ax] < mid ? lo[ax] : hi[ax];
        else if (sb) b[ax] = a[ax] < mid ? lo[ax] : hi[ax];
      }
    }
    if (along) { cur = null; continue; }
    const x = { uv: a, id: run[i].id }, y = { uv: b, id: run[i + 1].id };
    const last = cur && cur[cur.length - 1];
    if (last && last.uv[0] === a[0] && last.uv[1] === a[1]) cur.push(y);
    else { cur = [x, y]; pieces.push(cur); }
  }
  return pieces;
}

// A curve clipped to an outline ends on a chord of the rim, short of the rim itself
// by the chord's sag. The end belongs where the curve meets the face across that
// rim: it is put on all three surfaces, so that the curves of both faces beside the
// rim end at one place however coarsely the rim is sampled.
function settleEnd(s, run, near, sideOf, uses, most) {
  for (const side of [0, 1]) {
    const n = near[side], f = n && sideOf(run, side), g = sideOf(run, 1 - side);
    if (!f || !g) continue;
    const beside = uses[side].get(n.key)?.find((u) => u.f !== f);
    if (!beside || beside.f.srf === f.srf) continue;
    const p = meeting([f.srf, g.srf, beside.f.srf], s.point, most);
    if (!p || dist(p, s.point) > Math.max(n.sag * 12, END_REACH)) continue;
    s.point = p;
    for (const [i, h] of [[0, sideOf(run, 0)], [1, sideOf(run, 1)]]) {
      if (!h) continue;
      const c = closestPointOnSurface(h.srf, p);
      if (i === 0) { s.u1 = c.u; s.v1 = c.v; } else { s.u2 = c.u; s.v2 = c.v; }
    }
    return;
  }
}

// Carry the run ending at `e` on to the end `o`, a sample on its own surfaces there.
function bridge(e, o, sideOf, most) {
  const s = { ...e.s, id: undefined, point: o.p.slice(), along: undefined, bridge: true };
  for (const side of [0, 1]) {
    const f = sideOf(e.r, side);
    if (!f) continue;
    const c = closestPointOnSurface(f.srf, o.p);
    if (c.distance > most) return false;
    if (side === 0) { s.u1 = c.u; s.v1 = c.v; } else { s.u2 = c.u; s.v2 = c.v; }
  }
  if (e.k) e.r.samples.push(s); else e.r.samples.unshift(s);
  for (const x of e.r.ends) if (x.k) x.k = e.r.samples.length - 1;
  e.was = e.p; e.s = s; e.p = s.point;
  return true;
}

// Where three surfaces meet near `from`, by stepping to the point the three tangent
// planes share; null where they cross too flatly for that to name one place.
function meeting(surfaces, from, most) {
  let p = from;
  for (let k = 0; k < 12; k++) {
    const rows = [], want = [];
    let off = 0;
    for (const srf of surfaces) {
      const c = closestPointOnSurface(srf, p), e = surfacePointAndPartials(srf, c.u, c.v), n = cross(e.su, e.sv), l = length(n);
      if (!(l > 0)) return null;
      rows.push(scale(n, 1 / l)); want.push(dot(scale(n, 1 / l), sub(e.point, p)));
      off = Math.max(off, dist(e.point, p));
    }
    if (off <= most * 1e-3) return p;
    const det = dot(rows[0], cross(rows[1], rows[2]));
    if (!(Math.abs(det) > 0.05)) return null;
    p = add(p, scale(add(add(scale(cross(rows[1], rows[2]), want[0]), scale(cross(rows[2], rows[0]), want[1])), scale(cross(rows[0], rows[1]), want[2])), 1 / det));
  }
  return null;
}

/**
 * Cut both solids. `ready` is prepareSolids' result; `runs` are
 * [{ samples: [{ u1, v1, u2, v2, point }], closed, faceA, faceB }] with a negative
 * index on a side the run does not cut; `points` are places where curves cross.
 *
 * Returns { facesA, facesB, nodes }, each face with `fragments`, every fragment
 * { srf, outer, holes, outerIds, holeIds, pieces } in which `pieces` are the
 * same region as simple closed node loops wound along Su x Sv.
 */
export function cutSolids(ready, runs, points, between) {
  // How far off a rim a curve may end and still end on it: healing two faces' copies
  // of one rim moves its corners, and a caller trying again may allow for that.
  const { nodes, a, b, rim = 0 } = ready, { most } = nodes;
  const edgeWeld = Math.min(EDGE_WELD, most);
  const sideOf = (run, side) => { const k = side === 0 ? run.faceA : run.faceB; return k < 0 ? null : (side === 0 ? a : b).faces[k]; };

  // Every open end, and the outline edges it lies on.
  const ends = [];
  const adds = [new Map(), new Map()];
  const work = runs.map((r) => ({ ...r, samples: r.samples.map((s) => ({ ...s })) }));
  const uses = [edgeUses(a.faces, nodes), edgeUses(b.faces, nodes)];
  for (const r of work) {
    if (r.closed) continue;
    for (const k of [0, r.samples.length - 1]) {
      const s = r.samples[k], near = [0, 1].map((side) => { const f = sideOf(r, side); if (!f) return null; const e = nearestEdge(f, s.point, nodes); return e && e.d <= Math.max((side ? b : a).gape, e.sag * 4, rim) ? e : null; });
      settleEnd(s, r, near, sideOf, uses, most);
      const end = { r, k, s, p: s.point, near, up: null };
      ends.push(end); (r.ends ??= []).push(end);
    }
  }
  const top = (e) => { while (e.up) e = e.up; return e; };
  const join = (x, y) => { x = top(x); y = top(y); if (x !== y) y.up = x; };
  for (let i = 0; i < ends.length; i++) for (let j = 0; j < i; j++) if (dist(ends[i].p, ends[j].p) <= edgeWeld) join(ends[j], ends[i]);
  // Two faces sharing a rim each end their own curve on their own copy of it. The
  // rim's chords, and a fitted face's error, put the two ends apart along it, the
  // further the flatter the curve meets it.
  const loose = (e) => Math.max(0, ...e.near.filter(Boolean).map((n) => Math.min(Math.max(n.sag * 12, END_REACH), n.len * 0.75)));
  const onRimOf = (e, o) => [0, 1].every((side) => {
    const ka = side === 0 ? e.r.faceA : e.r.faceB, kb = side === 0 ? o.r.faceA : o.r.faceB;
    if (ka === kb || kb < 0) return true;
    const n = nearestEdge(sideOf(o.r, side), e.p, nodes);
    return n.d <= Math.max(EDGE_WELD * 3, n.sag * 4, (side ? b : a).gape, rim);
  });
  // Where the solids cross at a shallow angle a fitted face's error slides the end
  // much further, and the rim between the two ends then lies on both solids to
  // within what their own faces miss each other by.
  const slides = (e, o) => [0.25, 0.5, 0.75].every((t) => {
    const m = add(e.p, scale(sub(o.p, e.p), t));
    return [0, 1].every((side) => [e, o].every((x) => { const f = sideOf(x.r, side); return !f || closestPointOnSurface(f.srf, m).distance <= Math.min(Math.max(a.gape, b.gape), most); }));
  });
  const mate = (e) => {
    const near = loose(e);
    let best = null, d = near > 0 ? Math.max(near, SLIDE_REACH) : 0;
    if (!(d > 0)) return null;
    for (const o of ends) {
      if (o.r === e.r) continue;
      const x = dist(o.p, e.p);
      if (!(x < d)) continue;
      const oneFace = (o.r.faceA === e.r.faceA) !== (o.r.faceB === e.r.faceB);
      const oneEdge = [0, 1].some((k) => e.near[k] && o.near[k] && e.near[k].key === o.near[k].key);
      // Ends further apart than the tolerance are never made one on nearness alone.
      if ((oneEdge || (oneFace && onRimOf(e, o))) && ((x < near && x <= most) || slides(e, o))) { d = x; best = o; }
    }
    return best;
  };
  // Where the solids cross at a shallow angle, two ends further apart than the
  // tolerance stay two places: the rim between them lies on every surface to within
  // it, so it is part of the curve, and one run is carried along it to the other's end.
  const bridged = [];
  for (const e of ends) {
    const m = mate(e);
    if (!m || !(mate(m) === e || top(m) === top(e))) continue;
    if (dist(e.p, m.p) <= most) join(m, e);
    else if (!bridged.some((x) => x === e || x === m) && bridge(e, m, sideOf, most)) { bridged.push(e); join(m, e); }
  }
  for (const e of bridged) e.near.forEach((n, side) => {
    if (!n || n.a === n.b) return;
    const id = nodes.at(e.was), k = edgeKey(n.a, n.b);
    if (id === n.a || id === n.b) return;
    if (!adds[side].has(k)) adds[side].set(k, []);
    adds[side].get(k).push(id);
  });
  for (const e of bridged) e.near = e.near.map((n, side) => (n ? nearestEdge(sideOf(e.r, side), e.p, nodes) : n));
  for (const p of points) {
    const at = ends.filter((e) => dist(e.p, p) < Math.min(2e-3, most));
    if (at.length > 1) at.forEach((e) => { e.p = p; join(at[0], e); });
  }
  // A run no wider than an edge is one place, and cuts nothing.
  const specks = new Set(work.filter((r) => !r.closed && r.samples.every((s) => dist(s.point, r.samples[0].point) <= edgeWeld)));
  if (specks.size) {
    for (const r of specks) { const [x, y] = ends.filter((e) => e.r === r); join(x, y); }
    work.splice(0, work.length, ...work.filter((r) => !specks.has(r)));
  }
  // A chain that stops inside a face cannot cut it. Where the other face barely dips
  // through, everything between the chain and that face's rim lies on the first one,
  // and the two only touch there.
  const chainOf = new Map(work.map((r) => [r, r])), head = (r) => { while (chainOf.get(r) !== r) r = chainOf.get(r); return r; };
  for (const e of ends) { const o = ends.find((x) => x !== e && top(x) === top(e)); if (o && chainOf.has(e.r) && chainOf.has(o.r)) chainOf.set(head(e.r), head(o.r)); }
  const skims = (r, side) => {
    const f = sideOf(r, side), g = sideOf(r, 1 - side), step = Math.max(1, Math.floor(r.samples.length / 24));
    return !!f && !!g && r.samples.every((s, i) => {
      if (i % step) return true;
      const n = nearestEdge(f, s.point, nodes);
      if (!n || n.d > SLIDE_REACH) return false;
      const ab = sub(n.B, n.A), l2 = dot(ab, ab), q = add(n.A, scale(ab, l2 > 0 ? Math.max(0, Math.min(1, dot(sub(s.point, n.A), ab) / l2)) : 0));
      return [0.25, 0.5, 0.75].every((t) => closestPointOnSurface(g.srf, add(s.point, scale(sub(q, s.point), t))).distance <= Math.max(a.gape, b.gape));
    });
  };
  for (const h of new Set(work.map(head))) {
    const chain = work.filter((r) => head(r) === h);
    if (chain.some((r) => r.closed || r.flush)) continue;
    const loose = ends.filter((e) => head(e.r) === h && !ends.some((x) => x !== e && top(x) === top(e)));
    if (loose.length && [0, 1].some((side) => loose.every((e) => !e.near[1 - side] && e.near[side]) && chain.every((r) => skims(r, side)))) {
      work.splice(0, work.length, ...work.filter((r) => !chain.includes(r)));
      for (let i = ends.length - 1; i >= 0; i--) if (chain.includes(ends[i].r)) ends.splice(i, 1);
    }
  }
  const groups = new Map();
  for (const e of ends) { const t = top(e); if (!groups.has(t)) groups.set(t, []); groups.get(t).push(e); }
  for (const g of groups.values()) {
    // An outline corner here is the place; else the end nearest its own edge.
    let id = -1, best = edgeWeld;
    for (const e of g) for (const n of e.near) if (n) for (const x of [n.a, n.b]) { const d = dist(nodes.points[x], e.p); if (d <= best) { best = d; id = x; } }
    if (id < 0) id = nodes.at(g[0].p);
    // Where walls met for less than an edge's width, every outline corner there is it.
    if (g.some((e) => specks.has(e.r))) for (const e of g) for (const n of e.near) if (n) for (const x of [n.a, n.b]) {
      const r = nodes.root(x);
      if (r !== nodes.root(id) && dist(nodes.points[r], nodes.points[id]) <= edgeWeld) nodes.merge(r, id);
    }
    for (const e of g) {
      const s = e.r.samples[e.k], P = nodes.points[id];
      // An end that slid along the rim stands on another edge of it now.
      if (dist(s.point, P) > END_REACH) for (const side of [0, 1]) {
        const f = sideOf(e.r, side), n = f && nearestEdge(f, P, nodes);
        if (!f) continue;
        e.near[side] = e.near[side] && n && n.d <= Math.max((side ? b : a).gape, n.sag * 4) ? n : null;
        const c = closestPointOnSurface(f.srf, P);
        if (side === 0) { s.u1 = c.u; s.v1 = c.v; } else { s.u2 = c.u; s.v2 = c.v; }
      }
      const gap = dist(s.point, P);
      if (gap > most) continue;
      nodes.moved(gap);
      s.id = id; s.point = P;
      e.near.forEach((n, side) => {
        if (!n || n.a === id || n.b === id || n.a === n.b) return;
        const k = edgeKey(n.a, n.b);
        if (!adds[side].has(k)) adds[side].set(k, []);
        adds[side].get(k).push(id);
      });
    }
  }
  insertNodes(a.faces, adds[0], nodes);
  insertNodes(b.faces, adds[1], nodes);

  // Seams, middles and poles of both surfaces, on the runs both faces share.
  // Samples come first: dividing puts every one that lies on a line exactly there.
  for (const r of work) {
    if (r.ctx) {
      // The step carried along a rim is not a stretch of the two faces' own curve:
      // nothing is solved between its ends.
      const solve = r.ctx, between = (p, q, t) => (p.bridge || q.bridge ? null : solve(p, q, t));
      for (const side of [0, 1]) { const f = sideOf(r, side); if (f) stopAtJoints(r.samples, side, f.srf, between); }
      r.samples = tightenRun(r.samples, between);
      for (const side of [0, 1]) { const f = sideOf(r, side); if (f) divideAtLines(r.samples, side, f.frame, f.srf, between, most); }
    }
    const n = r.samples.length;
    r.samples.forEach((s, i) => { if (s.id === undefined) s.id = r.closed && i === n - 1 ? r.samples[0].id : nodes.at(s.point); });
  }
  // A run along a border of either face passes the border's own nodes.
  for (const r of work) for (const side of [0, 1]) {
    const f = sideOf(r, side), g = sideOf(r, 1 - side);
    if (f) takeBorderNodes(r, side, f, g, nodes);
  }
  // A node of a run lying on an outline belongs to that outline too.
  const more = [new Map(), new Map()];
  for (const r of work) for (const side of [0, 1]) {
    const f = sideOf(r, side);
    if (!f) continue;
    const boxes = f.edgeBoxes ?? (f.edgeBoxes = outlineBoxes(f, nodes));
    for (const s of r.samples) {
      const id = nodes.root(s.id), p = nodes.points[id], uv = side === 0 ? [s.u1, s.v1] : [s.u2, s.v2];
      // On a seam, or on the line it runs along, by its own parameters, whatever its distance from the chord.
      const line = s.along?.[side];
      for (const ax of [0, 1]) if (line ? line.ax === ax : f.frame.closed[ax] && (uv[ax] === f.frame.lo[ax] || uv[ax] === f.frame.hi[ax])) {
        const at = line ? line.v : uv[ax], eps = line ? 1e-9 * (f.frame.hi[ax] - f.frame.lo[ax]) : 0;
        const o = 1 - ax, e = boxes.find((x) => Math.abs(x.uvA[ax] - at) <= eps && Math.abs(x.uvB[ax] - at) <= eps && (x.uvA[o] - uv[o]) * (x.uvB[o] - uv[o]) < 0);
        if (!e || id === e.a || id === e.b) continue;
        const k = edgeKey(e.a, e.b);
        if (!more[side].has(k)) more[side].set(k, []);
        if (!more[side].get(k).includes(id)) more[side].get(k).push(id);
      }
      for (const e of boxes) {
        if (p[0] < e.lo[0] || p[0] > e.hi[0] || p[1] < e.lo[1] || p[1] > e.hi[1] || p[2] < e.lo[2] || p[2] > e.hi[2]) continue;
        if (id === e.a || id === e.b) continue;
        const ab = sub(e.B, e.A), t = dot(sub(p, e.A), ab) / dot(ab, ab);
        if (t <= 0 || t >= 1 || dist(p, add(e.A, scale(ab, t))) > EDGE_WELD) continue;
        if (dist(p, add(e.A, scale(ab, t))) > 1e-6 && onEdgeUV(f, e.uvA, e.uvB, p).off > NODE_WELD) continue;
        const k = edgeKey(e.a, e.b);
        if (!more[side].has(k)) more[side].set(k, []);
        more[side].get(k).push(id);
      }
    }
  }
  // An outline drawn on a closed wall gained nodes at that wall's seam and middle:
  // the face the outline belongs to has to pass them too.
  for (const r of work) if (r.rim) {
    const f = (r.rim.side === 0 ? a : b).faces[r.rim.face];
    for (const s of r.samples) {
      const id = nodes.root(s.id), e = nearestEdge(f, nodes.points[id], nodes);
      if (!e || e.a === id || e.b === id || e.a === e.b || e.d > Math.max(EDGE_WELD, e.sag * 4)) continue;
      if (!more[r.rim.side].has(e.key)) more[r.rim.side].set(e.key, []);
      if (!more[r.rim.side].get(e.key).includes(id)) more[r.rim.side].get(e.key).push(id);
    }
  }
  insertNodes(a.faces, more[0], nodes);
  insertNodes(b.faces, more[1], nodes);

  const cut = (solid, side) => {
    for (const f of solid.faces) {
      const mine = work.filter((r) => (side === 0 ? r.faceA : r.faceB) === f.index);
      const borders = new Set(mine.length && f.trimmed ? f.loops.flatMap((l) => l.map((x, i) => edgeKey(nodes.root(x.id), nodes.root(l[(i + 1) % l.length].id)))) : []);
      const pieces = mine.flatMap((r) => piecesInFace(r.samples, f, side, borders, nodes.root));
      const r = cutFace(f, pieces, nodes);
      if (!r.ok) return { ok: false, side: side === 0 ? 'a' : 'b', faceIndex: f.index, reason: r.reason, point: r.point ?? null };
      f.fragments = r.fragments;
    }
    return null;
  };
  const bad = cut(a, 0) ?? cut(b, 1);
  if (bad) return bad;
  return { ok: true, nodes, facesA: a.faces, facesB: b.faces };
}

// A seam, or a rim two bodies share, was sampled for the face's outline before any
// curve ran along it, and the two samplings interleave. The run takes the outline's
// nodes between its own, and the caller gives the outline the run's.
function takeBorderNodes(run, side, f, g, nodes) {
  const { lo, hi, closed } = f.frame, get = (s) => (side === 0 ? [s.u1, s.v1] : [s.u2, s.v2]);
  for (const ax of [0, 1]) {
    const o = 1 - ax, span = hi[o] - lo[o];
    // The surface's own two borders, and any the outline runs along one parameter line.
    const same = (p, q) => Math.abs(p - q) <= 1e-9 * (hi[ax] - lo[ax]), lines = [lo[ax], hi[ax]];
    if (f.trimmed) for (const l of f.loops) l.forEach((q, i) => { const n = l[(i + 1) % l.length]; if (same(q.uv[ax], n.uv[ax]) && q.uv[o] !== n.uv[o] && !lines.some((v) => same(v, q.uv[ax]))) lines.push(q.uv[ax]); });
    const on = (s) => lines.find((v) => same(get(s)[ax], v));
    let list = null;
    const out = [];
    run.samples.forEach((a, i) => {
      out.push(a);
      const b = run.samples[i + 1], va = b && on(a), vb = b && on(b);
      if (va === undefined || vb === undefined || (va !== vb && !closed[ax])) return;
      if (va === vb) for (const s of [a, b]) (s.along ??= [])[side] = { ax, v: va };
      let x = get(a)[o], y = get(b)[o];
      if (closed[o] && Math.abs(x - y) > span / 2) { if (x === lo[o] || x === hi[o]) x = lo[o] + hi[o] - x; else if (y === lo[o] || y === hi[o]) y = lo[o] + hi[o] - y; else return; }
      list ??= f.loops.flat().filter((q) => same(q.uv[ax], va)).map((q) => ({ t: q.uv[o], id: nodes.root(q.id) }));
      const ia = nodes.root(a.id), ib = nodes.root(b.id), mine = new Set([ia, ib]);
      const put = list.filter((q) => (q.t - x) * (q.t - y) < 0 && !mine.has(q.id) && mine.add(q.id)).sort((p, q) => (p.t - q.t) * (y - x));
      for (const q of put) {
        const uv = [0, 0], P = nodes.points[q.id]; uv[ax] = va; uv[o] = q.t;
        const there = g ? closestPointOnSurface(g.srf, P) : null;
        if (there && there.distance > nodes.most) continue;
        const s = { ...a, id: q.id, point: P, along: undefined };
        if (side === 0) { [s.u1, s.v1] = uv; if (there) [s.u2, s.v2] = [there.u, there.v]; } else { [s.u2, s.v2] = uv; if (there) [s.u1, s.v1] = [there.u, there.v]; }
        out.push(s);
      }
    });
    run.samples = out;
  }
}

function outlineBoxes(f, nodes) {
  const out = [];
  for (const loop of f.loops) loop.forEach((x, i) => {
    const y = loop[(i + 1) % loop.length], a = nodes.root(x.id), b = nodes.root(y.id);
    if (a === b) return;
    const A = nodes.points[a], B = nodes.points[b];
    out.push({ a, b, A, B, uvA: x.uv, uvB: y.uv, lo: A.map((v, k) => Math.min(v, B[k]) - EDGE_WELD), hi: A.map((v, k) => Math.max(v, B[k]) + EDGE_WELD) });
  });
  return out;
}

// One face: its outline and the curves across it, as regions.
function cutFace(f, pieces, nodes) {
  const scaleU = f.frame.hi[0] - f.frame.lo[0], scaleV = f.frame.hi[1] - f.frame.lo[1], q = 1e-7;
  const cells = new Map();
  const cell = (uv) => [Math.round((uv[0] - f.frame.lo[0]) / scaleU / q), Math.round((uv[1] - f.frame.lo[1]) / scaleV / q)];
  const note = (uv, id) => { const [x, y] = cell(uv); const k = `${x},${y}`; if (!cells.has(k)) cells.set(k, { uv, id }); };
  const known = new Map();   // node -> the (u,v) it has in this face, one per copy of a seam
  for (const loop of f.loops) for (const x of loop) { note(x.uv, x.id); const r = nodes.root(x.id); if (!known.has(r)) known.set(r, []); known.get(r).push(x.uv); }
  const near = (uv, list) => list.reduce((m, p) => { const d = Math.hypot((p[0] - uv[0]) / scaleU, (p[1] - uv[1]) / scaleV); return !m || d < m.d ? { d, p } : m; }, null);
  for (const piece of pieces) for (const x of piece) {
    // Two curves meeting here each bring their own (u,v) for the place: one is kept.
    const r = nodes.root(x.id), at = known.get(r), m = at && near(x.uv, at);
    if (m && m.d < 0.02) x.uv = m.p;
    else if (at) at.push(x.uv); else known.set(r, [x.uv]);
    note(x.uv, x.id);
  }
  // A step of no length lies along every line, and would divide what it is near.
  pieces = pieces.map((p) => p.filter((x, i) => !i || x.uv[0] !== p[i - 1].uv[0] || x.uv[1] !== p[i - 1].uv[1])).filter((p) => p.length > 1);
  const idOf = (uv) => {
    const [x, y] = cell(uv);
    for (const dx of [0, -1, 1]) for (const dy of [0, -1, 1]) { const c = cells.get(`${x + dx},${y + dy}`); if (c) return nodes.root(c.id); }
    return nodes.at(surfacePoint(f.srf, uv[0], uv[1]));
  };
  const face = { outer: f.loops[0].map((x) => x.uv), holes: f.loops.slice(1).map((l) => l.map((x) => x.uv)) };
  // Every region is wound along Su x Sv, its holes the other way.
  const wind = (loop, up) => { let l = loop.slice(); const p = l[0], e = l[l.length - 1]; if (l.length > 1 && Math.hypot(p[0] - e[0], p[1] - e[1]) < 1e-14) l.pop(); return (signedArea2D(l) > 0) === up ? l : l.reverse(); };
  const named = (fr) => { const outer = wind(fr.outer, true), holes = (fr.holes || []).map((h) => wind(h, false)); return { srf: f.srf, outer, holes, outerIds: outer.map(idOf), holeIds: holes.map((h) => h.map(idOf)) }; };
  const weldTolerance = Math.sqrt(scaleU * scaleV) * 1e-9;
  let fragments;
  if (!pieces.length) fragments = [named(face)];
  else {
    const s = splitFaceByCurves(face, pieces.map((p) => p.map((x) => x.uv)), { weldTolerance });
    if (!s.ok) return s;
    fragments = s.fragments.map(named);
  }
  // Simple loops for the solid: halve the rectangle along each closed direction's
  // middle, then open what holes are left with bridges between nodes.
  const simple = (fr) => {
    if (!fr.holes.length) return { ok: true, loops: [fr.outer] };
    return splitHoledRegion(fr.outer, fr.holes);
  };
  let parts = fragments.map((fr, i) => ({ fr, i }));
  if (f.frame.closed[0] || f.frame.closed[1]) {
    const lines = [];
    for (const ax of [0, 1]) if (f.frame.closed[ax]) lines.push(...middleLine(f, ax, pieces, nodes, note));
    if (lines.length) {
      const s = splitFaceByCurves(face, [...pieces.map((p) => p.map((x) => x.uv)), ...lines], { weldTolerance });
      if (!s.ok) return s;
      parts = [];
      for (const raw of s.fragments) {
        const fr = named(raw), at = representativeInteriorPoint(fr.outer, fr.holes);
        const i = at ? fragments.findIndex((g) => pointInUVPolygon(g.outer, at[0], at[1]) === 'inside' && g.holes.every((h) => pointInUVPolygon(h, at[0], at[1]) !== 'inside')) : -1;
        if (i < 0) return { ok: false, reason: 'a half of one region could not be placed in it' };
        parts.push({ fr, i });
      }
    }
  }
  for (const g of fragments) g.pieces = [];
  for (const { fr, i } of parts) {
    const s = simple(fr);
    if (!s.ok) return s;
    for (const loop of s.loops) fragments[i].pieces.push(...simpleNodeLoops(wind(loop, true).map(idOf)));
  }
  return { ok: true, fragments };
}

/** A fragment's simple node loops when it lies on a surface with no seam. */
export function nodeLoopsOf(fragment, idOf) {
  const loops = fragment.holes.length ? splitHoledRegion(fragment.outer, fragment.holes) : { ok: true, loops: [fragment.outer] };
  return loops.ok ? loops.loops.flatMap((l) => simpleNodeLoops((signedArea2D(l) > 0 ? l : l.slice().reverse()).map(idOf))) : null;
}

// A node list as loops that pass each node once: repeated neighbors dropped,
// stretches run out and back along one edge dropped, and a loop that touches
// itself at a node parted there.
export function simpleNodeLoops(ids) {
  const out = [], stack = [];
  const open = (l) => { let k = l.slice(); for (let again = true; again && k.length > 1;) { again = false; k = k.filter((x, i) => x !== k[(i + 1) % k.length]); for (let i = 0; i < k.length && k.length > 2; i++) if (k[i] === k[(i + 2) % k.length]) { const j = (i + 1) % k.length; k = k.filter((_, m) => m !== j && m !== (i + 2) % k.length); again = true; break; } } return k; };
  stack.push(open(ids));
  while (stack.length) {
    const l = stack.pop();
    if (l.length < 3) continue;
    const seen = new Map();
    let parted = false;
    for (let i = 0; i < l.length && !parted; i++) {
      if (seen.has(l[i])) { const j = seen.get(l[i]); stack.push(open(l.slice(j, i)), open([...l.slice(0, j), ...l.slice(i)])); parted = true; }
      seen.set(l[i], i);
    }
    if (!parted) out.push(l);
  }
  return out;
}

// The line down the middle of a closed direction, inside the face, with the nodes
// the curves already put on it.
function middleLine(f, ax, pieces, nodes, note) {
  const o = 1 - ax, mid = (f.frame.lo[ax] + f.frame.hi[ax]) / 2;
  const stops = [];
  for (const l of f.loops) for (const x of l) if (x.uv[ax] === mid) stops.push({ t: x.uv[o], id: x.id, border: true });
  for (const p of pieces) for (const x of p) if (x.uv[ax] === mid) stops.push({ t: x.uv[o], id: x.id });
  stops.sort((x, y) => x.t - y.t);
  // A curve running along the middle is the line there already, and so is the face's own edge.
  const drawn = new Set(), tag = (x, y) => (x < y ? `${x}|${y}` : `${y}|${x}`);
  for (const p of pieces) for (let i = 1; i < p.length; i++) if (p[i].uv[ax] === mid && p[i - 1].uv[ax] === mid) drawn.add(tag(p[i].uv[o], p[i - 1].uv[o]));
  for (const l of f.loops) l.forEach((x, i) => { const y = l[(i + 1) % l.length]; if (x.uv[ax] === mid && y.uv[ax] === mid) drawn.add(tag(x.uv[o], y.uv[o])); });
  const at = (t) => { const uv = [0, 0]; uv[ax] = mid; uv[o] = t; return uv; };
  const lines = [];
  let line = null, last = null;
  for (const { t } of stops) {
    if (last !== null && t - last <= 1e-12) continue;
    if (last === null || drawn.has(tag(last, t))) { line = [at(t)]; lines.push(line); last = t; continue; }
    const fill = bends(f.srf, at, last, t);
    for (let k = 1; k <= fill; k++) { const uv = at(last + (t - last) * k / (fill + 1)); note(uv, nodes.at(surfacePoint(f.srf, uv[0], uv[1]))); line.push(uv); }
    line.push(at(t));
    last = t;
  }
  return lines.filter((l) => l.length > 1);
}

// How many points a stretch of a curved line needs to read as that curve.
function bends(srf, at, t0, t1) {
  const p = Array.from({ length: 9 }, (_, i) => { const uv = at(t0 + (t1 - t0) * i / 8); return surfacePoint(srf, uv[0], uv[1]); });
  const ab = sub(p[8], p[0]), l = length(ab);
  let off = 0;
  for (let i = 1; i < 8; i++) off = Math.max(off, l > 0 ? length(cross(sub(p[i], p[0]), ab)) / l : dist(p[i], p[0]));
  return off < 1e-6 ? 0 : 15;
}
