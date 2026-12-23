// A reflowed cage that follows its part's edges.
//
// A quad reflow lays its edges near a hard edge of the source, seldom on it.
// Here the source's edges are read off the source (featureLines), each is given
// a run of cage edges of its own, and the cage is moved so that those runs lie
// on the lines they stand for (alignCageToFeatures). The topology of the cage
// is never changed, so whatever passed a topology check before still does.
//
// What comes back are the cage edges to crease. A limit refit afterwards
// (refitCageToLimitTargets) puts the SubD surface itself through the points.
import { sub, dot, cross, length } from './vec3.mjs';
import { buildBVH, bvhClosestPoint } from './bvh.mjs';

const NODE_TURN_COS = Math.cos(Math.PI / 4); // a line bending more than 45 degrees has a corner there
const ROUTE_REACH = 2.5; // how far a run may stray from its line, in mean cage edges
const NODE_REACH = 1.6;
const RELAX_PASSES = 12;

const dist = (a, b) => length(sub(a, b));
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const pairKey = (a, b) => (a < b ? `${a}_${b}` : `${b}_${a}`);

function polygonNormal(P, f) {
  const n = [0, 0, 0];
  for (let k = 0; k < f.length; k++) {
    const a = P[f[k]], b = P[f[(k + 1) % f.length]];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]); n[1] += (a[2] - b[2]) * (a[0] + b[0]); n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return n;
}
function edgesOf(faces) {
  const m = new Map();
  faces.forEach((f, fi) => f.forEach((a, k) => {
    const b = f[(k + 1) % f.length], key = pairKey(a, b);
    const e = m.get(key);
    if (e) e.faces.push(fi); else m.set(key, { a: Math.min(a, b), b: Math.max(a, b), faces: [fi] });
  }));
  return m;
}
// Regions of faces joined across every edge but those in `cut`.
function chartsOf(faces, edges, cut) {
  const next = faces.map(() => []);
  for (const [key, e] of edges) if (e.faces.length === 2 && !cut.has(key)) { next[e.faces[0]].push(e.faces[1]); next[e.faces[1]].push(e.faces[0]); }
  const chart = new Array(faces.length).fill(-1);
  let count = 0;
  for (let s = 0; s < faces.length; s++) {
    if (chart[s] >= 0) continue;
    const stack = [s]; chart[s] = count;
    while (stack.length) for (const g of next[stack.pop()]) if (chart[g] < 0) { chart[g] = count; stack.push(g); }
    count++;
  }
  return { chart, count };
}

// The edges of a triangle mesh sharper than `angleDeg`, as lines between nodes.
// A node is where other than two sharp edges meet, where a line reaches an open
// rim, or where it turns a corner; a line that meets no node is `closed`.
//   lines  [{ points, closed, ends: [node, node], length, keys }]
//   nodes  [{ point, degree }]
export function featureLines(positions, triangles, opts = {}) {
  const cos = Math.cos(((opts.angleDeg ?? 30) * Math.PI) / 180);
  const normal = triangles.map((t) => { const n = polygonNormal(positions, t), l = length(n); return l > 0 ? [n[0] / l, n[1] / l, n[2] / l] : null; });
  const around = new Map(), rim = new Set();
  const join = (a, b) => { if (!around.has(a)) around.set(a, []); around.get(a).push(b); };
  for (const e of edgesOf(triangles).values()) {
    if (e.faces.length !== 2) { rim.add(e.a); rim.add(e.b); continue; }
    const p = normal[e.faces[0]], q = normal[e.faces[1]];
    if (p && q && dot(p, q) < cos) { join(e.a, e.b); join(e.b, e.a); }
  }
  const nodeAt = new Map(), nodes = [];
  for (const [v, nb] of around) {
    let node = nb.length !== 2 || rim.has(v);
    if (!node) {
      const a = sub(positions[v], positions[nb[0]]), b = sub(positions[nb[1]], positions[v]);
      node = dot(a, b) < NODE_TURN_COS * length(a) * length(b);
    }
    if (node) { nodeAt.set(v, nodes.length); nodes.push({ point: positions[v].slice(), degree: nb.length, rim: rim.has(v) }); }
  }
  const lines = [], used = new Set();
  const walk = (from, to) => {
    const run = [from, to]; used.add(pairKey(from, to));
    while (!nodeAt.has(run[run.length - 1]) && run[run.length - 1] !== run[0]) {
      const at = run[run.length - 1], nb = around.get(at), n = nb[0] === run[run.length - 2] ? nb[1] : nb[0];
      used.add(pairKey(at, n)); run.push(n);
    }
    const points = run.map((v) => positions[v].slice()), closed = !nodeAt.has(run[0]);
    let total = 0; for (let i = 1; i < points.length; i++) total += dist(points[i - 1], points[i]);
    lines.push({ points, closed, ends: closed ? null : [nodeAt.get(run[0]), nodeAt.get(run[run.length - 1])], length: total, keys: run.slice(1).map((v, i) => pairKey(run[i], v)) });
  };
  for (const v of nodeAt.keys()) for (const n of around.get(v)) if (!used.has(pairKey(v, n))) walk(v, n);
  for (const [v, nb] of around) if (!nodeAt.has(v)) for (const n of nb) if (!used.has(pairKey(v, n))) walk(v, n);
  return { lines, nodes };
}

// A line measured by arc length.
function ruler(points) {
  const s = [0];
  for (let i = 1; i < points.length; i++) s.push(s[i - 1] + dist(points[i - 1], points[i]));
  const total = s[s.length - 1];
  return {
    total,
    at(t) {
      let i = 1; while (i < points.length - 1 && s[i] < t) i++;
      const d = s[i] - s[i - 1];
      return mix(points[i - 1], points[i], d > 0 ? Math.max(0, Math.min(1, (t - s[i - 1]) / d)) : 0);
    },
    nearest(p) {
      let best = { d: Infinity, s: 0 };
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1], e = sub(points[i], a), l = dot(e, e);
        const t = l > 0 ? Math.max(0, Math.min(1, dot(sub(p, a), e) / l)) : 0;
        const d = dist(p, mix(a, points[i], t));
        if (d < best.d) best = { d, s: s[i - 1] + t * Math.sqrt(l) };
      }
      return best;
    },
    // The stretch from t0 to t1, past the closing point of a loop if t1 > total.
    stretch(t0, t1) {
      const out = [this.at(t0)];
      for (const turn of [0, total]) for (let i = turn ? 1 : 0; i < points.length; i++) if (s[i] + turn > t0 + 1e-9 * total && s[i] + turn < t1 - 1e-9 * total) out.push(points[i]);
      out.push(this.at(t1 > total ? t1 - total : t1));
      return out;
    },
  };
}

export function distanceToLine(p, points) { return ruler(points).nearest(p).d; }

// A small binary heap of [cost, item].
function heap() {
  const h = [];
  return {
    get size() { return h.length; },
    push(c, x) { let i = h.push([c, x]) - 1; while (i) { const p = (i - 1) >> 1; if (h[p][0] <= h[i][0]) break; [h[p], h[i]] = [h[i], h[p]]; i = p; } },
    pop() {
      const top = h[0], last = h.pop();
      if (h.length) { h[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < h.length && h[l][0] < h[m][0]) m = l; if (r < h.length && h[r][0] < h[m][0]) m = r; if (m === i) break; [h[m], h[i]] = [h[i], h[m]]; i = m; } }
      return top;
    },
  };
}

/**
 * Move a quad cage onto the hard edges of the triangle mesh it was made from.
 *
 *   cage    { vertices, faces }, all quads. Not modified.
 *   source  { positions, triangles }, indexed, its shared points shared.
 *   opts.angleDeg  a source edge sharper than this is a hard edge (30).
 *
 * A vertex on an open rim keeps its place, but for one a line ends on.
 *
 * Returns null when there is nothing to follow: no hard edge, or a source so
 * full of them that they are its texture. Otherwise
 *   { vertices, creases: [[a, b]], lines, mapped, missed: [points], rejected, folded }
 * `missed` are the lines that found no run of their own. `rejected` says the
 * moved cage folded where the given one did not, and the vertices and creases
 * are then the given ones and none. `folded` counts the folded quads before
 * and after, null when nothing was moved.
 */
export function alignCageToFeatures(cage, source, opts = {}) {
  const { faces } = cage;
  if (!faces.length || faces.some((f) => f.length !== 4)) return null;
  const V = cage.vertices.map((p) => p.slice());
  const edges = edgesOf(faces);
  let h = 0; for (const e of edges.values()) h += dist(V[e.a], V[e.b]);
  h /= edges.size;
  const found = featureLines(source.positions, source.triangles, opts);
  // A spur shorter than a cage edge that ends in the open is grain, not an edge.
  const lines = found.lines.filter((l) => l.length >= h || (!l.closed && l.ends.every((n) => found.nodes[n].degree > 1)));
  const total = lines.reduce((s, l) => s + l.length, 0);
  if (!lines.length || total > 0.4 * h * edges.size) return null;

  const near = V.map(() => []), onFaces = V.map(() => []), rim = new Set();
  for (const e of edges.values()) { near[e.a].push(e.b); near[e.b].push(e.a); if (e.faces.length !== 2) { rim.add(e.a); rim.add(e.b); } }
  faces.forEach((f, fi) => f.forEach((v) => onFaces[v].push(fi)));
  const shareFace = (a, b) => onFaces[a].some((f) => faces[f].includes(b));

  // Nodes first: each takes the nearest vertex with room for its lines.
  const lineEnds = found.nodes.map(() => 0);
  for (const l of lines) if (l.ends) for (const n of l.ends) lineEnds[n]++;
  const offers = [];
  found.nodes.forEach((node, n) => {
    if (!lineEnds[n]) return;
    V.forEach((p, v) => {
      const d = dist(p, node.point);
      if (d <= NODE_REACH * h && near[v].length >= lineEnds[n] && rim.has(v) === node.rim) offers.push([d, n, v]);
    });
  });
  offers.sort((a, b) => a[0] - b[0]);
  const vertexOf = new Map(), taken = new Set();
  for (const [, n, v] of offers) if (!vertexOf.has(n) && !taken.has(v)) { vertexOf.set(n, v); taken.add(v); }

  // The cheapest run from vertex a to vertex b beside a line: short, close to
  // it, always onward, and never two sides of one quad, which the line would
  // flatten into a triangle.
  const route = (line, a, b, blocked) => {
    const R = ruler(line), seen = new Map();
    const look = (v) => { if (!seen.has(v)) seen.set(v, v === a ? { d: 0, s: 0 } : v === b ? { d: 0, s: R.total } : R.nearest(V[v])); return seen.get(v); };
    const Q = heap(), done = new Map();
    Q.push(0, { v: a, from: null, cost: 0 });
    while (Q.size) {
      const [, st] = Q.pop(), key = `${st.from ? st.from.v : -1}_${st.v}`;
      if (done.has(key)) continue;
      done.set(key, st);
      if (st.v === b && st.from) {
        const run = []; for (let x = st; x; x = x.from) run.push(x.v);
        run.reverse();
        return new Set(run).size === run.length ? { run, cost: st.cost } : null;
      }
      for (const w of near[st.v]) {
        if (w === a || (st.from && w === st.from.v) || (w !== b && (blocked.has(w) || rim.has(w)))) continue;
        const p = look(st.v), q = look(w), mid = R.nearest(mix(V[st.v], V[w], 0.5));
        if (q.d > ROUTE_REACH * h) continue;
        const len = dist(V[st.v], V[w]) / h, off = (p.d + q.d + 2 * mid.d) / (4 * h);
        let c = len * (0.2 + 4 * off * off) + off;
        if (q.s - p.s < 0.2 * len * h) c += 2;
        if (st.from && shareFace(st.from.v, w)) c += 3;
        const cost = st.cost + c;
        Q.push(cost, { v: w, from: st, cost });
      }
    }
    return null;
  };
  const routeLine = (l, blocked) => {
    if (!l.closed) {
      const [a, b] = l.ends.map((n) => vertexOf.get(n));
      if (a === undefined || b === undefined || a === b) return null;
      const r = route(l.points, a, b, blocked);
      return r && { run: r.run, cost: r.cost };
    }
    // A loop has no ends: three vertices round it stand in for them, and the
    // cheapest of several choices of the three is kept.
    const R = ruler(l.points);
    let best = null;
    for (let turn = 0; turn < 6; turn++) {
      const at = [0, 1, 2].map((k) => (R.total * (k + turn / 6)) / 3), pick = [];
      for (const s of at) {
        const p = R.at(s); let v = -1, d = 1.5 * h;
        V.forEach((q, i) => { if (blocked.has(i) || rim.has(i) || pick.includes(i)) return; const e = dist(p, q); if (e < d) { d = e; v = i; } });
        if (v < 0) break;
        pick.push(v);
      }
      if (pick.length < 3) continue;
      const own = new Set(blocked); pick.forEach((v) => own.add(v));
      let run = [], cost = 0;
      for (let k = 0; k < 3 && run; k++) {
        const r = route(R.stretch(at[k], k < 2 ? at[k + 1] : at[0] + R.total), pick[k], pick[(k + 1) % 3], own);
        if (!r) { run = null; break; }
        r.run.forEach((v) => own.add(v)); cost += r.cost; run.push(...r.run.slice(0, -1));
      }
      if (run && run.length >= 4) {
        for (let i = 0; i < run.length; i++) if (shareFace(run[i], run[(i + 2) % run.length])) cost += 0.5;
        if (!best || cost < best.cost) best = { run, cost };
      }
    }
    return best;
  };

  // Every line wants vertices of its own. One that finds its way blocked goes
  // earlier in the next attempt; the attempt that places the most length stays.
  let order = lines.map((l, i) => i).sort((a, b) => lines[a].length - lines[b].length), kept = null;
  for (let attempt = 0; attempt < 6; attempt++) {
    const blocked = new Set(taken), runs = new Map(), failed = [];
    let placed = 0, cost = 0;
    for (const i of order) {
      const r = routeLine(lines[i], blocked);
      if (!r) { failed.push(i); continue; }
      runs.set(i, r.run); r.run.forEach((v) => blocked.add(v)); placed += lines[i].length; cost += r.cost;
    }
    if (!kept || placed > kept.placed + 1e-9 * total || (placed > kept.placed - 1e-9 * total && cost < kept.cost)) kept = { runs, placed, cost };
    if (!failed.length) break;
    order = [...failed, ...order.filter((i) => !failed.includes(i))];
  }
  const { runs } = kept;
  const missed = lines.filter((_, i) => !runs.has(i)).map((l) => l.points);
  if (!runs.size) return { vertices: V, creases: [], lines: lines.length, mapped: 0, missed, rejected: false, folded: null };

  // Each run laid on its line, its points spread along it.
  const held = new Set(rim), creases = new Map(), goal = V.map((p) => p.slice());
  for (const [i, run] of runs) {
    const l = lines[i], R = ruler(l.points), n = run.length;
    for (let k = 0; k + 1 < n; k++) creases.set(pairKey(run[k], run[k + 1]), [run[k], run[k + 1]]);
    if (l.closed) creases.set(pairKey(run[n - 1], run[0]), [run[n - 1], run[0]]);
    let s = run.map((v) => R.nearest(V[v]).s);
    if (l.closed) {
      // Unwound from its first point, the way the run goes round.
      for (let k = 1; k < n; k++) { while (s[k] < s[k - 1] - R.total / 2) s[k] += R.total; while (s[k] > s[k - 1] + R.total / 2) s[k] -= R.total; }
      const way = s[n - 1] >= s[0] ? 1 : -1, even = s.map((_, k) => s[0] + (way * R.total * k) / n);
      const drift = s.reduce((m, x, k) => m + x - even[k], 0) / n;
      const flat = even.map((x) => x + drift);
      s = s.map((x, k) => flat[k] + Math.max(-0.35, Math.min(0.35, (x - flat[k]) / (R.total / n))) * (R.total / n));
    } else {
      s[0] = 0; s[n - 1] = R.total;
      for (let k = 1; k < n - 1; k++) s[k] = Math.max(s[k], s[k - 1]);
      for (let k = n - 2; k > 0; k--) s[k] = Math.min(s[k], s[k + 1]);
    }
    for (let pass = 0; pass < 8; pass++) s = s.map((x, k) => (!l.closed && (k === 0 || k === n - 1) ? x : 0.5 * x + 0.25 * ((k ? s[k - 1] : s[n - 1] - Math.sign(s[1] - s[0]) * R.total) + (k < n - 1 ? s[k + 1] : s[0] + Math.sign(s[1] - s[0]) * R.total))));
    run.forEach((v, k) => { goal[v] = R.at(l.closed ? ((s[k] % R.total) + R.total) % R.total : s[k]); held.add(v); });
  }
  for (const [n, v] of vertexOf) if ([...runs.keys()].some((i) => lines[i].ends && lines[i].ends.includes(n))) goal[v] = found.nodes[n].point.slice();

  // The rest settle between them, each on the side of the part it belongs to:
  // the regions the creases cut the cage into are matched to the regions the
  // hard edges cut the source into, and a vertex is only ever put back on its own.
  const hard = new Set(lines.flatMap((l) => l.keys));
  const src = chartsOf(source.triangles, edgesOf(source.triangles), hard);
  const own = chartsOf(faces, edges, new Set(creases.keys()));
  const soup = (ids) => { const a = new Float64Array(ids.length * 9); ids.forEach((t, i) => source.triangles[t].forEach((v, k) => a.set(source.positions[v], i * 9 + k * 3))); return a; };
  const tree = (ids) => { const points = soup(ids); return { points, bvh: buildBVH(points), ids }; };
  const whole = tree(source.triangles.map((_, t) => t));
  const closest = (T, p) => bvhClosestPoint(T.bvh, T.points, p);
  const votes = Array.from({ length: own.count }, () => new Map());
  const area = (f) => length(polygonNormal(V, f)) / 2;
  faces.forEach((f, fi) => {
    const c = f.reduce((s, v) => [s[0] + V[v][0] / 4, s[1] + V[v][1] / 4, s[2] + V[v][2] / 4], [0, 0, 0]);
    const hit = closest(whole, c); if (!hit) return;
    const k = src.chart[whole.ids[hit.tri]], m = votes[own.chart[fi]]; m.set(k, (m.get(k) || 0) + area(f));
  });
  const membersOf = new Map(); src.chart.forEach((c, t) => { if (!membersOf.has(c)) membersOf.set(c, []); membersOf.get(c).push(t); });
  const trees = new Map();
  const ground = votes.map((m) => {
    const sum = [...m.values()].reduce((a, b) => a + b, 0), charts = [...m].filter(([, a]) => a > 0.15 * sum).map(([c]) => c).sort((a, b) => a - b);
    const key = charts.join(); if (!charts.length) return whole;
    if (!trees.has(key)) trees.set(key, tree(charts.flatMap((c) => membersOf.get(c))));
    return trees.get(key);
  });
  const free = V.map((_, v) => v).filter((v) => !held.has(v) && onFaces[v].length);
  const settle = (v, p) => { const hit = closest(ground[own.chart[onFaces[v][0]]], p); return hit ? [...hit.point] : p; };
  for (const v of free) goal[v] = settle(v, goal[v]);
  for (let pass = 0; pass < RELAX_PASSES; pass++) {
    const moved = free.map((v) => {
      const c = [0, 0, 0]; for (const w of near[v]) for (let k = 0; k < 3; k++) c[k] += goal[w][k] / near[v].length;
      return settle(v, mix(goal[v], c, 0.5));
    });
    free.forEach((v, i) => { goal[v] = moved[i]; });
  }

  // A quad is folded when a corner of it turns against the surface beneath it.
  const folded = (P) => faces.reduce((n, f, fi) => {
    const c = [0, 1, 2].map((k) => f.reduce((s, v) => s + P[v][k], 0) / 4), T = ground[own.chart[fi]], hit = closest(T, c);
    if (!hit) return n;
    const under = polygonNormal(source.positions, source.triangles[T.ids[hit.tri]]);
    return n + (f.some((v, k) => dot(cross(sub(P[f[(k + 1) % 4]], P[v]), sub(P[f[(k + 3) % 4]], P[v])), under) < 0) ? 1 : 0);
  }, 0);
  const before = folded(V), after = folded(goal);
  if (after > before) return { vertices: V, creases: [], lines: lines.length, mapped: 0, missed: lines.map((l) => l.points), rejected: true, folded: [before, after] };
  return { vertices: goal, creases: [...creases.values()], lines: lines.length, mapped: runs.size, missed, rejected: false, folded: [before, after] };
}

// The cage edges that lie along one of `lines`: both ends on the line, and the
// line between them at most half again as long as the edge, so a chord across a
// small loop is not taken for a side of it. Read from positions alone, so it
// holds whatever was cut off, mirrored or renumbered since the cage was aligned.
export function cageEdgesOnLines(cage, lines, tolerance) {
  const at = cage.vertices.map(() => []);
  lines.forEach((l, i) => {
    const R = ruler(l.points), lo = [0, 1, 2].map((k) => Math.min(...l.points.map((p) => p[k])) - tolerance), hi = [0, 1, 2].map((k) => Math.max(...l.points.map((p) => p[k])) + tolerance);
    cage.vertices.forEach((p, v) => {
      if (p.some((x, k) => x < lo[k] || x > hi[k])) return;
      const q = R.nearest(p);
      if (q.d <= tolerance) at[v].push({ line: i, s: q.s, total: l.closed ? R.total : Infinity });
    });
  });
  const out = [];
  for (const { a, b } of edgesOf(cage.faces).values()) {
    const chord = dist(cage.vertices[a], cage.vertices[b]);
    if (at[a].some((p) => at[b].some((q) => { const d = Math.abs(p.s - q.s); return p.line === q.line && Math.min(d, p.total - d) <= 1.5 * chord + tolerance; }))) out.push([a, b]);
  }
  return out;
}
