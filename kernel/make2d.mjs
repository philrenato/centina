// Make2D: the line drawing of a model seen from one camera.
//
// Pure arrays in, pure arrays out (no scene, no renderer). The page supplies the
// meshes and, when it has a GPU, the packed depth image; this module finds the
// lines worth drawing, projects them, and cuts every one into the runs that can
// be seen and the runs that cannot.
//
//   FEATURE LINES  of an indexed triangle mesh, welded by position:
//     - naked edges (one triangle) and edges shared by more than two;
//     - creases: the surface normal turns by more than `angle` degrees across the
//       edge. Normals are the mesh's own vertex normals when it carries them, so
//       the edges of a smoothly shaded curved surface (continuous normals) are
//       not lines while a box edge (split normals) is; with no normals the
//       triangles' own normals decide;
//     - silhouettes: one triangle faces the eye and its neighbour faces away. A
//       triangle pair wound against each other is read through the shared edge's
//       direction, so a surface whose faces are wound inconsistently does not
//       produce a false silhouette along its flat areas.
//   Edges are chained into polylines; a chain ends at a junction, an end or a
//   turn sharper than MAKE2D_CHAIN_TURN.
//
//   VISIBILITY  by a depth image of the whole scene seen from the same camera.
//   Every pixel stores its depth plus the depth's own screen slope (|dd/dx| +
//   |dd/dy|, MAKE2D_SLOPE_PIXELS pixels' worth), so a line lying on a slanted face is never
//   behind its own face by more than the pixel stores. A sample is hidden only when
//   every one of the 3x3 pixels around it holds something nearer by more than
//   1e-4 of the depth range. A silhouette is at the limb of its own surface,
//   where the surface just inside it is nearer than the limb by far more than any
//   local slope says (the square root of the distance from the limb), and a
//   neighbour that is empty or farther always lets it through; the cost is that a
//   hidden line shows about a pixel before it passes behind an outline.
//
//   PROJECTION  camera right = +u, camera up = +v. Parallel: lengths 1:1.
//   Perspective: the projection onto the plane through the target, so lengths
//   there are 1:1.

// Pixels of depth slope a stored depth carries: a sample is at most one pixel from the centre of its
// own, and the nearest of the 3x3 neighbours another pixel beyond that.
export const MAKE2D_SLOPE_PIXELS = 2;
// A run this short beside a run of the other kind is the width of the 3x3 test, not a line.
export const MAKE2D_SLIVER_PIXELS = 4;
// Pieces of one line left apart by the dedupe rejoin when they meet end to end within this angle.
export const MAKE2D_JOIN_TURN = 10 * Math.PI / 180;
export const MAKE2D_CHAIN_TURN = 45 * Math.PI / 180;
const DEG = Math.PI / 180;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return l > 0 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0]; };

// spec: { position, target, up, projection: 'parallel' | 'perspective' }
export function make2dCamera(spec) {
  const pos = [...spec.position];
  const f = norm(sub(spec.target, pos));
  let r = norm(cross(f, spec.up));
  if (!(Math.hypot(...r) > 0.5)) r = norm(cross(f, Math.abs(f[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0]));
  const u = cross(r, f);
  const D = Math.max(1e-9, Math.hypot(...sub(spec.target, pos)));
  return { pos, f, r, u, D, persp: spec.projection === 'perspective' };
}
// Camera-space coordinates: right, up, depth along the view.
export function make2dToCamera(cam, p) {
  const d = sub(p, cam.pos);
  return [dot(d, cam.r), dot(d, cam.u), dot(d, cam.f)];
}
// The drawing's own coordinates of a camera-space point.
export function make2dPlane(cam, c) {
  const s = cam.persp ? cam.D / c[2] : 1;
  return [c[0] * s, c[1] * s];
}

/* ---------------------------------------------------------------- features */

// mesh: { positions: number[] (xyz, world), normals?: number[] (xyz, world),
//         indices: number[] }.  Returns polylines [{ pts: [[x,y,z]...], closed }].
export function make2dMeshLines(mesh, cam, opts = {}) {
  const angle = (opts.angle ?? 25) * DEG;
  const cosCrease = Math.cos(angle);
  // silhouettesOnly: the feature edges come from an exact boundary representation, so the
  // mesh contributes only the view-dependent contour; skip(a, b) drops a contour segment
  // that an exact edge already draws.
  const silOnly = !!opts.silhouettesOnly, skip = opts.skip || null;
  const P = mesh.positions, N = mesh.normals && mesh.normals.length === P.length ? mesh.normals : null, I = mesh.indices;
  const nv = P.length / 3;
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < nv; i++) for (let k = 0; k < 3; k++) { const v = P[3 * i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  const q = Math.max(1e-9, diag * 1e-6);
  // weld by position
  const keyToId = new Map(), wpos = [], wid = new Int32Array(nv);
  for (let i = 0; i < nv; i++) {
    const key = `${Math.round(P[3 * i] / q)},${Math.round(P[3 * i + 1] / q)},${Math.round(P[3 * i + 2] / q)}`;
    let id = keyToId.get(key);
    if (id === undefined) { id = wpos.length; keyToId.set(key, id); wpos.push([P[3 * i], P[3 * i + 1], P[3 * i + 2]]); }
    wid[i] = id;
  }
  const W = wpos.length;
  const tris = []; // { v:[3 welded], o:[3 original], n, c }
  const minArea2 = (diag * 1e-7) ** 2;
  for (let t = 0; t + 2 < I.length; t += 3) {
    const o = [I[t], I[t + 1], I[t + 2]], v = [wid[o[0]], wid[o[1]], wid[o[2]]];
    if (v[0] === v[1] || v[1] === v[2] || v[0] === v[2]) continue;
    const a = wpos[v[0]], b = wpos[v[1]], c = wpos[v[2]];
    const cr = cross(sub(b, a), sub(c, a));
    const l2 = dot(cr, cr);
    if (!(l2 > minArea2)) continue;
    const l = Math.sqrt(l2);
    tris.push({ v, o, n: [cr[0] / l, cr[1] / l, cr[2] / l], c: [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3] });
  }
  const edges = new Map(); // key -> { a, b, list: [{ t, fwd }] }
  tris.forEach((tr, ti) => {
    for (let k = 0; k < 3; k++) {
      const a = tr.v[k], b = tr.v[(k + 1) % 3];
      const lo2 = Math.min(a, b), hi2 = Math.max(a, b), key = lo2 * W + hi2;
      let e = edges.get(key);
      if (!e) { e = { a: lo2, b: hi2, list: [] }; edges.set(key, e); }
      e.list.push({ t: ti, fwd: a === lo2 });
    }
  });
  const cornerNormal = (tr, vid) => {
    if (N) {
      const k = tr.v.indexOf(vid), oi = tr.o[k];
      const n = [N[3 * oi], N[3 * oi + 1], N[3 * oi + 2]], l = Math.hypot(...n);
      if (l > 1e-9) return [n[0] / l, n[1] / l, n[2] / l];
    }
    return tr.n;
  };
  const toEye = (c) => (cam.persp ? sub(cam.pos, c) : [-cam.f[0], -cam.f[1], -cam.f[2]]);
  const keep = [];
  for (const e of edges.values()) {
    const L = e.list;
    if (L.length !== 2) { if (!silOnly) keep.push(e); continue; }
    const A = tris[L[0].t], B = tris[L[1].t];
    let crease = false;
    for (const vid of [e.a, e.b]) {
      if (Math.abs(dot(cornerNormal(A, vid), cornerNormal(B, vid))) < cosCrease) { crease = true; break; }
    }
    if (crease) { if (!silOnly) keep.push(e); continue; }
    // silhouette: faces toward the eye on one side and away on the other
    const nB = L[0].fwd === L[1].fwd ? [-B.n[0], -B.n[1], -B.n[2]] : B.n;
    const sA = dot(A.n, toEye(A.c)), sB = dot(nB, toEye(B.c));
    const eps = 1e-9 * (cam.persp ? cam.D : 1);
    if (((sA > eps && sB < -eps) || (sA < -eps && sB > eps)) && !(skip && skip(wpos[e.a], wpos[e.b]))) keep.push(e);
  }
  return chainEdges(keep, wpos);
}

/* ------------------------------------------------------------ exact edges */

// A spatial index over 3D segments: closest-point queries within `tol`.
function makeSegIndex(cell) {
  const map = new Map();
  const key = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
  const insert = (ref, a, b) => {
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / cell));
    const seen = new Set();
    for (let k = 0; k <= n; k++) {
      const t = k / n, kk = key(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
      if (seen.has(kk)) continue; seen.add(kk);
      let l = map.get(kk); if (!l) { l = []; map.set(kk, l); } l.push(ref);
    }
  };
  const near = (p, fn) => {
    const cx = Math.floor(p[0] / cell), cy = Math.floor(p[1] / cell), cz = Math.floor(p[2] / cell);
    const seen = new Set();
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      const l = map.get(`${cx + dx},${cy + dy},${cz + dz}`);
      if (l) for (const r of l) if (!seen.has(r)) { seen.add(r); fn(r); }
    }
  };
  return { insert, near };
}
function closestOnSeg(p, a, b) {
  const ab = sub(b, a), l2 = dot(ab, ab);
  const t = l2 > 0 ? Math.max(0, Math.min(1, dot(sub(p, a), ab) / l2)) : 0;
  const q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
  return { t, d: Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) };
}

// The drawn lines of a boundary representation. faces: [{ loops: [{ pts: [[x,y,z]...], nrm: [[x,y,z] | null ...] }] }]
// where each loop is one closed boundary of a face sampled along the true curve (no repeated first
// point) and nrm the face's unit normal at each sample. A stretch of a loop that lies on another face's
// loop (or on another stretch of its own, as the seam of a surface closed on itself) (within `tol`) is a shared edge and is emitted once, by the lowest-numbered face of the pair;
// it is dropped when the two faces' normals differ by less than `angle` degrees all along it (a
// tangent seam). A stretch no other loop touches is a free boundary and is always drawn. Lines end
// at corners (turn over MAKE2D_CHAIN_TURN). Returns [{ pts, closed }].
export function make2dExactEdges(faces, opts = {}) {
  const cosA = Math.cos((opts.angle ?? 25) * DEG);
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const f of faces) for (const L of f.loops) for (const p of L.pts) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
  const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(diag > 0)) return [];
  const tol = opts.tol ?? diag * 1e-4;
  const idx = makeSegIndex(Math.max(tol * 2, diag / 256));
  faces.forEach((f, fi) => f.loops.forEach((L) => {
    const m = L.pts.length;
    for (let i = 0; i < m; i++) idx.insert({ f: fi, L, i }, L.pts[i], L.pts[(i + 1) % m]);
  }));
  const out = [];
  faces.forEach((f, fi) => f.loops.forEach((L) => {
    const P = L.pts, N = L.nrm || [], m = P.length;
    if (m < 2) return;
    // for each sample: the other faces whose boundary passes within tol, with their normal there
    const cover = P.map((p, si) => {
      const best = new Map();
      idx.near(p, (r) => {
        const q = r.L.pts, k = q.length;
        // a boundary meeting itself (the seam of a surface closed on itself) counts; its own neighbours do not
        if (r.L === L) { const gap = Math.abs(r.i - si); if (Math.min(gap, k - gap) <= 2) return; }
        const a = q[r.i], b = q[(r.i + 1) % k];
        const c = closestOnSeg(p, a, b);
        if (c.d > tol) return;
        const cur = best.get(r.f);
        if (cur && cur.d <= c.d) return;
        const n0 = r.L.nrm && r.L.nrm[r.i], n1 = r.L.nrm && r.L.nrm[(r.i + 1) % k];
        best.set(r.f, { d: c.d, n: n0 && n1 ? [n0[0] + (n1[0] - n0[0]) * c.t, n0[1] + (n1[1] - n0[1]) * c.t, n0[2] + (n1[2] - n0[2]) * c.t] : (n0 || n1 || null) });
      });
      return best;
    });
    const draw = new Uint8Array(m);
    for (let i = 0; i < m; i++) {
      const j = (i + 1) % m;
      if (Math.hypot(P[j][0] - P[i][0], P[j][1] - P[i][1], P[j][2] - P[i][2]) < tol * 1e-3) continue;
      const shared = [...cover[i].keys()].filter((b) => cover[j].has(b));
      if (!shared.length) { draw[i] = 1; continue; }
      if (Math.min(...shared) < fi) continue; // a lower-numbered face draws it
      // A sample without a normal (a pole, a collapsed corner) defers to the segment's other end;
      // with no normal pair at either end the stretch counts as a crease.
      let crease = false, judged = false;
      for (const b of shared) for (const [s, c] of [[i, cover[i].get(b)], [j, cover[j].get(b)]]) {
        const na = N[s], nb = c.n;
        if (!na || !nb) continue;
        const l = Math.hypot(nb[0], nb[1], nb[2]);
        if (!(l > 0)) continue;
        judged = true;
        if (Math.abs(dot(na, nb)) / l < cosA) crease = true;
      }
      if (!judged) crease = true;
      draw[i] = crease ? 1 : 0;
    }
    const cut = new Uint8Array(m); // a corner at vertex i, between segments i-1 and i
    for (let i = 0; i < m; i++) {
      const a = P[(i + m - 1) % m], b = P[i], c = P[(i + 1) % m];
      const x = norm(sub(b, a)), y = norm(sub(c, b));
      cut[i] = Math.acos(Math.max(-1, Math.min(1, dot(x, y)))) > MAKE2D_CHAIN_TURN ? 1 : 0;
    }
    if (draw.every((d) => d) && !cut.some((c) => c)) { out.push({ pts: P.map((p) => p.slice()), closed: true }); return; }
    for (let s = 0; s < m; s++) {
      const prev = (s + m - 1) % m;
      if (!draw[s] || !(!draw[prev] || cut[s])) continue;
      const pts = [P[s]];
      let i = s;
      do { i = (i + 1) % m; pts.push(P[i]); } while (draw[i] && !cut[i] && i !== s);
      out.push({ pts: pts.map((p) => p.slice()), closed: false });
    }
  }));
  return out;
}

// A test for "this 3D segment lies along one of these polylines": both ends within `endTol` and the
// middle within max(endTol, a tenth of its length, at most 3 endTol) of one.
export function make2dCoverTest(polys, endTol) {
  const idx = makeSegIndex(Math.max(endTol * 4, 1e-9));
  for (const pl of polys) {
    const n = pl.pts.length, m = pl.closed ? n : n - 1;
    for (let i = 0; i < m; i++) idx.insert([pl.pts[i], pl.pts[(i + 1) % n]], pl.pts[i], pl.pts[(i + 1) % n]);
  }
  const within = (p, lim) => {
    let hit = false;
    idx.near(p, (s) => { if (!hit && closestOnSeg(p, s[0], s[1]).d <= lim) hit = true; });
    return hit;
  };
  return (a, b) => {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    return within(a, endTol) && within(b, endTol) && within(mid, Math.max(endTol, Math.min(len * 0.1, endTol * 3)));
  };
}

function chainEdges(keep, wpos) {
  const adj = new Map();
  const add = (v, ei) => { let l = adj.get(v); if (!l) { l = []; adj.set(v, l); } l.push(ei); };
  keep.forEach((e, i) => { add(e.a, i); add(e.b, i); });
  const used = new Uint8Array(keep.length);
  const other = (e, v) => (e.a === v ? e.b : e.a);
  const turn = (p, q, r) => {
    const a = norm(sub(q, p)), b = norm(sub(r, q));
    return Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  };
  // a node the chain may run through: two edges, and the line bends by less than the limit
  const passes = (v, ei) => {
    const l = adj.get(v);
    if (l.length !== 2) return -1;
    const nx = l[0] === ei ? l[1] : l[0];
    return nx;
  };
  const out = [];
  const walk = (startV, firstEdge) => {
    const pts = [wpos[startV]];
    let v = startV, ei = firstEdge, closed = false;
    for (;;) {
      used[ei] = 1;
      const e = keep[ei], w = other(e, v);
      pts.push(wpos[w]);
      if (w === startV && pts.length > 2) { closed = true; break; }
      const nx = passes(w, ei);
      if (nx < 0 || used[nx]) break;
      if (turn(pts[pts.length - 2], pts[pts.length - 1], wpos[other(keep[nx], w)]) > MAKE2D_CHAIN_TURN) break;
      v = w; ei = nx;
    }
    if (closed) pts.pop();
    out.push({ pts, closed });
  };
  // A node ends a chain when its degree is not two or the line turns sharply through it.
  const isBreak = (v) => {
    const l = adj.get(v);
    if (l.length !== 2) return true;
    const e0 = keep[l[0]], e1 = keep[l[1]];
    return turn(wpos[other(e0, v)], wpos[v], wpos[other(e1, v)]) > MAKE2D_CHAIN_TURN;
  };
  for (const [v, l] of adj) {
    if (!isBreak(v)) continue;
    for (const ei of l) if (!used[ei]) walk(v, ei);
  }
  for (let i = 0; i < keep.length; i++) if (!used[i]) walk(keep[i].a, i);
  return out;
}

/* -------------------------------------------------------------------- grid */

// The depth image's frame: screen coordinates (xc/d perspective, xc parallel) of
// the lines, padded, at one pixel size on both axes. `scenePts` bound the depth
// range of everything that can hide a line.
export function make2dGrid(cam, linePts, scenePts, opts = {}) {
  const maxPx = opts.maxPx ?? 2048, pad = opts.pad ?? 0.02;
  let dMax = -Infinity, dMinPos = Infinity;
  const all = [];
  for (const p of scenePts) all.push(make2dToCamera(cam, p));
  const lines = [];
  for (const p of linePts) lines.push(make2dToCamera(cam, p));
  for (const c of [...all, ...lines]) { if (c[2] > dMax) dMax = c[2]; if (c[2] > 0 && c[2] < dMinPos) dMinPos = c[2]; }
  if (!(dMax > 0) && cam.persp) return null;
  let near, far;
  if (cam.persp) {
    near = Math.max(dMax * 1e-3, dMinPos * 0.5);
    far = dMax * 1.001 + 1e-6;
  } else {
    let dMin = Infinity;
    for (const c of [...all, ...lines]) if (c[2] < dMin) dMin = c[2];
    const span = Math.max(dMax - dMin, 1e-6);
    near = dMin - 0.01 * span - 1e-6; far = dMax + 0.01 * span + 1e-6;
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const c of lines) {
    if (cam.persp && c[2] < near) continue;
    const sx = cam.persp ? c[0] / c[2] : c[0], sy = cam.persp ? c[1] / c[2] : c[1];
    if (sx < x0) x0 = sx; if (sx > x1) x1 = sx; if (sy < y0) y0 = sy; if (sy > y1) y1 = sy;
  }
  if (!(x1 >= x0)) return null;
  const ext = Math.max(x1 - x0, y1 - y0, 1e-9);
  x0 -= ext * pad; x1 += ext * pad; y0 -= ext * pad; y1 += ext * pad;
  const full = Math.max(x1 - x0, y1 - y0);
  const pxs = full / maxPx;
  const Wd = Math.max(8, Math.ceil((x1 - x0) / pxs)), Hd = Math.max(8, Math.ceil((y1 - y0) / pxs));
  return { persp: cam.persp, near, far, sx0: x0, sy0: y0, sx1: x0 + Wd * pxs, sy1: y0 + Hd * pxs, W: Wd, H: Hd, pxs };
}

// A depth image (Float32Array of camera depths, Infinity where nothing is drawn)
// from the page's packed RGBA8 read-back (three bytes of a 0..1 fraction of
// near..far; white is empty).
export function make2dDecodeDepth(rgba, grid) {
  const n = grid.W * grid.H, out = new Float32Array(n), span = grid.far - grid.near;
  for (let i = 0; i < n; i++) {
    const r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
    if (r === 255 && g === 255 && b === 255) { out[i] = Infinity; continue; }
    out[i] = grid.near + (r / 255 + g / 65025 + b / 16581375) * span;
  }
  return { W: grid.W, H: grid.H, data: out };
}

// The same image drawn in software: nearest-wins triangle fill at pixel centres,
// each pixel holding depth plus slope as the GPU's packed image does.
// A triangle with a corner behind the near plane is left out, which is why the
// GPU is preferred.
export function make2dRasterDepth(grid, cam, meshes) {
  const { W, H } = grid, data = new Float32Array(W * H).fill(Infinity);
  const toS = (p) => {
    const c = make2dToCamera(cam, p);
    const sx = cam.persp ? c[0] / c[2] : c[0], sy = cam.persp ? c[1] / c[2] : c[1];
    return [(sx - grid.sx0) / grid.pxs, (sy - grid.sy0) / grid.pxs, c[2]];
  };
  for (const m of meshes) {
    const P = m.positions, I = m.indices, cache = new Map();
    const at = (i) => { let s = cache.get(i); if (!s) { s = toS([P[3 * i], P[3 * i + 1], P[3 * i + 2]]); cache.set(i, s); } return s; };
    for (let t = 0; t + 2 < I.length; t += 3) {
      const a = at(I[t]), b = at(I[t + 1]), c = at(I[t + 2]);
      if (cam.persp && (a[2] < grid.near || b[2] < grid.near || c[2] < grid.near)) continue;
      const den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
      if (Math.abs(den) < 1e-12) continue;
      const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]) - 0.5)), x1 = Math.min(W - 1, Math.ceil(Math.max(a[0], b[0], c[0]) + 0.5));
      const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]) - 0.5)), y1 = Math.min(H - 1, Math.ceil(Math.max(a[1], b[1], c[1]) + 0.5));
      const ea = 1e-9;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const l0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den;
        const l1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den;
        const l2 = 1 - l0 - l1;
        if (l0 < -ea || l1 < -ea || l2 < -ea) continue;
        const d = cam.persp ? 1 / (l0 / a[2] + l1 / b[2] + l2 / c[2]) : l0 * a[2] + l1 * b[2] + l2 * c[2];
        // screen slope of the depth over this triangle
        const g0x = (b[1] - c[1]) / den, g0y = (c[0] - b[0]) / den, g1x = (c[1] - a[1]) / den, g1y = (a[0] - c[0]) / den;
        const g2x = -g0x - g1x, g2y = -g0y - g1y;
        let sx, sy;
        if (cam.persp) { const k2 = -d * d; sx = k2 * (g0x / a[2] + g1x / b[2] + g2x / c[2]); sy = k2 * (g0y / a[2] + g1y / b[2] + g2y / c[2]); }
        else { sx = g0x * a[2] + g1x * b[2] + g2x * c[2]; sy = g0y * a[2] + g1y * b[2] + g2y * c[2]; }
        const stored = d + MAKE2D_SLOPE_PIXELS * (Math.abs(sx) + Math.abs(sy));
        const k = y * W + x;
        if (stored < data[k]) data[k] = stored;
      }
    }
  }
  return { W, H, data };
}

/* ------------------------------------------------------------- visibility */

function makeVisible(cam, grid, depth) {
  const range = grid.far - grid.near, base = 1e-4 * range;
  const { W, H, data } = depth;
  return (p) => {
    const c = make2dToCamera(cam, p);
    const sx = cam.persp ? c[0] / c[2] : c[0], sy = cam.persp ? c[1] / c[2] : c[1];
    const ix = Math.floor((sx - grid.sx0) / grid.pxs), iy = Math.floor((sy - grid.sy0) / grid.pxs);
    if (ix < 0 || iy < 0 || ix >= W || iy >= H) return true;
    const lim = c[2] - base;
    for (let y = Math.max(0, iy - 1); y <= Math.min(H - 1, iy + 1); y++) {
      for (let x = Math.max(0, ix - 1); x <= Math.min(W - 1, ix + 1); x++) if (data[y * W + x] >= lim) return true;
    }
    return false;
  };
}

// polys: [{ pts: [[x,y,z]], closed }].  Returns { visible, hidden } as
// [{ pts: [[u,v]], closed, src }] in the drawing's coordinates.
export function make2dSplit(polys, cam, grid, depth, opts = {}) {
  const vis = makeVisible(cam, grid, depth);
  const nearClip = cam.persp ? grid.near : -Infinity;
  const pxLen = (a, b) => {
    const ca = make2dToCamera(cam, a), cb = make2dToCamera(cam, b);
    const ax = cam.persp ? ca[0] / ca[2] : ca[0], ay = cam.persp ? ca[1] / ca[2] : ca[1];
    const bx = cam.persp ? cb[0] / cb[2] : cb[0], by = cam.persp ? cb[1] / cb[2] : cb[1];
    return Math.hypot(bx - ax, by - ay) / grid.pxs;
  };
  const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  const depthOf = (p) => dot(sub(p, cam.pos), cam.f);
  const visible = [], hidden = [];
  const to2 = (p) => make2dPlane(cam, make2dToCamera(cam, p));
  const bisect = (a, b, va) => {
    let lo = a, hi = b;
    for (let i = 0; i < 8; i++) { const m = lerp(lo, hi, 0.5); if (vis(m) === va) lo = m; else hi = m; }
    return lerp(lo, hi, 0.5);
  };
  poly: for (let pi = 0; pi < polys.length; pi++) {
    const poly = polys[pi];
    let src = poly.pts.slice();
    if (poly.closed) src.push(src[0]);
    // pieces in front of the near plane
    const pieces = [];
    let cur = [], clipped = false;
    for (let i = 0; i < src.length; i++) {
      const d = depthOf(src[i]);
      if (d >= nearClip) {
        if (i > 0 && depthOf(src[i - 1]) < nearClip) { const d0 = depthOf(src[i - 1]); cur.push(lerp(src[i - 1], src[i], (nearClip - d0) / (d - d0))); clipped = true; }
        cur.push(src[i]);
      } else {
        if (i > 0 && depthOf(src[i - 1]) >= nearClip) { const d0 = depthOf(src[i - 1]); cur.push(lerp(src[i - 1], src[i], (nearClip - d0) / (d - d0))); clipped = true; }
        if (cur.length > 1) pieces.push(cur);
        cur = []; clipped = true;
      }
    }
    if (cur.length > 1) pieces.push(cur);
    for (const piece of pieces) {
      const wholeClosed = poly.closed && !clipped && pieces.length === 1;
      // samples about a pixel apart
      const S = [], isV = [];
      S.push(piece[0]); isV.push(true);
      for (let i = 0; i + 1 < piece.length; i++) {
        const n = Math.min(4000, Math.max(1, Math.ceil(pxLen(piece[i], piece[i + 1]))));
        for (let k = 1; k <= n; k++) { S.push(k === n ? piece[i + 1] : lerp(piece[i], piece[i + 1], k / n)); isV.push(k === n); }
      }
      const v = S.map((p) => vis(p));
      const runs = [];
      let run = { state: v[0], pts: [S[0]] };
      for (let k = 1; k < S.length; k++) {
        if (v[k] === run.state) { if (isV[k]) run.pts.push(S[k]); continue; }
        const B = bisect(S[k - 1], S[k], v[k - 1]);
        run.pts.push(B); runs.push(run);
        run = { state: v[k], pts: [B] };
        if (isV[k]) run.pts.push(S[k]);
      }
      runs.push(run);
      if (wholeClosed && runs.length === 1) {
        const pts = runs[0].pts.slice(0, -1).map(to2);
        (runs[0].state ? visible : hidden).push({ pts, closed: true, src: pi });
        continue;
      }
      if (wholeClosed && runs.length > 1 && runs[0].state === runs[runs.length - 1].state) {
        const last = runs.pop();
        runs[0].pts = last.pts.concat(runs[0].pts.slice(1));
      }
      for (const r of runs) {
        const pts = r.pts.map(to2);
        let len = 0;
        for (let i = 1; i < pts.length; i++) len += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        // a bit of a line shorter than MAKE2D_SLIVER_PIXELS beside a run of the other kind is the
        // few-pixel uncertainty of where the depth image changes, not a line
        if (!(len > (runs.length > 1 ? MAKE2D_SLIVER_PIXELS : 0.5) * grid.pxs * (cam.persp ? cam.D : 1))) continue;
        (r.state ? visible : hidden).push({ pts, closed: false, src: pi });
      }
    }
  }
  return { visible, hidden };
}

/* ------------------------------------------------------------------ dedupe */

// Drops segments that lie on segments already kept: the drawing of a line seen
// along a coincident one (a box's lower edges under its upper ones). Hidden
// segments are tested against every visible one first. Five points along the
// segment must each lie within `tol` of a kept segment.
export function make2dDedupe(visible, hidden, tol) {
  const cell = Math.max(tol * 4, 1e-9);
  const grid = new Map();
  const segs = [];
  const keyOf = (x, y) => `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
  const insert = (a, b) => {
    const id = segs.length; segs.push([a, b]);
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / cell));
    const seen = new Set();
    for (let k = 0; k <= n; k++) {
      const x = a[0] + (b[0] - a[0]) * k / n, y = a[1] + (b[1] - a[1]) * k / n;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        const key = keyOf(x + dx * cell, y + dy * cell);
        if (seen.has(key)) continue; seen.add(key);
        let l = grid.get(key); if (!l) { l = []; grid.set(key, l); } l.push(id);
      }
    }
  };
  const distTo = (p, s) => {
    const [a, b] = s, dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    let t = l2 > 0 ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
  };
  const onKept = (p) => {
    const cands = grid.get(keyOf(p[0], p[1]));
    if (!cands) return false;
    for (const id of cands) if (distTo(p, segs[id]) <= tol) return true;
    return false;
  };
  // Five points along the segment each lie on some kept segment (not necessarily the same one: two
  // finely sampled copies of one curve have their vertices out of step).
  const covered = (a, b) => {
    for (const t of [0.5, 0, 1, 0.25, 0.75]) {
      if (!onKept([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])) return false;
    }
    return true;
  };
  const pass = (list, firstPass) => {
    const out = [];
    for (const pl of list) {
      const pts = pl.pts, n = pts.length, m = pl.closed ? n : n - 1;
      const keepSeg = [];
      for (let i = 0; i < m; i++) {
        const a = pts[i], b = pts[(i + 1) % n];
        if (Math.hypot(b[0] - a[0], b[1] - a[1]) < tol * 0.01) { keepSeg.push(false); continue; }
        const dup = covered(a, b);
        keepSeg.push(!dup);
        if (!dup && !firstPass) insert(a, b);
      }
      if (firstPass) { /* visible lines are tested against each other in turn */ }
      // rebuild runs of kept segments
      if (keepSeg.every((k) => k) && !pl.closed) { out.push(pl); continue; }
      if (keepSeg.every((k) => k) && pl.closed) { out.push(pl); continue; }
      let run = null;
      const flush = () => { if (run && run.length > 1) out.push({ ...pl, pts: run, closed: false }); run = null; };
      for (let i = 0; i < m; i++) {
        if (keepSeg[i]) { if (!run) run = [pts[i]]; run.push(pts[(i + 1) % n]); } else flush();
      }
      flush();
    }
    return out;
  };
  // visible first: each kept visible segment joins the index as it is accepted
  const keptVisible = [];
  for (const pl of visible) {
    const pts = pl.pts, n = pts.length, m = pl.closed ? n : n - 1;
    const keepSeg = [];
    for (let i = 0; i < m; i++) {
      const a = pts[i], b = pts[(i + 1) % n];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) < tol * 0.01) { keepSeg.push(false); continue; }
      const dup = covered(a, b);
      keepSeg.push(!dup);
      if (!dup) insert(a, b);
    }
    if (keepSeg.every((k) => k)) { keptVisible.push(pl); continue; }
    let run = null;
    const flush = () => { if (run && run.length > 1) keptVisible.push({ ...pl, pts: run, closed: false }); run = null; };
    for (let i = 0; i < m; i++) { if (keepSeg[i]) { if (!run) run = [pts[i]]; run.push(pts[(i + 1) % n]); } else flush(); }
    flush();
  }
  const keptHidden = pass(hidden, false);
  return { visible: make2dJoin(keptVisible, tol), hidden: make2dJoin(keptHidden, tol) };
}

// Joins open polylines end to end where exactly two meet and the line bends by
// less than MAKE2D_JOIN_TURN, then drops the vertices a straight run does not need
// (within a tenth of `tol` of the line through its neighbours).
export function make2dJoin(list, tol) {
  const cell = Math.max(tol * 2, 1e-9);
  const open = list.filter((p) => !p.closed && p.pts.length > 1).map((p) => ({ ...p, pts: p.pts.slice(), used: false }));
  const closed = list.filter((p) => p.closed || p.pts.length < 2);
  const idx = new Map();
  const key = (x, y) => `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
  open.forEach((pl, i) => { for (const e of [0, 1]) { const q = e ? pl.pts[pl.pts.length - 1] : pl.pts[0]; const k = key(q[0], q[1]); let l = idx.get(k); if (!l) { l = []; idx.set(k, l); } l.push([i, e]); } });
  const near = (q, self) => {
    const out = [];
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      for (const [i, e] of idx.get(key(q[0] + dx * cell, q[1] + dy * cell)) || []) {
        const pl = open[i];
        if (pl.used || i === self) continue;
        const r = e ? pl.pts[pl.pts.length - 1] : pl.pts[0];
        if (Math.hypot(r[0] - q[0], r[1] - q[1]) <= tol) out.push([i, e]);
      }
    }
    return out;
  };
  const dir = (a, b) => { const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; };
  const out = [];
  for (let i = 0; i < open.length; i++) {
    const pl = open[i];
    if (pl.used) continue;
    pl.used = true;
    let pts = pl.pts;
    for (const side of [1, 0]) {
      for (;;) {
        const q = side ? pts[pts.length - 1] : pts[0];
        const c = near(q, i).filter(([j]) => !open[j].used);
        if (c.length !== 1) break;
        const [j, e] = c[0], nb = open[j];
        // a third line ending here makes this a junction, not a continuation
        const np = e ? nb.pts.slice().reverse() : nb.pts.slice();
        const d0 = side ? dir(pts[pts.length - 2], pts[pts.length - 1]) : dir(pts[1], pts[0]);
        const d1 = dir(np[0], np[1] || np[0]);
        if (Math.acos(Math.max(-1, Math.min(1, d0[0] * d1[0] + d0[1] * d1[1]))) > MAKE2D_JOIN_TURN) break;
        nb.used = true;
        pts = side ? pts.concat(np.slice(1)) : np.slice().reverse().concat(pts.slice(1));
      }
    }
    out.push({ ...pl, pts: thin(pts, tol * 0.1), used: undefined });
  }
  return [...closed, ...out.map((o) => { delete o.used; return o; })];
}
function thin(pts, eps) {
  if (pts.length < 3) return pts;
  const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop();
    let worst = -1, wd = eps;
    const [ax, ay] = pts[a], dx = pts[b][0] - ax, dy = pts[b][1] - ay, l = Math.hypot(dx, dy) || 1;
    for (let i = a + 1; i < b; i++) {
      const d = Math.abs((pts[i][0] - ax) * dy - (pts[i][1] - ay) * dx) / l;
      if (d > wd) { wd = d; worst = i; }
    }
    if (worst >= 0) { keep[worst] = 1; stack.push([a, worst], [worst, b]); }
  }
  return pts.filter((_, i) => keep[i]);
}
