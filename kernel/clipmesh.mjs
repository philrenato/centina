// Plane cut of an indexed triangle mesh: keep the part on one side of a plane
// and, for a closed input, close it with a planar cap.
//
// Input and output are flat arrays: positions [x0,y0,z0, x1,...] and indices
// [a0,b0,c0, ...], counter-clockwise seen from outside. The plane is a point
// `origin` and a normal `normal` (any nonzero length). `keepLess: true` keeps
// the half-space where (p - origin) . n <= 0; `false` keeps the other half.
//
// Contracts:
//  * A vertex within `eps` of the plane is on the plane. It is kept on both
//    sides as itself; no cut vertex is made for it, so a plane through mesh
//    vertices leaves no zero-length edge and no duplicate vertex.
//  * A cut vertex is made once per crossed edge (keyed by the edge, not by
//    its coordinates) and then projected onto the plane, so both triangles
//    sharing that edge share the vertex and it lies on the plane to rounding.
//  * A triangle lying in the plane is kept only on the side it bounds: its
//    normal must point out of the kept half-space.
//  * The cap is built from the result's own open boundary edges that lie on
//    the plane, chained into loops, each loop reversed so the cap shares every
//    edge with the cut wall in the opposite direction. Loops are sorted into
//    outer boundaries and holes by their winding about the outward normal,
//    each hole is bridged into the outer boundary that contains it
//    (mergeLoopsKeyhole) and the result is ear-clipped (triangulatePolygon2D).
//    No vertex is added, so a cap over a non-convex section or a section of
//    several loops (an annulus, two separate islands) is a true planar
//    triangulation, not a fan that overlaps itself.
//  * Positions come back as Float64Array: a Float32 copy would move cut
//    vertices off the plane by up to 2^-24 of their magnitude.
//
// Returns { positions, indices, capTriangles, capLoops, openChains }:
// capTriangles is how many of the triangles at the end of `indices` are cap;
// capLoops the number of loops capped; openChains the number of boundary
// chains on the plane that do not close (an open input crossing the plane),
// which are left uncapped. A loop the triangulator cannot cover to within
// 1e-9 of its area (relative) throws by name rather than return a cap with a
// gap or an overlap.
//
// Pure: no DOM, no renderer.

import { mergeLoopsKeyhole, triangulatePolygon2D, triangulationAreaShortfall } from './trimtess.mjs';
import { pointInUVPolygon } from './trim.mjs';

export function clipMeshByPlane(positions, indices, origin = [0, 0, 0], normal = [1, 0, 0], opts = {}) {
  const keepLess = opts.keepLess !== false;
  const cap = opts.cap !== false;
  const len = Math.hypot(normal[0], normal[1], normal[2]);
  if (!(len > 0)) throw new Error('clipMeshByPlane: the plane normal must be a nonzero vector');
  const nx = normal[0] / len, ny = normal[1] / len, nz = normal[2] / len;
  const ox = origin[0], oy = origin[1], oz = origin[2];
  const nVert = positions.length / 3;

  let eps = opts.eps;
  if (eps == null) {
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < nVert; i++) for (let k = 0; k < 3; k++) {
      const v = positions[i * 3 + k];
      if (v < lo[k]) lo[k] = v;
      if (v > hi[k]) hi[k] = v;
    }
    const diag = nVert ? Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) : 0;
    eps = 1e-9 * (diag || 1);
  }

  // Signed side per vertex: negative is kept, 0 is on the plane.
  const side = new Float64Array(nVert);
  for (let i = 0; i < nVert; i++) {
    const d = (positions[i * 3] - ox) * nx + (positions[i * 3 + 1] - oy) * ny + (positions[i * 3 + 2] - oz) * nz;
    const s = keepLess ? d : -d;
    side[i] = Math.abs(s) <= eps ? 0 : s;
  }

  const outPos = [];
  const onPlane = []; // per output vertex: lies on the plane
  const vmap = new Int32Array(nVert).fill(-1);
  const emap = new Map();
  const keepVert = (i) => {
    if (vmap[i] < 0) {
      vmap[i] = outPos.length / 3;
      outPos.push(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
      onPlane.push(side[i] === 0);
    }
    return vmap[i];
  };
  const cutVert = (a, b) => {
    const key = a < b ? a * nVert + b : b * nVert + a;
    let n = emap.get(key);
    if (n === undefined) {
      const t = side[a] / (side[a] - side[b]);
      let cx = positions[a * 3] + (positions[b * 3] - positions[a * 3]) * t;
      let cy = positions[a * 3 + 1] + (positions[b * 3 + 1] - positions[a * 3 + 1]) * t;
      let cz = positions[a * 3 + 2] + (positions[b * 3 + 2] - positions[a * 3 + 2]) * t;
      const d = (cx - ox) * nx + (cy - oy) * ny + (cz - oz) * nz;
      cx -= d * nx; cy -= d * ny; cz -= d * nz;
      n = outPos.length / 3;
      outPos.push(cx, cy, cz);
      onPlane.push(true);
      emap.set(key, n);
    }
    return n;
  };

  // Outward normal of the kept half-space.
  const ux = keepLess ? nx : -nx, uy = keepLess ? ny : -ny, uz = keepLess ? nz : -nz;
  const outIdx = [];
  for (let t = 0; t < indices.length; t += 3) {
    const v = [indices[t], indices[t + 1], indices[t + 2]];
    const s = [side[v[0]], side[v[1]], side[v[2]]];
    if (s[0] === 0 && s[1] === 0 && s[2] === 0) {
      const A = v[0] * 3, B = v[1] * 3, C = v[2] * 3;
      const ex = positions[B] - positions[A], ey = positions[B + 1] - positions[A + 1], ez = positions[B + 2] - positions[A + 2];
      const fx = positions[C] - positions[A], fy = positions[C + 1] - positions[A + 1], fz = positions[C + 2] - positions[A + 2];
      const dn = (ey * fz - ez * fy) * ux + (ez * fx - ex * fz) * uy + (ex * fy - ey * fx) * uz;
      if (dn > 0) outIdx.push(keepVert(v[0]), keepVert(v[1]), keepVert(v[2]));
      continue;
    }
    if (s[0] <= 0 && s[1] <= 0 && s[2] <= 0) { outIdx.push(keepVert(v[0]), keepVert(v[1]), keepVert(v[2])); continue; }
    if (s[0] >= 0 && s[1] >= 0 && s[2] >= 0) continue;
    // The triangle crosses: clip it as a polygon, edge by edge.
    const poly = [];
    for (let k = 0; k < 3; k++) {
      const a = v[k], b = v[(k + 1) % 3];
      if (side[a] <= 0) poly.push(keepVert(a));
      if ((side[a] < 0 && side[b] > 0) || (side[a] > 0 && side[b] < 0)) poly.push(cutVert(a, b));
    }
    for (let k = 1; k + 1 < poly.length; k++) outIdx.push(poly[0], poly[k], poly[k + 1]);
  }

  const body = outIdx.length;
  let capLoops = 0, openChains = 0;
  if (cap) {
    // Open half-edges of the result that lie on the plane.
    const nOut = outPos.length / 3;
    const half = new Set();
    for (let t = 0; t < outIdx.length; t += 3) for (let k = 0; k < 3; k++) half.add(outIdx[t + k] * nOut + outIdx[t + (k + 1) % 3]);
    const next = new Map(); // cap edge b -> [a, ...] (the reverse of each open edge a -> b)
    let open = 0;
    for (const h of half) {
      const a = Math.floor(h / nOut), b = h - a * nOut;
      if (half.has(b * nOut + a) || !onPlane[a] || !onPlane[b]) continue;
      if (!next.has(b)) next.set(b, []);
      next.get(b).push(a);
      open++;
    }
    // Chain the cap edges into loops. An open chain starts where a vertex has
    // more outgoing cap edges than incoming; those are walked off first and
    // left uncapped, so every edge left over lies on a closed loop.
    const indeg = new Map();
    for (const list of next.values()) for (const a of list) indeg.set(a, (indeg.get(a) || 0) + 1);
    const walk = (start) => {
      const loop = [start];
      let cur = start;
      for (;;) {
        const list = next.get(cur);
        if (!list || !list.length) return { loop, closed: false };
        const nxt = list.pop();
        open--;
        if (nxt === start) return { loop, closed: true };
        loop.push(nxt);
        cur = nxt;
      }
    };
    for (const [v, list] of next) {
      let extra = list.length - (indeg.get(v) || 0);
      while (extra-- > 0 && list.length) { walk(v); openChains++; }
    }
    const loops = [];
    while (open > 0) {
      let start = -1;
      for (const [k, list] of next) if (list.length) { start = k; break; }
      const { loop, closed } = walk(start);
      if (closed && loop.length >= 3) loops.push(loop);
    }
    // A plane frame (e1, e2) with e1 x e2 = the outward normal.
    const ax = Math.abs(ux) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    let e1 = [uy * ax[2] - uz * ax[1], uz * ax[0] - ux * ax[2], ux * ax[1] - uy * ax[0]];
    const l1 = Math.hypot(e1[0], e1[1], e1[2]);
    e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    const e2 = [uy * e1[2] - uz * e1[1], uz * e1[0] - ux * e1[2], ux * e1[1] - uy * e1[0]];
    const to2 = (i) => {
      const x = outPos[i * 3] - ox, y = outPos[i * 3 + 1] - oy, z = outPos[i * 3 + 2] - oz;
      const p = [x * e1[0] + y * e1[1] + z * e1[2], x * e2[0] + y * e2[1] + z * e2[2]];
      p.vertex = i;
      return p;
    };
    const area2 = (poly) => {
      let s = 0;
      for (let i = 0; i < poly.length; i++) { const p = poly[i], q = poly[(i + 1) % poly.length]; s += p[0] * q[1] - q[0] * p[1]; }
      return s / 2;
    };
    const outers = [], holes = [];
    for (const loop of loops) {
      const poly = loop.map(to2);
      const a = area2(poly);
      if (a > 0) outers.push({ poly, area: a, holes: [] });
      else if (a < 0) holes.push(poly);
    }
    outers.sort((p, q) => p.area - q.area);
    for (const h of holes) {
      const host = outers.find((o) => h.some((p) => pointInUVPolygon(o.poly, p[0], p[1]) === 'inside'));
      if (!host) throw new Error('clipMeshByPlane: a cap hole lies inside no outer section loop');
      host.holes.push(h);
    }
    for (const o of outers) {
      const merged = o.holes.length ? mergeLoopsKeyhole(o.poly, o.holes) : o.poly;
      const tris = triangulatePolygon2D(merged);
      const want = o.area + o.holes.reduce((s, h) => s + area2(h), 0);
      const { got } = triangulationAreaShortfall(merged, tris);
      if (!(Math.abs(got - want) <= 1e-9 * Math.max(1, Math.abs(want)))) {
        throw new Error(`clipMeshByPlane: the cap over a section loop covers ${got} of ${want} square units`);
      }
      for (const [i, j, k] of tris) {
        const p = merged[i], q = merged[j], r = merged[k];
        const cr = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
        if (cr >= 0) outIdx.push(p.vertex, q.vertex, r.vertex);
        else outIdx.push(p.vertex, r.vertex, q.vertex);
      }
      capLoops += 1 + o.holes.length;
    }
  }

  return {
    positions: Float64Array.from(outPos),
    indices: Uint32Array.from(outIdx),
    capTriangles: (outIdx.length - body) / 3,
    capLoops,
    openChains,
  };
}

// Edge closure of an indexed triangle mesh, from directed edges: a closed,
// consistently wound 2-manifold has every directed edge once and its reverse
// once. boundaryEdges counts directed edges with no reverse; repeatedEdges
// counts directed edges used by more than one triangle (a fold or an
// inconsistent winding); edges is the number of undirected edges with both
// directions present.
export function indexedMeshClosure(indices) {
  const count = new Map();
  let n = 0;
  for (let t = 0; t < indices.length; t++) if (indices[t] + 1 > n) n = indices[t] + 1;
  for (let t = 0; t < indices.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const k = indices[t + e] * n + indices[t + (e + 1) % 3];
      count.set(k, (count.get(k) || 0) + 1);
    }
  }
  let boundary = 0, repeated = 0, twinned = 0;
  for (const [k, c] of count) {
    if (c > 1) repeated++;
    const a = Math.floor(k / n), b = k - a * n;
    if (count.has(b * n + a)) twinned++;
    else boundary++;
  }
  return { boundaryEdges: boundary, repeatedEdges: repeated, edges: twinned / 2 };
}

// Signed volume enclosed by a closed indexed triangle mesh (divergence
// theorem, one tetrahedron per triangle to the first vertex, which keeps the
// sum well conditioned far from the origin). Positive for outward winding.
export function indexedMeshVolume(positions, indices) {
  if (!indices.length) return 0;
  const o0 = positions[0], o1 = positions[1], o2 = positions[2];
  let v = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const ax = positions[a] - o0, ay = positions[a + 1] - o1, az = positions[a + 2] - o2;
    const bx = positions[b] - o0, by = positions[b + 1] - o1, bz = positions[b + 2] - o2;
    const cx = positions[c] - o0, cy = positions[c + 1] - o1, cz = positions[c + 2] - o2;
    v += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  return v / 6;
}

// Total area of an indexed triangle mesh.
export function indexedMeshArea(positions, indices) {
  let a = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const i = indices[t] * 3, j = indices[t + 1] * 3, k = indices[t + 2] * 3;
    const ux = positions[j] - positions[i], uy = positions[j + 1] - positions[i + 1], uz = positions[j + 2] - positions[i + 2];
    const vx = positions[k] - positions[i], vy = positions[k + 1] - positions[i + 1], vz = positions[k + 2] - positions[i + 2];
    a += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
  }
  return a;
}
