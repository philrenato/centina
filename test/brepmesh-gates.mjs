// Measurements for the brepmesh gates, kept apart from the tessellator so a
// gate never reuses the code it checks.
//
//   chordAngleBound   G2: at 7 points per triangle (corners, edge midpoints,
//                     centroid), the exact closest-point distance to the
//                     face's surface and the angle between the interpolated
//                     normal and the exact one there. Closest points come
//                     from kernel/trim.mjs's own refinement, seeded by the
//                     interpolated (u, v).
//   countLeaks        G3: rays from interior points that hit no triangle,
//                     with the watertight ray-triangle test of Woop, Benthin
//                     and Wald (JCGT 2013): no epsilon, and a ray through a
//                     shared edge or vertex of two triangles with
//                     bit-identical corners hits at least one of them.
//   splitFacesMesh    the edgesPerFace red: every face tessellated as its own
//                     body, so no edge is shared.
import { surfacePointAndPartials } from '../kernel/surface.mjs';
import { refineClosestPointOnSurface } from '../kernel/trim.mjs';
import { tessellateBrep } from '../kernel/brepmesh.mjs';

export function chordAngleBound(body, mesh) {
  const { positions: P, vertexPosition: VP, normals: N, uvs: UV, triangles: T, triangleFace: TF } = mesh;
  let maxChord = 0, maxAngle = 0;
  const W = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3, 1 / 3, 1 / 3]];
  for (let t = 0; t < T.length / 3; t++) {
    const face = body.faces[TF[t]];
    const srf = body.surfaces[face.surfaceIndex];
    const sgn = face.reversed ? -1 : 1;
    const v = [T[3 * t], T[3 * t + 1], T[3 * t + 2]];
    const tu = (UV[2 * v[0]] + UV[2 * v[1]] + UV[2 * v[2]]) / 3, tv = (UV[2 * v[0] + 1] + UV[2 * v[1] + 1] + UV[2 * v[2] + 1]) / 3;
    for (const w of W) {
      const p = [0, 0, 0], n = [0, 0, 0];
      let u = 0, vv = 0;
      for (let k = 0; k < 3; k++) {
        const pi = VP[v[k]];
        for (let c = 0; c < 3; c++) { p[c] += w[k] * P[3 * pi + c]; n[c] += w[k] * N[3 * v[k] + c]; }
        u += w[k] * UV[2 * v[k]]; vv += w[k] * UV[2 * v[k] + 1];
      }
      const r = refineClosestPointOnSurface(srf, p, u, vv);
      if (r.distance > maxChord) maxChord = r.distance;
      // The normal there as seen from the triangle's own side: a closest
      // point on a seam or crease is on both sides, so it is taken back onto
      // the seed's side of a closed direction and nudged toward the
      // triangle's centroid.
      const [cu, cv] = towardSeed(srf, r.u, r.v, u, vv, tu, tv);
      const { su, sv } = surfacePointAndPartials(srf, cu, cv);
      const e = [su[1] * sv[2] - su[2] * sv[1], su[2] * sv[0] - su[0] * sv[2], su[0] * sv[1] - su[1] * sv[0]];
      const le = Math.hypot(...e), ln = Math.hypot(...n);
      if (!(le > 1e-12 * (Math.hypot(...su) + Math.hypot(...sv)) ** 2) || !(ln > 0)) continue;
      const c = sgn * (e[0] * n[0] + e[1] * n[1] + e[2] * n[2]) / (le * ln);
      const a = Math.acos(Math.max(-1, Math.min(1, c))) * 180 / Math.PI;
      if (a > maxAngle) maxAngle = a;
    }
  }
  return { maxChord, maxAngle };
}

function towardSeed(srf, cu, cv, su0, sv0, tu, tv) {
  const u0 = srf.knotsU[0], u1 = srf.knotsU[srf.knotsU.length - 1], v0 = srf.knotsV[0], v1 = srf.knotsV[srf.knotsV.length - 1];
  const pu = u1 - u0, pv = v1 - v0;
  if (cu - su0 > pu / 2) cu -= pu; else if (su0 - cu > pu / 2) cu += pu;
  if (cv - sv0 > pv / 2) cv -= pv; else if (sv0 - cv > pv / 2) cv += pv;
  cu += (tu - cu) * 1e-6; cv += (tv - cv) * 1e-6;
  return [Math.min(u1, Math.max(u0, cu)), Math.min(v1, Math.max(v0, cv))];
}

// A median-split BVH over the mesh's triangles, for the leak count only.
function buildTree(mesh) {
  const { positions: P, vertexPosition: VP, triangles: T } = mesh;
  const n = T.length / 3;
  const tri = new Float64Array(n * 9);
  for (let t = 0; t < n; t++) for (let k = 0; k < 3; k++) { const p = VP[T[3 * t + k]]; for (let c = 0; c < 3; c++) tri[9 * t + 3 * k + c] = P[3 * p + c]; }
  const idx = new Int32Array(n); for (let i = 0; i < n; i++) idx[i] = i;
  const cen = (t, ax) => tri[9 * t + ax] + tri[9 * t + 3 + ax] + tri[9 * t + 6 + ax];
  const nodes = [];
  const build = (lo, hi) => {
    const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let i = lo; i < hi; i++) for (let k = 0; k < 9; k++) { const c = k % 3, x = tri[9 * idx[i] + k]; if (x < box[c]) box[c] = x; if (x > box[3 + c]) box[3 + c] = x; }
    const node = { box, lo, hi, l: null, r: null };
    nodes.push(node);
    if (hi - lo > 4) {
      const ext = [box[3] - box[0], box[4] - box[1], box[5] - box[2]];
      const ax = ext[0] >= ext[1] && ext[0] >= ext[2] ? 0 : ext[1] >= ext[2] ? 1 : 2;
      const part = Array.from(idx.subarray(lo, hi)).sort((a, b) => cen(a, ax) - cen(b, ax));
      idx.set(part, lo);
      const mid = (lo + hi) >> 1;
      node.l = build(lo, mid); node.r = build(mid, hi);
    }
    return node;
  };
  const root = build(0, n);
  return { tri, idx, root };
}

function slabHit(box, o, inv) {
  let t0 = 0, t1 = Infinity;
  for (let a = 0; a < 3; a++) {
    let ta = (box[a] - o[a]) * inv[a], tb = (box[3 + a] - o[a]) * inv[a];
    if (ta > tb) { const s = ta; ta = tb; tb = s; }
    if (ta > t0) t0 = ta;
    if (tb < t1) t1 = tb;
    if (t0 > t1) return false;
  }
  return true;
}

// Woop, Benthin, Wald 2013, "Watertight Ray/Triangle Intersection".
function watertight(tri, t, o, kx, ky, kz, Sx, Sy, Sz) {
  const b = 9 * t;
  const Ax = tri[b + kx] - o[kx], Ay = tri[b + ky] - o[ky], Az = tri[b + kz] - o[kz];
  const Bx = tri[b + 3 + kx] - o[kx], By = tri[b + 3 + ky] - o[ky], Bz = tri[b + 3 + kz] - o[kz];
  const Cx = tri[b + 6 + kx] - o[kx], Cy = tri[b + 6 + ky] - o[ky], Cz = tri[b + 6 + kz] - o[kz];
  const ax = Ax - Sx * Az, ay = Ay - Sy * Az;
  const bx = Bx - Sx * Bz, by = By - Sy * Bz;
  const cx = Cx - Sx * Cz, cy = Cy - Sy * Cz;
  const U = cx * by - cy * bx, V = ax * cy - ay * cx, Wv = bx * ay - by * ax;
  if ((U < 0 || V < 0 || Wv < 0) && (U > 0 || V > 0 || Wv > 0)) return false;
  const det = U + V + Wv;
  if (det === 0) return false;
  const T = U * Sz * Az + V * Sz * Bz + Wv * Sz * Cz;
  return det > 0 ? T > 0 : T < 0;
}

/** Rays from each interior point in deterministic pseudo-random
    directions; returns the number that hit nothing. */
export function countLeaks(mesh, interiorPoints, rays) {
  const { tri, idx, root } = buildTree(mesh);
  let s = 0x9e3779b9 >>> 0;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  let misses = 0;
  const stack = [];
  for (let r = 0; r < rays; r++) {
    const o = interiorPoints[r % interiorPoints.length];
    // Uniform direction on the sphere.
    const z = 2 * rnd() - 1, phi = 2 * Math.PI * rnd(), q = Math.sqrt(1 - z * z);
    const d = [q * Math.cos(phi), q * Math.sin(phi), z];
    const inv = [1 / d[0], 1 / d[1], 1 / d[2]];
    const ad = d.map(Math.abs);
    const kz = ad[0] >= ad[1] && ad[0] >= ad[2] ? 0 : ad[1] >= ad[2] ? 1 : 2;
    let kx = (kz + 1) % 3, ky = (kx + 1) % 3;
    if (d[kz] < 0) { const t = kx; kx = ky; ky = t; }
    const Sx = d[kx] / d[kz], Sy = d[ky] / d[kz], Sz = 1 / d[kz];
    let hit = false;
    stack.length = 0; stack.push(root);
    while (stack.length && !hit) {
      const nd = stack.pop();
      if (!slabHit(nd.box, o, inv)) continue;
      if (nd.l) { stack.push(nd.l, nd.r); continue; }
      for (let i = nd.lo; i < nd.hi && !hit; i++) if (watertight(tri, idx[i], o, kx, ky, kz, Sx, Sy, Sz)) hit = true;
    }
    if (!hit) misses++;
  }
  return misses;
}

/** The edgesPerFace red: each face meshed as a body of its own, so every
    edge is cut once per face, at that face's own tolerances, and no point
    is shared. */
export function splitFacesMesh(body, opts) {
  const parts = body.faces.map((f, fi) => {
    const used = [];
    const remap = new Map();
    const loops = f.loops.map((l) => ({
      loopType: l.loopType,
      trims: l.trims.map((t) => {
        if (t.singular) return t;
        if (!remap.has(t.edgeIndex)) { remap.set(t.edgeIndex, used.length); used.push(body.edges[t.edgeIndex]); }
        return { ...t, edgeIndex: remap.get(t.edgeIndex) };
      }),
    }));
    const one = { surfaces: [body.surfaces[f.surfaceIndex]], edges: used, faces: [{ ...f, surfaceIndex: 0, loops }] };
    const o = { ...opts };
    if (opts.faceChord) o.faceChord = [opts.faceChord[fi]];
    if (opts.faceAngle) o.faceAngle = [opts.faceAngle[fi]];
    return tessellateBrep(one, o);
  });
  let nP = 0, nV = 0, nT = 0;
  for (const m of parts) { nP += m.positions.length / 3; nV += m.vertexPosition.length; nT += m.triangles.length / 3; }
  const out = { positions: new Float64Array(nP * 3), vertexPosition: new Uint32Array(nV), normals: new Float64Array(nV * 3), uvs: new Float64Array(nV * 2), vertexFace: new Uint32Array(nV), triangles: new Uint32Array(nT * 3), triangleFace: new Uint32Array(nT) };
  let p = 0, v = 0, t = 0;
  parts.forEach((m, fi) => {
    out.positions.set(m.positions, p * 3);
    for (let i = 0; i < m.vertexPosition.length; i++) { out.vertexPosition[v + i] = p + m.vertexPosition[i]; out.vertexFace[v + i] = fi; }
    out.normals.set(m.normals, v * 3); out.uvs.set(m.uvs, v * 2);
    for (let i = 0; i < m.triangles.length; i++) out.triangles[t * 3 + i] = v + m.triangles[i];
    for (let i = 0; i < m.triangleFace.length; i++) out.triangleFace[t + i] = fi;
    p += m.positions.length / 3; v += m.vertexPosition.length; t += m.triangles.length / 3;
  });
  return out;
}
