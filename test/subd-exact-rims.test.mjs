// ToNURBS beside a rim and beside a full crease: the limit surface there is
// still bicubic, the missing row of its net being the inner row mirrored, so
// nothing is left open and nothing is approximated.
//
// Ground truth: limitPositionAt at every dyadic parameter of a patch's own
// face, read from real refinements of the cage. It is tested first, against
// refinement alone, because every later number leans on it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { subdivideCatmullClark, buildTopology, edgeKey, computeVertexPoint } from '../kernel/subd.mjs';
import { surfacePoint } from '../kernel/surface.mjs';
import * as limit from '../kernel/subdlimit.mjs';
const { subdToPatches, estimateSubdToPatches, isRegularFace, regularFaceStencil, semiSharpHybridLimitPosition, limitPositionAt } = limit;

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
function sheet(n, held = false) {
  const vertices = [], faces = [], creases = {};
  const id = (i, j) => i * (n + 1) + j;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) vertices.push([i, j, 0.4 * Math.sin(i) * Math.cos(j)]);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
  if (held) for (const i of [0, n]) for (const j of [0, n]) {
    creases[edgeKey(id(i, j), id(i ? n - 1 : 1, j))] = 1000;
    creases[edgeKey(id(i, j), id(i, j ? n - 1 : 1))] = 1000;
  }
  return { vertices, faces, creases, id };
}
function torus(n, m, w = 0, span = n) {
  const vertices = [], faces = [], creases = {};
  const id = (i, j) => ((i + n) % n) * m + (j + m) % m;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const a = 2 * Math.PI * i / n, b = 2 * Math.PI * j / m, r = 10 + 3 * Math.cos(b) + 0.4 * Math.sin(3 * a + j);
    vertices.push([r * Math.cos(a), r * Math.sin(a), 3 * Math.sin(b)]);
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
  if (w) for (let i = 0; i < span; i++) creases[edgeKey(id(i, 0), id(i + 1, 0))] = w;
  return { vertices, faces, creases, id };
}
// A block whose twelve edges are full creases, 2 x 2 faces a side.
function creasedBlock() {
  const vertices = [], faces = [], creases = {}, at = new Map();
  const v = (p) => { const k = p.join(); if (!at.has(k)) { at.set(k, vertices.length); vertices.push([p[0] * 3, p[1] * 2, p[2]]); } return at.get(k); };
  for (let ax = 0; ax < 3; ax++) for (const s of [0, 2]) for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    const q = (a, b) => { const p = [0, 0, 0]; p[ax] = s; p[(ax + 1) % 3] = a; p[(ax + 2) % 3] = b; return v(p); };
    const f = [q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)];
    faces.push(s ? f : f.reverse());
  }
  for (let ax = 0; ax < 3; ax++) for (const s of [0, 2]) for (const t of [0, 2]) for (let i = 0; i < 2; i++) {
    const p = [0, 0, 0], q = [0, 0, 0];
    p[(ax + 1) % 3] = q[(ax + 1) % 3] = s; p[(ax + 2) % 3] = q[(ax + 2) % 3] = t; p[ax] = i; q[ax] = i + 1;
    creases[edgeKey(v(p), v(q))] = 1000;
  }
  return { vertices, faces, creases };
}

// The largest distance of each kind of patch from the limit surface, over the
// 5 x 5 dyadic grid of its own face.
const CHILD = [(s, t) => [s / 2, t / 2], (s, t) => [1 - t / 2, s / 2], (s, t) => [1 - s / 2, 1 - t / 2], (s, t) => [t / 2, 1 - s / 2]];
const CORNERS = [[0, 0], [1, 0], [1, 1], [0, 1]];
function deviation(cage, r, deep = 2) {
  const chain = [{ cage, ctx: buildTopology(cage), at: [] }];
  const level = (k) => {
    while (chain.length <= k) { const c = subdivideCatmullClark(chain[chain.length - 1].cage); chain.push({ cage: c, ctx: buildTopology(c), at: [] }); }
    return chain[k];
  };
  const worst = { regular: 0, cap: 0 };
  for (const p of r.patches) {
    let parts = [{ f: p.faceIndex, uv: CORNERS }];
    for (let k = 0; k < deep; k++) parts = parts.flatMap((it) => CHILD.map((ch, c) => ({ f: 4 * it.f + c, uv: CORNERS.map(([s, t]) => {
      const [u, v] = ch(s, t), q = it.uv;
      return [0, 1].map((x) => q[0][x] * (1 - u) * (1 - v) + q[1][x] * u * (1 - v) + q[2][x] * u * v + q[3][x] * (1 - u) * v);
    }) })));
    const L = level(p.level + deep);
    const loop = level(p.level).cage.faces[p.faceIndex];
    const rot = p.kind === 'cap' ? loop.indexOf(r.caps.find((c) => c.faceIndex === p.faceIndex).vertexLoop[0]) : 0;
    for (const it of parts) for (let c = 0; c < 4; c++) {
      const v = L.cage.faces[it.f][c];
      const want = L.at[v] || (L.at[v] = limitPositionAt(L.cage, v, L.ctx));
      const [a, b] = it.uv[c];
      const [u, w] = [[a, b], [b, 1 - a], [1 - a, 1 - b], [1 - b, a]][rot];
      worst[p.kind] = Math.max(worst[p.kind], dist(surfacePoint(p.srf, u, w), want));
    }
  }
  return worst;
}

test('limitPositionAt is where refinement goes, for every kind of vertex', () => {
  const cages = {
    'rim, rounded and held corners': sheet(3), 'held corners': sheet(3, true),
    'full crease with open ends': torus(6, 4, 1000, 3), 'semi-sharp 1.5 with open ends': torus(6, 4, 1.5, 3), 'block': creasedBlock(),
  };
  for (const [name, start] of Object.entries(cages)) {
    const ctx = buildTopology(start);
    const want = start.vertices.map((_, v) => limitPositionAt(start, v, ctx));
    let cur = start;
    const miss = [];
    for (let k = 0; k < 5; k++) { cur = subdivideCatmullClark(cur); miss.push(want.map((p, v) => dist(p, cur.vertices[v]))); }
    // A refined vertex closes on its limit at least about 2x per level, 4x
    // where the rule is smooth; one aimed at the wrong point would stall.
    for (let v = 0; v < want.length; v++) {
      assert.ok(miss[4][v] < 1e-12 || miss[4][v] < 0.5 * miss[3][v], `${name}, vertex ${v}: ${miss.map((m) => m[v].toExponential(1))}`);
    }
    assert.ok(Math.max(...miss[4]) < 2e-2, `${name}: ${Math.max(...miss[4])}`);
    // The limit belongs to the surface, not to the level it is read at.
    const X = buildTopology(cur);
    for (let v = 0; v < want.length; v++) assert.ok(dist(limitPositionAt(cur, v, X), want[v]) < 1e-12, `${name}, vertex ${v} read five levels down`);
  }
});

test('limitPositionAt agrees with refining a semi-sharp crease away', () => {
  for (const w of [0.4, 1, 2.5, 3]) {
    const cage = torus(6, 4, w);
    for (let i = 0; i < 6; i++) assert.ok(dist(limitPositionAt(cage, cage.id(i, 0)), semiSharpHybridLimitPosition(cage, cage.id(i, 0))) < 1e-13);
  }
});

const COMPLETE = {
  'sheet with held corners': () => sheet(8, true),
  'ring of weight 50': () => torus(16, 8, 50),
  'ring of weight 1000': () => torus(16, 8, 1000),
  'two full creases crossing': () => { const t = torus(16, 8, 1000); for (let j = 0; j < 8; j++) t.creases[edgeKey(t.id(0, j), t.id(0, j + 1))] = 1000; return t; },
  'block with all edges creased': creasedBlock,
};
for (const [name, make] of Object.entries(COMPLETE)) {
  test(`one exact patch per face, nothing open: ${name}`, () => {
    const cage = make();
    const r = subdToPatches(cage, { maxIsolation: 3, cap: true, localShare: 0 });
    assert.equal(r.uncoveredFraction, 0);
    assert.equal(r.caps.length, 0);
    assert.equal(r.patches.length, cage.faces.length);
    assert.equal(r.levelsUsed, 0);
    const d = deviation(cage, r);
    assert.ok(d.regular < 1e-12, `off the limit by ${d.regular}`);
  });
}

test('an open sheet closes: only the four rounded corners are approximate', () => {
  const cage = sheet(8);
  const r = subdToPatches(cage, { maxIsolation: 3, cap: true, localShare: 0 });
  assert.equal(r.uncoveredFraction, 0);
  assert.equal(r.caps.length, 4);
  assert.equal(new Set(r.patches.filter((p) => p.level === 0)).size, 60, 'every face but the four corner ones converts whole');
  const d = deviation(cage, r, 3);
  assert.ok(d.regular < 1e-12, `exact patches off by ${d.regular}`);
  assert.ok(d.cap > 1e-8 && d.cap < 2e-4, `corner caps off by ${d.cap}`);
  // The rim is exact right through the rounded corner: two of a cap's edges
  // are the rim curve itself.
  const fine = subdivideCatmullClark(r.refinedCage), X = buildTopology(fine), mid = limit.edgePointIndexMap(r.refinedCage);
  const coarse = buildTopology(r.refinedCage);
  let seen = 0;
  for (const c of r.caps) for (let k = 0; k < 4; k++) {
    const p = c.vertexLoop[k], q = c.vertexLoop[(k + 1) % 4];
    if (coarse.edgeMap.get(edgeKey(p, q)).faces.length !== 1) continue;
    const at = [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]][k];
    assert.ok(dist(surfacePoint(c.srf, ...at), limitPositionAt(fine, mid.get(edgeKey(p, q)), X)) < 1e-14);
    seen++;
  }
  assert.equal(seen, 8);
});

test('creases that end, meet and stop: covered, with the caps counted as caps', () => {
  const t = torus(16, 8, 1000); for (let j = 0; j < 4; j++) t.creases[edgeKey(t.id(0, j), t.id(0, j + 1))] = 1000;
  const hole = sheet(8); hole.faces = hole.faces.filter((_, i) => ![27, 28, 35, 36].includes(i));
  for (const [name, cage, size] of [['open ends', torus(16, 8, 1000, 6), 26], ['T junction', t, 26], ['square hole', hole, 11], ['weight 5', torus(16, 8, 5), 26]]) {
    const r = subdToPatches(cage, { maxIsolation: 3, cap: true, localShare: 0 });
    assert.equal(r.uncoveredFraction, 0, name);
    assert.ok(r.caps.length > 0, name);
    const d = deviation(cage, r);
    assert.ok(d.regular < 1e-12, `${name}: exact patches off by ${d.regular}`);
    assert.ok(d.cap < 5e-4 * size, `${name}: caps off by ${d.cap}`);
    const est = estimateSubdToPatches(cage, { maxIsolation: 3, cap: true });
    assert.equal(est.patches, r.patches.length, `${name}: estimate`);
  }
});

test('patches on the two sides of a full crease carry the same edge', () => {
  const cage = torus(16, 8, 1000), ctx = buildTopology(cage);
  const r = subdToPatches(cage, { maxIsolation: 3, cap: true });
  const by = new Map(r.patches.map((p) => [p.faceIndex, p.srf]));
  let worst = 0, edges = 0;
  for (const e of ctx.edgeMap.values()) {
    const rows = e.faces.map((fi) => limit.patchBoundaryRow(by.get(fi), cage.faces[fi], e.v0, e.v1));
    for (let k = 0; k < 4; k++) worst = Math.max(worst, dist(rows[0][k], rows[1][k]));
    edges++;
  }
  assert.equal(edges, 256);
  assert.ok(worst < 1e-14 * 26, `rows differ by ${worst}`);
});

test('the stencil mirrors through the rim, and keeps every real point', () => {
  const cage = sheet(4), g = regularFaceStencil(cage, 1); // face (0,1): its d-a side is the rim i = 0
  for (let j = 0; j < 4; j++) for (let k = 0; k < 3; k++) assert.equal(g[0][j][k], 2 * g[1][j][k] - g[2][j][k]);
  assert.deepEqual(g[1][1], cage.vertices[cage.id(0, 1)]);
});

test('a corner that is not held, or a weight that decays, is still not one patch', () => {
  assert.equal(isRegularFace(sheet(4), 0), false, 'rounded corner');
  assert.equal(isRegularFace(torus(16, 8, 3), 0), false, 'weight 3');
  const c = sheet(4, true); for (const k of Object.keys(c.creases)) c.creases[k] = 103;
  assert.equal(isRegularFace(c, 0), false, 'a marked corner three levels from being released');
  assert.ok(computeVertexPoint(c, buildTopology(c), 0));
});

// Merging: the same surface in fewer faces. Geometry is checked both ways, a
// merged face against the limit and the limit against the faces, because a
// block that dropped a source would still lie on the surface.
import { superbBoxCage, superbCylinderCage } from '../kernel/subdprimitives.mjs';
import { surfacePointAndPartials } from '../kernel/surface.mjs';
const spanPoints = (srf, n) => {
  const params = (K) => { const u = [...new Set(K)]; return u.flatMap((a, i) => (i + 1 < u.length ? Array.from({ length: n }, (_, t) => a + (t / n) * (u[i + 1] - a)) : [a])); };
  return params(srf.knotsU).flatMap((u) => params(srf.knotsV).map((v) => [u, v]));
};
function pointHash(points, h) {
  const m = new Map();
  for (const p of points) { const k = p.slice(0, 3).map((x) => Math.floor(x / h)).join(); if (!m.has(k)) m.set(k, []); m.get(k).push(p); }
  return (p) => {
    let best = null, d = Infinity; const c = p.map((x) => Math.floor(x / h));
    for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) for (const q of m.get(`${c[0] + i},${c[1] + j},${c[2] + k}`) || []) { const e = dist(p, q); if (e < d) { d = e; best = q; } }
    return { d, q: best };
  };
}
const creasedBox = (w) => {
  const b = superbBoxCage([0, 0, 0], [10, 10, 10], 4), far = Math.max(...b.vertices.map((v) => Math.abs(v[0])));
  for (const e of buildTopology(b).edgeMap.values()) {
    const A = b.vertices[e.v0], B = b.vertices[e.v1];
    if ([0, 1, 2].filter((k) => Math.abs(A[k] - B[k]) < 1e-9 && Math.abs(Math.abs(A[k]) - far) < 1e-9).length === 2) b.creases[edgeKey(e.v0, e.v1)] = w;
  }
  return b;
};
const MERGES = [
  ['torus, regular everywhere', torus(16, 8), 8],
  ['torus, one ring at 3', torus(16, 8, 3), 4],
  ['torus, one ring full', torus(16, 8, 1000), 8],
  ['torus, crease with open ends', torus(16, 8, 3, 6), 22],
  ['open sheet', sheet(8), 27],
  ['box', superbBoxCage([0, 0, 0], [10, 10, 10], 1), 48],
  ['box, every edge at 3', creasedBox(3), 114],
  ['box, every edge full', creasedBox(1000), 6],
  ['cylinder, n-gon ends', superbCylinderCage([0, 0, 0], 10, 20, 8, 2), 131],
];
for (const [name, cage, most] of MERGES) {
  test(`merged: the same surface in fewer faces: ${name}`, () => {
    const apart = subdToPatches(cage, { maxIsolation: 3, cap: true });
    const r = subdToPatches(cage, { maxIsolation: 3, cap: true, merge: true });
    assert.ok(r.patches.length <= most, `${apart.patches.length} -> ${r.patches.length}, expected ${most} at most`);
    assert.equal(r.caps.length, apart.caps.length, 'caps are left alone');
    const sources = r.patches.reduce((n, p) => n + (p.sources || 1), 0);
    assert.equal(sources, apart.patches.length, 'every patch went somewhere, once');
    const size = 20;
    // Every source corner and center, with its normal, is on the merged faces.
    // A merged face's parameters are in cage faces, and the smallest source
    // is an eighth of one, so its center stands on the sixteenths.
    const sixteenths = (K) => Array.from({ length: Math.round(16 * K[K.length - 1]) + 1 }, (_, i) => i / 16);
    const grid = (p) => (p.sources ? sixteenths(p.srf.knotsU).flatMap((u) => sixteenths(p.srf.knotsV).map((v) => [u, v])) : spanPoints(p.srf, 2));
    const on = pointHash(r.patches.flatMap((p) => grid(p).map(([u, v]) => { const q = surfacePointAndPartials(p.srf, u, v); return [...q.point, q.su, q.sv]; })), size / 16);
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let seen = 0;
    for (const p of apart.patches) {
      const { point, su, sv } = surfacePointAndPartials(p.srf, 0.5, 0.5);
      const hit = on(point);
      assert.ok(hit.q && hit.d < 1e-10 * size, `a source center is ${hit.d} from the merged faces`);
      const a = cross(su, sv), b = cross(hit.q[3], hit.q[4]);
      assert.ok(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0, 'and faces the same way');
      seen++;
    }
    assert.equal(seen, apart.patches.length);
    // And nothing the merged faces add is off it.
    const stands = pointHash(apart.patches.flatMap((p) => spanPoints(p.srf, 16).map(([u, v]) => surfacePoint(p.srf, u, v))), size / 16);
    for (const p of r.patches) for (const [u, v] of spanPoints(p.srf, 2)) assert.ok(stands(surfacePoint(p.srf, u, v)).d < 1e-10 * size, `${u}, ${v} of a merged face`);
    const est = estimateSubdToPatches(cage, { maxIsolation: 3, cap: true, merge: true });
    assert.deepEqual([est.patches, est.caps], [r.patches.length, r.caps.length]);
  });
}

test('a merged face is an ordinary cubic: clamped, simple inner knots, never closed on itself', () => {
  for (const [, cage] of MERGES) for (const { srf } of subdToPatches(cage, { maxIsolation: 3, cap: true, merge: true }).patches) {
    for (const [K, n] of [[srf.knotsU, srf.ctrlNet.length], [srf.knotsV, srf.ctrlNet[0].length]]) {
      assert.equal(K.length, n + 4);
      assert.ok(K[0] === 0 && K[3] === 0 && K[n] === K[n + 3] && n - 3 <= 12);
      for (let i = 4; i <= n; i++) assert.ok(K[i] > K[i - 1]);
    }
    const N = srf.ctrlNet, last = N.length - 1, end = N[0].length - 1;
    assert.ok(N[0].some((p, j) => dist(p, N[last][j]) > 1e-9) && N.some((row) => dist(row[0], row[end]) > 1e-9));
  }
});

test('a full crease stays an edge: no face runs across it', () => {
  const cage = torus(16, 8, 1000);
  const r = subdToPatches(cage, { maxIsolation: 3, cap: true, merge: true });
  // Each ring point's two sides must both be borders: the crease line is a
  // whole border of every face that touches it.
  const ring = Array.from({ length: 16 }, (_, i) => limitPositionAt(cage, cage.id(i, 0)));
  for (const { srf } of r.patches) for (const [u, v] of spanPoints(srf, 4)) {
    const K = srf.knotsU, L = srf.knotsV;
    const inner = u > 0 && u < K[K.length - 1] && v > 0 && v < L[L.length - 1];
    if (inner) assert.ok(ring.every((q) => dist(q, surfacePoint(srf, u, v)) > 1e-6));
  }
});

test('merging is opt-in and leaves the cage alone', () => {
  const cage = torus(16, 8, 3), before = JSON.stringify(cage);
  assert.equal(subdToPatches(cage, { maxIsolation: 3, cap: true }).patches.length, 800);
  subdToPatches(cage, { maxIsolation: 3, cap: true, merge: true });
  assert.equal(JSON.stringify(cage), before);
});

// Readers that sew pair whole borders, so a closed skin whose faces met side
// to side must not come back with a corner part way along a neighbor's side.
test('merged: a skin that was closed side to side still is', () => {
  const n = 16, m = 8, vertices = [], faces = [], id = (i, j) => ((i + n) % n) * m + ((j + m) % m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = 2 * Math.PI * i / n, b = 2 * Math.PI * j / m, r = 10 + 4 * Math.cos(b); vertices.push([r * Math.cos(a), r * Math.sin(a), 4 * Math.sin(b)]); faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]); }
  const { patches } = subdToPatches({ vertices, faces, creases: {} }, { cap: true, merge: true });
  const T = [0, 0.25, 0.5, 0.75, 1];
  const borders = patches.flatMap(({ srf }) => {
    const [a, b, c, d] = [srf.knotsU[0], srf.knotsU.at(-1), srf.knotsV[0], srf.knotsV.at(-1)];
    const u = (t) => a + (b - a) * t, v = (t) => c + (d - c) * t;
    return [T.map((t) => surfacePoint(srf, u(t), c)), T.map((t) => surfacePoint(srf, u(t), d)), T.map((t) => surfacePoint(srf, a, v(t))), T.map((t) => surfacePoint(srf, b, v(t)))];
  });
  const same = (p, q) => p.every((x, k) => Math.hypot(x[0] - q[k][0], x[1] - q[k][1], x[2] - q[k][2]) < 1e-9);
  const alone = borders.filter((b, i) => borders.filter((c, j) => j !== i && (same(b, c) || same(b, c.slice().reverse()))).length !== 1);
  assert.equal(alone.length, 0, `${alone.length} of ${borders.length} borders have no partner`);
  assert.ok(patches.length <= 8, `${patches.length} faces`);
});
