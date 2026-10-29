// clipMeshByPlane: the kept part plus its cap must be a closed, consistently
// wound mesh, and the two sides of one plane must sum to the whole volume.
// Volume is the oracle: a cap with a gap, an overlap or a flipped triangle
// changes it.
import test from 'node:test';
import assert from 'node:assert';
import { clipMeshByPlane, indexedMeshClosure, indexedMeshVolume, indexedMeshArea } from '../kernel/clipmesh.mjs';
import * as barrel from '../kernel/index.mjs';

function box(w, h, d) {
  const x = w / 2, y = h / 2, z = d / 2;
  const positions = [-x, -y, -z, x, -y, -z, x, y, -z, -x, y, -z, -x, -y, z, x, -y, z, x, y, z, -x, y, z];
  const indices = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5];
  return { positions, indices };
}

// A torus about z, major radius R, minor r, outward winding.
function torus(R, r, nu, nv) {
  const positions = [], indices = [];
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const u = 2 * Math.PI * (i + 0.5) / nu, v = 2 * Math.PI * (j + 0.5) / nv;
    positions.push((R + r * Math.cos(v)) * Math.cos(u), (R + r * Math.cos(v)) * Math.sin(u), r * Math.sin(v));
  }
  const id = (i, j) => ((i + nu) % nu) * nv + ((j + nv) % nv);
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    indices.push(id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j), id(i + 1, j + 1), id(i, j + 1));
  }
  return { positions, indices };
}

// An L-shaped prism along z: its section is non-convex, and its centroid lies
// outside the L, so a fan from the centroid would cover ground outside it.
function lPrism(h) {
  const ring = [[0, 0], [40, 0], [40, 10], [10, 10], [10, 40], [0, 40]];
  const n = ring.length, positions = [], indices = [];
  for (const z of [0, h]) for (const [x, y] of ring) positions.push(x, y, z);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    indices.push(i, j, n + j, i, n + j, n + i);
  }
  // Bottom and top as a fixed triangulation of the L.
  const tri = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
  for (const [a, b, c] of tri) { indices.push(a, c, b); indices.push(n + a, n + b, n + c); }
  return { positions, indices, volume: (40 * 10 + 10 * 30) * h };
}

const closed = (m) => {
  const c = indexedMeshClosure(m.indices);
  return c.boundaryEdges === 0 && c.repeatedEdges === 0;
};

function bothSides(m, origin, normal) {
  const a = clipMeshByPlane(m.positions, m.indices, origin, normal, { keepLess: true });
  const b = clipMeshByPlane(m.positions, m.indices, origin, normal, { keepLess: false });
  return { a, b };
}

function maxPlaneDistanceOfCapVertices(r, origin, normal) {
  const l = Math.hypot(...normal);
  const used = new Set(r.indices.slice(r.indices.length - 3 * r.capTriangles));
  let worst = 0;
  for (const i of used) {
    const d = ((r.positions[i * 3] - origin[0]) * normal[0] + (r.positions[i * 3 + 1] - origin[1]) * normal[1] + (r.positions[i * 3 + 2] - origin[2]) * normal[2]) / l;
    worst = Math.max(worst, Math.abs(d));
  }
  return worst;
}

test('the fixtures are closed and outward', () => {
  const b = box(40, 30, 20);
  assert.ok(closed(b));
  assert.ok(Math.abs(indexedMeshVolume(b.positions, b.indices) - 24000) < 1e-9);
  assert.ok(Math.abs(indexedMeshArea(b.positions, b.indices) - 2 * (40 * 30 + 40 * 20 + 30 * 20)) < 1e-9);
  const t = torus(30, 8, 48, 24);
  assert.ok(closed(t) && indexedMeshVolume(t.positions, t.indices) > 0);
  const L = lPrism(12);
  assert.ok(closed(L));
  assert.ok(Math.abs(indexedMeshVolume(L.positions, L.indices) - L.volume) < 1e-9);
});

test('an axis cut of a box: both sides closed, exact volumes, cap on the plane', () => {
  const b = box(40, 30, 20);
  const { a, b: c } = bothSides(b, [5, 0, 0], [1, 0, 0]);
  assert.ok(closed(a) && closed(c));
  assert.ok(Math.abs(indexedMeshVolume(a.positions, a.indices) - 15000) < 1e-9);
  assert.ok(Math.abs(indexedMeshVolume(c.positions, c.indices) - 9000) < 1e-9);
  assert.strictEqual(a.capLoops, 1);
  assert.strictEqual(a.openChains, 0);
  assert.ok(a.positions instanceof Float64Array);
});

test('an oblique cut: both sides closed and the halves sum to the whole; cap vertices sit on the plane', () => {
  const b = box(40, 30, 20);
  const o = [1.3, -2.1, 0.7], n = [1, 2, 0.5];
  const { a, b: c } = bothSides(b, o, n);
  assert.ok(closed(a) && closed(c));
  const va = indexedMeshVolume(a.positions, a.indices), vc = indexedMeshVolume(c.positions, c.indices);
  assert.ok(va > 0 && vc > 0);
  assert.ok(Math.abs(va + vc - 24000) < 1e-8, `${va} + ${vc}`);
  assert.ok(maxPlaneDistanceOfCapVertices(a, o, n) < 1e-12);
});

test('a plane through mesh vertices makes no duplicate vertex and no sliver', () => {
  const b = box(2, 2, 2);
  // x + y = 0 passes through the corners (1,-1,+-1) and (-1,1,+-1).
  const { a, b: c } = bothSides(b, [0, 0, 0], [1, 1, 0]);
  assert.ok(closed(a) && closed(c));
  assert.ok(Math.abs(indexedMeshVolume(a.positions, a.indices) - 4) < 1e-12);
  assert.ok(Math.abs(indexedMeshVolume(c.positions, c.indices) - 4) < 1e-12);
  // The four corners on the plane are reused, not copied: no two output
  // vertices share a position.
  const seen = new Set();
  for (let i = 0; i < a.positions.length; i += 3) {
    const k = `${a.positions[i]},${a.positions[i + 1]},${a.positions[i + 2]}`;
    assert.ok(!seen.has(k), `vertex ${k} appears twice`);
    seen.add(k);
  }
  for (let t = 0; t < a.indices.length; t += 3) {
    const [i, j, k] = [a.indices[t], a.indices[t + 1], a.indices[t + 2]];
    assert.ok(i !== j && j !== k && i !== k, 'no degenerate triangle');
  }
});

test('a plane on a face of the box keeps the whole box on one side and nothing on the other', () => {
  const b = box(40, 30, 20);
  const { a, b: c } = bothSides(b, [20, 0, 0], [1, 0, 0]);
  assert.ok(closed(a));
  assert.ok(Math.abs(indexedMeshVolume(a.positions, a.indices) - 24000) < 1e-9);
  assert.strictEqual(a.capTriangles, 0);
  assert.strictEqual(c.indices.length, 0, 'the far side holds no in-plane sheet');
});

test('a torus cut across its hole: the section is an annulus, capped with its hole open', () => {
  const t = torus(30, 8, 48, 24);
  const whole = indexedMeshVolume(t.positions, t.indices);
  const { a, b } = bothSides(t, [0, 0, 0.3], [0, 0, 1]);
  assert.ok(closed(a) && closed(b));
  assert.strictEqual(a.capLoops, 2);
  const va = indexedMeshVolume(a.positions, a.indices), vb = indexedMeshVolume(b.positions, b.indices);
  assert.ok(Math.abs(va + vb - whole) < 1e-9 * whole);
  // The cap covers the annulus only: its area is near the analytic annulus
  // (the 48- and 24-gon chords take about 1%), well under the full outer disc.
  const capIdx = a.indices.slice(a.indices.length - 3 * a.capTriangles);
  const capArea = indexedMeshArea(a.positions, capIdx);
  const outerR = 30 + Math.sqrt(64 - 0.09), innerR = 30 - Math.sqrt(64 - 0.09);
  const annulus = Math.PI * (outerR * outerR - innerR * innerR);
  assert.ok(Math.abs(capArea - annulus) / annulus < 0.02, `cap ${capArea} vs annulus ${annulus}`);
  assert.ok(capArea < Math.PI * (outerR * outerR - 0.9 * innerR * innerR), "the hole is not filled");
});

test('a torus cut through its axis: two separate section discs, each capped on its own', () => {
  const t = torus(30, 8, 48, 24);
  const whole = indexedMeshVolume(t.positions, t.indices);
  const { a, b } = bothSides(t, [0.2, 0, 0], [1, 0, 0]);
  assert.ok(closed(a) && closed(b));
  assert.strictEqual(a.capLoops, 2);
  const capIdx = a.indices.slice(a.indices.length - 3 * a.capTriangles);
  const capArea = indexedMeshArea(a.positions, capIdx);
  assert.ok(capArea < 2 * Math.PI * 64 * 1.01, `two discs, no bridge across the gap: ${capArea}`);
  const va = indexedMeshVolume(a.positions, a.indices), vb = indexedMeshVolume(b.positions, b.indices);
  assert.ok(Math.abs(va + vb - whole) < 1e-9 * whole);
});

test('a non-convex section: the cap area equals the section area, no overlap', () => {
  const L = lPrism(12);
  const { a, b } = bothSides(L, [0, 0, 5], [0, 0, 1]);
  assert.ok(closed(a) && closed(b));
  const capIdx = a.indices.slice(a.indices.length - 3 * a.capTriangles);
  assert.ok(Math.abs(indexedMeshArea(a.positions, capIdx) - 700) < 1e-9);
  assert.ok(Math.abs(indexedMeshVolume(a.positions, a.indices) - 700 * 5) < 1e-9);
  assert.ok(Math.abs(indexedMeshVolume(b.positions, b.indices) - 700 * 7) < 1e-9);
});

test('an open input crossing the plane reports its open chain and is not capped across it', () => {
  const b = box(40, 30, 20);
  const open = { positions: b.positions, indices: b.indices.slice(6) }; // no back face
  const r = clipMeshByPlane(open.positions, open.indices, [0, 0, 0], [1, 0, 0]);
  assert.strictEqual(r.openChains, 1);
  assert.strictEqual(r.capTriangles, 0);
});

test('a zero normal is refused by name', () => {
  const b = box(1, 1, 1);
  assert.throws(() => clipMeshByPlane(b.positions, b.indices, [0, 0, 0], [0, 0, 0]), /nonzero/);
});

test('the barrel carries the clip and its measures', () => {
  for (const k of ['clipMeshByPlane', 'indexedMeshClosure', 'indexedMeshVolume', 'indexedMeshArea']) assert.strictEqual(typeof barrel[k], 'function', k);
});
