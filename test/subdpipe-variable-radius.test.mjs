import test from 'node:test';
import assert from 'node:assert/strict';
import { subdPipeCage } from '../kernel/subdpipe.mjs';
import { subdPipeNetwork } from '../kernel/subdnetwork.mjs';
import { subdivideCatmullClark } from '../kernel/subd.mjs';
import { makeLine } from '../kernel/primitives.mjs';

// A SuperB tube that follows a drawn thickness: each station's ring scaled by
// the radius there over the base (subdPipeCage radiusPoints / radiusScale), and
// a network whose strokes each carry their own (radiusScaleByRail).

const R = 5;
const offAxisX = (v) => Math.hypot(v[1], v[2]); // distance from a rail along X
function edgeCounts(cage) {
  const m = new Map();
  for (const f of cage.faces) for (let i = 0; i < f.length; i++) {
    const a = f[i], b = f[(i + 1) % f.length], k = a < b ? `${a},${b}` : `${b},${a}`;
    m.set(k, (m.get(k) || 0) + 1);
  }
  return m;
}
const naked = (cage) => [...edgeCounts(cage).values()].filter((c) => c === 1).length;
const nonManifold = (cage) => [...edgeCounts(cage).values()].filter((c) => c > 2).length;
function wellFormed(cage, label) {
  assert.ok(cage.vertices.every((v) => v.every(Number.isFinite)), `${label}: finite`);
  assert.equal(nonManifold(cage), 0, `${label}: manifold`);
  const refined = subdivideCatmullClark(cage);
  assert.ok(refined.vertices.every((v) => v.every(Number.isFinite)), `${label}: subdivides`);
  assert.equal(nonManifold(refined), 0, `${label}: manifold after subdivision`);
}

test('subdPipeCage: each ring takes the radius at its station', () => {
  const rail = makeLine([0, 0, 0], [100, 0, 0]);
  const cage = subdPipeCage(rail, { radius: R, facets: 8, segments: 4, radiusPoints: [{ t: 0, radius: 2 }, { t: 1, radius: 6 }] });
  for (let s = 0; s <= 4; s++) {
    const ring = cage.vertices.slice(s * 8, s * 8 + 8);
    const t = ring[0][0] / 100;
    for (const v of ring) assert.ok(Math.abs(offAxisX(v) - (2 + 4 * t)) < 1e-9, `station ${s}: radius ${offAxisX(v)} vs ${2 + 4 * t}`);
  }
  assert.deepEqual(cage.ringScale.map((k) => +k.toFixed(9)), [0.4, 0.6, 0.8, 1, 1.2]);
});

test('subdPipeCage: a round cap stands as tall as its own end ring is wide', () => {
  const rail = makeLine([0, 0, 0], [100, 0, 0]);
  const cage = subdPipeCage(rail, { radius: R, facets: 8, segments: 4, capStart: 'round', capEnd: 'round', radiusPoints: [{ t: 0, radius: 2 }, { t: 1, radius: 6 }] });
  const xs = cage.vertices.map((v) => v[0]);
  assert.ok(Math.abs(Math.min(...xs) + 2) < 1e-9, 'start apex 2 back');
  assert.ok(Math.abs(Math.max(...xs) - 106) < 1e-9, 'end apex 6 on');
});

test('subdPipeCage: one breakpoint, or none, is the constant tube to the bit', () => {
  const rail = makeLine([0, 0, 0], [100, 0, 0]);
  const plain = subdPipeCage(rail, { radius: R, facets: 8, segments: 4, capEnd: 'round' });
  assert.deepEqual(subdPipeCage(rail, { radius: R, facets: 8, segments: 4, capEnd: 'round', radiusPoints: [{ t: 0.3, radius: 9 }] }), plain);
  assert.deepEqual(subdPipeCage(rail, { radius: R, facets: 8, segments: 4, capEnd: 'round', radiusPoints: null }), plain);
  assert.equal('ringScale' in plain, false);
});

test('subdPipeCage: a station with no positive radius is refused', () => {
  const rail = makeLine([0, 0, 0], [100, 0, 0]);
  assert.throws(() => subdPipeCage(rail, { radius: R, radiusScale: () => 0 }), /no positive radius/);
});

function yJunction(len = 60) {
  const A = (2 * Math.PI) / 3;
  return [0, 1, 2].map((k) => makeLine([0, 0, 0], [len * Math.cos(k * A), len * Math.sin(k * A), 0]));
}

test('subdPipeNetwork: without radiusScaleByRail (or with every entry null) the network is unchanged', () => {
  const plain = subdPipeNetwork(yJunction(), { radius: R, facets: 8, segments: 3 });
  const nulls = subdPipeNetwork(yJunction(), { radius: R, facets: 8, segments: 3, radiusScaleByRail: [null, null, null] });
  assert.deepEqual(nulls, plain);
});

test('subdPipeNetwork: a stroke drawn thicker at its free end is that thick there, and the hub stays welded', () => {
  const net = subdPipeNetwork(yJunction(), { radius: R, facets: 8, segments: 4, radiusScaleByRail: [(t) => 1 + t, null, null] });
  assert.equal(net.ok, true, net.reason);
  const cage = net.cages[0];
  wellFormed(cage, 'Y, one arm swelling');
  assert.equal(naked(cage), 3 * 8, 'three open rims and nothing else naked');
  // Arm 0 runs along +X; its free rim sits at x = 60 at twice the radius.
  const rim = cage.vertices.filter((v) => Math.abs(v[0] - 60) < 1e-6);
  assert.equal(rim.length, 8);
  for (const v of rim) assert.ok(Math.abs(offAxisX(v) - 2 * R) < 1e-6, `free rim at ${offAxisX(v)}, want ${2 * R}`);
});

test('subdPipeNetwork: arms fat where they meet are pulled back as a network of that radius would be', () => {
  const fat = subdPipeNetwork(yJunction(), { radius: R, facets: 8, segments: 4, radiusScaleByRail: [(t) => 2 - t, (t) => 2 - t, (t) => 2 - t] });
  const wide = subdPipeNetwork(yJunction(), { radius: 2 * R, facets: 8, segments: 4 });
  assert.equal(fat.ok, true, fat.reason);
  assert.ok(Math.abs(fat.cages[0].junctions[0].inset - wide.cages[0].junctions[0].inset) < 1e-9, `${fat.cages[0].junctions[0].inset} vs ${wide.cages[0].junctions[0].inset}`);
  wellFormed(fat.cages[0], 'Y, fat at the joint');
  assert.equal(naked(fat.cages[0]), 3 * 8);
});

test('subdPipeNetwork: a T host keeps its own thickness on both pieces it is split into', () => {
  const rails = [makeLine([-60, 0, 0], [60, 0, 0]), makeLine([5, 0.8, 0], [5, 60, 0])];
  const net = subdPipeNetwork(rails, { radius: R, facets: 8, segments: 4, radiusScaleByRail: [(t) => 0.6 + 0.8 * t, null] });
  assert.equal(net.ok, true, net.reason);
  assert.equal(net.splitCount, 1);
  const cage = net.cages[0];
  wellFormed(cage, 'T, host tapering');
  const at = (x) => cage.vertices.filter((v) => Math.abs(v[0] - x) < 1e-6);
  for (const v of at(-60)) assert.ok(Math.abs(offAxisX(v) - 0.6 * R) < 1e-6, `left end ${offAxisX(v)}`);
  for (const v of at(60)) assert.ok(Math.abs(offAxisX(v) - 1.4 * R) < 1e-6, `right end ${offAxisX(v)}`);
  assert.equal(at(-60).length, 8);
  assert.equal(at(60).length, 8);
});

test('subdPipeNetwork: unwelded tubes each follow their own stroke', () => {
  const net = subdPipeNetwork(yJunction(), { radius: R, facets: 8, segments: 4, weld: false, radiusScaleByRail: [(t) => 1 + t, null, (t) => 0.5] });
  assert.equal(net.ok, true);
  const end0 = net.cages[0].vertices.slice(-8);
  for (const v of end0) assert.ok(Math.abs(offAxisX(v) - 2 * R) < 1e-6);
  const ringRadius = (ring) => {
    const c = ring.reduce((a, v) => [a[0] + v[0] / ring.length, a[1] + v[1] / ring.length, a[2] + v[2] / ring.length], [0, 0, 0]);
    return ring.map((v) => Math.hypot(v[0] - c[0], v[1] - c[1], v[2] - c[2]));
  };
  for (const d of ringRadius(net.cages[1].vertices.slice(-8))) assert.ok(Math.abs(d - R) < 1e-6, 'a stroke with no thickness keeps the shared radius');
  for (const d of ringRadius(net.cages[2].vertices.slice(0, 8))) assert.ok(Math.abs(d - 0.5 * R) < 1e-6);
});
