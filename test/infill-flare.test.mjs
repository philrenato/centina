// Flare, thickness Grading and cell-size Grading on an Infill, and the pipe
// network that carries them: each node's own radius at its joint, the strut's
// radius at its middle, nothing passing through itself, and nothing at all
// when they are at zero.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildInfill, infillCellWarp, infillStrutFactors, infillFactorAt, infillPipeRadius, infillBodyCheck, infillJointFlare, INFILL_FLARE_MAX, infillThinJoints, infillHoldCells, INFILL_CELLS } from '../kernel/infill.mjs';
import { cageCrossingFacePairs, smoothedRingFactors, subdPipeNetwork } from '../kernel/subdnetwork.mjs';
import { buildTopology } from '../kernel/subd.mjs';
import { vertexLimitPosition } from '../kernel/subdlimit.mjs';
import { uvSphere } from './fixtures/infill_bodies.mjs';
import { box, lshape, limitOf, pipeInfill } from './fixtures/infill_pipe.mjs';

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const radiusOf = (res) => Number((res.report.strutLength * 0.12).toPrecision(3));
function ringRadius(cage, first, k, ctx) {
  const p = [];
  for (let i = 0; i < 6; i++) p.push(ctx ? vertexLimitPosition(cage, first + 6 * k + i, ctx) : cage.vertices[first + 6 * k + i]);
  const c = [0, 1, 2].map((d) => p.reduce((s, q) => s + q[d], 0) / 6);
  return p.reduce((s, q) => s + dist(q, c), 0) / 6;
}
function openEdges(cage) {
  const n = new Map();
  for (const f of cage.faces) f.forEach((a, k) => { const b = f[(k + 1) % f.length], key = a < b ? `${a}_${b}` : `${b}_${a}`; n.set(key, (n.get(key) || 0) + 1); });
  return [...n.values()].filter((v) => v !== 2).length;
}

test('at zero nothing is different: no thickness, the same graph, the same cage', () => {
  for (const cell of ['kelvin', 'octet']) {
    const a = buildInfill(uvSphere(), { cell }), b = buildInfill(uvSphere(), { cell, flare: 0, grade: 'z', gradeAmount: 0, gradeCell: 0, gradeReach: 10 });
    assert.equal(b.thickness, undefined);
    assert.deepEqual(b.graph, a.graph);
    assert.deepEqual(pipeInfill(b), pipeInfill(a));
  }
});

test('BCC: eight struts at every inside node, each half a cell diagonal', () => {
  assert.equal(INFILL_CELLS.bcc.valence, 8);
  assert.ok(Math.abs(INFILL_CELLS.bcc.strutLength - Math.sqrt(3) / 2) < 1e-12);
});

test('the cell map and its inverse undo each other, on every axis, growing and shrinking', () => {
  const bbox = { min: [-20, 5, 0], max: [60, 45, 30] };
  for (const grade of ['x', 'y', 'z']) for (const gradeCell of [-75, 60, 200]) for (const gradeReach of [0, 12]) {
    const W = infillCellWarp(bbox, { grade, gradeCell, gradeReach, origin: [3, -2, 1] });
    for (const p of [[-20, 5, 0], [60, 45, 30], [10, 20, 29], [55, 6, 11]]) assert.ok(dist(W.to(W.from(p)), p) < 1e-6, `${grade} ${gradeCell}`);
    const a = { x: 0, y: 1, z: 2 }[grade], hi = bbox.max.slice(), lo = bbox.min.slice();
    // Growth along the axis: none at the low end, 1 + Cells at the high one.
    const step = (p, s) => { const q = p.slice(); q[a] += s; return Math.abs(W.from(q)[a] - W.from(p)[a]); };
    assert.ok(Math.abs(1e-3 / step(hi, -1e-3) - (1 + gradeCell / 100)) < 2e-3);
    assert.ok(Math.abs(1e-3 / step(lo, 1e-3) - 1) < 2e-3);
  }
  assert.equal(infillCellWarp(bbox, { grade: 'skin', gradeCell: 100 }), null);
});

test('Cells grows the struts toward the high end and leaves the low end at Size', () => {
  const res = buildInfill(box(), { cell: 'cubic', size: 12, skin: false, grade: 'z', gradeCell: 100 });
  const along = res.graph.struts.filter((s) => !s.id.includes('@')).map((s) => [res.graph.nodes[s.a].p, res.graph.nodes[s.b].p]).filter(([a, b]) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.2 * dist(a, b));
  const mean = (lo, hi) => { const v = along.filter(([a, b]) => Math.min(a[2], b[2]) > lo && Math.max(a[2], b[2]) < hi).map(([a, b]) => Math.abs(a[2] - b[2])); return v.reduce((s, x) => s + x, 0) / v.length; };
  assert.ok(mean(1, 30) < 14.5 && mean(1, 30) > 11.9, `low ${mean(1, 30)}`);
  assert.ok(mean(55, 99) > 19, `high ${mean(55, 99)}`);
});

test('a strut is its radius at the middle and 1 + Flare at a joint; a joint is held to its depth', () => {
  assert.equal(infillFactorAt({ a: 1, b: 1, fa: 0.5, fb: 0.5 }, 0), 1.5);
  assert.equal(infillFactorAt({ a: 1, b: 1, fa: 0.5, fb: 0.5 }, 0.5), 1);
  assert.equal(infillFactorAt({ a: 1, b: 3, fa: 0, fb: 1 }, 1), 6);
  assert.equal(infillJointFlare(2, 100, 50), 0.5);
  assert.ok(Math.abs(infillJointFlare(2, 2.4, 50) - 0.2) < 1e-12);
  assert.equal(infillJointFlare(2, 1, 50), 0);
  const thick = { flare: 100, nodes: [{ grade: 1, depth: 1.5, joint: true }, { grade: 1, depth: null, joint: false }] };
  const f = infillStrutFactors(thick, [[0, 1]], 1);
  assert.equal(f.struts[0].fa, 0.5);
  assert.equal(f.struts[0].fb, 0, 'a free end does not flare');
  const skin = { flare: 100, nodes: [{ grade: 2, depth: null, joint: true }, { grade: 0.5, depth: null, joint: true }, { grade: 3, depth: 1.2, joint: true }] };
  assert.deepEqual(infillStrutFactors(skin, [], 1).nodeScale, [1, 1, 1.2], 'never past the plain strut or the depth');
  const tubes = [{ rail: 0, ends: [2, 1] }];
  const inner = { flare: 100, nodes: [{ grade: 1, depth: 9, joint: true }, { grade: 1, depth: 9, joint: true }, { grade: 1, depth: null, joint: true }] };
  assert.equal(infillThinJoints(inner, [[0, 1]], 1, tubes), 1);
});

test('the radius ceiling reads each node\'s own radius', () => {
  const graph = { nodes: [[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0]].map((p, i) => ({ id: String(i), p, kind: 'core' })), struts: [[0, 1], [0, 2], [1, 3]].map(([a, b], i) => ({ id: `s${i}`, a, b, kind: 'core' })) };
  const plain = infillPipeRadius(graph).ceiling;
  assert.ok(Math.abs(infillPipeRadius(graph, { nodeScale: [2, 2, 2, 2] }).ceiling - plain / 2) < 1e-12);
  assert.ok(Math.abs(infillPipeRadius(graph, { nodeScale: [3, 1, 1, 1] }).ceiling - plain / 2) < 1e-12);
});

test('smoothed rings: the cubic limit at every ring between the ends is the factor asked', () => {
  for (const ks of [[2, 1, 2], [2, 1.5, 1, 1.5, 2], [1, 1.2, 1.4, 2.8]]) {
    const c = smoothedRingFactors(ks);
    for (let i = 1; i < ks.length - 1; i++) assert.ok(Math.abs((c[i - 1] + 4 * c[i] + c[i + 1]) / 6 - ks[i]) < 1e-12);
  }
});

for (const [name, body, cell, opts] of [
  ['sphere', uvSphere, 'kelvin', { flare: 25 }], ['sphere', uvSphere, 'kelvin', { flare: 40 }],
  ['cube', box, 'diamond', { flare: 40 }], ['L', lshape, 'bcc', { flare: 25 }],
  ['sphere', uvSphere, 'gyroid', { grade: 'skin', gradeAmount: -50, flare: 40 }],
  ['sphere', uvSphere, 'kelvin', { grade: 'z', gradeCell: 100, flare: 40 }],
]) {
  test(`${cell} in the ${name} ${JSON.stringify(opts)}: closed, no crossing, joints and middles as asked`, () => {
    const res = buildInfill(body(), { cell, ...opts }), net = pipeInfill(res), R = radiusOf(res);
    assert.ok(net.ok, net.reason);
    const bare = pipeInfill({ ...res, thickness: { ...res.thickness, flare: 0 } });
    const want = infillStrutFactors(res.thickness, res.curves.map((c) => [c.a, c.b]), R).struts;
    let joints = 0;
    net.cages.forEach((c, i) => {
      assert.equal(openEdges(c), 0);
      assert.equal(cageCrossingFacePairs(c).length, 0);
      // Flare never costs a strut its own radius.
      if (opts.flare) assert.ok(c.radii.thinned <= bare.cages[i].radii.thinned);
      const ctx = buildTopology(c);
      for (const t of c.ends.tubes) {
        const s = want[t.rail];
        assert.ok(t.ends[0] <= R * s.a * (1 + s.fa) * (1 + 1e-9) && t.ends[1] <= R * s.b * (1 + s.fb) * (1 + 1e-9));
        // Straight struts inside the body, where the limit ring is a plain circle of six.
        if (res.graph.struts[t.rail].kind !== 'core' || t.radius < R * 0.9999) continue;
        assert.ok(Math.abs(ringRadius(c, t.first, 1, ctx) / (R * (s.a + s.b) / 2 * 5 / 6) - 1) < 0.03, 'middle');
        if (t.ends[0] >= R * s.a * (1 + s.fa) * 0.9999) { joints++; assert.ok(Math.abs(t.ends[0] / (R * s.a * (1 + s.fa)) - 1) < 1e-3); }
      }
    });
    assert.ok(joints > 0, 'some joints take all the thickness asked');
  });
}

test('a flared joint inside the body never reaches past the surface', () => {
  const res = buildInfill(uvSphere(), { flare: 40 }), R = radiusOf(res);
  const f = infillStrutFactors(res.thickness, res.curves.map((c) => [c.a, c.b]), R);
  res.graph.nodes.forEach((n, i) => { if (n.kind === 'core' && f.nodeScale[i] > 1) assert.ok(R * f.nodeScale[i] <= res.thickness.nodes[i].depth * (1 + 1e-9)); });
  assert.ok(infillBodyCheck(uvSphere()).ok);
});

const OUT = { sphere: (p) => Math.hypot(...p) - 50, cube: (p) => Math.max(...p.map((x) => Math.max(-x, x - 100))) };
for (const [name, body] of [['sphere', uvSphere], ['cube', box]]) {
  test(`Flare and Grading reach no further out of the ${name} than plain struts, and inner joints swell alike`, () => {
    const reach = (opts) => {
      const res = buildInfill(body(), { cell: 'kelvin', ...opts }), net = pipeInfill(res);
      assert.ok(net.ok, net.reason);
      let out = -Infinity; const joints = new Map();
      for (const c of net.cages) {
        for (const p of limitOf(c).vertices) out = Math.max(out, OUT[name](p));
        if (c.ends) for (const t of c.ends.tubes) [res.curves[t.rail].a, res.curves[t.rail].b].forEach((v, e) => { if (res.graph.nodes[v].kind === 'core') joints.set(v, Math.max(joints.get(v) ?? 0, t.ends[e])); });
      }
      return { out: out / radiusOf(res), joints: [...joints.values()].map((r) => r / radiusOf(res)).sort((a, b) => a - b) };
    };
    const plain = reach({}).out;
    for (const flare of [25, 40]) {
      const f = reach({ flare });
      assert.ok(f.out <= plain + 0.01, `flare ${flare}: ${f.out} against ${plain}`);
      assert.ok(f.joints[Math.floor(f.joints.length / 10)] > 0.8 * f.joints[Math.floor(f.joints.length / 2)], `flare ${flare}: ${f.joints[0]}..${f.joints.at(-1)}`);
    }
    assert.ok(reach({ grade: 'skin', gradeAmount: 100 }).out <= plain + 0.01);
  });
}

test('Cells steps back to the first value that builds, and is left alone when 0 fails too', () => {
  const built = (ok) => (v) => (ok(v) ? { v } : null);
  assert.equal(infillHoldCells(100, built(() => true)).value, 100);
  assert.equal(infillHoldCells(-50, built((v) => v > -38)).value, -35);
  assert.equal(infillHoldCells(60, built((v) => v === 0)).value, 0);
  assert.equal(infillHoldCells(60, built(() => false)), null);
});

test('Flare stops at INFILL_FLARE_MAX, and no inner strut necks below the plain one there', () => {
  assert.equal(INFILL_FLARE_MAX, 40);
  const top = buildInfill(uvSphere(), { flare: 40 });
  assert.deepEqual(buildInfill(uvSphere(), { flare: 100 }).thickness, top.thickness);
  const least = (res) => { const net = pipeInfill(res), R = radiusOf(res); return net.cages[0].ends.tubes.filter((t) => { const s = res.graph.struts[t.rail]; return res.graph.nodes[s.a].kind === 'core' && res.graph.nodes[s.b].kind === 'core'; }).map((t) => t.radius / R); };
  const plain = least(buildInfill(uvSphere(), { flare: 1e-4 })), flared = least(top);
  assert.ok(flared.filter((x) => x < 0.99).length <= plain.filter((x) => x < 0.99).length);
  assert.ok(Math.min(...flared) >= Math.min(...plain));
});

test('a stroke without a floor is thinned as before', () => {
  const rail = (a, b) => ({ degree: 1, knots: [0, 0, 1, 1], ctrlPts: [[...a, 1], [...b, 1]] });
  const net = subdPipeNetwork([rail([0, 0, 0], [9, 0, 0]), rail([0, 0, 0], [0, 9, 0]), rail([0, 0, 0], [0, 0, 9])], { radius: 3, junction: 'hull', fitRadius: true, radiusScaleByRail: [(t) => 2 - t, null, null] });
  assert.ok(net.ok, net.reason);
  assert.equal(net.cages[0].ends, undefined);
});
