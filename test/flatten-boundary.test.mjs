// layoutBoundaryLoops: the ordered boundary of a flat layout, the outline a
// piece is cut along. Checked against analytic unrolled shapes, a layout with
// a hole, a pinch vertex and a mirrored layout; and the outline offset by
// offsetPolyline as a seam allowance.
import test from 'node:test';
import assert from 'node:assert';
import { makeLine, revolve } from '../kernel/primitives.mjs';
import { flattenNurbsSurface, layoutBoundaryLoops } from '../kernel/flatten.mjs';
import { offsetPolyline } from '../kernel/offsetcurve.mjs';

const DEG = Math.PI / 180;
const R = 40, H = 55, SWEEP = 200 * DEG;
const cylinderPatch = () => revolve(makeLine([R, 0, 0], [R, 0, H]), [0, 0, 0], [0, 0, 1], 0, SWEEP);

const shoelace = (poly) => {
  let a = 0;
  for (let i = 0; i < poly.length; i++) { const p = poly[i], q = poly[(i + 1) % poly.length]; a += p[0] * q[1] - q[0] * p[1]; }
  return a / 2;
};

// A flat ring in z = 0, its layout its own x, y.
function ring(r0, r1, n) {
  const positions = [], faces = [];
  for (let i = 0; i < n; i++) {
    const t = 2 * Math.PI * i / n;
    positions.push([r0 * Math.cos(t), r0 * Math.sin(t), 0], [r1 * Math.cos(t), r1 * Math.sin(t), 0]);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    faces.push([2 * i, 2 * j, 2 * j + 1], [2 * i, 2 * j + 1, 2 * i + 1]);
  }
  return { positions, faces, uv: positions.map(([x, y]) => [x, y]) };
}

test('a developable cylinder patch: one loop, the unrolled rectangle', () => {
  const r = flattenNurbsSurface(cylinderPatch(), { uRes: 10, vRes: 14 });
  const loops = layoutBoundaryLoops(r.faces, r.uv);
  assert.strictEqual(loops.length, 1);
  const L = loops[0];
  const want = R * SWEEP * H;
  // The layout is exact to the chords of the tessellation of the arc.
  assert.ok(Math.abs(Math.abs(L.area) - want) / want < 0.01, `${L.area} vs ${want}`);
  assert.ok(Math.abs(L.length - 2 * (R * SWEEP + H)) / (2 * (R * SWEEP + H)) < 0.01, `${L.length}`);
  assert.ok(Math.abs(shoelace(L.uv) - L.area) < 1e-9);
  // Every boundary vertex appears once.
  assert.strictEqual(new Set(L.vertices).size, L.vertices.length);
});

test('a ring: outer loop first and counter-clockwise, the hole clockwise', () => {
  const m = ring(30, 10, 32);
  const loops = layoutBoundaryLoops(m.faces, m.uv);
  assert.strictEqual(loops.length, 2);
  assert.ok(loops[0].area > 0 && loops[1].area < 0);
  assert.ok(loops[0].vertices.every((v) => v % 2 === 0), 'the outer loop is the r = 30 rim');
  assert.ok(loops[1].vertices.every((v) => v % 2 === 1), 'the hole is the r = 10 rim');
  const poly = (r) => 0.5 * 32 * r * r * Math.sin(2 * Math.PI / 32);
  assert.ok(Math.abs(loops[0].area - poly(30)) < 1e-9);
  assert.ok(Math.abs(loops[1].area + poly(10)) < 1e-9);
});

test('a pinch vertex: two triangles touching at one corner give two loops, not one figure eight', () => {
  const uv = [[0, 0], [1, 0], [1, 1], [-1, 0], [-1, -1]];
  const faces = [[0, 1, 2], [0, 3, 4]];
  const loops = layoutBoundaryLoops(faces, uv);
  assert.strictEqual(loops.length, 2);
  for (const L of loops) {
    assert.strictEqual(L.vertices.length, 3);
    assert.ok(Math.abs(Math.abs(L.area) - 0.5) < 1e-12);
  }
});

test('a pinch inside a larger piece: the loop through the pinch follows its own fan', () => {
  // Two quads sharing the vertex 2 only: a strip pinched at its middle.
  const uv = [[0, 0], [1, 0], [1, 1], [0, 1], [2, 1], [2, 2], [1, 2]];
  const faces = [[0, 1, 2], [0, 2, 3], [2, 4, 5], [2, 5, 6]];
  const loops = layoutBoundaryLoops(faces, uv);
  assert.strictEqual(loops.length, 2);
  for (const L of loops) {
    assert.strictEqual(L.vertices.length, 4);
    assert.ok(Math.abs(L.area - 1) < 1e-12);
  }
});

test('a mirrored layout reads with the opposite sign', () => {
  const m = ring(30, 10, 16);
  const loops = layoutBoundaryLoops(m.faces, m.uv.map(([u, v]) => [-u, v]));
  assert.ok(loops[0].area < 0 && loops[1].area > 0);
});

test('an edge carried twice in one direction is refused by name', () => {
  const uv = [[0, 0], [1, 0], [0, 1], [1, 1]];
  assert.throws(() => layoutBoundaryLoops([[0, 1, 2], [0, 1, 3]], uv), /same direction/);
});

test('a seam allowance is the outline offset outward by offsetPolyline', () => {
  const r = flattenNurbsSurface(cylinderPatch(), { uRes: 10, vRes: 14 });
  const L = layoutBoundaryLoops(r.faces, r.uv)[0];
  const pts = L.uv.map(([u, v]) => [u, v, 0]);
  const sa = 6;
  const a = offsetPolyline(pts, sa, [0, 0, 1], { closed: true, join: 'miter' });
  const b = offsetPolyline(pts, -sa, [0, 0, 1], { closed: true, join: 'miter' });
  const area = (o) => Math.abs(shoelace(o.points.map(([x, y]) => [x, y])));
  const out = Math.max(area(a), area(b)), inn = Math.min(area(a), area(b));
  const w = R * SWEEP, want = (w + 2 * sa) * (H + 2 * sa);
  assert.ok(Math.abs(out - want) / want < 0.01, `outward ${out} vs ${want}`);
  assert.ok(inn < Math.abs(L.area));
});
