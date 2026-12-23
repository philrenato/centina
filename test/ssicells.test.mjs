// Every loop of an intersection is found, however many and however small, and in
// either order. The sheets are bicubic with separate dimples through a plane, so
// the number of loops is known from the control net alone.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { intersectSurfacesComplete } from '../kernel/ssi.mjs';
import { revolve, makeArc, makeCircle, extrude } from '../kernel/primitives.mjs';

const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
const plane = quad([-1, -1, 0], [101, -1, 0], [101, 101, 0], [-1, 101, 0]);
function dimples(n) {
  const kn = [0, 0, 0, 0]; for (let i = 1; i < n - 3; i++) kn.push(i); for (let i = 0; i < 4; i++) kn.push(n - 3);
  const hit = (i) => i >= 4 && i < n - 4 && i % 4 === 0;
  let count = 0;
  const ctrlNet = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => {
    const up = hit(i) && hit(j); if (up) count++;
    return [i * 100 / (n - 1), j * 100 / (n - 1), up ? 1 : -0.1, 1];
  }));
  return { srf: { degU: 3, degV: 3, knotsU: kn, knotsV: kn.slice(), ctrlNet }, count };
}

for (const n of [12, 24, 40, 64]) {
  const { srf, count } = dimples(n);
  for (const [order, a, b] of [['sheet first', srf, plane], ['plane first', plane, srf]]) {
    test(`${count} loops between a dimpled sheet and a plane, ${order}`, () => {
      const r = intersectSurfacesComplete(a, b);
      assert.equal(r.ok, true, r.reason);
      assert.equal(r.refusals.length, 0);
      assert.equal(r.components.length, count);
      assert.equal(r.components.every((c) => c.closed), true);
      assert.equal(r.loopSearchProven, true);
    });
  }
}

const sphere = (c, r) => revolve(makeArc(c, [0, 0, -1], [1, 0, 0], r, 0, Math.PI), c, [0, 0, 1], 0, 2 * Math.PI);
const pipe = (axis, r) => axis === 'z' ? extrude(makeCircle([0, 0, -20], [1, 0, 0], [0, 1, 0], r), [0, 0, 1], 40) : extrude(makeCircle([-20, 0, 0], [0, 1, 0], [0, 0, 1], r), [1, 0, 0], 40);

test('a sphere a hundredth through a plane leaves one small circle, in either order', () => {
  const s = sphere([1, 2, 0], 10), p = quad([-50, -50, 9.99], [50, -50, 9.99], [50, 50, 9.99], [-50, 50, 9.99]);
  for (const [a, b] of [[s, p], [p, s]]) {
    const r = intersectSurfacesComplete(a, b);
    assert.equal(r.components?.length, 1, r.reason);
    const radius = Math.hypot(r.components[0].samples[0].point[0] - 1, r.components[0].samples[0].point[1] - 2);
    assert.ok(Math.abs(radius - Math.sqrt(100 - 9.99 ** 2)) < 1e-6);
  }
});

test('pipes of nearly one radius cross in two separate loops; of one radius, in four arcs between two points', () => {
  const near = intersectSurfacesComplete(pipe('z', 10), pipe('x', 9.99));
  assert.equal(near.components.length, 2); assert.equal(near.refusals.length, 0);
  const same = intersectSurfacesComplete(pipe('z', 10), pipe('x', 10));
  assert.equal(same.refusals.length, 0);
  assert.equal(same.contacts.filter((c) => c.kind === 'crossing').length, 2);
  assert.equal(same.components.length, 4);
});

test('a sphere touching the inside of a pipe all the way round is a contact on that circle, never a crossing', () => {
  for (const [a, b] of [[sphere([0, 0, 0], 10), pipe('z', 10)], [pipe('z', 10), sphere([0, 0, 0], 10)]]) {
    const r = intersectSurfacesComplete(a, b);
    assert.equal(r.components?.length ?? 0, 0);
    assert.equal(r.loopSearchProven, true);
    assert.ok(r.contacts.length > 0 && r.contacts.every((c) => c.kind === 'curve'));
    for (const x of r.contacts) assert.ok(Math.abs(Math.hypot(x.point[0], x.point[1]) - 10) < 1e-6 && Math.abs(x.point[2]) < 0.2);
  }
});

test('a ball resting on a plane by its pole, and a block face running out into a fillet, are touches', () => {
  const ground = quad([-50, -50, -10], [50, -50, -10], [50, 50, -10], [-50, 50, -10]);
  const ball = intersectSurfacesComplete(sphere([1, 2, 0], 10), ground);
  assert.equal(ball.components?.length ?? 0, 0);
  assert.equal(ball.loopSearchProven, true);
  assert.equal(ball.contacts.length, 1);
  assert.ok(Math.hypot(ball.contacts[0].point[0] - 1, ball.contacts[0].point[1] - 2, ball.contacts[0].point[2] + 10) < 1e-9);
  const arc = makeArc([0, 0, 0], [1, 0, 0], [0, 0, 1], 4, 0, Math.PI / 2);
  const fillet = extrude(arc, [0, 1, 0], 30);
  const top = quad([-20, 5, 4], [20, 5, 4], [20, 25, 4], [-20, 25, 4]);
  const r = intersectSurfacesComplete(fillet, top);
  assert.equal(r.components?.length ?? 0, 0);
  assert.equal(r.loopSearchProven, true);
  assert.ok(r.contacts.length > 0 && r.contacts.every((c) => Math.abs(c.point[2] - 4) < 1e-6));
});

test('a curve running exactly along the edge of a piece is found, not taken for a touch', () => {
  // The pipe's own seam and quarter lines lie in each of these planes.
  const tube = pipe('z', 10);
  for (const [P, dir] of [[[[-40, 0, -40], [40, 0, -40], [40, 0, 40], [-40, 0, 40]], 'y'], [[[0, -40, -40], [0, 40, -40], [0, 40, 40], [0, -40, 40]], 'x']]) for (const flip of [false, true]) {
    const plane = quad(...P), r = flip ? intersectSurfacesComplete(plane, tube) : intersectSurfacesComplete(tube, plane);
    assert.ok(r.ok, `${dir}: ${r.reason}`);
    assert.equal(r.components.length, 2);
    assert.equal(r.loopSearchProven, true);
  }
});

test('a plane through both poles of a sphere cuts it in two arcs that end on the poles', () => {
  const ball = sphere([0, 0, 0], 12), plane = quad([0, -20, -20], [0, 20, -20], [0, 20, 20], [0, -20, 20]);
  for (const [a, b] of [[ball, plane], [plane, ball]]) {
    const r = intersectSurfacesComplete(a, b);
    assert.equal(r.components.length, 2);
    for (const c of r.components) for (const e of [c.samples[0], c.samples.at(-1)]) assert.ok(Math.hypot(e.point[0], e.point[1]) < 1e-6 && Math.abs(Math.abs(e.point[2]) - 12) < 1e-6, `${e.point}`);
  }
});

test('a pipe resting on a plane along its own seam is settled at once', () => {
  const r = intersectSurfacesComplete(pipe('z', 10), quad([10, -20, -30], [10, 20, -30], [10, 20, 30], [10, -20, 30]));
  assert.equal(r.components?.length ?? 0, 0);
  assert.equal(r.loopSearchProven, true);
  assert.ok(r.contacts.length > 0);
});
