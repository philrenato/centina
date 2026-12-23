// Gate G3 for kernel/brepmesh.mjs: rays from inside each closed body all hit
// its mesh. The rays per body default to the plan's 10^6;
// CENTINA_LEAK_RAYS lowers it for a quick run.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tessellateBrep } from '../kernel/brepmesh.mjs';
import { solveTolerance } from '../kernel/exactbounds.mjs';
import { closedFixtures } from './brepmesh-fixtures.mjs';
import { countLeaks, splitFacesMesh } from './brepmesh-gates.mjs';

const RAYS = Number(process.env.CENTINA_LEAK_RAYS) || 1000000;

// Per-face chords that differ between neighbors, as a view cut's do.
function mixedChords(body) {
  const c = solveTolerance(body).chord;
  return body.faces.map((_, i) => c * (i % 2 ? 1 : 3));
}

test(`G3: ${RAYS} rays from inside each closed body hit its mesh, with no misses`, () => {
  for (const fx of closedFixtures()) {
    const m = tessellateBrep(fx.body, { faceChord: mixedChords(fx.body) });
    assert.equal(countLeaks(m, fx.interior, RAYS), 0, `${fx.name} leaks`);
  }
});

test('G3 red edgesPerFace: faces cut at their own tolerances, edges unshared, leak', () => {
  // Two concave seams: the hole of the holed box, and the capsule, whose
  // circles are sampled by both sides' normals.
  let total = 0;
  for (const fx of closedFixtures().filter((f) => f.name === 'holed box' || f.name === 'capsule')) {
    const leaks = countLeaks(splitFacesMesh(fx.body, { faceChord: mixedChords(fx.body) }), fx.interior, Math.min(RAYS, 200000));
    assert.ok(leaks > 0, `${fx.name}: the red did not leak`);
    total += leaks;
  }
  assert.ok(total > 0);
});
