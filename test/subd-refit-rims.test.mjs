// The limit refit at rims, creases and corners: every target is met, and the
// error it reports is the largest miss there is, measured here from deep
// refinement rather than from the mask the refit itself uses.
import test from 'node:test';
import assert from 'node:assert/strict';
import { subdivideCatmullClark, edgeKey } from '../kernel/subd.mjs';
import { refitCageToLimitTargets } from '../kernel/subdsimplify.mjs';

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
// A cylinder wall, R 50, open at both ends, its points on the cylinder.
function tube(n, m, crease = 0) {
  const vertices = [], faces = [], creases = {}, id = (i, j) => ((i + n) % n) * (m + 1) + j;
  for (let i = 0; i < n; i++) for (let j = 0; j <= m; j++) { const a = 2 * Math.PI * i / n; vertices.push([50 * Math.cos(a), 50 * Math.sin(a), 80 * j / m]); }
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) faces.push([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
  if (crease) for (let i = 0; i < n; i++) creases[edgeKey(id(i, m / 2), id(i + 1, m / 2))] = crease;
  return { vertices, faces, creases, id };
}
const refined = (cage, k) => { let c = cage; for (let i = 0; i < k; i++) c = subdivideCatmullClark(c); return c; };
// A vertex keeps its index under refinement, and closes on its limit 2x a
// level or faster: two levels extrapolated are good to about 1e-4 of the step.
const settled = (cage, k = 6) => refined(cage, k).vertices.slice(0, cage.vertices.length);

for (const [n, m, most] of [[8, 4, 0.05], [12, 4, 0.02], [16, 6, 0.01]]) {
  test(`an open tube of ${n} sides keeps its rims on the cylinder`, () => {
    const cage = tube(n, m);
    const fit = refitCageToLimitTargets(cage, cage.vertices, { passes: 40 });
    assert.equal(fit.movedCount, cage.vertices.length, 'rim points are refitted like the rest');
    const c = refined({ vertices: fit.vertices, faces: cage.faces, creases: {} }, 4);
    const rim = c.vertices.filter((p) => p[2] < 1e-3 || p[2] > 80 - 1e-3);
    assert.ok(rim.length >= 2 * 16 * n);
    const off = Math.max(...rim.map((p) => Math.abs(Math.hypot(p[0], p[1]) - 50)));
    assert.ok(off < most, `rim is ${off.toFixed(3)} mm off R50`);
    assert.ok(fit.maxError < 1e-5, `reported ${fit.maxError}`);
  });
}

test('the reported error is the largest miss, rims included', () => {
  // One pass is not enough anywhere; the report has to be the true worst.
  const cage = tube(8, 4);
  for (const passes of [0, 1, 3]) {
    const fit = refitCageToLimitTargets(cage, cage.vertices, { passes });
    const at = settled({ vertices: fit.vertices, faces: cage.faces, creases: {} });
    const worst = Math.max(...at.map((p, v) => dist(p, cage.vertices[v])));
    assert.ok(Math.abs(fit.maxError - worst) < 5e-3 + 0.01 * worst, `${passes} passes: reported ${fit.maxError}, measured ${worst}`);
  }
});

test('creases of every kind are refitted: decaying, full, and where they end', () => {
  for (const w of [0.5, 1, 3, 1000]) {
    const cage = tube(12, 4, w);
    delete cage.creases[edgeKey(cage.id(0, 2), cage.id(1, 2))]; // an open run
    const fit = refitCageToLimitTargets(cage, cage.vertices, { passes: 40 });
    const at = settled({ vertices: fit.vertices, faces: cage.faces, creases: cage.creases });
    const worst = Math.max(...at.map((p, v) => dist(p, cage.vertices[v])));
    assert.equal(fit.movedCount, cage.vertices.length);
    assert.ok(fit.maxError < 1e-4, `weight ${w}: reported ${fit.maxError}`);
    assert.ok(worst < 0.02, `weight ${w}: measured ${worst}`);
  }
});

test('nothing measured is null, and a target that cannot be met is named', () => {
  const cage = tube(8, 2);
  assert.equal(refitCageToLimitTargets(cage, []).maxError, null);
  const loose = { ...cage, vertices: [...cage.vertices, [0, 0, 0]] };
  const targets = []; targets[cage.vertices.length] = [1, 1, 1]; targets[0] = [NaN, 0, 0];
  const fit = refitCageToLimitTargets(loose, targets);
  assert.equal(fit.maxError, null);
  assert.deepEqual(fit.skipped, [0, cage.vertices.length]);
  assert.deepEqual(fit.vertices, loose.vertices);
});

test('a point with no target stays where it is', () => {
  const cage = tube(8, 4), targets = cage.vertices.slice();
  delete targets[3];
  const fit = refitCageToLimitTargets(cage, targets);
  assert.deepEqual(fit.vertices[3], cage.vertices[3]);
  assert.equal(fit.movedCount, cage.vertices.length - 1);
});
