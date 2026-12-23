// Gate G5 for kernel/brepmesh.mjs: budget mode never exceeds its budget, and
// the tolerance it reports is monotone in the budget.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tessellateBrep, tessellateBrepToBudget, estimateBrepTriangles, brepMeshTopology } from '../kernel/brepmesh.mjs';
import { closedFixtures, boxBody, sphereBody } from './brepmesh-fixtures.mjs';

test('G5: budget mode never exceeds its budget, and stays watertight', () => {
  for (const fx of closedFixtures()) {
    const full = tessellateBrep(fx.body).report.triangles;
    for (const B of [full * 4, full, Math.floor(full / 2), Math.floor(full / 7), 120]) {
      if (B < 1) continue;
      let m;
      try { m = tessellateBrepToBudget(fx.body, B); } catch (e) { assert.match(e.message, /coarsest cut has \d+ triangles, over the budget/); continue; }
      assert.ok(m.report.triangles <= B, `${fx.name}: ${m.report.triangles} > ${B}`);
      assert.equal(m.report.budget, B);
      assert.equal(brepMeshTopology(m).nakedEdges, 0, `${fx.name}: open at budget ${B}`);
      if (B >= full) assert.equal(m.report.toleranceScale, 1, `${fx.name}: a fitting request is not coarsened`);
    }
  }
});

test('G5: the reported tolerance scale is monotone in the budget', () => {
  for (const fx of closedFixtures().filter((f) => f.name !== 'box')) {
    let prev = Infinity;
    for (const B of [150, 300, 600, 1200, 2400, 4800, 9600, 19200]) {
      let s;
      try { s = tessellateBrepToBudget(fx.body, B).report.toleranceScale; } catch { continue; }
      assert.ok(s <= prev, `${fx.name}: budget ${B} gave scale ${s} after ${prev}`);
      prev = s;
    }
  }
});

test('G5 red: the checks are not vacuous: a cut that ignores the budget is over it', () => {
  const body = sphereBody();
  const B = 500;
  assert.ok(tessellateBrep(body).report.triangles > B, 'ignoring the budget overshoots');
  assert.ok(tessellateBrepToBudget(body, B).report.triangles <= B);
});

test('G5: an impossible budget is refused by name, and the estimate is in advance and close', () => {
  assert.throws(() => tessellateBrepToBudget(boxBody(), 6), /coarsest cut has 12 triangles, over the budget of 6/);
  assert.throws(() => tessellateBrepToBudget(boxBody(), 0), /positive integer/);
  const body = sphereBody();
  const est = estimateBrepTriangles(body);
  const real = tessellateBrep(body).report.triangles;
  assert.ok(est > real / 2 && est < real * 2, `estimate ${est} vs ${real}`);
});
