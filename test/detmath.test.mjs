import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  detCos, detSin, detCosDeg, detAtan, detAtan2, detAngleBetween, detDegrees, detLength3,
  engineDependentCalls, DET_PI,
} from '../kernel/detmath.mjs';

test('detmath: cos, sin and atan agree with Math to a few ULP over their ranges', () => {
  let w = 0;
  for (let i = 0; i <= 4000; i++) {
    const x = -DET_PI + 2 * DET_PI * i / 4000;
    w = Math.max(w, Math.abs(detCos(x) - Math.cos(x)), Math.abs(detSin(x) - Math.sin(x)));
  }
  assert.ok(w < 1e-15, `trig error ${w}`);
  let a = 0;
  for (let i = -3000; i <= 3000; i++) { const x = Math.sinh(i / 200); a = Math.max(a, Math.abs(detAtan(x) - Math.atan(x))); }
  assert.ok(a < 1e-15, `atan error ${a}`);
  for (const [y, x] of [[1, 1], [1, -1], [-1, -1], [-1, 1], [0, -1], [2, 0], [-2, 0]]) {
    assert.ok(Math.abs(detAtan2(y, x) - Math.atan2(y, x)) < 1e-15, `atan2(${y}, ${x})`);
  }
  assert.ok(Math.abs(detCosDeg(60) - 0.5) < 1e-15);
  assert.throws(() => detCos(4), /outside/);
});

test('detmath: the angle between vectors is accurate near 0 and near 180 degrees', () => {
  for (const t of [1e-9, 1e-4, 0.3, 1, 2, DET_PI - 1e-6]) {
    const got = detAngleBetween([2, 0, 0], [Math.cos(t), Math.sin(t), 0]);
    assert.ok(Math.abs(got - t) < 1e-14 * Math.max(1, t), `angle ${t}: ${got}`);
  }
  assert.equal(detAngleBetween([0, 0, 0], [1, 0, 0]), 0);
  assert.ok(Math.abs(detDegrees(DET_PI) - 180) < 1e-12);
  assert.equal(detLength3(3, 4, 12), 13);
});

test('detmath: the engine-dependent scan finds calls and skips comments', () => {
  const src = 'a = Math.hypot(x, y);\n// Math.cos(t)\n/* Math.pow */ b = 2 ** 3;\nc = Math.sqrt(2);\n/*\n Math.sin\n*/ d = Math.atan2(1, 2);';
  assert.deepEqual(engineDependentCalls(src).map((h) => h.line), [1, 3, 7]);
});

test('detmath: G4 — no engine-dependent call in the tessellator or anything it evaluates with', () => {
  // A transcendental in an output or a decision is what made trimtess's
  // normals differ between V8 and JavaScriptCore.
  for (const f of ['cdt2d.mjs', 'exchange.mjs', 'detmath.mjs', 'basis.mjs']) {
    const hits = engineDependentCalls(readFileSync(new URL(`../kernel/${f}`, import.meta.url), 'utf8'));
    assert.deepEqual(hits, [], `${f}: ${hits.map((h) => `${h.line}: ${h.text}`).join('\n')}`);
  }
});
