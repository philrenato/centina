import test from 'node:test';
import assert from 'node:assert/strict';
import { selfCrossings } from '../kernel/selfcollision.mjs';

// f(s, t) over n x m cells, as an unwelded triangle list.
function sheet(f, n, m) {
  const out = [], q = (i, j) => out.push(...f(i / n, j / m));
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { q(i, j); q(i + 1, j); q(i + 1, j + 1); q(i, j); q(i + 1, j + 1); q(i, j + 1); }
  return new Float32Array(out);
}
const TAU = 2 * Math.PI, torus = (R, r) => (s, t) => [(R + r * Math.cos(TAU * t)) * Math.cos(TAU * s), (R + r * Math.cos(TAU * t)) * Math.sin(TAU * s), r * Math.sin(TAU * t)];

test('a looped ribbon crosses itself along one line as long as it is wide', () => {
  // x = t^3 - 3t, z = t^2 meets itself at t = -sqrt 3 and sqrt 3.
  const ribbon = (s, t) => { const u = -2.5 + 5 * s; return [5 * (u ** 3 - 3 * u), 20 * t, 5 * u * u]; };
  const r = selfCrossings(sheet(ribbon, 61, 7), null);
  assert.ok(Math.abs(r.length - 20) < 1e-3, String(r.length));
  for (const p of r.segments.flat()) assert.ok(Math.abs(p[0]) < 0.2 && Math.abs(p[2] - 15) < 0.2, p.join());
});

test('a closed form that only meets itself at its seams has no crossing', () => {
  const r = selfCrossings(sheet(torus(30, 8), 48, 24), null);
  assert.deepEqual(r, { segments: [], length: 0 });
});

test('a torus fatter than its ring crosses itself, and the mesh is found by index too', () => {
  const list = sheet(torus(8, 14), 47, 31), idx = Uint32Array.from({ length: list.length / 3 }, (_, i) => i);
  const a = selfCrossings(list, null), b = selfCrossings(list, idx);
  assert.ok(a.segments.length > 10);
  assert.equal(a.length, b.length);
});

test('a sheet folded flat onto itself touches and does not cross', () => {
  const r = selfCrossings(sheet((s, t) => [s < 0.5 ? 40 * s : 40 * (1 - s), 20 * t, 0], 20, 5), null);
  assert.equal(r.segments.length, 0);
});
