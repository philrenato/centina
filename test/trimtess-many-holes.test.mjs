// Bridging a face with many holes: the same bridges as an exhaustive search, at
// a cost that lets a perforated plate through.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { splitAnnulusTwoBridges, mergeLoopsKeyhole } from '../kernel/trimtess.mjs';
import { fragmentUVLoops } from '../kernel/booleansew.mjs';
import { pointInUVPolygon, segmentsIntersect } from '../kernel/trim.mjs';

const SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]];
const PLANE = { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1],
  ctrlNet: [[[0, 0, 0, 1], [0, 100, 0, 1]], [[100, 0, 0, 1], [100, 100, 0, 1]]] };
const circle = (x, y, r, m, phase = 0) => Array.from({ length: m }, (_, i) => {
  const a = phase - 2 * Math.PI * i / m;
  return [x + r * Math.cos(a), y + r * Math.sin(a)];
});
const plate = (count, m, fill = 0.25) => {
  const g = Math.ceil(Math.sqrt(count));
  return Array.from({ length: count }, (_, k) => circle((k % g + 0.5) / g, (Math.floor(k / g) + 0.5) / g, fill / g, m));
};
const area = (l) => l.reduce((s, p, i) => { const q = l[(i + 1) % l.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0) / 2;
const cpuMs = (f) => { const a = process.cpuUsage(); const r = f(); const b = process.cpuUsage(a); return [r, (b.user + b.system) / 1000]; };

// The definition itself: every vertex pair, every edge, then the two nearest.
function exhaustive(outer, hole, obstacles) {
  const polys = [outer, hole, ...obstacles], tol = 1e-9;
  const near = (p, a, b) => {
    const x = b[0] - a[0], y = b[1] - a[1], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y)));
    return Math.hypot(p[0] - a[0] - t * x, p[1] - a[1] - t * y);
  };
  const ok = [];
  outer.forEach((p, i) => hole.forEach((q, j) => {
    const mu = (p[0] + q[0]) / 2, mv = (p[1] + q[1]) / 2;
    if (pointInUVPolygon(outer, mu, mv) === 'outside' || polys.slice(1).some((h) => pointInUVPolygon(h, mu, mv) === 'inside')) return;
    for (const poly of polys) for (let k = 0; k < poly.length; k++) {
      const a = poly[k];
      if (segmentsIntersect(p, q, a, poly[(k + 1) % poly.length])) return;
      if (Math.hypot(a[0] - p[0], a[1] - p[1]) >= tol && Math.hypot(a[0] - q[0], a[1] - q[1]) >= tol && near(a, p, q) < tol) return;
    }
    ok.push({ i, j, p, q, d: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 });
  }));
  ok.sort((a, b) => a.d - b.d);
  const f = ok[0];
  const s = f && ok.find((c) => c.i !== f.i && c.j !== f.j && !segmentsIntersect(f.p, f.q, c.p, c.q)
    && near(c.p, f.p, f.q) >= tol && near(c.q, f.p, f.q) >= tol && near(f.p, c.p, c.q) >= tol && near(f.q, c.p, c.q) >= tol);
  return s ? [f, s].map(({ p, q }) => [p, q]) : null;
}

test('the two bridges are the ones an exhaustive search picks: spaced, touching, grazing the outline', () => {
  const cases = {
    spaced: plate(9, 12),
    touching: [circle(0.2, 0.3, 0.12, 12), circle(0.44, 0.3, 0.12, 12), circle(0.68, 0.3, 0.12, 12)],
    'nearly touching': [circle(0.2, 0.3, 0.12, 14, 0.2), circle(0.44 + 1e-7, 0.3, 0.12, 14, 0.5), circle(0.5, 0.7, 0.1, 9)],
    'near the outline': [circle(0.1 + 1e-6, 0.5, 0.1, 16), circle(0.5, 0.9 - 1e-6, 0.1, 16)],
  };
  for (const [name, holes] of Object.entries(cases)) {
    const want = exhaustive(SQUARE, holes[0], holes.slice(1));
    const got = splitAnnulusTwoBridges(SQUARE, holes[0], 1e-9, holes.slice(1));
    assert.ok(want && got, `${name}: both find bridges`);
    // Piece one runs outer i1..i2 then hole j2..j1, so its ends are bridge one's ends.
    assert.deepEqual([got[0][0], got[0].at(-1)], want[0], `${name}: first bridge`);
    assert.deepEqual([got[1][0], got[1].at(-1)].map((p) => p), [want[1][0], want[1][1]], `${name}: second bridge`);
  }
});

test('a plate of 400 holes splits into simple faces that tile it, with no hole covered', () => {
  const holes = plate(400, 24);
  const r = fragmentUVLoops(PLANE, { outer: SQUARE, holes });
  assert.ok(r.ok, r.reason);
  const loops = r.loops ?? r.uvLoops;
  assert.equal(loops.length, 401);
  const want = 1 - holes.reduce((s, h) => s + Math.abs(area(h)), 0);
  assert.ok(Math.abs(loops.reduce((s, l) => s + area(l), 0) - want) < 1e-9, 'the pieces cover the plate less its holes');
  for (let k = 0; k < holes.length; k += 23) {
    const g = 20, u = (k % g + 0.5) / g, v = (Math.floor(k / g) + 0.5) / g;
    assert.ok(loops.every((l) => pointInUVPolygon(l, u, v) === 'outside'), `hole ${k} stays open`);
  }
  const merged = mergeLoopsKeyhole(SQUARE, holes);
  assert.ok(Math.abs(area(merged) - want) < 1e-9, 'the keyhole loop encloses the same area');
});

test('16 holes of 90 points are bridged in a fraction of a second of processor time', () => {
  // About 20 ms; trying every pair against every edge is about 30 s.
  const [r, ms] = cpuMs(() => fragmentUVLoops(PLANE, { outer: SQUARE, holes: plate(16, 90) }));
  assert.ok(r.ok, r.reason);
  assert.ok(ms < 3000, `${ms.toFixed(0)} ms`);
});
