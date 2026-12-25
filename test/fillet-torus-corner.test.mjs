import test from 'node:test';
import assert from 'node:assert/strict';
import { torusCornerPlan, torusCornerSurface, torusCornerArc, torusCornerRadius } from '../kernel/torus-corner.mjs';
import { surfacePoint } from '../kernel/surface.mjs';

const sub = (a, b) => a.map((x, k) => x - b[k]);
const near = (a, b, what, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} for ${b}`);
const domain = (s) => ({ u: [s.knotsU[s.degU], s.knotsU[s.knotsU.length - 1 - s.degU]], v: [s.knotsV[s.degV], s.knotsV[s.knotsV.length - 1 - s.degV]] });
const samples = (s, n = 8) => {
  const { u, v } = domain(s), out = [];
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) out.push(surfacePoint(s, u[0] + (u[1] - u[0]) * i / n, v[0] + (v[1] - v[0]) * j / n));
  return out;
};

// An L section's inside corner at the origin, floor z = 0, material where x < 0 or y < 0, height up +z.
// Rim edges leave along +x and +y (convex, radius r), the upright along +z (concave, radius R).
for (const [R, r] of [[3, 3], [6, 2], [2, 5]]) {
  test(`inside corner, upright R${R}, rims r${r}: a torus of radius R + r meeting floor, upright blend and both rim blends`, () => {
    const plan = torusCornerPlan({ vertex: [0, 0, 0], a: [1, 0, 0], b: [0, 1, 0], d: [0, 0, 1], R, r, mixed: true });
    assert.ok(plan);
    const srf = torusCornerSurface(plan);
    let floor = Infinity, wall = Infinity;
    for (const p of samples(srf)) {
      const radial = Math.hypot(p[0] - R, p[1] - R);
      near(Math.hypot(radial - (R + r), p[2] - r), r, 'on the torus');
      floor = Math.min(floor, p[2]); wall = Math.min(wall, radial - R);
    }
    near(floor, 0, 'reaches the floor');
    near(wall, 0, 'reaches the upright blend');
    // Its two ends are the rim blends' own sections: circles of radius r about (R, -r, r) and (-r, R, r).
    const { u, v } = domain(srf);
    const ends = [[R, -r, r], [-r, R, r]];
    const onEnd = (p, c, flat) => Math.abs(p[flat] - c[flat]) < 1e-9 && Math.abs(Math.hypot(...p.map((x, k) => x - c[k])) - r) < 1e-9;
    let seen = [0, 0];
    for (const x of u) for (const y of [v[0], (v[0] + v[1]) / 2, v[1]]) { const p = surfacePoint(srf, x, y); ends.forEach((c, i) => { if (onEnd(p, c, 0) || onEnd(p, c, 1)) seen[i]++; }); }
    for (const y of v) for (const x of [u[0], (u[0] + u[1]) / 2, u[1]]) { const p = surfacePoint(srf, x, y); ends.forEach((c, i) => { if (onEnd(p, c, i === 0 ? 0 : 1)) seen[i]++; }); }
    assert.ok(seen[0] >= 3 && seen[1] >= 3, `both rim sections are borders (${seen})`);
    for (const t of [0, 0.5, 1]) { const q = torusCornerArc(plan, t); near(q[2], 0, 'the floor arc lies on the floor'); near(Math.hypot(q[0] - R, q[1] - R), R + r, 'the floor arc'); }
    near(torusCornerArc(plan, 0)[0], R, 'the arc starts where the x rim ends');
    near(torusCornerArc(plan, 1)[1], R, 'and ends where the y rim starts');
  });
}

// Unequal rims: the ball grows from r to rb as it turns about the upright blend's axis.
for (const [R, r, rb] of [[3, 3, 5], [6, 5, 2], [2, 1, 4]]) {
  test(`inside corner, upright R${R}, rims r${r} and r${rb}: the growing ball's canal, tangent to floor, upright blend and both rim blends`, () => {
    const plan = torusCornerPlan({ vertex: [0, 0, 0], a: [1, 0, 0], b: [0, 1, 0], d: [0, 0, 1], R, r, rb, mixed: true });
    const srf = torusCornerSurface(plan), { u, v } = domain(srf);
    const normal = (x, y) => {
      const h = 1e-6, p = (i, j) => surfacePoint(srf, Math.max(u[0], Math.min(u[1], i)), Math.max(v[0], Math.min(v[1], j)));
      const s = sub(p(x + h, y), p(x - h, y)), t = sub(p(x, y + h), p(x, y - h));
      const n = [s[1] * t[2] - s[2] * t[1], s[2] * t[0] - s[0] * t[2], s[0] * t[1] - s[1] * t[0]], l = Math.hypot(...n);
      return n.map((c) => c / l);
    };
    const parallel = (n, m, what) => near(Math.abs(n[0] * m[0] + n[1] * m[1] + n[2] * m[2]) / Math.hypot(...m), 1, what, 1e-8);
    for (let i = 0; i <= 40; i++) {
      const y = v[0] + (v[1] - v[0]) * i / 40;
      const f = surfacePoint(srf, u[0], y), c = surfacePoint(srf, u[1], y);
      near(f[2], 0, 'one border lies on the floor', 1e-6);
      near(Math.hypot(c[0] - R, c[1] - R), R, 'the other on the upright blend', 1e-6);
      near(c[2], torusCornerRadius(plan, c), 'at the depth the upright is cut to', 2e-5);
      parallel(normal(u[0], y), [0, 0, 1], 'tangent to the floor');
      parallel(normal(u[1], y), [c[0] - R, c[1] - R, 0], 'tangent to the upright blend');
    }
    // the two ends are the rim blends' sections, with their normals
    for (const [y, axisPoint, flat] of [[v[0], [R, -r, r], 0], [v[1], [-rb, R, rb], 1]]) {
      for (const x of [u[0], (u[0] + u[1]) / 2, u[1]]) {
        const p = surfacePoint(srf, x, y), rel = sub(p, axisPoint);
        near(p[flat], axisPoint[flat], 'in the rim blend end plane', 1e-9);
        near(Math.hypot(...rel), axisPoint[2], 'on the rim blend section', 1e-9);
        parallel(normal(x, y), rel, 'tangent to the rim blend');
      }
    }
    for (const t of [0, 0.5, 1]) { const q = torusCornerArc(plan, t); near(Math.hypot(q[0] - R, q[1] - R), R + torusCornerRadius(plan, q), 'the floor arc'); }
  });
}

test('one convexity, the upright larger: major radius R - r; no piece where the ball does not fit', () => {
  const plan = torusCornerPlan({ vertex: [0, 0, 0], a: [1, 0, 0], b: [0, 1, 0], d: [0, 0, 1], R: 6, r: 1, mixed: false });
  for (const p of samples(torusCornerSurface(plan))) near(Math.hypot(Math.hypot(p[0] - 6, p[1] - 6) - 5, p[2] - 1), 1, 'on the torus');
  assert.equal(torusCornerPlan({ vertex: [0, 0, 0], a: [1, 0, 0], b: [0, 1, 0], d: [0, 0, 1], R: 1, r: 3, mixed: false }), null);
});
