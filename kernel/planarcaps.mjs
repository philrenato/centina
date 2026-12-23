// Flat faces for the flat rims an open body has, whatever its faces are.

import { outlineSolid, openRims } from './solidcut.mjs';
import { signedArea2D, pointInUVPolygon, polylineSelfIntersects } from './trim.mjs';
import { modelUnit, weldReach, framePoint, scaleSurface, frameSolid } from './modelframe.mjs';
import { add, cross, dot, length, scale, sub } from './vec3.mjs';

const unitOf = (a) => scale(a, 1 / length(a));

// Newell's plane through a closed run of points, and how far the run leaves it.
function planeOf(pts) {
  let n = [0, 0, 0]; const c = scale(pts.reduce(add, [0, 0, 0]), 1 / pts.length);
  pts.forEach((p, i) => { n = add(n, cross(sub(p, c), sub(pts[(i + 1) % pts.length], c))); });
  if (!(length(n) > 1e-12)) return null;
  n = unitOf(n);
  return { n, at: c, off: Math.max(...pts.map((p) => Math.abs(dot(sub(p, c), n)))) };
}

/**
 * { caps: [{ srf, trimLoop, trimHoles }], skipped: [{ points, off }], loose }: one
 * flat face for each rim in one plane to `tolerance`, a rim inside another in the
 * same plane being its hole. `skipped` are the rims that bend out of plane, and
 * `loose` the open edges that make no rim.
 */
export function planarCaps(solid, tolerance, opts = {}) {
  const unit = modelUnit(solid), r = capsInFrame(frameSolid(solid, unit).solid, tolerance == null ? 1e-4 : tolerance / unit, opts.flush == null ? undefined : weldReach(opts.flush, unit));
  if (unit === 1) return r;
  return {
    ...r,
    caps: r.caps.map((c) => ({ ...c, srf: scaleSurface(c.srf, unit) })),
    skipped: r.skipped.map((s) => ({ points: s.points.map((p) => framePoint(p, unit)), off: s.off * unit })),
  };
}

function capsInFrame(solid, tolerance, most) {
  const { rims, loose } = openRims(outlineSolid(solid, most)), flat = [], skipped = [];
  for (const pts of rims) { const p = planeOf(pts); if (p && p.off <= tolerance) flat.push({ pts, ...p }); else skipped.push({ points: pts, off: p ? p.off : 0 }); }
  const caps = [], used = new Set();
  flat.forEach((f, i) => {
    if (used.has(i)) return;
    const group = flat.map((g, k) => ({ g, k })).filter(({ g, k }) => !used.has(k) && Math.abs(dot(g.n, f.n)) > 1 - 1e-9 && Math.abs(dot(sub(g.at, f.at), f.n)) <= tolerance);
    group.forEach(({ k }) => used.add(k));
    const a = Math.abs(f.n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], x = unitOf(cross(a, f.n)), y = cross(f.n, x);
    const loops = group.map(({ g }) => { const l = g.pts.map((p) => [dot(sub(p, f.at), x), dot(sub(p, f.at), y)]); return signedArea2D(l) > 0 ? l : l.reverse(); });
    const inside = (p, q) => pointInUVPolygon(loops[q], loops[p][0][0], loops[p][0][1]) === 'inside';
    const depth = loops.map((_, p) => loops.filter((_, q) => q !== p && inside(p, q)).length);
    loops.forEach((l, p) => {
      if (depth[p] % 2) return;
      const holes = loops.filter((_, q) => depth[q] === depth[p] + 1 && inside(q, p));
      if ([l, ...holes].some((k) => polylineSelfIntersects(k))) { skipped.push({ points: group[p].g.pts, off: 0 }); return; }
      const us = l.map((q) => q[0]), vs = l.map((q) => q[1]), u0 = Math.min(...us), v0 = Math.min(...vs), w = Math.max(...us) - u0, h = Math.max(...vs) - v0;
      const at = (i, j) => [...add(f.at, add(scale(x, u0 + w * i), scale(y, v0 + h * j))), 1], uv = (k) => k.map((q) => [(q[0] - u0) / w, (q[1] - v0) / h]);
      caps.push({ srf: { degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]] }, trimLoop: uv(l), trimHoles: holes.map((k) => uv(k).reverse()) });
    });
  });
  return { caps, skipped, loose };
}
