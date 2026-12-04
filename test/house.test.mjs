// House parts are closed planar solids with positive volume, and each builder
// makes the shape it says: a wall's openings go through it, a roof's boards
// cover the footprint plus its overhang, courses tile a face without leaving
// it, a miter join leaves two members that touch on one plane.
import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import * as H from '../kernel/house.mjs';
import { parseGeoTIFF, parseAsciiGrid, parseXYZ } from '../kernel/geotiff.mjs';
import { marchingSquares } from '../kernel/marchingsquares.mjs';

const allSound = (solids, label) => {
  assert.ok(solids.length > 0, `${label}: no solids`);
  solids.forEach((s, i) => {
    const c = H.solidCheck(s, 1e-3);
    assert.ok(c.closed, `${label} ${i}: ${c.open} open edges`);
    assert.ok(c.planar < 1e-3, `${label} ${i}: off its plane by ${c.planar}`);
    assert.ok(c.volume > 0, `${label} ${i}: volume ${c.volume}`);
  });
};
const area = (loop) => Math.abs(H.area2D(loop));
const RECT = [[0, 0], [7300, 0], [7300, 8150], [0, 8150]];
const ELL = [[0, 0], [8000, 0], [8000, 5000], [4000, 5000], [4000, 9000], [0, 9000]];

test('a wall ring is one closed solid, and an opening takes its volume out', () => {
  const plain = H.wallSolid(RECT, { thickness: 150, height: 6250 });
  const cut = H.wallSolid(RECT, { thickness: 150, height: 6250, openings: [{ edge: 0, at: 1930, width: 760, height: 1600, sill: 1500 }] });
  allSound([plain.solid, cut.solid], 'wall');
  const ringArea = area(plain.outer) - area(plain.inner);
  assert.equal(plain.solid.faces.length, 16);
  assert.ok(Math.abs(H.solidVolume(plain.solid) - ringArea * 6250) < 1);
  assert.ok(Math.abs(H.solidVolume(plain.solid) - H.solidVolume(cut.solid) - 760 * 1600 * 150) < 1);
  assert.equal(cut.openings.length, 1);
  // Three openings on one side, two stacked: no face carries a hole, and the
  // side joins back into one face: two windows as holes, the door a notch in its foot.
  const three = H.wallSolid(RECT, { thickness: 150, height: 6250, openings: [
    { edge: 0, at: 1930, width: 760, height: 1600, sill: 1500 }, { edge: 0, at: 1930, width: 600, height: 600, sill: 4000 }, { edge: 0, at: 5370, width: 860, height: 2030, sill: 0 }] });
  allSound([three.solid], 'three openings');
  assert.equal(Math.max(...three.solid.faces.map((f) => f.holes.length)), 0);
  const front = three.solid.faces.findIndex((f) => H.faceNormal(f)[1] < -0.99 && f.outer.every((q) => Math.abs(q[1]) < 1e-6));
  const region = H.coplanarRegion(three.solid.faces, front);
  assert.equal(region.holes.length, 2);
  assert.ok(Math.abs(area(region.outer.map((q) => [q[0], q[2]])) - (7300 * 6250 - 860 * 2030)) < 1e-3);
  assert.ok(Math.abs(H.solidVolume(plain.solid) - H.solidVolume(three.solid) - (760 * 1600 + 600 * 600 + 860 * 2030) * 150) < 1);
  assert.match(H.wallSolid(RECT, { thickness: 150, height: 3000, openings: [{ edge: 0, at: 2000, width: 760, height: 1000, sill: 500 }, { edge: 0, at: 2500, width: 760, height: 1000, sill: 500 }] }).why, /overlap/);
  allSound([H.wallSolid(ELL, { thickness: 200, height: 3000, side: 'center' }).solid], 'L wall');
});

test('a side of its own height stays one closed ring, and holds what fits it', () => {
  const even = H.wallSolid(RECT, { thickness: 150, height: 2700 });
  const tall = H.wallSolid(RECT, { thickness: 150, height: 2700, heights: { 1: 3600 } });
  allSound([tall.solid], 'one tall side');
  const v = (r) => H.solidCheck(r.solid, 1e-3).volume;
  // Side 2 (edge 1) runs 8150 along the outline; its extra 900 adds about its own length times thickness.
  const extra = v(tall) - v(even);
  assert.ok(extra > 900 * 150 * 7900 && extra < 900 * 150 * 8300, `extra volume ${extra}`);
  allSound([H.wallSolid(ELL, { thickness: 200, height: 3000, side: 'center', heights: { 0: 2400, 3: 4200, 4: 900 }, corners: 90 }).solid], 'L of three heights');
  const sk = H.wallSolid(RECT, { thickness: 150, height: 2700, heights: { 0: 1200 }, skip: [2] });
  allSound(sk.solids, 'skipped and lowered');
  allSound([H.wallSolid(RECT, { thickness: 150, height: 2700, heights: { 1: 4000 }, openings: [{ edge: 1, at: 4000, width: 760, height: 600, sill: 3000 }] }).solid], 'a window up in the tall side');
  assert.match(H.wallSolid(RECT, { thickness: 150, height: 2700, heights: { 0: 1200 }, openings: [{ edge: 0, at: 2000, width: 760, height: 1000, sill: 500 }] }).why, /height/);
});
test('a solid wall is a slab filling the outline', () => {
  const r = H.wallSolid(ELL, { thickness: 150, height: 900, z0: -900, solid: true });
  allSound([r.solid], 'slab');
  assert.ok(Math.abs(H.solidVolume(r.solid) - (8000 * 5000 + 4000 * 4000) * 900) < 1);
});

test('an opening past an edge or into a corner is refused by name', () => {
  assert.match(H.wallSolid(RECT, { thickness: 150, height: 3000, openings: [{ edge: 0, at: 7200, width: 760, height: 1000, sill: 500 }] }).why, /past edge 1/);
  assert.match(H.wallSolid(RECT, { thickness: 150, height: 3000, openings: [{ edge: 0, at: 400, width: 760, height: 1000, sill: 500 }] }).why, /corner/);
  assert.match(H.wallSolid(RECT, { thickness: 150, height: 3000, openings: [{ edge: 0, at: 2000, width: 760, height: 3000, sill: 500 }] }).why, /height/);
});

test('roofs of every type over a rectangle and an L are closed boards covering the footprint plus overhang', () => {
  for (const outline of [RECT, ELL]) {
    for (const type of ['hip', 'gable', 'shed', 'gambrel', 'mansard']) {
      const r = H.roofSolids(outline, { type, pitch: 32, plate: 3000, overhang: 400, thickness: 20, gableThickness: 150, lowerPitch: 60, breakHeight: 1500 });
      assert.ok(!r.why, `${type}: ${r.why}`);
      allSound(r.boards, `${type} boards`);
      if (r.infills.length) allSound(r.infills, `${type} infills`);
      // Plan area of the boards' undersides = footprint grown by the overhang.
      const grown = outline === RECT ? (7300 + 800) * (8150 + 800) : (8800 * 5800) + (4800 * 9800) - (4800 * 5800);
      let plan = 0;
      for (const b of r.boards) {
        const bottom = b.faces.reduce((m, f) => (H.faceNormal(f)[2] < m.n ? { n: H.faceNormal(f)[2], f } : m), { n: 1, f: null }).f;
        plan += area(bottom.outer.map((q) => [q[0], q[1]])) - (bottom.holes || []).reduce((s, h) => s + area(h.map((q) => [q[0], q[1]])), 0);
      }
      assert.ok(Math.abs(plan - grown) / grown < 1e-6, `${type}: plan ${plan} vs ${grown}`);
    }
  }
  const hip = H.roofSolids(RECT, { type: 'hip', pitch: 32, plate: 6250, overhang: 380, thickness: 20 });
  assert.equal(hip.boards.length, 4);
  // The ridge: half the short side times tan(pitch) above the plate.
  const top = Math.max(...hip.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  const ridge = 6250 + 3650 * Math.tan(32 * Math.PI / 180) + 20 / Math.cos(32 * Math.PI / 180);
  assert.ok(Math.abs(top - ridge) < 1e-6, `ridge ${top} vs ${ridge}`);
  assert.match(H.roofSolids([[0, 0], [5000, 0], [6000, 4000], [0, 4000]], { type: 'hip', pitch: 30, plate: 0 }).why, /right angles/);
});

test('a roof can run its ridge across the short side, and stop flush at a wall it meets', () => {
  // 8000 along x, 10000 along y: the ridge runs along y unless asked to run across.
  const R = [[0, 0], [8000, 0], [8000, 10000], [0, 10000]];
  const top = (r) => Math.max(...r.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  const long = H.roofSolids(R, { type: 'gable', pitch: 30, plate: 0, overhang: 0, thickness: 20 });
  const short = H.roofSolids(R, { type: 'gable', pitch: 30, plate: 0, overhang: 0, thickness: 20, ridge: 'short' });
  const t = Math.tan(30 * Math.PI / 180), dz = 20 / Math.cos(30 * Math.PI / 180);
  assert.ok(Math.abs(top(long) - (4000 * t + dz)) < 1e-6 && Math.abs(top(short) - (5000 * t + dz)) < 1e-6, `${top(long)} ${top(short)}`);
  allSound(short.boards, 'short ridge');
  // Edge 1 (y = 0, a gable end) flush: no overhang past it, and no gable wall on it.
  const g = H.roofSolids(R, { type: 'gable', pitch: 30, plate: 0, overhang: 400, thickness: 20, gableThickness: 150, flush: [1] });
  const ys = g.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[1])));
  assert.ok(Math.abs(Math.min(...ys)) < 1e-6 && Math.abs(Math.max(...ys) - 10400) < 1e-6, `${Math.min(...ys)} ${Math.max(...ys)}`);
  assert.equal(g.infills.length, 1);
  allSound([...g.boards, ...g.infills], 'flush');
});

test('siding courses tile the face, skip a window, and never leave the face', () => {
  const face = [[0, 0, 600], [7300, 0, 600], [7300, 0, 6070], [0, 0, 6070]];
  const hole = [[1550, 0, 1500], [2310, 0, 1500], [2310, 0, 3100], [1550, 0, 3100]];
  const c = H.coursesOnFace(face, [hole], { exposure: 229, unit: 1830, gap: 0, stagger: 1 / 3, butt: 19, top: 19 });
  allSound(c.solids, 'siding');
  // With no gap and a constant thickness the courses' volume is the face's area less the window's, times 19.
  const vol = c.solids.reduce((s, x) => s + H.solidVolume(x), 0);
  assert.ok(Math.abs(vol - (7300 * 5470 - 760 * 1600) * 19) < 1, `volume ${vol}`);
  for (const s of c.solids) for (const f of s.faces) for (const q of f.outer) {
    assert.ok(q[0] > -1e-6 && q[0] < 7300 + 1e-6 && q[2] > 600 - 1e-6 && q[2] < 6070 + 1e-6);
    assert.ok(q[1] <= 1e-6 && q[1] >= -19 - 1e-6, 'stands out of the face, away from the house');
    assert.ok(!(q[0] > 1550 + 1e-6 && q[0] < 2310 - 1e-6 && q[2] > 1500 + 1e-6 && q[2] < 3100 - 1e-6), 'nothing inside the window');
  }
  const tapered = H.coursesOnFace(face, [], { exposure: 229, unit: 1830, gap: 3, stagger: 1 / 3, butt: 19, top: 6, tones: 3, seed: 1 });
  allSound(tapered.solids, 'tapered');
  assert.deepEqual([...new Set(tapered.solids.map((s) => s.tone))].sort(), [0, 1, 2]);
  assert.match(H.coursesOnFace(face, [], { exposure: 1, unit: 2, butt: 1, maxUnits: 1000 }).why, /more than 1000 units/);
});

test('a hip with a flush side is a lean-to with hipped ends, highest at the wall', () => {
  const o = [[0, 0], [6600, 0], [6600, 4000], [0, 4000]];
  const r = H.roofSolids(o, { type: 'hip', pitch: 14, plate: 2350, overhang: 300, thickness: 25, flush: [3] });
  assert.ok(!r.why, r.why);
  const sides = new Set(r.boards.map((x) => x.plane));
  assert.deepEqual([...sides].sort(), ['E', 'S', 'W'], `planes ${[...sides]}`);
  const pts = r.boards.flatMap((x) => x.faces.flatMap((f) => f.outer));
  const zMax = Math.max(...pts.map((q) => q[2])), atWall = Math.max(...pts.filter((q) => q[1] > 3990).map((q) => q[2]));
  assert.ok(Math.abs(atWall - zMax) < 1, `highest at the wall: ${atWall} of ${zMax}`);
  // Deeper than half its width, the hipped ends meet first: the top is the hips' peak, not the south slope's.
  assert.ok(Math.abs(zMax - (2350 + 3300 * Math.tan(14 * Math.PI / 180)) - 25 * Math.hypot(1, Math.tan(14 * Math.PI / 180))) < 5, `top ${zMax}`);
});
test('shingles on a hip roof plane stay on that plane', () => {
  const hip = H.roofSolids(RECT, { type: 'hip', pitch: 32, plate: 6250, overhang: 380, thickness: 20 });
  const top = hip.boards[0].faces.find((f) => H.faceNormal(f)[2] > 0.5);
  const sh = H.coursesOnFace(top.outer, [], { exposure: 127, unit: 305, gap: 9, stagger: 0.5, butt: 10, top: 4, tones: 3, toneEvery: 3 });
  allSound(sh.solids, 'shingles');
  const n = H.faceNormal(top), d = n[0] * top.outer[0][0] + n[1] * top.outer[0][1] + n[2] * top.outer[0][2];
  for (const s of sh.solids) for (const f of s.faces) for (const q of f.outer) {
    const h = n[0] * q[0] + n[1] * q[1] + n[2] * q[2] - d;
    assert.ok(h > -1e-6 && h < 10 + 1e-6, `height off the plane ${h}`);
  }
});

test('windows and doors are closed parts in the opening', () => {
  const w = H.wallSolid(RECT, { thickness: 150, height: 6250, openings: [{ edge: 0, at: 1930, width: 760, height: 1600, sill: 1500 }] });
  for (const kind of ['doublehung', 'casement', 'fixed', 'door']) {
    const o = H.openingSolids(w.openings[0].frame, { width: 760, height: 1600, depth: 150, kind, lightsAcross: 2, lightsUp: 3, lights: 1 });
    allSound(o.solids, kind);
    assert.ok(o.solids.some((s) => s.part === 'Glass'), `${kind} has glass`);
  }
});

test('a mitered run closes round a rectangle, each piece meeting the next on one plane', () => {
  const r = H.miteredRun([[0, 0, 6000], [7300, 0, 6000], [7300, 8150, 6000], [0, 8150, 6000]], [[0, 0], [25, 0], [25, -200], [0, -200]], { closed: true });
  allSound(r.solids, 'fascia');
  assert.equal(r.solids.length, 4);
  // Neighbouring pieces share their end faces exactly.
  const ends = (s) => s.faces.filter((f) => Math.abs(H.faceNormal(f)[2]) < 0.1 && f.outer.length === 4);
  const key = (f) => f.outer.map((q) => q.map((v) => (Math.abs(v) < 5e-4 ? 0 : v).toFixed(3)).join(',')).sort().join('|');
  for (let i = 0; i < 4; i++) {
    const a = new Set(ends(r.solids[i]).map(key)), b = ends(r.solids[(i + 1) % 4]).map(key);
    assert.ok(b.some((k) => a.has(k)), `piece ${i + 1} meets piece ${(i + 2 > 4 ? 1 : i + 2)}`);
  }
  assert.match(H.miteredRun([[0, 0, 0], [10, 0, 0], [0, 0, 0]], [[0, 0], [25, 0], [25, -200], [0, -200]]).why, /straight back/);
});

test('a miter join cuts two bars on their bisector; parallel bars apart are refused', () => {
  const fr = (S, T) => ({ O: [0, 0, 0], S, T, N: [0, 0, 1] });
  const A = H.frameBox(fr([1, 0, 0], [0, 1, 0]), -50, 1000, -50, 50, 0, 25);
  const B = H.frameBox(fr([0, 1, 0], [-1, 0, 0]), -50, 1000, -50, 50, 0, 25);
  const j = H.miterJoin([A, B]);
  allSound(j.solids, 'miter');
  // Each lost the triangle beyond the diagonal: 100 x 100 / 2 x 25.
  for (const s of j.solids) assert.ok(Math.abs(H.solidVolume(s) - (1050 * 100 * 25 - 100 * 100 / 2 * 25)) < 1e-3);
  const n = j.planes[0].n;
  assert.ok(Math.abs(Math.abs(n[0]) - Math.SQRT1_2) < 1e-9 && Math.abs(Math.abs(n[1]) - Math.SQRT1_2) < 1e-9);
  assert.match(H.miterJoin([A, H.frameBox(fr([1, 0, 0], [0, 1, 0]), -50, 1000, 200, 300, 0, 25)]).why, /side by side/);
});

test('terrain is one closed mesh over the grid with a base under its lowest point', () => {
  const g = { cols: 30, rows: 20, cell: 1000, values: Array.from({ length: 600 }, (_, k) => 280 + 5 * Math.sin(k / 7)) };
  g.values[33] = NaN;
  const t = H.terrainMesh(g, { base: 1000, scaleZ: 1000 });
  const seen = new Map();
  for (const [a, b, c] of t.triangles) for (const [p, q] of [[a, b], [b, c], [c, a]]) seen.set(`${p}>${q}`, (seen.get(`${p}>${q}`) || 0) + 1);
  for (const [k, v] of seen) { const [p, q] = k.split('>'); assert.equal(seen.get(`${q}>${p}`), v, `edge ${k}`); }
  let vol = 0;
  for (const [a, b, c] of t.triangles) {
    const P = t.vertices[a], Q = t.vertices[b], R = t.vertices[c];
    vol += (P[0] * (Q[1] * R[2] - Q[2] * R[1]) - P[1] * (Q[0] * R[2] - Q[2] * R[0]) + P[2] * (Q[0] * R[1] - Q[1] * R[0])) / 6;
  }
  assert.ok(vol > 29000 * 19000 * 1000, 'positive and at least the base slab');
  assert.equal(Math.min(...t.vertices.map((v) => v[2])), -1000);
  const contours = H.terrainContours(g, { interval: 2, scaleZ: 1000 }, marchingSquares);
  assert.ok(contours.length > 0 && contours.every((c) => c.pts.every((q) => Math.abs(q[2] - (c.height - t.min) * 1000) < 1e-6)));
  assert.ok(contours.every((c) => c.pts.every((q) => q.every(Number.isFinite))), 'a missing sample never reaches a contour');
});

test('a rake overhang differs from the eaves, and a shed falls to the edge it is told', () => {
  const R = [[0, 0], [8000, 0], [8000, 10000], [0, 10000]];
  const r = H.roofSolids(R, { type: 'gable', pitch: 30, plate: 0, overhang: 300, rake: 200, thickness: 20 });
  const xs = r.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[0]))), ys = r.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[1])));
  // The ridge runs along y: eaves at x = 0 and 8000, rakes at y = 0 and 10000.
  assert.ok(Math.abs(Math.min(...xs) + 300) < 1e-6 && Math.abs(Math.min(...ys) + 200) < 1e-6);
  for (const low of [1, 2, 3, 4]) {
    const sh = H.roofSolids(R, { type: 'shed', pitch: 10, plate: 2000, overhang: 0, thickness: 20, low });
    allSound(sh.boards, `shed low ${low}`);
    // The board's lowest underside sits on the named edge.
    const e0 = R[low - 1], e1 = R[low % 4];
    const lowPts = sh.boards[0].faces.flatMap((f) => f.outer).filter((q) => Math.abs(q[2] - 2000) < 1e-6);
    assert.ok(lowPts.length >= 2 && lowPts.every((q) => Math.abs((q[0] - e0[0]) * (e1[1] - e0[1]) - (q[1] - e0[1]) * (e1[0] - e0[0])) < 1e-3), `shed low edge ${low}`);
  }
});

test('a catslide: one eave raised, the ridge moves over, and a knee wall fills under the raised eave', () => {
  const R = [[0, 0], [12000, 0], [12000, 7000], [0, 7000]];
  const r = H.roofSolids(R, { type: 'gable', pitch: 55, plate: 2000, overhang: 0, thickness: 20, gableThickness: 200, eaves: { 3: 300 } });
  assert.ok(!r.why, r.why);
  allSound([...r.boards, ...r.infills], 'catslide');
  const t = Math.tan(55 * Math.PI / 180), x = (300 + 7000 * t) / (2 * t);
  const top = Math.max(...r.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(Math.abs(top - (2000 + t * x + 20 / Math.cos(55 * Math.PI / 180))) < 1e-6, `ridge ${top}`);
  // Two gables and one knee wall, 300 high along the 12 m north side.
  assert.equal(r.infills.length, 3);
  const knee = r.infills.find((s) => s.faces.every((f) => f.outer.every((q) => q[1] > 6000)));
  assert.ok(knee && Math.abs(H.solidVolume(knee) - 12000 * 300 * 200) < 1);
});

test('a footprint turned 23° and square only to the millimetre still roofs', () => {
  // Lamson's gambrel block, as typed: integer millimetres on a 23° axis.
  const A = [[3428, -6096], [11434, -2698], [7610, 6312], [-396, 2914]];
  const r = H.roofSolids(A, { type: 'gambrel', ridge: 'short', pitch: 27.26, lowerPitch: 59.74, breakHeight: 2400, plate: 2600, overhang: 300, thickness: 25, gableThickness: 200 });
  assert.ok(!r.why, r.why);
  allSound([...r.boards, ...r.infills], 'turned gambrel');
  const top = Math.max(...r.boards.flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(Math.abs(top - (6800 + 25 / Math.cos(27.26 * Math.PI / 180))) < 15, `ridge ${top}`);
  assert.match(H.roofSolids([[0, 0], [5000, 0], [6000, 4000], [0, 4000]], { type: 'hip', pitch: 30, plate: 0 }).why, /right angles/);
});

test('a gable takes windows: a hole in the gable wall and a window in it, closed', () => {
  const R = [[0, 0], [8000, 0], [8000, 10000], [0, 10000]];
  const base = { type: 'gable', pitch: 35, plate: 2600, overhang: 300, thickness: 20, gableThickness: 200, foot: 0 };
  const plain = H.roofSolids(R, base);
  // The ridge runs along y (the long side): edges 1 (y = 0) and 3 are the gable ends.
  const r = H.roofSolids(R, { ...base, gableOpenings: [{ edge: 0, at: 4000, width: 760, height: 1000, sill: 3000, kind: 'doublehung', lightsAcross: 2, lightsUp: 2 }] });
  assert.ok(!r.why, r.why);
  allSound(r.infills, 'gable with a window');
  const gable = (x) => x.infills.find((s) => s.part === 'Gable' && s.faces.every((f) => f.outer.every((q) => q[1] < 1000)));
  assert.ok(Math.abs(H.solidVolume(gable(plain)) - H.solidVolume(gable(r)) - 760 * 1000 * 200) < 1);
  assert.ok(r.infills.some((s) => s.part === 'Glass'));
  assert.match(H.roofSolids(R, { ...base, gableOpenings: [{ edge: 0, at: 4000, width: 760, height: 1000, sill: 4500, kind: 'fixed' }] }).why, /does not fit/);
  // Two windows in one gable: still closed, and no face carries a hole.
  const two = H.roofSolids(R, { ...base, gableOpenings: [{ edge: 0, at: 2800, width: 600, height: 900, sill: 3000, kind: 'fixed' }, { edge: 0, at: 5200, width: 600, height: 900, sill: 3000, kind: 'fixed' }] });
  allSound(two.infills, 'gable with two windows');
  assert.equal(Math.max(...gable(two).faces.map((f) => f.holes.length)), 0);
  assert.ok(Math.abs(H.solidVolume(gable(plain)) - H.solidVolume(gable(two)) - 2 * 600 * 900 * 200) < 1);
});

test('a railing is posts, rails and balusters, all closed; a stair keeps its risers under the limit', () => {
  const r = H.railingSolids([[0, 0, 0], [3000, 0, 0], [3000, 2000, 0]], { height: 914, spacing: 100 });
  allSound(r.solids, 'railing');
  assert.ok(r.solids.filter((x) => x.part === 'Baluster').length > 30 && r.solids.filter((x) => x.part === 'Post').length >= 4);
  const st = H.stairSolids([0, 0, -1550], [2600, 0, -150], { width: 1000, maxRise: 180, rail: 'right' });
  assert.ok(!st.why, st.why);
  allSound(st.solids, 'stair');
  assert.equal(st.risers, 8);
  assert.ok(st.rise <= 180 && st.going >= 250, `${st.rise} / ${st.going}`);
  assert.equal(st.solids.filter((x) => x.part === 'Tread').length, 7);
  assert.equal(st.solids.filter((x) => x.part === 'Stringer').length, 2);
  // The top tread lands one rise under the top.
  const top = Math.max(...st.solids.filter((x) => x.part === 'Tread').flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(Math.abs(top - (-150 - st.rise)) < 1e-6, `top tread ${top}`);
  assert.match(H.stairSolids([0, 0, 0], [100, 0, 2000], {}).why, /too short/);
});

test('terrain pads level the ground inside each outline to its own height, and the mesh stays closed', () => {
  const g = { cols: 21, rows: 21, cell: 1000, values: Array.from({ length: 441 }, (_, k) => Math.floor(k / 21) * 0.1) };
  // Checked well inside each pad, out of reach of the edge snapping (a cell's diagonal).
  const pads = [{ poly: [[2000, 2000], [10000, 2000], [10000, 10000], [2000, 10000]], z: 500 }, { poly: [[6000, 6000], [14000, 6000], [14000, 14000], [6000, 14000]], z: -300 }];
  const t = H.terrainMesh(g, { scaleZ: 1000, base: 1000, pads });
  const at = (x, y) => t.vertices.find((v) => Math.abs(v[0] - x) < 1e-6 && Math.abs(v[1] - y) < 1e-6);
  assert.equal(at(4000, 4000)[2], 500);
  assert.equal(at(8000, 8000)[2], -300, 'the later pad wins');
  assert.ok(Math.abs(at(17000, 17000)[2] - 300) < 1e-9, 'outside every pad the ground is the grid');
  const seen = new Map();
  for (const [a, b, c] of t.triangles) for (const [p, q] of [[a, b], [b, c], [c, a]]) seen.set(`${p}>${q}`, (seen.get(`${p}>${q}`) || 0) + 1);
  for (const [k, v] of seen) { const [p, q] = k.split('>'); assert.equal(seen.get(`${q}>${p}`), v); }
  assert.ok(Math.min(...t.vertices.map((v) => v[2])) <= -1300, 'the base stays under the lowest pad');
});

test('a graded pad eases into the ground: no step at its edge, the file height past the grade', () => {
  const g = { cols: 41, rows: 41, cell: 500, values: new Array(41 * 41).fill(0) };
  const c = Math.cos(23 * Math.PI / 180), s = Math.sin(23 * Math.PI / 180);
  const R = (x, y) => [10000 + x * c - y * s, 10000 + x * s + y * c];
  const poly = [R(-4000, -3000), R(4000, -3000), R(4000, 3000), R(-4000, 3000)];
  const t = H.terrainMesh(g, { scaleZ: 1000, base: 500, pads: [{ poly, z: 1000, grade: 2000 }], band: 250 });
  // No triangle is steeper than 45° (the grade falls 1000 over 2000, eased to 1.5 x that, a little more at a corner): no wall.
  let steep = 0;
  for (const [a, b, cc] of t.triangles.filter((tr) => tr.every((k) => k < 41 * 41))) {
    const A = t.vertices[a], B = t.vertices[b], C = t.vertices[cc];
    const u = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], v = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const h = Math.hypot(n[0], n[1]);
    if (Math.abs(n[2]) > 1e-9 && h / Math.abs(n[2]) > 1) steep++;
  }
  assert.equal(steep, 0, `${steep} steep triangles`);
  const near = (x, y) => t.vertices.slice(0, 41 * 41).reduce((a, q) => (Math.hypot(q[0] - x, q[1] - y) < Math.hypot(a[0] - x, a[1] - y) ? q : a));
  assert.equal(near(10000, 10000)[2], 1000, 'level inside');
  assert.equal(near(1000, 1000)[2], 0, 'the file height well past the grade');
});

test('a pad turned to the grid steps inside its band: no sawtooth past it', () => {
  const g = { cols: 41, rows: 41, cell: 500, values: new Array(41 * 41).fill(0) };
  const c = Math.cos(23 * Math.PI / 180), s = Math.sin(23 * Math.PI / 180);
  const R = (x, y) => [10000 + x * c - y * s, 10000 + x * s + y * c];
  const poly = [R(-5000, -3000), R(5000, -3000), R(5000, 3000), R(-5000, 3000)];
  const t = H.terrainMesh(g, { scaleZ: 1000, base: 500, pads: [{ poly, z: 1000 }], band: 250 });
  // Distance from a point to the pad's boundary, negative inside.
  const sd = (x, y) => {
    let d = Infinity;
    for (let e = 0; e < 4; e++) { const a = poly[e], b = poly[(e + 1) % 4], dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy, u = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L2)); d = Math.min(d, Math.hypot(x - a[0] - dx * u, y - a[1] - dy * u)); }
    return H.pointInPolygon2D(poly, x, y) ? -d : d;
  };
  const top = t.vertices.slice(0, 41 * 41);
  for (const v of top) {
    if (v[2] === 1000) assert.ok(sd(v[0], v[1]) <= 1e-6, `a pad sample outside the pad at ${v}`);
    else assert.ok(sd(v[0], v[1]) >= 250 - 1e-6, `a ground sample inside the band at ${v} (${sd(v[0], v[1])})`);
  }
  // And no triangle reaches past the band at the pad's height: every point of every triangle
  // outside the band is at ground level.
  for (const tri of t.triangles) {
    const vs = tri.map((i) => t.vertices[i]);
    if (!vs.some((v) => v[2] === 1000)) continue;
    for (const v of vs) assert.ok(sd(v[0], v[1]) <= 250 + 1e-6, `a pad triangle reaches ${sd(v[0], v[1]).toFixed(0)} past the edge`);
  }
});

test('a sloped outline: the plane through it, a slab that follows it, a pad that climbs with it', () => {
  // A drive 4 m wide rising 1 m over 10 m.
  const pts = [[0, 0, 0], [10000, 0, 1000], [10000, 4000, 1000], [0, 4000, 0]];
  const f = H.planeThrough(pts);
  assert.ok(f.off < 1e-9 && Math.abs(f.plane[0] - 0.1) < 1e-12 && Math.abs(f.plane[1]) < 1e-12 && Math.abs(f.plane[2]) < 1e-9, JSON.stringify(f));
  assert.ok(H.planeThrough([[0, 0, 0], [10000, 0, 1000], [10000, 4000, 0], [0, 4000, 1000]]).off > 400, 'a twisted outline is off its plane');
  assert.match(H.planeThrough([[0, 0, 0], [1, 1, 0], [2, 2, 5]]).why, /one line/);
  const w = H.wallSolid(pts.map((q) => [q[0], q[1]]), { solid: true, height: 150, plane: [f.plane[0], f.plane[1], f.plane[2] - 150] });
  allSound([w.solid], "sloped slab");
  const zsAt = (x) => w.solid.faces.flatMap((fc) => fc.outer).filter((q) => Math.abs(q[0] - x) < 1e-6).map((q) => q[2]);
  assert.deepEqual([Math.min(...zsAt(0)), Math.max(...zsAt(0))], [-150, 0]);
  assert.ok(Math.abs(Math.min(...zsAt(10000)) - 850) < 1e-6 && Math.abs(Math.max(...zsAt(10000)) - 1000) < 1e-6);
  const g = { cols: 21, rows: 21, cell: 1000, values: new Array(441).fill(-2) };
  const t = H.terrainMesh(g, { scaleZ: 1000, base: 500, pads: [{ poly: [[2000, 6000], [12000, 6000], [12000, 10000], [2000, 10000]], z: 500, plane: [0.1, 0, -200] }] });
  const at = (x, y) => t.vertices.find((v) => Math.abs(v[0] - x) < 1e-6 && Math.abs(v[1] - y) < 1e-6);
  assert.ok(Math.abs(at(4000, 8000)[2] - 200) < 1e-9 && Math.abs(at(10000, 8000)[2] - 800) < 1e-9, 'the pad climbs');
  assert.equal(at(16000, 16000)[2], 0, 'outside it, the grid (zero at its lowest)');
});

test('courses: a bed joint stays bare, and upright boards with battens over their joints', () => {
  const face = [[0, 0, 0], [3000, 0, 0], [3000, 0, 2400], [0, 0, 2400]];
  const zs = (r) => r.solids.flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[2])));
  const brick = H.coursesOnFace(face, [], { exposure: 75, unit: 203, gap: 10, rowGap: 10, butt: 90, top: 90, stagger: 0.5 });
  allSound(brick.solids, 'brick');
  // No piece covers the 10 mm under the line where the next course starts.
  for (const x of brick.solids) { const z = x.faces.flatMap((f) => f.outer.map((q) => q[2])); const lo = Math.min(...z), hi = Math.max(...z); assert.ok(hi - lo <= 65 + 1e-6, `a brick ${hi - lo} high`); }
  const boards = H.coursesOnFace(face, [], { exposure: 300, unit: 6000, gap: 0, rowGap: 2, butt: 19, top: 19, stagger: 0, upright: true });
  allSound(boards.solids, 'boards');
  assert.equal(boards.solids.length, 10, 'ten boards across 3 m');
  for (const x of boards.solids) { const z = x.faces.flatMap((f) => f.outer.map((q) => q[2])); assert.ok(Math.min(...z) < 1e-6 && Math.max(...z) > 2400 - 1e-6, 'each board stands the full height'); }
  const battens = H.coursesOnFace(face, [], { exposure: 300, unit: 6000, gap: 0, rowGap: 240, start: -30, butt: 38, top: 38, stagger: 0, upright: true });
  allSound(battens.solids, 'battens');
  for (const x of battens.solids) { const xs = x.faces.flatMap((f) => f.outer.map((q) => q[0])); assert.ok(Math.max(...xs) - Math.min(...xs) <= 60 + 1e-6, 'a batten 60 wide'); }
  assert.ok(zs(battens).length > 0);
});

test('a wall with skipped sides ends on its mitres, one closed solid per run; a gable can stand down to the foot with an arched window', () => {
  const L = [[0, 0], [7400, 0], [7400, 4400], [3400, 4400], [3400, 9000], [0, 9000]];
  const one = H.wallSolid(L, { thickness: 200, height: 5300, skip: [0] });
  allSound([one.solid], 'skip one');
  assert.equal(one.solids.length, 1);
  const two = H.wallSolid(L, { thickness: 200, height: 5300, skip: [0, 3], openings: [{ edge: 1, at: 1500, width: 900, height: 1100, sill: 900 }] });
  assert.equal(two.solids.length, 2); allSound(two.solids, 'skip two');
  // Nothing of the wall stands on a skipped side: no face lies along edge 1 (y = 0) past the corners' mitres.
  assert.ok(!one.solid.faces.some((f) => f.outer.every((q) => Math.abs(q[1]) < 1e-6)), 'no face on the skipped side');
  assert.match(H.wallSolid(L, { thickness: 200, height: 3000, skip: [1], openings: [{ edge: 1, at: 1500, width: 900, height: 1100, sill: 900 }] }).why, /skipped/);
  const ops = [{ edge: 0, at: 3700, width: 1300, height: 1800, sill: 3700, kind: 'fixed', arch: 650 },
    { edge: 0, at: 2350, width: 600, height: 2400, sill: 3700, kind: 'casement' }, { edge: 0, at: 5050, width: 600, height: 2400, sill: 3700, kind: 'casement' },
    { edge: 0, at: 3700, width: 2400, height: 1100, sill: 900, kind: 'casement' }];
  const r = H.roofSolids([[0, 0], [7400, 0], [7400, 9000], [0, 9000]], { type: 'gable', ridge: 'long', pitch: 42, overhang: 400, thickness: 25, gableThickness: 200, plate: 2700, foot: 2700, down: { 1: 5400 }, gableOpenings: ops });
  assert.ok(!r.why, r.why);
  allSound([...r.boards, ...r.infills], 'gable down');
  const gz = r.infills.filter((x) => x.part === 'Gable').map((x) => Math.min(...x.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.deepEqual(gz.map(Math.round).sort((a, b) => a - b), [-2700, 2700], 'the south gable stands to the foot, the north one from the plate');
  const glass = r.infills.filter((x) => x.part === 'Glass');
  const top = Math.max(...glass.flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(Math.abs(top - (-2700 + 3700 + 1800 + 650 - 30)) < 1, `the arched lite tops out under the frame: ${top}`);
});

test('roof trim: a soffit tilt rises from the wall out to the fascia, and leaves a flat soffit by default', () => {
  const R = [[0, 0], [8000, 0], [8000, 6000], [0, 6000]], o = { type: 'gable', pitch: 30, overhang: 400, rake: 300, thickness: 25, gableThickness: 150, plate: 2700, trim: 1 };
  const span = (r) => { const pts = r.trim.filter((x) => x.part === 'Soffit')[0].faces.flatMap((f) => f.outer); const zs = pts.map((q) => q[2]); return Math.max(...zs) - Math.min(...zs); };
  const flat = H.roofSolids(R, o), tilt = H.roofSolids(R, { ...o, soffitTilt: 5 });
  allSound(tilt.trim, 'tilted soffit');
  assert.ok(Math.abs(span(flat) - 16) < 1e-6, 'flat by default');
  assert.ok(Math.abs(span(tilt) - 16 - Math.tan(5 * Math.PI / 180) * 355) < 1e-6, `drop ${span(tilt) - 16}`);
  const pts = tilt.trim.filter((x) => x.part === 'Soffit')[0].faces.flatMap((f) => f.outer), side = (q) => Math.min(q[1], 6000 - q[1]);
  const hi = pts.reduce((m, q) => (q[2] > m[2] ? q : m)), lo = pts.reduce((m, q) => (q[2] < m[2] ? q : m));
  assert.ok(side(hi) < side(lo), 'the high side is the outer one');
});
test('roof trim: fascia and soffit on eaves only, bargeboards and returns on rakes, caps on ridges and knuckles not valleys', () => {
  const R = [[0, 0], [8000, 0], [8000, 6000], [0, 6000]];
  const count = (r) => r.trim.reduce((m, x) => ((m[x.part] = (m[x.part] || 0) + 1), m), {});
  const g = H.roofSolids(R, { type: 'gable', pitch: 30, overhang: 400, rake: 300, thickness: 25, gableThickness: 150, plate: 2700, trim: 1, caps: 1, returns: 450 });
  allSound(g.trim, 'gable trim');
  assert.deepEqual([count(g).Fascia, count(g).Soffit, count(g).Rake, count(g).Return, g.eaves.length], [2, 2, 4, 4, 2]);
  // Caps run the ridge's length: 8 m of 300 mm pieces plus the rake overhangs.
  assert.ok(Math.abs(count(g).Cap - Math.ceil(8600 / 300)) <= 1, `${count(g).Cap} caps`);
  const gm = H.roofSolids(R, { type: 'gambrel', pitch: 30, overhang: 400, rake: 300, thickness: 25, gableThickness: 150, plate: 2700, trim: 1, caps: 1 });
  assert.ok(count(gm).Cap > 2.8 * count(g).Cap, 'ridge and both knuckles capped');
  const T = H.roofSolids([[0, 0], [8000, 0], [8000, 6000], [5000, 6000], [5000, 10000], [2000, 10000], [2000, 6000], [0, 6000]], { type: 'gable', pitch: 30, overhang: 400, rake: 300, thickness: 25, gableThickness: 150, plate: 2700, caps: 1 });
  const capZ = T.trim.map((x) => Math.min(...x.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(capZ.every((z) => z > 3000), `no cap down a valley: lowest ${Math.min(...capZ).toFixed(0)}`);
  const shed = H.roofSolids(R, { type: 'shed', pitch: 10, overhang: 400, thickness: 25, gableThickness: 0, plate: 2700, low: 1, trim: 1 });
  assert.equal(shed.eaves.length, 1, 'a shed sheds to one eave');
});

test('corner boards on outside corners only; shutters each side; jittered courses keep the face covered', () => {
  const w = H.wallSolid([[0, 0], [8000, 0], [8000, 5000], [4000, 5000], [4000, 9000], [0, 9000]], { thickness: 200, height: 2700, corners: 90 });
  assert.equal(w.trims.length, 10); allSound(w.trims, 'corners');
  const o = H.openingSolids({ O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] }, { width: 900, height: 1500, depth: 200, kind: 'doublehung', lightsAcross: 2, lightsUp: 1, shutters: true });
  const sh = o.solids.filter((x) => x.part === 'Shutter'); allSound(sh, 'shutters');
  const xs = sh.flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[0])));
  assert.ok(Math.min(...xs) < -450 - 90 && Math.max(...xs) > 450 + 90, 'one each side, outside the casing');
  for (const [side, sign] of [['left', -1], ['right', 1]]) {
    const one = H.openingSolids({ O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] }, { width: 900, height: 1500, depth: 200, kind: 'fixed', shutters: side }).solids.filter((x) => x.part === 'Shutter');
    assert.equal(one.length, sh.length / 2, `${side}: one panel`); allSound(one, side);
    assert.ok(one.every((x) => x.faces.every((f) => f.outer.every((q) => q[0] * sign > 450))), `${side}: on its side`);
  }
  // Brick trim: a soldier course over the head, a rowlock sill under a window, no wood sill outside the wall.
  const F0 = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] };
  const bw = H.openingSolids(F0, { width: 900, height: 1500, depth: 200, kind: 'doublehung', brick: true, brickColor: 'c9a978' }).solids;
  const bk = bw.filter((x) => x.part === 'Brick'); allSound(bk, 'brick trim');
  assert.ok(bk.every((x) => x.color === 'c9a978'), 'the brick trim takes its colour');
  const zs = (x) => x.faces.flatMap((f) => f.outer.map((q) => q[2]));
  const sold = bk.filter((x) => Math.min(...zs(x)) > 1500), row = bk.filter((x) => Math.max(...zs(x)) <= 0);
  assert.ok(sold.length >= 15 && row.length >= 15 && sold.length + row.length === bk.length, `soldiers ${sold.length}, rowlocks ${row.length}`);
  assert.ok(bw.filter((x) => x.part === 'Sill').every((x) => x.faces.every((f) => f.outer.every((q) => q[1] >= -1e-6))), 'no wood sill outside');
  const bd = H.openingSolids(F0, { width: 900, height: 2030, depth: 200, kind: 'door', brick: true }).solids.filter((x) => x.part === 'Brick');
  assert.ok(bd.length >= 15 && bd.every((x) => Math.min(...zs(x)) > 2030), 'a door: soldiers only');
  // A reveal sets the frame, sash and glass back from the face; the brick trim and the shutters stay where they were.
  const rv = H.openingSolids(F0, { width: 900, height: 1500, depth: 200, kind: 'doublehung', brick: true, shutters: true, reveal: 100 }).solids;
  const plain = H.openingSolids(F0, { width: 900, height: 1500, depth: 200, kind: 'doublehung', brick: true, shutters: true }).solids;
  allSound(rv, 'reveal');
  const ys = (x) => x.faces.flatMap((f) => f.outer.map((q) => q[1]));
  for (const part of ['Frame', 'Sash', 'Glass', 'Sill']) assert.ok(rv.some((x) => x.part === part) && rv.filter((x) => x.part === part).every((x) => Math.min(...ys(x)) >= 100 - 1e-6 && Math.max(...ys(x)) <= 210), `reveal: ${part} 100 back`);
  for (const part of ['Brick', 'Shutter']) assert.deepEqual(rv.filter((x) => x.part === part).map(ys), plain.filter((x) => x.part === part).map(ys), `reveal: ${part} stays on the face`);
  // A half-round louvred vent: louvres in the arch, no glass; a trim colour paints the casing and sill only.
  const hv = H.openingSolids(F0, { width: 700, height: 70, depth: 200, kind: 'vent', arch: 350, trimColor: 'b5c8b0' }).solids;
  allSound(hv, 'arched vent');
  assert.ok(!hv.some((x) => x.part === 'Glass') && hv.filter((x) => x.part === 'Vent').length >= 4, 'louvres, no glass');
  assert.ok(hv.filter((x) => x.part === 'Casing').every((x) => x.color === 'b5c8b0') && hv.some((x) => x.part === 'Casing'));
  assert.ok(hv.filter((x) => x.part === 'Frame').every((x) => !x.color), 'the frame keeps its white');
  // Glass block: 6 x 5 blocks inside the frame over a mortar bed, no sash and no plain glass.
  const gb = H.openingSolids(F0, { width: 1200, height: 1000, depth: 200, kind: 'block', lightsAcross: 6, lightsUp: 5 }).solids;
  assert.equal(gb.filter((x) => x.part === 'Glass block').length, 30); allSound(gb, 'glass block');
  assert.ok(!gb.some((x) => x.part === 'Glass' || x.part === 'Sash'), 'blocks only');
  // Chain-link: posts at 3 m and every corner, a rail, a mesh panel per side, all steel grey but the mesh.
  const cl = H.chainLinkSolids([[0, 0, 0], [10000, 0, 0], [10000, 6000, 0]], { height: 1200 });
  allSound(cl.solids, 'chain-link');
  const posts = cl.solids.filter((x) => x.part === 'Post');
  assert.equal(posts.length, 4 + 1 + 2, `posts ${posts.length}`);
  assert.equal(cl.solids.filter((x) => x.part === 'Mesh').length, 2);
  assert.ok(cl.solids.filter((x) => x.part !== 'Mesh').every((x) => x.color === 'a3a6a8') && cl.solids.every((x) => x.part !== 'Baluster'));
  const ztop = Math.max(...cl.solids.filter((x) => x.part === 'Rail').flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(Math.abs(ztop - 1200) < 1, `rail top ${ztop}`);
  const face = [[0, 0, 0], [5000, 0, 0], [5000, 0, 1500], [0, 0, 1500]];
  const j = H.coursesOnFace(face, [], { exposure: 143, unit: 330, gap: 6, stagger: 0.37, butt: 14, top: 5, jitter: 0.6 });
  allSound(j.solids, 'architectural');
  const widths = j.solids.map((x) => { const v = x.faces.flatMap((f) => f.outer.map((q) => q[0])); return Math.max(...v) - Math.min(...v); }).filter((d) => d > 50 && d < 600);
  assert.ok(Math.max(...widths) - Math.min(...widths) > 100, 'tabs vary in width');
  const area = j.solids.reduce((a, x) => { const v = x.faces.flatMap((f) => f.outer); const w2 = Math.max(...v.map((q) => q[0])) - Math.min(...v.map((q) => q[0])), h2 = Math.max(...v.map((q) => q[2])) - Math.min(...v.map((q) => q[2])); return a + w2 * h2; }, 0);
  assert.ok(area > 0.95 * 5000 * 1500, `the face stays covered: ${(area / 7.5e6).toFixed(3)}`);
});

test('herringbone fills a walk with bricks at right angles, the joints the only bare part', () => {
  const face = [[0, 0, 0], [1000, 0, 0], [1000, 6000, 0], [0, 6000, 0]];
  const r = H.coursesOnFace(face, [], { pattern: 'herringbone', exposure: 100, unit: 200, gap: 8, butt: 60, angle: 45, tones: 3 });
  allSound(r.solids, 'herringbone');
  let area = 0;
  for (const x of r.solids) { const top = x.faces.find((f) => f.outer.every((q) => Math.abs(q[2] - 60) < 1e-6)); area += Math.abs(H.area2D(top.outer.map((q) => [q[0], q[1]]))); }
  assert.ok(Math.abs(area / 6e6 - (92 / 100) * (192 / 200)) < 0.005, `covered ${(area / 6e6).toFixed(4)}`);
  assert.match(H.coursesOnFace([[0, 0, 0], [1000, 0, 0], [500, 500, 0], [1000, 1000, 0], [0, 1000, 0]], [], { pattern: 'herringbone', exposure: 100 }).why, /convex/);
});

test('a refined grid keeps its samples and its extent, and smoothing takes the steps out', () => {
  const g = { cols: 5, rows: 4, cell: 0.5, values: [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1], nodata: -9999 };
  const r = H.refineGrid(g, 2, 0);
  assert.deepEqual([r.cols, r.rows, r.cell], [9, 7, 0.25]);
  for (let j = 0; j < 4; j++) for (let i = 0; i < 5; i++) assert.ok(Math.abs(r.values[(2 * j) * 9 + 2 * i] - g.values[j * 5 + i]) < 1e-12, 'old samples kept');
  const sm = H.refineGrid(g, 2, 3);
  const step = (v) => Math.max(...Array.from({ length: 8 }, (_, i) => Math.abs(v[3 * 9 + i + 1] - v[3 * 9 + i])));
  assert.ok(step(sm.values) < step(r.values), 'smoothing softens the step');
});

test('a 60 W lamp in the porch lantern glows as the Oakhill file has it', () => {
  const e = H.lampEmission({ watts: 60, areaM2: 2 * 0.11 * 0.11 + 4 * 0.11 * 0.16 });
  assert.ok(Math.abs(e.strength - 40.08) < 0.01, `strength ${e.strength}`);
  assert.equal(H.lampEmission({ watts: 60, areaM2: 0 }), null);
});

test('GeoTIFF: every compression, predictor and layout reads the same grid', async () => {
  const exp = JSON.parse(readFileSync(new URL('./fixtures/geotiff/expected.json', import.meta.url)));
  const inflate = (u) => new Uint8Array(inflateSync(u));
  for (const name of ['f32_none', 'f32_lzw_pred3', 'f32_deflate_tiled', 'f32_lzw_pred3_tiled_big', 'i16_lzw_pred2_be', 'i16_packbits']) {
    const g = await parseGeoTIFF(readFileSync(new URL(`./fixtures/geotiff/${name}.tif`, import.meta.url)), { inflate });
    assert.ok(!g.why, `${name}: ${g.why}`);
    assert.equal(g.cols, exp.cols); assert.equal(g.rows, exp.rows);
    const want = name.startsWith('i16') ? exp.i16 : exp.f32;
    for (let i = 0; i < want.length; i++) {
      if (want[i] === -9999) assert.ok(Number.isNaN(g.values[i]), `${name} nodata at ${i}`);
      else assert.ok(Math.abs(g.values[i] - want[i]) < 1e-4, `${name} [${i}] ${g.values[i]} vs ${want[i]}`);
    }
    assert.deepEqual([g.cell, g.origin, g.units, g.epsg], [1, [12000, 34000], 'ft', 2253]);
  }
  const noInflate = await parseGeoTIFF(readFileSync(new URL('./fixtures/geotiff/f32_deflate_tiled.tif', import.meta.url)));
  assert.match(noInflate.why, /inflater/);
});

test('ASCII grid and XYZ points read to the same grid', () => {
  const asc = parseAsciiGrid('ncols 3\nnrows 2\nxllcorner 100\nyllcorner 200\ncellsize 5\nNODATA_value -9999\n1 2 3\n4 -9999 6\n');
  assert.deepEqual([asc.cols, asc.rows, asc.cell, asc.origin], [3, 2, 5, [100, 210]]);
  assert.deepEqual([...asc.values].map((v) => (Number.isNaN(v) ? null : v)), [1, 2, 3, 4, null, 6]);
  const xyz = parseXYZ('102.5 207.5 1\n107.5 207.5 2\n112.5 207.5 3\n102.5 202.5 4\n112.5 202.5 6\n');
  assert.deepEqual([xyz.cols, xyz.rows, xyz.cell, xyz.origin], [3, 2, 5, [100, 210]]);
  assert.deepEqual([...xyz.values].map((v) => (Number.isNaN(v) ? null : v)), [1, 2, 3, 4, null, 6]);
});

test('a wall ring refuses an outline narrower than twice its thickness, in either or both directions; a solid fills it', () => {
  for (const [a, b] of [[550, 25], [44, 260], [300, 120], [400, 400]]) {
    assert.match(H.wallSolid([[0, 0], [a, 0], [a, b], [0, b]], { thickness: 200, height: 2700 }).why || '', /thicker than the outline/, `${a}x${b}`);
    assert.ok(!H.wallSolid([[0, 0], [a, 0], [a, b], [0, b]], { thickness: 200, height: 400, solid: true }).why, `${a}x${b} solid`);
  }
  assert.ok(!H.wallSolid([[0, 0], [401, 0], [401, 401], [0, 401]], { thickness: 200, height: 2700 }).why, 'just wide enough');
});

test('a boxed return is a closed block as deep as the fascia, off when 0', () => {
  const R = [[0, 0], [10000, 0], [10000, 6000], [0, 6000]];
  const o = { type: 'gable', pitch: 30, plate: 2600, overhang: 300, rake: 250, thickness: 25, gableThickness: 200, trim: 1, fascia: 140, rakeBoard: 140 };
  const parts = (r) => r.trim.filter((s) => s.part === 'Return');
  assert.equal(parts(H.roofSolids(R, { ...o, returnBox: 0 })).length, 0);
  const box = parts(H.roofSolids(R, { ...o, returnBox: 350 }));
  assert.equal(box.length, 4, 'one at each end of each eave');
  allSound(box, 'boxed returns');
  for (const s of box) {
    const zs = s.faces.flatMap((f) => f.outer).map((p) => p[2]);
    assert.ok(Math.abs(Math.max(...zs) - Math.min(...zs) - 140) < 1, 'as deep as the fascia');
    assert.equal(s.faces.length, 6, 'a closed six-sided block, not a wedge');
  }
});

test('a slab takes holes, a stair turns at landings, a column stands, a door hangs and opens', () => {
  const slab = H.wallSolid(RECT, { solid: true, height: 200, holes: [[[1000, 1000], [2200, 1000], [2200, 3000], [1000, 3000]]] });
  allSound([slab.solid], 'slab with a well');
  assert.ok(Math.abs(H.solidCheck(slab.solid, 1e-3).volume - (7300 * 8150 - 1200 * 2000) * 200) < 1e3);
  assert.match(H.wallSolid(RECT, { solid: true, height: 200, holes: [[[-500, 0], [500, 0], [500, 500]]] }).why, /past the slab/);
  const L = H.stairPathSolids([[0, 0], [3000, 0], [3000, 2500]], 0, 2800, { width: 1000 });
  allSound(L.solids, 'L stair');
  assert.equal(L.landings, 1);
  assert.ok(L.rise <= 180 && Math.abs(L.rise * L.risers - 2800) < 1e-6);
  const U = H.stairPathSolids([[0, 0], [3000, 0], [3000, 2200], [0, 2200]], 0, 3000, { width: 1000 });
  assert.equal(U.landings, 2);
  allSound(U.solids, 'U stair');
  // One leg is the straight stair, riser for riser.
  const one = H.stairPathSolids([[0, 0], [3500, 0]], 0, 2700, {}), old = H.stairSolids([0, 0, 0], [3500, 0, 2700], {});
  assert.equal(one.risers, old.risers); assert.equal(one.solids.length, old.solids.length);
  assert.match(H.stairPathSolids([[0, 0], [3000, 0], [3000, 600]], 0, 2800, { width: 1000 }).why, /too short/);
  allSound(H.columnSolids([0, 0], 0, 2700, { shape: 'round', size: 200, trim: true }).solids, 'column');
  assert.match(H.columnSolids([0, 0], 100, 100, {}).why, /top above/);
  const fr = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] };
  const shut = H.openingSolids(fr, { width: 900, height: 2100, depth: 150, kind: 'door', hinge: 'left', swing: 'in' });
  const open = H.openingSolids(fr, { width: 900, height: 2100, depth: 150, kind: 'door', hinge: 'left', swing: 'in', open: 90 });
  allSound(open.solids, 'open door');
  const leaf = (r) => r.solids.find((x) => x.part === 'Door');
  const ys = (sol) => sol.faces.flatMap((f) => f.outer.map((q) => q[1]));
  // Shut, the leaf lies in the wall; open 90 into the room it stands out past the inner face (+y here).
  assert.ok(Math.max(...ys(leaf(shut))) <= 150 + 1e-6 && Math.max(...ys(leaf(open))) > 700);
});

test('a curtain wall closes every piece; windows and garage doors move as they open', () => {
  const c = H.curtainWallSolids([[0, 0], [6000, 0], [6000, 4000], [0, 4000]], true, { height: 3000, heights: { 1: 4500 } });
  allSound(c.solids, 'curtain on an outline');
  assert.equal(c.bays, 4 + 3 + 4 + 3);
  allSound(H.curtainWallSolids([[0, 0], [5000, 0], [5000, 3000]], false, { height: 3000 }).solids, 'curtain on a line');
  assert.match(H.curtainWallSolids([[0, 0], [100, 0]], false, { height: 3000 }).why, /too short/);
  const fr = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] };
  const ext = (r, part, ax) => { const v = r.solids.filter((x) => x.part === part).flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[ax]))); return [Math.min(...v), Math.max(...v)]; };
  const cas = H.openingSolids(fr, { width: 800, height: 1200, depth: 150, kind: 'casement', open: 60 });
  allSound(cas.solids, 'open casement');
  assert.ok(ext(cas, 'Sash', 1)[0] < -400, 'a casement swings out (outside is -y here)');
  const dh0 = H.openingSolids(fr, { width: 800, height: 1400, depth: 150, kind: 'doublehung' }), dh = H.openingSolids(fr, { width: 800, height: 1400, depth: 150, kind: 'doublehung', open: 100 });
  assert.ok(ext(dh, 'Sash', 2)[0] > ext(dh0, 'Sash', 2)[0] + 500, 'the lower sash rises');
  const g = H.openingSolids(fr, { width: 4800, height: 2100, depth: 150, kind: 'door', lightsAcross: 4, lightsUp: 1, open: 60 });
  allSound(g.solids, 'garage part open');
  assert.ok(ext(g, 'Door', 1)[1] > 1000 && ext(g, 'Door', 2)[0] > 1000, 'a garage door lifts and lies back inside');
});

test('shutters swing out from the wall and shut over the window; a skylight vents from its top edge', () => {
  const fr = { O: [0, 0, 0], S: [1, 0, 0], T: [0, 0, 1], N: [0, -1, 0] };
  const ys = (r) => r.solids.filter((x) => x.part === 'Shutter').flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[1])));
  const xs = (r) => r.solids.filter((x) => x.part === 'Shutter').flatMap((x) => x.faces.flatMap((f) => f.outer.map((q) => q[0])));
  const half = H.openingSolids(fr, { width: 800, height: 1200, depth: 150, kind: 'doublehung', shutters: true, shut: 90 });
  const shut = H.openingSolids(fr, { width: 800, height: 1200, depth: 150, kind: 'doublehung', shutters: true, shut: 180 });
  allSound(half.solids, 'shutters at 90'); allSound(shut.solids, 'shutters shut');
  assert.ok(Math.max(...ys(half)) <= 1e-6 && Math.min(...ys(half)) < -300, 'at 90 they stand out from the wall, never into it');
  assert.ok(Math.max(...xs(shut)) < 500 && Math.min(...xs(shut)) > -500, 'shut, they cover the window and its casing');
  const roof = (open) => H.roofSolids([[0, 0], [8000, 0], [8000, 6000], [0, 6000]], { type: 'gable', pitch: 30, overhang: 300, thickness: 25, plate: 2700, skylights: [{ x: 4000, y: 1500, w: 600, l: 1200, open }] });
  const glassLow = (r) => Math.min(...r.boards.filter((b) => b.part === 'Glass').flatMap((b) => b.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  assert.ok(glassLow(roof(30)) > glassLow(roof(0)) + 400, 'its glass lifts');
  allSound(roof(30).boards, 'a venting skylight');
});
test('a gable double-hung window opens; a roof names its gable edges', () => {
  const roof = (open) => H.roofSolids([[0, 0], [8000, 0], [8000, 6000], [0, 6000]], { type: 'gable', pitch: 40, overhang: 300, thickness: 100, plate: 2700, foot: 0, gableThickness: 150, gableFrom: 'plate',
    flush: [], eaves: {}, down: {}, gableOpenings: [{ edge: 1, at: 3000, width: 800, height: 1000, sill: 300, kind: 'doublehung', open }] });
  const sashLow = (r) => Math.min(...r.infills.filter((s) => s.part === 'Sash').flatMap((s) => s.faces.flatMap((f) => f.outer.map((q) => q[2]))));
  const shut = roof(0), raised = roof(80);
  assert.deepEqual(shut.gableEdges, [2, 4], 'a gable roof on a rectangle gables its two short ends');
  assert.ok(sashLow(raised) > sashLow(shut) + 300, 'the lower sash rises when opened');
  allSound(raised.infills, 'a raised gable window');
});
