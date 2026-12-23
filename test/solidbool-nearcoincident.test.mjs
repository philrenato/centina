// Two solids that nearly touch are cut into the same pieces as the two that
// exactly do: flush faces, edges that nearly coincide, a round wall nearly tangent
// to a flat face, a corner nearly on a face. The smaller solid moves rigidly, only
// when every near feature asks for the same move, and no further than they are off.
import test from 'node:test';
import assert from 'node:assert/strict';
import { solidBoolean } from '../kernel/solidbool.mjs';
import { extrude, makeCircle } from '../kernel/primitives.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';
import { trivialTrimLoop } from '../kernel/trim.mjs';

const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
const solid = (faces, n = 1) => ({ faces, triangles: faces.flatMap((f) => tessellateTrimmedSurface(f.srf, f.trimLoop ?? trivialTrimLoop(f.srf), n, n, []).map((t) => t.map((v) => v.position))) });

// The box from `lo` to `hi`, each corner put where `place` says, then sized by `s`.
function box(lo, hi, s, place = (p) => p) {
  const c = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => place([0, 1, 2].map((k) => ((i >> k) & 1 ? hi : lo)[k])).map((x) => x * s));
  return solid([[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]].map((f) => ({ srf: quad(...f.map((i) => c[i])) })));
}
const circle = Array.from({ length: 128 }, (_, i) => [0.5 + 0.5 * Math.cos(i * Math.PI / 64), 0.5 + 0.5 * Math.sin(i * Math.PI / 64)]);
// A capped cylinder along the unit axis `ax` from the base center `base`.
function rod(base, x, y, ax, radius, height, s) {
  const c = base.map((v) => v * s), r = radius * s, h = height * s;
  const cap = (t) => {
    const at = (i, j) => c.map((v, k) => v + ax[k] * t + x[k] * r * i + y[k] * r * j);
    return { srf: quad(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)), trimLoop: circle };
  };
  return solid([{ srf: extrude(makeCircle(c, x, y, r), ax, h) }, cap(0), cap(h)], 48);
}

const turn = (axis, angle) => (p) => {
  const [x, y, z] = axis.map((v) => v / Math.hypot(...axis)), c = Math.cos(angle), s = Math.sin(angle), d = x * p[0] + y * p[1] + z * p[2];
  return [p[0] * c + (y * p[2] - z * p[1]) * s + x * d * (1 - c), p[1] * c + (z * p[0] - x * p[2]) * s + y * d * (1 - c), p[2] * c + (x * p[1] - y * p[0]) * s + z * d * (1 - c)];
};
const shifted = (place, t) => (p) => place(p).map((v, k) => v + t[k]);
// A cube of side `side` turned so that one corner is the furthest along `way`, that corner put at `at`.
function pointed(way, side, at) {
  const u = [1, 1, 1].map((v) => v / Math.sqrt(3)), w = way.map((v) => v / Math.hypot(...way));
  const axis = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
  const R = turn(axis, Math.acos(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]));
  return [[0, 0, 0], [side, side, side], shifted((p) => R(p.map((v) => v - side)), at)];
}

const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];
const block = (s) => box([0, 0, 0], [10, 10, 10], s);
const corner = (way, side, at, s) => { const [lo, hi, place] = pointed(way, side, at); return box(lo, hi, s, place); };
const H = Math.SQRT1_2; // an offset across an edge is split over its two faces, so the edges stand `d` apart

// Each pair by how far off it stands (`d`, in mm) and the size it is drawn at.
const PAIRS = {
  'a boss on a block': (d, s) => [block(s), box([3, 3, 10 + d / s], [7, 7, 14], s)],
  'a block level with three sides': (d, s) => [block(s), box([4, d / s, 5], [10 + d / s, 6, 14], s)],
  'boxes sharing an edge': (d, s) => [block(s), box([10 + H * d / s, 10 + H * d / s, 2], [14, 14, 8], s)],
  'a turned box on the top edge': (d, s) => [block(s), box([0, 2, 0], [4, 8, 4], s, shifted(turn(Y, 0.5), [10 + H * d / s, 0, 10 + H * d / s]))],
  'a turned box with an edge on a side': (d, s) => [block(s), box([0, 0, 0], [4, 4, 4], s, shifted(turn(Z, Math.PI * 0.75 + 0.1), [10 + d / s, 5, 2]))],
  'a rod lying on the top': (d, s) => [block(s), rod([5, 2, 12 + d / s], Z, X, Y, 2, 6, s)],
  'a rod inside, tangent to a side': (d, s) => [block(s), rod([8 + d / s, 2, 9], Z, X, Y, 2, 6, s)],
  'a standing rod tangent to a side': (d, s) => [block(s), rod([8 + d / s, 5, 5], X, Y, Z, 2, 9, s)],
  'a corner on the top': (d, s) => [block(s), corner([0.1, 0.2, -1], 4, [5, 5, 10 + d / s], s)],
  'a corner against a side from inside': (d, s) => [block(s), corner([1, 0.2, -0.3], 4, [10 + d / s, 5, 7.3], s)],
  'a corner on the top, the body over a side': (d, s) => [block(s), corner([0.3, 0.2, -1], 8, [9, 5, 10 + d / s], s)],
};
const OPERATIONS = ['union', 'difference', 'intersect'];
const OFF = [1e-5, 1e-4, 9.9e-4];
const SCALES = [1, 0.01, 1000];

function outcome(r, label) {
  if (!r.ok) return `refused: ${r.place.kind}`;
  assert.equal(r.stats.nakedEdgeCount, 0, `${label} is not closed`);
  return `${r.stats.V} vertices, ${r.stats.E} edges, ${r.stats.F} faces`;
}

function asExact(make, s, offsets, opts, sizedOffsets = 1) {
  for (const op of OPERATIONS) {
    const exact = solidBoolean(...make(0, s), op, opts), want = outcome(exact, `${op} exact`);
    assert.equal(exact.nudged, undefined, `${op} x${s}: an exact pair was moved`);
    for (const d of offsets.flatMap((v) => [v * sizedOffsets, -v * sizedOffsets])) {
      const label = `${op} x${s}, off ${d}`, r = solidBoolean(...make(d, s), op, opts);
      assert.equal(outcome(r, label), want, label);
      // A pair whose boxes stand clear is refused without a move.
      if (r.nudged != null) assert.ok(Math.abs(r.nudged) <= Math.SQRT2 * Math.abs(d) * (1 + 1e-6), `${label}: moved ${r.nudged}`);
      if (r.ok) {
        assert.ok(r.nudged > 0, `${label}: the move is not reported`);
        assert.ok(r.maxWeld <= (opts?.flush ?? 1e-3) * (1 + 1e-9), `${label}: welded across ${r.maxWeld}`);
        // Within the moved body's area times the gap: an offset face makes a body that much taller or shorter.
        assert.ok(Math.abs(r.volume - exact.volume) <= 600 * s * s * Math.abs(d) + 1e-9 * exact.volume, `${label}: volume ${r.volume}, not ${exact.volume}`);
      }
    }
  }
}

for (const [name, make] of Object.entries(PAIRS)) {
  test(name, () => { for (const s of SCALES) asExact(make, s, OFF); });
}

test('a coarser document tolerance takes an offset of 0.001 as exact', () => {
  for (const make of Object.values(PAIRS)) asExact(make, 1, [1e-3], { flush: 2e-3 });
});

test('the whole model and its tolerance at a thousand times the size', () => {
  for (const name of ['a boss on a block', 'a turned box with an edge on a side', 'a standing rod tangent to a side', 'a corner on the top']) asExact(PAIRS[name], 1000, OFF, { flush: 1 }, 1000);
});

test('near features that ask for different moves leave the pair as given', () => {
  const d = 5e-4;
  const cases = {
    // Both sides of a box nearly flush with both sides of a block of the same width plus a hair.
    'two sides': () => [block(1), box([d, 3, 5], [10 - d, 7, 14], 1)],
    // A sloping underside: one corner edge a hair above the top, the other a hair below.
    'two corners': () => [block(1), box([3, 3, 10], [7, 7, 14], 1, (p) => (p[2] === 10 ? [p[0], p[1], p[0] === 3 ? 10 + d : 10 - d] : p))],
  };
  for (const [name, make] of Object.entries(cases)) for (const op of OPERATIONS) {
    const [A, B] = make(), r = solidBoolean(A, B, op), given = solidBoolean(A, B, op, { flush: 0 });
    assert.equal(r.nudged, undefined, `${name} ${op}: moved ${r.nudged}`);
    assert.equal(r.ok, given.ok, `${name} ${op}: ${r.reason ?? ''} / ${given.reason ?? ''}`);
    assert.equal(outcome(r, name), outcome(given, name), `${name} ${op}`);
    if (r.ok) assert.ok(Math.abs(r.volume - given.volume) <= 1e-9 * given.volume, `${name} ${op}`);
  }
});
