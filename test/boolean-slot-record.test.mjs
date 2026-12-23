// A slot's rim is one smooth run of straights and arcs. The edges a file gets for
// it have to lie on both faces all along, not only where the cut was sampled.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { solidBoolean } from '../kernel/solidbool.mjs';
import { solidToBrepRecord, mergeRecordFacesBySource, mergeRecordEdgeRuns } from '../kernel/breprecord.mjs';
import { tessellateTrimmedSurface } from '../kernel/trimtess.mjs';
import { trivialTrimLoop } from '../kernel/trim.mjs';
import { curvePoint } from '../kernel/curve.mjs';
import { surfacePoint } from '../kernel/surface.mjs';

const W = Math.SQRT1_2;
const PROFILE = [[-10, -1, 1], [-10, 0, 1], [-10, 1, 1], [-10, 4, W], [-7, 4, 1], [0, 4, 1], [7, 4, 1], [10, 4, W], [10, 1, 1], [10, 0, 1], [10, -1, 1], [10, -4, W], [7, -4, 1], [0, -4, 1], [-7, -4, 1], [-10, -4, W], [-10, -1, 1]];
const wall = { degU: 2, degV: 1, knotsU: [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8], knotsV: [0, 0, 1, 1], ctrlNet: PROFILE.map(([x, y, w]) => [[x, y, -8, w], [x, y, 8, w]]) };
const quad = (a, b, c, d) => ({ degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], ctrlNet: [[[...a, 1], [...d, 1]], [[...b, 1], [...c, 1]]] });
const cap = (z) => ({ srf: quad([-12, -6, z], [12, -6, z], [12, 6, z], [-12, 6, z]), trimLoop: Array.from({ length: 256 }, (_, i) => { const p = surfacePoint(wall, i / 32, 0); return [(p[0] + 12) / 24, (p[1] + 6) / 12]; }) });
const x = 30, y = 20, z = 3;
const plate = [
  quad([-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z]), quad([-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]),
  quad([-x, -y, -z], [x, -y, -z], [x, -y, z], [-x, -y, z]), quad([-x, y, -z], [x, y, -z], [x, y, z], [-x, y, z]),
  quad([-x, -y, -z], [-x, y, -z], [-x, y, z], [-x, -y, z]), quad([x, -y, -z], [x, y, -z], [x, y, z], [x, -y, z])].map((srf) => ({ srf }));
const solid = (faces, n) => ({ faces, triangles: faces.flatMap((f) => tessellateTrimmedSurface(f.srf, f.trimLoop ?? trivialTrimLoop(f.srf), n, n, []).map((t) => t.map((v) => v.position))) });

// How far an edge strays from its trim's image on a face, at places between samples.
function worstMiss(rec) {
  let worst = 0;
  for (const f of rec.faces) for (const l of f.loops) for (const t of l.trims) {
    if (t.singular) continue;
    const c = rec.edges[t.edgeIndex].curve, q = t.curve, at = (k, s) => k.knots[0] + (k.knots[k.knots.length - 1] - k.knots[0]) * s;
    const line = Array.from({ length: 2001 }, (_, i) => { const p = curvePoint(q, at(q, i / 2000)); return surfacePoint(rec.surfaces[f.surfaceIndex], p[0], p[1]); });
    for (let i = 0; i <= 300; i++) {
      const P = curvePoint(c, at(c, i / 300));
      let d = Infinity;
      for (let k = 1; k < line.length; k++) {
        const A = line[k - 1], D = line[k].map((v, j) => v - A[j]), l2 = D.reduce((s, v) => s + v * v, 0);
        const h = l2 ? Math.max(0, Math.min(1, P.reduce((s, v, j) => s + (v - A[j]) * D[j], 0) / l2)) : 0;
        d = Math.min(d, Math.hypot(...P.map((v, j) => v - A[j] - h * D[j])));
      }
      worst = Math.max(worst, d);
    }
  }
  return worst;
}

test('a slot cut through a plate: one closed rim edge a side, on both faces all along', () => {
  const r = solidBoolean(solid(plate, 1), solid([{ srf: wall }, cap(-8), cap(8)], 48), 'difference');
  assert.ok(r.ok, r.reason);
  const want = 60 * 40 * 6 - 6 * (20 * 8 - (4 - Math.PI) * 9);
  assert.ok(Math.abs(r.volume - want) < 0.05, `${r.volume}, not ${want}`);
  const rec = solidToBrepRecord(r.solid, { tolerance: 1e-3 });
  assert.ok(rec.ok, rec.reason);
  const faces = mergeRecordFacesBySource(rec, r.loopOwner, { tolerance: 1e-3 });
  const joined = mergeRecordEdgeRuns(faces.record ?? faces, { tolerance: 1e-3 }).record;
  assert.equal(joined.faces.length, 7);
  assert.equal(joined.edges.length, 15);
  const miss = worstMiss(joined);
  assert.ok(miss < 0.01, `an edge leaves its face by ${miss}`);
});
