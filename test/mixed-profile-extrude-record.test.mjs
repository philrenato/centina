import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { closestPointOnSurface, surfacePoint } from '../kernel/surface.mjs';
import { sewFragments } from '../kernel/booleansew.mjs';
import { fitSolidEdgeCurves } from '../kernel/brepfit.mjs';
import { solidToBrepRecord } from '../kernel/breprecord.mjs';

// A capped extrude of a profile drawn as four lines and a sketch curve: the
// sew's own input (two halves of one wall surface split at its seam, two
// planar caps). The wall is one degree-3 surface whose profile corners are
// knots of full multiplicity, so it is only C0 there.
const fixture = JSON.parse(readFileSync(new URL('./fixtures/mixed_profile_extrude_pieces.json', import.meta.url)));

test('closest point on a wall with C0 corner knots finds every boundary point of that wall', () => {
  let worst = 0;
  for (const piece of fixture.pieces.slice(0, 2)) {
    for (const [u, v] of piece.outer) {
      const p = surfacePoint(piece.srf, u, v);
      const got = closestPointOnSurface(piece.srf, p);
      worst = Math.max(worst, got.distance);
    }
  }
  // A seed past a corner that stops on the corner knot reads 4.0625mm off this wall.
  assert.ok(worst < 1e-6, `worst boundary point reads ${worst} off its own wall`);
});

test('edge chains are cut at sharp corners, and the solid flattens into one record with every face', () => {
  const sewn = sewFragments(fixture.pieces, { tolerance: fixture.tolerance });
  assert.ok(sewn.ok, sewn.reason);
  const fitted = fitSolidEdgeCurves(sewn.solid, { tolerance: fixture.tolerance });
  assert.ok(fitted.ok, JSON.stringify(fitted.stats));
  // Straight runs come back as exact lines; only the sketch curve is a NURBS.
  const kinds = fitted.edges.map((e) => e.kind);
  assert.equal(kinds.filter((k) => k === 'nurbs').length, 2, JSON.stringify(kinds));
  assert.ok(fitted.edges.every((e) => e.maxDeviation <= fixture.tolerance));
  const rec = solidToBrepRecord(sewn.solid, { tolerance: fixture.tolerance });
  assert.ok(rec.ok, rec.reason);
  assert.equal(rec.faces.length, 4);
});
