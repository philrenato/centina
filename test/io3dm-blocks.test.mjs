// A Rhino block arrives placed: once per placement, where the placement puts it.
//
// A block's geometry sits in the file once, inside its definition at the
// definition's origin; the model shows placements (references with transforms).
// The reader must skip the definition's own copy and bring in each placement's
// parts, moved, turned and nested as Rhino draws them, grouped per placement.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { importDocument } from '../io3dm.mjs';

const VENDOR = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor', 'rhino3dm');
const rhino = await createRequire(import.meta.url)(path.join(VENDOR, 'rhino3dm.cjs'))({ locateFile: (p) => path.join(VENDOR, p) });
const near = (a, b, label) => assert.ok(Math.abs(a - b) < 1e-6, `${label}: ${a} vs ${b}`);

function chairsFile({ units } = {}) {
  const doc = new rhino.File3dm();
  if (units) doc.settings().modelUnitSystem = rhino.UnitSystem[units];
  const seat = new rhino.ObjectAttributes(); seat.name = 'Seat';
  const leg = new rhino.ObjectAttributes();   // unnamed: takes the block's name
  // A point stands for each part: its location is the whole claim about placement.
  const iChair = doc.instanceDefinitions().add('Chair', '', '', '', [0, 0, 0], [new rhino.Point([1, 0, 0]), new rhino.Point([0, 0, 5])], [seat, leg]);
  const chair = doc.instanceDefinitions().get(iChair).id;
  // A table holding one chair: a nested block.
  const top = new rhino.ObjectAttributes(); top.name = 'Top';
  const iTable = doc.instanceDefinitions().add('Table', '', '', '', [0, 0, 0],
    [new rhino.Point([0, 0, 10]), new rhino.InstanceReference(chair, rhino.Transform.translationXYZ(0, 20, 0))], [top, new rhino.ObjectAttributes()]);
  const table = doc.instanceDefinitions().get(iTable).id;
  // Defined and never placed: contributes nothing.
  doc.instanceDefinitions().add('Unused', '', '', '', [0, 0, 0], [new rhino.Point([7, 7, 7])], [new rhino.ObjectAttributes()]);
  const a = (n) => { const x = new rhino.ObjectAttributes(); x.name = n; return x; };
  doc.objects().add(new rhino.InstanceReference(chair, rhino.Transform.translationXYZ(100, 0, 0)), a('chair A'));
  doc.objects().add(new rhino.InstanceReference(chair, rhino.Transform.multiply(rhino.Transform.translationXYZ(200, 0, 0), rhino.Transform.rotation(Math.PI / 2, [0, 0, 1], [0, 0, 0]))), a('chair B'));
  doc.objects().add(new rhino.InstanceReference(table, rhino.Transform.translationXYZ(0, 0, 50)), a('table'));
  doc.objects().addPoint([-5, -5, -5], a('loose'));
  return doc.toByteArray();
}
const pts = (back) => back.objects.filter((o) => o.kind === 'point').map((o) => ({ name: o.name, at: o.point.map((v) => +v.toFixed(6)).join(','), group: (o.groups || [])[0] || null }));

test('each placement brings its parts where Rhino draws them, and the definition itself brings none', () => {
  const back = importDocument(rhino, chairsFile());
  const got = pts(back);
  const at = got.map((p) => p.at).sort();
  assert.deepEqual(at, [
    '-5,-5,-5',            // the loose point
    '0,20,55', '0,0,60',   // table at z 50: its top (z 10) and its nested chair's leg at (0,20,5)
    '1,20,50',             // the nested chair's seat
    '100,0,5', '101,0,0',  // chair A: moved 100
    '200,0,5', '200,1,0',  // chair B: turned a quarter, then moved 200
  ].sort(), 'every part at its placed position, nothing at the definitions\' origins');
  assert.ok(!at.includes('7,7,7') && !at.includes('1,0,0'), 'the definitions\' own copies did not come in');
  assert.equal(back.skipped.length, 0, `nothing skipped: ${JSON.stringify(back.skipped)}`);
  const groupsOf = (name) => [...new Set(got.filter((p) => p.at.startsWith(name)).map((p) => p.group))];
  assert.equal(groupsOf('10').length, 1, 'chair A\'s parts share one group');
  assert.notEqual(got.find((p) => p.at === '101,0,0').group, got.find((p) => p.at === '200,1,0').group, 'chair A and chair B are two groups');
  assert.equal(got.find((p) => p.at === '1,20,50').group, got.find((p) => p.at === '0,0,60').group, 'a nested chair groups with its table');
  assert.equal(got.find((p) => p.at === '101,0,0').name, 'Seat', 'a named part keeps its name');
  assert.equal(got.find((p) => p.at === '100,0,5').name, 'Chair', 'an unnamed part takes the block\'s name');
});

test('a block in an inch file is placed in inches, then scaled to millimetres with everything else', () => {
  const back = importDocument(rhino, chairsFile({ units: 'Inches' }));
  const seatA = back.objects.find((o) => o.kind === 'point' && Math.abs(o.point[0] - 101 * 25.4) < 1e-6);
  assert.ok(seatA, `chair A's seat at 101 in = 2565.4 mm (${pts(back).map((p) => p.at).join(' | ')})`);
});
