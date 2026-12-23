import test from 'node:test';
import assert from 'node:assert/strict';
import {
  EXCHANGE_FORMAT, EXCHANGE_VERSION, validateExchange, assertExchange, makeExchange,
  canonicalExchangeJSON, parseExchange, exchangeBodyFromBrepRecord, validateExchangeBody,
} from '../kernel/exchange.mjs';
import { boxBody, cylinderBody, sphereBody } from './brepmesh-fixtures.mjs';

const record = () => makeExchange([boxBody(), cylinderBody(), sphereBody()], { mmPerUnit: 25.4 });

test('exchange: the fixture bodies are valid records', () => {
  const v = validateExchange(record());
  assert.equal(v.ok, true, v.errors.join('\n'));
  assert.equal(record().format, EXCHANGE_FORMAT);
  assert.equal(record().version, EXCHANGE_VERSION);
});

test('exchange: canonical JSON round-trips to the same text and the same content', () => {
  const rec = record();
  const text = canonicalExchangeJSON(rec);
  const back = parseExchange(text);
  assert.equal(canonicalExchangeJSON(back), text);
  assert.deepEqual(back, JSON.parse(JSON.stringify(rec)));
});

test('exchange: canonical JSON does not depend on key order, and writes typed arrays as arrays', () => {
  const a = { format: EXCHANGE_FORMAT, version: 1, mmPerUnit: 1, bodies: [] };
  const b = { bodies: [], mmPerUnit: 1, version: 1, format: EXCHANGE_FORMAT };
  assert.equal(canonicalExchangeJSON(a), canonicalExchangeJSON(b));
  assert.equal(canonicalExchangeJSON({ x: new Float64Array([1.5, -0, 2]) }), '{"x":[1.5,0,2]}');
  assert.throws(() => canonicalExchangeJSON({ x: NaN }), /exchange\.x is NaN/);
});

test('exchange: one malformed body refuses the whole record, naming the body and the field', () => {
  const rec = record();
  rec.bodies[1].name = 'can';
  rec.bodies[1].surfaces[0].ctrlNet[0][0][3] = 0;
  const v = validateExchange(rec);
  assert.equal(v.ok, false);
  assert.match(v.errors[0], /bodies\[1\] "can"\.surfaces\[0\]\.ctrlNet\[0\]\[0\]: weight must be positive/);
  assert.throws(() => parseExchange(JSON.stringify(rec)), /parseExchange: refused — bodies\[1\] "can"/);
  // The other bodies are not returned either: a refusal is whole.
  assert.throws(() => assertExchange(rec), /refused/);
});

test('exchange: each structural defect is refused by name', () => {
  const cases = [
    [(b) => { b.faces[0].loops[0].trims[0].edgeIndex = 99; }, /trims\[0\]\.edgeIndex: not an index into edges/],
    [(b) => { b.faces[0].loops[0].loopType = 'inner'; }, /the outer loop must come first/],
    [(b) => { b.edges[0].curve.knots.pop(); }, /edges\[0\]\.curve\.knots: 3 knots for 2 control points of degree 1/],
    [(b) => { b.faces[0].surfaceIndex = 7; }, /surfaceIndex: not an index into surfaces/],
    [(b) => { b.faces[0].loops[0].trims[0].curve.ctrlPts[0][2] = 1; }, /a pcurve is \[u, v, 0, w\]/],
    [(b) => { b.faces[1].loops[0].trims[0].edgeIndex = b.faces[0].loops[0].trims[0].edgeIndex; b.faces[2].loops[0].trims[0].edgeIndex = b.faces[0].loops[0].trims[0].edgeIndex; }, /used by \d trims; a manifold edge has at most 2/],
    [(b) => { b.edges[0].curve = null; for (const f of b.faces) for (const l of f.loops) for (const t of l.trims) if (t.edgeIndex === 0) t.curve = null; }, /edges\[0\]: has no 3-D curve and no trim with a pcurve/],
  ];
  for (const [mutate, re] of cases) {
    const b = boxBody();
    mutate(b);
    const v = validateExchange(makeExchange([b]));
    assert.equal(v.ok, false, `expected a refusal matching ${re}`);
    assert.ok(v.errors.some((e) => re.test(e)), `no error matched ${re}: ${v.errors.join(' | ')}`);
  }
});

test('exchange: the envelope is checked before any body', () => {
  assert.match(validateExchange({ format: 'x', version: 1, mmPerUnit: 1, bodies: [] }).errors[0], /format/);
  assert.match(validateExchange({ format: EXCHANGE_FORMAT, version: 2, mmPerUnit: 1, bodies: [] }).errors[0], /version/);
  assert.match(validateExchange({ format: EXCHANGE_FORMAT, version: 1, mmPerUnit: 0, bodies: [] }).errors[0], /mmPerUnit/);
  assert.throws(() => parseExchange('{'), /not JSON/);
});

test('exchange: a solidToBrepRecord result is an exchange body as it stands', () => {
  const b = boxBody();
  const rec = { ok: true, surfaces: b.surfaces, edges: b.edges, faces: b.faces.map((f) => ({ surfaceIndex: f.surfaceIndex, loops: f.loops })) };
  const body = exchangeBodyFromBrepRecord(rec, { name: 'block', color: [0.5, 0.5, 0.5] });
  assert.equal(validateExchange(makeExchange([body])).ok, true);
  assert.throws(() => exchangeBodyFromBrepRecord({ ok: false, reason: 'open' }), /not usable: open/);
});

test('exchange: instances are checked', () => {
  const rec = makeExchange([boxBody()], { instances: [{ body: 0, transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }, { body: 3, transform: [] }] });
  const v = validateExchange(rec);
  assert.equal(v.ok, false);
  assert.match(v.errors.join('|'), /instances\[1\]\.body/);
  assert.match(v.errors.join('|'), /instances\[1\]\.transform/);
});

test('a trim\'s sameParameter must be a boolean', () => {
  const body = JSON.parse(JSON.stringify(boxBody()));
  const t = body.faces[0].loops[0].trims[0];
  t.sameParameter = 'yes';
  assert.ok(validateExchangeBody(body).some((e) => e.includes('sameParameter')));
  t.sameParameter = true;
  assert.ok(!validateExchangeBody(body).some((e) => e.includes('sameParameter')));
});
