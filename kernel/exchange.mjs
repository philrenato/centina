// The exchange record: exact B-rep bodies as plain JSON, the one shape every
// reader writes and the tessellator (kernel/brepmesh.mjs) reads.
//
// A body is the shape `solidToBrepRecord` (kernel/breprecord.mjs) already
// emits for .3dm export, so a sewn Centina solid is an exchange body with no
// conversion, plus optional vertex identities, tolerances, face orientation
// and names. Everything is numbers, strings, booleans and arrays: no object
// references, so a record can be stored, hashed and sent to a worker.
//
//   {
//     format: 'centina-exchange', version: 1,
//     mmPerUnit,                       millimeters per file unit, > 0
//     bodies: [body],
//     instances: [{ body, transform, name }]   optional; transform is 16
//                                      numbers, row-major, applied to points
//   }
//
//   body = {
//     name, layer: string (optional), color: [r, g, b] in 0..1 (optional),
//     surfaces: [{ degU, degV, knotsU, knotsV, ctrlNet }]   ctrlNet[i][j] = [x,y,z,w]
//     vertices: [[x, y, z]]                                 optional
//     edges: [{ curve, start, end, vertices, tolerance, domain }]
//       curve      { degree, knots, ctrlPts:[[x,y,z,w]] } or null. A null curve
//                  is sampled through the first trim that runs along it.
//       start/end  [x,y,z]; required when there is no `vertices`
//       vertices   [i, j] into body.vertices (optional)
//       tolerance  how far the edge may sit from its faces (optional)
//       domain     [t0, t1] inside the curve's knot range (optional)
//     faces: [{ surfaceIndex, reversed, loops: [{ loopType, trims }] }]
//       reversed   the face's outward normal is -(Su x Sv)
//       loopType   'outer' (exactly one, first) or 'inner'
//       trims      in loop order, each one of
//         { edgeIndex, reversed, curve, domain, sameParameter }
//             runs along the edge, start to end unless `reversed`; `curve` is
//             its pcurve, { degree, knots, ctrlPts:[[u,v,0,w]] }, or null when
//             the file has none (the tessellator then projects the edge).
//             sameParameter (optional): the pcurve shares the edge's
//             parameter, so the trim's (u, v) at an edge parameter is the
//             pcurve at the same fraction of its domain (STEP's and
//             OpenCascade's SameParameter), not the nearest point to the edge.
//         { singular: true, point, curve, vertex }
//             a pole: (u,v) extent, no 3-D length. `point` is [x,y,z].
//   }
//
// Outer loops run counterclockwise in (u,v) and inner loops clockwise,
// whatever `reversed` says, which is the OpenNURBS and STEP convention.
//
// A record is accepted whole or refused whole: one malformed body refuses
// the record, by name and field path, rather than arriving with a face
// missing.

export const EXCHANGE_FORMAT = 'centina-exchange';
export const EXCHANGE_VERSION = 1;

function isNum(x) { return typeof x === 'number' && Number.isFinite(x); }
function isPoint3(p) { return Array.isArray(p) && p.length === 3 && p.every(isNum); }

function checkKnots(knots, count, degree, where, errs) {
  if (!Array.isArray(knots) || !knots.every(isNum)) { errs.push(`${where}: knots must be an array of finite numbers`); return; }
  if (knots.length !== count + degree + 1) { errs.push(`${where}: ${knots.length} knots for ${count} control points of degree ${degree} (expected ${count + degree + 1})`); return; }
  for (let i = 1; i < knots.length; i++) if (knots[i] < knots[i - 1]) { errs.push(`${where}: knots decrease at index ${i}`); return; }
  if (!(knots[knots.length - 1 - degree] > knots[degree])) errs.push(`${where}: the knot vector has an empty domain`);
}

function checkCurve(crv, where, errs, planar) {
  if (!crv || typeof crv !== 'object') { errs.push(`${where}: expected a curve { degree, knots, ctrlPts }`); return; }
  if (!Number.isInteger(crv.degree) || crv.degree < 1) { errs.push(`${where}: degree must be an integer >= 1`); return; }
  if (!Array.isArray(crv.ctrlPts) || crv.ctrlPts.length < crv.degree + 1) { errs.push(`${where}: needs at least degree + 1 control points`); return; }
  for (let i = 0; i < crv.ctrlPts.length; i++) {
    const c = crv.ctrlPts[i];
    if (!Array.isArray(c) || c.length !== 4 || !c.every(isNum)) { errs.push(`${where}.ctrlPts[${i}]: expected [x, y, z, w] of finite numbers`); return; }
    if (!(c[3] > 0)) { errs.push(`${where}.ctrlPts[${i}]: weight must be positive`); return; }
    if (planar && c[2] !== 0) { errs.push(`${where}.ctrlPts[${i}]: a pcurve is [u, v, 0, w]`); return; }
  }
  checkKnots(crv.knots, crv.ctrlPts.length, crv.degree, `${where}.knots`, errs);
}

function checkDomain(dom, crv, where, errs) {
  if (dom == null) return;
  if (!Array.isArray(dom) || dom.length !== 2 || !dom.every(isNum) || !(dom[1] > dom[0])) { errs.push(`${where}: domain must be [t0, t1] with t1 > t0`); return; }
  if (crv && Array.isArray(crv.knots)) {
    const lo = crv.knots[crv.degree], hi = crv.knots[crv.knots.length - 1 - crv.degree];
    const eps = (hi - lo) * 1e-9;
    if (dom[0] < lo - eps || dom[1] > hi + eps) errs.push(`${where}: domain [${dom[0]}, ${dom[1]}] is outside the curve's [${lo}, ${hi}]`);
  }
}

function checkSurface(srf, where, errs) {
  if (!srf || typeof srf !== 'object') { errs.push(`${where}: expected a surface { degU, degV, knotsU, knotsV, ctrlNet }`); return; }
  if (!Number.isInteger(srf.degU) || srf.degU < 1 || !Number.isInteger(srf.degV) || srf.degV < 1) { errs.push(`${where}: degU and degV must be integers >= 1`); return; }
  const net = srf.ctrlNet;
  if (!Array.isArray(net) || net.length < srf.degU + 1 || !Array.isArray(net[0]) || net[0].length < srf.degV + 1) { errs.push(`${where}: ctrlNet must be at least (degU+1) x (degV+1)`); return; }
  const nv = net[0].length;
  for (let i = 0; i < net.length; i++) {
    if (!Array.isArray(net[i]) || net[i].length !== nv) { errs.push(`${where}.ctrlNet[${i}]: rows must all have ${nv} points`); return; }
    for (let j = 0; j < nv; j++) {
      const c = net[i][j];
      if (!Array.isArray(c) || c.length !== 4 || !c.every(isNum)) { errs.push(`${where}.ctrlNet[${i}][${j}]: expected [x, y, z, w] of finite numbers`); return; }
      if (!(c[3] > 0)) { errs.push(`${where}.ctrlNet[${i}][${j}]: weight must be positive`); return; }
    }
  }
  checkKnots(srf.knotsU, net.length, srf.degU, `${where}.knotsU`, errs);
  checkKnots(srf.knotsV, nv, srf.degV, `${where}.knotsV`, errs);
}

/** Checks one body. Returns a list of error strings, empty when valid. */
export function validateExchangeBody(body, where = 'body') {
  const errs = [];
  if (!body || typeof body !== 'object') return [`${where}: expected an object`];
  if (body.name != null && typeof body.name !== 'string') errs.push(`${where}.name: must be a string`);
  if (body.layer != null && typeof body.layer !== 'string') errs.push(`${where}.layer: must be a string`);
  if (body.color != null && !(Array.isArray(body.color) && body.color.length === 3 && body.color.every((c) => isNum(c) && c >= 0 && c <= 1))) errs.push(`${where}.color: must be [r, g, b] in 0..1`);
  if (!Array.isArray(body.surfaces)) errs.push(`${where}.surfaces: must be an array`);
  if (!Array.isArray(body.edges)) errs.push(`${where}.edges: must be an array`);
  if (!Array.isArray(body.faces) || !body.faces.length) errs.push(`${where}.faces: must be a non-empty array`);
  if (errs.length) return errs;
  const nVerts = body.vertices == null ? 0 : (Array.isArray(body.vertices) ? body.vertices.length : -1);
  if (nVerts < 0) errs.push(`${where}.vertices: must be an array`);
  else if (body.vertices) body.vertices.forEach((p, i) => { if (!isPoint3(p)) errs.push(`${where}.vertices[${i}]: expected [x, y, z]`); });
  body.surfaces.forEach((s, i) => checkSurface(s, `${where}.surfaces[${i}]`, errs));
  body.edges.forEach((e, i) => {
    const w = `${where}.edges[${i}]`;
    if (!e || typeof e !== 'object') { errs.push(`${w}: expected an object`); return; }
    if (e.curve != null) { checkCurve(e.curve, `${w}.curve`, errs, false); checkDomain(e.domain, e.curve, `${w}.domain`, errs); }
    if (e.vertices != null) {
      if (!Array.isArray(e.vertices) || e.vertices.length !== 2 || !e.vertices.every((k) => Number.isInteger(k) && k >= 0 && k < nVerts)) errs.push(`${w}.vertices: must be two indices into vertices`);
    } else if (!isPoint3(e.start) || !isPoint3(e.end)) errs.push(`${w}: needs start and end points, or vertices`);
    if (e.tolerance != null && !(isNum(e.tolerance) && e.tolerance >= 0)) errs.push(`${w}.tolerance: must be a non-negative number`);
  });
  const uses = new Array(body.edges.length).fill(0);
  const pcurveOn = new Array(body.edges.length).fill(false);
  body.faces.forEach((f, fi) => {
    const w = `${where}.faces[${fi}]`;
    if (!f || typeof f !== 'object') { errs.push(`${w}: expected an object`); return; }
    if (!Number.isInteger(f.surfaceIndex) || f.surfaceIndex < 0 || f.surfaceIndex >= body.surfaces.length) errs.push(`${w}.surfaceIndex: not an index into surfaces`);
    if (f.reversed != null && typeof f.reversed !== 'boolean') errs.push(`${w}.reversed: must be a boolean`);
    if (!Array.isArray(f.loops) || !f.loops.length) { errs.push(`${w}.loops: a face needs at least its outer loop`); return; }
    f.loops.forEach((l, li) => {
      const wl = `${w}.loops[${li}]`;
      if (!l || (l.loopType !== 'outer' && l.loopType !== 'inner')) { errs.push(`${wl}.loopType: must be 'outer' or 'inner'`); return; }
      if ((li === 0) !== (l.loopType === 'outer')) errs.push(`${wl}: the outer loop must come first and be the only one`);
      if (!Array.isArray(l.trims) || !l.trims.length) { errs.push(`${wl}.trims: a loop needs at least one trim`); return; }
      let real = 0;
      l.trims.forEach((t, ti) => {
        const wt = `${wl}.trims[${ti}]`;
        if (!t || typeof t !== 'object') { errs.push(`${wt}: expected an object`); return; }
        if (t.curve != null) { checkCurve(t.curve, `${wt}.curve`, errs, true); checkDomain(t.domain, t.curve, `${wt}.domain`, errs); }
        if (t.sameParameter != null && typeof t.sameParameter !== 'boolean') errs.push(`${wt}.sameParameter: must be a boolean`);
        if (t.singular) {
          if (!isPoint3(t.point) && !(Number.isInteger(t.vertex) && t.vertex >= 0 && t.vertex < nVerts)) errs.push(`${wt}: a singular trim needs its point or vertex`);
          return;
        }
        real++;
        if (!Number.isInteger(t.edgeIndex) || t.edgeIndex < 0 || t.edgeIndex >= body.edges.length) { errs.push(`${wt}.edgeIndex: not an index into edges`); return; }
        if (typeof t.reversed !== 'boolean') errs.push(`${wt}.reversed: must be a boolean`);
        uses[t.edgeIndex]++;
        if (t.curve) pcurveOn[t.edgeIndex] = true;
      });
      if (!real) errs.push(`${wl}: a loop of singular trims only bounds nothing`);
    });
  });
  uses.forEach((n, i) => {
    if (n > 2) errs.push(`${where}.edges[${i}]: used by ${n} trims; a manifold edge has at most 2`);
    const e = body.edges[i];
    if (e && e.curve == null && n > 0 && !pcurveOn[i]) errs.push(`${where}.edges[${i}]: has no 3-D curve and no trim with a pcurve, so it has no geometry`);
  });
  return errs;
}

/** Checks a whole record. Returns { ok, errors }. */
export function validateExchange(rec) {
  const errors = [];
  if (!rec || typeof rec !== 'object') return { ok: false, errors: ['exchange: expected an object'] };
  if (rec.format !== EXCHANGE_FORMAT) errors.push(`exchange.format: expected '${EXCHANGE_FORMAT}', got ${JSON.stringify(rec.format)}`);
  if (rec.version !== EXCHANGE_VERSION) errors.push(`exchange.version: this reader knows version ${EXCHANGE_VERSION}, the record says ${JSON.stringify(rec.version)}`);
  if (!(isNum(rec.mmPerUnit) && rec.mmPerUnit > 0)) errors.push('exchange.mmPerUnit: must be a positive number');
  if (!Array.isArray(rec.bodies)) errors.push('exchange.bodies: must be an array');
  if (errors.length) return { ok: false, errors };
  rec.bodies.forEach((b, i) => {
    const label = b && typeof b.name === 'string' && b.name ? `bodies[${i}] "${b.name}"` : `bodies[${i}]`;
    for (const e of validateExchangeBody(b, label)) errors.push(e);
  });
  if (rec.instances != null) {
    if (!Array.isArray(rec.instances)) errors.push('exchange.instances: must be an array');
    else rec.instances.forEach((inst, i) => {
      if (!inst || !Number.isInteger(inst.body) || inst.body < 0 || inst.body >= rec.bodies.length) errors.push(`instances[${i}].body: not an index into bodies`);
      if (!inst || !Array.isArray(inst.transform) || inst.transform.length !== 16 || !inst.transform.every(isNum)) errors.push(`instances[${i}].transform: must be 16 finite numbers`);
    });
  }
  return { ok: errors.length === 0, errors };
}

/** Throws the first error, naming the field, when the record is malformed. */
export function assertExchange(rec, fn = 'exchange') {
  const v = validateExchange(rec);
  if (!v.ok) throw new Error(`${fn}: refused — ${v.errors[0]}${v.errors.length > 1 ? ` (and ${v.errors.length - 1} more)` : ''}`);
  return rec;
}

/** A record holding one or more bodies, with defaults filled in. */
export function makeExchange(bodies, opts = {}) {
  const rec = { format: EXCHANGE_FORMAT, version: EXCHANGE_VERSION, mmPerUnit: opts.mmPerUnit ?? 1, bodies };
  if (opts.instances) rec.instances = opts.instances;
  return rec;
}

/** An exchange body from `solidToBrepRecord`'s output, which is already the
    body shape; the name, layer and color are attached. */
export function exchangeBodyFromBrepRecord(record, meta = {}) {
  if (!record || record.ok !== true) throw new Error(`exchangeBodyFromBrepRecord: the record is not usable${record && record.reason ? `: ${record.reason}` : ''}`);
  const body = { surfaces: record.surfaces, edges: record.edges, faces: record.faces };
  // A record that numbers its own vertices has edges and poles that point into them.
  if (Array.isArray(record.vertices)) body.vertices = record.vertices;
  if (meta.name != null) body.name = meta.name;
  if (meta.layer != null) body.layer = meta.layer;
  if (meta.color != null) body.color = meta.color;
  return body;
}

// Canonical text: keys sorted at every level, typed arrays written as plain
// arrays, numbers in ECMAScript's shortest round-trip form (specified, so
// the same in every engine). Two records with the same content give the same
// text, which is what a hash or a byte-equality gate needs.
function canon(x, path) {
  if (x === null) return 'null';
  if (typeof x === 'number') {
    if (!Number.isFinite(x)) throw new Error(`canonicalExchangeJSON: ${path} is ${x}, which JSON cannot carry`);
    return JSON.stringify(x === 0 ? 0 : x);
  }
  if (typeof x === 'string' || typeof x === 'boolean') return JSON.stringify(x);
  if (ArrayBuffer.isView(x)) return canon(Array.from(x), path);
  if (Array.isArray(x)) return `[${x.map((v, i) => canon(v, `${path}[${i}]`)).join(',')}]`;
  if (typeof x === 'object') {
    const keys = Object.keys(x).filter((k) => x[k] !== undefined).sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${canon(x[k], `${path}.${k}`)}`).join(',')}}`;
  }
  throw new Error(`canonicalExchangeJSON: ${path} is a ${typeof x}, which JSON cannot carry`);
}

export function canonicalExchangeJSON(rec) {
  return canon(rec, 'exchange');
}

/** Parses and validates a record's text; refuses a malformed one whole. */
export function parseExchange(text) {
  let rec;
  try { rec = JSON.parse(text); } catch (e) { throw new Error(`parseExchange: refused — not JSON (${e.message})`); }
  return assertExchange(rec, 'parseExchange');
}
