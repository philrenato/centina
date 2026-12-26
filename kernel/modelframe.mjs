// The frame the whole-body operations work in. The searches, sews, heals and curve
// samplings of a boolean or a shell are stated as plain distances, chosen for parts
// some tens of units across. A wall in a room or a bead of grain is brought into
// that range by a power of ten, solved there and brought back, so the same model at
// another size is cut into the same pieces in about the same time.
//
// The document's tolerance is a length of the model, not of the frame: it is divided
// by the unit on the way in. Everything else scales with the part, measured on the
// smaller of the bodies, so a distance never grows past what that body can carry.

/** The document tolerance where none is given, in model units. */
export const DOCUMENT_TOLERANCE = 1e-3;

// A body from AS_IS_FROM to AS_IS_TO wide is solved as it is. One outside is brought
// to 10 to 100 from below, or to 20 to 200 from above.
const AS_IS_FROM = 2, AS_IS_TO = 200;
const FRAME_SPREAD = 100; // the larger body is never read at more than this past its own unit

/** The furthest two places may be made one, in the frame of `unit`. */
export function weldReach(tolerance, unit) { return (tolerance || DOCUMENT_TOLERANCE) / unit; }

function boundsOf(solid) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const take = (p) => { for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; } };
  if (solid.triangles?.length) for (const t of solid.triangles) t.forEach(take);
  else for (const f of solid.faces) for (const row of f.srf.ctrlNet) row.forEach(take);
  return { lo, hi };
}

const diagonalOf = (solid) => { const { lo, hi } = boundsOf(solid); return Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); };

/** The power of ten the bodies `solids` ({ faces, triangles? }) are solved in. */
export function modelUnit(...solids) {
  const power = (d) => (d < AS_IS_FROM ? Math.floor(Math.log10(d / 10)) : d < AS_IS_TO ? 0 : Math.floor(Math.log10(d / 20)));
  const powers = solids.map(diagonalOf).filter((d) => d > 0 && Number.isFinite(d)).map(power);
  if (!powers.length) return 1;
  return 10 ** Math.max(Math.min(...powers), Math.max(...powers) - Math.log10(FRAME_SPREAD));
}

// Bodies this many times their own width from the origin are solved beside it: there
// a coordinate's last digits are coarser than the searches' own lengths.
const FAR = 1000;

/**
 * Where `solids` are brought to the origin from, or null where they stand near
 * enough. A multiple of a power of two, so that taking it off and putting it back
 * rounds nothing that matters.
 */
export function modelShift(...solids) {
  const all = solids.map(boundsOf).filter((b) => b.lo.every(Number.isFinite));
  if (!all.length) return null;
  const mid = [0, 1, 2].map((k) => (Math.min(...all.map((b) => b.lo[k])) + Math.max(...all.map((b) => b.hi[k]))) / 2);
  const small = Math.min(...all.map((b) => Math.hypot(...[0, 1, 2].map((k) => b.hi[k] - b.lo[k]))));
  if (!(small > 0) || !(Math.hypot(...mid) > FAR * small)) return null;
  const step = 2 ** Math.floor(Math.log2(small));
  return mid.map((x) => Math.round(x / step) * step);
}

/** `p` times `k`, then moved by `by`. */
export function framePoint(p, k, by = null) { return p ? [p[0] * k + (by ? by[0] : 0), p[1] * k + (by ? by[1] : 0), p[2] * k + (by ? by[2] : 0)] : p; }

export function scaleSurface(srf, k, by = null) {
  return { ...srf, ctrlNet: srf.ctrlNet.map((row) => row.map((p) => [...framePoint(p, k, by), ...p.slice(3)])) };
}

// Kept by body and unit, so that what is remembered of a framed body (its boxes, the
// sides its faces look) is found again by the next operation on the same one.
const framed = new WeakMap();

/** `solid` in the frame of `unit` about `from`; `homes` leads each framed surface back to its own. */
export function frameSolid(solid, unit, from = null) {
  if (unit === 1 && !from) return { solid, homes: new Map() };
  let byFrame = framed.get(solid);
  if (!byFrame) framed.set(solid, byFrame = new Map());
  const key = `${unit} ${from}`;
  let got = byFrame.get(key);
  if (!got) {
    const k = 1 / unit, by = from && from.map((x) => -x * k), homes = new Map();
    const faces = solid.faces.map((f) => { const srf = scaleSurface(f.srf, k, by); homes.set(srf, f.srf); return { ...f, srf }; });
    byFrame.set(key, got = { solid: { ...solid, faces, triangles: solid.triangles?.map((t) => t.map((p) => framePoint(p, k, by))) }, homes });
  }
  return got;
}

/** Faces or fragments out of the frame, each on its own surface where it has one. */
export function unframeFaces(list, unit, homes, from = null) {
  if (unit === 1 && !from) return list;
  const made = new Map();
  return list.map((f) => {
    let srf = null;
    for (const h of [homes].flat()) srf ??= h.get(f.srf);
    srf ??= made.get(f.srf);
    if (!srf) made.set(f.srf, srf = scaleSurface(f.srf, unit, from));
    return { ...f, srf };
  });
}

/** A Brep the sew has just built, brought out of the frame where it stands: its corners, and each face's surface by way of `homes`. */
export function unframeBrep(brep, unit, from = null, homes = []) {
  if ((unit === 1 && !from) || !brep) return brep;
  for (const v of brep.vertices.values()) if (v.point) v.point = framePoint(v.point, unit, from);
  const faces = brep.shells.flatMap((s) => s.faces).filter((f) => f.surface);
  const out = unframeFaces(faces.map((f) => ({ srf: f.surface })), unit, homes, from);
  faces.forEach((f, i) => { f.surface = out[i].srf; });
  return brep;
}

export const unframeEdges = (edges, unit, from = null) => ((unit === 1 && !from) || !edges ? edges : edges.map((e) => e.map((p) => framePoint(p, unit, from))));
