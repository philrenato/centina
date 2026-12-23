// Exact bounds of trimmed faces, and the tolerances a renderer cuts them at.
//
// A NURBS surface with positive weights lies inside the convex hull of its
// control points, so the box of the control net bounds the surface exactly,
// not approximately; trimming only removes surface, so the box bounds the
// face too. When every trim of a face has a pcurve, the face's (u, v) lies
// inside the box of the pcurves' control points (the same property in two
// dimensions), and only the control points whose basis functions are live
// over that (u, v) box can move the face. Their box is tighter and still
// exact.
//
// The view rule: a pixel at distance d from the eye spans d / focalPx world
// units, so a chord of `px` pixels is px * d / focalPx. Taking d as the
// distance from the eye to the face's box (its nearest possible point)
// gives a tolerance that is never coarser than the face needs. A face out of
// the frame, or one closer than `near`, keeps the floor (the solve cut), since
// it is still seen in reflections.
//
// Every function is plain arithmetic and sqrt, so results are byte-equal
// across JavaScript engines.

/** The cut a renderer solves on when no camera is given: chord = 1/2000 of
    the body's control-net box diagonal, angle = 15 degrees. */
export function solveTolerance(body) {
  const b = bodyBounds(body);
  const dx = b[3] - b[0], dy = b[4] - b[1], dz = b[5] - b[2];
  const diag = Math.sqrt(dx * dx + dy * dy + dz * dz);
  return { chord: diag > 0 ? diag / 2000 : 1e-9, angle: 15, diagonal: diag };
}

function netBox(srf, i0, i1, j0, j1, out, o) {
  const net = srf.ctrlNet;
  for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
    const c = net[i][j];
    for (let k = 0; k < 3; k++) {
      if (c[k] < out[o + k]) out[o + k] = c[k];
      if (c[k] > out[o + 3 + k]) out[o + 3 + k] = c[k];
    }
  }
}

/** [xmin, ymin, zmin, xmax, ymax, zmax] of a body's surfaces' control nets. */
export function bodyBounds(body) {
  const out = new Float64Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  for (const s of body.surfaces) netBox(s, 0, s.ctrlNet.length - 1, 0, s.ctrlNet[0].length - 1, out, 0);
  return out;
}

// Control rows whose basis support [U_i, U_{i+p+1}] meets [a, b].
function liveRange(knots, p, count, a, b) {
  let lo = count, hi = -1;
  for (let i = 0; i < count; i++) {
    if (knots[i] <= b && knots[i + p + 1] >= a) { if (i < lo) lo = i; if (i > hi) hi = i; }
  }
  return lo <= hi ? [lo, hi] : [0, count - 1];
}

/** Per face, 6 numbers: the exact box of the trimmed face. */
export function faceBounds(body) {
  const nF = body.faces.length;
  const out = new Float64Array(6 * nF);
  for (let f = 0; f < nF; f++) {
    const face = body.faces[f];
    const srf = body.surfaces[face.surfaceIndex];
    const o = 6 * f;
    out[o] = out[o + 1] = out[o + 2] = Infinity;
    out[o + 3] = out[o + 4] = out[o + 5] = -Infinity;
    let ua = Infinity, ub = -Infinity, va = Infinity, vb = -Infinity, all = true;
    for (const l of face.loops) for (const t of l.trims) {
      if (!t.curve) { if (!t.singular) all = false; continue; }
      for (const c of t.curve.ctrlPts) {
        if (c[0] < ua) ua = c[0]; if (c[0] > ub) ub = c[0];
        if (c[1] < va) va = c[1]; if (c[1] > vb) vb = c[1];
      }
    }
    const nu = srf.ctrlNet.length, nv = srf.ctrlNet[0].length;
    if (all && ua <= ub && va <= vb) {
      const [i0, i1] = liveRange(srf.knotsU, srf.degU, nu, ua, ub);
      const [j0, j1] = liveRange(srf.knotsV, srf.degV, nv, va, vb);
      netBox(srf, i0, i1, j0, j1, out, o);
    } else netBox(srf, 0, nu - 1, 0, nv - 1, out, o);
  }
  return out;
}

/** Distance from point e to box b (at offset o); 0 inside. */
export function distanceToBox(e, b, o = 0) {
  let s = 0;
  for (let k = 0; k < 3; k++) {
    const lo = b[o + k], hi = b[o + 3 + k];
    const d = e[k] < lo ? lo - e[k] : e[k] > hi ? e[k] - hi : 0;
    s += d * d;
  }
  return Math.sqrt(s);
}

// True when the box lies entirely on the negative side of some plane
// [a, b, c, d] (inside is a x + b y + c z + d >= 0).
function outsideFrustum(planes, b, o) {
  for (const [a, bb, c, d] of planes) {
    const x = a >= 0 ? b[o + 3] : b[o], y = bb >= 0 ? b[o + 4] : b[o + 1], z = c >= 0 ? b[o + 5] : b[o + 2];
    if (a * x + bb * y + c * z + d < 0) return true;
  }
  return false;
}

/**
 * The view cut's chord per face, as a Float64Array.
 *   camera   { eye: [x,y,z], focalPx } for perspective (focalPx = image
 *            height / (2 tan(fov/2)), computed by the caller), or
 *            { worldPerPx } for orthographic; optionally `frustum`, an
 *            array of planes [a, b, c, d], inside where a x + b y + c z + d >= 0
 *   opts     { px = 0.5, floor = solveTolerance(body).chord, near = 0,
 *            bounds = faceBounds(body) }
 * Never coarser than `floor`.
 */
export function viewChordTolerances(body, camera, opts = {}) {
  const px = opts.px ?? 0.5;
  if (!(px > 0)) throw new Error(`viewChordTolerances: px must be positive, got ${px}`);
  const floor = opts.floor ?? solveTolerance(body).chord;
  const near = opts.near ?? 0;
  const bounds = opts.bounds ?? faceBounds(body);
  const nF = body.faces.length;
  const out = new Float64Array(nF);
  for (let f = 0; f < nF; f++) {
    let c;
    if (camera.frustum && outsideFrustum(camera.frustum, bounds, 6 * f)) c = floor;
    else if (camera.worldPerPx != null) c = px * camera.worldPerPx;
    else {
      if (!(camera.focalPx > 0)) throw new Error('viewChordTolerances: camera needs focalPx > 0 or worldPerPx');
      const d = distanceToBox(camera.eye, bounds, 6 * f);
      c = d > near ? px * d / camera.focalPx : floor;
    }
    out[f] = c < floor ? c : floor;
  }
  return out;
}

/** Scales a still's chord from the viewport's: a still `renderHeight`
    pixels tall needs viewportHeight / renderHeight of the viewport chord to
    hold the same pixel bound. */
export function stillChordScale(viewportHeight, renderHeight) {
  if (!(viewportHeight > 0 && renderHeight > 0)) throw new Error('stillChordScale: heights must be positive');
  return viewportHeight / renderHeight;
}
