// Engine-independent elementary functions.
//
// ECMAScript fixes +, -, *, / and Math.sqrt to IEEE 754 round-to-nearest, so
// any expression built only from them gives the same bits in V8,
// JavaScriptCore and SpiderMonkey. It does not fix Math.hypot, Math.pow,
// Math.exp/log or the trigonometric functions: each engine ships its own
// approximation, and they differ in the last place (measured: Math.hypot in
// a normal normalization gave 1-4 ULP differences between V8 and
// JavaScriptCore on a third of the vertices of a curved face).
//
// Everything here is written with the IEEE-fixed operations only, so a value
// computed with it, or a decision taken on one, is the same in every engine.
// Accuracy is a few ULP over the stated ranges, which is what a tolerance or
// a report needs; it is not a replacement for Math.* where bit-equality
// across engines does not matter.

export const DET_PI = 3.141592653589793;
export const DET_HALF_PI = 1.5707963267948966;
const DEG = DET_PI / 180;

/** sqrt(x*x + y*y + z*z), summed in that order. */
export function detLength3(x, y, z) {
  return Math.sqrt(x * x + y * y + z * z);
}

/** sqrt(x*x + y*y), summed in that order. */
export function detLength2(x, y) {
  return Math.sqrt(x * x + y * y);
}

/** Euclidean distance between two [x,y,z] points. */
export function detDistance3(a, b) {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// Taylor series of cos and sin about 0, Horner form in x^2, for |x| <= pi/2.
// The first omitted term is below 1e-19 there. The coefficients are exact
// reciprocals of factorials, each rounded once by the parser.
const COS_C = [-1 / 2, 1 / 24, -1 / 720, 1 / 40320, -1 / 3628800, 1 / 479001600,
  -1 / 87178291200, 1 / 20922789888000, -1 / 6402373705728000, 1 / 2432902008176640000,
  -1 / 1.1240007277776077e21, 1 / 6.204484017332394e23];
const SIN_C = [-1 / 6, 1 / 120, -1 / 5040, 1 / 362880, -1 / 39916800, 1 / 6227020800,
  -1 / 1307674368000, 1 / 355687428096000, -1 / 121645100408832000, 1 / 5.109094217170944e19,
  -1 / 2.585201673888498e22, 1 / 1.5511210043330986e25];

function cosSeries(x) {
  const x2 = x * x;
  let s = 0;
  for (let k = COS_C.length - 1; k >= 0; k--) s = COS_C[k] + x2 * s;
  return 1 + x2 * s;
}

function sinSeries(x) {
  const x2 = x * x;
  let s = 0;
  for (let k = SIN_C.length - 1; k >= 0; k--) s = SIN_C[k] + x2 * s;
  return x + x * x2 * s;
}

/** cos(x) for x in [-pi, pi], from the IEEE-fixed operations only. */
export function detCos(x) {
  if (!Number.isFinite(x)) return NaN;
  const a = x < 0 ? -x : x;
  if (a > DET_PI + 1e-12) throw new Error(`detCos: ${x} is outside [-pi, pi]`);
  return a <= DET_HALF_PI ? cosSeries(a) : -cosSeries(DET_PI - a);
}

/** sin(x) for x in [-pi, pi], from the IEEE-fixed operations only. */
export function detSin(x) {
  if (!Number.isFinite(x)) return NaN;
  const a = x < 0 ? -x : x;
  if (a > DET_PI + 1e-12) throw new Error(`detSin: ${x} is outside [-pi, pi]`);
  const s = a <= DET_HALF_PI ? sinSeries(a) : sinSeries(DET_PI - a);
  return x < 0 ? -s : s;
}

/** cos of an angle given in degrees, |deg| <= 180. */
export function detCosDeg(deg) { return detCos(deg * DEG); }

/** atan(x) for any finite x. Two half-angle reductions bring |x| under
    tan(pi/16) = 0.199, where the series below has converged to 1e-18. */
export function detAtan(x) {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return DET_HALF_PI;
  if (x === -Infinity) return -DET_HALF_PI;
  const neg = x < 0;
  let a = neg ? -x : x;
  let base = 0;
  let sign = 1;
  if (a > 1) { a = 1 / a; base = DET_HALF_PI; sign = -1; }
  // atan(a) = 2 atan(a / (1 + sqrt(1 + a^2)))
  a = a / (1 + Math.sqrt(1 + a * a));
  a = a / (1 + Math.sqrt(1 + a * a));
  // atan(a) = a + a^3 * sum_{k>=1} (-1)^k a^(2k-2) / (2k+1)
  const a2 = a * a;
  let s = 0;
  for (let k = 25; k >= 1; k--) s = (k % 2 ? -1 : 1) / (2 * k + 1) + a2 * s;
  const r = 4 * (a + a * a2 * s);
  const out = base + sign * r;
  return neg ? -out : out;
}

/** atan2(y, x), quadrant-correct, from detAtan. */
export function detAtan2(y, x) {
  if (Number.isNaN(x) || Number.isNaN(y)) return NaN;
  if (x > 0) return detAtan(y / x);
  if (x < 0) return y >= 0 ? detAtan(y / x) + DET_PI : detAtan(y / x) - DET_PI;
  if (y > 0) return DET_HALF_PI;
  if (y < 0) return -DET_HALF_PI;
  return 0;
}

/** The angle between two 3-vectors in radians, in [0, pi]. Kahan's form,
    2 atan2(|a|b| - b|a||, |a|b| + b|a||), which keeps full accuracy near 0
    and near pi where acos of a dot product does not. A zero vector gives 0. */
export function detAngleBetween(a, b) {
  const la = detLength3(a[0], a[1], a[2]);
  const lb = detLength3(b[0], b[1], b[2]);
  if (!(la > 0) || !(lb > 0)) return 0;
  const ux = a[0] * lb, uy = a[1] * lb, uz = a[2] * lb;
  const vx = b[0] * la, vy = b[1] * la, vz = b[2] * la;
  const d = detLength3(ux - vx, uy - vy, uz - vz);
  const s = detLength3(ux + vx, uy + vy, uz + vz);
  return 2 * detAtan2(d, s);
}

/** Radians to degrees. */
export function detDegrees(rad) { return rad / DEG; }

// The calls a source file must not make if its outputs are to be byte-equal
// across engines. `**` is included because it is Math.pow under another name.
export const ENGINE_DEPENDENT_CALLS = /Math\.(hypot|pow|exp|expm1|log|log1p|log2|log10|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|cbrt)\b|\*\*/;

/** Lines of `source` that call an engine-dependent function. Line and block
    comments are skipped; string literals are not parsed, so a hit inside one
    is still reported. */
export function engineDependentCalls(source) {
  const hits = [];
  const lines = String(source).split('\n');
  let inBlock = false;
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    if (inBlock) {
      const end = line.indexOf('*/');
      if (end < 0) continue;
      line = line.slice(end + 2);
      inBlock = false;
    }
    let out = '';
    for (let k = 0; k < line.length; k++) {
      if (line[k] === '/' && line[k + 1] === '/') break;
      if (line[k] === '/' && line[k + 1] === '*') {
        const end = line.indexOf('*/', k + 2);
        if (end < 0) { inBlock = true; break; }
        k = end + 1;
        continue;
      }
      out += line[k];
    }
    if (ENGINE_DEPENDENT_CALLS.test(out)) hits.push({ line: i + 1, text: lines[i].trim() });
  }
  return hits;
}
