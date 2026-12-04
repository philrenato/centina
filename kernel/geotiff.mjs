// Elevation grids from files: GeoTIFF (classic or BigTIFF; strips or tiles;
// none, LZW, Deflate or PackBits; horizontal or floating-point predictor;
// 8–64-bit integer or float samples), ESRI ASCII grid, and XYZ points on a
// regular spacing.
//
// Returns { cols, rows, values (Float64Array, row-major, row 0 north),
// nodata, cell, cellY, origin: [x, y] of the north-west corner, units,
// epsg } — the cell size and corner in the file's own coordinate units,
// read from ModelPixelScale/ModelTiepoint or the grid header, null when the
// file does not say.
//
// Deflate is not in the kernel: the caller passes `inflate(Uint8Array) ->
// Uint8Array | Promise<Uint8Array>` (zlib in node, DecompressionStream in a
// page), so a Deflate file with no inflater is refused by name.

const TAG = {
  ImageWidth: 256, ImageLength: 257, BitsPerSample: 258, Compression: 259, SamplesPerPixel: 277,
  StripOffsets: 273, RowsPerStrip: 278, StripByteCounts: 279, PlanarConfiguration: 284, Predictor: 317,
  TileWidth: 322, TileLength: 323, TileOffsets: 324, TileByteCounts: 325, SampleFormat: 339,
  ModelPixelScale: 33550, ModelTiepoint: 33922, GeoKeyDirectory: 34735, GDAL_NODATA: 42113,
};
const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8 };

function readIFD(dv, le, offset, big) {
  const tags = new Map();
  const count = big ? Number(dv.getBigUint64(offset, le)) : dv.getUint16(offset, le);
  let p = offset + (big ? 8 : 2);
  const entry = big ? 20 : 12;
  for (let i = 0; i < count; i++, p += entry) {
    const tag = dv.getUint16(p, le), type = dv.getUint16(p + 2, le);
    const n = big ? Number(dv.getBigUint64(p + 4, le)) : dv.getUint32(p + 4, le);
    const size = (TYPE_SIZE[type] || 1) * n;
    const inline = big ? 8 : 4;
    const at = size <= inline ? p + (big ? 12 : 8) : (big ? Number(dv.getBigUint64(p + 12, le)) : dv.getUint32(p + 8, le));
    tags.set(tag, readValues(dv, le, type, n, at));
  }
  return tags;
}
function readValues(dv, le, type, n, at) {
  const out = [];
  for (let i = 0; i < n; i++) {
    switch (type) {
      case 1: case 7: out.push(dv.getUint8(at + i)); break;
      case 2: out.push(dv.getUint8(at + i)); break;
      case 6: out.push(dv.getInt8(at + i)); break;
      case 3: out.push(dv.getUint16(at + 2 * i, le)); break;
      case 8: out.push(dv.getInt16(at + 2 * i, le)); break;
      case 4: out.push(dv.getUint32(at + 4 * i, le)); break;
      case 9: out.push(dv.getInt32(at + 4 * i, le)); break;
      case 5: out.push(dv.getUint32(at + 8 * i, le) / dv.getUint32(at + 8 * i + 4, le)); break;
      case 10: out.push(dv.getInt32(at + 8 * i, le) / dv.getInt32(at + 8 * i + 4, le)); break;
      case 11: out.push(dv.getFloat32(at + 4 * i, le)); break;
      case 12: out.push(dv.getFloat64(at + 8 * i, le)); break;
      case 16: case 18: out.push(Number(dv.getBigUint64(at + 8 * i, le))); break;
      case 17: out.push(Number(dv.getBigInt64(at + 8 * i, le))); break;
      default: out.push(0);
    }
  }
  if (type === 2) return String.fromCharCode(...out).replace(/\0+$/, '');
  return out;
}

// TIFF LZW: MSB-first codes, 9 to 12 bits, early change.
export function lzwDecode(src, expected) {
  const out = new Uint8Array(expected);
  let o = 0, bitPos = 0;
  const dict = [];
  const reset = () => { dict.length = 0; for (let i = 0; i < 256; i++) dict.push([i]); dict.push(null, null); };
  reset();
  let width = 9, prev = null;
  const read = () => {
    let v = 0;
    for (let i = 0; i < width; i++) {
      const byte = src[(bitPos + i) >> 3];
      if (byte === undefined) return 257;
      v = (v << 1) | ((byte >> (7 - ((bitPos + i) & 7))) & 1);
    }
    bitPos += width;
    return v;
  };
  for (;;) {
    const code = read();
    if (code === 257) break;
    if (code === 256) { reset(); width = 9; prev = null; continue; }
    let entry;
    if (code < dict.length && dict[code]) entry = dict[code];
    else if (prev) entry = prev.concat(prev[0]);
    else break;
    for (const b of entry) { if (o < out.length) out[o++] = b; }
    if (prev) dict.push(prev.concat(entry[0]));
    prev = entry;
    if (dict.length + 1 >= (1 << width) && width < 12) width++;
  }
  return out;
}
function packBitsDecode(src, expected) {
  const out = new Uint8Array(expected);
  let i = 0, o = 0;
  while (i < src.length && o < out.length) {
    const n = (src[i] << 24) >> 24; i++;
    if (n >= 0) { for (let k = 0; k <= n && o < out.length; k++) out[o++] = src[i++]; }
    else if (n !== -128) { const b = src[i++]; for (let k = 0; k < 1 - n && o < out.length; k++) out[o++] = b; }
  }
  return out;
}

export async function parseGeoTIFF(bytes, opts = {}) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const bo = String.fromCharCode(u8[0], u8[1]);
  if (bo !== 'II' && bo !== 'MM') return { why: 'not a TIFF file' };
  const le = bo === 'II';
  const magic = dv.getUint16(2, le);
  const big = magic === 43;
  if (magic !== 42 && !big) return { why: 'not a TIFF file' };
  const ifd = big ? Number(dv.getBigUint64(8, le)) : dv.getUint32(4, le);
  const t = readIFD(dv, le, ifd, big);
  const get = (k, d) => (t.has(k) ? t.get(k) : d);
  const cols = get(TAG.ImageWidth)[0], rows = get(TAG.ImageLength)[0];
  const bits = get(TAG.BitsPerSample, [8])[0], spp = get(TAG.SamplesPerPixel, [1])[0];
  const fmt = get(TAG.SampleFormat, [1])[0], comp = get(TAG.Compression, [1])[0], pred = get(TAG.Predictor, [1])[0];
  const planar = get(TAG.PlanarConfiguration, [1])[0];
  if (![8, 16, 32, 64].includes(bits)) return { why: `${bits}-bit samples are not read` };
  const bps = bits / 8;
  const tiled = t.has(TAG.TileOffsets);
  const tw = tiled ? get(TAG.TileWidth)[0] : cols, th = tiled ? get(TAG.TileLength)[0] : get(TAG.RowsPerStrip, [rows])[0];
  const offsets = get(tiled ? TAG.TileOffsets : TAG.StripOffsets), counts = get(tiled ? TAG.TileByteCounts : TAG.StripByteCounts);
  const across = tiled ? Math.ceil(cols / tw) : 1;
  const stride = planar === 2 ? 1 : spp;   // samples per pixel within a block (band 1 only)
  const values = new Float64Array(cols * rows);
  const readSample = (bdv, at) => {
    if (fmt === 3) return bits === 32 ? bdv.getFloat32(at, le) : bdv.getFloat64(at, le);
    if (fmt === 2) return bits === 8 ? bdv.getInt8(at) : bits === 16 ? bdv.getInt16(at, le) : bits === 32 ? bdv.getInt32(at, le) : Number(bdv.getBigInt64(at, le));
    return bits === 8 ? bdv.getUint8(at) : bits === 16 ? bdv.getUint16(at, le) : bits === 32 ? bdv.getUint32(at, le) : Number(bdv.getBigUint64(at, le));
  };
  const blocks = planar === 2 ? Math.ceil(offsets.length / spp) : offsets.length;
  for (let b = 0; b < blocks; b++) {
    const raw = u8.subarray(offsets[b], offsets[b] + counts[b]);
    const bw = tw, bh = th;
    const size = bw * bh * stride * bps;
    let data;
    if (comp === 1) data = raw.slice(0, size);
    else if (comp === 5) data = lzwDecode(raw, size);
    else if (comp === 32773) data = packBitsDecode(raw, size);
    else if (comp === 8 || comp === 32946) {
      if (!opts.inflate) return { why: 'a Deflate TIFF needs an inflater' };
      data = await opts.inflate(raw);
    } else return { why: `compression ${comp} is not read` };
    if (data.length < size) { const full = new Uint8Array(size); full.set(data); data = full; }
    // Undo the predictor on whole rows of this block.
    if (pred === 2) {
      for (let r = 0; r < bh; r++) {
        if (bps === 1) for (let i = stride; i < bw * stride; i++) data[r * bw * stride + i] = (data[r * bw * stride + i] + data[r * bw * stride + i - stride]) & 0xff;
        else {
          const ddv = new DataView(data.buffer, data.byteOffset, data.byteLength);
          for (let i = stride; i < bw * stride; i++) {
            const at = (r * bw * stride + i) * bps, pa = at - stride * bps;
            if (bps === 2) ddv.setUint16(at, (ddv.getUint16(at, le) + ddv.getUint16(pa, le)) & 0xffff, le);
            else if (bps === 4) ddv.setUint32(at, (ddv.getUint32(at, le) + ddv.getUint32(pa, le)) >>> 0, le);
          }
        }
      }
    } else if (pred === 3) {
      // Floating point: bytes are split into planes per row, most significant
      // first, and differenced byte by byte.
      const rowBytes = bw * stride * bps;
      const tmp = new Uint8Array(rowBytes);
      for (let r = 0; r < bh; r++) {
        const row = data.subarray(r * rowBytes, (r + 1) * rowBytes);
        for (let i = stride; i < rowBytes; i++) row[i] = (row[i] + row[i - stride]) & 0xff;
        const n = bw * stride;
        for (let i = 0; i < n; i++) for (let k = 0; k < bps; k++) tmp[i * bps + (le ? bps - 1 - k : k)] = row[k * n + i];
        row.set(tmp);
      }
    }
    const bdv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const bx = tiled ? (b % across) * tw : 0, by = tiled ? Math.floor(b / across) * th : b * th;
    for (let r = 0; r < bh; r++) {
      const y = by + r;
      if (y >= rows) break;
      for (let c = 0; c < bw; c++) {
        const x = bx + c;
        if (x >= cols) break;
        values[y * cols + x] = readSample(bdv, (r * bw + c) * stride * bps);
      }
    }
  }
  const scale = get(TAG.ModelPixelScale, null), tie = get(TAG.ModelTiepoint, null);
  const nodataS = get(TAG.GDAL_NODATA, null);
  const nodata = nodataS != null && nodataS !== '' ? Number(nodataS) : null;
  const geo = get(TAG.GeoKeyDirectory, null);
  let epsg = null, units = null;
  if (geo) {
    for (let i = 4; i + 3 < geo.length; i += 4) {
      const [key, loc, , val] = geo.slice(i, i + 4);
      if (loc !== 0) continue;
      if (key === 3072 || key === 2048) epsg = epsg ?? val;              // projected / geographic CRS
      if (key === 3076) units = val === 9001 ? 'm' : val === 9002 ? 'ft' : val === 9003 ? 'usft' : `unit ${val}`;
    }
  }
  if (nodata != null) for (let i = 0; i < values.length; i++) if (values[i] === nodata) values[i] = NaN;
  return {
    cols, rows, values, nodata,
    cell: scale ? scale[0] : null, cellY: scale ? scale[1] : null,
    origin: tie && scale ? [tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]] : null,
    units, epsg,
  };
}

// ESRI ASCII grid: a six-line header, then rows north to south.
export function parseAsciiGrid(text) {
  const lines = text.split(/\r?\n/);
  const head = {};
  let i = 0;
  for (; i < lines.length; i++) {
    const m = /^\s*([a-zA-Z_]+)\s+(\S+)/.exec(lines[i]);
    if (!m || !/^(ncols|nrows|xllcorner|yllcorner|xllcenter|yllcenter|cellsize|nodata_value|dx|dy)$/i.test(m[1])) break;
    head[m[1].toLowerCase()] = Number(m[2]);
  }
  const cols = head.ncols, rows = head.nrows;
  if (!(cols > 0 && rows > 0)) return { why: 'no ncols/nrows header' };
  const nums = lines.slice(i).join(' ').trim().split(/\s+/).map(Number);
  if (nums.length < cols * rows) return { why: `the grid has ${nums.length} values; the header says ${cols * rows}` };
  const values = Float64Array.from(nums.slice(0, cols * rows));
  const nodata = head.nodata_value ?? null;
  if (nodata != null) for (let k = 0; k < values.length; k++) if (values[k] === nodata) values[k] = NaN;
  const cell = head.cellsize ?? head.dx ?? null;
  const x0 = head.xllcorner ?? (head.xllcenter != null ? head.xllcenter - cell / 2 : null);
  const y0 = head.yllcorner ?? (head.yllcenter != null ? head.yllcenter - cell / 2 : null);
  return { cols, rows, values, nodata, cell, cellY: head.dy ?? cell, origin: x0 != null && y0 != null ? [x0, y0 + rows * (head.dy ?? cell)] : null, units: null, epsg: null };
}

// XYZ text: one "x y z" per line on a regular spacing (any order); the
// spacing is the smallest step between distinct x values.
export function parseXYZ(text) {
  const pts = [];
  for (const line of text.split(/\r?\n/)) {
    const m = line.trim().split(/[\s,;]+/).map(Number);
    if (m.length >= 3 && m.slice(0, 3).every(Number.isFinite)) pts.push(m);
  }
  if (pts.length < 4) return { why: 'fewer than four x y z points' };
  const xs = [...new Set(pts.map((p) => p[0]))].sort((a, b) => a - b), ys = [...new Set(pts.map((p) => p[1]))].sort((a, b) => a - b);
  let cell = Infinity;
  for (let k = 1; k < xs.length; k++) cell = Math.min(cell, xs[k] - xs[k - 1]);
  if (!Number.isFinite(cell) || cell <= 0) return { why: 'the points are not on a grid' };
  const cols = Math.round((xs[xs.length - 1] - xs[0]) / cell) + 1, rows = Math.round((ys[ys.length - 1] - ys[0]) / cell) + 1;
  if (cols * rows > 4e7) return { why: 'the grid is too large' };
  const values = new Float64Array(cols * rows).fill(NaN);
  for (const [x, y, z] of pts) {
    const c = Math.round((x - xs[0]) / cell), r = Math.round((ys[ys.length - 1] - y) / cell);
    values[r * cols + c] = z;
  }
  return { cols, rows, values, nodata: null, cell, cellY: cell, origin: [xs[0] - cell / 2, ys[ys.length - 1] + cell / 2], units: null, epsg: null };
}
