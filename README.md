<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/centina_mark_white.svg">
    <img src="assets/centina_mark.svg" alt="Centina" width="72">
  </picture>
</p>

# Centina

A NURBS kernel in plain JavaScript: geometry math over plain serializable data,
with no runtime dependencies, no build step, no renderer and no DOM.

Centina is the geometry kernel of [Unreason3D](#the-app), a NURBS modeler built
to teach CAD to design students.

> **Alpha.** `0.1.0-alpha.14`. The API is not frozen and can change between
> alpha releases. Read [what it does not do](#what-it-does-not-do) before you
> build on it.

Centina is not on npm. Clone this repository, or `npm install` it from its git
URL. It needs Node 18 or later.

## What it is

- **Curves and surfaces**: evaluation, derivatives, closest point, arc length,
  knot insertion, degree elevation, interpolation, fitting, splitting, joining.
- **Construction**: line, arc, circle, ellipse, squircle; extrude, revolve,
  loft, sweep (1- and 2-rail), Gordon network surface, Coons patch, blend
  curves, blend surfaces between two surface edges (G1 or G2), offset.
- **Trimming and solids**: surface-surface intersection, trimmed surfaces, B-rep
  sewing, union, difference and intersection, shelling, push/pull of a face,
  hole removal.
- **Fillets**: rolling-ball sections and blend surfaces at constant and variable
  radius, chamfer sections, corner patches, and curvature-continuous (G2)
  setback corners as one trimmed degree-7 face.
- **SubD**: Catmull-Clark, exact limit positions, and conversion of a cage to
  bicubic NURBS patches.
- **Measurement**: mass properties, curvature, continuity grades across the edges
  of a body.
- **Drawing and fabrication**: hidden-line drawings, surface flattening.
- **Lattices, deformers and dynamics**: lattice graphs clipped to a closed body,
  a directional light deformer for quad cages, and coarse-cage XPBD with bonds
  that hold a cage to a host surface.
- **Interchange**: `.3dm` (Rhino) read and write, from a separate entry point,
  `centina/io3dm`, including per-face color.
- **Shading data**: AgX tone mapping, HDRI environment recipes with their
  rasterizer, and a material pack. These came with the app. They return numbers
  and typed arrays and draw nothing.

`kernel/` is clean-room code, hand-derived from published research with no code
taken from another kernel. The sources are cited per function, Piegl & Tiller's
*The NURBS Book* first among them. `io3dm.mjs` sits outside `kernel/` because it
converts to and from rhino3dm/OpenNURBS's representation, which makes it
attributed third-party infrastructure. You pass it an awaited `rhino3dm()`
instance, so rhino3dm is needed only if you want `.3dm`.

## The data contract

There are no classes. A curve and a surface are plain objects, and control points
are always `[x, y, z, w]`, homogeneous with the weight last.

```js
// a curve
{ degree: 2, knots: [0,0,0,1,1,2,2,3,3,4,4,4], ctrlPts: [[10,0,0,1], ...] }

// a surface
{ degU: 2, knotsU: [...], degV: 1, knotsV: [...], ctrlNet: [[[10,0,0,1], ...], ...] }
```

`ctrlNet` is indexed `[u][v]`. Everything is JSON-serializable, so you can store
it, send it to a worker or compare it directly.

A curve's domain runs from `knots[0]` to `knots[knots.length - 1]`, which is
usually not `[0, 1]`. A circle from `makeCircle` runs `0..4`, one unit per
quadrant.

## A worked example

```js
import { makeCircle, extrude, curvePoint, surfacePoint } from 'centina';

// a circle of radius 10 in the XY plane
const circle = makeCircle([0, 0, 0], [1, 0, 0], [0, 1, 0], 10);

// evaluate it: the domain runs 0..4
const [x, y, z] = curvePoint(circle, 1);        // quarter of the way round

// sweep it into a cylinder wall 20 tall
const wall = extrude(circle, [0, 0, 1], 20);
const p = surfacePoint(wall, 1, 0.5);           // (u, v) on that surface
```

You can also import a single module:

```js
import { curvePoint } from 'centina/curve.mjs';
```

## Booleans

`solidBoolean(solidA, solidB, operation)` takes two closed solids, each given as
trimmed NURBS faces plus a triangle mesh of them. It returns a closed solid, or
`{ ok: false, reason, place }` saying why it refused and where. Faces closer
together than the document tolerance (0.001 by default, in model units) are
treated as coincident.

## What it does **not** do

- No STEP import or export, and no IGES. The Unreason3D app handles both
  through OpenCascade compiled to WebAssembly, which is not part of Centina.
- No general tolerant modeling or geometry healing. Input is expected to be
  clean. `solidBoolean` does not close gaps wider than the tolerance it is given.
  For an imported solid with looser edges, `sewSolid` with `tolerant: true` sews
  across up to 5 times that tolerance, or as far as a face's `reach` says.
  `mendedOperand(solid, flush)` prepares such a solid for a Boolean; when the
  result carries a `flush` property, pass it as `opts.flush`.
- No non-manifold topology.
- Booleans can refuse a valid pair. Check `ok` before you use the result.
- No single call that fillets a solid. The kernel builds the sections, blend
  surfaces and corner patches; the app trims the neighboring faces and sews the
  result. The torus corner piece needs its two paired rounds to have the same
  radius.
- No face-face blend with hold lines.
- `intersectSurfaces` returns one curve and can miss a cut. Use
  `intersectSurfacesComplete`, which searches for every component and reports
  in `loopSearchProven` whether the search finished.
- No exact SubD evaluation at arbitrary (u, v) next to an extraordinary
  vertex (Stam's method). Limit positions are exact at cage vertices, and
  regular faces convert to exact patches. Around extraordinary vertices,
  `subdToPatches` covers the rest with approximate cap patches if you pass
  `cap: true`, and otherwise reports it as uncovered.
- No sketch or geometric constraint solver.

## Bad arguments

Curve and surface evaluation, and many of the functions built on them, refuse a
malformed argument by name:

```js
curvePoint({}, 0.5)
// curvePoint: the curve has no usable knot vector — expected { degree, knots, ctrlPts }

curvePoint(circle, 99)
// curvePoint: u = 99 is outside the curve's domain [0, 4] — a NURBS curve is not
// defined there, and evaluating anyway returns a plausible-looking point that means nothing
```

Not every function does this yet. Some still throw a plain `TypeError` when
handed `null` or the wrong shape.

## Tests

```
npm install
npm test
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the details.

## The app

Unreason3D is a NURBS modeler that runs in the browser with no build step.
`kernel/` is the source of truth for its geometry. The app imports some modules
and carries inline copies of others.

## License

MIT, see [LICENSE](LICENSE). Names are covered separately in
[TRADEMARK.md](TRADEMARK.md), which leaves the command vocabulary free to use.
