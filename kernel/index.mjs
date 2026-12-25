// Centina: the public surface of the kernel.
//
// Every module under `kernel/` is re-exported here, so `import { ... } from
// "centina"` reaches the whole kernel. Individual modules are also importable
// directly — `import { curvePoint } from "centina/curve.mjs"` — which is how
// you take one routine without pulling in the rest.
//
// The list is complete by contract: a check asserts that every `kernel/*.mjs`
// is reachable from here and fails when one is not.
//
// Three names collide across modules, and an ambiguous `export *` drops such a
// name silently rather than erroring. They are re-exported explicitly under
// qualified names below, and the bare names are not exported: a bare
// `mergeFaces` would have to mean one of two unrelated things.

export * from './arrangement.mjs';
export * from './basis.mjs';
export * from './blend.mjs';
export * from './blendsrf.mjs';
export * from './boolean.mjs';
export * from './booleansew.mjs';
export * from './brep.mjs';
export * from './brepbuild.mjs';
export * from './brepfit.mjs';
export * from './breprecord.mjs';
export * from './cage.mjs';
export * from './classify.mjs';
export * from './clipmesh.mjs';
export * from './conform.mjs';
export * from './coons.mjs';
export * from './cornerblend.mjs';
export * from './curvature.mjs';
export * from './curve.mjs';
export * from './curvecurve.mjs';
export * from './curvegen.mjs';
export * from './curveonsurface.mjs';
export * from './curvesplit.mjs';
export * from './curvesurface.mjs';
export * from './extend.mjs';
export * from './faceflux.mjs';
export * from './facesplit.mjs';
export * from './fair.mjs';
export * from './fairfit.mjs';
export * from './fairlimit.mjs';
export * from './falloff.mjs';
export * from './fiber.mjs';
export * from './field.mjs';
export * from './fillet.mjs';
export * from './fitcurve.mjs';
export * from './flatten.mjs';
export * from './flipseam.mjs';
export * from './interpolate.mjs';
export * from './infill.mjs';
export * from './isocurve.mjs';
export * from './lightformer.mjs';
export * from './knots.mjs';
export * from './loft.mjs';
export * from './make2d.mjs';
export * from './marchingsquares.mjs';
export * from './massprops.mjs';
export * from './continuity.mjs';
export * from './matchedge.mjs';
export * from './noise.mjs';
export * from './offset.mjs';
export * from './offsetfit.mjs';
export * from './offsetcurve.mjs';
export * from './offsetrevolve.mjs';
export * from './patch.mjs';
export * from './pointedit.mjs';
export * from './primitives.mjs';
export * from './project.mjs';
export * from './pushpull.mjs';
export * from './removehole.mjs';
export * from './refit.mjs';
export * from './seam.mjs';
export * from './selfintersect.mjs';
export * from './sensitivity.mjs';
export * from './simplify.mjs';
export * from './solidbool.mjs';
export * from './modelframe.mjs';
export * from './solidcut.mjs';
export * from './solidsweep.mjs';
export * from './split.mjs';
export * from './splitfeatures.mjs';
export * from './ssi.mjs';
export * from './ssicells.mjs';
export * from './subd.mjs';
export * from './subdconvert.mjs';
export * from './subdedit.mjs';
export * from './subdlimit.mjs';
export * from './subdmatch.mjs';
export * from './subdnetwork.mjs';
export * from './subdpipe.mjs';
export * from './pipesection.mjs';
export * from './veins.mjs';
export * from './railrevolve.mjs';
export * from './selfcollision.mjs';
export * from './curvemerge.mjs';
export * from './subdprimitives.mjs';
export * from './subdradial.mjs';
export * from './subdreflect.mjs';
export * from './subdselect.mjs';
export * from './subdsimplify.mjs';
export * from './surface.mjs';
export * from './surfaceknots.mjs';
export * from './sweep.mjs';
export * from './tangentpatch.mjs';
export * from './tessellate.mjs';
export * from './text.mjs';
export * from './transform.mjs';
export * from './trim.mjs';
export * from './trimfit.mjs';
export * from './trimtess.mjs';
export * from './undoring.mjs';
export * from './varradius.mjs';
export * from './bvh.mjs';
export * from './rendrepack.mjs';
export * from './agx.mjs';
export * from './envmap.mjs';
export * from './envpack.mjs';
export * from './envrecipes.mjs';
export * from './puff.mjs';
export * from './puffgridcap.mjs';
export * from './puffoutline.mjs';
export * from './puffspine.mjs';
export * from './solidwrap.mjs';
export * from './blobcurve.mjs';
export * from './spine.mjs';
export * from './vec3.mjs';
export * from './wave.mjs';
export * from './ecolabel.mjs';
export * from './holdmeasure.mjs';
export * from './lattice.mjs';
export * from './detmath.mjs';
export * from './exchange.mjs';
export * from './cdt2d.mjs';
export * from './brepmesh.mjs';
export * from './cagefeatures.mjs';
export * from './exactbounds.mjs';
export * from './torus-corner.mjs';
export * from './g2corner.mjs';

// The three disambiguations. Import the module directly for the bare name.
export { mergeFaces as mergeArrangementFaces } from './arrangement.mjs';
export { mergeFaces as mergeSubDFaces } from './subdedit.mjs';
export { hash01 as hashCurveGen01 } from './curvegen.mjs';
export { hash01 as hashTessellate01 } from './tessellate.mjs';
export { smoothstep as smoothstepCage } from './cage.mjs';
export { smoothstep as smoothstepLightformer } from './lightformer.mjs';

export * from './xpbd.mjs';
export * from './dynamicbond.mjs';
// curve.mjs takes a curve, lattice.mjs takes (knots, degree, count).
export { grevilleAbscissae } from './curve.mjs';
export { grevilleAbscissae as latticeGrevilleAbscissae } from './lattice.mjs';

// Architecture: walls, roofs, courses, openings, mitred runs, miter joins, terrain; elevation grids from files.
export * from './house.mjs';
export * from './geotiff.mjs';

// Shell and cap on any closed body; planar cap detection.
export * from './planarcaps.mjs';
export * from './solidshell.mjs';
