# Contributing to Centina

Contributions are MIT licensed, like the rest of the project. There is no CLA.

Fork, commit and open a pull request. This is the kernel of a teaching tool with
a particular direction, so a good change may still be declined as out of scope.
Keeping it in your own fork is fine.

## Running the tests

```
npm install     # one devDependency: rhino3dm, for the .3dm tests
npm test
```

Run it from the repository root. Allow several minutes. `node --test test/` does
not work on Node 22 or later, which reads arguments as files and globs; use
`npm test` or `node --test 'test/*.test.mjs'`.

## The data contract

The [README](README.md#the-data-contract) gives the shapes. A change that adds a
class, a wrapper type or a non-serializable field changes the contract, so say so
in the pull request.

Do not assume a curve's domain is `[0, 1]`. Code that does can pass its own tests
and fail on a circle.

## `kernel/` is clean-room

- Everything under `kernel/` is hand-derived from published research and cited
  per function. Do not paste, port or transcribe code from another geometry
  kernel into it: not OpenNURBS, not OCCT, not a GPL project, not decompiled
  code. If a routine needs a source, name it.
- `io3dm.mjs` stays at the repository root, outside that boundary, because it
  converts to and from rhino3dm/OpenNURBS's representation. It takes a
  `rhino3dm()` instance as an argument and imports nothing from it, which is why
  the package has no runtime dependencies. Keep both as they are.
- A pull request that replaces the kernel with a wrapper around a mature C++
  kernel will not be merged. Writing the geometry from the literature is the
  point of the project.

## Third-party code

`vendor/rhino3dm/` holds McNeel's openNURBS binding under its own MIT license,
built locally with small binding patches. `vendor/rhino3dm/NOTICE.txt` carries
its notice and those of everything compiled into the build (openNURBS, zlib,
libuuid, Draco, Emscripten and musl). That notice travels with any copy you
distribute.

## Names

The MIT license says nothing about names. [TRADEMARK.md](TRADEMARK.md) does.
