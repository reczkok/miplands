# Loam

Loam is a desktop WebGPU voxel sandbox built with `@typegpu/kit`. Walk, fly or glide through
woods and mountains, dig and build, and change where water and lava flow.

```sh
npm ci
npm run dev
npm run typecheck
npm test
npm run build
```

## Play

Click the picture to take the mouse. Press Esc to release it. H opens the controls and P hides
the HUD.

| Input | Action |
| --- | --- |
| WASD, Space | Move, jump or swim up. Press Space in a fall to open wings. Dive for speed, climb to spend it and hold Shift to stoop. |
| F, - and =, Alt | Toggle flight, change its speed or fly faster. In flight, Space rises and Shift descends. |
| Left click, right click, 1–9, wheel | Dig, place or select a block. |
| G, B, M | Throw a bomb, plant a bomb or throw a big bomb. |
| Tab, 1–5, X, R, Z, Shift+Z | Toggle brushes; with brushes on, pick a brush by its number or its tile in the bar, cycle the brush, take the water brush (again: fill), undo or redo a land stroke. A sphere adds the block picked before. Hold a mouse button to paint: the left takes away and the right adds, as with blocks. The wheel or , and . set radius; Shift with them sets strength. By touch, More → Smaller, Bigger and Strength. |
| T, J, N | Jump to the next lighting preset, hold the hour or stop water. |
| L, U, V, O | Tint LODs, toggle draw scale or TAA, or start and stop a session recording. |

## Checks and captures

`npm test` runs the ordinary CPU and Dawn correctness suite. `npm run test:visual` runs the
opt-in rendered checks. `npm run shots` captures the gallery under `shots/generated/gallery/`.
`ONLY=forest-edge,stilts-wide` selects gallery views, `WIDTH=1280` sets output size, and
`SPOTS='x,z,yaw,pitch,lift,hour'` frames a custom view. `SEEDED=1` fixes the harness random
sequence and terrain budget clock for repeatable captures.

Run focused diagnostics with `npx vitest run --project shots tests/fly.shot.ts`. `OUT` for fly,
grain and crown captures names a subdirectory under `shots/generated/`.

The Dawn bench appends labelled results to the tracked `shots/benchcost.txt` ledger. Add each timing hold’s `gpu-lock stamp` to that ledger.

## Debug and replay

`?dev` turns on the developer switch, which this browser keeps until `?dev=0`; a DEV chip shows while it is on. Every flag below, the debug keys (`O` record, `[` `]` time speed, `J`, `N`, `U`, `V`, `L`), the compile list and `window.loam` need it, and a flag without it is ignored: `?dev&profile`, `?dev&gpu=lean`, `?dev&at=…`.

Use `?stats` for the readout; `window.loam` holds the stage. `?wheel` adds the last wheel event to the readout, read as a mouse or a trackpad, with its raw deltas. Add `?quality=low`, `medium` or
`max` to choose a graphics preset.
`?profile=2560x1440` opens the GPU debug panel and exposes `loamTime()`. In Vite dev, run
`(await import('/tests/perf.page.ts')).bench(window.loam.scene, window.loamDebug)` for the
page bench. It sets the scene to 1.5× upscale. See `DESIGN.md` for the timing protocol.

To replay a current O recording offscreen, run
`SESSION=/absolute/path/recording.json AT=2,5 npx vitest run --project shots tests/replay.shot.ts`.
For page replay, open the recording's scene query with `dev` on and give
`(await import('/tests/replay.page.ts')).start` a served recording URL, capture times, a POST sink
and a tag. Pass an empty capture list for playback alone. The sink is supplied by the caller.

## Assets and history

- The 32×32 block faces in `art/bracken/` bake into `public/blocks.png` with `python3 tools/art.py`. To redraw the sources, run `tools/draw-tiles.py`, `tools/bracken-fields.py` and `tools/bracken-props.py` in that order with Python, Pillow and NumPy. `python3 tools/bracken-proofs.py <directory>` writes a native and 4× contact sheet.
- The CC0 font is Kenney Future Narrow. [Kenney Fonts](https://kenney.nl/assets/kenney-fonts)

The design notes explain the current game. [Current design](DESIGN.md)

The repository log collects one entry per round. [Round log](LOG.md)
