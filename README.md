# Miplands

<p align="center">
  <img src="public/og.jpg" alt="Miplands" width="760" />
</p>

Miplands is a browser-based WebGPU voxel sandbox built with [TypeGPU](https://docs.swmansion.com/TypeGPU/) and [`@typegpu/kit`](https://docs.swmansion.com/typegpu-kit/). Walk, swim, fly, or glide across procedural mountains, forests, canyons, and lakes, sculpt the land with blocks, brushes, and charges, and watch finite-volume water flow and carve across levels of detail.

Live demo: [miplands.vercel.app](https://miplands.vercel.app)

## Highlights

- **Clipmap terrain & editable volume:** A seeded GPU world feeds eight 256×256 clipmaps (`2^k` spacing) around an editable 128³ brick-backed volume with incremental scrolling, overhangs, and cross-LOD edit preservation.
- **Finite-volume GPU water:** Shallow-water flow runs at 1/60 s in the player window and spills into 512 awake 16×16 far tiles backed by a GPU page-allocated interval store, with waterfalls, ripples, caustics, reflections, and underwater shafts.
- **Procedural trees with carrying wood:** Recipe oaks, jungle giants, palms, and spires share placement between editable near voxels and coarse ring boxes, with baked carrying wood so distant crowns stay supported without floating.
- **Atmosphere & volumetric clouds:** View-aligned 152-slice volumetric haze and shafts, per-pixel low mist, a drifting high cloud sheet, and GPU-grown heaped voxel clouds rendered via indirect GPU culling.
- **Single-submission WebGPU frame:** Reversed-Z depth, nearest-depth dithered LOD hand-off, three snapped sun shadow cascades, TAA upscale, Karis-weighted bloom, adaptive exposure, and automatic WebGPU device-loss recovery.

## Quick start

Requires Node.js 22.12+ and a WebGPU-capable browser (Chrome, Edge, or Safari with WebGPU).

```sh
npm ci
npm run dev
```

Verify and build:

```sh
npm run typecheck
npm run test:unit   # pure CPU unit tests — runs anywhere without a GPU
npm test            # adds headless Dawn GPU tests (Metal / Vulkan / DX12)
npm run build
```

`typescript` is aliased to `npm:tsover@6.0.2`, a TypeScript build that types the vector operators (`a * b`) in `'use gpu'` functions.

## Architecture

`src/` is organized into eight domains with no runtime import cycles:

| Directory | Responsibility |
| --- | --- |
| `src/world/` | Seeded terrain & biome generation (`land/`), procedural recipe trees (`recipes/`), voxel block kinds (`cells.ts`), brick edit store (`blocks.ts`, `bricks.ts`), and brush rules |
| `src/terrain/` | Clipmap & volume streaming (`terrain.ts`, `core/`), GPU edit derivation and bed laying (`editor/`), horizon shading (`horizon.ts`), and sun shadow cascades (`shadow.ts`) |
| `src/water/` | Finite-volume fluid solver & awake-tile residency (`fluid/`), GPU interval record pools (`pools/`), water surface optics, shoreline & underwater rendering (`water.ts`, `plane.ts`, `surface.ts`, `optics.ts`, `beneath.ts`), waterfalls (`falls.ts`), and caustics |
| `src/render/` | Face meshing, culling & material shading (`faces/`), volumetric heaped clouds & indirect culler (`clouds/`), high cloud sheet (`sheet.ts`), sky & volumetric air (`sky.ts`), grass, foliage, pebbles, and TAA |
| `src/effects/` | Particles, blast craters & shockwaves, falling leaves, motes, plumes, mushroom clouds, and sorted smoke |
| `src/sim/` | Player movement & collision (`player.ts`, `collision.ts`), thermals & wind (`air.ts`), wading stilts, wisps, and birds |
| `src/tools/` | Sculpting & water brushes (`brushes.ts`, `fill-state.ts`, `level-state.ts`), GPU brush ghost preview (`ghost.ts`), basin solver, and block highlight |
| `src/app/` | Scene composition (`scene.ts`), gameplay actions (`actions.ts`), WebGPU device lifecycle & recovery (`gpu.ts`), settings, touch & desktop HUD, loading screen, and session recording (`session.ts`) |

See [DESIGN.md](DESIGN.md) for engineering notes on LOD transitions, water simulation, rendering passes, and budgets.

## Play

Click the canvas to lock the pointer; press `Esc` to release it. `H` opens the controls and `P` hides the HUD. Touch controls activate automatically on touch devices.

| Input | Action |
| --- | --- |
| `W A S D`, `Space`, `Shift` | Move, jump, or swim up; hold `Shift` or double-tap `W` to sprint. Press `Space` while falling to open wings; dive for speed, climb to spend it, and hold `Shift` to stoop. |
| `F`, `-` / `=`, `Alt` | Toggle flight, adjust flight speed, or boost. In flight, `Space` rises and `Shift` descends. |
| Left click, right click, `1`–`9`, wheel | Dig, place, or select a block. |
| `G`, `B`, `M` | Throw a charge, plant a charge, or throw a big charge. |
| `Tab`, `1`–`5`, `X`, `R`, `Z`, `Shift+Z` | Toggle brushes; pick or cycle brushes, switch to the water brush (again for fill), undo or redo a stroke. Left/right mouse acts on the active brush (Sphere carves/adds, Level samples/flattens, Grade shapes a ramp, Water drains/pours, Fill floods a basin). Wheel or `,` / `.` sets radius; `Shift` sets strength. |
| `T` | Cycle time-of-day presets. |
| `[` / `]`, `J`, `N`, `L`, `U`, `V`, `O` | Slow down or speed up time, hold the hour, pause water, tint LODs, toggle draw scale or TAA, or start/stop a session recording (with `?dev`). |

## Tests, captures & developer flags

- `npm test` runs the CPU unit tests and Dawn headless WebGPU correctness suite. The GPU projects (`gpu`, `visual`, `shots`) run on the [`webgpu`](https://www.npmjs.com/package/webgpu) package's `dawn.node`, which needs a working GPU driver: Metal on macOS, Vulkan on Linux (Mesa's lavapipe works without a GPU), or DX12 on Windows. `npm run test:unit` runs the pure-CPU tests alone without Dawn or a GPU. Test files under `tests/` follow four layouts: `tests/*.test.ts` (CPU unit), `tests/*.test.gpu.ts` (Dawn GPU), `tests/*.visual.ts` (rendered regressions), and `tests/shots/*.shot.ts` (targeted gallery, benchmark, and probe scripts — pass a specific file rather than running `--project shots` unfiltered).
- `npm run test:visual` runs the opt-in rendered visual regression suite.
- `npm run shots` captures gallery stills under `shots/generated/gallery/`. Select views with `ONLY=forest-edge,stilts-wide`, set width with `WIDTH=1280`, or frame a custom spot with `SPOTS='x,z,yaw,pitch,lift,hour'`. `SEEDED=1` fixes randomness and terrain budget timing.

In the browser, `?dev` enables developer mode (persisted until `?dev=0`), exposing `window.miplands` and unlocking:

- `?stats` — frame and world diagnostics readout (`?wheel` adds wheel/trackpad deltas)
- `?quality=low|medium|high|max`, `?view=1|1.5|2`, `?water=1|2|4`, `?at=x,y,z,yaw,pitch`
- `?profile=2560x1440` — opens the GPU debug panel and also exposes `window.miplandsDebug` and `window.miplandsTime()`
- Session replay: `SESSION=/path/to/recording.json AT=2,5 npx vitest run --project shots tests/shots/replay.shot.ts`

## Assets & credits

- Block face textures in `art/bracken/` bake into `public/blocks.png` via `python3 tools/art.py`. To regenerate the sources, run `tools/draw-tiles.py`, `tools/bracken-fields.py`, and `tools/bracken-props.py`; `tools/bracken-proofs.py` lays every block's faces out for review, `tools/texels.py` holds the pigments and marks they share, `tools/bracken_font.py` cuts the HUD font's extra marks into `public/bracken-cut.woff`, `tools/brand.py` generates `public/logo.png`, the app icons, and the favicon, and `public/harbour/` holds the loading-screen diorama art. The scripts need Python 3 with Pillow, NumPy, and FontTools (`pip install pillow numpy fonttools`) and run from the repository root.
- **Bracken Cut** (`art/bracken-cut.woff`, `public/bracken-cut.woff`) is an original pixel font created for Miplands and licensed under the repository's [MIT License](LICENSE).
- Third-party code and artwork notices (including Software Mansion's `@typegpu/kit` adaptations and badge) are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

[MIT](LICENSE) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party attributions and notices.
