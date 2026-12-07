# Miplands

<p align="center">
  <img src="public/og.jpg" alt="Miplands" width="760" />
</p>

Miplands is a WebGPU voxel sandbox. Dig a channel from a lake, carve a tunnel under it, or glide across the mountains to see your edits from a distance. The terrain, water and renderer run in the browser with [TypeGPU](https://docs.swmansion.com/TypeGPU/) and [TypeGPU Kit](https://docs.swmansion.com/typegpu-kit/).

[Play Miplands](https://miplands.vercel.app)

## Run locally

Use Node.js 22.12 or later and a browser with WebGPU enabled.

```sh
npm ci
npm run dev
```

The project installs `tsover` as its TypeScript compiler so vector expressions such as `a * b` typecheck inside GPU functions.

## Controls

Click the canvas to capture the pointer. Press `Esc` for settings, `H` for the full controls or `P` to hide the HUD. Touch devices have on-screen controls.

| Action | Desktop input |
| --- | --- |
| Move | Use WASD. Hold Shift or double-tap W to sprint. Space jumps or swims up. |
| Glide | Press Space while falling to open your wings, or again to fold them. Dive to gain speed, climb to trade speed for height, hold Shift to stoop, or hold S to flare and brake. |
| Fly | Press F to toggle flight. Space rises, Shift descends, Alt boosts, and `-` / `=` adjust speed. |
| Build | Left-click to dig and right-click to place. Select a block with 1–9 or the wheel, switch between Land and Studio palettes with C, or pick the block under the crosshair with Q or middle-click. |
| Sculpt | Tab switches between blocks and brushes. Select a brush with 1–5 or cycle with X. Left and right clicks use the actions shown for that brush. The wheel or `,` / `.` adjusts radius. Hold Shift to adjust strength. Z undoes a land stroke and Shift+Z redoes it. |
| Move water | R selects the water brush. Left-click to drain or right-click to pour. Press R again for the basin fill tool. |
| Use charges | Hold G and release to throw farther, press B to plant a charge, or M to throw a large charge. |
| Change the hour | Press T to cycle time-of-day presets. |

## Source guide

Start with [the scene](src/app/scene.ts) for the frame loop and [the browser entry point](src/index.ts) for input and device sessions. The [design notes](DESIGN.md) explain how edits survive terrain streaming, how water crosses simulation boundaries, and which rendering passes depend on each other.

| Directory | Contents |
| --- | --- |
| [world](src/world/) | Terrain and biome generation, tree recipes, block kinds and the brick edit store |
| [terrain](src/terrain/) | Clipmap and volume streaming, edit propagation, horizon shading, sun shadows and voxel GI |
| [water](src/water/) | Finite-volume solver, far tiles, interval storage, surface optics and waterfalls |
| [render](src/render/) | Face meshing and shading, vegetation, atmosphere, clouds and temporal antialiasing |
| [effects](src/effects/) | Sculpted torches, blast craters, shockwaves, voxel smoke and particles |
| [sim](src/sim/) | Player movement, collision, wind and wildlife |
| [tools](src/tools/) | Sculpting and water brushes, basin search and brush previews |
| [app](src/app/) | Scene composition, gameplay actions, HUD, loading, recording and device recovery |

## Tests and captures

```sh
npm run typecheck
npm run test:unit    # CPU tests, including shader checks
VITE_PHONE=1 npx vitest run --project unit tests/shaders.test.ts tests/frames.test.ts  # the same checks as a phone
npm test             # CPU tests and headless WebGPU tests
npm run test:visual  # rendered regressions
npm run build
```

The GPU tests and captures use Dawn through the `webgpu` package. They need a Metal, Vulkan or DX12 driver. A software Vulkan driver such as lavapipe also works on Linux.

`npm run shots` writes gallery stills to `shots/generated/gallery/`. For a smaller capture, run `ONLY=forest-edge,stilts-wide WIDTH=1280 npm run shots`. Use `SPOTS='x,z,yaw,pitch,lift,hour'` for a custom camera or `SEEDED=1` for repeatable randomness and terrain budgets. Run other probes by filename under `tests/shots/`.

## Developer controls

Open the demo with `?dev` to expose `window.miplands` and enable debugging. The setting persists until you visit with `?dev=0`. Combine flags with `&`, as in `?dev&stats`.

- `stats` shows frame and world diagnostics. Add `wheel` to inspect input deltas.
- `quality=low|medium|high|max`, `gi=standard|multi`, `view=1|1.5|2` and `water=1|2|4` override graphics settings. `at=x,y,z,yaw,pitch` sets the starting camera.
- `profile=2560x1440` opens the GPU debug panel and exposes `window.miplandsDebug` and `window.miplandsTime()`.
- Use `[` / `]` to change the clock speed, J to hold the hour and N to pause water. L tints levels of detail, U changes draw scale and V toggles temporal antialiasing.
- Press O to start recording and press it again to save. Replay a saved recording with `SESSION=/path/to/recording.json AT=2,5 npx vitest run --project shots tests/shots/replay.shot.ts`.

## Art and license

Run `python3 tools/art.py` from the repository root to bake the block textures in `art/bracken/` into `public/blocks.png`. The source tile, font and logo scripts live in [tools](tools/) and use Pillow, NumPy and FontTools. The loading screen artwork is in [public/harbour](public/harbour/).

Miplands and its original Bracken Cut pixel font use the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for other code and artwork credits.
