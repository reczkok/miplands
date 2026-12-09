<p align="center">
  <img src="docs/media/logo.png" alt="Miplands" width="411" />
</p>

<p align="center">
  <img src="docs/media/flythrough.webp" alt="Golden-hour flythrough over Miplands voxel valleys and clouds" width="780" />
</p>

<p align="center">
  <a href="https://miplands.vercel.app"><strong>Live Demo</strong></a> &middot;
  <a href="DESIGN.md">Design Notes</a> &middot;
  <a href="#controls">Controls</a> &middot;
  <a href="#run-locally">Run Locally</a>
</p>

Miplands is a WebGPU voxel sandbox and tech demo built in TypeScript with [TypeGPU](https://docs.swmansion.com/TypeGPU/) and [TypeGPU Kit](https://docs.swmansion.com/typegpu-kit/). Editable clipmap terrain, finite-volume water, volumetric atmosphere and voxel GI all run on the GPU in desktop and mobile browsers.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/water-mobile.webp" alt="Finite-volume GPU water and waterfalls running on a phone" width="100%" />
      <br />
      <sub><b>GPU water on mobile WebGPU.</b> Finite-volume flow through carved channels and tunnels, waterfalls and touch controls.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/lighting.webp" alt="Point-lit torches, stained glass, brushed metals and coloured voxel GI" width="100%" />
      <br />
      <sub><b>Lighting, glass and voxel GI.</b> Point-lit torches, brushed metals, tinted stained glass and <code>128³</code> multi-bounce GI.</sub>
    </td>
  </tr>
</table>

## Highlights

<dl>
  <dt>Editable clipmap terrain</dt>
  <dd>A <code>128³</code> editable voxel volume surrounded by eight GPU clipmap rings out to ~15 km. Brick-stored edits aggregate into solid bands across coarser levels, keeping tunnels, arches and craters intact at distance.</dd>

  <dt>Finite-volume GPU water</dt>
  <dd>A finite-volume solver simulates stacked water layers over terrain, under overhangs and off ledges as waterfalls. Outside the active window, awake <code>16×16</code> tiles keep distant water moving on the GPU.</dd>

  <dt>Atmosphere, clouds and voxel GI</dt>
  <dd>Volumetric froxel scattering, three sun shadow cascades and a drifting 3D voxel cloud field that parts round blast plumes. An optional <code>128³</code> multi-bounce voxel GI grid propagates sky, torchlight and coloured tint through stained glass.</dd>

  <dt>GPU editing tools</dt>
  <dd>Single-voxel edits, terrain brushes, water pour, basin fill and blast charges all write into the same brick store and water field. Brush previews run on the GPU against scene depth, and terrain strokes support undo and redo.</dd>

  <dt>Single-submission WebGPU pipeline</dt>
  <dd>Terrain streaming, water, indirect face culling, reversed-Z shading, TAA and bloom record into one command buffer per frame, with a phone tier that uses a smaller froxel grid, smaller shadow maps and standard GI.</dd>
</dl>

## Run locally

```sh
npm ci
npm run dev
```

> [!NOTE]
> Requires Node.js 22.12 or later and a browser with WebGPU enabled. The project installs `tsover` as its TypeScript compiler so vector expressions such as `a * b` typecheck inside GPU functions.

## Controls

Click the canvas to capture the pointer. Press <kbd>Esc</kbd> for settings, <kbd>H</kbd> for the full controls or <kbd>P</kbd> to hide the HUD. Touch devices have on-screen controls.

| Action | Desktop input |
| --- | --- |
| Move | <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd>. Hold <kbd>Shift</kbd> or double-tap <kbd>W</kbd> to sprint. <kbd>Space</kbd> jumps or swims up. |
| Glide | Press <kbd>Space</kbd> while falling to open your wings, or again to fold them. Dive to gain speed, climb to trade speed for height, hold <kbd>Shift</kbd> to stoop, or hold <kbd>S</kbd> to flare and brake. |
| Fly | <kbd>F</kbd> toggles flight. <kbd>Space</kbd> rises, <kbd>Shift</kbd> descends, <kbd>Alt</kbd> boosts, and <kbd>-</kbd> / <kbd>=</kbd> adjust speed. |
| Build | Left-click to dig and right-click to place. Select a block with <kbd>1</kbd>–<kbd>9</kbd> or the wheel, switch between Land and Studio palettes with <kbd>C</kbd> (<kbd>Shift</kbd>+<kbd>C</kbd> cycles stained-glass tints and metal finishes), or pick under the crosshair with <kbd>Q</kbd> or middle-click. |
| Sculpt | <kbd>Tab</kbd> switches between blocks and brushes. Pick a brush with <kbd>1</kbd>–<kbd>5</kbd> or cycle with <kbd>X</kbd>. The wheel or <kbd>,</kbd> / <kbd>.</kbd> adjusts radius; hold <kbd>Shift</kbd> for strength. <kbd>Z</kbd> undoes a stroke and <kbd>Shift</kbd>+<kbd>Z</kbd> redoes it. |
| Move water | <kbd>R</kbd> selects the water brush (left-click drains, right-click pours). Press <kbd>R</kbd> again for the basin fill tool. |
| Charges | Hold <kbd>G</kbd> and release to throw farther, <kbd>B</kbd> to plant a charge, or <kbd>M</kbd> to throw a large charge. |
| Time of day | <kbd>T</kbd> cycles time-of-day presets. |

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

<details>
<summary><code>?dev</code> query flags, GPU profiler, debug hotkeys and session replay</summary>

Open the demo with `?dev` to expose `window.miplands` and enable debugging. The setting persists until you visit with `?dev=0`. Combine flags with `&`, as in `?dev&stats`.

- `stats` shows frame and world diagnostics. Add `wheel` to inspect input deltas. `?photo` starts with the HUD hidden (and works without `?dev`).
- `quality=low|medium|high|max`, `gi=standard|multi`, `view=1|1.5|2` and `water=1|2|4` override graphics settings. `at=x,y,z[,yaw,pitch]` sets the starting camera and enables flight.
- `profile=2560x1440` opens the GPU debug panel and exposes `window.miplandsDebug` and `window.miplandsTime()`.
- <kbd>[</kbd> / <kbd>]</kbd> halve or double clock speed (up to 64×), <kbd>J</kbd> holds the hour and <kbd>N</kbd> pauses water. <kbd>L</kbd> tints levels of detail, <kbd>U</kbd> changes draw scale and <kbd>V</kbd> toggles temporal antialiasing.
- Press <kbd>O</kbd> to start recording and press it again to save. Replay a saved recording with `SESSION=/path/to/recording.json AT=2,5 npx vitest run --project shots tests/shots/replay.shot.ts`.

</details>

## Art and license

Block textures and face manifests live in [art/bracken](art/bracken/) alongside the packed atlas in `public/blocks.png`, the Bracken Cut font in `public/bracken-cut.woff` and the loading screen artwork in [public/harbour](public/harbour/).

Miplands and its original Bracken Cut pixel font use the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for other code and artwork credits.

## Miplands is created by Software Mansion

<p>
  <a href="https://swmansion.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/media/swmansion-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="docs/media/swmansion-light.svg" />
      <img alt="Software Mansion" src="docs/media/swmansion-light.svg" width="150" />
    </picture>
  </a>
</p>

Have a graphics, WebGPU or ambitious product idea you would like to build together? Feel free to reach out to work with me or other engineers at Software Mansion on full builds or consulting.

Since 2012 [Software Mansion](https://swmansion.com) is a software agency with experience in building web and mobile apps. We are Core React Native Contributors and experts in dealing with all kinds of React Native issues. We can help you build your next dream product: [Hire us](https://swmansion.com/contact/projects?utm_source=miplands&utm_medium=readme).
