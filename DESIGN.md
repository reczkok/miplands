# Miplands design notes

## Streaming editable terrain

The player stands in an editable 128³ voxel volume. Eight clipmaps extend the view beyond it. At 1× view distance, each map covers 256×256 columns. Level `k` samples every `2 ** k` cells and scrolls in steps of 16 of its own columns. The maps grow with view distance. The voxel volume stays the same size.

The GPU generates the volume. The CPU keeps a mirror for collision and ray traversal, so a dig, placement or brush stroke can identify the face the ray entered. Each readback carries its original corner and floor because the volume may move before it arrives. The floor follows the player with hysteresis.

Block edits live in bricks. Level 0 keeps a copy of the shaped terrain and the volume keeps its generated cells before edits. Reapplying edits to that base preserves the air beneath a placed block. A horizontal scroll reuses the overlap and rebuilds the exposed strip and affected edges. A floor change or forced move rebuilds the whole volume.

Coarser levels combine edited columns into solid bands and aggregate heights. Half coverage determines which bands survive. Smaller changes can still lower the top through their combined depth or raise it to the tallest addition. Keeping the bands lets a bridge and its opening survive at the same level. Evicted runs can be derived again from the edits.

The volume hands off to the first ring between 40 and 50 cells from the eye, measured along the largest axis offset. Ring distance combines square horizontal reach with height, so climbing also reduces detail. At 1× view distance, adjacent rings overlap for 18 columns starting 96 finer-level columns out. Both distances scale with the view setting. The finer surface morphs toward the coarser one. A nearest-depth pass and a shared screen-space dither decide which surface owns each pixel. The colour pass uses the same corner positions and tests for equal depth.

## Trees

A tree recipe supplies both editable voxels and the boxes used in the rings. The finest four rings draw tree faces separately. Farther away, the terrain surface includes canopy height. Near the player, fine twigs can disappear while the trunk and supporting branches remain. From ring 2 onward, non-palm trees keep just enough wood to connect unsupported leaf masses to the trunk. Palm fronds retain their chain. Fine tree faces can sink up to 0.03 level cells to resolve coplanar surfaces.

Under a closed canopy, local sunlight determines leaf lighting. Less light reaches the underside of the crown, ground bounce weakens with sky visibility, and the daytime exposure key falls to 40% of its open-sky value.

## Atmosphere

The air volume has 152 depth slices on desktop and 80 on phones. Logarithmic spacing from 2 to 16,000 cells gives nearby shafts more detail. Jitter turns hard slice boundaries into grain that the temporal resolve can smooth over several frames. Haze continues analytically past the last slice. The farthest terrain fades into the sky between 11,800 and 14,800 horizontal cells, before the edge of its map can become visible. Low mist integrates along each pixel's ray to avoid visible bands in the foreground.

The high cloud sheet shares a baked field across the sky, shadows and reflections. Lower clouds grow in a drifting 3D voxel field. Two coarser levels of columns continue beyond the near cubes. The GPU culls both representations into indirect draw lists.

## Water

The finite-volume solver advances in 1/60-second ticks, divided into substeps by the Water setting. The moving window around the player resolves water on the ground and in open intervals under roofs or above shelves. Water outside the window can keep flowing in awake 16×16 tiles. Their capacity is `512 × WATER`. A GPU page allocator stores water intervals beyond the active simulation.

The window and awake tiles calculate flow, limit what each interval can accept, then move water. They follow this sequence on both sides of their shared boundary. During a handoff, the sender holds mass and flow until the receiving bed is ready. Both solvers use the rate at which adjacent surfaces separate to predict their height difference `TAU` seconds ahead. This damps short waves in deep water while allowing rapid inflow.

The packed waterline feeds the pool, shelf and sea passes. Waterfalls also draw depth and translucent bodies in the airborne pass. On the CPU, wading stilts look for homes in water 0.5–2.05 cells deep and seek shallows again when the bed rises.

## Rendering a frame

The browser host records one command buffer per frame.

1. Update terrain, water, visible face lists and lighting.
2. Draw nearest depth and opaque colour with reversed Z. Zero marks a clear pixel. The near plane follows terrain clearance, and near materials compute derivatives in eye-relative coordinates to preserve precision.
3. Draw water boxes, composite water and write surface depth. The `aloft` pass then draws waterfalls, optical glass (when placed) and airborne particles against that depth.
4. Resolve the composited scene with temporal antialiasing (TAA), apply bloom and exposure, and draw the final image and overlays.

Plain ring face pipelines omit the run-list and lake searches needed near edited spans and water. Ground faces enter the lists before trees, so dense vegetation yields capacity first. Architectural clear and stained glass route into a dedicated indirect face list and render in two passes: Beer–Lambert multiplicative tint followed by additive Fresnel reflection.

Three sun shadow cascades keep their snapped bounds and matrices until redrawn. In steady light, one static layer updates per frame. A change in sun direction can update layers immediately. Nearby moving bodies use a separate layer. The horizon trace also retains the origin of its last update for each level. After a refill it can defer the trace unless the level moves again.

Inside the editable volume, a 64×64×32 shelter field stores open sky visibility, foliage cover, single-bounce daylight bounce and rock enclosure. Enabling Multi-bounce GI (`gi=multi`) activates two ping-ponged 128³ `rgba16float` radiance fields updated by a 7-point Jacobi solver, stepping once per frame in steady state and bursting on edits, volume scrolls or sun changes while keeping sealed rooms isolated. The terrain shader keeps one fixed layout whether multi-bounce GI is active or off, binding 1×1×1 placeholders on phones and lean setups.

## Quality and resource budgets

| Preset | Nominal draw scale per side | Detail |
| --- | --- | --- |
| Max | ¾ | All tree detail and falling leaves |
| High | ⅔ | All tree detail and falling leaves |
| Medium | ⅔ | Omits fine twigs and falling leaves; lowers draw scale during fast flight |
| Low | ½ | Also omits low clouds |

The base draw size targets a 2560×1440 pixel budget with a per-side scale floor of `1 / max(1.5, upscale)`. TAA resolves up to 1.5× per side and the final pass handles the remaining scale.

[Startup](src/app/loading.ts) negotiates the view distance and water capacity with the adapter before importing the scene. The terrain, water and rendering modules capture these settings in buffer sizes and shader constants. Changing map sizes or far-tile capacity requires a reload. Water substeps can change immediately. [Compilation rows](src/app/rows.ts) schedule background pipeline compilation.

Terrain stamps can use a tenth of the frame interval, capped at 8 ms. The minimum budget is 1.5 ms, rising to 4 ms while carving a large crater or holding a brush stroke. Water reserves capacity for admitted edits so new requests cannot displace work already in progress.

## Module boundaries

Player movement and collision run on the CPU. Walking, swimming, flying and gliding update the same player state that streaming, aiming and recording read. The device-session state machine also runs without a browser. It accepts events tagged with a device generation so late notifications from a lost device cannot stop its replacement.

The TAA module depends only on TypeGPU and TypeGPU Kit. It takes its inputs from the caller. See [the TAA implementation](src/render/taa.ts).

## Testing and profiling

`npm run test:unit` exercises the CPU simulation and state machines, records GPU commands, and checks generated WGSL. Steady-frame tests warm the staging rings and particle bursts before checking for GPU allocations and extra submissions. The shader tests catch two patterns that have caused Safari compilation failures. One uses `atomicCompareExchangeWeak`. The other binds a lone `vec3f` as a uniform, directly or inside a struct. With `VITE_PHONE=1` the shader and steady-frame tests build the phone variants, with standard GI, a smaller froxel grid and smaller shadow maps. CI runs both.

`npm test` also runs the Dawn GPU correctness suite. `npm run test:visual` renders scenes to check coverage, crowns, water seams and motion, among other regressions.

For per-pass GPU timestamps, open `?dev&profile=2560x1440` and call `window.miplandsTime()`. The Dawn flight benchmark measures CPU frame-recording time and wall time through queue completion.

```sh
QUALITY=medium PATHS=held PASSES=1 npx vitest run --project shots tests/shots/flightcost.shot.ts
```
