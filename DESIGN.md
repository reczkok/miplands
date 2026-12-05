# Miplands design notes

Architecture and engineering notes for Miplands.

## Terrain and rings

- A seeded GPU world feeds eight 256×256 clipmaps and a 128³ editable volume. Level `k` samples
  columns `2 ** k` cells apart and moves in steps of 16 of its own columns. The volume's floor
  follows the player with hysteresis and is capped below the highest land it holds. The CPU
  adopts generated cells at the corner and floor captured with the readback. Collision needs that
  mirror, and the shared CPU ray traversal gives digs, placements, and brushes the exact entry face.
- Keep level 0's shaped base and the volume's generated cells before applying bricks. Otherwise
  a refill can turn air cells under a placed block into solid ground. Scroll the overlapping
  cells and regenerate the new strip and the bordering edges whose neighbours changed. Forced
  moves and new floors fill the volume whole.
- Coarse edits preserve openings and aggregate heights. Half coverage governs the solid bands
  in coarse run lists and the mean of edited tops. Smaller edits can still lower a column that
  sinks enough in aggregate or raise it to the tallest addition. These rules let a crater, a bridge,
  and the hole underneath survive at the appropriate scales. Scrolled maps keep their edited
  contents through rebuilds, including when run slots are evicted and the edits must be derived again.
- Rings use square horizontal reach combined with vertical distance, so a climb trades detail
  inside each square map. The volume uses the largest of the three axis offsets and hands over
  at 40–50 cells. Rings start their fade at 96 cells of the finer level over another 18 cells.
- Fading land morphs toward the coarser shape. A nearest-depth pass and a screen-space dither
  give both sides a shared decision point. Clear and fading drawings share invariant corner
  positions, and the colour pass matches the kept depth.

## Trees and carrying

- Recipe trees share placement between editable near cells and ring boxes. The finest four
  rings also have separate tree faces, including grove fir and birch forms. Beyond those rings
  canopy height is part of the terrain's surface. This keeps readable trunks nearby and limits
  the geometry spent on distant woods.
- Every leaf mass needs support that connects to the ground. Near, finer twigs can fade or be
  omitted while the stem and carrying wood stay. In rings, carrying wood is baked at cell size
  outside the leaf boxes. From ring 2, the non-palm forms keep the stem and the shortest paths
  needed for masses the wood and adjacent masses have yet to hold. Palm fronds keep their chain.
  This removes thick distant limbs and prevents floating crowns.
- Trunk spacing limits crown reach with `LIMBS = 0.55` and `CORE = 0.25`. Fine ring tree faces
  can sink by up to 0.03 level cells to settle coplanar ties. Ground and coarse canopy columns
  keep the shared edges of the land.
- Under closed canopy, leaf lighting relies on local sun and attenuates the light transmitted
  through the crown. Leaf and bark ground bounce fall with sky visibility, keeping shaded trunks
  and undersides darker than exposed crowns. Daytime exposure targets 40% of its usual key under
  closed canopy.

## Atmosphere and clouds

- The view-aligned air uses 152 logarithmic depth slices from 2 to 16,000 cells. The near spacing
  resolves shafts within the woods. Jitter in lighting and sampling turns slice boundaries into
  grain that temporal resolve blends. Haze continues analytically beyond the last slice.
- Low mist integrates along each pixel's ray and takes its light from the sun at the endpoint,
  avoiding banding from the coarser air-volume slices.
- The farthest land fades into the backdrop over 11,800–14,800 cells across, finishing inside
  the last map's reach even when the map lags the eye.
- The high cloud sheet shares its baked field across the sky, shadows, and reflections, and caches
  the sheet's sky light when the sky bakes.
- Low heaped clouds grow in a drifting 3D voxel field on the GPU, with two coarser far column
  levels beyond the near cubes. Both near cubes and far columns cull into indirect draw lists
  on the GPU without per-instance CPU rows.

## Water and simulation

- The moving window steps finite-volume water at 1/60 s. Water carries into awake 16×16 far
  tiles and goes back into the GPU page-allocated interval store when it leaves the window.
  Still water outside them comes from the terrain maps. Under roofs, preserved beds and shelf
  spaces put the water on the actual floor.
- The window and awake tiles step flow, acceptance, and movement in the same order on both sides
  of their border. At a hand-off, the transfer waits for the receiving bed while holding mass
  and flow.
- A flow reads the head across its face `TAU` seconds ahead from how fast the two surfaces part,
  damping short-wavelength slosh across deep craters while preserving inflow speed.
- During the post-move sea-classification window, classification runs when the window moves or
  its map changes, reusing the cached result on clean frames. Falls draw depth and translucent
  bodies in the airborne pass, while the packed waterline feeds pool, shelf, and sea composition.
- Walking, swimming, flight, and gliding share a single player state, keeping streaming, aiming,
  collision, and recording consistent. Stilts choose homes in water 0.5–2.05 cells deep, flee
  from nearby players, seek shallows off a raised bed, and fold or rise with daylight.

## Render frame

- The browser host owns the frame and submits one command buffer per frame. Terrain, fluid,
  face lists, and lighting update before nearest depth and opaque colour. Water boxes, water
  composition, and surface depth run before airborne draws so particles depth-test against water.
  TAA resolves the composited scene for bloom and exposure, then finish and overlays draw to
  the surface.
- The scene uses reversed depth with zero for clear pixels and a terrain-relative near plane.
  The fade colour pass uses equal-depth tests against the depth already kept. Near material
  derivatives use eye-relative positions to avoid float quantisation.
- Plain ring faces compile without stretch-run and lake searches, while the rich pipeline keeps
  those reads near edited spans and water.
- Three snapped sun shadow cascades keep their square and matrix until redrawn. Steady updates
  service one still layer per frame, with new sun aims filling layers immediately; near moving
  bodies use their own layer.
- The horizon trace keeps each level's last traced origin and dispatches only the levels being
  traced, deferring refills until a non-refill frame unless the same level moves again.

## Presets and budgets

- The browser defaults to drawing 1.5× smaller per side. Max requests full size and all tree
  detail; Medium requests 1.5× and Low 2×, both omitting fine twigs and falling leaves while
  keeping the same world and carrying wood.
- `drawn()` targets a 2560×1440 pixel budget while keeping a per-side scale floor of
  `1 / max(1.5, upscale)`. TAA resolves up to 1.5× per side and the finish scales the remainder.
  Land tones use the resolved-pixel footprint.
- Ground faces list before trees so vegetation yields slots first. The volume and rings 0–3
  have separate capacities sized from peak dense-view surveys.
- Pending terrain stamps advance within a 1.5 ms per-frame CPU budget so large craters land
  smoothly over several frames. Water has 512 awake far-tile slots (scaled by Water setting)
  and reserves credit for admitted edits so new work cannot starve in-flight edits.

## Testing

- `npm test` runs CPU unit checks and Dawn headless WebGPU checks. Recording-root tests warm
  staging rings and first particle bursts before asserting zero GPU allocations and one submit
  per steady frame. Shader tests enforce Safari WebGPU compatibility (no `atomicCompareExchangeWeak`,
  no lone `vec3f` uniform) and single-call generator inlining.
- `npm run test:visual` checks rendered coverage, water seams, crowns, waterfalls, tone, far-land
  rest, and speckles.
- The browser bench (`?dev&profile=2560x1440`, `window.miplandsTime()`) reports per-pass GPU
  timestamps, and the Dawn bench reports CPU frame-recording and queue-completion wall time.
