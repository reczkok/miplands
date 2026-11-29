# Loam design notes

Design decisions for the current game. Measurements below describe the recorded comparisons and
fixtures.

## Terrain and rings

- A seeded GPU world feeds eight 256×256 clipmaps and a 128³ editable volume. Level `k` samples
  columns `2 ** k` cells apart and moves in steps of 16 of its own columns. The volume's floor
  follows the player with hysteresis and is capped below the highest land it holds. The CPU
  adopts generated cells at the corner and floor captured with the readback. Collision needs that
  mirror, and the shared CPU ray traversal gives digs, placements and brushes the exact entry face.
- Keep level 0's shaped base and the volume's generated cells before applying bricks. Otherwise
  a refill can turn the three air cells under a placed block into solid ground. Scroll the
  overlapping cells and regenerate the new strip and the bordering edges whose neighbours
  changed. Forced moves and new floors fill the volume whole. The edited diagonal flight
  exercised 37 slides and matched all 2,097,168 bytes of a full refill.
- Coarse edits preserve openings and aggregate heights. Half coverage governs the solid bands
  in coarse run lists and the mean of edited tops. Smaller edits can still lower a column that
  sinks enough in aggregate or raise it to the tallest addition. These rules let a crater, a bridge
  and the hole underneath survive at the appropriate scales. Scrolled maps keep their edited
  contents through rebuilds, including when run slots are evicted and the edits must be derived again.
- Rings use square horizontal reach combined with vertical distance, so a climb trades detail
  inside each square map. The volume uses the largest of the three axis offsets and hands over
  at 40–50 cells. Rings start their fade at 96 cells of the finer level over another 18 cells.
  A retrial of straight-line distance raised noon seam bias from 5.7 to 12.7.
- Fading land morphs toward the coarser shape. A nearest-depth pass and a screen-space dither
  give both sides a shared decision point. Clear and fading drawings share invariant corner
  positions, and the colour pass matches the kept depth. This closed a long row of sky at the
  hand-off. In the recorded low flight the worst frame went from 373 clear pixels to 4.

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
- Trunk spacing limits crown reach with `LIMBS = 0.55` and `CORE = 0.25`. In the logged
  spacing comparison at the wood of giants, carrying limb cells in another crown's core fell
  from 12.5% to 0.9%. Fine ring tree faces can sink by up to 0.03 level cells to settle coplanar
  ties. Ground and coarse canopy columns keep the shared edges of the land.
- Under closed canopy, leaf lighting relies on local sun and attenuates the light transmitted
  through the crown. Leaf and bark ground bounce fall with sky visibility. This keeps shaded
  trunks and undersides from glowing like exposed crowns. The noon giant-wood probe saw mean
  underside luminance fall from 0.153 to 0.021 before exposure. Daytime exposure targets 40%
  of its usual key under closed canopy. With the leaf, air and exposure changes together, the
  logged eye-level exposure there fell from 5.17 to 1.77.

## Atmosphere and haze

- The view-aligned air uses 152 logarithmic depth slices from 2 to 16,000 cells. The near spacing
  resolves shafts within the woods. Jitter in lighting and sampling turns slice boundaries into
  grain the temporal resolve can blend. The recorded Low, Medium and Max stills lost the visible
  steps with the slice count held at 152. Haze continues analytically beyond the last slice.
- Low mist integrates along each pixel's ray and takes its light from the sun at the endpoint.
  The volume's slices are too thick for the shallow mist. In the recorded down view from 1,000
  cells up at dawn this removed concentric lake bands and moved centre luma from 105.0 to 102.5.
- The farthest land fades into the backdrop over 11,800–14,800 cells across. This finishes inside
  the last map's reach even when the map lags the eye. In the recorded near-edge snap, the share
  of pixels in the sampled rows changing by more than eight levels fell from 1.7–2.1% to 0.05–0.09%.
- The high cloud sheet shares its baked field across the sky, shadows and reflections, and caches
  the sheet's sky light when the sky bakes. That keeps repeated irradiance work out of pixels.
  The combined sky-light and shore-lookup change lowered recorded shore medians from 8.59 ms to
  8.26–8.32 ms.

## Water and sim

- The moving window steps finite water and lava at 1/60 s. Water carries into awake 16×16 far
  tiles and goes back into the tile store when it leaves the window. Still water outside them
  comes from the terrain maps. The separate wrapped 512² cache preserves departing lava and its
  melt. Under roofs, preserved beds and shelf spaces put the water on the actual floor.
- The window and awake tiles step flow, acceptance and movement in the same order on both sides
  of their border. At a hand-off, the transfer waits for the receiving bed while holding mass
  and flow.
  The sea supplies the window at its edge and can feed awake tiles nearer their boundary, so
  finite-time levels have a tolerance. The logged shore crater reached mean heights of 32.427
  in the window and 32.702 in the far case after 30 s.
- A flow reads the head across its face `TAU` seconds ahead, from how fast the two surfaces
  part. This damps ripples a few cells across, which deep water over a crater otherwise trapped
  and rang at about 9 Hz for seconds, and leaves slower waves and the rush into a hole as they
  were. In the lake-blast probe, `tests/slosh.shot.ts`, the centre's reversals fell from 238
  to 4 and the water was calm, under 0.1 cells a second, by 2.1 s instead of after 12 s. The
  hole still refilled to 90% in 0.25 s, and the radius-48 carve filled as fast.
- During the post-move sea-classification window, classify when the window moves or its map
  changes. Clean frames can reuse the existing result. In the recorded comparison this cut
  classification dispatches from 778 to 267 across 866 frames with identical tile flags,
  sea cell counts and window-depth digests. Falls draw depth and translucent bodies in the
  airborne pass. The packed waterline belongs to the pool, shelf and sea composition.
- Walking, swimming, flight and gliding share a player, keeping the position that drives
  streaming, aiming and recording consistent. Stilts choose homes in water 0.5–2.05 cells deep
  and flee from nearby players, seek shallows off a raised bed and fold or rise with daylight.
  The seeded simulation comparison matched 241 ripple events over 2,400 frames, as well as
  home membership, states and poses.

## Render frame

- The browser host owns the frame and submits it once. Terrain, fluid, face lists and lighting
  update before nearest depth and opaque colour. Water boxes, water composition and surface
  depth come before the airborne draws so particles depth-test against water. TAA resolves the
  composited scene for bloom and exposure, then the finish and overlays draw to the surface.
- The scene uses reversed depth with zero for clear pixels and a terrain-relative near
  plane. The fade colour pass uses equal-depth tests against the depth already kept. Near
  material derivatives use eye-relative positions to avoid float quantisation. In the
  high-resolution strafe-wall probe, 10,254 hot pixels in TAA's input fell to zero.
- Plain ring faces compile without stretch-run and lake searches. The rich pipeline keeps
  those reads near edited spans and water. Compiled-out reads saved work that a uniform
  early-out did not. The locked fast-view comparison went from 11.93–12.06 ms to
  10.75–11.01 ms.
- Three snapped cascades per sun aim keep their square and matrix until redrawn. Steady
  updates normally service one still layer per frame, with new aims filling their layers
  immediately. Near moving bodies have their own layer. In the locked flight comparison the
  sun layers together went from 2.04–2.32 ms to 1.03–1.04 ms.
- The horizon trace keeps each level's last traced origin so delayed work stays aligned.
  Refills can wait for a frame without a refill and catch up if the same level moves again.
  In a recorded six-second flight this reduced traces on refill frames from 140 to 54.

## Presets and budgets

- The browser defaults to drawing 1.5× smaller per side. Max requests full size and all tree
  detail. Medium requests 1.5× and Low 2×, both omitting fine twigs and falling leaves. This
  keeps the same world and carrying wood. In the recorded Chrome shore comparison at 2560×1440,
  going from full size to 1/1.5 per side moved the median from 7.60–7.80 ms to 5.37–5.44 ms.
- `drawn()` aims for a 2560×1440 pixel budget while keeping a per-side scale floor of
  `1 / max(1.5, upscale)`. This bounds how far a large surface is downscaled. TAA resolves
  up to 1.5× per side and the finish scales the remainder. Use the resolved-pixel footprint
  for land tones. The historic seeded hero-noon comparison at factor 1.5 brought the worst
  tile difference from 22.5% to 2.1% in magnitude.
- List ground before trees so vegetation gives up slots first. The volume and rings 0–3 have
  separate capacities, from 294,912 faces in the volume and ring 0 to 1,474,560 in ring 3.
  Ring 3's measured peak was 1,167,554 faces. The dense-view and flight survey set peak plus a
  quarter, rounded up to a multiple of 32,768, and reduced the list from 105.9 MB to 69.7 MB.
- Pending stamps advance while time remains in their 1.5 ms CPU budget for the frame. This
  lets a large crater land over several frames. Water has 512 awake slots beyond the window
  and a separate reserve for already-admitted edits, so admitting more work cannot consume
  every slot those edits need.

## Testing

- `npm test` runs CPU and Dawn checks. Warm the staging rings and first particle bursts before
  checking steady, rebuilding and flying frames for new allocations and waits. The recording
  tests pin one submit per steady frame. The world tests compare regenerated borders, edited
  volumes and run lists against full fills, and the fluid tests check held transfers and conservation.
- `npm run test:visual` checks rendered coverage, water, crowns, waterfalls, tone, far-land rest
  and speckles. Match the camera and scene state for comparisons. The rest check samples gaps
  of 1–36 frames across 72 settled frames to avoid reporting a single TAA phase. Seeded captures
  fix randomness and the work budget, and the Dawn bench uses a real clock.
- Coverage counts depth zero as clear, separates dropped land from trees over sky, and counts
  distinct regions shading a pixel. The low-flight worst land-only dither gap was 1,776 pixels
  and has a 2,200-pixel per-frame bound. The separate zero-hole guard still exposes parked
  within-level cracks. The logged routes left 264, 166, 118 and 664 clear pixels respectively.
  The cause remains a hypothesis.
- Water's rendered guard allows up to six visible bed pixels in the circling route. The
  stationary routes allow zero, and all three require zero wide coarsened shores and lost runs.
  The waterfall test compares depth and colour in four views. Keep HDR and composite checks
  too, since a bad value can survive in TAA history as a black flash.
- The browser bench reports timestamps and per-pass detail. The Dawn bench records CPU
  frame-recording and queue-completion wall time, with labels and stamps in `shots/benchcost.txt`.
  Compare matching views, draw sizes, device, backend and protocols. In the recorded held-view
  probe, the slowest frames coincided with Node heap drops of 180–223 MB. A wall-time maximum
  can include the collector. Retain the revision and GPU lock stamp with timing comparisons.
- Dawn's Node polling can accumulate callbacks in V8 old space and stretch bench frames past 100 ms around major GC. `benchcost` paces polling with a reusable timer when `PACE_DAWN=1`.
