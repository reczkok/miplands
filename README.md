# Loam

A small voxel sandbox on `@typegpu/kit` 0.0.7: lakes and wooded valleys, mountain ranges, red
canyons, mesas and volcanoes to a horizon 8 km off, a day that runs, blocks to dig, place and
blast, water and lava that flow, wings to glide on, and Cinderknolls that wake at dusk.

## Controls

Click the picture to take the mouse. The controls show once as play starts, then fade; during play
the screen holds only a crosshair and the hotbar of blocks, which dims while the choice rests. `W` `A` `S` `D` walk where you look, `Space` jumps or swims up,
`F` flies (`Space` up, `Shift` down); in flight the wheel or a pinch sets the speed and `Alt` flies five times faster.
`Space` in a fall opens wings: look down to dive and gain speed, look up to trade it for height,
and too slow a climb stalls. Held on wings, `Shift` tucks them into a stoop that turns slowly and falls
faster, and the speed carries once they open. Landing or another `Space` folds them. Wind rises up the slopes that
face it, sunny rock and ash send up warm columns that birds circle by day, and a lamp warms a
column 110 cells high, and lava a stronger one; gliding through any of them lifts you. Wisps hang along the glide routes:
over ridge crests, low enough to reach on foot, down canyons and over volcanoes and mesas. Catching
one surges you along your view on wings, or lets you sprint and jump higher on foot, for a couple
of seconds, so a run of them can be chained. A day count shows at each dawn. Left click digs or hits, right click places; `1` to `7` choose
soil, stone, sand, moss, lamp, wood and leaf.

`G` throws a charge that bursts soon after it lands, `B` sets one on the cell you aim at to burst
after a fuse, and `Q` heaps a mound of the chosen block there. A burst blasts a ragged crater with
a scorched lining, throws chips and dust, flashes and shakes the view; a Cinderknoll's burst blasts
a small one. `R` opens a spring where you aim, welling water for twenty seconds. Water runs
downhill and spreads until it settles: a pit dug by the shore floods once it opens to the water,
a wall holds a pond, and a blast through the wall lets it run out. Ponds sit in banked bowls above
the sea too. Running water carries its ripples downstream, falls streak white and throw up spray
where they land, and what you pour stays when you walk away and come back. A blast into a
volcano's rock lets lava well up and run down the slope; craters of active volcanoes hold lakes
of it that light their walls at night. Lava spreads in sheets that crust over, cool from their
edges and set into basalt. It burns grass to ash and trees away, and where it meets water it sets
to black glass in billowing steam. By night the Cinderknolls' glow breathes, lights the ground
about them and sends up embers. You swim in any water deep enough. `T` jumps to the next of dawn, noon, golden hour and
night. `L` tints each level of the land. `?profile` in the address adds the kit's GPU debug panel
and fixes the picture at 2560 by 1440.

## How it is built

The GPU makes the world and the CPU runs the game.

- `land.ts` is the only definition of the world: `'use gpu'` functions that give a column its
  height, surface, dryness and tree. The shape of the land is the one function `groundAt`;
  replacing it changes every level, the volume, the grass, the wisps and the collision, since all
  of them come from it. No terrain noise runs in JavaScript. It follows `research/terrain.md`:
  lowland basins, mountain belts on a turned axis with saddles, gradient-damped relief, dry
  country with stepped mesas, wide canyons cut along a warped noise's zero line, and seeded
  volcanoes, mesas and island rings. A canyon's floor carries a dry bed of sand and pebbles
  winding down its middle, boulders, low shrubs and spires of red rock. Lowland holds ponds
  above the sea, a bowl in a sand bank in about half of the 512-cell squares, its surface a cell
  over the land at its middle. The lowland lies in countries: hill country cut by broad rivers,
  a sea, a plateau, and canyon country raised on a tableland cut into mesas. Ranges rise over
  1,500 cells, eroded along a smooth fall line into valleys with tarns, with woods on their flanks
  and snow on their tops.
- `terrain.ts` fills eight 256 by 256 maps of packed columns, at spacings of 1 to 128 cells
  (16 km each way), with heights in 11 bits up to 2,040 cells, and a volume of cells around the
  player, 128 by 128 columns and 128 cells tall, with trees as real cells. The volume's floor
  follows the eye up and down in steps of 16 cells and holds under the land's top.
  Grass and snow on a column that drops steeply to a neighbour become rock. Edits are a list a
  kernel lays over the volume, and their columns are patched into the maps.
- `faces.ts` lists the exposed faces of the volume and of each level's ring into one buffer through
  atomic counters, 16 bytes a face with its corners' occlusion, and draws them by vertex pulling
  with one indirect draw per region: the volume and a ring for each level. Each frame a kit
  `liveLists` keeps the rings' faces the camera sees and sorts them into those clear of the fade
  bands, drawn as strips, and those in one, which lay their dithered depth in a pass first and
  shade where it matches. Shadow casters draw from the whole list. Where a cell shrinks to
  a few pixels, a face shades with the slope of the land under it, read from its level's map,
  so far mountains show their form instead of stripes of lit tops and dark steps, and far land
  shades per pixel with world-fixed patterns of rock, snow and woods, ribs, strata and gullies.
  From the fifth ring out the land is drawn as one surface whose gentle slopes join while cliffs keep their
  walls. Each map cell keeps a look beside its column, the colour its top takes under what grows
  and lies on it, and a level turns to its coarser neighbour's look before it fades, so the two
  trade pixels that look alike. Near faces carry a screen-space bump and a roughness by kind.
- The volume is read back after each fill, and `blocks.ts` answers `solid` from it and the edits.
  Edits are rules kept in `bricks.ts`: bricks of 16 cells a side at fixed places in the world,
  each cell holding what to make of the cell the land generated there, air, a tree's or anything
  else, and a rule laid over a rule is one rule, so a place keeps no history. A brick lists the
  rules it uses and gives each cell a few bits; a brick of one rule is the rule alone. A crater
  open to the sky marks its columns as air from its top up. The GPU caches the bricks the volume
  has held and lays them over each fill in one pass, as the CPU does over its own copy; the
  levels' maps take the columns an edit changed.
- `fluid.ts` holds water and lava over each of the volume's columns, 128 by 128, as depths that
  flow to the four neighbours by the difference of their surfaces, the water freely and the lava
  thickly with a yield, at a fixed step of 1/60 s in three kernels. A column keeps its slot as the
  volume moves; a column that leaves it saves what it held into a store 512 columns square, and
  one that comes in takes it back, or starts full to the sea's level, or to its pond's surface, if
  it was never there. The volume's edge holds the sea's level, so the sea beyond stays a plane
  that meets it. Volcano craters
  well lava; pours from springs and blasts add to it. Lava and water in one column set rock, and
  the GPU tells the CPU of each cell of it and of each column lava reaches through a ring it
  reads back, so the CPU puts the glass and the basalt and burns the grass and trees. The CPU reads
  the depths ten times a second for the lift over lava and the falls' spray, and those about the
  player every frame for swimming. `player.ts` and `creatures.ts` are rules on the CPU with no GPU imports.
- `water.ts` draws the water in a second pass that reads the land's colour and depth. Over the
  volume the fluid's water is a mesh of a quad per wet column, drawn behind the land into a
  waterline target that holds its distance, normal, depth and speed for each pixel; beyond it the
  sea is a plane at sea level. A depth-only pass then writes both surfaces for TAA and for the
  sparks and dust that fly over them. The sea's shoreline and foam come from the level maps'
  heights, the window's from the columns around each wet one, and fast water whitens. It marches
  the reflected ray over the depth to mirror the shore and trees, falls back to the sky, clouds
  and sun, and weights both by Fresnel, rippled by the waves. `grass.ts` places curved blades in
  the vertex shader from the level 0 map, dense within 14 cells, in clumps that share a hue, with
  flower colonies whose tint the far lawn keeps. `pebbles.ts` strews small flattened stones on
  beaches, scree and stony floors within 20 cells, and the land takes on their colour as they
  shrink away. `sky.ts` moves the sun through the kit's `environment` and `lighting`, and
  `sheet.ts` bakes a high sheet of cloud with the kit's `baker` that the sky, the sea's mirror
  and the sun's shadow read.
- How much sky a point sees: `terrain.ts` keeps each volume column's roof and crown, and a kernel
  fills a 64 by 64 by 80 texture by looking along eight ways for the land's horizon, counting
  leaves as half and rock overhead as shelter. The land, grass and pebbles darken by it under
  overhangs, in canyons and below trees, within 40 cells of the eye. The ambient light adds a
  bounce from the sunlit ground below, in the ground's colour.
- The air is a directional haze, sage away from the sun, pearl towards a low one and dark blue at
  night, and a low mist that pools over lakes and valleys at dawn and thins by day. After the tone
  curve a grade mutes the colour a little and cools the shade.
- `shadow.ts` gives the sun's shadow. Two sets of three cascades hold the sun a quarter second of
  the day apart and the shade cross-fades between them, so the shadows turn with the sun instead
  of stepping. Each cascade stands on a grid of whole texels that depends only on the view, so it
  is drawn again only when the view crosses a line of the grid or the land under it changes, and
  turning back finds it where it was. Cascades blend into one another across their outer fifth. A
  seventh layer around the eye holds the moving bodies. Past the cascades `horizon.ts` takes over:
  a kernel steps from each column of each level towards the sun, one level in turn every fourth
  frame or as the sun moves on, and every level after a jump, and keeps the
  height and distance of what shades it most, so the shadow follows the sun's height between
  traces; read by the eye's distance and blended between levels, it casts a mountain's shadow
  across a valley to the horizon with no line where the cascades end.
- `faces.ts` textures blocks from a 14-layer array (`public/blocks.png`), sampled twice at two
  scales and turns so no tile repeats as a grid. `ui.ts` draws the hotbar icons from the same
  patterns.
- The levels overlap by a band and cross-fade by distance through a dither, so a level that
  moves never pops. The air thins with height, and its blue haze thickens with distance, so ranges
  layer into blue; from 12,800 to 15,800 cells the land fades into the horizon's haze. A fading
  level morphs into the next across its last cells.
- `air.ts` gives the lift: wind up windward slopes and warm columns over rock, clay and ash, read
  from the maps on the CPU. `birds.ts` circles a few birds in the nearest warm columns.
- Lava is drawn among the land as a crust of plates whose seams glow, with a warm light from a
  texture the sim writes that the lighting's ambient hook reads, and a point light over each of
  the three largest pools. The water pass also scatters light shafts towards a low sun where
  the sky shows between the land and the sun.
- `wisps.ts` places wisps from a readback of the maps; `effects.ts` adds wind streaks at glide
  speed, motes over lamps, chips, dust and sparks from blasts, steam, and the rush of streaks and
  cold light when a wisp is caught.
- `creatures.ts` runs each Cinderknoll on a kit `machines` definition: it sleeps by day, wakes at
  dusk, looks about, notices the player, stalks and fuses, and digs up or burrows away. It
  waddles over the ground wherever it has room, never cell by cell, up a cell at most and down
  two. `bodies.ts` poses its fourteen blocks of weathered stone, moss and a paler head, with legs
  stepping in diagonal pairs, a roll from side to side, squash and a turning head.
- `scene.ts` records every frame in order into the frame's one encoder: particles, sky, terrain,
  the fluid, faces, shadows, the scene, the waterline, the water, TAA, bloom, exposure and the
  final pass. The world is drawn at no more pixels than 2560 by 1440 holds, and TAA's picture is
  scaled up to a larger screen.

Measured in Chrome at 2560 by 1440, frames run back to back with `debug.measure`: 6.0 to 6.5 ms
of GPU time a frame at the start at any hour, 6.3 ms on the summit, 7.0 to 7.1 ms over the ridges,
canyon country and forest, 6.4 to 7.5 ms at 3456 by 2234, and 0.6 to 0.7 ms of scene work on the
CPU. The faces take 38 MB, nine regions of 262,144 faces at 16 bytes, and the volume's cells 2 MB.

## Assets

Both CC0, copied into `public/`, 68 KB together:

- `blocks.png`: 14 tiles from Kenney's Voxel Pack (kenney.nl/assets/voxel-pack), reduced to a
  detail and a mask channel by `tools/blocks.py`; the shader colours them.
- `future-narrow.ttf`: Kenney Future Narrow from Kenney Fonts (kenney.nl/assets/kenney-fonts).

KayKit models were considered and left out: a model is neither diggable nor solid to the
player, and its smooth shapes sit badly among the cells.

## Round 14

The tall world: heights to 2,040 cells, an eighth level reaching 16 km each way, a volume whose
floor follows the eye, ranges over a kilometre above lowland laid out in countries, and far land
shaded per pixel. Then the cost: the rings draw only the faces in view, and the horizon traces a
level in turn as the sun moves. Every measured view draws under 8 ms at 2560 by 1440 and 3456 by
2234. `LOG.md` has the measures and `FINDINGS.md` what the kit carried.

## Round 13

Lava that crusts, cools and sets into basalt, with steam where it meets water; running water,
falls with spray, water and lava kept outside the sim's window, and ponds above the sea. Craters
stamp over frames and far cells sink under them. Then the look: clouds in heaped fields that cut
the light shafts, a grade towards mossy shade and warm light, tree crowns in clumps of leaves,
and Cinderknolls that show at night. `LOG.md` has the measures and `FINDINGS.md` what the kit
carried.

## Round 12

The speckles first: up close the land's relief took its slope from world positions thousands of
cells from the origin, which a 32-bit float resolves too coarsely across a pixel; it now takes it
from positions relative to the eye. The world is drawn at 2560 by 1440's pixels at most. Then
the land changes: charges and mounds as stamps, water and lava that flow over the volume's
columns on the GPU, glass, burns and steam where they meet the land, and light shafts. The wind
seams are gone. `LOG.md` has the measures and `FINDINGS.md` what the kit carried.

## Round 11

The transitions first: shadows cast by the same columns at every distance and closed at the
cascades' reach, levels that hand over between matching looks with a dither TAA blends, and far
levels drawn as one surface. Then the light: sky access, ground bounce, haze, dawn mist and a
grade; curved grass with flower colonies, relief on near faces, pebbles. Then the first slice of
wind seams. `LOG.md` has the measures and `FINDINGS.md` what the kit carried.

## Run and test

```sh
npm install
npm run dev        # serve it for a WebGPU browser
npm test           # the rules on the CPU, and the world on dawn.node
npm run shots      # stills and a contact sheet into shots/, a map of the land, flicker and pop
npm run typecheck
npm run build
```

`rounds/` holds the earlier versions. `FINDINGS.md` and `LOG.md` say what the kit carried and what
is unfinished.
