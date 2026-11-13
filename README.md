# Loam

A small voxel sandbox on `@typegpu/kit` 0.0.7: lakes and wooded valleys, mountain ranges, red
canyons, mesas and volcanoes to a horizon 8 km off, a day that runs, blocks to dig and place, wings
to glide on, and Cinderknolls that wake at dusk.

## Controls

Click the picture to take the mouse. The controls show once as play starts, then fade; during play
the screen holds only a crosshair and the hotbar of blocks, which dims while the choice rests. `W` `A` `S` `D` walk where you look, `Space` jumps or swims up,
`F` flies (`Space` up, `Shift` down).
`Space` in a fall opens wings: look down to dive and gain speed, look up to trade it for height,
and too slow a climb stalls. Landing or another `Space` folds them. Wind rises up the slopes that
face it, sunny rock and ash send up warm columns that birds circle by day, and a lamp warms a
column 110 cells high; gliding through any of them lifts you. Where a wall standing in the wind has
a narrow notch, the wind squeezes through it into a seam that runs on downwind and climbs, shown
by seed fluff drifting from the notch: cut a notch through a ridge or a wall you built and the
seam is there to ride, and stop its mouth with a block and it is gone. Wisps hang along the glide routes:
over ridge crests, low enough to reach on foot, down canyons and over volcanoes and mesas. Catching
one surges you along your view on wings, or lets you sprint and jump higher on foot, for a couple
of seconds, so a run of them can be chained. A day count shows at each dawn. Left click digs or hits, right click places; `1` to `7` choose
soil, stone, sand, moss, lamp, wood and leaf. `T` jumps to the next of dawn, noon, golden hour and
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
  winding down its middle, boulders, low shrubs and spires of red rock. Peaks stand up to about
  260 cells over the sea.
- `terrain.ts` fills seven 256 by 256 maps of packed columns, at spacings of 1 to 64 cells (16 km
  across), and a 128 by 320 by 128 volume of cells around the player with trees as real cells.
  Grass and snow on a column that drops steeply to a neighbour become rock. Edits are a list a
  kernel lays over the volume, and their columns are patched into the maps.
- `faces.ts` lists the exposed faces of the volume and of each level's ring into one buffer through
  atomic counters, 16 bytes a face with its corners' occlusion, and draws them by vertex pulling
  with one indirect draw per region. At the start that is 930,000 faces. Where a cell shrinks to
  a few pixels, a face shades with the slope of the land under it, read from its level's map,
  so far mountains show their form instead of stripes of lit tops and dark steps. From the third
  ring out the land is drawn as one surface whose gentle slopes join while cliffs keep their
  walls. Each map cell keeps a look beside its column, the colour its top takes under what grows
  and lies on it, and a level turns to its coarser neighbour's look before it fades, so the two
  trade pixels that look alike. Near faces carry a screen-space bump and a roughness by kind.
- The volume is read back after each fill, and `blocks.ts` answers `solid` and `wet` from it and
  the edits. `player.ts` and `creatures.ts` are rules on the CPU with no GPU imports.
- `water.ts` draws the sea in a second pass that reads the land's colour and depth, and a
  depth-only pass then writes its surface for TAA. Its shoreline and foam come from the level
  maps' heights, not from depth differences, so the edge does not fight. It marches
  the reflected ray over the depth to mirror the shore and trees, falls back to the sky, clouds
  and sun, and weights both by Fresnel, rippled by the waves. `grass.ts` places curved blades in
  the vertex shader from the level 0 map, dense within 14 cells, in clumps that share a hue, with
  flower colonies whose tint the far lawn keeps. `pebbles.ts` strews small flattened stones on
  beaches, scree and stony floors within 20 cells, and the land takes on their colour as they
  shrink away. `sky.ts` moves the sun through the kit's `environment` and `lighting`, and bakes a
  cloud deck into a texture with the kit's `baker` that the sky, the fog and the sun's shadow read.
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
  a kernel steps from each column of each level towards the sun, one level a frame, and keeps the
  height and distance of what shades it most, so the shadow follows the sun's height between
  traces; read by the eye's distance and blended between levels, it casts a mountain's shadow
  across a valley to the horizon with no line where the cascades end.
- `faces.ts` textures blocks from a 14-layer array (`public/blocks.png`), sampled twice at two
  scales and turns so no tile repeats as a grid. `ui.ts` draws the hotbar icons from the same
  patterns.
- The levels overlap by a band and cross-fade by distance through a dither, so a level that
  moves never pops. The air thins with height, and its blue haze thickens with distance, so ranges
  layer into blue; from 6,400 to 7,900 cells the land fades into the horizon's haze.
- `air.ts` gives the lift: wind up windward slopes and warm columns over rock, clay and ash, read
  from the maps on the CPU. `birds.ts` circles a few birds in the nearest warm columns.
- `seams.ts` looks for throats within 32 cells of the player as the land stands, edits included:
  a floor no wider than four cells between walls at least four high that face the wind, with open
  ground before and behind and clear air downwind. Each throat gives a jet of lift along the wind
  that widens and climbs over 70 cells, which the glider reads with the rest of the lift. The
  search runs when the player has gone 16 cells or the cells change, in about half a millisecond
  on the CPU once the columns' tops are known.
- `wisps.ts` places wisps from a readback of the maps; `effects.ts` adds wind streaks at glide
  speed, motes over lamps, seed fluff from the strongest six seams, and the rush of streaks and cold light when a wisp is caught.
- `creatures.ts` runs each Cinderknoll on a kit `machines` definition: it sleeps by day, wakes at
  dusk, looks about, notices the player, stalks and fuses, and digs up or burrows away. It
  waddles over the ground wherever it has room, never cell by cell, up a cell at most and down
  two. `bodies.ts` poses its fourteen blocks of weathered stone, moss and a paler head, with legs
  stepping in diagonal pairs, a roll from side to side, squash and a turning head.
- `scene.ts` records every frame in order into the frame's one encoder: particles, sky, terrain,
  faces, shadows, the scene, the sea, TAA, bloom, exposure and the final pass.

Measured in Chrome at 2560 by 1440, frames run back to back with `debug.measure`: 6.0 to 6.1 ms
of GPU time a frame at the start at any hour, 6.6 ms on the vista, 5.2 ms in a canyon, 5.1 ms on
the horizon from 350 cells up, and 0.5 to 0.6 ms of scene work on the CPU. The buffers are 34 MB of
faces, 5 MB of cells, 1.8 MB of maps, a 1024² cloud deck, seven 2048² layers of 16-bit shadow depth,
7.3 MB of horizon and a 1.3 MB sky-access texture.

## Assets

Both CC0, copied into `public/`, 68 KB together:

- `blocks.png`: 14 tiles from Kenney's Voxel Pack (kenney.nl/assets/voxel-pack), reduced to a
  detail and a mask channel by `tools/blocks.py`; the shader colours them.
- `future-narrow.ttf`: Kenney Future Narrow from Kenney Fonts (kenney.nl/assets/kenney-fonts).

KayKit models were considered and left out: a model is neither diggable nor solid to the
player, and its smooth shapes sit badly among the cells.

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
