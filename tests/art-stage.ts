import { Kind } from '../src/world/cells.ts';
import { SPAWN, type Scene } from '../src/app/scene.ts';
import type { View } from '../src/app/views.ts';
import { place, type stage } from './shoot.ts';

// The two breaks run obliquely through the bank. Its sandy seam comes out below the turf.
function terrace(scene: Scene, x: number, y: number, z: number) {
  for (let u = -12; u <= 13; u++) {
    const rim = Math.floor(u * 0.46) + (u >= 1 && u <= 4 ? 1 : 0);
    for (let v = -12; v <= 9; v++) {
      const across = v - rim;
      const height = across < -1 ? 5 : across < 1 ? 3 : across < 2 ? 2 : across < 4 ? 1 : 0;
      const ground = scene.blocks.ground(x + u, z + v) - 1;
      for (let h = -2; h <= Math.max(height, ground - y); h++) {
        let kind: number = Kind.air;
        if (h <= height) {
          const vein = u - 2 * h;
          kind = vein < -7 || (vein >= -3 && vein <= -1) ? Kind.stone : Kind.soil;
          if ((h <= 1 && u > -2) || (h === 2 && u > 0) || (h === 3 && u >= 2 && u <= 4)) kind = Kind.sand;
          if (h === height) {
            if ((height >= 5 && (across < -2 || u < -2 || u > 1)) || (height <= 1 && (u < 1 || u > 4)) || (height === 3 && u > 3))
              kind = Kind.grass;
            else if (kind === Kind.soil && (u < 0 || u > 4)) kind = Kind.coarse;
            else if (kind === Kind.stone && (u + v) % 3 === 0) kind = Kind.gravel;
          }
        }
        if (scene.blocks.get(x + u, y + h, z + v) !== kind) scene.put(x + u, y + h, z + v, kind);
      }
    }
  }
}

// Two cells across each sample show the face variation and leave room to see the top and side.
function materials(scene: Scene, x: number, y: number, z: number) {
  const samples = [
    [Kind.snow, Kind.clay, Kind.ash, Kind.basalt, Kind.stone],
    [Kind.podzol, Kind.moss, Kind.coarse, Kind.gravel, Kind.grass],
    [Kind.sand, Kind.wood, Kind.oakBark, Kind.leaf, Kind.soil],
  ];
  for (const [row, kinds] of samples.entries()) {
    for (const [column, kind] of kinds.entries()) {
      for (let u = 0; u < 2; u++) {
        for (let v = 0; v < 2; v++) {
          for (let h = 0; h <= 2 * row + 1; h++) scene.put(x - 5 + 2 * column + u, y + h, z - 2 * row + v, kind);
        }
      }
    }
  }
}

// A shallow inlet with a mineral spring on its shingle shelf, looking out across the water.
function bank(scene: Scene, x: number, z: number) {
  for (let u = -13; u <= 14; u++) {
    const lip = Math.round(0.33 * u + 1.8 * Math.cos(u * 0.25));
    for (let v = -9; v <= 9; v++) {
      const inland = v - lip;
      const height = Math.min(43, 39 + Math.floor((inland + 1) / 2.5));
      const ground = scene.blocks.ground(x + u, z + v);
      for (let y = 36; y <= Math.max(height, ground - 1); y++) {
        let kind: number = y > height ? Kind.air : Kind.sand;
        if (y <= height && u < -1 && inland > -3 && inland < 4) kind = Kind.gravel;
        if (y === height && inland >= 5) kind = u < -3 ? Kind.moss : Kind.grass;
        if (scene.blocks.get(x + u, y, z + v) !== kind) scene.put(x + u, y, z + v, kind);
      }
    }
  }
  scene.put(x - 3, 40, z + 2, Kind.spring);
  // A young birch leans off the bank. Its solid leaf faces meet the existing leaf cut-outs.
  for (let h = 41; h <= 45; h++) scene.put(x - 8, h, z + 1, Kind.bark);
  scene.put(x - 7, 45, z + 1, Kind.bark);
  for (const [u, h, v] of [
    [-9, 45, 1],
    [-8, 46, 1],
    [-7, 46, 1],
    [-6, 45, 1],
    [-7, 45, 0],
    [-8, 46, 2],
    [-9, 46, 0],
    [-8, 47, 1],
    [-7, 46, 0],
    [-6, 46, 0],
  ] as const) {
    scene.put(x + u, h, z + v, Kind.birch);
  }
  for (const [u, v] of [
    [2, 4],
    [3, 4],
    [4, 5],
  ] as const)
    scene.put(x + u, 41, z + v, Kind.palmBark);
}

// A cut in a basalt sill exposes a clay ledge. A lamp just inside the recess lights the soffit.
function cliff(scene: Scene, x: number, y: number, z: number) {
  for (let u = -13; u <= 13; u++) {
    const front = Math.floor(u * 0.18) + (u < -4 ? 1 : 0);
    for (let v = -8; v <= 10; v++) {
      const back = front - v;
      const high = back >= 2 ? 8 : back >= 0 ? 6 : back === -1 ? 2 : 0;
      for (let h = -1; h <= Math.max(high, scene.blocks.ground(x + u, z + v) - y); h++) {
        const mouth = u >= -4 && u <= 1 && h > 0 && h <= (u === 1 || u === -4 ? 3 : 4) && back < 4;
        let kind: number = Kind.air;
        if (h <= high && !mouth) {
          kind = h <= 0 ? (u > 2 ? Kind.gravel : Kind.ash) : Kind.basalt;
          if (back >= 3 && h < 4) kind = (u + h) % 4 === 0 ? Kind.glass : Kind.bedrock;
          if (h >= 4 && h + Math.floor(u / 4) < 7) kind = Kind.clay;
          if (h === high && h >= 6) kind = u < 3 ? Kind.moss : Kind.podzol;
          if (back === 0 && u < -5 && h >= 1 && h < 4) kind = Kind.glass;
        }
        if (scene.blocks.get(x + u, y + h, z + v) !== kind) scene.put(x + u, y + h, z + v, kind);
      }
    }
  }
  scene.put(x - 3, y + 2, z - 3, Kind.lamp);
  scene.put(x - 3, y + 1, z - 3, Kind.stone);
}

// Rebuild the basalt bench under the owner's crosshair, with the soil cut and birch on its left.
function duskField(scene: Scene, x: number, y: number, z: number) {
  for (let u = -15; u <= 20; u++) {
    for (let v = -19; v <= 13; v++) {
      const grassEdge = Math.floor(-0.1 - v * 0.27);
      const lower = u < grassEdge && (v > 1 || v < -6 || u < grassEdge - 3);
      const ledge = u >= 5 && v >= -10 && v < 4;
      const hillside = Math.max(0, Math.floor((-v - 9 + Math.max(0, -u - 5) * 0.35) / 1.7));
      const h = (lower ? -1 : ledge ? 1 : 0) + hillside;
      let top: number = Kind.basalt;
      if (u < grassEdge) top = Kind.grass;
      if ((v >= -4 && v <= -3 && u >= grassEdge - 1 && u <= 0) || (u < grassEdge && v >= 1 && v <= 5) || (u < -6 && v >= -4))
        top = Kind.soil;
      if (hillside > 0 && u < 8) top = u < 1 ? Kind.podzol : Kind.moss;
      const high = Math.max(y + 8, scene.blocks.ground(x + u, z + v) - 1);
      for (let wy = y - 3; wy <= high; wy++) {
        const kind = wy > y + h ? Kind.air : wy === y + h ? top : top === Kind.grass ? Kind.soil : top;
        if (scene.blocks.get(x + u, wy, z + v) !== kind) scene.put(x + u, wy, z + v, kind);
      }
    }
  }
  scene.put(x - 2, y, z + 1, Kind.wood);
  const trees = [
    [-4, -10, Kind.bark, Kind.birch, 6],
    [-7, -13, Kind.wood, Kind.rust, 7],
    [3, -18, Kind.oakBark, Kind.leaf, 6],
    [11, -16, Kind.wood, Kind.rust, 6],
    [-11, -5, Kind.wood, Kind.leaf, 5],
  ] as const;
  for (const [u, v, trunk, leaf, height] of trees) {
    const ground = scene.blocks.ground(x + u, z + v);
    for (let h = 0; h < height; h++) scene.put(x + u, ground + h, z + v, trunk);
    for (let h = -2; h <= 1; h++) {
      const reach = h === 1 ? 1 : 2;
      for (let i = -reach; i <= reach; i++)
        for (let j = -reach; j <= reach; j++) {
          if (Math.abs(i) + Math.abs(j) > reach + 1 || (h < 0 && i === 0 && j === 0)) continue;
          scene.put(x + u + i, ground + height + h, z + v + j, leaf);
        }
    }
  }
}

// One sunlit clearing for the four prop portraits. The stony floor strews real loose pebbles.
function clearing(scene: Scene, x: number, y: number, z: number) {
  for (let u = -10; u <= 11; u++)
    for (let v = -10; v <= 10; v++) {
      const shoulder = u < -5 && v < -4 ? 1 : 0;
      const surface = y + shoulder;
      const edge = 1 + Math.floor(v * 0.25);
      const top = u < edge ? Kind.grass : u === edge && v < 1 ? Kind.coarse : Kind.stone;
      const high = Math.max(y + 6, scene.blocks.ground(x + u, z + v));
      for (let h = y - 2; h <= high; h++) {
        const kind = h === surface ? top : h > surface ? Kind.air : u < edge ? Kind.soil : Kind.stone;
        if (scene.blocks.get(x + u, h, z + v) !== kind) scene.put(x + u, h, z + v, kind);
      }
    }
  for (let h = 1; h <= 5; h++) scene.put(x - 3, y + h, z - 3, Kind.oakBark);
  for (const [u, h, v] of [
    [-2, 4, -3],
    [-1, 5, -3],
    [-4, 4, -3],
    [-4, 5, -4],
    [-3, 5, -5],
  ] as const) {
    scene.put(x + u, y + h, z + v, Kind.oakBark);
  }
  for (const [u, h, v, r] of [
    [-1, 5, -3, 2],
    [-4, 5, -4, 2],
    [-3, 6, -4, 2],
    [-3, 7, -4, 1],
  ] as const) {
    for (let i = -r; i <= r; i++)
      for (let j = -r; j <= r; j++) {
        if (Math.abs(i) + Math.abs(j) > r + 1 || scene.blocks.get(x + u + i, y + h, z + v + j) === Kind.oakBark) continue;
        scene.put(x + u + i, y + h, z + v + j, Kind.leaf);
      }
  }
}

const portraits = {
  blades: [-2.4, 1.77, 4.3, -0.22, -0.32],
  pebbles: [4.3, 1.83, 3.5, 0.2, -0.46],
  leaves: [-0.6, 5.6, 1.9, 0.29, 0.08],
  clearing: [4.0, 4.1, 9.0, 0.45, -0.18],
} as const;
// The flower and the surrounding colony grow from the ordinary lawn seed.
const blossom = [3854.81, -2665.533] as const;
const views: Record<string, View> = {
  'flowers-close': { name: 'flower heads', at: blossom, hour: 14.2, yaw: 0, pitch: -0.36 },
  'flowers-mid': { name: 'flower colony', at: blossom, hour: 14.2, yaw: 0, pitch: -0.28 },
  'dusk-close': { name: 'dusk field', at: [3853, -2726], hour: 18.85, yaw: -0.49, pitch: -0.38 },
  'dusk-mid': { name: 'dusk field from above', at: [3853, -2726], hour: 18.85, yaw: -0.49, pitch: -0.4 },
  bank: { name: 'spring shore', at: [3802, -2776], hour: 14.2, yaw: 0.42, pitch: -0.44, lift: 7 },
  cliff: { name: 'basalt recess', at: [3853, -2726], hour: 14.2, yaw: 0.22, pitch: -0.06, lift: 8 },
  materials: { name: 'materials', at: [3853, -2726], hour: 13.2, yaw: 0.03, pitch: -0.45, lift: 9 },
  close: { name: 'terrace', at: [3853, -2726], hour: 13.2, yaw: -0.47, pitch: -0.48, lift: 8 },
  mid: { name: 'shore', at: [3854, -2732], hour: 14.2, yaw: 0.94, pitch: -0.19, lift: 5 },
  wide: { name: 'lake', at: [3864, -2684], hour: 14.2, yaw: SPAWN.yaw, pitch: -0.19, lift: 53 },
};
export async function compose(shot: Awaited<ReturnType<typeof stage>>, view: string) {
  const { scene } = shot;
  const { player, blocks } = scene;
  const portrait = portraits[view as keyof typeof portraits];
  const pose: View = portrait ? { name: view, at: [3853, -2726], hour: 15.3, yaw: portrait[3], pitch: portrait[4] } : views[view]!;
  await place(shot, pose);
  scene.day.hour = pose.hour;
  if (!scene.frozen.hour) scene.freezeHour();
  if (portrait) {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) + 1;
    clearing(scene, x, y, z);
    player.position.splice(0, 3, x + portrait[0], y + portrait[1] - player.eyeHeight, z + portrait[2]);
    scene.settle();
  }
  if (view === 'flowers-close' || view === 'flowers-mid') {
    const [x, z] = blossom;
    const ground = blocks.ground(Math.floor(x), Math.floor(z));
    const close = view === 'flowers-close';
    player.position.splice(0, 3, x, ground + (close ? 0.94 : 2.1) - player.eyeHeight, z + (close ? 1.24 : 6.0));
    scene.settle();
  }
  if (view === 'dusk-close' || view === 'dusk-mid') {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) + 1;
    duskField(scene, x, y, z);
    if (view === 'dusk-close') {
      // The owner's strip of exposed turf is visible at this scale between the birches.
      scene.omitPart('detail');
      player.position.splice(0, 3, x - 1.29, y + 2.6 - player.eyeHeight, z + 4.17);
    } else player.position.splice(0, 3, x - 4.1, y + 5.6 - player.eyeHeight, z + 9.5);
    scene.settle();
  }
  if (view === 'close') {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) - 1;
    terrace(scene, x, y, z);
    player.position.splice(0, 3, x - 2.7, y + 5.9, z + 6.5);
  }
  if (view === 'bank' || view === 'cliff') {
    const [x, z] = pose.at!;
    if (view === 'bank') {
      bank(scene, x, z);
      player.position.splice(0, 3, x + 2.2, 43.2, z + 8.6);
    } else {
      const y = blocks.ground(x, z) - 1;
      cliff(scene, x, y, z);
      player.position.splice(0, 3, x + 1.3, y + 2.5, z + 8.5);
    }
    scene.settle();
  }
  if (view === 'materials') {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) + 2;
    materials(scene, x, y, z);
    player.position.splice(0, 3, x + 0.4, y + 6.2, z + 9);
  }
  return pose;
}
