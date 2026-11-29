import { Kind } from '../src/cells.ts';
import { SPAWN, type Loam } from '../src/scene.ts';
import type { View } from '../src/views.ts';
import { place, type stage } from './shoot.ts';

// The two breaks run obliquely through the bank. Its sandy seam comes out below the turf.
function terrace(loam: Loam, x: number, y: number, z: number) {
  for (let u = -12; u <= 13; u++) {
    const rim = Math.floor(u * 0.46) + (u >= 1 && u <= 4 ? 1 : 0);
    for (let v = -12; v <= 9; v++) {
      const across = v - rim;
      const height = across < -1 ? 5 : across < 1 ? 3 : across < 2 ? 2 : across < 4 ? 1 : 0;
      const ground = loam.blocks.ground(x + u, z + v) - 1;
      for (let h = -2; h <= Math.max(height, ground - y); h++) {
        let kind: number = Kind.air;
        if (h <= height) {
          const vein = u - 2 * h;
          kind = vein < -7 || (vein >= -3 && vein <= -1) ? Kind.stone : Kind.soil;
          if ((h <= 1 && u > -2) || (h === 2 && u > 0) || (h === 3 && u >= 2 && u <= 4)) kind = Kind.sand;
          if (h === height) {
            if ((height >= 5 && (across < -2 || u < -2 || u > 1)) || (height <= 1 && (u < 1 || u > 4)) || (height === 3 && u > 3)) kind = Kind.grass;
            else if (kind === Kind.soil && (u < 0 || u > 4)) kind = Kind.coarse;
            else if (kind === Kind.stone && (u + v) % 3 === 0) kind = Kind.gravel;
          }
        }
        if (loam.blocks.get(x + u, y + h, z + v) !== kind) loam.put(x + u, y + h, z + v, kind);
      }
    }
  }
}

// Two cells across each sample show the face variation and leave room to see the top and side.
function materials(loam: Loam, x: number, y: number, z: number) {
  const samples = [
    [Kind.snow, Kind.clay, Kind.ash, Kind.basalt, Kind.stone],
    [Kind.podzol, Kind.moss, Kind.coarse, Kind.gravel, Kind.grass],
    [Kind.sand, Kind.wood, Kind.oakBark, Kind.leaf, Kind.soil],
  ];
  for (const [row, kinds] of samples.entries()) {
    for (const [column, kind] of kinds.entries()) {
      for (let u = 0; u < 2; u++) {
        for (let v = 0; v < 2; v++) {
          for (let h = 0; h <= 2 * row + 1; h++) loam.put(x - 5 + 2 * column + u, y + h, z - 2 * row + v, kind);
        }
      }
    }
  }
}

// A shallow inlet with a mineral spring on its shingle shelf, looking out across the water.
function bank(loam: Loam, x: number, z: number) {
  for (let u = -13; u <= 14; u++) {
    const lip = Math.round(0.33 * u + 1.8 * Math.cos(u * 0.25));
    for (let v = -9; v <= 9; v++) {
      const inland = v - lip;
      const height = Math.min(43, 39 + Math.floor((inland + 1) / 2.5));
      const ground = loam.blocks.ground(x + u, z + v);
      for (let y = 36; y <= Math.max(height, ground - 1); y++) {
        let kind: number = y > height ? Kind.air : Kind.sand;
        if (y <= height && u < -1 && inland > -3 && inland < 4) kind = Kind.gravel;
        if (y === height && inland >= 5) kind = u < -3 ? Kind.moss : Kind.grass;
        if (loam.blocks.get(x + u, y, z + v) !== kind) loam.put(x + u, y, z + v, kind);
      }
    }
  }
  loam.put(x - 3, 40, z + 2, Kind.spring);
  // A young birch leans off the bank. Its solid leaf faces meet the existing leaf cut-outs.
  for (let h = 41; h <= 45; h++) loam.put(x - 8, h, z + 1, Kind.bark);
  loam.put(x - 7, 45, z + 1, Kind.bark);
  for (const [u,h,v] of [[-9,45,1],[-8,46,1],[-7,46,1],[-6,45,1],[-7,45,0],[-8,46,2],
                           [-9,46,0],[-8,47,1],[-7,46,0],[-6,46,0]] as const) {
    loam.put(x + u, h, z + v, Kind.birch);
  }
  for (const [u, v] of [[2, 4], [3, 4], [4, 5]] as const) loam.put(x + u, 41, z + v, Kind.palmBark);
}

// A cut in a basalt sill exposes a clay ledge. A lamp just inside the recess lights the soffit.
function cliff(loam: Loam, x: number, y: number, z: number) {
  for (let u = -13; u <= 13; u++) {
    const front = Math.floor(u * 0.18) + (u < -4 ? 1 : 0);
    for (let v = -8; v <= 10; v++) {
      const back = front - v;
      const high = back >= 2 ? 8 : back >= 0 ? 6 : back === -1 ? 2 : 0;
      for (let h = -1; h <= Math.max(high, loam.blocks.ground(x + u, z + v) - y); h++) {
        const mouth = u >= -4 && u <= 1 && h > 0 && h <= (u === 1 || u === -4 ? 3 : 4) && back < 4;
        let kind: number = Kind.air;
        if (h <= high && !mouth) {
          kind = h <= 0 ? (u > 2 ? Kind.gravel : Kind.ash) : Kind.basalt;
          if (back >= 3 && h < 4) kind = (u + h) % 4 === 0 ? Kind.glass : Kind.bedrock;
          if (h >= 4 && h + Math.floor(u / 4) < 7) kind = Kind.clay;
          if (h === high && h >= 6) kind = u < 3 ? Kind.moss : Kind.podzol;
          if (back === 0 && u < -5 && h >= 1 && h < 4) kind = Kind.glass;
        }
        if (loam.blocks.get(x + u, y + h, z + v) !== kind) loam.put(x + u, y + h, z + v, kind);
      }
    }
  }
  loam.put(x - 3, y + 2, z - 3, Kind.lamp);
  loam.put(x - 3, y + 1, z - 3, Kind.stone);
}

const views: Record<string, View> = {
  bank: { name: 'spring shore', at: [3802, -2776], hour: 14.2, yaw: 0.42, pitch: -0.44, lift: 7 },
  cliff: { name: 'basalt recess', at: [3853, -2726], hour: 14.2, yaw: 0.22, pitch: -0.06, lift: 8 },
  materials: { name: 'materials', at: [3853, -2726], hour: 13.2, yaw: 0.03, pitch: -0.45, lift: 9 },
  close: { name: 'terrace', at: [3853, -2726], hour: 13.2, yaw: -0.47, pitch: -0.48, lift: 8 },
  mid: { name: 'shore', at: [3854, -2732], hour: 14.2, yaw: 0.94, pitch: -0.19, lift: 5 },
  wide: { name: 'lake', at: [3864, -2684], hour: 14.2, yaw: SPAWN.yaw, pitch: -0.19, lift: 53 },
};
export async function compose(shot: Awaited<ReturnType<typeof stage>>, view: string) {
  const { loam } = shot;
  const { player, blocks } = loam;
  const pose = views[view]!;
  await place(shot, pose);
  loam.day.hour = pose.hour;
  if (!loam.frozen.hour) loam.freezeHour();
  if (view === 'close') {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) - 1;
    terrace(loam, x, y, z);
    player.position.splice(0, 3, x - 2.7, y + 5.9, z + 6.5);
  }
  if (view === 'bank' || view === 'cliff') {
    const [x, z] = pose.at!;
    if (view === 'bank') {
      bank(loam, x, z);
      player.position.splice(0, 3, x + 2.2, 43.2, z + 8.6);
    } else {
      const y = blocks.ground(x, z) - 1;
      cliff(loam, x, y, z);
      player.position.splice(0, 3, x + 1.3, y + 2.5, z + 8.5);
    }
    loam.settle();
  }
  if (view === 'materials') {
    const [x, z] = pose.at!;
    const y = blocks.ground(x, z) + 2;
    materials(loam, x, y, z);
    player.position.splice(0, 3, x + 0.4, y + 6.2, z + 9);
  }
  return pose;
}
