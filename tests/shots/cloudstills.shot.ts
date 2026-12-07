import { it } from 'vitest';
import { facing } from '../../src/sim/player.ts';
import { QUALITY, SPAWN } from '../../src/app/scene.ts';
import { HOURS } from '../../src/render/sky.ts';
import type { View } from '../../src/app/views.ts';
import { place, savePng, stage } from '../shoot.ts';

/**
 * 1:1 stills of the cloud field for before and after comparisons at 2560×1440: the start's vista,
 * the cruise's view, the horizon, a flight and the far levels' hand-overs (the fine level's
 * morph at 4,800–6,400 cells, the baked sun's at 7,000–7,800), at golden hour and noon. QUALITY
 * picks the preset, VIEWS some views, OUT the folder for `<view>-<hour>.png`.
 */
const [, NOON, GOLDEN] = HOURS;
const [ex, , ez] = SPAWN.position;
const [ax, , az] = facing(SPAWN.yaw, 0);
const PLACES: Omit<View, 'hour'>[] = [
  { name: 'vista', at: [ex, ez], height: 760, yaw: SPAWN.yaw, pitch: 0.05 },
  { name: 'cruise', at: [3700, -2600], lift: 30, yaw: Math.atan2(1100, 3600), pitch: -0.12 },
  { name: 'horizon', at: [ex, ez], lift: 2, yaw: SPAWN.yaw, pitch: 0.06 },
  { name: 'flight', at: [ex + ax * 2400, ez + az * 2400], height: 720, yaw: SPAWN.yaw, pitch: 0.03 },
  { name: 'handover', at: [ex, ez], height: 1400, yaw: SPAWN.yaw + 0.6, pitch: -0.1 },
];

it('shoots the clouds 1:1', async () => {
  const preset = (process.env.QUALITY ?? 'medium') as keyof typeof QUALITY;
  const only = process.env.VIEWS?.split(',');
  const out = process.env.OUT ?? 'clouds-stills';
  const shot = await stage(2560, 1440, { ...QUALITY[preset], aim: false, clouds: true, seeded: true });
  try {
    shot.scene.freezeHour();
    for (const look of PLACES.filter(({ name }) => !only || only.includes(name))) {
      for (const [hour, label] of [
        [GOLDEN, 'golden'],
        [NOON, 'noon'],
      ] as const) {
        await place(shot, { ...look, hour });
        await shot.run(30);
        savePng(`${out}/${look.name}-${label}`, 2560, 1440, await shot.pixels());
      }
    }
  } finally {
    shot.destroy();
  }
}, 1_800_000);
