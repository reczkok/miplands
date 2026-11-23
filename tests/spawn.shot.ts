import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gltf } from '@typegpu/kit';
import { PNG } from 'pngjs';
import { expect, it } from 'vitest';
import { PARTS, type Characters } from '../src/people.ts';
import { HEIGHT, RADIUS } from '../src/player.ts';
import { QUALITY } from '../src/scene.ts';
import { outputPath, stage } from './shoot.ts';

/**
 * A fresh world from the normal spawn with the light, the town, fire and the founding party, as the
 * game loads with `?light&town&fire&found`: once the first monument stands under the player, the
 * body is clear of the land and W walks it off the top, even when the volume takes in its column
 * after the stamp is laid.
 */
async function characters(): Promise<Characters> {
  const fetchFile = async (url: string | URL) => new Response(readFileSync(fileURLToPath(url)));
  const models = await Promise.all(['a', 'b'].map((name) => gltf.load(new URL(`../public/town/characters/character-${name}.glb`, import.meta.url).href, { parts: PARTS, fetch: fetchFile as typeof fetch })));
  return {
    models,
    decode: async (image) => {
      const png = PNG.sync.read(Buffer.from(image.bytes));
      return { width: png.width, height: png.height, pixels: new Uint8Array(png.data) };
    },
  };
}

it('walks off the first monument from the spawn', { timeout: 600_000 }, async () => {
  const shot = await stage(320, 180, { ...QUALITY.medium, light: true, town: true, fire: true, found: true, characters: await characters(), seeded: true });
  try {
    const { loam } = shot;
    const { player, blocks } = loam;
    const light = loam.light!;
    // In a browser the land is still arriving when the first monument's stamp is laid: the volume
    // takes in its column a second later, and loading frames come 0.1 s apart
    const { holds, top } = blocks;
    let late = 0;
    const arriving = (x: number, z: number) => {
      const first = light.monuments[0];
      return first !== undefined && late < 10 && Math.abs(x - first.x) <= 5 && Math.abs(z - first.z) <= 5;
    };
    blocks.holds = (x, z) => !arriving(x, z) && holds(x, z);
    blocks.top = (x, z) => (arriving(x, z) ? undefined : top(x, z));
    let frames = 0;
    for (; frames < 900 && !(light.monuments.length && light.standing === undefined && light.nodes.length && late >= 10); frames++) {
      await shot.run(1, 0.1);
      if (light.monuments.length) late++;
    }
    Object.assign(blocks, { holds, top });
    await shot.run(10, 0.1);
    await shot.run(30, 1 / 30);
    const body = () => {
      const [px, py, pz] = player.position;
      const cells: string[] = [];
      for (let x = Math.floor(px - RADIUS); x <= Math.floor(px + RADIUS); x++)
        for (let y = Math.floor(py); y <= Math.floor(py + HEIGHT - 1e-5); y++)
          for (let z = Math.floor(pz - RADIUS); z <= Math.floor(pz + RADIUS); z++) if (blocks.solid(x, y, z)) cells.push(`${x},${y},${z}:${blocks.get(x, y, z)}`);
      return cells;
    };
    const first = light.monuments[0]!;
    const log: unknown[] = [{ monument: { x: first.x, z: first.z, top: first.top }, frames }];
    const start = [...player.position];
    loam.pace = Number(process.env.PACE ?? 8);
    for (const wait of [0, 2, 5, 10, 20]) {
      player.position.splice(0, 3, ...start);
      await shot.run(wait * 30, 1 / 30);
      const at = [...player.position];
      const embedded = body();
      player.keys.add('KeyW');
      await shot.run(60, 1 / 30);
      player.keys.delete('KeyW');
      const walked = Math.hypot(player.position[0] - at[0]!, player.position[2] - at[2]!);
      log.push({ wait, at, flying: player.flying, grounded: player.grounded, embedded, walked, to: [...player.position], carrying: (loam as { founding?: { carrying?: boolean } }).founding?.carrying });
    }
    writeFileSync(outputPath('spawn.json'), JSON.stringify(log, null, 1));
    for (const one of log.slice(1) as { embedded: string[]; walked: number }[]) {
      expect(one.embedded).toEqual([]);
      expect(one.walked).toBeGreaterThan(2);
    }
  } finally {
    shot.destroy();
  }
});
