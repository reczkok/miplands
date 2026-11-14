import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { halvesOf, stage } from './shoot.ts';
import { VIEWS } from '../src/views.ts';
import { place } from './shoot.ts';

/** The scene's linear colour over `dusk-lakes`, before the exposure, for the air's stripes across its lakes. */
it('saves the dusk lakes in linear light', async () => {
  const shot = await stage(1280, 720);
  await place(shot, VIEWS.find(({ name }) => name === 'dusk-lakes')!);
  const values = await halvesOf(shot.root, shot.root.unwrap(shot.loam.screen.textures.hdr)!);
  writeFileSync(`shots/hdr-${process.env.LABEL ?? 'now'}.f32`, values);
  shot.destroy();
}, 300_000);
