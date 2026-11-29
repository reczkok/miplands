import { readFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { expect, it } from 'vitest';
import layers from '../art/layers.json';
import drawings from '../art/drawn.json';
import { drawnSlots, faceLayers } from '../src/art.ts';
import brackenManifest from '../art/bracken-faces.json';
import { brackenFaces, brackenTiles, unpackBracken } from '../src/bracken.ts';
import { KINDS } from '../src/cubes.ts';
import { Kind } from '../src/cells.ts';

it('routes every kind to a painted top and side', () => {
  for (const kind of Object.values(Kind)) {
    for (const id of faceLayers[kind]!) expect(layers[id]).toBeDefined();
  }
  expect(faceLayers[Kind.grass]!.map((id) => layers[id])).toEqual(['turf', 'grass-side']);
  expect(faceLayers[Kind.wood]!.map((id) => layers[id])).toEqual(['end', 'bark']);
});

it.each(['crisp', 'smooth'])('keeps the composed mean of each %s face at the land colour', (direction) => {
  const strip = PNG.sync.read(readFileSync(new URL(`../public/blocks-${direction}.png`, import.meta.url)));
  expect(strip.height).toBe(strip.width * layers.length);
  const area = strip.width ** 2;
  for (const [layer, name] of layers.entries()) {
    let brightness = 0;
    let pigment = 0;
    let coverage = 0;
    for (let n = 0; n < area; n++) {
      const i = 4 * (layer * area + n);
      const light = strip.data[i]! / 127.5;
      brightness += light;
      pigment += light * (strip.data[i + 2]! / 127.5 - 1);
      coverage += Number(strip.data[i + 1]! > 0);
    }
    expect(Math.abs(brightness / area - 1), name).toBeLessThan(0.005);
    expect(Math.abs(pigment / area), name).toBeLessThan(0.005);
    if (name === 'grass-side' || name === 'lamp' || name === 'leaf') {
      expect(coverage, name).toBeGreaterThan(0);
      expect(coverage, name).toBeLessThan(area);
    } else expect(coverage, name).toBe(0);
  }
});

it.each(['strata', 'relief'])('stores the %s field behind the original Crisp material layers', (name) => {
  const read = (strip: string) => PNG.sync.read(readFileSync(new URL(`../public/blocks-${strip}.png`, import.meta.url)));
  const base = read('crisp');
  const study = read(name);
  expect(study.width).toBe(base.width);
  expect(study.height).toBe(base.height + (name === 'strata' ? 1 : layers.length) * study.width);
  expect(study.data.subarray(0, base.data.length).equals(base.data)).toBe(true);
  const field = study.data.subarray(base.data.length);
  const rises = new Set<number>();
  for (let i = 0; i < field.length; i += 4) {
    if (field[i + 3] !== 255) throw new Error('A canvas-decoded data layer must be opaque');
    rises.add(field[i]!);
  }
  if (name === 'relief') expect([...rises].sort((a, b) => a - b)).toEqual([0, 51, 102, 153, 204, 255]);
  else expect(rises.size).toBeGreaterThan(6);
});

it('preserves every RGB texel in the Tarn drawings', () => {
  const name = 'tarn';
  const read = (path: string) => PNG.sync.read(readFileSync(new URL(path, import.meta.url)));
  const crisp = read('../public/blocks-crisp.png');
  const strip = read(`../public/blocks-${name}.png`);
  const width = strip.width;
  expect(width).toBe(crisp.width);
  expect(strip.height).toBe(width * (layers.length + drawings.length + 1));
  expect(strip.data.subarray(0, crisp.data.length).equals(crisp.data)).toBe(true);
  const linear = Array.from({ length: 256 }, (_, i) => {
    const s = i / 255;
    return Math.round(255 * (s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4));
  });
  for (const [index, material] of drawings.entries()) {
    expect(drawnSlots[layers.indexOf(material)]).toBe(index);
    const sprite = read(`../art/${name}/${material}.png`);
    expect([sprite.width, sprite.height]).toEqual([32, 32]);
    const slot = layers.length + index;
    let exact = true;
    for (let y = 0; y < width; y++) {
      for (let x = 0; x < width; x++) {
        const pixel = 4 * ((slot * width + y) * width + x);
        const src = 4 * (Math.floor(y * 32 / width) * 32 + Math.floor(x * 32 / width));
        for (let c = 0; c < 3; c++) exact &&= strip.data[pixel + c] === linear[sprite.data[src + c]!];
        exact &&= strip.data[pixel + 3] === 255;
      }
    }
    expect(exact, material).toBe(true);
  }
  expect(faceLayers[Kind.grass]!.map(id => drawings[drawnSlots[id]!])).toEqual(['grass', 'grass-side']);
  const mask = strip.data.subarray((layers.length + drawings.length) * width * width * 4);
  const cap = Array.from({ length: width * width }, (_, i) => mask[i * 4]);
  expect(new Set(cap)).toEqual(new Set([0, 255]));
  expect(cap.slice(0, width)).toEqual(Array(width).fill(255));
  expect(cap.slice(-width)).toEqual(Array(width).fill(0));
});

it('routes every visible Bracken kind and every hotbar item to its authored faces', () => {
  const visible = Object.keys(Kind).filter(key => key !== 'air');
  expect(Object.keys(brackenManifest).sort()).toEqual(visible.sort());
  for (const [kind, face] of Object.entries(brackenManifest)) {
    const slots = brackenFaces[Kind[kind as keyof typeof Kind]]!;
    expect(slots.map(i => brackenTiles[i])).toEqual(typeof face === 'string' ? [face, face, face] : face);
  }
  expect(KINDS.map(kind => brackenTiles[brackenFaces[kind]![0]])).toEqual(
    ['soil', 'stone', 'sand', 'grass', 'lamp-cap', 'end', 'leaf', 'spring', 'drain']);
});

it('uploads the native Bracken pigment, its per-face masks and the original leaf cut-out', () => {
  const read = (path: string) => PNG.sync.read(readFileSync(new URL(path, import.meta.url)));
  const disk = read('../public/blocks-bracken.png');
  const world = unpackBracken(disk);
  const width = world.width;
  expect([disk.width, disk.height]).toEqual([64, (brackenTiles.length + 1) * 32]);
  expect(world.height).toBe((brackenTiles.length + 1) * width);
  const linear = Array.from({ length: 256 }, (_, v) => {
    const s = v / 255;
    return Math.round(255 * (s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4));
  });
  for (const [index, tile] of brackenTiles.entries()) {
    const source = read(`../art/bracken/${tile}.png`);
    expect([source.width, source.height]).toEqual([32, 32]);
    const alpha = new Set<number>();
    let exact = true;
    for (let y = 0; y < width; y++) {
      for (let x = 0; x < width; x++) {
        const sx = Math.floor(x / 4), sy = Math.floor(y / 4);
        const pixel = ((index * width + y) * width + x) * 4;
        const texel = (sy * 32 + sx) * 4;
        for (let c = 0; c < 3; c++) exact &&= world.data[pixel + c] === linear[source.data[texel + c]!];
        const aux = world.data[pixel + 3]!;
        exact &&= aux === disk.data[((index * 32 + sy) * 64 + sx + 32) * 4];
        alpha.add(aux);
      }
    }
    expect(exact, tile).toBe(true);
    if (tile === 'grass-side' || tile === 'lamp' || tile === 'lamp-cap') expect(alpha, tile).toEqual(new Set([0, 255]));
    else if (tile === 'lamp-base') expect(alpha).toEqual(new Set([0]));
    else expect(alpha.size, tile).toBeGreaterThan(1);
  }
  const crisp = read('../public/blocks-crisp.png');
  const mask = layers.indexOf('leaf') * width * width * 4;
  let same = true;
  for (let i = 0; i < width * width; i++) {
    const dst = 4 * (brackenTiles.length * width * width + i);
    same &&= world.data[dst + 1] === crisp.data[mask + 4*i + 1];
  }
  expect(same).toBe(true);
});
