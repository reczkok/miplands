import layers from '../art/layers.json';
import drawings from '../art/drawn.json';
import { Kind } from './cells.ts';

const asked = new URLSearchParams(globalThis.location?.search).get('art');
export const bracken = asked === 'bracken';
export const drawn = bracken || asked === 'tarn';
export const hewn = asked === 'hewn';
export const strata = asked === 'strata';
export const reliefArt = asked === 'relief';
export const printArt = asked === 'print';
export const direction = asked === 'smooth' ? 'smooth' : asked === 'crisp' || drawn || hewn || strata || reliefArt || printArt ? 'crisp' : 'baseline';
export const painted = direction !== 'baseline';
export const texels = direction === 'crisp' ? 32 : direction === 'smooth' ? 128 : 16;
const strip = drawn ? asked : strata ? 'strata' : reliefArt ? 'relief' : direction;
export const stripName = painted ? `blocks-${strip}.png` : 'blocks.png';
export const layerCount = layers.length;
export const drawnCount = drawings.length;
const sourceName: Record<string, string> = { 'soil-top': 'soil', 'soil-pocket': 'soil', 'stone-top': 'stone', 'stone-shelf': 'stone', turf: 'grass' };
export const drawnSlots = layers.map(name => drawings.indexOf(sourceName[name] ?? name));
export const endGrain = [0.21, 0.13, 0.064] as const;
export function layer(name: string) {
  const index = layers.indexOf(name);
  if (index < 0) throw new Error(`Missing block art layer: ${name}`);
  return index;
}

// Top and side of each kind. The other tree species borrow the trial's bark and leaves.
const faces: Record<keyof typeof Kind, string | readonly [top: string, side: string]> = {
  air: 'soil', soil: ['soil-top', 'soil'], stone: ['stone-top', 'stone'], sand: 'sand',
  grass: ['turf', 'grass-side'], lamp: 'lamp', wood: ['end', 'bark'], leaf: 'leaf', snow: 'snow',
  fir: 'leaf', birch: 'leaf', rust: 'leaf', bark: 'bark', ash: 'ash', clay: 'clay', glass: 'basalt',
  basalt: 'basalt', oakBark: 'bark', giantBark: 'bark', palmBark: 'bark', frond: 'leaf', bedrock: 'basalt',
  podzol: ['podzol', 'grass-side'], moss: ['moss', 'grass-side'], coarse: 'coarse', gravel: 'gravel',
  spring: ['stone-top', 'stone'], drain: 'lamp',
};
export const faceLayers: (readonly [number, number])[] = [];
for (const key of Object.keys(Kind) as (keyof typeof Kind)[]) {
  const face = faces[key];
  const [top, side] = typeof face === 'string' ? [face, face] : face;
  faceLayers[Kind[key]] = [layer(top), layer(side)];
}
