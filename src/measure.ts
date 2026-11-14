import type { GpuDebug } from '@typegpu/kit/debug';
import { SPAWN, type Loam } from './scene.ts';
import { DAWN, hover, VIEWS, type View } from './views.ts';

const find = (name: string) => VIEWS.find((view) => view.name === name)!;

/** The views a frame is timed in: the start at dawn and noon, the summit at dawn, and three wide views of the far land. */
export const TIMED: View[] = [
  find('hero-dawn'),
  find('hero-noon'),
  { ...find('summit'), name: 'summit-dawn', hour: DAWN, lift: 4, pitch: -0.1 },
  find('ridges'),
  find('canyon-country'),
  find('forest'),
  find('shore'),
  find('wood-floor'),
  find('feet'),
];

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

/** Moves the running game's eye to a view, flying, and lets the land arrive and the picture settle. */
async function placeLive(loam: Loam, view: View) {
  const { player, blocks } = loam;
  const [x, z] = (view.at ?? [SPAWN.position[0], SPAWN.position[2]]).map(Math.floor) as [number, number];
  if (!player.flying) player.toggleFlying();
  loam.day.hour = view.hour;
  player.position.splice(0, 3, x + 0.5, 100, z + 0.5);
  player.face(view.yaw ?? SPAWN.yaw, view.pitch ?? SPAWN.pitch);
  for (let n = 0; n < 150 && !(blocks.ready && blocks.ground(x, z) > 0); n++) await wait(100);
  await wait(100);
  const ground = blocks.ground(x, z);
  hover(player, ground, view.height === undefined ? (view.lift ?? 0) : Math.max(2, view.height - ground));
  await wait(1500);
  loam.day.hour = view.hour;
  loam.settle();
  await wait(400);
}

const median = (values: readonly number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(middle)]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
};

/**
 * Times the frame in each view, its slowest too, and each of the main pass's parts two ways, and
 * gives the faces each region lists there and how many were lost to its capacity.
 *
 * - Off: the whole frame's median GPU time minus the frame's with the part left out, from runs
 *   alternating with and without it, `pairs` of each. A part that hides others reads a little
 *   low, as what it hid is shaded in its place. Round 16's acceptance reads this figure.
 * - Split, a first look: the main pass as a pass per part. The tile renderer shades only the
 *   visible surface within a pass, so split apart an early part shades pixels a later part would
 *   have hidden, reads high, and the parts add up to more than the whole. Each is shown as its own
 *   time and as its share of the split parts applied to the whole main pass.
 *
 * A part whose two figures differ by more than a fifth is marked.
 */
export async function timeViews(loam: Loam, debug: GpuDebug, options: { names?: readonly string[]; seconds?: number; pairs?: number } = {}) {
  const { names, seconds = 1, pairs = 2 } = options;
  /**
   * A measurement's median and slowest GPU milliseconds, or undefined when the GPU returned no
   * timed frames, as under load from elsewhere.
   */
  const measure = async () => {
    const measured = await debug.measure({ seconds, dt: 1 / 60, detail: 'group' }).catch(() => undefined);
    return measured?.gpu ? { gpu: measured.gpu.median, slowest: measured.gpu.max, parts: measured.parts } : undefined;
  };
  const range = (values: readonly number[]) => `${Math.min(...values).toFixed(2)} to ${Math.max(...values).toFixed(2)}`;
  const lines = ['ms; off = whole minus without the part, alternating; split = own pass (share of the whole main pass)'];
  for (const view of TIMED.filter(({ name }) => !names || names.includes(name))) {
    await placeLive(loam, view);
    loam.splitMain(true);
    await wait(400);
    const split = await measure();
    loam.splitMain(false);
    await wait(200);
    const wholes: number[] = [];
    let slowest = 0;
    const mains: number[] = [];
    const off = new Map<string, number[]>();
    let dropped = split ? 0 : 1;
    for (const part of loam.parts) {
      const differences: number[] = [];
      for (let pair = 0; pair < pairs; pair++) {
        const whole = await measure();
        loam.omitPart(part);
        await wait(200);
        const without = await measure();
        loam.omitPart();
        await wait(200);
        if (!whole || !without) {
          dropped++;
          continue;
        }
        wholes.push(whole.gpu);
        slowest = Math.max(slowest, whole.slowest);
        const main = whole.parts.find(({ name }) => name === 'main');
        if (main) mains.push(main.ms);
        differences.push(whole.gpu - without.gpu);
      }
      off.set(part, differences);
    }
    const main = mains.length > 0 ? median(mains) : Number.NaN;
    const splitParts = split?.parts.filter(({ name }) => loam.parts.includes(name)) ?? [];
    const splitMain = splitParts.reduce((sum, { ms }) => sum + ms, 0);
    const whole = wholes.length > 0 ? `${median(wholes).toFixed(2)} (${range(wholes)}) over ${wholes.length} runs, slowest frame ${slowest.toFixed(2)}` : 'untimed';
    const drops = dropped > 0 ? `; ${dropped} untimed runs left out` : '';
    lines.push(`${view.name}: whole gpu ${whole}, main pass ${main.toFixed(2)}; split gpu ${split?.gpu.toFixed(2) ?? 'untimed'}, its parts ${splitMain.toFixed(2)}${drops}`);
    const { faces, lost } = loam.stats();
    lines.push(`  faces by region ${faces.map((count) => count.toLocaleString('en')).join(' ')}; lost ${lost.reduce((sum, count) => sum + count, 0)}`);
    for (const part of loam.parts) {
      const differences = off.get(part)!;
      const offMs = differences.length > 0 ? median(differences) : Number.NaN;
      const splitMs = splitParts.find(({ name }) => name === part)?.ms ?? Number.NaN;
      const share = (splitMs * main) / splitMain;
      const marked = Math.abs(share - offMs) > 0.2 * Math.max(Math.abs(offMs), Math.abs(share)) ? '  *' : '';
      const spread = differences.length > 0 ? ` (${range(differences)})` : '';
      lines.push(`  ${part.padEnd(9)} off ${offMs.toFixed(2)}${spread}  split ${splitMs.toFixed(2)} (${share.toFixed(2)})${marked}`);
    }
  }
  return lines.join('\n');
}
