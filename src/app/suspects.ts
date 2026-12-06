/**
 * Suspects of a lost device that a visit switches off with `?dev&gpu=`, comma-separated, so a tester
 * who can only open addresses bisects them, the game playable with each off:
 * - `notimestamps` leaves timestamp queries unasked, so dynamic resolution falls back to frame intervals;
 * - `lean` halves the largest reservations: the slots of the rings' faces in view and the sun's
 *   shadow map, 1024 texels a side.
 * `all` switches every one off. Tests name them in `GPU`.
 */
import { flag } from './dev.ts';

const SUSPECTS = ['notimestamps', 'lean'] as const;
export type Suspect = (typeof SUSPECTS)[number];

const envGpu = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.GPU;
const asked = ((typeof location !== 'undefined' ? flag('gpu') : undefined) ?? envGpu)?.split(',') ?? [];
export const off: ReadonlySet<Suspect> = new Set(SUSPECTS.filter((suspect) => asked.includes(suspect) || asked.includes('all')));

/** The suspect that leaves out each feature. */
const LEAVES: Partial<Record<GPUFeatureName, Suspect>> = { 'timestamp-query': 'notimestamps' };

/** The features of `wanted` the suspects switched off leave in. */
export const featuresOf = (wanted: readonly GPUFeatureName[]) => wanted.filter((feature) => !off.has(LEAVES[feature]!));
