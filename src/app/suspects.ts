// Set ?dev&gpu=notimestamps,lean to isolate driver failures. Captures read the same list from GPU
import { flag } from './dev.ts';

const SUSPECTS = ['notimestamps', 'lean'] as const;
export type Suspect = (typeof SUSPECTS)[number];

const envGpu = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.GPU;
const asked = ((typeof location !== 'undefined' ? flag('gpu') : undefined) ?? envGpu)?.split(',') ?? [];
export const off: ReadonlySet<Suspect> = new Set(SUSPECTS.filter((suspect) => asked.includes(suspect) || asked.includes('all')));

const LEAVES: Partial<Record<GPUFeatureName, Suspect>> = { 'timestamp-query': 'notimestamps' };

export const featuresOf = (wanted: readonly GPUFeatureName[]) => wanted.filter((feature) => !off.has(LEAVES[feature]!));
