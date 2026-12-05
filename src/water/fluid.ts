import type { Frame } from '@typegpu/kit';
import type { TgpuComputePass, TgpuRoot } from 'typegpu';
import { LEVEL, VOLUME } from '../world/cells.ts';
import type { Terrain } from '../terrain/terrain.ts';
import { create as createDraw } from './fluid/draw.ts';
import { create as createFar } from './fluid/far.ts';
import { create as createFoam } from './fluid/foam.ts';
import { create as createPace } from './fluid/pace.ts';
import { create as createPours } from './fluid/pours.ts';
import { create as createProbes } from './fluid/probes.ts';
import { create as createQueries } from './fluid/queries.ts';
import { create as createResidency } from './fluid/residency.ts';
import { AROUND, TILES } from './fluid/schema.ts';
import { create as createShown } from './fluid/shown.ts';
import { create as createSolver } from './fluid/solver.ts';
import { create as createSpaces } from './fluid/spaces.ts';
import { create as createState } from './fluid/state.ts';
import { create as createTiles } from './fluid/tiles.ts';

export {
  beds, boxCorners, DEEP, FACE, faceIndex, faceKind, foamChurn, frictionOf, FROTH, lineOf, SHALLOW, STORAGE_BUFFERS, tileFace, Wave, waterline, waveOf, WET,
} from './fluid/schema.ts';
export type { Grant, PourOptions } from './fluid/pours.ts';

/**
 * The water: the window's columns about the eye, which keep their slots as it moves, and the
 * awake tiles past it, each stepped beside the other and trading across their faces.
 */
export function create(root: TgpuRoot, terrain: Terrain) {
  const state = createState(root, terrain);
  const pace = createPace(root);
  const spaces = createSpaces(state);
  const solver = createSolver(state, spaces, pace);
  const far = createFar(state, spaces, pace);
  const residency = createResidency(state);
  const shown = createShown(state, pace);
  const foam = createFoam(state, shown);
  const { quads, ...drawings } = createDraw(state, shown, foam.foamAbout);
  const queries = createQueries(state, shown, spaces, far.farBesideOf);
  const probes = createProbes(state, spaces);
  /**
   * The awake tiles' kernels, which step nothing until a tile past the window wakes: `later`
   * compiles them, and no tile wakes until they are ready. A wake asked for first starts it.
   */
  const farKernels = [far.prime, far.flow, far.accept, far.move];
  let farReady = false;
  let farCompile: Promise<void> | undefined;
  const later = () => (farCompile ??= Promise.all(farKernels.map((kernel) => kernel.initAsync())).then(() => void (farReady = true)));
  const awakens = () => {
    if (!farReady) later().catch(() => {});
    return farReady;
  };
  const tiles = createTiles(state, residency, pace, awakens);
  const pours = createPours(state, tiles);
  const { hand, admit, want, remap, store, differ, seaRing } = residency;
  const { records } = state;

  return {
    cells: state.cells,
    /** The window's corner, in world columns. */
    cornerOf: state.cornerOf,
    farFlows: state.farFlows,
    ...shown,
    ...drawings,
    ...queries,
    farTileOf: far.farTileOf,
    farSpaceAt: far.farSpaceAt,
    farSpacesOf: far.farSpacesOf,
    farFloorOf: far.farFloorOf,
    farBesideOf: far.farBesideOf,
    farFallOver: far.farFallOver,
    foamAt: foam.foamAt,
    /** The power falling water spends in each window column and the white it makes there, by slot, for tests to read. */
    energies: foam.energies,
    foams: foam.foams,
    /** Records how white falling water makes each window column it lands in, for `foamAt`, into a compute pass. */
    recordFoam: (pass: TgpuComputePass) => foam.record(pass),
    /**
     * Lays the quads the window's water draws, each wet column's corners as its vertices meet them,
     * into a compute pass after `recordFoam`, whose white their churn reads. Every frame records it
     * before its first drawing of `water` or `waterDepth`.
     */
    recordQuads: (pass: TgpuComputePass) => quads.record(pass),
    /** How many steps the water takes in each 60th of a second, from the next frame: more move it in smaller strides, at the same pace. */
    get steps() {
      return pace.steps;
    },
    set steps(value: number) {
      pace.steps = value;
    },
    pour: pours.pour,
    stream: pours.stream,
    get roomy() {
      return probes.roomy;
    },
    churning: probes.churning,
    readings: probes.readings,
    waterAt: probes.waterAt,
    depthsAt: probes.depthsAt,
    surfaceAtPoint: probes.surfaceAtPoint,
    driftAt: probes.driftAt,
    currentAt: probes.currentAt,
    /** Wakes the tile at `bx, bz` past the window: its water runs from the next frame on, until it is quiet for a second. */
    wake: tiles.wake,
    awakeSlots: tiles.awakeSlots,
    /**
     * Begins a lake's reservoir over the tiles `members`, each by key with its columns' generated
     * heights, x fastest: it owns those past the window holding no water of their own, each at the
     * level `levels` gives or the generator's still level, and the fine water trades with it from
     * the next record. An edit beside a lake of water at the sea's surface finds and begins one.
     */
    startLake: tiles.startLake,
    /** Whether an edit beside a lake of water at the sea's surface finds and begins its reservoir. */
    get findsLakes() {
      return tiles.findsLakes;
    },
    set findsLakes(finds: boolean) {
      tiles.findsLakes = finds;
    },
    /** How long the last lake found took to find, in milliseconds, and its tiles, 0 where it found none. */
    get found() {
      return tiles.found;
    },
    /** The lake whose reservoir owns tiles, if one began. */
    get lake() {
      return tiles.lake;
    },
    get basinLayout() {
      return tiles.basinLayout;
    },
    /** How many awake tiles' indices the far kernels last ran over. */
    get awakeCount() {
      return tiles.awakeCount;
    },
    /**
     * The tiles given their own water so far and those refused it with the pools full; those woken,
     * put to sleep and whose slots went back; those awake and stepping now, and waiting.
     */
    get pooled() {
      return tiles.pooled;
    },

    /**
     * Runs the steps due for the frame's time, after the terrain records, and reads back the
     * columns about `x`, `z`, including their spaces at the player's height `y`.
     */
    record(frame: Frame, x: number, y: number, z: number) {
      probes.take(x, y, z);
      const due = pace.advance(frame.dt, tiles.lake?.head ?? LEVEL);
      const plan = tiles.update(frame, due, pours.running);
      if (due > 0) pours.run(due * pace.step);
      const window = VOLUME / 8;
      const pass = frame.encoder.beginComputePass();
      if (plan.handingOff) hand.with(pass).dispatchWorkgroups(plan.handingOff);
      if (plan.admitting) admit.with(pass).dispatchWorkgroups(window, window);
      if (plan.handingOff) records.store.recycle.with(pass).dispatchWorkgroups(1);
      if (plan.relisting) {
        want.with(pass).dispatchWorkgroups(window, window);
        remap.with(pass).dispatchWorkgroups(window, window);
      }
      if (plan.moved) seaRing.with(pass).dispatchWorkgroups(AROUND * AROUND);
      if (plan.priming && plan.high > 0) far.prime.with(pass).dispatchWorkgroups(plan.high);
      // The far tiles step beside the window's, each reading the other's flows across their faces
      for (let n = 0; n < due; n++) {
        solver.flow.with(pass).dispatchWorkgroups(window, window);
        if (plan.high > 0) far.flow.with(pass).dispatchWorkgroups(plan.high);
        solver.accept.with(pass).dispatchWorkgroups(window, window);
        if (plan.high > 0) far.accept.with(pass).dispatchWorkgroups(plan.high);
        solver.move.with(pass).dispatchWorkgroups(window, window);
        if (plan.high > 0) far.move.with(pass).dispatchWorkgroups(plan.high);
      }
      if (plan.writing > 0) store.with(pass).dispatchWorkgroups(plan.writing);
      if (plan.packing) differ.with(pass).dispatchWorkgroups(TILES * TILES);
      probes.probe.with(pass).dispatchWorkgroups(1);
      pass.end();
      tiles.finish(frame, plan);
      probes.capture(frame);
      terrain.water.captureConfirmations(frame);
    },

    initAsync: () =>
      Promise.all(
        [hand, admit, want, remap, store, differ, seaRing, solver.flow, solver.accept, solver.move, probes.probe, ...foam.pipelines, quads].map(
          (kernel) => kernel.initAsync(),
        ),
      ),
    /**
     * Compiles the awake tiles' kernels, which the first frames do without: until they are ready,
     * tiles past the window wait to wake, their faces closed. Resolves once they are.
     */
    later,
    /** Whether the awake tiles' kernels are compiled, so tiles past the window wake. */
    get awakens() {
      return farReady;
    },

    destroy() {
      state.destroy();
      foam.destroy();
      quads.destroy();
      probes.destroy();
      tiles.destroy();
    },
  };
}

export type Fluid = ReturnType<typeof create>;
