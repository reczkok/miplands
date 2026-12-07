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
  beds,
  boxCorners,
  DEEP,
  FACE,
  faceIndex,
  faceKind,
  foamChurn,
  frictionOf,
  FROTH,
  lineOf,
  SHALLOW,
  STORAGE_BUFFERS,
  tileFace,
  Wave,
  waterline,
  waveOf,
  WET,
} from './fluid/schema.ts';
export type { Grant, PourOptions } from './fluid/pours.ts';

/** The moving window and the awake tiles outside it exchange water across their shared faces */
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

  /** A wake request can start compilation. Faces stay closed until all four kernels are ready */
  const farKernels = [far.prime, far.flow, far.accept, far.move];
  let farReady = false;
  let farCompile: Promise<void> | undefined;
  const later = () =>
    (farCompile ??= Promise.all(farKernels.map((kernel) => kernel.initAsync())).then(() => {
      farReady = true;
    }));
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
    energies: foam.energies,
    foams: foam.foams,
    recordFoam: (pass: TgpuComputePass) => foam.record(pass),
    /** Record after foam and before either water draw. Both draws read the same corners */
    recordQuads: (pass: TgpuComputePass) => quads.record(pass),

    /** Substeps per 1/60 s of simulated water time */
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

    wake: tiles.wake,
    awakeSlots: tiles.awakeSlots,
    /**
     * Member heights are in column order, x fastest. The reservoir supplies tiles outside the window
     * that have no water of their own, starting with the next simulation step
     */
    startLake: tiles.startLake,
    /** Edits beside water at sea level can trigger lake discovery */
    get findsLakes() {
      return tiles.findsLakes;
    },
    set findsLakes(finds: boolean) {
      tiles.findsLakes = finds;
    },
    /** Duration in milliseconds and tile count of the last lake search */
    get found() {
      return tiles.found;
    },
    get lake() {
      return tiles.lake;
    },
    get basinLayout() {
      return tiles.basinLayout;
    },
    get awakeCount() {
      return tiles.awakeCount;
    },
    get pooled() {
      return tiles.pooled;
    },

    /** Record after terrain so the solver sees the current beds and intervals */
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

      // Both regions must finish each phase before either reads flux across their shared faces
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
        [
          hand,
          admit,
          want,
          remap,
          store,
          differ,
          seaRing,
          records.store.recycle,
          terrain.water.release,
          solver.flow,
          solver.accept,
          solver.move,
          probes.probe,
          ...foam.pipelines,
          quads,
        ].map((kernel) => kernel.initAsync()),
      ),
    later,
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
