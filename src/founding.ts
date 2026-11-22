import { instances, meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import type { TgpuRoot } from 'typegpu';
import { quat, vec3 } from 'wgpu-matrix';
import { cellOf, columnKey, dwelt, type House } from './houses.ts';
import { facing, type Player } from './player.ts';
import { gable } from './props.ts';
import type * as townOf from './town.ts';
import type { Carry } from './walkers.ts';

/**
 * Toy 6, behind `?found`: a full town offers to found another. It builds a painted gable on
 * trestles beside its square, the only sign, and it waits. The player lifts it as they lift a
 * star's core and carries it in flight; set down on open ground the dawn light reaches, it stakes a
 * hearthstone, and a party leaves with a cart of timber and the gable, on the town's own walk. At
 * the hearthstone they found a second town, the same town code again, whose first house takes the
 * gable as its front. Set down anywhere else it stays carried, and one line says why.
 */

type V3 = [number, number, number];
type Town = ReturnType<typeof townOf.create>;

/** A town offers once it has this many houses lived in and this many logs to spare. */
const OFFER = { houses: 12, logs: 8 };
/** How far a new hearth must stand from a town's, and how far the town's walks search out. */
const APART = 110;
const REACH = 250;
/** The steepest a hearth's ground may run across its square, and how clear of trees it must be. */
const STEEP = 3;
const CLEAR = 3;
/** How far from the player the gable is held and set down, and how far they reach to lift it. */
const HELD = { out: 4.6, below: 0.9 };
const SET = 4;
const LIFTS = 6;
/** What the party carries: the gable, the cart of timber, then logs and a basket. */
const PARTY: readonly Carry[] = ['beam', 'barrow', 'log', 'log', 'basket'];
/** The painted gable's width across its foot, and its paint. */
const WIDE = 3.4;
const PAINT = { board: [0.72, 0.52, 0.26] as V3, field: [0.52, 0.12, 0.08] as V3, sun: [0.95, 0.78, 0.3] as V3, barge: [0.12, 0.18, 0.36] as V3, timber: [0.36, 0.25, 0.15] as V3, stone: [0.42, 0.4, 0.37] as V3 };

export interface Needs {
  player: Player;
  /** The ground at a column, and whether a tree or water stands in it. */
  groundAt: (x: number, z: number) => number;
  tree: (x: number, z: number) => boolean;
  wet: (x: number, z: number) => boolean;
  /** Whether the dawn light reaches a column; a stand-in until the light gives `light.reaches`. */
  reaches: (x: number, z: number) => boolean;
  tell: (words: string) => void;
  /** The town that offers, and the one it founds, made and waiting for its hearth. */
  mother: Town;
  daughter: Town;
}

/** Where the offer stands: waiting on its trestles, carried, staked with the party walking, or founded. */
export type Stage = 'none' | 'offered' | 'carried' | 'walking' | 'founded';

export function create(root: TgpuRoot, needs: Needs) {
  const { player } = needs;
  const pool = meshPool.create(root, meshPool.roomFor([meshes.box(), gable]));
  const box = pool.add(meshes.box());
  const roofed = pool.add(gable);
  const set = instances.create(root, pool, { capacity: 64 });

  /** Each part of a piece in its own frame, x across, y up and z out of the gable's face. */
  interface Part {
    id: instances.Id;
    at: V3;
    size: V3;
    turn: ReturnType<typeof quat.create>;
  }
  const along = (a: V3, b: V3, w: number, deep: number, color: V3) => {
    const d = vec3.sub(b, a);
    const length = vec3.length(d);
    const turn = quat.rotationTo([0, 1, 0], vec3.normalize(d));
    return part(box, vec3.lerp(a, b, 0.5) as V3, [w, length, deep], color, turn);
  };
  const part = (mesh: typeof box, at: V3, size: V3, color: V3, turn = quat.identity(), emission?: V3): Part => ({ id: set.add(mesh, { position: at, scale: 0, color, roughness: 0.8, ...(emission && { emission }) }), at, size, turn });
  const top = WIDE / 2;
  const painted = [
    part(roofed, [0, top / 2, 0], [WIDE, top, 0.1], PAINT.board),
    part(roofed, [0, top * 0.42, 0.06], [WIDE * 0.66, top * 0.66, 0.02], PAINT.field),
    part(box, [0, top * 0.38, 0.08], [0.42, 0.42, 0.02], PAINT.sun, quat.fromAxisAngle([0, 0, 1], Math.PI / 4)),
    along([-top - 0.05, -0.02, 0.07], [0, top + 0.05, 0.07], 0.16, 0.07, PAINT.barge),
    along([top + 0.05, -0.02, 0.07], [0, top + 0.05, 0.07], 0.16, 0.07, PAINT.barge),
    along([-top - 0.1, 0.02, 0], [top + 0.1, 0.02, 0], 0.16, 0.18, PAINT.timber),
  ];
  const trestles = [-1.1, 1.1].flatMap((x) => [
    along([x, -0.95, -0.45], [x, 0, 0], 0.1, 0.1, PAINT.timber),
    along([x, -0.95, 0.45], [x, 0, 0], 0.1, 0.1, PAINT.timber),
    along([x - 0.3, -0.05, 0], [x + 0.3, -0.05, 0], 0.12, 0.14, PAINT.timber),
  ]);
  const stone = [part(box, [0, 0.12, 0], [1.4, 0.3, 1.4], PAINT.stone), ...Array.from({ length: 8 }, (_, k) => part(box, [Math.cos((k / 8) * Math.PI * 2) * 1.5, 0.08, Math.sin((k / 8) * Math.PI * 2) * 1.5], [0.4, 0.22, 0.4], PAINT.stone))];
  const glimmer = part(box, [0, 0.04, 0], [3, 0.04, 3], [0.02, 0.02, 0.02], quat.identity(), [0, 0, 0]);

  const spin = quat.create();
  const turned = quat.create();
  const offset = vec3.create();
  /** Writes a piece's parts round `at`, turned `yaw` about the vertical, `scale` times its size; or hides them. */
  function place(parts: readonly Part[], at: readonly number[] | undefined, yaw = 0, scale = 1, tilt = 0) {
    quat.fromEuler(tilt, yaw, 0, 'yxz', spin);
    for (const one of parts) {
      if (!at) {
        set.write(one.id, { scale: 0 });
        continue;
      }
      vec3.transformQuat(vec3.scale(one.at, scale, offset), spin, offset);
      quat.multiply(spin, one.turn, turned);
      set.write(one.id, { position: [at[0]! + offset[0]!, at[1]! + offset[1]!, at[2]! + offset[2]!], rotation: [...turned], scale: vec3.scale(one.size, scale) as unknown as V3 });
    }
  }

  let stage: Stage = 'none';
  /** The trestles' foot and the way the gable faces there, the hearthstone, the party and the first house. */
  let stand: { at: V3; yaw: number } | undefined;
  let hearth: V3 | undefined;
  let party: number[] = [];
  let checkIn = 0;
  let said = '';

  /** Why the ground ahead takes no hearth, or undefined where it does. */
  function refusal(x: number, z: number): string | undefined {
    if (!needs.reaches(x, z)) return 'The gable wants ground the dawn light reaches';
    const home = needs.mother.laid?.hearth;
    if (home && Math.hypot(home[0] - x, home[2] - z) < APART) return 'Too near the town: a new hearth needs land of its own';
    if (home && Math.hypot(home[0] - x, home[2] - z) > REACH) return 'Too far for a party to walk from the town';
    let low = Infinity;
    let high = -Infinity;
    for (let dz = -CLEAR; dz <= CLEAR; dz++) {
      for (let dx = -CLEAR; dx <= CLEAR; dx++) {
        if (needs.wet(x + dx, z + dz)) return 'Not in the water: a hearth wants dry ground';
        if (needs.tree(x + dx, z + dz)) return 'Trees stand here: a hearth wants open ground';
        const ground = needs.groundAt(x + dx, z + dz);
        [low, high] = [Math.min(low, ground), Math.max(high, ground)];
      }
    }
    if (high - low > STEEP) return 'Too steep for a hearth';
    return undefined;
  }

  /** The ground the gable would be set down on: a few cells ahead of the player. */
  function ahead(): [number, number] {
    const look = facing(player.yaw, 0);
    return [Math.floor(player.position[0]! + look[0] * SET), Math.floor(player.position[2]! + look[2] * SET)];
  }

  /** Where the gable stands on its trestles beside the square: off the hearth away from its stores, clear of the houses. */
  function standBeside(laid: NonNullable<Town['laid']>) {
    const [hx, , hz] = laid.hearth;
    const logs = laid.spots.logs.at;
    const away = Math.atan2(logs[2] - hz, logs[0] - hx);
    const taken = (x: number, z: number) => laid.houses.some((house) => [0, 1, -1].some((dx) => [0, 1, -1].some((dz) => house.columns.has(columnKey(x + dx, z + dz)))));
    for (const out of [8, 10, 12]) {
      for (const turn of [-2.3, Math.PI, 2.9, -0.6, 0.6, 1.7, -1.7]) {
        const [x, z] = [Math.floor(hx + Math.cos(away + turn) * out), Math.floor(hz + Math.sin(away + turn) * out)];
        if (taken(x, z) || needs.wet(x, z)) continue;
        // Its painted face to the hearth
        return { at: [x + 0.5, needs.groundAt(x, z), z + 0.5] as V3, yaw: Math.atan2(hx - x, hz - z) };
      }
    }
    return undefined;
  }

  /** The front of a house at its eaves, and the way it faces out, where the gable goes up. */
  function frontOf(house: House) {
    const { plot, body, eave } = house;
    const [ax, az] = cellOf(plot, 0, 0);
    const [bx, bz] = cellOf(plot, body.width - 1, 0);
    const [ox, oz] = cellOf(plot, 0, -1);
    const out = [ox - ax, oz - az];
    return { at: [(ax + bx) / 2 + 0.5 + out[0]! * 0.56, eave, (az + bz) / 2 + 0.5 + out[1]! * 0.56] as V3, yaw: Math.atan2(out[0]!, out[1]!), wide: body.width };
  }

  function stake(x: number, z: number) {
    const way = needs.mother.wayTo([x + 0.5, z + 0.5]);
    hearth = [x + 0.5, needs.groundAt(x, z), z + 0.5];
    if (!way?.reached) {
      needs.tell('No walk reaches there from the town: the gable goes back to its trestles');
      hearth = undefined;
      stage = 'offered';
      return;
    }
    party = needs.mother.depart(way.line, PARTY);
    stage = 'walking';
    needs.tell(`A party of ${party.length} sets out from the town`);
  }

  return {
    renderer: set.renderer(),

    /** Lifts the gable within reach, or sets the carried one down; says whether it did either, so C goes on to a star's core when not. */
    haul() {
      if (stage === 'carried') {
        const [x, z] = ahead();
        const [px, py, pz] = player.position;
        const why = py! - needs.groundAt(Math.floor(px!), Math.floor(pz!)) > 6 ? 'Come down to set the gable on the ground' : refusal(x, z);
        if (why) {
          needs.tell(why);
          return true;
        }
        stake(x, z);
        return true;
      }
      if (stage !== 'offered' || !stand) return false;
      const [px, py, pz] = player.position;
      if (Math.hypot(stand.at[0] - px!, stand.at[1] + 1 - py!, stand.at[2] - pz!) > LIFTS) return false;
      stage = 'carried';
      return true;
    },

    /** Whether the player holds the gable. */
    get carrying() {
      return stage === 'carried';
    },

    /** Watches the town for its offer, carries the gable, walks the party and founds the town. */
    update(dt: number, eye: readonly number[]) {
      const { mother, daughter } = needs;
      if (stage === 'none' && (checkIn -= dt) <= 0) {
        checkIn = 1;
        const laid = mother.laid;
        const homes = laid?.houses.filter((house) => dwelt(house.plot.use ?? 'cottage')).length ?? 0;
        if (laid && homes >= OFFER.houses && (laid.stores?.logs ?? 0) >= OFFER.logs) {
          stand = standBeside(laid);
          if (stand) stage = 'offered';
        }
      }
      if (stage === 'walking' && mother.arrived(party)) {
        mother.part(party);
        stage = 'founded';
      }
      // The gable: on its trestles, held, on its carrier's shoulders, by the hearth, then on the first house's front
      const glimmered = stage === 'carried' ? ahead() : undefined;
      if (stage === 'offered' && stand) {
        place(painted, [stand.at[0], stand.at[1] + 0.95, stand.at[2]], stand.yaw);
        place(trestles, [stand.at[0], stand.at[1] + 0.95, stand.at[2]], stand.yaw);
      } else if (stage === 'carried') {
        const held = facing(player.yaw, player.pitch - 0.2);
        place(painted, [eye[0]! + held[0] * HELD.out, eye[1]! + held[1] * HELD.out - HELD.below, eye[2]! + held[2] * HELD.out], player.yaw);
        place(trestles, undefined);
      } else if (stage === 'walking') {
        const figure = mother.figures[party[0]!];
        place(painted, figure && [figure.x, figure.y + 1.75, figure.z], figure ? figure.heading + Math.PI / 2 : 0, 0.6);
        place(trestles, undefined);
      } else if (stage === 'founded') {
        const first = daughter.laid?.houses.find((house) => house !== daughter.laid?.site?.house);
        const front = first && frontOf(first);
        if (front) place(painted, front.at, front.yaw, front.wide / WIDE);
        else if (hearth) place(painted, [hearth[0] + 2.5, hearth[1], hearth[2] + 0.5], 0, 0.8, -1.2);
        place(trestles, undefined);
      } else {
        place(painted, undefined);
        place(trestles, undefined);
      }
      place(stone, stage === 'walking' || (stage === 'founded' && !daughter.laid) ? hearth : undefined);
      if (glimmered) {
        const [x, z] = glimmered;
        const why = refusal(x, z);
        place([glimmer], [x + 0.5, needs.groundAt(x, z), z + 0.5]);
        const pulse = 0.75 + 0.25 * Math.sin(performance.now() / 260);
        set.write(glimmer.id, { emission: why ? [0.25 * pulse, 0.3 * pulse, 0.45 * pulse] : [3.2 * pulse, 2.2 * pulse, 0.9 * pulse] });
        said = why ?? '';
      } else {
        place([glimmer], undefined);
        said = '';
      }
      set.flush();
    },

    /** Where the new town's hearth goes, once its party has arrived. */
    get site() {
      return stage === 'founded' && hearth ? { x: Math.floor(hearth[0]), z: Math.floor(hearth[2]) } : undefined;
    },

    /** The one line the carried gable needs now: why the ground ahead takes no hearth, or nothing. */
    get prompt() {
      return stage === 'carried' ? said || 'C sets the gable down here' : '';
    },

    /** Why the ground at a column takes no hearth, or undefined where it does, for shots that look for one. */
    why: refusal,

    /** The offer as it stands, for shots and tests. */
    get laid() {
      return { stage, stand, hearth, party: [...party] };
    },

    /** Offers at once, as a shot does rather than waiting for the town to grow to it. */
    offer() {
      const laid = needs.mother.laid;
      stand = laid && standBeside(laid);
      if (stand) stage = 'offered';
      return stand !== undefined;
    },

    destroy() {
      set.destroy();
      pool.destroy();
    },
  };
}
