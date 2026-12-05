import type { Frame, Readback } from '@typegpu/kit';
import { d, type TgpuComputePass } from 'typegpu';
import { admissionsOver, type LayoutCredit, type PageCredit, type PageLedger, type PageOwner } from './ledger.ts';
import type { Leases } from './leases.ts';
import { BED_PUBLISHED, BED_REPORTS, DEPARTED, DEPARTED_PAGES_SHIFT, pagesFor, PoolData, WINDOW_SPACES } from './schema.ts';
import type { Releaser } from './store.ts';

/** A tile's paid layout at its tiles' `version`, `retired` once its records were discarded. */
type Image = LayoutCredit & { version: number; retired?: boolean };
/** A layout being laid into `slot`, reported at `index` of the pools' `reports` with `serial`. */
type Bed = { key: number; slot: number; index: number; serial: number; image: Image; reuse: boolean };

/**
 * Which tiles' layouts are laid, being laid or leaving, and who pays for their pages: the window
 * the tiles in it own, the beds the GPU confirms through `statuses`, a copy of the pools' `status`
 * and `reports`, and the departures it confirms through `confirmations`, of their `confirmed`.
 * `retired` holds the slots the leases gave back, by tile.
 */
export function residencyOver({ pageLedger, leases, retired, releaser, statuses, confirmations }: {
  pageLedger: PageLedger;
  leases: Leases;
  retired: Map<number, number>;
  releaser: Releaser;
  statuses: Readback<Uint32Array>;
  confirmations: Readback<Uint32Array>;
}) {
  const statusWords = d.sizeOf(PoolData.propTypes.status) / 4;
  const images = new Map<number, Image>();
  const pendingBeds = new Map<number, Bed>();
  const latestBeds = new Map<number, Bed>();
  const pendingByTile = new Map<number, Set<Bed>>();
  const backingBound = (key: number) => {
    let bound = images.get(key)?.bound ?? 0;
    const pending = pendingByTile.get(key);
    if (pending) for (const bed of pending) bound = Math.max(bound, bed.image.bound);
    return bound;
  };
  const admissions = admissionsOver(pageLedger, leases, backingBound);
  const forgetBed = (bed: Bed) => {
    pendingBeds.delete(bed.index);
    const pending = pendingByTile.get(bed.key)!;
    pending.delete(bed);
    if (pending.size === 0) pendingByTile.delete(bed.key);
  };
  let layoutEpoch = 0;
  const live = new Set<number>();
  const footprint = new Set<number>();
  const departures = new Map<number, { slot: number; generation: number; image: Image | undefined }>();
  const freeReports: number[] = [];
  const returned: PageCredit[] = [];
  let nextReport = 0;
  let bedSerial = 0;
  let published = 0;
  let deferred = 0;
  let superseded = 0;
  let passiveArrivals = 0;
  let heldBeds = 0;

  function backingOf(key: number) {
    const lease = leases.at(key);
    const image = (lease && latestBeds.get(lease.slot)?.image) ?? images.get(key);
    return image?.retired ? undefined : image;
  }

  function departed(key: number, slot: number, generation: number) {
    departures.set(key, { slot, generation, image: backingOf(key) });
  }

  function receiveDepartures(done: (key: number, wet: number) => void) {
    const packet = confirmations.take();
    if (!packet) return;
    for (const [key, departure] of departures) {
      if (live.has(key) || leases.at(key)?.slot !== departure.slot) {
        departures.delete(key);
        continue;
      }
      const at = departure.slot * 2;
      if (packet[at] !== departure.generation) continue;
      departures.delete(key);
      const wet = packet[at + 1]!;
      if (departure.image && departure.image === backingOf(key)) {
        if ((wet & DEPARTED.discarded) !== 0) {
          departure.image.retired = true;
          departure.image.credit.release();
          images.delete(key);
        } else departure.image.credit.shrink(wet >>> DEPARTED_PAGES_SHIFT);
      }
      done(key, wet & DEPARTED.wet);
    }
  }

  function currentLayout(key: number) {
    const image = backingOf(key);
    const leaving = departures.get(key);
    return image?.version === admissions.versionOf(key) && (!leaving || leaving.image !== image);
  }

  function sliceVersion(key: number) {
    const pages = images.get(key)?.credit.pages ?? 0;
    if (pages || backingOf(key)?.credit.pages || admissions.pendingBound(key) || admissions.boundOf(key)) return admissions.versionOf(key);
    return 0;
  }

  function groundOnly(key: number) {
    if (sliceVersion(key) !== 0) return false;
    admissions.take(key)?.credit.release();
    return true;
  }

  function coverWindow(keys: ReadonlySet<number>) {
    let spaces = 0;
    let unslotted = 0;
    let changed = false;
    const move = (key: number, owner: PageOwner) => {
      const slot = leases.at(key)?.slot;
      if (slot !== undefined) latestBeds.get(slot)?.image.credit.move(owner);
      images.get(key)?.credit.move(owner);
    };
    const windowBound = (key: number) => Math.max(admissions.boundOf(key), admissions.pendingBound(key), backingBound(key));
    const open = (key: number) => {
      const slot = leases.at(key);
      const version = sliceVersion(key);
      const bound = windowBound(key);
      if (spaces + bound > WINDOW_SPACES || (!slot && leases.free <= unslotted) || (version !== 0 && !currentLayout(key))) return false;
      move(key, 'window');
      spaces += bound;
      if (!slot) unslotted++;
      return true;
    };
    for (const key of live) {
      // Retained tiles already own their slots and pages. Edit admission covers both slice bounds.
      if (!leases.at(key)) unslotted++;
      if (keys.has(key)) {
        spaces += windowBound(key);
        continue;
      }
      live.delete(key);
      move(key, 'far');
      changed = true;
    }
    for (const key of keys) {
      if (live.has(key)) continue;
      if (open(key)) {
        live.add(key);
        changed = true;
      } else if (!footprint.has(key)) passiveArrivals++;
    }
    footprint.clear();
    for (const key of keys) footprint.add(key);
    if (changed) for (const bed of pendingBeds.values()) bed.image.credit.move(live.has(bed.key) ? 'window' : 'far');
    admissions.setWindow(live);
    return changed;
  }

  function prepareBed(key: number, slot: number, version: number, window = admissions.ownsWindow(key)) {
    const pending = latestBeds.get(slot);
    const leaving = departures.get(key);
    if (pending && pending.image !== leaving?.image && pending.image.version === version && !pending.image.retired) return undefined;
    if (freeReports.length === 0 && nextReport === BED_REPORTS) return undefined;
    const old = images.get(key);
    const grant = admissions.take(key);
    const bound = grant?.bound ?? admissions.boundOf(key);
    if (grant) admissions.rememberBound(key, bound);
    const reuse = !grant && !pending && old !== leaving?.image && old?.version === version;
    let image = old;
    if (!reuse) {
      const credit = grant?.credit ?? pageLedger.reserve(pagesFor(bound), window ? 'window' : 'far');
      if (!credit) {
        heldBeds++;
        return undefined;
      }
      image = { version, bound, credit, revision: grant?.revision ?? version };
    }
    const index = freeReports.pop() ?? nextReport++;
    const serial = ++bedSerial;
    const bed = { key, slot, index, serial, image: image!, reuse };
    pendingBeds.set(index, bed);
    let sameTile = pendingByTile.get(key);
    if (!sameTile) pendingByTile.set(key, (sameTile = new Set()));
    sameTile.add(bed);
    latestBeds.set(slot, bed);
    if (window && !reuse) layoutEpoch++;
    return { index, serial, reuse, pages: image!.credit.pages };
  }

  function receiveBeds(done: (key: number, status: number) => void) {
    const packet = statuses.take();
    if (!packet) return;
    for (const [index, bed] of pendingBeds) {
      const slot = bed.slot;
      const at = statusWords + bed.index * 2;
      if (packet[at] !== bed.serial) continue;
      const status = packet[at + 1]!;
      forgetBed(bed);
      if (latestBeds.get(slot) === bed) latestBeds.delete(slot);
      freeReports.push(index);
      const row = leases.at(bed.key);
      if (!row || row.slot !== slot) {
        if (!bed.reuse) returned.push(bed.image.credit);
        superseded++;
        continue;
      }
      if (status === BED_PUBLISHED) {
        if (!bed.reuse) {
          const previous = images.get(bed.key);
          if (previous) returned.push(previous.credit);
          if (!bed.image.retired) images.set(bed.key, bed.image);
        }
        if (footprint.has(bed.key)) layoutEpoch++;
        published++;
      } else {
        if (!bed.reuse && (admissions.versionOf(bed.key) !== bed.image.version || !admissions.restore(bed.key, bed.image))) {
          bed.image.credit.release();
        }
        if (footprint.has(bed.key)) layoutEpoch++;
        deferred++;
      }
      done(bed.key, status);
    }
  }

  function recordReleased(pass: TgpuComputePass) {
    if (!retired.size) return returned.length > 0;
    releaser.record(pass, retired.keys(), retired.size);
    for (const [slot, key] of retired) {
      leases.recycle(slot);
      const image = images.get(key);
      if (image) returned.push(image.credit);
      images.delete(key);
      latestBeds.delete(slot);
    }
    for (const [index, pending] of pendingBeds) {
      if (!retired.has(pending.slot)) continue;
      if (!pending.reuse) returned.push(pending.image.credit);
      freeReports.push(index);
      forgetBed(pending);
      superseded++;
    }
    retired.clear();
    return true;
  }

  return {
    admissions, live: live as ReadonlySet<number>,
    prepareBed, receiveBeds, coverWindow, currentLayout, sliceVersion, groundOnly, recordReleased,
    departed, receiveDepartures,
    publishedLayout: (key: number) => images.get(key)?.version === admissions.versionOf(key),
    get layoutEpoch() { return layoutEpoch; },
    get passiveArrivals() { return passiveArrivals; },
    get heldBeds() { return heldBeds; },
    get hasRetired() { return retired.size > 0 || returned.length > 0; },
    takeBeds: () => statuses.latest,
    creditRecycled() {
      for (const credit of returned) credit.release();
      returned.length = 0;
    },
    bedReceipts: {
      get published() { return published; },
      get deferred() { return deferred; },
      get superseded() { return superseded; },
      get pending() { return pendingBeds.size; },
    },
    captureConfirmations(frame: Frame) {
      if (departures.size) confirmations.request();
      confirmations.capture(frame);
    },
    captureBeds(frame: Frame, changed: boolean) {
      if (changed || pendingBeds.size > 0) statuses.request();
      statuses.capture(frame);
    },
  };
}
