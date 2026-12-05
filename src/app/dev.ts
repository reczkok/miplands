/**
 * The developer switch. `?dev` in the address turns it on, and `remember` has this browser keep it on
 * until `?dev=0`: while on, the address's flags, the debug keys, the session's record from the
 * load, the compile list and `window.miplands` work, and a DEV chip says so. Outside a page, as tests
 * and shots run, it is on.
 */
const KEPT = 'miplands.dev';
/** The address the switch was last read for, and what it read. */
let read: { search: string; on: boolean } | undefined;

/** Whether the switch is on: the address's `dev`, else as this browser keeps it. */
export function dev() {
  const search = globalThis.location?.search;
  if (search === undefined) return true;
  if (read?.search === search) return read.on;
  const asked = new URLSearchParams(search).get('dev');
  let on = asked !== null && asked !== '0';
  if (asked === null) {
    try {
      on = localStorage.getItem(KEPT) === '1';
    } catch {
      // Without storage the address alone decides
    }
  }
  read = { search, on };
  return on;
}

/** Keeps the address's `dev` or `dev=0` in this browser, as the page loads. */
export function remember() {
  const asked = new URLSearchParams(location.search).get('dev');
  try {
    if (asked === '0') localStorage.removeItem(KEPT);
    else if (asked !== null) localStorage.setItem(KEPT, '1');
  } catch {
    // Unkept, the switch holds for this visit
  }
}

/** The address's value for the flag `name` while the switch is on, else null; an address without it asks nothing of the switch. */
export function flag(name: string) {
  const value = new URLSearchParams(globalThis.location?.search ?? '').get(name);
  return value !== null && dev() ? value : null;
}
/** Whether the address names the flag `name` while the switch is on. */
export const flagged = (name: string) => flag(name) !== null;
