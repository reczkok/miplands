const KEPT = 'miplands.dev';
let read: { search: string; on: boolean } | undefined;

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
      // Private browsing can disable storage
    }
  }
  read = { search, on };
  return on;
}

export function remember() {
  const asked = new URLSearchParams(location.search).get('dev');
  try {
    if (asked === '0') localStorage.removeItem(KEPT);
    else if (asked !== null) localStorage.setItem(KEPT, '1');
  } catch {
    // The URL still selects the mode for this visit
  }
}

export function flag(name: string) {
  const value = new URLSearchParams(globalThis.location?.search ?? '').get(name);
  return value !== null && dev() ? value : null;
}
export const flagged = (name: string) => flag(name) !== null;
