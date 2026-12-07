// CPU-only environment setup for unit tests: sets location.search from VIEW/WATER without importing webgpu.
const asked = new URLSearchParams(
  Object.entries({ view: process.env.VIEW, water: process.env.WATER ?? '1' }).filter((entry): entry is [string, string] => !!entry[1]),
);
Object.assign(globalThis, { location: { search: `?dev&${asked}` } });

// VITE_PHONE=1 runs the suite as a phone: a coarse pointer on a narrow screen, which is how `PHONE` detects one
if (process.env.VITE_PHONE) {
  Object.assign(globalThis, { matchMedia: () => ({ matches: true }), screen: { width: 390, height: 844 } });
}
