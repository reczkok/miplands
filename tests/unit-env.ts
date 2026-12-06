// CPU-only environment setup for unit tests: sets location.search from VIEW/WATER without importing webgpu.
const asked = new URLSearchParams(
  Object.entries({ view: process.env.VIEW, water: process.env.WATER ?? '1' }).filter((entry): entry is [string, string] => !!entry[1]),
);
Object.assign(globalThis, { location: { search: `?dev&${asked}` } });

export {};
