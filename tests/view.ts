import { globals } from 'webgpu';

// `VIEW=1.5` and `WATER=4` run the tests and shots at that View distance and Water step, as
// `?view=1.5&water=4` loads the page, on a device with the limits the page asks for then; without
// `WATER` they run at today's step, whatever a desk's quality would choose
const asked = new URLSearchParams(Object.entries({ view: process.env.VIEW, water: process.env.WATER ?? '1', far: process.env.FAR, smooth: process.env.SMOOTH }).filter((entry): entry is [string, string] => !!entry[1]));
Object.assign(globalThis, { location: { search: `?${asked}` } });
// Read once the address holds the Water step
const storage = process.env.WATER ? (await import('../src/fluid.ts')).STORAGE_BUFFERS : 8;
if (Number(process.env.VIEW) > 1 || storage > 8) {
  const adapter = (globals as unknown as { GPUAdapter: typeof GPUAdapter }).GPUAdapter.prototype;
  const request = adapter.requestDevice;
  adapter.requestDevice = function (this: GPUAdapter, descriptor?: GPUDeviceDescriptor) {
    const { maxStorageBufferBindingSize, maxBufferSize } = this.limits;
    const limits = { ...(Number(process.env.VIEW) > 1 && { maxStorageBufferBindingSize, maxBufferSize }), ...(storage > 8 && { maxStorageBuffersPerShaderStage: storage }) };
    return request.call(this, { ...descriptor, requiredLimits: { ...descriptor?.requiredLimits, ...limits } });
  };
}
