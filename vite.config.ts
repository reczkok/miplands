import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vite';
import { site } from './site.ts';

export default defineConfig({
  plugins: [typegpu(), site()],
  build: {
    // The lazily loaded WebGPU engine and shader bundle intentionally sits in one chunk
    chunkSizeWarningLimit: 3000,
  },
});
