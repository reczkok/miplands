import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vitest/config';

// A file's first scene compiles the pipelines, 2 to 6.3 s measured, and longer beside another GPU job
const gpu = { pool: 'forks', fileParallelism: false } as const;

export default defineConfig({
  plugins: [typegpu()],
  test: {
    setupFiles: ['@typegpu/kit/testing/warnings'],
    projects: [
      { extends: true, test: { name: 'unit', include: ['tests/**/*.test.ts'] } },
      { extends: true, test: { name: 'gpu', include: ['tests/**/*.test.gpu.ts'], testTimeout: 20_000, ...gpu } },
      {
        extends: true,
        test: { name: 'shots', include: ['tests/**/*.shot.ts'], testTimeout: 600_000, ...gpu },
      },
    ],
  },
});
