import { defineConfig, mergeConfig } from 'vitest/config';
import vite from './vite.config.ts';

// A file's first scene compiles the pipelines, 2 to 6.3 s measured, and longer beside another GPU job
const gpu = {
  pool: 'forks' as const,
  fileParallelism: false,
  setupFiles: ['@typegpu/kit/testing/warnings', './tests/view.ts'],
};

export default mergeConfig(
  vite,
  defineConfig({
    test: {
      projects: [
        {
          extends: true,
          test: {
            name: 'unit',
            include: ['tests/**/*.test.ts'],
            setupFiles: ['@typegpu/kit/testing/warnings', './tests/unit-env.ts'],
            testTimeout: 15_000,
          },
        },
        { extends: true, test: { name: 'gpu', include: ['tests/**/*.test.gpu.ts'], testTimeout: 20_000, ...gpu } },
        {
          extends: true,
          test: { name: 'visual', include: ['tests/**/*.visual.ts'], testTimeout: 600_000, ...gpu },
        },
        {
          extends: true,
          test: { name: 'shots', include: ['tests/shots/**/*.shot.ts'], testTimeout: 600_000, ...gpu },
        },
      ],
    },
  }),
);
