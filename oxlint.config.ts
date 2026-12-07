import { defineConfig } from 'oxlint';

/** Calls the game never makes, each with the rule it breaks. */
const NEVER = [
  ...['add', 'sub', 'mul', 'div'].map((property) => ({
    object: 'std',
    property,
    message: 'Write vector arithmetic with operators.',
  })),
  ...['createGuardedComputePipeline', 'dispatchThreads'].map((property) => ({
    property,
    message: 'Write a tgpu.computeFn with workgroupSize and a bounds check, and dispatchWorkgroups.',
  })),
  {
    property: 'writePartial',
    message: 'TypeGPU deprecates writePartial: use patch.',
  },
];

export default defineConfig({
  categories: {
    correctness: 'error',
    suspicious: 'error',
  },
  rules: {
    'no-duplicate-imports': 'error',
    // Shaders and their helpers are closures inside each system's `create`, next to the resources they
    // read, and reuse the short names of the values they stand for there
    'no-shadow': 'off',
    'unicorn/consistent-function-scoping': 'off',
    // Sorts run on arrays built for the sort, so sorting in place copies nothing
    'unicorn/no-array-sort': 'off',
  },
  ignorePatterns: ['dist/**', 'shots/**', 'art/**', 'public/**', 'docs/**'],
  overrides: [
    {
      files: ['src/**'],
      rules: {
        'no-restricted-properties': ['error', ...NEVER],
      },
    },
  ],
});
