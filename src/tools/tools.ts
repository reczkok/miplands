export interface Stroke {
  readonly word: string;
  readonly short?: string;
  readonly icon: string;
  readonly inverse?: boolean;
}

export interface Tool {
  readonly name: string;
  readonly icon: string;
  readonly first: Stroke;
  readonly second?: Stroke;
}

const TOOLS: Readonly<Record<string, Tool>> = {
  blocks: { name: 'Blocks', icon: 'place', first: { word: 'Dig', icon: 'dig' }, second: { word: 'Place', icon: 'place' } },
  sphere: { name: 'Sphere', icon: 'big', first: { word: 'Carve', icon: 'dig', inverse: true }, second: { word: 'Add', icon: 'place' } },
  level: {
    name: 'Level',
    icon: 'heap',
    first: { word: 'Sample', short: 'Pick', icon: 'gauge' },
    second: { word: 'Resample', short: 'Again', icon: 'gauge', inverse: true },
  },
  grade: {
    name: 'Grade',
    icon: 'brush',
    first: { word: 'Start', icon: 'heap' },
    second: { word: 'Cancel', short: 'Back', icon: 'dig', inverse: true },
  },
  water: { name: 'Water', icon: 'water', first: { word: 'Drain', icon: 'drop', inverse: true }, second: { word: 'Pour', icon: 'water' } },
  fill: { name: 'Fill', icon: 'gauge', first: { word: 'Set level', short: 'Flood', icon: 'water' } },
};

// Number keys and brush cycling follow the order of the hotbar
export const BRUSH_NAMES = Object.keys(TOOLS).filter((named) => named !== 'blocks');

export const toolOf = (brush: string | undefined) => TOOLS[brush ?? 'blocks'] ?? TOOLS.blocks!;
export const inverseOf = (brush: string, second: boolean) => (second ? toolOf(brush).second : toolOf(brush).first)?.inverse ?? false;

const LAND = ['sphere', 'level', 'grade'] as const;
export const shapesLand = (brush: string | undefined) => (LAND as readonly (string | undefined)[]).includes(brush);

export const sentence = (words: string) => words.replace(/^[a-z]/, (first) => first.toUpperCase());
