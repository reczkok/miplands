/**
 * What each tool in hand does with its two strokes, in a word and a picture: the one description
 * the thumbs' buttons, the HUD's tool line and the book's ways all read, and which the buttons
 * press. The first stroke is the left button's and the Dig button's and takes away, as digging
 * does; the second is the right button's and the Place button's and adds, as placing does. Level
 * samples a height first, then levels to it, and samples again second; Grade sets its start, its
 * end, then grades, and steps back second; fill sets one level and has no second.
 */

/**
 * A stroke's word and the icon beside it, a shorter word for a thumb's button where the word is too
 * wide for one, and for a brush whether it is the brush's inverse: carving, resampling, stepping
 * back or draining.
 */
export interface Stroke {
  readonly word: string;
  readonly short?: string;
  readonly icon: string;
  readonly inverse?: boolean;
}

export interface Tool {
  readonly name: string;
  /** The picture on its tile in the hotbar. */
  readonly icon: string;
  readonly first: Stroke;
  readonly second?: Stroke;
}

/** Blocks, then the land's brushes, then the water's, by the name `brushes.brush` gives. */
export const TOOLS: Readonly<Record<string, Tool>> = {
  blocks: { name: 'Blocks', icon: 'place', first: { word: 'Dig', icon: 'dig' }, second: { word: 'Place', icon: 'place' } },
  sphere: { name: 'Sphere', icon: 'big', first: { word: 'Carve', icon: 'dig', inverse: true }, second: { word: 'Add', icon: 'place' } },
  level: { name: 'Level', icon: 'heap', first: { word: 'Sample', short: 'Pick', icon: 'gauge' }, second: { word: 'Resample', short: 'Again', icon: 'gauge', inverse: true } },
  grade: { name: 'Grade', icon: 'brush', first: { word: 'Start', icon: 'heap' }, second: { word: 'Cancel', short: 'Back', icon: 'dig', inverse: true } },
  water: { name: 'Water', icon: 'water', first: { word: 'Drain', icon: 'drop', inverse: true }, second: { word: 'Pour', icon: 'water' } },
  fill: { name: 'Fill', icon: 'gauge', first: { word: 'Set level', short: 'Flood', icon: 'water' } },
};

/** The brushes, in the order the hotbar shows them, the number keys pick them and X cycles through them. */
export const BRUSH_NAMES = Object.keys(TOOLS).filter((named) => named !== 'blocks');

/** The tool in hand: a brush's while brushes are on, else blocks. */
export const toolOf = (brush: string | undefined) => TOOLS[brush ?? 'blocks'] ?? TOOLS.blocks!;

/** Whether a brush's stroke by the second button, or else the first, is its inverse. */
export const inverseOf = (brush: string, second: boolean) => (second ? toolOf(brush).second : toolOf(brush).first)?.inverse ?? false;

/** The brushes that shape the land, whose strokes undo takes back; water's are not. */
export const LAND = ['sphere', 'level', 'grade'] as const;
export const shapesLand = (brush: string | undefined) => (LAND as readonly (string | undefined)[]).includes(brush);

/** Words in the book's sentence case, as the HUD shows them: a line that starts with a word starts with a capital. */
export const sentence = (words: string) => words.replace(/^[a-z]/, (first) => first.toUpperCase());
