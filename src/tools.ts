/**
 * What each tool in hand does with its two strokes, in a word and a picture: the one description
 * the thumbs' buttons, the HUD's tool line and the book's ways all read. The first stroke is the
 * left button's and the Dig button's, the second the right button's and the Place button's; fill
 * sets one level and has no second.
 */

/** A stroke's word and the icon beside it. */
export interface Stroke {
  readonly word: string;
  readonly icon: string;
}

export interface Tool {
  readonly name: string;
  readonly first: Stroke;
  readonly second?: Stroke;
}

/** Blocks, then the land's brushes, then the water's, by the name `brushes.brush` gives. */
export const TOOLS: Readonly<Record<string, Tool>> = {
  blocks: { name: 'Blocks', first: { word: 'Dig', icon: 'dig' }, second: { word: 'Place', icon: 'place' } },
  sphere: { name: 'Sphere', first: { word: 'Add', icon: 'place' }, second: { word: 'Carve', icon: 'dig' } },
  raise: { name: 'Raise', first: { word: 'Raise', icon: 'heap' }, second: { word: 'Lower', icon: 'dig' } },
  smooth: { name: 'Smooth', first: { word: 'Smooth', icon: 'brush' }, second: { word: 'Roughen', icon: 'brush' } },
  water: { name: 'Water', first: { word: 'Pour', icon: 'water' }, second: { word: 'Drain', icon: 'drop' } },
  fill: { name: 'Fill', first: { word: 'Set level', icon: 'water' } },
};

/** The tool in hand: a brush's while brushes are on, else blocks. */
export const toolOf = (brush: string | undefined) => TOOLS[brush ?? 'blocks'] ?? TOOLS.blocks!;

/** The brushes that shape the land, whose strokes undo takes back; water's are not. */
export const LAND = ['sphere', 'raise', 'smooth'] as const;
export const shapesLand = (brush: string | undefined) => (LAND as readonly (string | undefined)[]).includes(brush);
