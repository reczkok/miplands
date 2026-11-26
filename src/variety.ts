/**
 * The world's variety, on by default; `?variety=ground`, `trees` or `base` keeps only part or none of
 * it. Each switch is a part of the world's look that varies in patches and stands. Shaders read these switches when they compile,
 * so a scene sets them once, before it builds anything, and every pipeline compiles with them.
 */
export const variety = {
  /** Forest floors, moss, coarse dirt and gravel in patches, grass in tones, crisp pixel ground. */
  ground: true,
  /** Crowns coloured by stand, aspen stands, spires and a wider spread of sizes. */
  trees: true,
};

export type Variety = keyof typeof variety;

/** Sets the switches from a list such as `ground,trees`, `both` or `base`, all on when none is given; unknown names are ignored. */
export function setVariety(names: string | undefined) {
  const asked = new Set((names ?? 'both').split(',').map((name) => name.trim()));
  const all = asked.has('both') || asked.has('all');
  for (const name of Object.keys(variety) as Variety[]) variety[name] = all || asked.has(name);
}

/** The switches as a name, such as `ground+trees`, or `base`. */
export const varietyName = () => (Object.keys(variety) as Variety[]).filter((name) => variety[name]).join('+') || 'base';
