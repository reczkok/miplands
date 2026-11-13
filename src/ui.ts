import { COLORS } from './land.ts';

/** What keys 1 to 7 place, by kind. */
const NAMES = ['soil', 'stone', 'sand', 'moss', 'lamp', 'wood', 'leaf'];
const SIDE = 40;

/** A linear colour, brightened as the world's daylight shows it, as a CSS colour. */
function css(kind: number, light: number) {
  const { x, y, z } = COLORS[kind]!;
  const encode = (c: number) => {
    const v = Math.min(1, c * light);
    return Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055));
  };
  return [encode(x), encode(y), encode(z)];
}

/**
 * Creates the game's few words and marks over the picture: the hotbar of blocks to place, drawn
 * from the faces' own patterns, and a hint of the controls that fades once play starts.
 */
export async function create(patterns: readonly ImageBitmap[]) {
  const bar = document.querySelector<HTMLElement>('#hotbar')!;
  const hint = document.querySelector<HTMLElement>('#hint')!;
  const told = document.querySelector<HTMLElement>('#told')!;
  const canvas = new OffscreenCanvas(SIDE, SIDE);
  const context = canvas.getContext('2d', { willReadFrequently: true })!;

  const slots = await Promise.all(
    NAMES.map(async (name, n) => {
      const kind = n + 1;
      context.drawImage(patterns[kind]!, 0, 0, SIDE, SIDE);
      const image = context.getImageData(0, 0, SIDE, SIDE);
      const tint = css(kind, kind === 5 ? 1.4 : 3);
      const wood = css(6, 3);
      for (let at = 0; at < image.data.length; at += 4) {
        const detail = Math.max(0.35, 1 + ((image.data[at]! / 255) * 2 - 1) * 1.6);
        const glass = kind === 5 ? image.data[at + 1]! / 255 : 1;
        for (let c = 0; c < 3; c++) {
          image.data[at + c] = (tint[c]! * glass + wood[c]! * (1 - glass)) * detail;
        }
      }
      context.putImageData(image, 0, 0);
      const slot = document.createElement('figure');
      slot.title = name;
      slot.style.backgroundImage = `url(${URL.createObjectURL(await canvas.convertToBlob())})`;
      bar.append(slot);
      return slot;
    }),
  );
  let faded: ReturnType<typeof setTimeout> | undefined;
  let quiet: ReturnType<typeof setTimeout> | undefined;
  let rested: ReturnType<typeof setTimeout> | undefined;

  return {
    /** Marks the slot of the kind that placing puts down. */
    select(kind: number) {
      slots.forEach((slot, n) => slot.classList.toggle('chosen', n + 1 === kind));
      // The bar shows itself as the choice changes, then steps back
      bar.classList.remove('idle');
      clearTimeout(rested);
      rested = setTimeout(() => bar.classList.add('idle'), 2500);
    },
    /** Shows a few words in the middle of the screen for a moment, as a day begins or a wisp is caught. */
    tell(words: string) {
      told.textContent = words;
      told.classList.add('shown');
      clearTimeout(quiet);
      quiet = setTimeout(() => told.classList.remove('shown'), 2600);
    },
    /**
     * Asks for a click while the mouse is free. The controls show once, as the first play starts,
     * and fade; after that nothing stays on screen during play.
     */
    playing(locked: boolean) {
      clearTimeout(faded);
      hint.classList.toggle('waiting', !locked);
      hint.classList.toggle('gone', locked && hint.classList.contains('told'));
      if (locked) faded = setTimeout(() => hint.classList.add('gone', 'told'), 6000);
    },
  };
}
