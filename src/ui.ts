import { Kind } from './cells.ts';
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
 * from the faces' own patterns, and a sheet of the controls that folds to a tab once play starts.
 */
export async function create(patterns: readonly ImageBitmap[]) {
  const bar = document.querySelector<HTMLElement>('#hotbar')!;
  const start = document.querySelector<HTMLElement>('#start')!;
  const sheet = document.querySelector<HTMLElement>('#keys')!;
  const tab = sheet.querySelector('button')!;
  const marks = document.querySelector<HTMLElement>('#hud')!;
  const told = document.querySelector<HTMLElement>('#told')!;
  const canvas = new OffscreenCanvas(SIDE, SIDE);
  const context = canvas.getContext('2d', { willReadFrequently: true })!;

  const wood = css(Kind.wood, 3);
  const slots = await Promise.all(
    NAMES.map(async (name, n) => {
      const kind = n + Kind.soil;
      context.drawImage(patterns[kind]!, 0, 0, SIDE, SIDE);
      const image = context.getImageData(0, 0, SIDE, SIDE);
      const tint = css(kind, kind === Kind.lamp ? 1.4 : 3);
      for (let at = 0; at < image.data.length; at += 4) {
        const detail = Math.max(0.35, 1 + ((image.data[at]! / 255) * 2 - 1) * 1.6);
        const glass = kind === Kind.lamp ? image.data[at + 1]! / 255 : 1;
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
  let folded: ReturnType<typeof setTimeout> | undefined;
  let quiet: ReturnType<typeof setTimeout> | undefined;
  let rested: ReturnType<typeof setTimeout> | undefined;
  let played = false;
  const extend = (open: boolean) => {
    clearTimeout(folded);
    sheet.classList.toggle('open', open);
    tab.setAttribute('aria-expanded', String(open));
  };
  const toggle = () => extend(!sheet.classList.contains('open'));
  tab.addEventListener('click', () => {
    toggle();
    // The tab keeps no focus, or Space would press it in play
    tab.blur();
  });

  return {
    /** Marks the slot of the kind that placing puts down. */
    select(kind: number) {
      slots.forEach((slot, n) => slot.classList.toggle('chosen', n + Kind.soil === kind));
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
    /** Hides the words and marks over the picture, as for a recording, or shows them again. */
    bare() {
      marks.hidden = !marks.hidden;
    },
    /** Extends the sheet of controls, or folds it back to its tab. */
    keys: toggle,
    /**
     * Asks for a click while the mouse is free. The sheet of controls is out as the first play
     * starts and folds to its tab a moment later; after that it moves only when asked.
     */
    playing(locked: boolean) {
      start.classList.toggle('gone', locked);
      if (!locked || played) return;
      played = true;
      folded = setTimeout(() => extend(false), 6000);
    },
  };
}
