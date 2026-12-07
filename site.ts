import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import type { Plugin } from 'vite';
import { NAME } from './src/app/name.ts';

/** The game's canonical origin, which link previews need whole (overridable via `SITE_ORIGIN`). */
const SITE = (process.env.SITE_ORIGIN ?? 'https://miplands.vercel.app').replace(/\/+$/, '');
const DESCRIPTION = 'Dig, build, glide and flood a world of blocks, right in your browser.';
/** The link preview's picture, in `public/`, and its size. */
const PREVIEW = { path: 'og.jpg', width: 1200, height: 630, alt: `A lone tree by a lake at golden hour in ${NAME}, a world of blocks` };
const KIT = (JSON.parse(readFileSync(createRequire(import.meta.url).resolve('@typegpu/kit/package.json'), 'utf8')) as { version: string })
  .version;

const MANIFEST = {
  name: NAME,
  short_name: NAME,
  description: DESCRIPTION,
  start_url: './',
  scope: './',
  display: 'fullscreen',
  display_override: ['fullscreen', 'standalone'],
  orientation: 'landscape',
  background_color: '#10141c',
  theme_color: '#10141c',
  icons: [
    { src: 'icon-192.png', sizes: '192x192', type: 'image/png', purpose: 'any maskable' },
    { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'any maskable' },
  ],
};

/**
 * Names the page from the constants above: its title, description, link preview tags and web app
 * manifest. Gives the game the kit's version as `import.meta.env.KIT_VERSION`.
 */
export function site(): Plugin {
  const manifest = JSON.stringify(MANIFEST, null, 2);
  let base = '/';
  const meta = (key: 'name' | 'property', pairs: Record<string, string | number>) =>
    Object.entries(pairs).map(([name, content]) => ({
      tag: 'meta',
      attrs: { [key]: name, content: String(content) },
      injectTo: 'head' as const,
    }));
  return {
    name: 'miplands-site',
    config: () => ({ define: { 'import.meta.env.KIT_VERSION': JSON.stringify(KIT) } }),
    configResolved(config) {
      const trimmed = config.base.replace(/^\/+|\/+$/g, '');
      base = trimmed ? `/${trimmed}/` : '/';
    },
    transformIndexHtml: (html) => ({
      html: html.replace('<title></title>', `<title>${NAME}</title>`),
      tags: [
        ...meta('name', { description: DESCRIPTION, 'apple-mobile-web-app-title': NAME }),
        ...meta('property', {
          'og:type': 'website',
          'og:site_name': NAME,
          'og:title': NAME,
          'og:description': DESCRIPTION,
          'og:url': `${SITE}/`,
          'og:image': `${SITE}/${PREVIEW.path}`,
          'og:image:width': PREVIEW.width,
          'og:image:height': PREVIEW.height,
          'og:image:alt': PREVIEW.alt,
        }),
        ...meta('name', {
          'twitter:card': 'summary_large_image',
          'twitter:creator': '@reczko_konrad',
          'twitter:title': NAME,
          'twitter:description': DESCRIPTION,
          'twitter:image': `${SITE}/${PREVIEW.path}`,
          'twitter:image:alt': PREVIEW.alt,
        }),
      ],
    }),
    configureServer(server) {
      server.middlewares.use(`${base}manifest.webmanifest`, (_, response) => {
        response.setHeader('Content-Type', 'application/manifest+json');
        response.end(manifest);
      });
    },
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: 'manifest.webmanifest', source: manifest });
    },
  };
}
