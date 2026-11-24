import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vite';
import { site } from './site.ts';

export default defineConfig({ plugins: [typegpu(), site()] });
