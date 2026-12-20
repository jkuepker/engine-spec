import { defineConfig } from 'astro/config';

const site = process.env.SITE_URL || 'https://jkuepker.github.io';
const base = process.env.BASE_PATH !== undefined ? process.env.BASE_PATH : '/engine-spec';

export default defineConfig({
  site,
  base,
  output: 'static',
  trailingSlash: 'always',
  build: {
    assets: '_astro',
  },
});
