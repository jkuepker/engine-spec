# Deploying the Engine-Spec Site

The static site under `site/` is built with [Astro](https://astro.build/) directly from `engine-parity.yaml`, `api-contract.md`, and `contracts/*.md`.

## Local Preview

```bash
cd site
npm install
npm run dev
```

## Publish to GitHub Pages (`gh-pages` branch)

```bash
./site/deploy-pages.sh
```

This builds `site/dist/` with `BASE_PATH=/engine-spec` and pushes only the static output (plus `.nojekyll`) to the `gh-pages` branch, keeping `main` free of build artifacts.

## Optional: Automatic GitHub Actions Deploy

If you prefer automatic deploys on every push to `main`, grant your GitHub CLI token `workflow` scope (`gh auth refresh -s workflow`), add `.github/workflows/deploy-site.yml` running `npm ci && npm run build` with `actions/upload-pages-artifact@v3` + `actions/deploy-pages@v4`, and switch GitHub Pages settings from `gh-pages` branch to **GitHub Actions**.

## Optional: Custom Domain / Cloudflare Pages

Point Cloudflare Pages (or a GitHub Pages custom domain) at this repo with root directory `site`, build command `npm run build`, output directory `dist`, and environment variables `SITE_URL=https://<your-domain>` and `BASE_PATH=""`.
