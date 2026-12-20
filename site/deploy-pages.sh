#!/usr/bin/env bash
# Build site/dist/ and publish cleanly to the orphan `gh-pages` branch (never commits dist/ to main).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE_DIR="${ROOT_DIR}/site"
REMOTE_URL="$(git -C "${ROOT_DIR}" remote get-url origin)"
MAIN_SHA="$(git -C "${ROOT_DIR}" rev-parse --short HEAD)"

cd "${SITE_DIR}"
SITE_URL="${SITE_URL:-https://jkuepker.github.io}" \
BASE_PATH="${BASE_PATH:-/engine-spec}" \
npm run build

STAGE_DIR="${ROOT_DIR}/.worktrees/gh-pages-deploy"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"
trap 'rm -rf "${STAGE_DIR}"; rmdir "${ROOT_DIR}/.worktrees" 2>/dev/null || true' EXIT

cp -R "${SITE_DIR}/dist/." "${STAGE_DIR}/"
touch "${STAGE_DIR}/.nojekyll"

cd "${STAGE_DIR}"
git init -q -b gh-pages
git add -A
git commit -q -m "deploy: publish static site from main@${MAIN_SHA}"
git push --force "${REMOTE_URL}" gh-pages:gh-pages
echo "Published gh-pages cleanly to ${REMOTE_URL}"
