#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LINUX_DIR="$ROOT/packaging/linux"
VERSION="${VERSION:-0.1.0+git$(git -C "$ROOT" rev-parse --short HEAD)}"
ARCH="${ARCH:-amd64}"
NODE_VERSION="${NODE_VERSION:-22.22.1}"
NODE_CACHE="${NODE_CACHE:-$LINUX_DIR/.cache}"
DIST="$ROOT/dist"
NODE_TARBALL="node-v${NODE_VERSION}-linux-x64.tar.xz"
NODE_URL="https://nodejs.org/dist/v${NODE_VERSION}/${NODE_TARBALL}"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/image-studio-deb.XXXXXX")"

echo "==> Building lightweight frontend (Vite + React + Hono) in $ROOT/frontend-lite"
cd "$ROOT/frontend-lite"
npm ci
npm run build

echo "==> Staging package in $STAGE"
mkdir -p "$STAGE/opt/image-studio/dist" \
         "$STAGE/opt/image-studio/server" \
         "$STAGE/opt/image-studio/node" \
         "$STAGE/opt/image-studio/bin" \
         "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/scalable/apps" \
         "$STAGE/lib/systemd/system" \
         "$STAGE/etc/default" \
         "$STAGE/DEBIAN"

cp -a "$ROOT/frontend-lite/dist/." "$STAGE/opt/image-studio/dist/"
cp -a "$ROOT/frontend-lite/dist-server/index.mjs" "$STAGE/opt/image-studio/server/index.mjs"

echo "==> Bundling Node ${NODE_VERSION} runtime binary"
mkdir -p "$NODE_CACHE" "$STAGE/opt/image-studio/node/bin"
if [ ! -f "$NODE_CACHE/$NODE_TARBALL" ]; then
  curl -fsSL "$NODE_URL" -o "$NODE_CACHE/$NODE_TARBALL"
fi
# Only the node binary + license are needed: the Hono server is pre-bundled into
# one .mjs file, so npm/corepack/headers stay out of the package (~80 MB saved).
tar -xJf "$NODE_CACHE/$NODE_TARBALL" -C "$STAGE/opt/image-studio/node" --strip-components=1 --wildcards '*/bin/node'
tar -xJf "$NODE_CACHE/$NODE_TARBALL" -C "$STAGE/opt/image-studio/node" --strip-components=1 --wildcards '*/LICENSE'

echo "==> Copying backend source and docs"
cp -a "$ROOT/backend" "$STAGE/opt/image-studio/backend"
cp -a "$ROOT/backend_gpu" "$STAGE/opt/image-studio/backend_gpu"
cp -a "$ROOT/backend_cpu" "$STAGE/opt/image-studio/backend_cpu"
cp -a "$ROOT/docs" "$STAGE/opt/image-studio/docs"
cp -a "$ROOT/pyproject.toml" "$ROOT/uv.lock" "$ROOT/README.md" "$ROOT/LICENSE" "$ROOT/ATTRIBUTIONS.md" "$STAGE/opt/image-studio/"

echo "==> Installing launchers, units and desktop entry"
install -m 0755 "$LINUX_DIR/image-studio" "$STAGE/opt/image-studio/bin/image-studio"
install -m 0755 "$LINUX_DIR/image-studio-backend-setup" "$STAGE/opt/image-studio/bin/image-studio-backend-setup"
ln -s /opt/image-studio/bin/image-studio "$STAGE/usr/bin/image-studio"
install -m 0644 "$LINUX_DIR/image-studio.desktop" "$STAGE/usr/share/applications/image-studio.desktop"
install -m 0644 "$LINUX_DIR/icon.svg" "$STAGE/usr/share/icons/hicolor/scalable/apps/image-studio.svg"
install -m 0644 "$LINUX_DIR/image-studio.service" "$STAGE/lib/systemd/system/image-studio.service"
install -m 0644 "$LINUX_DIR/image-studio.default" "$STAGE/etc/default/image-studio"

echo "==> Writing Debian control files"
INSTALLED_SIZE="$(du -sk "$STAGE" | cut -f1)"
sed -e "s/__VERSION__/${VERSION}/g" -e "s/__INSTALLED_SIZE__/${INSTALLED_SIZE}/g" \
  "$LINUX_DIR/control.in" > "$STAGE/DEBIAN/control"
install -m 0755 "$LINUX_DIR/postinst" "$STAGE/DEBIAN/postinst"
install -m 0755 "$LINUX_DIR/prerm" "$STAGE/DEBIAN/prerm"
install -m 0755 "$LINUX_DIR/postrm" "$STAGE/DEBIAN/postrm"
printf '%s\n' "/etc/default/image-studio" > "$STAGE/DEBIAN/conffiles"
(cd "$STAGE" && find . -type f ! -path './DEBIAN/*' -print0 | xargs -0 md5sum > DEBIAN/md5sums)

mkdir -p "$DIST"
DEB="$DIST/image-studio_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE" "$DEB"
echo "Built: $DEB"
