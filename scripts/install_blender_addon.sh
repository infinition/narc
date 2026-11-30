#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ADDON_SRC="$ROOT_DIR/blender_addon/narc_rc_engine"
BLENDER_ADDONS="$HOME/Library/Application Support/Blender/5.2/scripts/addons"

echo "Building libnarc_blender.dylib (release)..."
cargo build --release -p narc-blender --manifest-path "$ROOT_DIR/Cargo.toml"

mkdir -p "$ADDON_SRC/locales"
cp "$ROOT_DIR/locales/blender_fr.json" "$ROOT_DIR/locales/blender_en.json" "$ADDON_SRC/locales/"
rm -f "$ADDON_SRC/libnarc_blender.dylib"
cp "$ROOT_DIR/target/release/libnarc_blender.dylib" "$ADDON_SRC/libnarc_blender.dylib"

mkdir -p "$BLENDER_ADDONS"
rm -rf "$BLENDER_ADDONS/narc_rc_engine"
ln -s "$ADDON_SRC" "$BLENDER_ADDONS/narc_rc_engine"

echo "Installed symlink: $BLENDER_ADDONS/narc_rc_engine -> $ADDON_SRC"
