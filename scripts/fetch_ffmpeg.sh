#!/usr/bin/env bash
# Fetch the pinned static FFmpeg build into cache/tools/ffmpeg and verify it.
set -euo pipefail
TAG=autobuild-2026-12-07-13-42
NAME=ffmpeg-n8.1.4-4-g49be4137df-linux64-gpl-8.1.tar.xz
SHA256=7baa7bd1bd821cd112d4a39e6365df9780088dd6fc24bbc67a26dde963035b2d
URL=https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/$TAG/$NAME
DEST="$(cd "$(dirname "$0")/.." && pwd)/cache/tools"
mkdir -p "$DEST/ffmpeg"
curl -fL -o "$DEST/$NAME" "$URL"
echo "$SHA256  $DEST/$NAME" | sha256sum -c -
tar xf "$DEST/$NAME" -C "$DEST/ffmpeg" --strip-components=1
echo "FFmpeg installed at $DEST/ffmpeg/bin/ffmpeg"
