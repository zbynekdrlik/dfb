#!/usr/bin/env bash
# Builds the plug-in and lets pluginval, a host made for testing, try it. In that host and not in Live, because
# it hands over blocks of any size and turns every knob while it plays.
set -euo pipefail
cd "$(dirname "$0")/../.."
kept=${XDG_CACHE_HOME:-$HOME/.cache}/dfb-plugin-check
# Its own folder each time: two of these may run at once, by hand and for a push.
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
name=pluginval_Linux.zip
hash=c01c49d8063965c4c2dea8324468336768f5c9139e0b1caebde14c2400b55352
mkdir -p "$kept"
if ! echo "$hash  $kept/$name" | sha256sum --check --status 2>/dev/null; then
  curl -fsSL -o "$work/$name" "https://github.com/Tracktion/pluginval/releases/download/v1.0.4/$name"
  echo "$hash  $work/$name" | sha256sum --check
  mv "$work/$name" "$kept/$name"
fi
unzip -oq "$kept/$name" -d "$work"

cargo build --locked -p dfb-plugin
built=$(cargo metadata --format-version 1 --no-deps --locked | sed -E 's/.*"target_directory":"([^"]+)".*/\1/')/debug
bundle=$work/dfb.vst3/Contents/x86_64-linux
mkdir -p "$bundle"
cp "$built/libdfb_plugin.so" "$bundle/dfb.so"
# 44.1 and 192 kHz are rates it cannot work at. The host must survive them.
DFB_LOG_DIR=$work/logs "$work/pluginval" --strictness-level 10 --skip-gui-tests \
  --sample-rates 48000,96000,44100,192000 --block-sizes 1,64,100,128,256,480,512 --validate "$work/dfb.vst3"
grep -l "NOTHING IS FILTERED" "$work"/logs/*.log | wc -l | sed 's/$/ logs say that nothing was filtered/'
grep -q "NOTHING IS FILTERED.*not at 44100 Hz" "$work"/logs/*.log
