#!/usr/bin/env bash
set -euo pipefail

RUNTIME_SOCK="$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"
X11_ARGS=()
if [[ -n "${DISPLAY:-}" && -d /tmp/.X11-unix ]]; then
  X11_ARGS=(-e "DISPLAY=$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix)
fi

exec podman run --rm -it \
  --name gpu4cu-sandbox \
  --group-add keep-groups \
  --shm-size=1g \
  --device /dev/dri \
  -e "WAYLAND_DISPLAY=$WAYLAND_DISPLAY" \
  -e "XDG_RUNTIME_DIR=/tmp/xdg" \
  -e GDK_BACKEND=wayland \
  -e QT_QPA_PLATFORM=wayland \
  -e SDL_VIDEODRIVER=wayland \
  -v "$RUNTIME_SOCK:/tmp/xdg/$WAYLAND_DISPLAY" \
  "${X11_ARGS[@]}" \
  docker.io/library/archlinux:latest bash
