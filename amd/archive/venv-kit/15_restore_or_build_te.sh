#!/usr/bin/env bash
# TransformerEngine: reuse the copy built on 2026-11-15 if it fits this venv, otherwise build it (15 min).
# The saved copy was built in /root/skyrl-amd-e1/venv against torch 2.13.0+rocm10.0.0 on Python 3.12, so it
# is only tried when all three match. An import check decides; on failure it is removed and rebuilt.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
tarball="${TE_TARBALL:-/mnt/shared/skyrl-amd-e1/transformer_engine-2.19.0+5035366-torch2.13.0rocm10.0.0-py312.tar}"
torch_ver="$(python -c 'import importlib.metadata as m; print(m.version("torch"))')"
py_ver="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ -f "$tarball" ] && [ "$torch_ver" = "2.13.0+rocm10.0.0" ] && [ "$py_ver" = "3.12" ] && [ "$E1_ROOT" = "/root/skyrl-amd-e1" ]; then
    echo "restoring TransformerEngine from $tarball"
    tar -C "$SITE_PACKAGES" -xf "$tarball"
    if python -c "import transformer_engine.pytorch" > "$E1_LOGS/15_te_restore_import.log" 2>&1; then
        python -c "import importlib.metadata as m; print('transformer_engine', m.version('transformer_engine'), '(restored)')"
        exit 0
    fi
    echo "restored copy does not import (see $E1_LOGS/15_te_restore_import.log); building instead"
    rm -rf "$SITE_PACKAGES"/transformer_engine "$SITE_PACKAGES"/transformer_engine-*.dist-info
fi
exec bash "$E1_KIT/20_build_te.sh"
