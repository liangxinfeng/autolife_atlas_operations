#!/usr/bin/env bash
set -e
bash "$ATLAS_ROOT/deployment/prepare_control_session"
exec python -m autolife_atlas_operations.app "$@"
