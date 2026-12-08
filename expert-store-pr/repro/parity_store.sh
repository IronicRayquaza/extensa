#!/usr/bin/env bash
# Unit tests + full real-model byte parity of the built store (all 122,880 copy ops vs the shards, pads zero).
# Usage: EXTENSA=... MODEL=... bash parity_store.sh
set -u
EXTENSA=${EXTENSA:-/root/extensa}
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
cd "$EXTENSA"
sync; echo 3 > /proc/sys/vm/drop_caches
/usr/bin/time -f "wall=%e s maxrss=%M KB" env EXTENSA_TEST_MODEL_DIR="$M" \
  EXTENSA_TEST_EXPERT_STORE="$M/.extensa-expert-store.bin" ./build/extensa-test
