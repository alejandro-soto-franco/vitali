#!/usr/bin/env bash
# README.md is the canonical document. crates.io renders
# crates/vitali/README.md and PyPI renders crates/vitali-py/README.md, so both
# are copies. Run this after editing the root README, in the same commit.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
for dest in "$root/crates/vitali/README.md" "$root/crates/vitali-py/README.md"; do
    cp "$root/README.md" "$dest"
    echo "synced $dest"
done
