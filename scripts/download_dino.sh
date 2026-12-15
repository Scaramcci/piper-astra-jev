#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .models/grounding-dino-tiny
cd .models/grounding-dino-tiny
revision=a2bb814dd30d776dcf7e30523b00659f4f141c71
url="https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/$revision"
while read -r hash file; do
    if echo "$hash  $file" | sha256sum --check --status 2>/dev/null; then
        echo "$file OK"
        continue
    fi
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 20 \
        --speed-limit 1024 --speed-time 60 "$url/$file" -o "$file.part"
    echo "$hash  $file.part" | sha256sum --check
    mv "$file.part" "$file"
done < ../../scripts/dino.sha256
