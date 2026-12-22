#!/bin/bash
# On Windows use dl_rwf.py: curl in Git Bash garbles the Chinese file names
cd "$(dirname "$0")/../data/crime/raw_rwf" || exit 1
cat ../../../train/rwf_files.txt | xargs -P3 -I{} bash -c 'f="{}"; o="${f#data/}"; mkdir -p "$(dirname "$o")"; [ -s "$o" ] || curl -sL --fail --retry 5 --retry-delay 3 --retry-all-errors -o "$o" "https://huggingface.co/datasets/A1mal/RWF-2000-Dataset/resolve/main/$(echo "$f" | sed "s/ /%20/g")"'
echo done > ../dl_done_rwf.txt
