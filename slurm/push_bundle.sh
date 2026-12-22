#!/bin/bash
# Send one result file from Aire to the local machine through GitHub, without touching ~/Iris:
# the file goes alone onto a fresh branch transfer-<name> of the same repository.
#   bash ~/Iris/slurm/push_bundle.sh $IRIS_RUNS/analysis/caption_showcase_final.tar.gz
# Asks for the GitHub username and token as before. Delete the branch once fetched locally.
set -euo pipefail
file=$(readlink -f "${1:?file to send}")
[[ -f "$file" ]] || { echo "!! no such file: $file"; exit 1; }
size=$(stat -c %s "$file")
(( size < 95 * 1024 * 1024 )) || { echo "!! $(basename "$file") is $((size / 1048576)) MB; GitHub refuses files over 100 MB"; exit 1; }
name=$(basename "$file"); name=${name%%.*}
branch="transfer-${name//_/-}"
url=$(git -C "${IRIS_REPO:-$HOME/Iris}" remote get-url origin)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$file" "$tmp/"
git -C "$tmp" init -q
git -C "$tmp" checkout -q -b "$branch"  # not init -b: older git on the cluster
git -C "$tmp" add -A
git -C "$tmp" -c user.name=aire-transfer -c user.email=aire-transfer@localhost commit -q -m "Transfer $(basename "$file")"
git -C "$tmp" push --force "$url" "$branch"
echo "[pushed] $(basename "$file") ($((size / 1048576)) MB) -> branch $branch"
