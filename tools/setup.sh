#!/bin/sh
# The scripts in source/ expect the work folder /home/user/forge. This points it at source/.
# Run once per machine: sh tools/setup.sh
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
link=/home/user/forge
if [ -L "$link" ]; then
  echo "already linked: $link -> $(readlink "$link")"
elif [ -e "$link" ]; then
  echo "$link exists and is not a link; leaving it alone" >&2
  exit 1
else
  mkdir -p "$(dirname "$link")"
  ln -s "$root/source" "$link"
  echo "linked $link -> $root/source"
fi
