#!/bin/bash
# Fetch recent history of six public repositories, each at a pinned commit, for
# prepare.py. Nothing is checked out or run. Needs the network and about 60 MB.
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=data-in/change-check/repos

fetch() {
  local path=$dir/${1#*/}
  git init -q "$path"
  git -C "$path" fetch -q --no-tags --depth 600 "https://github.com/$1.git" "$2"
  git -C "$path" update-ref HEAD FETCH_HEAD
}

fetch astral-sh/uv 26bb5c78b06c26b55bf29f766eeb5ab703ad0f1d
fetch huggingface/peft ffbece50fa9bb146853a28e92e5cc4cb9f4a31af
fetch simonw/datasette fa8ff0888421c6a68da33ac223072d0afbbc7462
fetch pytest-dev/pytest 38878cdfb9bc8b4a0a7a46eca42c1f1f50044d0f
fetch huggingface/trl 860d4b94986bbcdbf95608f856a6918f2321bf66
fetch tox-dev/tox 403907280886b0fc27d2e5008544d892b2419f85
