#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <llama_cpp_repo_or_worktree> [--with <other_patch_dir>]" >&2
    exit 1
fi

TARGET_REPO="$(realpath "$1")"
shift
WITH_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        --with)
            [ $# -ge 2 ] || { echo "ERROR: Missing path for --with" >&2; exit 1; }
            WITH_DIR="$(realpath "$2")"
            shift 2
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${PATCH_DIR:-$(cd -- "$SCRIPT_DIR/../patches" && pwd)}"

shopt -s nullglob
SERIES=("$PATCH_DIR"/00*.patch)
COMBINED=("$PATCH_DIR"/combined-*.patch)
shopt -u nullglob

if [ "${#SERIES[@]}" -eq 0 ]; then
    echo "ERROR: No 00*.patch series found in $PATCH_DIR" >&2
    exit 1
fi
if [ "${#COMBINED[@]}" -ne 1 ]; then
    echo "ERROR: Expected exactly 1 combined-*.patch in $PATCH_DIR, found ${#COMBINED[@]}" >&2
    exit 1
fi

echo "Checking patch series (${#SERIES[@]} patches) on $TARGET_REPO ..."
git -C "$TARGET_REPO" apply --check "${SERIES[@]}"
echo "  OK: 00*.patch series applies cleanly"

echo "Checking combined patch ($(basename "${COMBINED[0]}")) on $TARGET_REPO ..."
git -C "$TARGET_REPO" apply --check "${COMBINED[0]}"
echo "  OK: combined patch applies cleanly"

series_files=$(git apply --stat "${SERIES[@]}" | awk '/\|/{print $1}' | LC_ALL=C sort -u)
comb_files=$(git apply --stat "${COMBINED[0]}" | awk '/\|/{print $1}' | LC_ALL=C sort -u)
if [ "$series_files" != "$comb_files" ]; then
    echo "ERROR: File list mismatch between 00*.patch series and combined patch!" >&2
    diff -u <(printf '%s\n' "$series_files") <(printf '%s\n' "$comb_files") || true
    exit 1
fi
echo "  OK: series and combined patch cover identical file set ($(printf '%s\n' "$series_files" | wc -l) files)"

if [ -n "$WITH_DIR" ]; then
    shopt -s nullglob
    OTHER_COMB=("$WITH_DIR"/combined-*.patch)
    shopt -u nullglob
    if [ "${#OTHER_COMB[@]}" -ne 1 ]; then
        echo "ERROR: Expected exactly 1 combined-*.patch in $WITH_DIR" >&2
        exit 1
    fi
    echo "Checking combined composition against $(basename "${OTHER_COMB[0]}") ..."
    git -C "$TARGET_REPO" apply --check "${COMBINED[0]}" "${OTHER_COMB[0]}"
    echo "  OK: bidirectional combined patches compose cleanly (0 conflicts)"
fi
