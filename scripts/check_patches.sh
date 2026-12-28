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
PATCH_DIR="$(realpath "${PATCH_DIR:-$SCRIPT_DIR/../patches}")"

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

series_files=$(git -C "$TARGET_REPO" apply --stat "${SERIES[@]}" | awk '/\|/{print $1}' | LC_ALL=C sort -u)
comb_files=$(git -C "$TARGET_REPO" apply --stat "${COMBINED[0]}" | awk '/\|/{print $1}' | LC_ALL=C sort -u)
if [ "$series_files" != "$comb_files" ]; then
    echo "ERROR: File list mismatch between 00*.patch series and combined patch!" >&2
    diff -u <(printf '%s\n' "$series_files") <(printf '%s\n' "$comb_files") || true
    exit 1
fi
echo "  OK: series and combined patch cover identical file set ($(printf '%s\n' "$series_files" | wc -l) files)"

check_sequential_pair() {
    local patch_a="$1"
    local patch_b="$2"
    local label="$3"
    local tmp_idx
    tmp_idx=$(mktemp "${TMPDIR:-/tmp}/check_patches_idx.XXXXXX")
    rm -f "$tmp_idx"
    if ! (
        export GIT_INDEX_FILE="$tmp_idx"
        trap 'rm -f "$tmp_idx"' EXIT
        git -C "$TARGET_REPO" read-tree HEAD \
            && git -C "$TARGET_REPO" apply --cached "$patch_a" \
            && git -C "$TARGET_REPO" apply --cached "$patch_b"
    ); then
        rm -f "$tmp_idx"
        echo "ERROR: Sequential composition failed ($label)" >&2
        return 1
    fi
    rm -f "$tmp_idx"
    echo "  OK: $label"
}

if [ -n "$WITH_DIR" ]; then
    shopt -s nullglob
    OTHER_COMB=("$WITH_DIR"/combined-*.patch)
    shopt -u nullglob
    if [ "${#OTHER_COMB[@]}" -ne 1 ]; then
        echo "ERROR: Expected exactly 1 combined-*.patch in $WITH_DIR" >&2
        exit 1
    fi
    echo "Checking sequential bidirectional composition against $(basename "${OTHER_COMB[0]}") ..."
    check_sequential_pair "${COMBINED[0]}" "${OTHER_COMB[0]}" "this -> other"
    check_sequential_pair "${OTHER_COMB[0]}" "${COMBINED[0]}" "other -> this"
fi
