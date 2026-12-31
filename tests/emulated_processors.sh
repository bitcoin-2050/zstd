#!/bin/sh
# Copyright 2026 Mounir R'Quiba
# SPDX-License-Identifier: Apache-2.0
#
# The same frames and the same contents on x86-64 processors that have the faster instructions, that lack them, and that
# announce some without the others. On each processor, emulated by QEMU, every file is compressed at three levels and read
# back, sound and with one byte changed; whatever the processor, the bytes written and the answers are those of the first one.
#
#   tests/emulated_processors.sh <file>...
#
# Needs `qemu-x86_64` and the Rust target `x86_64-unknown-linux-musl` (`rustup target add x86_64-unknown-linux-musl`).
# `RUNNER` replaces `qemu-x86_64`, for instance by a command that runs it in a container.
set -eu
[ "$#" -ge 1 ] || { sed -n '5,13p' "$0"; exit 2; }
crate=$(cd "$(dirname "$0")/.." && pwd)
runner=${RUNNER:-qemu-x86_64}
target=x86_64-unknown-linux-musl
work=$(mktemp -d "${TMPDIR:-/tmp}/emulated-processors.XXXXXX")
trap 'rm -rf "$work"' EXIT
# The example program in a package of its own, which needs the crate alone: the tests of the crate need a C compiler for the
# target, the crate does not.
mkdir -p "$work/pipe/src"
cp "$crate/examples/zstd_pipe.rs" "$work/pipe/src/main.rs"
cat > "$work/pipe/Cargo.toml" << MANIFEST
[package]
name = "pipe"
version = "0.0.0"
edition = "2024"

[dependencies]
bitcoin2050-zstd = { path = "$crate" }

[workspace]
MANIFEST
(cd "$work/pipe" && RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes" cargo build --release --target "$target" >&2)
program=$work/pipe/target/$target/release/pipe

# What one processor writes and reads, as one line of digests for each file and level.
answers_of() {
    processor=$1
    shift
    for file in "$@"; do
        for level in 1 3 9; do
            frame=$work/frame
            $runner -cpu "$processor" "$program" compress "$level" < "$file" > "$frame"
            $runner -cpu "$processor" "$program" decompress < "$frame" | cmp -s - "$file" || { echo "$processor: $file at level $level is not read back"; return 1; }
            # One byte changed in the middle of the frame: refused, or read to the same bytes everywhere.
            size=$(wc -c < "$frame")
            { head -c "$((size / 2))" "$frame"; printf '\125'; tail -c "+$((size / 2 + 2))" "$frame"; } > "$frame.damaged"
            if $runner -cpu "$processor" "$program" decompress < "$frame.damaged" > "$frame.opened" 2> /dev/null; then verdict=opened; else verdict=refused; fi
            echo "$(basename "$file") $level $(cksum < "$frame") $verdict $(cksum < "$frame.opened")"
        done
    done
}

# With everything; older ones; one group missing; AVX2 announced without an older group, which no processor does but an
# emulator can be told to.
processors="Haswell Nehalem qemu64 Haswell,-avx2 Haswell,-bmi1 Haswell,-bmi2 Haswell,-abm Haswell,-xsave Haswell,-sse4.1 Haswell,-ssse3 Haswell,-sse3"
answers_of Haswell "$@" > "$work/expected"
failures=0
for processor in $processors; do
    if answers_of "$processor" "$@" > "$work/answers" && cmp -s "$work/answers" "$work/expected"; then
        echo "$processor: the same frames and the same answers"
    else
        echo "$processor: DIFFERENT"
        failures=$((failures + 1))
    fi
done
exit "$failures"
