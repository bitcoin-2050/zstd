// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

// Plays the crate in a WebAssembly machine: node check.mjs, after the build that src/lib.rs says.
import { readFileSync } from "node:fs";

const target = process.env.CARGO_TARGET_DIR ?? new URL("target", import.meta.url).pathname;
const program = readFileSync(`${target}/wasm32-unknown-unknown/release/zstd_wasm_check.wasm`);
const { instance } = await WebAssembly.instantiate(program, {});
const { is_right: isRight, is_dictionary_right: isDictionaryRight } = instance.exports;

const wrong = [];
let played = 0;
for (const words of [1, 60, 700, 9_000, 70_000]) {
  for (let level = -7; level <= 22; level += 1) {
    // The slow levels need no large content to show a fault.
    if (level > 15 && words > 9_000) continue;
    played += 1;
    if (!isRight(words, level)) wrong.push(`level ${level}, ${words} words`);
  }
}
played += 1;
if (!isDictionaryRight()) wrong.push("a dictionary trained here");
for (const fault of wrong) console.log(`WRONG: ${fault}`);
console.log(`${played} checks, ${wrong.length} wrong`);
process.exit(wrong.length === 0 ? 0 : 1);
