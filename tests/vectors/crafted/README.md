# Frames built by hand: sequences at their longest

Four frames built by `src/extreme_bits_vectors.rs`, whose test `inverse_every_vector_is_rebuilt_byte_for_byte` builds them again. They hold the longest sequences the format allows, the case of `facebook/zstd#4418` (discussion `r2387029914`), fixed by `facebook/zstd#4509`.

| File | Extreme sequence | Bits read after a refill (extra bits + state transitions) |
| --- | --- | --- |
| `ll16-of26-ml0.zst` | literals length of 16 extra bits, offset of 26, match length of none | 42 + 26 = 68 |
| `ml16-of26-ll0.zst` | match length of 16 bits, offset of 26, no literal | 42 + 26 = 68 |
| `bits-57-one-refill.zst` | match of 5 bits, offset of 26 | 31 + 26 = 57, the most one refill serves |
| `bits-58-three-refills.zst` | literals of 1 bit, match of 5, offset of 26 | 32 + 26 = 58, one bit more |

Each frame has a window of 128 MiB and a history of RLE blocks of 128 KiB, each of another byte. Then comes one compressed block: 1,600 ordinary sequences, the extreme one, and eight ordinary ones. The extreme match starts 17 bytes before the border of two history blocks, so that an offset read wrong by any amount changes the output.

zstd 1.5.7 and 1.6.0 and this crate give the same output. Its FNV-1a:

| File | FNV-1a |
| --- | --- |
| `bits-57-one-refill.zst` | `d588d75d2f277230` |
| `bits-58-three-refills.zst` | `c748f84e3ed1cff8` |
| `ll16-of26-ml0.zst` | `21624ca0fc106848` |
| `ml16-of26-ll0.zst` | `4a5fdc283321227e` |
