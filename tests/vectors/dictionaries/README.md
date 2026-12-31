# Frames written by the zstd program with our dictionaries

- Program: `*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***`, SHA-256 `fff0fa45bc7c92bf5723ccee72f7fa3c9820a89d453283329961dda642b03497`.
- The two dictionaries are written by this crate (`dictionary_format`) around the input `text-1k`: one gives a code to every byte, the other only to the bytes the input holds.
- `manifest.tsv` gives the command that wrote each frame.

SHA-256 of each file:

```text
cfbe4ee37378b19156465068ebb3ba92186faa4f7e4ef763499d6f85cb0c031e  ./records-40k.l1.every-symbol.zst
8ece3d6b80fef1e1881fee14cca0983aa3d163f4d1f9605dd1e124755347079a  ./records-40k.l1.partial-literals.zst
166914db333616a6cf98ad20a028fe558f8e875ea444631ba0bed607ba3144b2  ./records-40k.l19.every-symbol.zst
83edb2636f6294a11964c5fa6ba10b0b8e83c0feded354d348af7e10ae5ef0c7  ./records-40k.l19.partial-literals.zst
4fa125327b9daa09a4e82852ca61bf91cf6667440f76538d12a6e8d9c8d55dfa  ./records-40k.l3.every-symbol.zst
7511a0e64b02d2adce121887f634480e10c82e56836f6ad5ae4aff0e64566682  ./records-40k.l3.partial-literals.zst
71aa59b70d478ca3a39eebae4d274e0a7d0a529c2ec504134e2d81e7a6bdba51  ./text-150k.l1.every-symbol.zst
502fac81d92dbda9d4974a71a2a8b820cd1ae6448eaf848e46a7eed769d93aa2  ./text-150k.l1.partial-literals.zst
ae9aadbdcacf1485f00587c8870d5a3cce336d2a624630c0862c59f2cc72ca10  ./text-150k.l19.every-symbol.zst
1b793f248f98760aa31d6a1468123d1f0e5cf4ae6c93878160bf270f849d6c63  ./text-150k.l19.partial-literals.zst
8bd9782898bb049c578945600a00ab36ecc7142e249a9b877c70d5afd3de048b  ./text-150k.l3.every-symbol.zst
8527811d2a340116c37c36e4dd22f0cf2607a7c5c322601bb843e76aba2f6ef3  ./text-150k.l3.partial-literals.zst
1fe66b10fa9f136cd64b99c5143f0f255ae20848508aae6582de8658e104f82d  ./every-symbol.dict
6abd97704c54d4f26aec81d3f51bc9ee50d37b38d61724aa47326d6174d890b7  ./partial-literals.dict
```
