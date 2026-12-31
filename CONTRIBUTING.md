# Contributing

Bug reports and small, focused fixes are welcome. Read this page first: a pull request that breaks one of these rules is closed without review.

These rules are for contributions from outside.

## Language models

You may use one as a tool. The change is still yours, and you answer for it:

- you know the language, and you could have written the change yourself;
- you have read every line, you know what it does and what it touches, and you can explain it without help;
- you write the pull request, the issues, the comments and the answers yourself, in your own words. If you quote a model, say so, and say why it matters;
- no agent opens a pull request or an issue, comments or reviews on its own;
- no tool is named as the author or a co-author of a commit.

A contribution that does not follow this can be closed without review. Your English does not need to be perfect.

## Before you write code

- Open an issue first, and wait for an answer. Only an obvious fix of a few lines can skip it.
- One pull request, one subject. No reformatting, renaming or cleanup along the way.
- No new dependency. No `unsafe`. Ask in the issue if you think you need one.
- No code copied from another project, whatever its license. Name the work you learned from.

## Code

- Whole names, short functions, one thing per function.
- No `unwrap`, `expect` or `panic!` on data that comes from outside.
- Errors say what failed, where and why. None is ignored.
- Comments say why, not what.

These must pass, without a warning:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Tests

Every change comes with its tests. The name of a test starts with what it proves:

- `passing_` the expected path works
- `breaking_` the wrong path is refused, with the exact error
- `neutral_` what must not change does not
- `inverse_` the other way round gives back the start
- `derived_` a consequence holds: an invariant, a format, an order

A bug fix has a test that fails without it. Never change an existing test to make it pass.

## Bitcoin rules

Anything that touches consensus, a protocol or a file format cites its source: a BIP, a specification, or a block of the main chain that shows it. "Everyone does it" is not a source.

## Speed

A pull request that claims to be faster gives the numbers before and after, the machine, and the command to run them again. Both sides do the same work.

## Commits

- Your real name, and a sign-off on each commit (`git commit -s`). It certifies the [Developer Certificate of Origin](https://developercertificate.org): the work is yours to give.
- A short subject that says what changed. The body says why.
- Your contribution is under the license of this repository.

## What gets closed

- Typo-only pull requests, badges, mass renames, dependency bumps nobody asked for.
- Changes with no issue, no test, or no reason given.
- Advertising, tokens, and requests for an airdrop or a listing.

No answer is promised within a given time, and a good patch can still be refused.

## Conduct

Talk about the code, not the person. Insults, harassment and spam get the account blocked.

## Security

Never open an issue for a vulnerability. See [SECURITY.md](SECURITY.md).
