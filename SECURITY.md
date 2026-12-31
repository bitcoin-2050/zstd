# Security

## Reporting a vulnerability

Do not open an issue, a pull request or a discussion. Use **Security → Report a vulnerability** on this repository: only the maintainer sees it.

Write it yourself, and give:

- the version or the commit;
- what an attacker can do, and what they need for it;
- a program or a test that shows it, and that you ran.

Any tool may help you find a bug. A report that you cannot explain yourself, or without anything to run, is closed.

## What counts

- A crash, a hang or unbounded memory on data that comes from outside.
- A difference with the Bitcoin network on what is valid.
- A wrong result: a hash, a signature, a decoded value.
- Reading or writing outside of memory.

Not a vulnerability: an API used against its documentation, an outdated dependency that is not reachable, a scanner's output with no proof.

## What happens next

You get an answer, then a fix with a test, then a new version. The report is published once people have had time to update, with your name if you want it. Please keep it private until then.

There is no bug bounty.

## Supported versions

The latest one.
