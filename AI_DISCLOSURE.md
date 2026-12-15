# AI use

* **Code.** `Klaxon`, `ShadowStep` (including `FullTrainingCheck`), the self-tests, the benchmarks and the reproducer were written with an AI
  coding assistant (Claude Code, Anthropic), from the project's own experiment code and design.
* **Text.** This README, `RESULTS.md` and `THEORY.md` were drafted with the same assistant and checked against the
  result files.
* **Data.** Every number comes from runs on our own iPhones. The tables were produced by scripts from the result
  files, not typed by hand.
* **What the self-tests show.** `shadowstep-selftest`, `fulltraining-selftest` and `klaxon-selftest` pass on macOS 26.6 (Apple M4). They do
  not prove the libraries work on every iPhone and iOS version.

This repository is part of a high-school research project (Regeneron ISEF 2027). Mistakes are ours; please open
an issue.
