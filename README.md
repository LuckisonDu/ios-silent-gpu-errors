# Silent GPU errors in on-device training on iPhone: Klaxon and ShadowStep

When an iPhone gets hot, iOS can stop GPU work before it finishes. Some APIs report this. Others do not: the
synchronous MPSGraph `run(with:feeds:targetTensors:targetOperations:)` returns normally, and the output buffer
still holds old values. A training loop then uses a wrong result and keeps going. The loss can look normal.

This repository has two small Swift libraries that catch these errors, a minimal reproducer, and a summary of the
measurements behind them.

| Part | What it does | Cost |
|---|---|---|
| **Klaxon** (`Sources/Klaxon`) | Hooks `-commit` on the process's Metal command buffers, works out which buffers belong to a call (including those committed by framework threads), waits for them and throws if any failed | A completion handler per buffer; overhead measured on a Mac with Core ML models, see `tools/` |
| **ShadowStep** (`Sources/ShadowStep`) | Checks a GPU training result on the CPU before it is used: one random ±1 projection of the update, or a full CPU recomputation | One projection: O(rows·cols), instead of O(rows·cols·batch) for the step |
| **FullTrainingCheck** (`Sources/ShadowStep/FullTrainingCheck.swift`) | ShadowStep for a fully trained attention stack: checks the forward pass, the backward pass and every weight update of one step against the GPU's own inputs to each stage | O(L·d) per check, plus 64 sampled attention rows |
| **Reproducer** (`repro/MPSGraphSilentRepro`) | iOS app: after iOS stops GPU work twice on a queue, `MPSGraph.run` returns zeros with no error, while `encode` + command-buffer status and `runAsync` report the error | — |

## What we measured (iPhone 12 / 12 Pro / 13, iOS 26.5.2 and 27.2.1, December 2026)

All numbers are from our own runs. One training step of a single attention layer (32,768 positions × 256 features,
MPSGraph fused attention) puts 3 to 4 seconds of GPU work into one command buffer.

| Way of running the step (hot phones, thermal state Serious) | Steps | Wrong results used |
|---|---|---|
| Synchronous MPSGraph `run` (no error output) | 1,447 | 1,361 (94%), with 0 errors reported |
| Read the status of the last command buffer | 1,339 | 1,183 (88%) |
| ShadowStep projection check, retry, CPU fallback after 3 failures | 534 | 0 |
| Split the attention into 2 to 64 short GPU tasks, read each task's status | 1,022 | 0 |
| Real text (Pride and Prejudice): synchronous `run` or last status / ShadowStep / split into 16 | 554 / 134 / 77 | 386 / 0 / 0 |
| Full model, every layer trained (4 layers, written-out attention, 4,096 positions): take every result / FullTrainingCheck + retry, skip after 3 | 3,467 / 4,415 | 8 / 0 |

What iOS does (Klaxon records every buffer):

* **"Impacting Interactivity"**: iOS ends one buffer after about 0.2 s (or about 30 ms right after an app relaunch);
  the other buffers of the step finish and the *last* one reports success. Reading only the last status misses it.
* **Whole-GPU reset**: about 5.0 s after commit, all 3 buffers of the step end with "Discarded (victim of GPU
  error/recovery)". 82 of 83 resets came between 5.0 and 5.5 s; 28 first buffers ran past 5 s without a reset.
* **Marker test**: we filled the output with 7777 before each GPU attempt. In 33 of 35 resets nothing was written;
  the API still reported success.
* When the framework itself splits the step into short buffers (a 2-layer character Transformer, 21 buffers of
  15 to 35 ms per step), we saw 0 failed buffers in 116,250 on hot phones, and the final weights were
  bit-identical across runs.

* **Full-model training fails too.** MPSGraph cannot differentiate its fused attention, so full training spells it out and the
  GPU work is split into 11 buffers per step. Hot phones still lost buffers: 64 of 7,882 steps (6 phones), with 0 errors
  reported by MPSGraph. FullTrainingCheck flagged all 64 (95% CI 94–100%) and none of the 7,818 clean steps (95% upper bound
  0.05%); the check took a median 15% of the GPU time.
* **A Mac does not do this.** On an M4 Mac (macOS 26.6.2) one 21.6-second fused-attention buffer finished correctly 12 of 12
  times, so cutting long GPU work is an iOS policy, not a property of the Apple GPU or of MPSGraph.

More detail and the limits of these tests: [`RESULTS.md`](RESULTS.md).

## Use

```swift
// Package.swift: .package(url: "<this repository>", branch: "main"), then depend on "Klaxon" and/or "ShadowStep".
import Klaxon
import ShadowStep

Klaxon.install()                                                   // once, at start-up
do {
    let out = try Klaxon.checked { try model.prediction(from: input) }   // throws KlaxonFailure if any buffer failed
} catch let f as KlaxonFailure { print(f) }

// After a GPU training step of a linear layer Y = A·W with mean squared error:
let v = ShadowStep.checkLinearMSEUpdate(old: W, new: Wgpu, A: A, T: T, L: L, k: k, n: n, lr: lr, seed: UInt64(step))
if v.bad { /* rerun the step, or compute it on the CPU */ }
```

Self-tests (macOS; no iPhone needed):

```
swift build -c release
.build/release/shadowstep-selftest    # 80 clean checks, 0 false alarms; 360 wrong results, 0 missed
.build/release/fulltraining-selftest  # 20 exact training steps, 0 false alarms; 12 kinds of wrong result, 240 of 240 caught
.build/release/klaxon-selftest        # provokes GPU failures on purpose; about 30 s
```

## Limits

* Klaxon only sees GPU work. Work that Core ML runs on the CPU or Neural Engine has no command buffers. That
  Core ML uses one queue for all buffers of a prediction is what we observed on iOS 26 and 27, not documented.
* ShadowStep's projection check is probabilistic: one ±1 vector misses a single wrong entry 5× the tolerance with
  probability at most about 1.2 × 10⁻⁴, but errors that cancel can be missed with probability up to 1/2 per
  vector ([`THEORY.md`](THEORY.md)). The probe is derived from the step number; it is not secret.
* FullTrainingCheck is written for one model shape (residual attention layers, a linear output layer, mean squared error,
  plain SGD). Other layers need their own identities. It samples 64 attention rows, so a wrong value in a row it did not
  sample is caught only through the projections.
* Phones: iPhone 12 (A14), iPhone 12 Pro (A14) and iPhone 13 (A15), iOS 26.5.2 and 27. We have not tested newer
  chips or Android.

## Status of other frameworks (read from their source, December 2026)

PyTorch MPS (2.16) and MLX (≥ 0.32) report failed command buffers. llama.cpp reports them at inference, but its
training loop (`ggml_opt_eval`) ignores the returned status. Apple's MPSGraph training sample does not read the
error. Details and links in [`RESULTS.md`](RESULTS.md#other-frameworks).

## License and authorship

MIT, see [`LICENSE`](LICENSE). Code and text were written with an AI assistant (Claude); see
[`AI_DISCLOSURE.md`](AI_DISCLOSURE.md). Part of a high-school research project (ISEF 2027).
