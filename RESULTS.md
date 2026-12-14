# Results

Phones: iPhone 12 (A14, four units), iPhone 12 Pro (A14, 6 GB), iPhone 13 (A15); iOS 27.0.1 to 27.2.1 (the iPhone 12 Pro ran iOS 26.5.2); December
2026. "Hot" = thermal state Serious; runs stop at Critical. Nothing is injected unless stated, there is no added
load and no app switching.

## 1. A small classifier (MPSGraph, CIFAR-10 image features)

| Test | Result |
|---|---|
| Synchronous MPSGraph `run`, 387 runs on 3 phones | 0 errors reported, even when iOS stopped GPU work |
| 5 stops in a row: error-aware recovery vs. ShadowStep, 30 paired runs | correct in 0 of 30 vs. 30 of 30 (exact McNemar p = 1.9 × 10⁻⁹) |
| One stop: error-aware recovery | 30 of 30 correct (the stopped long task reports its own error) |
| Injected faults (reversed, halved, doubled, not finite, stale span) | 480 of 480 caught by ShadowStep and by the projection check; 0 of 480 reported by Metal |
| False alarms | 0 in 25,272 clean steps |
| Ordinary use: switching apps for 5 or 30 s | 96 of 96 runs correct, 0 GPU errors |
| Time limit for one GPU task (one dispatch) | never stopped under 0.25 s (84 of 84); iPhone 12 stopped 119 of 120 tasks ≥ 0.26 s, near multiples of 0.25 s |

Time per step at 16,384 hidden units (33.7 M parameters), iPhone 12 / iPhone 13: CPU only 71 / 60 ms; GPU unchecked
38 / 24 ms; full CPU recomputation (ShadowStep) 123 / 104 ms; projection check overlapped with the next GPU step
42.5 / 29.5 ms (1.13 × / 1.25 × the unchecked GPU, 0.60 × / 0.50 × the CPU).

## 2. An attention layer (MPSGraph fused attention, 32,768 positions × 256 features)

One training step is 3 command buffers; the first (the attention) holds 3 to 4 s of GPU work.

| Way of running the step, hot phones, new data every step | Steps | Wrong results used | Errors reported by Metal | Final distance from exact training (median) |
|---|---|---|---|---|
| Read the status of the last command buffer | 1,339 | 1,183 (88%) | 136 | 84% |
| Synchronous `run` (no error output) | 1,447 | 1,361 (94%) | 0 | 88% |
| Projection check, retry, CPU fallback after 3 failures | 534 | 0 | 0 | about 10⁻⁶ |

* Klaxon flagged a failed buffer on all 2,544 steps whose wrong result was used. The final loss looked normal.
* **What iOS does.** On a hot phone iOS often ends the first buffer after about 0.2 s with "Impacting
  Interactivity"; the other two finish and the last one reports success. Or the whole GPU is reset: about 5.0 s
  after commit, all 3 buffers end with "Discarded (victim of GPU error/recovery)" (82 of 83 resets between 5.0
  and 5.5 s; 28 first buffers ran past 5 s without a reset, so 5 s is where resets happen, not a hard limit).
* **What is in the output (marker test).** Before every GPU attempt the output was filled with 7777. Of 113 hot
  unsplit steps, 38 failed; the synchronous `run` returned normally in all 38. In 33 of 35 whole-GPU resets
  nothing was written (100% marker left); 2 were cut while writing. ShadowStep flagged 38 of 38.
* **Cost of the check.** When the GPU keeps failing, the step falls back to the CPU: median 13.5 s per step with
  the attention really recomputed on the CPU, about 3 to 4 × a full GPU step on a cool phone.

### Splitting the attention into short GPU tasks

Each block of queries is its own command buffer; each task's own status is read; a failed task is rerun up to 3
times, then the step goes to the CPU.

| Blocks | Runs | Steps | Median task | Failed tasks | CPU fallbacks | Wrong results used |
|---|---|---|---|---|---|---|
| 2 | 6 | 207 | 2.0 s | 0 | 0 | 0 |
| 4 | 6 | 182 | 1.0 s | 3 | 1 | 0 |
| 8 | 6 | 167 | 0.57 s | 3 | 1 | 0 |
| 16 | 6 | 125 | 0.29 s | 6 | 2 | 0 |
| 64 | 6 | 122 | 0.08 s | 6 | 2 | 0 |

* 13,840 tasks, no whole-GPU reset; the longest task was 3.05 s.
* Every failed task was at step 1 or 2 of a run, right after the app was relaunched: the task was cut, then both
  reruns were cut after about 30 ms. Short tasks do not avoid these; reading each task's status catches them.
* Limit: the 2-block runs came first, while the phones were still mostly cool (13 of 207 steps hot).

### Real text

Same layer trained on Pride and Prejudice (public domain; next-character target).

| Way, hot phones | Steps | Wrong results used | CPU fallbacks |
|---|---|---|---|
| Synchronous `run` | 275 | 188 | 0 |
| Read the last status | 279 | 198 | 0 |
| ShadowStep projection check | 134 | 0 | 50 |
| Split into 16 blocks, each block's status | 77 | 0 | 1 |

Weights trained without a check ended up to 17% off exact training.

## 3. A small language model trained on the phone

A character-level Transformer (2 layers, 256 features, 4 heads, 1,024 characters, 1.88 M parameters) on Pride and
Prejudice; forward, backward and Adam in one MPSGraph. MPSGraph split each step into 21 command buffers of 15 to
35 ms.

* 42 runs, 5,580 steps (4,388 hot), 116,250 command buffers: 0 failed, 0 status errors.
* The final weights were bit-identical across runs and between the iPhone 12 and the iPhone 13 (the iPhone 12 Pro
  splits the step into 20 buffers and gets a different, but again identical, result).
* So the risk depends on how long one GPU task runs, not on the model being a Transformer.

## 4. llama.cpp inference on the phone

Qwen2.5-0.5B-Instruct Q8_0 answering the same 6,404-token prompt again and again on hot phones: when a command
buffer failed in a long prompt step, llama.cpp returned an error code (−3) and failed every later call. Silently
changed answers: 0.

## Other frameworks

Read from their source (default branch, 2026-12-09; llama.cpp re-checked 2026-12-14). Not run.

| Framework | Failed command buffer during training |
|---|---|
| PyTorch MPS | Reported since #198883 (2026-09-29) and #200398 (2026-10-12): `AcceleratorError` at the next sync. v2.14 and older: silent |
| MLX / mlx-swift | Reported since v0.32.0 (#3523): exception, or `exit` by default in Swift. Before: crash |
| llama.cpp (ggml-opt) | `ggml_metal_synchronize` logs and sets an error state; `ggml_opt_eval` ignores the status of `ggml_backend_sched_graph_compute` (`ggml/src/ggml-opt.cpp`), so a fine-tune keeps reading the loss |
| candle | `synchronize()` checks all buffers; CPU readback checks only the last one |
| wgpu (Metal HAL) | The completion handler does not read the status; open issues #9545 and #10875 |
| Apple sample "Training a neural network using MPSGraph" | The completion handler's error is unused; only the last buffer is waited on |
