# MPSGraph silent-output reproducer

A minimal iOS app showing this: after iOS stops GPU work twice on an `MTLCommandQueue`, `MPSGraph.run(with:feeds:targetTensors:targetOperations:)` on the same queue returns wrong values and reports no error. Encoding the same graph into an `MPSCommandBuffer` does report an error, and so does `runAsync`.

Written with an AI assistant (Claude); see `AI_DISCLOSURE.md` at the top of this repository.

## Files

| File | What it is |
|---|---|
| `Sources/ReproCore.swift` | The whole test: tiny graph, CPU reference, long kernel, three ways to call the graph |
| `Sources/ReproApp.swift` | SwiftUI shell: runs one trial on launch and writes `Documents/result_<trial>.json` |
| `project.yml` | XcodeGen project (no signing team inside) |
| `mac_check/main.swift` | Runs the same test on macOS from the command line, to check the comparison code |
| `summarize_runs.py` | Builds a table from the `result_<n>.json` files copied off the phone |

## One trial

1. Make one command queue and a graph `Y = ReLU(X·W)`, with X 128×256 and W 256×64 in float32.
2. **Phase 0:** call the graph three ways on that queue (`encoded`, `sync`, `async`). Compare each result with the CPU result, using max |difference| ≤ 0.01. Each call gets new random X, so a stale result cannot pass.
3. Submit a long compute kernel on the same queue: one threadgroup of 64 threads, sized to about 6 s. On iPhone, iOS stops it after about 0.25–0.9 s. If it was not stopped, submit it again (at most 3 tries).
4. **Phase 1:** the three calls again.
5. Submit the long kernel again.
6. **Phase 2:** the three calls again.

One trial is one fresh launch. After the second stop, iOS refuses later GPU work from this process.

## Build and run

```
xcodegen generate
open MPSGraphSilentRepro.xcodeproj      # choose your team under Signing & Capabilities, run on an iPhone
```

One trial is one fresh launch: start the app, wait for the result screen, close it from the app switcher, start it again. Copy `Documents/result_<n>.json` off the phone (Xcode → Devices → the app → Download Container) into `runs_v2/` and run `python3 summarize_runs.py`.

macOS check (no short GPU time limit on macOS, so the kernel finishes and every call should be correct):

```
swiftc -O Sources/ReproCore.swift mac_check/main.swift -o /tmp/repro_check && /tmp/repro_check
```

## Reading a result

`calls` has 9 entries, one per phase × API. The fields that matter:

- `errorReported` — did the API report an error?
- `outputCorrect` — was the output within 0.01 of the CPU result?
- `silentWrong` — no error reported, and the output was wrong.
- `silentWrongCalls` — the list of calls where that happened.

`longKernelRuns` holds the Metal error code of each long kernel: 2 = stopped by iOS ("hang"), 4 = ignored.
