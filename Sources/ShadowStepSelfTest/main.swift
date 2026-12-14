// shadowstep-selftest: runs the checks on the CPU with clean results and with the kinds of wrong results seen on
// iPhones (output never written = stale or zero, cut while writing = partly stale) or injected in the project's
// tests (reversed, halved, doubled, not finite, one wrong entry). Exits with status 1 if a clean result is flagged
// or a wrong one is missed. No GPU needed; runs on macOS and Linux.
// Written with AI assistance (Claude); see AI_DISCLOSURE.md.

import Foundation
import ShadowStep

var rng = SystemRandomNumberGenerator()
func randn(_ n: Int, _ s: Float = 1) -> [Float] { (0..<n).map { _ in Float.random(in: -1...1, using: &rng) * s } }

let L = 256, k = 64, n = 64, lr = 0.5
var falseAlarms = 0, missed = 0, cleanChecks = 0, faultChecks = 0

func exactUpdate(_ W: [Float], _ A: [Float], _ T: [Float]) -> [Float] {
    var E = [Double](repeating: 0, count: L * n)                         // A·W − T
    for i in 0..<L { for j in 0..<n { var s = 0.0; for c in 0..<k { s += Double(A[i * k + c]) * Double(W[c * n + j]) }; E[i * n + j] = s - Double(T[i * n + j]) } }
    var out = W
    for c in 0..<k { for j in 0..<n {
        var g = 0.0; for i in 0..<L { g += Double(A[i * k + c]) * E[i * n + j] }
        out[c * n + j] = Float(Double(W[c * n + j]) - lr * 2 / Double(L * n) * g)
    } }
    return out
}

let faults: [(String, ([Float], [Float]) -> [Float])] = [            // (name, (old, exactNew) -> wrong new)
    ("stale (never written: still the old weights)", { old, _ in old }),
    ("zeros", { old, _ in [Float](repeating: 0, count: old.count) }),
    ("reversed update", { old, ex in zip(old, ex).map { $0 - ($1 - $0) } }),
    ("halved update", { old, ex in zip(old, ex).map { $0 + ($1 - $0) / 2 } }),
    ("doubled update", { old, ex in zip(old, ex).map { $0 + 2 * ($1 - $0) } }),
    ("not finite", { _, ex in var w = ex; w[7] = .nan; return w }),
    ("cut while writing (first 30% written)", { old, ex in (0..<ex.count).map { $0 < ex.count * 3 / 10 ? ex[$0] : old[$0] } }),
    ("one entry wrong by 50x the update size", { old, ex in
        var w = ex; var big = 0.0
        for i in 0..<ex.count { big += Double(ex[i] - old[i]) * Double(ex[i] - old[i]) }
        w[123] += Float(50 * (big / Double(ex.count)).squareRoot()); return w }),
]

for trial in 0..<20 {
    let A = randn(L * k), T = randn(L * n), W = randn(k * n, 0.1)
    let ex = exactUpdate(W, A, T)
    let seed = UInt64(trial + 1)
    // Clean result (with float32 rounding).
    let clean = ShadowStep.checkLinearMSEUpdate(old: W, new: ex, A: A, T: T, L: L, k: k, n: n, lr: lr, seed: seed)
    cleanChecks += 1; if clean.bad { falseAlarms += 1; print("false alarm, trial \(trial): \(clean)") }
    let full = ShadowStep.compareUpdates(gpuNew: ex, cpuNew: ex, old: W)
    cleanChecks += 1; if full.bad { falseAlarms += 1; print("false alarm (full), trial \(trial): \(full)") }
    for (name, make) in faults {
        let wrong = make(W, ex)
        let v = ShadowStep.checkLinearMSEUpdate(old: W, new: wrong, A: A, T: T, L: L, k: k, n: n, lr: lr, seed: seed, probes: 2)
        faultChecks += 1; if !v.bad { missed += 1; print("missed, trial \(trial), \(name): \(v)") }
        let f = ShadowStep.compareUpdates(gpuNew: wrong, cpuNew: ex, old: W)
        faultChecks += 1; if !f.bad { missed += 1; print("missed (full), trial \(trial), \(name): \(f)") }
    }
    // Freivalds check of a product, and the reference check.
    let B = randn(k * n)
    var C = [Float](repeating: 0, count: L * n)
    for i in 0..<L { for j in 0..<n { var s: Float = 0; for c in 0..<k { s += A[i * k + c] * B[c * n + j] }; C[i * n + j] = s } }
    let pc = ShadowStep.checkProduct(C: C, A: A, B: B, m: L, k: k, n: n, seed: seed)
    cleanChecks += 1; if pc.bad { falseAlarms += 1; print("false alarm (product), trial \(trial): \(pc)") }
    var Cs = C; for i in (L * n / 2)..<(L * n) { Cs[i] = 0 }                   // second half never written
    let pw = ShadowStep.checkProduct(C: Cs, A: A, B: B, m: L, k: k, n: n, seed: seed)
    faultChecks += 1; if !pw.bad { missed += 1; print("missed (product), trial \(trial): \(pw)") }
    let rc = ShadowStep.checkAgainstReference(gpu: C, reference: C, rows: L, cols: n, seed: seed)
    cleanChecks += 1; if rc.bad { falseAlarms += 1 }
    let rw = ShadowStep.checkAgainstReference(gpu: Cs, reference: C, rows: L, cols: n, seed: seed)
    faultChecks += 1; if !rw.bad { missed += 1 }
}
print("clean checks: \(cleanChecks), false alarms: \(falseAlarms)")
print("wrong results: \(faultChecks), missed: \(missed)")
exit(falseAlarms == 0 && missed == 0 ? 0 : 1)
