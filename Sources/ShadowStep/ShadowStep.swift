// ShadowStep: catch a silently wrong GPU result in on-device training with a cheap check on the CPU.
//
// On iPhone, iOS can stop GPU work early (thermal pressure, "Impacting Interactivity", a whole-GPU reset). Some
// APIs (for example the synchronous MPSGraph `run`) report nothing, and the output buffer then holds whatever was
// there before. ShadowStep checks the result before the training step uses it:
//
//   * `checkAgainstReference`: compare a GPU matrix with a CPU reference on one random ±1 projection.
//   * `checkProduct`: check C = A·B without recomputing it (Freivalds' check): C·r against A·(B·r).
//   * `checkLinearMSEUpdate`: check a gradient-descent update of a linear layer trained with mean squared error,
//     new = old − lr·(2/(L·n))·Aᵀ(A·old − T), on one projection. This is the check used in the project's
//     attention experiments (Tests 7 to 13).
//   * `checkUpdate`: the same for any update whose projection G·r you can compute cheaply yourself.
//   * `compareUpdates`: the original full ShadowStep check, when the CPU has recomputed the whole update.
//
// A projection check costs O(rows·cols) instead of O(rows·cols·batch). One random ±1 vector misses an error in a
// single entry whose size is 5× the tolerance with probability at most about 1.2e-4 (see THEORY.md); errors that
// cancel each other are the worst case (miss probability at most 1/2 per vector). Use `probes > 1` for more.
// The probe vector is derived from `seed` (use the step number), so it is reproducible but not secret.
//
// Pure Swift, no Accelerate, so that the same code runs on iOS, macOS and Linux. Sums are taken in Double.
// Written with AI assistance (Claude); see AI_DISCLOSURE.md.

import Foundation

public enum ShadowStep {
    /// Result of one check.
    public struct Verdict: CustomStringConvertible {
        /// True if the GPU result should not be used.
        public let bad: Bool
        /// Largest relative L2 difference over the probes (∞ if a value was not finite).
        public let relError: Double
        public var description: String { String(format: "%@ (rel. error %.3g)", bad ? "BAD" : "ok", relError) }
    }

    /// Default tolerance on the relative L2 difference of the projected vectors (the project's setting).
    public static var defaultTolerance = 1e-2

    // MARK: Probe vectors

    /// A reproducible ±1 vector of length `count` (64-bit LCG, high bits).
    public static func probe(count: Int, seed: UInt64) -> [Double] {
        var x = seed &* 6364136223846793005 &+ 1442695040888963407
        return (0..<count).map { _ in
            x = x &* 6364136223846793005 &+ 1442695040888963407
            return (x >> 40) & 1 == 0 ? -1.0 : 1.0
        }
    }

    // MARK: Checks

    /// `gpu` and `reference` are rows×cols, row-major. Compares gpu·u with reference·u.
    public static func checkAgainstReference(gpu: [Float], reference: [Float], rows: Int, cols: Int, seed: UInt64,
                                             probes: Int = 1, tolerance: Double = defaultTolerance) -> Verdict {
        precondition(gpu.count == rows * cols && reference.count == rows * cols)
        var worst = 0.0
        for p in 0..<probes {
            let u = probe(count: cols, seed: seed &+ UInt64(p) &* 0x9E3779B97F4A7C15)
            worst = max(worst, relL2(matVec(gpu, rows, cols, u), matVec(reference, rows, cols, u)))
        }
        return Verdict(bad: !(worst <= tolerance), relError: worst)
    }

    /// Checks C (m×n) = A (m×k) · B (k×n), all row-major, without the O(m·k·n) product: C·r against A·(B·r).
    public static func checkProduct(C: [Float], A: [Float], B: [Float], m: Int, k: Int, n: Int, seed: UInt64,
                                    probes: Int = 1, tolerance: Double = defaultTolerance) -> Verdict {
        precondition(C.count == m * n && A.count == m * k && B.count == k * n)
        var worst = 0.0
        for p in 0..<probes {
            let r = probe(count: n, seed: seed &+ UInt64(p) &* 0x9E3779B97F4A7C15)
            let want = matVec(A, m, k, matVec(B, k, n, r))
            worst = max(worst, relL2(matVec(C, m, n, r), want))
        }
        return Verdict(bad: !(worst <= tolerance), relError: worst)
    }

    /// Checks `new` = `old` − lr·G (both rows×cols, row-major) given a function that returns G·r for a probe r.
    public static func checkUpdate(old: [Float], new: [Float], rows: Int, cols: Int, lr: Double, seed: UInt64,
                                   probes: Int = 1, tolerance: Double = defaultTolerance,
                                   gradientTimes: ([Double]) -> [Double]) -> Verdict {
        precondition(old.count == rows * cols && new.count == rows * cols)
        var worst = 0.0
        for p in 0..<probes {
            let r = probe(count: cols, seed: seed &+ UInt64(p) &* 0x9E3779B97F4A7C15)
            let got = zip(matVec(new, rows, cols, r), matVec(old, rows, cols, r)).map { $0 - $1 }
            let want = gradientTimes(r).map { -lr * $0 }
            worst = max(worst, relL2(got, want))
        }
        return Verdict(bad: !(worst <= tolerance), relError: worst)
    }

    /// Linear layer Y = A·W (A: L×k inputs, W: k×n), loss mean((Y − T)²) over L·n values, plain gradient descent:
    /// W_new = W_old − lr·(2/(L·n))·Aᵀ(A·W_old − T). Checks W_new on a projection, in O(L·(k+n) + k·n).
    /// `A` must be the inputs the CPU trusts (computed or checked on the CPU), not a GPU output that was not checked.
    public static func checkLinearMSEUpdate(old: [Float], new: [Float], A: [Float], T: [Float], L: Int, k: Int, n: Int,
                                            lr: Double, seed: UInt64, probes: Int = 1,
                                            tolerance: Double = defaultTolerance) -> Verdict {
        precondition(A.count == L * k && T.count == L * n)
        return checkUpdate(old: old, new: new, rows: k, cols: n, lr: lr, seed: seed, probes: probes, tolerance: tolerance) { r in
            let wr = matVec(old, k, n, r)                                  // W·r        (k)
            let e = zip(matVec(A, L, k, wr), matVec(T, L, n, r)).map { $0 - $1 }   // A·W·r − T·r (L)
            return matTVec(A, L, k, e).map { $0 * 2 / Double(L * n) }      // (2/(L·n))·Aᵀ·e  (k)
        }
    }

    /// The original ShadowStep check: the CPU has computed the whole update `cpuNew`; compare the direction and size
    /// of the two updates (1 − cosine ≤ cosTolerance and relative difference ≤ relTolerance; the project's settings).
    public static func compareUpdates(gpuNew: [Float], cpuNew: [Float], old: [Float],
                                      cosTolerance: Double = 1e-4, relTolerance: Double = 1e-3) -> Verdict {
        precondition(gpuNew.count == old.count && cpuNew.count == old.count)
        var dot = 0.0, ng = 0.0, nc = 0.0, diff = 0.0
        for i in 0..<old.count {
            let g = Double(gpuNew[i]) - Double(old[i]), c = Double(cpuNew[i]) - Double(old[i])
            dot += g * c; ng += g * g; nc += c * c; diff += (g - c) * (g - c)
        }
        let cos1m = 1 - dot / max((ng * nc).squareRoot(), 1e-300)
        let rel = (diff / max(nc, 1e-300)).squareRoot()
        let ok = cos1m.isFinite && rel.isFinite && cos1m <= cosTolerance && rel <= relTolerance
        return Verdict(bad: !ok, relError: rel.isFinite ? rel : .infinity)
    }

    // MARK: Helpers (row-major)

    static func matVec(_ M: [Float], _ rows: Int, _ cols: Int, _ v: [Double]) -> [Double] {
        (0..<rows).map { i in var s = 0.0; for j in 0..<cols { s += Double(M[i * cols + j]) * v[j] }; return s }
    }
    static func matTVec(_ M: [Float], _ rows: Int, _ cols: Int, _ v: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: cols)
        for i in 0..<rows { let vi = v[i]; for j in 0..<cols { out[j] += Double(M[i * cols + j]) * vi } }
        return out
    }
    /// ‖a − b‖ / ‖b‖ (∞ if anything is not finite).
    static func relL2(_ a: [Double], _ b: [Double]) -> Double {
        var num = 0.0, den = 0.0
        for i in 0..<a.count { let d = a[i] - b[i]; num += d * d; den += b[i] * b[i] }
        let r = (num / max(den, 1e-300)).squareRoot()
        return r.isFinite ? r : .infinity
    }
}
