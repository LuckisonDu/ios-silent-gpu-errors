// fulltraining-selftest: computes one exact training step of a small fully trained attention stack on the CPU (float32, like the
// GPU), checks that FullTrainingCheck passes it, then corrupts one stage at a time in the ways seen on iPhones (output never
// written = stale or zero, cut while writing = partly stale) or injected in the project's tests (reversed, halved, not finite) and
// checks that every corruption is flagged. Exits with status 1 if a clean step is flagged or a required corruption is missed.
// A single wrong entry is reported but not required: a projection check sees it only when it is large next to the whole tensor.
// No GPU needed; runs on macOS and Linux.
// Written with AI assistance (Claude); see AI_DISCLOSURE.md.

import Foundation
import ShadowStep

let L = 64, d = 16, layers = 2, lr: Float = 0.5, trials = 20
var rng = SystemRandomNumberGenerator()
func randn(_ n: Int, _ s: Float) -> [Float] { (0..<n).map { _ in Float.random(in: -1...1, using: &rng) * s } }

// row-major float32 helpers (C = A·B, A is m×k, B is k×n; transposes by flag)
func mm(_ A: [Float], _ B: [Float], _ m: Int, _ k: Int, _ n: Int, tA: Bool = false, tB: Bool = false) -> [Float] {
    var C = [Float](repeating: 0, count: m * n)
    for i in 0..<m { for j in 0..<n {
        var s: Float = 0
        for c in 0..<k { s += (tA ? A[c * m + i] : A[i * k + c]) * (tB ? B[j * k + c] : B[c * n + j]) }
        C[i * n + j] = s
    } }
    return C
}
func add(_ a: [Float], _ b: [Float]) -> [Float] { zip(a, b).map { $0 + $1 } }

/// One exact SGD step: h ← h + softmax(s·Q·Kᵀ)·V per layer, Y = h·Wo, loss = mean((Y − T)²).
func exactStep() -> FullTrainingCheck.StepIO {
    var io = FullTrainingCheck.StepIO()
    io.L = L; io.d = d; io.layers = layers; io.lr = lr; io.scale = 1 / Float(d).squareRoot()
    io.H = [randn(L * d, 1)]
    io.W = (0..<layers).map { _ in (0..<3).map { _ in randn(d * d, 0.4) } }
    io.Wo = randn(d * d, 0.3); io.T = randn(L * d, 1)
    var P: [[Float]] = []
    for l in 0..<layers {
        let h = io.H[l]
        let Q = mm(h, io.W[l][0], L, d, d), K = mm(h, io.W[l][1], L, d, d), V = mm(h, io.W[l][2], L, d, d)
        var S = mm(Q, K, L, d, L, tB: true)
        for i in 0..<L {
            var mx = -Float.infinity; for j in 0..<L { S[i * L + j] *= io.scale; mx = max(mx, S[i * L + j]) }
            var sum: Float = 0; for j in 0..<L { S[i * L + j] = exp(S[i * L + j] - mx); sum += S[i * L + j] }
            for j in 0..<L { S[i * L + j] /= sum }
        }
        let A = mm(S, V, L, L, d)
        io.Q.append(Q); io.K.append(K); io.V.append(V); io.A.append(A); P.append(S); io.H.append(add(h, A))
    }
    let Hn = io.H[layers], Y = mm(Hn, io.Wo, L, d, d)
    let dY = zip(Y, io.T).map { 2 / Float(L * d) * ($0 - $1) }
    io.WoNew = zip(io.Wo, mm(Hn, dY, d, L, d, tA: true)).map { $0 - lr * $1 }
    var G = mm(dY, io.Wo, L, d, d, tB: true)                        // dLoss/dH[layers]
    io.dH = [[Float]](repeating: [], count: layers); io.dQ = io.dH; io.dK = io.dH; io.dV = io.dH
    io.Wnew = io.W
    for l in stride(from: layers - 1, through: 0, by: -1) {
        io.dH[l] = G
        let h = io.H[l], Pl = P[l], A = io.A[l], dA = G
        let dV = mm(Pl, dA, L, L, d, tA: true)
        let dP = mm(dA, io.V[l], L, d, L, tB: true)
        var dS = [Float](repeating: 0, count: L * L)
        for i in 0..<L {
            var delta: Float = 0; for k in 0..<d { delta += dA[i * d + k] * A[i * d + k] }
            for j in 0..<L { dS[i * L + j] = Pl[i * L + j] * (dP[i * L + j] - delta) * io.scale }
        }
        let dQ = mm(dS, io.K[l], L, L, d), dK = mm(dS, io.Q[l], L, L, d, tA: true)
        io.dQ[l] = dQ; io.dK[l] = dK; io.dV[l] = dV
        for (k, dX) in [dQ, dK, dV].enumerated() { io.Wnew[l][k] = zip(io.W[l][k], mm(h, dX, d, L, d, tA: true)).map { $0 - lr * $1 } }
        G = add(add(add(G, mm(dQ, io.W[l][0], L, d, d, tB: true)), mm(dK, io.W[l][1], L, d, d, tB: true)), mm(dV, io.W[l][2], L, d, d, tB: true))
    }
    io.dH0 = G
    return io
}

typealias Fault = (name: String, required: Bool, apply: (inout FullTrainingCheck.StepIO) -> Void)
let faults: [Fault] = [
    ("attention output never written (zeros), layer 0", true, { $0.A[0] = [Float](repeating: 0, count: L * d) }),
    ("K stale (previous step's values)", true, { io in io.K[1] = io.K[1].map { $0 * 0.7 + 0.05 } }),
    ("Q cut while writing (first 30% written)", true, { io in let n = io.Q[0].count; io.Q[0] = (0..<n).map { $0 < n * 3 / 10 ? io.Q[0][$0] : 0 } }),
    ("residual output never written", true, { io in io.H[2] = io.H[1] }),
    ("dQ never written (zeros)", true, { io in io.dQ[1] = [Float](repeating: 0, count: L * d) }),
    ("dK halved", true, { io in io.dK[0] = io.dK[0].map { $0 / 2 } }),
    ("dV reversed", true, { io in io.dV[1] = io.dV[1].map { -$0 } }),
    ("Wq update never written (stale weights)", true, { io in io.Wnew[0][0] = io.W[0][0] }),
    ("Wv update doubled", true, { io in io.Wnew[1][2] = zip(io.W[1][2], io.Wnew[1][2]).map { $0 + 2 * ($1 - $0) } }),
    ("Wo update reversed", true, { io in io.WoNew = zip(io.Wo, io.WoNew).map { $0 - ($1 - $0) } }),
    ("gradient to lower layer never written", true, { io in io.dH[0] = [Float](repeating: 0, count: L * d) }),
    ("not finite (one NaN in A)", true, { io in io.A[1][5] = .nan }),
    ("one dV entry wrong by 50x its typical size", false, { io in
        let rms = (io.dV[0].reduce(0) { $0 + Double($1) * Double($1) } / Double(io.dV[0].count)).squareRoot()
        io.dV[0][77] += Float(50 * rms) }),
]

var falseAlarms = 0, missed = 0, worstClean = 0.0
var caught = [Int](repeating: 0, count: faults.count)
for t in 0..<trials {
    let io = exactStep()
    let clean = FullTrainingCheck.check(io, seed: UInt64(1000 + t))
    worstClean = max(worstClean, clean.parts.values.max() ?? 0)
    if clean.bad { falseAlarms += 1; print("FALSE ALARM trial \(t): \(clean.parts.filter { $0.value > 1e-2 })") }
    for (k, f) in faults.enumerated() {
        var bad = io; f.apply(&bad)
        if FullTrainingCheck.check(bad, seed: UInt64(5000 + 31 * t + k)).bad { caught[k] += 1 }
    }
}
print("FullTrainingCheck self-test: L=\(L), d=\(d), \(layers) layers, \(trials) random steps")
print(String(format: "clean steps: %d false alarms (worst check value %.2e, tolerance 1e-2)", falseAlarms, worstClean))
for (k, f) in faults.enumerated() {
    print("  " + f.name.padding(toLength: 50, withPad: " ", startingAt: 0) + String(format: " caught %2d/%d", caught[k], trials) + (f.required ? "" : "  (reported only)"))
    if f.required && caught[k] < trials { missed += trials - caught[k] }
}
print(falseAlarms == 0 && missed == 0 ? "PASS" : "FAIL (\(falseAlarms) false alarms, \(missed) missed)")
exit(falseAlarms == 0 && missed == 0 ? 0 : 1)
