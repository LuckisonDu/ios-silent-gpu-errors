// FullTrainingCheck.swift — ShadowStep for a FULLY trained attention stack (every layer's Wq/Wk/Wv plus the output layer Wo).
//
// Why a second checker: MPSGraph cannot differentiate its fused scaledDotProductAttention (asking for a gradient through it
// stops with "Couldn't get gradient Tensor for tensor of op"), so full-model training has to spell attention out as
// A = softmax(s·Q·Kᵀ)·V. That exposes every intermediate, and each stage of the GPU step can be checked on the CPU against the
// GPU's own inputs to that stage. All checks are O(L·d) per probe, plus S sampled attention rows at O(S·L·d):
//   forward : Q/K/V = H·W (random projection), S random rows of A recomputed, residual H' = H + A (projection);
//   head    : dY = 2/(L·d)·(H_n·Wo − T) computed exactly; dH_n = dY·Woᵀ and the Wo update (projections);
//   backward: S random rows of dQ recomputed exactly, and four identities of softmax attention that need no attention matrix
//             (u, w random sign vectors):
//               Σ_j dK_j·u = 0                              Σ_j (dK_j·u)(k_j·w) = Σ_i (q_i·u)(dQ_i·w)
//               Σ_j dV_j·u = Σ_i dA_i·u                      Σ_j (dV_j·u)(v_j·w) = Σ_i (dA_i·u)(A_i·w)
//             weight updates W_new − W = −lr·Hᵀ·dX and dH_prev = dH + dQ·Wqᵀ + dK·Wkᵀ + dV·Wvᵀ (projections).
// Model assumed: h ← h + Attention(h·Wq, h·Wk, h·Wv) per layer, Y = h_n·Wo, loss = mean((Y − T)²), plain SGD.
// Plain Swift (no Accelerate) so it builds on Linux too; the iPhone app version uses Accelerate and is otherwise identical.
// Phone results (Test 18): 7,882 steps on 6 iPhones; all 64 natural GPU failures flagged, 0 false alarms in 7,818 clean steps.
// Written with AI assistance (Claude); see AI_DISCLOSURE.md.

import Foundation

public enum FullTrainingCheck {

    /// Everything the GPU produced in one training step (row-major Float arrays, L positions × d features).
    public struct StepIO {
        public var L = 0, d = 0, layers = 0
        public var lr: Float = 0
        public var scale: Float = 0                       // attention scale s (usually 1/√d)
        public var H: [[Float]] = []                      // layers + 1 activations, H[0] = model input
        public var Q: [[Float]] = [], K: [[Float]] = [], V: [[Float]] = [], A: [[Float]] = []
        public var dH: [[Float]] = []                     // dLoss/dH[l] for l = 1...layers (stored at index l − 1)
        public var dQ: [[Float]] = [], dK: [[Float]] = [], dV: [[Float]] = []
        public var dH0: [Float] = []                      // dLoss/dH[0], optional (checked when non-empty)
        public var W: [[[Float]]] = [], Wnew: [[[Float]]] = []   // per layer [Wq, Wk, Wv] (d × d), before / after the step
        public var Wo: [Float] = [], WoNew: [Float] = []
        public var T: [Float] = []                        // regression target
        public init() {}
    }

    /// Largest relative mismatch of every check (name → value) and whether any is above `tolerance` (or not finite).
    public static func check(_ io: StepIO, seed: UInt64, rows S: Int = 64, tolerance: Double = 1e-2, probes: Int = 2) -> (bad: Bool, parts: [String: Double]) {
        let L = io.L, d = io.d
        var g = SplitMix(seed: seed)
        func sign(_ n: Int) -> [Float] { (0..<n).map { _ in g.next() & 1 == 0 ? -1 : 1 } }
        var parts: [String: Double] = [:]
        func put(_ k: String, _ v: Double) { parts[k] = max(parts[k] ?? 0, v.isFinite ? v : .infinity) }

        for _ in 0..<probes {
            for l in 0..<io.layers {
                let Hin = io.H[l], Hout = io.H[l + 1], G = io.dH[l]
                let r = sign(d), u = sign(d), w = sign(d)
                // forward
                for (k, X) in [io.Q[l], io.K[l], io.V[l]].enumerated() {
                    put("fwd.\(["Q", "K", "V"][k])", relL2(mv(X, L, d, r), mv(Hin, L, d, mv(io.W[l][k], d, d, r))))
                }
                let hr = mv(Hin, L, d, r), ar = mv(io.A[l], L, d, r)
                put("fwd.residual", relL2(mv(Hout, L, d, r), zip(hr, ar).map { $0 + $1 }))
                // backward identities (dA = dH because of the residual connection)
                let dKu = mv(io.dK[l], L, d, u), kw = mv(io.K[l], L, d, w), qu = mv(io.Q[l], L, d, u), dQw = mv(io.dQ[l], L, d, w)
                put("bwd.dK~dQ", pairedSum(zip(dKu, kw).map { $0 * $1 }, zip(qu, dQw).map { $0 * $1 }))
                let dVu = mv(io.dV[l], L, d, u), vw = mv(io.V[l], L, d, w), dAu = mv(G, L, d, u), aw = mv(io.A[l], L, d, w)
                put("bwd.dV~dA", pairedSum(zip(dVu, vw).map { $0 * $1 }, zip(dAu, aw).map { $0 * $1 }))
                put("bwd.sum dK", pairedSum(dKu, [Double](repeating: 0, count: L)))
                put("bwd.sum dV", pairedSum(dVu, dAu))
                // weight updates W_new − W = −lr·Hinᵀ·dX
                for (k, dX) in [io.dQ[l], io.dK[l], io.dV[l]].enumerated() {
                    let got = zip(mv(io.Wnew[l][k], d, d, r), mv(io.W[l][k], d, d, r)).map { $0 - $1 }
                    let want = mtv(Hin, L, d, mv(dX, L, d, r)).map { -Double(io.lr) * $0 }
                    put("upd.W\(["q", "k", "v"][k])", updateMismatch(got, want, wNew: io.Wnew[l][k], d: d))
                }
                // gradient passed to the layer below
                let prev: [Float]? = l > 0 ? io.dH[l - 1] : (io.dH0.isEmpty ? nil : io.dH0)
                if let P = prev {
                    var want = mv(G, L, d, r)
                    for (k, dX) in [io.dQ[l], io.dK[l], io.dV[l]].enumerated() {
                        let t = mv(dX, L, d, mtv(io.W[l][k], d, d, r)); for i in 0..<L { want[i] += t[i] }
                    }
                    put("bwd.dH", relL2(mv(P, L, d, r), want))
                }
            }
            // output layer
            let Hn = io.H[io.layers], r = sign(d)
            var dY = [Float](repeating: 0, count: L * d)
            let c = 2 / Double(L * d)
            for i in 0..<L { for j in 0..<d {
                var s = 0.0; for k in 0..<d { s += Double(Hn[i * d + k]) * Double(io.Wo[k * d + j]) }
                dY[i * d + j] = Float(c * (s - Double(io.T[i * d + j])))
            } }
            let gotWo = zip(mv(io.WoNew, d, d, r), mv(io.Wo, d, d, r)).map { $0 - $1 }
            put("upd.Wo", updateMismatch(gotWo, mtv(Hn, L, d, mv(dY, L, d, r)).map { -Double(io.lr) * $0 }, wNew: io.WoNew, d: d))
            put("head.dH", relL2(mv(io.dH[io.layers - 1], L, d, r), mv(dY, L, d, mtv(io.Wo, d, d, r))))
        }
        // sampled rows of A and dQ, recomputed from the GPU's own Q, K, V, A, dA
        for l in 0..<io.layers {
            let Q = io.Q[l], K = io.K[l], V = io.V[l], A = io.A[l], G = io.dH[l]
            var worstA = 0.0, worstQ = 0.0
            for _ in 0..<S {
                let i = Int(g.next() % UInt64(L))
                var p = [Double](repeating: 0, count: L), mx = -Double.infinity
                for j in 0..<L { var s = 0.0; for k in 0..<d { s += Double(Q[i * d + k]) * Double(K[j * d + k]) }; p[j] = Double(io.scale) * s; mx = max(mx, p[j]) }
                var sum = 0.0; for j in 0..<L { p[j] = exp(p[j] - mx); sum += p[j] }; for j in 0..<L { p[j] /= sum }
                var ai = [Double](repeating: 0, count: d); for j in 0..<L { for k in 0..<d { ai[k] += p[j] * Double(V[j * d + k]) } }
                worstA = max(worstA, relL2(A[(i * d)..<(i * d + d)].map(Double.init), ai))
                var delta = 0.0; for k in 0..<d { delta += Double(G[i * d + k]) * Double(A[i * d + k]) }
                var dqi = [Double](repeating: 0, count: d)
                for j in 0..<L {
                    var dp = 0.0; for k in 0..<d { dp += Double(G[i * d + k]) * Double(V[j * d + k]) }
                    let ds = p[j] * (dp - delta)
                    for k in 0..<d { dqi[k] += ds * Double(K[j * d + k]) }
                }
                worstQ = max(worstQ, relL2(io.dQ[l][(i * d)..<(i * d + d)].map(Double.init), dqi.map { $0 * Double(io.scale) }))
            }
            put("fwd.A rows", worstA); put("bwd.dQ rows", worstQ)
        }
        return (parts.values.contains { !($0 <= tolerance) }, parts)
    }

    // MARK: helpers

    static func mv(_ M: [Float], _ rows: Int, _ cols: Int, _ x: [Float]) -> [Double] { mv(M, rows, cols, x.map(Double.init)) }
    static func mv(_ M: [Float], _ rows: Int, _ cols: Int, _ x: [Double]) -> [Double] {
        (0..<rows).map { i in var s = 0.0; for j in 0..<cols { s += Double(M[i * cols + j]) * x[j] }; return s }
    }
    static func mtv(_ M: [Float], _ rows: Int, _ cols: Int, _ x: [Float]) -> [Double] { mtv(M, rows, cols, x.map(Double.init)) }
    static func mtv(_ M: [Float], _ rows: Int, _ cols: Int, _ x: [Double]) -> [Double] {
        var y = [Double](repeating: 0, count: cols)
        for i in 0..<rows { let xi = x[i]; for j in 0..<cols { y[j] += Double(M[i * cols + j]) * xi } }
        return y
    }
    static func relL2(_ a: [Double], _ b: [Double]) -> Double {
        var n = 0.0, m = 0.0; for i in 0..<a.count { let e = a[i] - b[i]; n += e * e; m += b[i] * b[i] }
        return m > 0 ? (n / m).squareRoot() : (n > 0 ? .infinity : 0)
    }
    /// |Σa − Σb| relative to the L2 norm of the terms (a sum of many terms cancels; its size is set by the terms, not the sum).
    static func pairedSum(_ a: [Double], _ b: [Double]) -> Double {
        var sa = 0.0, sb = 0.0, n = 0.0
        for i in 0..<a.count { sa += a[i]; sb += b[i]; n += (a[i] * a[i] + b[i] * b[i]) / 2 }
        return abs(sa - sb) / max(n.squareRoot(), 1e-30)
    }
    /// Update check with a float32 rounding floor: the GPU stores W_new = fl(W − lr·G), so each element may be off by
    /// 2⁻²⁴·|W_new| and the projection by up to b = 2⁻²⁴·‖|W_new|·1‖. Denominator max(‖want‖, 100·b) keeps rounding from reading as
    /// a mismatch when lr·G is tiny next to W; a stale, zeroed or wrong update still reads ≥ 1e-2.
    static func updateMismatch(_ got: [Double], _ want: [Double], wNew: [Float], d: Int) -> Double {
        var n = 0.0, m = 0.0, bb = 0.0
        for i in 0..<got.count { let e = got[i] - want[i]; n += e * e; m += want[i] * want[i] }
        for i in 0..<d { var s = 0.0; for j in 0..<d { s += abs(Double(wNew[i * d + j])) }; let b = s * 0x1p-24; bb += b * b }
        let den = max(m.squareRoot(), 100 * bb.squareRoot())
        return den > 0 ? n.squareRoot() / den : (n > 0 ? .infinity : 0)
    }
    struct SplitMix {
        var s: UInt64
        init(seed: UInt64) { s = seed &+ 0x9E3779B97F4A7C15 }
        mutating func next() -> UInt64 {
            s &+= 0x9E3779B97F4A7C15; var z = s
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
    }
}
