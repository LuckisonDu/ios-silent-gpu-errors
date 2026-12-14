// ReproCore.swift — minimal reproducer: after iOS stops GPU work twice on an MTLCommandQueue,
// MPSGraph.run(with:feeds:targetTensors:targetOperations:) on that queue returns wrong values and no error.
//
// One trial = one fresh app launch:
//   1. Make one MTLCommandQueue. Build a tiny MPSGraph: Y = ReLU(X · W), X 128×256, W 256×64 (float32).
//   2. Phase 0: call the graph three ways on that queue and compare with a CPU result:
//        encoded  — graph.encode(to: MPSCommandBuffer(from: queue), ...), commit, wait, read status / error
//        sync     — graph.run(with: queue, feeds:, targetTensors:, targetOperations:)  (no error output in this API)
//        async    — graph.runAsync(with: queue, ...) with a completionHandler (has an error argument)
//   3. Submit one long compute kernel (one threadgroup of 64 threads, sized to ~6 s) on the SAME queue, again if it was not
//      stopped (at most 3 tries). On iPhone, iOS stops it (command buffer error). Phase 1: the three calls again.
//   4. Do step 3 a second time. Phase 2: the three calls again.
//   Each call gets fresh random X, so a stale output buffer cannot look correct.
// macOS has no such short GPU time limit: there the long kernel finishes and every call is correct.
// Written by AI (Claude) for an ISEF student project (G34); the student runs it and files the report.
import Foundation
import Metal
import MetalPerformanceShadersGraph

final class ReproBox<T>: @unchecked Sendable { var v: T? = nil }

enum Repro {
    static let rows = 128, inDim = 256, outDim = 64
    static let tolerance: Float = 1e-2             // max |GPU − CPU| allowed for "correct"

    // MARK: random numbers (fixed seed per call, so every trial is the same)
    struct LCG {
        var s: UInt64
        init(_ seed: UInt64) { s = 0x9E3779B97F4A7C15 &* (seed + 1) }
        mutating func next() -> Float { s = s &* 6364136223846793005 &+ 1442695040888963407; return Float(s >> 40) / Float(1 << 24) * 2 - 1 }
        mutating func array(_ n: Int) -> [Float] { (0..<n).map { _ in next() } }
    }

    static func cpuReference(_ x: [Float], _ w: [Float]) -> [Float] {
        var y = [Float](repeating: 0, count: rows * outDim)
        for r in 0..<rows {
            for c in 0..<outDim {
                var s: Float = 0
                for k in 0..<inDim { s += x[r * inDim + k] * w[k * outDim + c] }
                y[r * outDim + c] = max(s, 0)
            }
        }
        return y
    }

    // MARK: the long kernel (~2 s in one command buffer)
    final class LongKernel {
        let queue: MTLCommandQueue, pso: MTLComputePipelineState, out: MTLBuffer
        init?(queue q: MTLCommandQueue) {
            let src = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void spin(device float *out [[buffer(0)]], constant uint &n [[buffer(1)]], uint t [[thread_position_in_grid]]) {
                float a = float(t) * 1e-3f + 0.5f, b = 1.0f;
                for (uint i = 0; i < n; i++) { b = fma(a, b, 0.999f); a = fma(b, 1e-7f, a); }
                out[t] = a + b;
            }
            """
            guard let lib = try? q.device.makeLibrary(source: src, options: nil), let fn = lib.makeFunction(name: "spin"),
                  let p = try? q.device.makeComputePipelineState(function: fn), let o = q.device.makeBuffer(length: 64 * 4) else { return nil }
            queue = q; pso = p; out = o
        }
        /// error code 0 = finished normally
        func run(_ n: UInt32) -> (code: Int, message: String, seconds: Double) {
            guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return (-1, "no command buffer", 0) }
            var nv = n
            enc.setComputePipelineState(pso); enc.setBuffer(out, offset: 0, index: 0); enc.setBytes(&nv, length: 4, index: 1)
            enc.dispatchThreads(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding()
            let t0 = Date(); cb.commit(); cb.waitUntilCompleted()
            let e = cb.error as NSError?
            return (e?.code ?? 0, e.map { "\($0.domain) \($0.code): \($0.localizedDescription)" } ?? "finished", -t0.timeIntervalSinceNow)
        }
        /// Pick n so one run lasts about `target` seconds. Measures with short runs only (each < 0.1 s, below the iPhone limit).
        func calibrate(target: Double) -> (n: UInt32, perIter: Double) {
            _ = run(1 << 12)                                   // warm-up (pipeline, GPU clock)
            var n: UInt32 = 1 << 14
            var t = run(n).seconds
            while t < 0.02 && n < (1 << 28) { n <<= 2; t = run(n).seconds }
            let per = t / Double(n)
            return (UInt32(min(Double(UInt32.max - 1), (target / per).rounded(.up))), per)
        }
    }

    // MARK: the tiny graph
    final class TinyGraph {
        let g = MPSGraph(), gdev: MPSGraphDevice
        let x: MPSGraphTensor, w: MPSGraphTensor, y: MPSGraphTensor
        init(device: MTLDevice) {
            gdev = MPSGraphDevice(mtlDevice: device)
            x = g.placeholder(shape: [NSNumber(value: rows), NSNumber(value: inDim)], dataType: .float32, name: "x")
            w = g.placeholder(shape: [NSNumber(value: inDim), NSNumber(value: outDim)], dataType: .float32, name: "w")
            y = g.reLU(with: g.matrixMultiplication(primary: x, secondary: w, name: nil), name: nil)
        }
        func feeds(_ xv: [Float], _ wv: [Float]) -> [MPSGraphTensor: MPSGraphTensorData] {
            func td(_ a: [Float], _ s: [Int]) -> MPSGraphTensorData {
                MPSGraphTensorData(device: gdev, data: a.withUnsafeBufferPointer { Data(buffer: $0) }, shape: s.map { NSNumber(value: $0) }, dataType: .float32)
            }
            return [x: td(xv, [rows, inDim]), w: td(wv, [inDim, outDim])]
        }
        func read(_ d: MPSGraphTensorData?) -> [Float]? {
            guard let d else { return nil }
            var o = [Float](repeating: .nan, count: rows * outDim); d.mpsndarray().readBytes(&o, strideBytes: nil); return o
        }
        func runEncoded(_ q: MTLCommandQueue, _ xv: [Float], _ wv: [Float]) -> (out: [Float]?, reported: Bool, how: String) {
            let cb = MPSCommandBuffer(from: q)
            let r = g.encode(to: cb, feeds: feeds(xv, wv), targetTensors: [y], targetOperations: nil, executionDescriptor: nil)
            cb.commit(); cb.waitUntilCompleted()
            let root = cb.rootCommandBuffer, err = (cb.error ?? root.error) as NSError?
            let failed = cb.status == .error || root.status == .error || err != nil
            return (read(r[y]), failed, failed ? "command buffer error \(err.map { "\($0.domain) \($0.code): \($0.localizedDescription)" } ?? "status = error")" : "status completed, error = nil")
        }
        func runSync(_ q: MTLCommandQueue, _ xv: [Float], _ wv: [Float]) -> (out: [Float]?, reported: Bool, how: String) {
            let r = g.run(with: q, feeds: feeds(xv, wv), targetTensors: [y], targetOperations: nil)
            return (read(r[y]), false, "returned normally (this API has no error output)")
        }
        func runAsync(_ q: MTLCommandQueue, _ xv: [Float], _ wv: [Float]) -> (out: [Float]?, reported: Bool, how: String) {
            final class Box: @unchecked Sendable { var o: [Float]? = nil; var e: String? = nil }
            let box = Box(), sem = DispatchSemaphore(value: 0), desc = MPSGraphExecutionDescriptor()
            let yT = y
            desc.completionHandler = { [weak self] res, err in
                box.o = self?.read(res[yT]); box.e = err.map { let n = $0 as NSError; return "\(n.domain) \(n.code): \(n.localizedDescription)" }; sem.signal()
            }
            g.runAsync(with: q, feeds: feeds(xv, wv), targetTensors: [y], targetOperations: nil, executionDescriptor: desc)
            if sem.wait(timeout: .now() + 30) == .timedOut { return (nil, false, "completion handler not called within 30 s") }
            return (box.o, box.e != nil, box.e.map { "completion error: \($0)" } ?? "completion error = nil")
        }
    }

    /// Run `body` on another thread; give up after `seconds` (so a stuck call cannot hang the whole trial).
    static func timed<T>(_ seconds: Double, _ body: @escaping () -> T) -> T? {
        let box = ReproBox<T>(), sem = DispatchSemaphore(value: 0)
        Thread { box.v = body(); sem.signal() }.start()
        return sem.wait(timeout: .now() + seconds) == .timedOut ? nil : box.v
    }

    static func deviceModel() -> String {
        var info = utsname(); uname(&info)
        return withUnsafePointer(to: &info.machine) { $0.withMemoryRebound(to: CChar.self, capacity: 64) { String(cString: $0) } }
    }

    // MARK: one trial → JSON-ready dictionary
    static func run(trial: Int, targetSeconds: Double = 6.0, progress: (String) -> Void = { _ in }) -> [String: Any] {
        var res: [String: Any] = ["trial": trial, "device": deviceModel(), "os": ProcessInfo.processInfo.operatingSystemVersionString,
                                  "started": ISO8601DateFormatter().string(from: Date()), "tolerance": Double(tolerance)]
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue(), let long = LongKernel(queue: q) else {
            res["state"] = "error"; res["note"] = "no Metal device"; return res
        }
        res["gpu"] = dev.name
        let graph = TinyGraph(device: dev)
        var rng = LCG(UInt64(1000 + trial))
        let wv = rng.array(inDim * outDim)
        let cal = long.calibrate(target: targetSeconds)
        res["longKernelIterations"] = Int(cal.n); res["longKernelTargetSeconds"] = targetSeconds
        var stops: [[String: Any]] = [], calls: [[String: Any]] = []
        for phase in 0...2 {
            if phase > 0 {
                // Submit the long kernel until iOS stops it (at most 3 tries): the calibration can underestimate GPU speed,
                // and a kernel that ends before the limit is not stopped (seen once on iPhone 12: 0.60 s, code 0).
                for k in 1...3 {
                    progress("phase \(phase): submitting the long kernel (try \(k))")
                    let o = timed(60) { long.run(cal.n) }
                    stops.append(["phase": phase, "try": k, "code": o?.code ?? -9, "message": o?.message ?? "no result in 60 s", "seconds": o?.seconds ?? -1])
                    if (o?.code ?? 0) != 0 { break }
                }
            }
            for api in ["encoded", "sync", "async"] {
                let xv = rng.array(rows * inDim), ref = cpuReference(xv, wv)
                let t0 = Date()
                let r: (out: [Float]?, reported: Bool, how: String)? = timed(40) {
                    switch api {
                    case "encoded": return graph.runEncoded(q, xv, wv)
                    case "sync": return graph.runSync(q, xv, wv)
                    default: return graph.runAsync(q, xv, wv)
                    }
                }
                var md = Double.infinity, fin = false, zeros = 0
                if let o = r?.out {
                    fin = o.allSatisfy { $0.isFinite }
                    md = fin ? Double(zip(o, ref).map { abs($0 - $1) }.max() ?? 0) : .infinity
                    zeros = o.filter { $0 == 0 }.count
                }
                let correct = r?.out != nil && fin && md <= Double(tolerance)
                let reported = r?.reported ?? false
                calls.append(["phase": phase, "api": api, "errorReported": reported, "how": r?.how ?? "timeout 40 s",
                              "outputCorrect": correct, "silentWrong": !reported && !correct,
                              "maxAbsDiff": md.isFinite ? md : -1, "finite": fin, "zeroOutputs": zeros, "refZeroOutputs": ref.filter { $0 == 0 }.count,
                              "outputs": rows * outDim, "first4": (r?.out.map { Array($0.prefix(4)) } ?? []).map { Double($0) },
                              "ref4": ref.prefix(4).map { Double($0) }, "seconds": -t0.timeIntervalSinceNow])
                progress("phase \(phase) \(api): error reported \(reported), output correct \(correct)")
            }
        }
        res["longKernelRuns"] = stops; res["calls"] = calls; res["state"] = "done"
        res["silentWrongCalls"] = calls.filter { ($0["silentWrong"] as? Bool) == true }.map { "phase \($0["phase"]!) \($0["api"]!)" }
        return res
    }

    static func json(_ d: [String: Any]) -> Data {
        (try? JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted, .sortedKeys])) ?? Data("{\"state\":\"error\"}".utf8)
    }
}
