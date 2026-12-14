// klaxon-graph-bench: does Klaxon see the command buffers of a NON-Core-ML closed framework (MPSGraph)?
// Per-call latency with and without Klaxon on a chained fp32 matmul graph, plus an output digest so the
// two arms can be checked for bit-identical results. One process = one arm (same as klaxon-bench).
// Note: written with AI assistance (Claude).
// ======== edit here (or override with the environment variables of the same name) ========
var KG_HOOK = false               // true = install Klaxon and wrap every timed call in Klaxon.checked
var KG_SIZE = 2048                // matrix is SIZE x SIZE fp32
var KG_CHAIN = 8                  // matmul+tanh pairs chained in one graph run (one "call")
var KG_WARMUP = 5                 // untimed calls first
var KG_N = 30                     // timed calls
var KG_OUT = "graph_calls.jsonl"  // one JSON line per timed call (overwritten: one file per process)
var KG_TAG = ""                   // free-form tag copied into every line (process index)
// ==========================================================================================
import Foundation
import Metal
import MetalPerformanceShadersGraph
import CryptoKit
import Klaxon

let env = ProcessInfo.processInfo.environment
if let v = env["KG_HOOK"] { KG_HOOK = v == "1" }
if let v = env["KG_SIZE"], let x = Int(v) { KG_SIZE = x }
if let v = env["KG_CHAIN"], let x = Int(v) { KG_CHAIN = x }
if let v = env["KG_WARMUP"], let x = Int(v) { KG_WARMUP = x }
if let v = env["KG_N"], let x = Int(v) { KG_N = x }
if let v = env["KG_OUT"] { KG_OUT = v }
if let v = env["KG_TAG"] { KG_TAG = v }

var hooked: [String] = []
if KG_HOOK { hooked = Klaxon.install() }      // before the framework is touched, as an app would do

// Deterministic inputs (same bytes in both arms): a simple LCG fill in [-0.5, 0.5].
func fill(_ n: Int, seed: UInt64) -> [Float] {
    var s = seed; var out = [Float](repeating: 0, count: n)
    for i in 0..<n { s = s &* 6364136223846793005 &+ 1442695040888963407
        out[i] = Float((s >> 33) & 0xFFFFFF) / Float(0xFFFFFF) - 0.5 }
    return out
}
let n = KG_SIZE
let aHost = fill(n * n, seed: 7)
let bHost = fill(n * n, seed: 11)

let graph = MPSGraph()
let shape: [NSNumber] = [NSNumber(value: n), NSNumber(value: n)]
let aPh = graph.placeholder(shape: shape, dataType: .float32, name: "A")
let bConst = bHost.withUnsafeBufferPointer { p in
    graph.constant(Data(buffer: p), shape: shape, dataType: .float32)
}
var x = aPh
for _ in 0..<KG_CHAIN {
    x = graph.matrixMultiplication(primary: x, secondary: bConst, name: nil)
    x = graph.tanh(with: x, name: nil)   // keep values bounded so the chain stays finite
}

let dev = MTLCreateSystemDefaultDevice()!
let gDev = MPSGraphDevice(mtlDevice: dev)
let aData = aHost.withUnsafeBufferPointer { p in
    MPSGraphTensorData(device: gDev, data: Data(buffer: p), shape: shape, dataType: .float32)
}

var outBuf = [Float](repeating: 0, count: n * n)
func runOnce() -> MPSGraphTensorData {
    let r = graph.run(feeds: [aPh: aData], targetTensors: [x], targetOperations: nil)
    return r[x]!
}
func digest(_ t: MPSGraphTensorData) -> String {
    t.mpsndarray().readBytes(&outBuf, strideBytes: nil)
    var h = SHA256()
    outBuf.withUnsafeBufferPointer { h.update(bufferPointer: UnsafeRawBufferPointer($0)) }
    return h.finalize().map { String(format: "%02x", $0) }.joined().prefix(16).description
}

for _ in 0..<KG_WARMUP {
    if KG_HOOK { _ = try! Klaxon.checked { runOnce() } } else { _ = runOnce() }
}
FileManager.default.createFile(atPath: KG_OUT, contents: nil)
let fh = FileHandle(forWritingAtPath: KG_OUT)!
var nFail = 0
for i in 0..<KG_N {
    var line: [String: Any] = ["tag": KG_TAG, "hook": KG_HOOK, "i": i,
                               "size": KG_SIZE, "chain": KG_CHAIN]
    let t0 = DispatchTime.now().uptimeNanoseconds
    var out: MPSGraphTensorData?
    if KG_HOOK {
        do {
            let r = try Klaxon.checkedWithReport { runOnce() }
            out = r.value
            line["buffers"] = r.report.buffers; line["other"] = r.report.committedByOtherThreads
            line["other_failed"] = r.report.failuresElsewhere; line["wait_ms"] = r.report.waitAfterReturn * 1000
        } catch let f as KlaxonFailure {
            nFail += 1; line["klaxon"] = f.description; line["buffers"] = f.buffers
        } catch { line["threw"] = "\(error)" }
    } else {
        out = runOnce()
    }
    let t1 = DispatchTime.now().uptimeNanoseconds
    line["ms"] = Double(t1 - t0) / 1e6
    if let out { line["digest"] = digest(out) }
    let data = try! JSONSerialization.data(withJSONObject: line, options: [.sortedKeys])
    fh.write(data); fh.write("\n".data(using: .utf8)!)
}
try? fh.close()
print("done tag=\(KG_TAG) hook=\(KG_HOOK) hooked=\(hooked.count) classes failures=\(nFail)")
