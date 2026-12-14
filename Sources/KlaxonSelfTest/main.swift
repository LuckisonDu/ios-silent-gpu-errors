// klaxon-selftest: does Klaxon assign buffers to the right call? Needs only a Mac with a Metal GPU; exits with 1 if a check fails.
// It submits its own buffers on two queues and from several threads, the way Core ML does on iOS 27, and provokes failures on either
// queue with a buffer that waits for an event that never comes (Metal ends it with a timeout error after five seconds).
// Note: written with AI assistance (Claude).
import Foundation
import Metal
import Klaxon

let device = MTLCreateSystemDefaultDevice()!
let model = device.makeCommandQueue()!, drawing = device.makeCommandQueue()!
let library = try! device.makeLibrary(source: """
#include <metal_stdlib>
using namespace metal;
kernel void spin(device uint *a [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint x = a[i]; for (uint k = 0; k < n; k++) x = x * 1664525u + 1013904223u; a[i] = x; }
""", options: nil)
let spin = try! device.makeComputePipelineState(function: library.makeFunction(name: "spin")!)
let data = device.makeBuffer(length: 4096 * 4)!
let never = device.makeSharedEvent()!

func commit(_ q: MTLCommandQueue, loops: UInt32 = 20_000, fail: Bool = false) {
    let cb = q.makeCommandBuffer()!
    if fail { cb.encodeWaitForEvent(never, value: 1) }
    let e = cb.makeComputeCommandEncoder()!
    var n = loops; e.setComputePipelineState(spin); e.setBuffer(data, offset: 0, index: 0); e.setBytes(&n, length: 4, index: 1)
    e.dispatchThreads(MTLSize(width: 4096, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)); e.endEncoding(); cb.commit()
}
/// Like a prediction on iOS 27: one buffer from the calling thread, the rest from a worker thread on the same queue.
func prediction(_ q: MTLCommandQueue, workers: Int = 5, loops: UInt32 = 2_000_000, failLast: Bool = false, meanwhile: (() -> Void)? = nil) {
    commit(q)
    let done = DispatchSemaphore(value: 0)
    Thread.detachNewThread { for k in 0..<workers { commit(q, loops: loops, fail: failLast && k == workers - 1) }; meanwhile?(); done.signal() }
    done.wait()
}
var bad = 0
func check(_ name: String, _ ok: Bool, _ detail: String) { print((ok ? "ok    " : "FAIL  ") + name + ": " + detail); if !ok { bad += 1 } }

print("hooked: \(Klaxon.install().joined(separator: ", "))")
var r = Klaxon.observed { prediction(model) }
check("buffers of other threads on the call's queue belong to it", r.failure == nil && r.report.buffers == 6 && r.report.committedByOtherThreads == 5 && r.report.attributedByQueue, "\(r.report)")
check("they are awaited", r.report.waitAfterReturn > 0.001, String(format: "waited %.1f ms after the body returned", r.report.waitAfterReturn * 1e3))
r = Klaxon.observed { prediction(model) { for _ in 0..<3 { commit(drawing) } } }
check("buffers on another queue do not", r.failure == nil && r.report.buffers == 6, "\(r.report)")
// `restWhenHot` (off by default): `.nominal` makes it apply on a cool Mac, too.
let plain = Klaxon.observed { prediction(model, workers: 1) }.report.restedBefore
Klaxon.restWhenHot = (from: .nominal, seconds: 1.0)
Thread.sleep(forTimeInterval: 0.3)
let partly = Klaxon.observed { prediction(model, workers: 1) }.report.restedBefore
Thread.sleep(forTimeInterval: 1.1)
let enough = Klaxon.observed { prediction(model, workers: 1) }.report.restedBefore
Klaxon.restWhenHot = (from: .critical, seconds: 1.0)
let cool = Klaxon.observed { prediction(model, workers: 1) }.report.restedBefore
Klaxon.restWhenHot = nil
check("restWhenHot waits only for the missing part of the pause, and only when hot", plain == 0 && partly > 0.4 && partly < 0.75 && enough == 0 && cool == 0, String(format: "off %.2f s, after a pause of 0.3 s %.2f s, after 1.1 s %.2f s, phone cooler than the limit %.2f s", plain, partly, enough, cool))
r = Klaxon.observed { prediction(model, failLast: true) }
check("a late failure of a worker's buffer is caught", (r.failure?.failed ?? 0) >= 1, r.failure?.description ?? "no failure reported")
r = Klaxon.observed { prediction(model) { commit(drawing, fail: true); Thread.sleep(forTimeInterval: 6) } }
check("a failure on another queue is not blamed on the call", r.failure == nil && r.report.failuresElsewhere >= 1, "\(r.report) \(r.failure?.description ?? "")")
// Two calls at the same time, on different queues; one of them fails.
var a: KlaxonFailure?, b: KlaxonFailure?
let g = DispatchGroup()
g.enter(); Thread.detachNewThread { a = Klaxon.observed { prediction(model) }.failure; g.leave() }
g.enter(); Thread.detachNewThread { b = Klaxon.observed { prediction(drawing, failLast: true) }.failure; g.leave() }
g.wait()
check("of two concurrent calls, only the one that failed is blamed", a == nil && b != nil, "A \(a?.description ?? "ok"); B \(b?.description ?? "ok")")
r = Klaxon.observed { let s = DispatchSemaphore(value: 0); Thread.detachNewThread { commit(model); s.signal() }; s.wait() }
check("nothing committed on the calling thread: falls back to the process-wide count", !r.report.attributedByQueue && r.report.buffers == 1, "\(r.report)")
// A failed attempt's output must be gone before the rerun: a large model may not fit next to the old one. The body returns an object that
// is also autoreleased, as an Objective-C API may do, and the caller's pool drains only much later. Whether the rerun itself succeeds does
// not matter here: after several GPU timeouts in one process macOS ignores the next submissions (code 4).
final class Output: NSObject {}
var attempt = 0, aliveAtRerun: Bool?
autoreleasepool {
    weak var old: Output?
    _ = try? Klaxon.protected(retries: 1, policy: .fixed(backoff: 0.5)) { () -> Output in
        attempt += 1
        if attempt == 2 { aliveAtRerun = old != nil }
        let o = Output(); _ = Unmanaged.passRetained(o).autorelease(); if attempt == 1 { old = o }
        prediction(model, failLast: attempt == 1)
        return o
    }
}
check("the failed attempt's output is released before the rerun", attempt == 2 && aliveAtRerun == false, "body ran \(attempt) times, old output \(aliveAtRerun == true ? "still alive" : "gone")")
print(bad == 0 ? "all checks passed" : "\(bad) checks failed"); exit(bad == 0 ? 0 : 1)
