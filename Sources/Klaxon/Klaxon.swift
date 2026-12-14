// Klaxon: make silently aborted GPU work loud.
//
// Core ML and MPSGraph submit Metal command buffers inside the app's process and may not report when the
// operating system ends one of them early; the prediction then returns "success" with a wrong output.
// Metal itself records the failure in the command buffer. Klaxon reads that record:
//   1. It replaces -commit on the concrete command-buffer class chain (discovered at run time from a real
//      buffer) and on MPSCommandBuffer, so that it sees every buffer the process submits.
//   2. It finds the buffers that belong to a call. The first one is committed on the thread that made the
//      call; Klaxon notes the command queue it goes to. Every buffer that any thread commits to that queue
//      while the call runs belongs to the call. (`commandQueue` is public API. That Core ML uses one queue
//      for all buffers of a prediction is what we observed on iOS 26 and 27; Apple does not document it.)
//   3. When the call returns, Klaxon waits until each of these buffers has completed and throws if any of
//      them failed. Failures on other queues, such as the app's own drawing or another model, are counted
//      in the report but not blamed on the call.
//
// If a call commits nothing on its own thread, its queue is unknown. Klaxon then falls back to comparing the
// number of failed buffers in the whole process before and after the call.
// Two calls that run at the same time on the same queue cannot be told apart; a failure is blamed on both.
// Only the discovered class chain is hooked: hooking every class that responds to -commit reaches root
// classes that are not NSObject and crashes the process.
// Note: written with AI assistance (Claude).

import Foundation
import Metal
import ObjectiveC

/// Thrown when the GPU work of a call failed or could not be confirmed.
public struct KlaxonFailure: Error, CustomStringConvertible {
    public enum Kind: String { case gpuError, unconfirmed }
    public let kind: Kind
    /// Buffers that belong to the call.
    public let buffers: Int
    /// Those that ended in the error state or carried an error.
    public let failed: Int
    /// Those that had not completed when the wait timed out.
    public let pending: Int
    /// Metal error code -> number of buffers (-1 = error state without an error object).
    public let codes: [Int: Int]
    /// Label of the first buffer that failed ("" if it had none).
    public let firstLabel: String
    /// Seconds from the start of the call to the first failed completion (-1 if none).
    public let firstFailureAfter: TimeInterval
    /// Error text of the first failed buffer ("" if it had none).
    public var firstMessage: String = ""

    public var description: String {
        let c = codes.keys.sorted().map { "\($0)x\(codes[$0]!)" }.joined(separator: ",")
        return "Klaxon \(kind.rawValue): \(failed)/\(buffers) buffers failed, \(pending) pending, codes [\(c)], "
            + String(format: "first after %.3f s", firstFailureAfter) + (firstLabel.isEmpty ? "" : " (\(firstLabel))")
    }
}

/// What a checked call saw.
public struct KlaxonReport {
    /// Buffers that belong to the call, and how many of them other threads committed.
    public let buffers: Int
    public let committedByOtherThreads: Int
    /// Buffers elsewhere in the process that failed while the call ran. They are not blamed on the call.
    public let failuresElsewhere: Int
    /// False if the call committed nothing on its own thread, so that Klaxon had to count in the whole process.
    public let attributedByQueue: Bool
    /// Time spent after the body returned, waiting for buffers to complete.
    public let waitAfterReturn: TimeInterval
    /// Time spent resting before the body ran (see `Klaxon.restWhenHot`).
    public let restedBefore: TimeInterval
    /// One entry per buffer of the call, in completion order:
    /// "<class> st=<status> code=<code or ok> t=<ms after call start> <error text>". At most 8.
    public var bufferDetails: [String] = []
}

public enum Klaxon {
    /// Upper bound on the wait for completion after the body returns.
    public static var defaultTimeout: TimeInterval = 30

    /// Optional, off by default: leave the GPU idle for a while between calls when the phone reports at least thermal state `from`.
    /// A call that starts less than `seconds` after the last checked call ended waits for the rest of that time.
    public static var restWhenHot: (from: ProcessInfo.ThermalState, seconds: TimeInterval)?

    /// Installs the interposer (idempotent). Returns the hooked class names.
    @discardableResult
    public static func install() -> [String] { Hook.shared.install() }

    public static var hookedClasses: [String] { Hook.shared.installed ?? [] }

    /// Runs `body` (for example a Core ML prediction) and throws `KlaxonFailure` if any of its command buffers failed.
    public static func checked<T>(timeout: TimeInterval = defaultTimeout, _ body: () throws -> T) throws -> T {
        try checkedWithReport(timeout: timeout, body).value
    }

    public static func checkedWithReport<T>(timeout: TimeInterval = defaultTimeout,
                                            _ body: () throws -> T) throws -> (value: T, report: KlaxonReport) {
        let r = try observed(timeout: timeout, body)
        if let f = r.failure { throw f }
        return (r.value, r.report)
    }

    /// Like `checked`, but returns the value even if GPU work failed, together with the failure.
    public static func observed<T>(timeout: TimeInterval = defaultTimeout,
                                   _ body: () throws -> T) rethrows -> (value: T, failure: KlaxonFailure?, report: KlaxonReport) {
        let hook = Hook.shared
        if hook.installed == nil { hook.install() }
        let rested = hook.rest()
        let call = Call()
        let thread = Thread.current.threadDictionary
        let outer = thread[Hook.threadKey]
        thread[Hook.threadKey] = call
        let before = hook.processCounts()
        defer { thread[Hook.threadKey] = outer; hook.unfollow(call); hook.ended() }        // also on a throw from `body`
        let value = try autoreleasepool { try body() }                       // frees what a failed attempt left autoreleased before a rerun
        thread[Hook.threadKey] = outer
        hook.unfollow(call)                                                  // nothing committed from here on belongs to the call
        let returned = Date()
        _ = call.group.wait(timeout: .now() + timeout)
        let waited = Date().timeIntervalSince(returned)
        let after = hook.processCounts(), s = call.snapshot(), byQueue = s.onCallingThread > 0
        let buffers = byQueue ? s.committed : after.committed - before.committed
        let failed = byQueue ? s.failed : after.failed - before.failed
        let pending = byQueue ? s.committed - s.completed : 0
        var failure: KlaxonFailure?
        if failed > 0 || pending > 0 {
            failure = KlaxonFailure(kind: failed > 0 ? .gpuError : .unconfirmed, buffers: buffers, failed: failed, pending: pending,
                                    codes: s.codes, firstLabel: s.firstLabel,
                                    firstFailureAfter: s.firstFailure.map { $0.timeIntervalSince(call.start) } ?? -1, firstMessage: s.firstMessage)
        }
        var report = KlaxonReport(buffers: buffers, committedByOtherThreads: buffers - s.onCallingThread,
                                  failuresElsewhere: max(0, after.failed - before.failed - failed),
                                  attributedByQueue: byQueue, waitAfterReturn: waited, restedBefore: rested)
        report.bufferDetails = s.details
        return (value, failure, report)
    }
}

// MARK: - Rerun after a failure

public enum KlaxonRetryPolicy {
    /// Wait a fixed time before each rerun.
    case fixed(backoff: TimeInterval)
    /// Wait until the phone has cooled to `target`, at least 20 s (a rerun right after a kill can make the
    /// system ignore the app's GPU work from then on) and at most `maxWait`.
    case thermalAware(maxWait: TimeInterval, poll: TimeInterval, target: ProcessInfo.ThermalState)
    public static let thermalDefault = KlaxonRetryPolicy.thermalAware(maxWait: 120, poll: 5, target: .fair)

    func wait() -> TimeInterval {
        let t0 = Date()
        switch self {
        case .fixed(let backoff): Thread.sleep(forTimeInterval: backoff)
        case .thermalAware(let maxWait, let poll, let target):
            Thread.sleep(forTimeInterval: 1)
            while ProcessInfo.processInfo.thermalState.rawValue > target.rawValue || Date().timeIntervalSince(t0) < 20,
                  Date().timeIntervalSince(t0) < maxWait { Thread.sleep(forTimeInterval: poll) }
        }
        return Date().timeIntervalSince(t0)
    }
}

extension Klaxon {
    /// What `protected` did: how often the body ran, the failure of each earlier attempt, and the time waited in between.
    public struct Recovery {
        public let attempts: Int
        public let failures: [KlaxonFailure]
        public let waitedSeconds: TimeInterval
        public var recovered: Bool { attempts > 1 }
    }

    /// Runs `body` under `checked`; after a GPU failure waits as `policy` says and reruns it, up to `retries` times.
    /// The model stays in memory. Throws the last `KlaxonFailure` if every attempt failed. A rerun may not return
    /// on some systems, so call this off the main thread and with a time limit of your own.
    public static func protected<T>(retries: Int = 2, policy: KlaxonRetryPolicy = .thermalDefault,
                                    timeout: TimeInterval = defaultTimeout,
                                    _ body: () throws -> T) throws -> (value: T, recovery: Recovery) {
        var failures: [KlaxonFailure] = [], waited: TimeInterval = 0
        while true {
            do {
                let v = try checked(timeout: timeout, body)
                return (v, Recovery(attempts: failures.count + 1, failures: failures, waitedSeconds: waited))
            } catch let f as KlaxonFailure {
                failures.append(f)
                if failures.count > retries { throw f }
                waited += policy.wait()
            }
        }
    }
}

// MARK: - Internals

/// One running call.
final class Call {
    let start = Date()
    let group = DispatchGroup()
    var queues: [ObjectIdentifier] = []          // guarded by Hook's lock
    private let lock = NSLock()
    private var s = Snapshot()

    struct Snapshot {
        var onCallingThread = 0, committed = 0, completed = 0, failed = 0
        var codes: [Int: Int] = [:]
        var firstFailure: Date?
        var firstLabel = ""
        var firstMessage = ""
        var details: [String] = []
    }

    func snapshot() -> Snapshot { lock.lock(); defer { lock.unlock() }; return s }

    /// Counts the buffer in and arranges for its completion to be recorded.
    func add(_ cb: MTLCommandBuffer, onCallingThread: Bool) {
        lock.lock(); s.committed += 1; if onCallingThread { s.onCallingThread += 1 }; lock.unlock()
        group.enter()
        cb.addCompletedHandler { [self] b in
            lock.lock()
            s.completed += 1
            if s.details.count < 8 {
                let code = Hook.failureCode(b), ms = Date().timeIntervalSince(start) * 1000
                let msg = (b.error as NSError?)?.localizedDescription ?? ""
                s.details.append("\(NSStringFromClass(type(of: b))) st=\(b.status.rawValue) code=\(code.map(String.init) ?? "ok") t=\(Int(ms)) \(msg)")
            }
            if let code = Hook.failureCode(b) {
                s.failed += 1
                s.codes[code, default: 0] += 1
                if s.firstFailure == nil { s.firstFailure = Date(); s.firstLabel = b.label ?? ""; s.firstMessage = (b.error as NSError?)?.localizedDescription ?? "" }
            }
            lock.unlock()
            group.leave()
        }
    }
}

final class Hook {
    static let shared = Hook()
    static let threadKey = "klaxon.call"
    private static var marker: UInt8 = 0

    private let lock = NSLock()
    private(set) var installed: [String]?
    private var committed = 0, failed = 0                              // in the whole process
    private var followers: [ObjectIdentifier: [Call]] = [:]            // command queue -> running calls that use it
    private var lastEnd: Date?                                         // end of the last checked call, for `restWhenHot`

    /// nil = completed normally; otherwise the error code (-1 = error state without an error object).
    static func failureCode(_ b: MTLCommandBuffer) -> Int? {
        if let e = b.error as NSError? { return e.code }
        return b.status == .error ? -1 : nil
    }

    func processCounts() -> (committed: Int, failed: Int) { lock.lock(); defer { lock.unlock() }; return (committed, failed) }

    func ended() { lock.lock(); lastEnd = Date(); lock.unlock() }

    /// `restWhenHot`: waits until `seconds` have passed since the last checked call ended; returns the time waited.
    func rest() -> TimeInterval {
        guard let r = Klaxon.restWhenHot, ProcessInfo.processInfo.thermalState.rawValue >= r.from.rawValue else { return 0 }
        lock.lock(); let last = lastEnd; lock.unlock()
        let left = last.map { r.seconds - Date().timeIntervalSince($0) } ?? 0
        if left > 0 { Thread.sleep(forTimeInterval: left) }
        return max(0, left)
    }

    func unfollow(_ c: Call) {
        lock.lock(); defer { lock.unlock() }
        for q in c.queues { followers[q]?.removeAll { $0 === c }; if followers[q]?.isEmpty == true { followers[q] = nil } }
        c.queues = []
    }

    @discardableResult
    func install() -> [String] {
        lock.lock(); defer { lock.unlock() }
        if let c = installed { return c }
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue(), let probe = q.makeCommandBuffer() else {
            installed = []; return []
        }
        var chain: [AnyClass] = []
        var c: AnyClass? = object_getClass(probe)
        while let cc = c, NSStringFromClass(cc) != "NSObject" { chain.append(cc); c = class_getSuperclass(cc) }
        if let mps = NSClassFromString("MPSCommandBuffer") { chain.append(mps) }
        let sel = NSSelectorFromString("commit")
        typealias Commit = @convention(c) (AnyObject, Selector) -> Void
        var hooked: [String] = []
        for cls in chain {
            var n: UInt32 = 0
            guard let list = class_copyMethodList(cls, &n) else { continue }
            var own: Method?
            for j in 0..<Int(n) where method_getName(list[j]) == sel { own = list[j] }
            free(list)
            guard let m = own else { continue }       // only classes that define their own -commit
            let original = unsafeBitCast(method_getImplementation(m), to: Commit.self)
            let block: @convention(block) (AnyObject) -> Void = { obj in Hook.shared.willCommit(obj); original(obj, sel) }
            method_setImplementation(m, imp_implementationWithBlock(block))
            hooked.append(NSStringFromClass(cls))
        }
        installed = hooked
        return hooked
    }

    private func willCommit(_ obj: AnyObject) {
        guard let cb = obj as? MTLCommandBuffer else { return }
        // A subclass and its superclass may both be hooked: record each buffer once.
        if objc_getAssociatedObject(cb, &Hook.marker) != nil { return }
        objc_setAssociatedObject(cb, &Hook.marker, kCFBooleanTrue, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        let queue = ObjectIdentifier(cb.commandQueue), mine = Thread.current.threadDictionary[Hook.threadKey] as? Call
        lock.lock()
        committed += 1
        if let mine, !mine.queues.contains(queue) { mine.queues.append(queue); followers[queue, default: []].append(mine) }
        let owners = followers[queue] ?? []
        lock.unlock()
        cb.addCompletedHandler { [self] b in          // first, so that the process-wide count is up to date when a call stops waiting
            guard Hook.failureCode(b) != nil else { return }
            lock.lock(); failed += 1; lock.unlock()
        }
        for c in owners { c.add(cb, onCallingThread: c === mine) }
    }
}
