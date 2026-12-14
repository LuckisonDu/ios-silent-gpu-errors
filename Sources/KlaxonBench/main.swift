// klaxon-bench: per-call latency of a Core ML model with and without Klaxon, plus an output digest
// so that the two arms can be checked for bit-identical results. One process = one arm.
// Note: written with AI assistance (Claude).
// ======== edit here (or override with the environment variables of the same name) ========
var KB_DIR = "probe"              // directory with index.json and the input files (same layout as the probe apps)
var KB_MODEL = "model.mlmodelc"   // compiled model (absolute, or relative to KB_DIR)
var KB_HOOK = false               // true = install Klaxon and wrap every timed call in Klaxon.checked
var KB_WARMUP = 5                 // untimed calls first
var KB_N = 30                     // timed calls
var KB_OUT = "calls.jsonl"        // one JSON line per timed call (the file is overwritten: one file per process)
var KB_TAG = ""                   // free-form tag copied into every line (model / process index)
// ==========================================================================================
import Foundation
import CoreML
import CoreVideo
import CryptoKit
import Klaxon

let env = ProcessInfo.processInfo.environment
if let v = env["KB_DIR"] { KB_DIR = v }
if let v = env["KB_MODEL"] { KB_MODEL = v }
if let v = env["KB_HOOK"] { KB_HOOK = v == "1" }
if let v = env["KB_WARMUP"], let x = Int(v) { KB_WARMUP = x }
if let v = env["KB_N"], let x = Int(v) { KB_N = x }
if let v = env["KB_OUT"] { KB_OUT = v }
if let v = env["KB_TAG"] { KB_TAG = v }

struct InSpec: Decodable { let name: String; let kind: String; let dtype: String?; let shape: [Int]?; let file: String }
struct OutSpec: Decodable { let name: String; let kind: String }
struct Spec: Decodable { let model: String; let inputs: [InSpec]; let outputs: [OutSpec] }

let dir = URL(fileURLWithPath: KB_DIR)
let spec = try! JSONDecoder().decode(Spec.self, from: Data(contentsOf: dir.appendingPathComponent("index.json")))
let modelURL = KB_MODEL.hasPrefix("/") ? URL(fileURLWithPath: KB_MODEL) : dir.appendingPathComponent(KB_MODEL)

var hooked: [String] = []
if KB_HOOK { hooked = Klaxon.install() }      // before the model is loaded, as an app would do at start-up

let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndGPU
let tLoad = Date()
let model = try! MLModel(contentsOf: modelURL, configuration: cfg)
let loadS = Date().timeIntervalSince(tLoad)

func makeInputs() -> MLFeatureProvider {
    var d: [String: MLFeatureValue] = [:]
    for s in spec.inputs {
        let u = dir.appendingPathComponent(s.file)
        if s.kind == "image" {
            let con = model.modelDescription.inputDescriptionsByName[s.name]!.imageConstraint!
            d[s.name] = try! MLFeatureValue(imageAt: u, constraint: con, options: nil)
        } else {
            let dt: MLMultiArrayDataType = s.dtype == "fp16" ? .float16 : .float32
            let a = try! MLMultiArray(shape: s.shape!.map { NSNumber(value: $0) }, dataType: dt)
            let raw = try! Data(contentsOf: u)
            raw.withUnsafeBytes { p in a.dataPointer.copyMemory(from: p.baseAddress!, byteCount: min(raw.count, a.count * (dt == .float16 ? 2 : 4))) }
            d[s.name] = MLFeatureValue(multiArray: a)
        }
    }
    return try! MLDictionaryFeatureProvider(dictionary: d)
}

/// SHA-256 over the meaningful bytes of every output (row padding of pixel buffers excluded).
func digest(_ o: MLFeatureProvider) -> String {
    var h = SHA256()
    for s in spec.outputs {
        guard let v = o.featureValue(for: s.name) else { continue }
        if let a = v.multiArrayValue {
            a.withUnsafeBytes { h.update(bufferPointer: $0) }
        } else if let pb = v.imageBufferValue {
            CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let w = CVPixelBufferGetWidth(pb), ht = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
            let bpp: Int
            switch CVPixelBufferGetPixelFormatType(pb) {
            case kCVPixelFormatType_OneComponent8: bpp = 1
            case kCVPixelFormatType_OneComponent16Half: bpp = 2
            default: bpp = 4
            }
            let base = CVPixelBufferGetBaseAddress(pb)!
            for y in 0..<ht { h.update(bufferPointer: UnsafeRawBufferPointer(start: base.advanced(by: y * bpr), count: min(bpr, w * bpp))) }
        }
    }
    return h.finalize().map { String(format: "%02x", $0) }.joined().prefix(16).description
}

let inputs = makeInputs()
for _ in 0..<KB_WARMUP {
    if KB_HOOK { _ = try! Klaxon.checked { try model.prediction(from: inputs) } } else { _ = try! model.prediction(from: inputs) }
}
FileManager.default.createFile(atPath: KB_OUT, contents: nil)   // one file per process
let fh = FileHandle(forWritingAtPath: KB_OUT)!
var nFail = 0
for i in 0..<KB_N {
    var line: [String: Any] = ["tag": KB_TAG, "hook": KB_HOOK, "i": i, "load_s": loadS]
    let t0 = DispatchTime.now().uptimeNanoseconds
    var out: MLFeatureProvider?
    if KB_HOOK {
        do {
            let r = try Klaxon.checkedWithReport { try model.prediction(from: inputs) }
            out = r.value
            line["buffers"] = r.report.buffers; line["other"] = r.report.committedByOtherThreads
            line["other_failed"] = r.report.failuresElsewhere; line["wait_ms"] = r.report.waitAfterReturn * 1000
        } catch let f as KlaxonFailure {
            nFail += 1; line["klaxon"] = f.description; line["buffers"] = f.buffers
        } catch { line["threw"] = "\(error)" }
    } else {
        do { out = try model.prediction(from: inputs) } catch { line["threw"] = "\(error)" }
    }
    let t1 = DispatchTime.now().uptimeNanoseconds
    line["ms"] = Double(t1 - t0) / 1e6
    if let out { line["digest"] = digest(out) }
    let data = try! JSONSerialization.data(withJSONObject: line, options: [.sortedKeys])
    fh.write(data); fh.write("\n".data(using: .utf8)!)
}
try? fh.close()
print("done tag=\(KB_TAG) hook=\(KB_HOOK) hooked=\(hooked) load=\(String(format: "%.2f", loadS))s failures=\(nFail)")
