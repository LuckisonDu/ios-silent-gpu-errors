// ReproApp.swift — runs one trial of ReproCore on launch, shows the result and writes Documents/result_<trial>.json.
// Launch argument --trial=<n> names the file (default 1). Each trial must be a fresh launch: after the second stop,
// iOS refuses later GPU work from this process, so a second trial in the same process would not start from a clean state.
// Written by AI (Claude) for an ISEF student project (G34).
import SwiftUI
import UIKit

@main
struct ReproApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

final class TrialModel: ObservableObject {
    @Published var lines: [String] = []
    @Published var done = false
    private var started = false

    static var trial: Int {
        for a in CommandLine.arguments where a.hasPrefix("--trial=") { if let n = Int(a.dropFirst(8)) { return n } }
        return 1
    }

    func start() {
        guard !started else { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true
        let t = Self.trial
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("result_\(t).json")
        try? FileManager.default.removeItem(at: url)
        let os = "iOS \(UIDevice.current.systemVersion)"
        log("trial \(t) on \(Repro.deviceModel()), \(os)")
        DispatchQueue.global(qos: .userInitiated).async {
            var r = Repro.run(trial: t) { [weak self] msg in self?.log(msg) }
            r["iosVersion"] = os
            try? Repro.json(r).write(to: url, options: .atomic)
            let silent = (r["silentWrongCalls"] as? [String]) ?? []
            self.log(silent.isEmpty ? "no silent wrong output in this trial" : "SILENT WRONG OUTPUT: " + silent.joined(separator: ", "))
            self.log("saved \(url.lastPathComponent)")
            DispatchQueue.main.async { self.done = true }
        }
    }

    func log(_ s: String) { DispatchQueue.main.async { self.lines.append(s) } }
}

struct ContentView: View {
    @StateObject private var m = TrialModel()
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                Text("MPSGraph run after GPU stops").font(.headline)
                ForEach(Array(m.lines.enumerated()), id: \.offset) { _, l in Text(l).font(.system(.footnote, design: .monospaced)) }
                if !m.done { ProgressView() }
            }.padding()
        }
        .onAppear { m.start() }
    }
}
