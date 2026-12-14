// mac_check/main.swift — runs the same trial logic on macOS (command line) to check the reference and comparison code.
// macOS has no short GPU time limit, so the long kernel should finish (code 0) and every call should be correct.
// Build on the Mac:  swiftc -O ../Sources/ReproCore.swift main.swift -o /tmp/mpsgraph_repro_check && /tmp/mpsgraph_repro_check
// Written by AI (Claude) for an ISEF student project (G34).
import Foundation

let r = Repro.run(trial: 1, targetSeconds: 3.0) { print($0) }
FileHandle.standardOutput.write(Repro.json(r))
print("")
