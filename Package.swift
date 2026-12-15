// swift-tools-version:5.9
// Klaxon: make silently failed GPU work loud (reads every Metal command buffer a call submits).
// ShadowStep: check a GPU training result on the CPU before using it.
import PackageDescription

let package = Package(
    name: "ios-silent-gpu-errors",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "Klaxon", targets: ["Klaxon"]),
        .library(name: "ShadowStep", targets: ["ShadowStep"]),
        .executable(name: "klaxon-selftest", targets: ["KlaxonSelfTest"]),
        .executable(name: "shadowstep-selftest", targets: ["ShadowStepSelfTest"]),
        .executable(name: "fulltraining-selftest", targets: ["FullTrainingSelfTest"]),
        .executable(name: "klaxon-bench", targets: ["KlaxonBench"]),
        .executable(name: "klaxon-graph-bench", targets: ["KlaxonGraphBench"]),
    ],
    targets: [
        .target(name: "Klaxon", path: "Sources/Klaxon"),
        .target(name: "ShadowStep", path: "Sources/ShadowStep"),
        .executableTarget(name: "KlaxonSelfTest", dependencies: ["Klaxon"], path: "Sources/KlaxonSelfTest"),
        .executableTarget(name: "ShadowStepSelfTest", dependencies: ["ShadowStep"], path: "Sources/ShadowStepSelfTest"),
        .executableTarget(name: "FullTrainingSelfTest", dependencies: ["ShadowStep"], path: "Sources/FullTrainingSelfTest"),
        .executableTarget(name: "KlaxonBench", dependencies: ["Klaxon"], path: "Sources/KlaxonBench"),
        .executableTarget(name: "KlaxonGraphBench", dependencies: ["Klaxon"], path: "Sources/KlaxonGraphBench"),
    ]
)
