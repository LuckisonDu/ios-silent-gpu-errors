// Minimal use of Klaxon with a Core ML model (not built by the package; copy into an app target).
import CoreML
import Klaxon

func runDepth(model: MLModel, input: MLFeatureProvider) -> MLFeatureProvider? {
    Klaxon.install()                       // once, at start-up, before loading models
    do {
        return try Klaxon.checked { try model.prediction(from: input) }
    } catch let f as KlaxonFailure {
        // The OS aborted (or could not confirm) GPU work of this prediction; its output is not trustworthy.
        print("discarding result: \(f)")   // e.g. wait and rerun, or fall back to the CPU
        return nil
    } catch {
        print("prediction threw: \(error)")
        return nil
    }
}
