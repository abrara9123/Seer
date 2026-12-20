import CoreML
import Vision

struct ObjectDetector {
    private let model: VNCoreMLModel
    private let labels: [String]

    enum Failure: Error {
        case missingResources
        case unexpectedOutput
    }

    init(bundle: Bundle = .main) throws {
        guard let modelURL = bundle.url(forResource: "Objects365", withExtension: "mlmodelc"),
              let labelsURL = bundle.url(forResource: "objects365", withExtension: "names") else {
            throw Failure.missingResources
        }
        labels = try String(contentsOf: labelsURL, encoding: .utf8)
            .split(whereSeparator: \.isNewline).map(String.init)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        model = try VNCoreMLModel(for: MLModel(contentsOf: modelURL, configuration: configuration))
    }

    func detect(_ pixels: CVPixelBuffer) throws -> [SeenObject] {
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFit
        try VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([request])
        let features = request.results as? [VNCoreMLFeatureValueObservation]
        guard let output = features?.first(where: { $0.featureValue.multiArrayValue != nil })?
            .featureValue.multiArrayValue,
              let detections = decode(output, width: CVPixelBufferGetWidth(pixels),
                                      height: CVPixelBufferGetHeight(pixels)) else {
            throw Failure.unexpectedOutput
        }
        return detections
    }

    private func decode(_ array: MLMultiArray, width: Int, height: Int) -> [SeenObject]? {
        guard array.shape.map(\.intValue) == [1, 4 + labels.count, 8400],
              array.dataType == .float32 else { return nil }
        return array.withUnsafeBufferPointer(ofType: Float.self) { values in
            let channel = array.strides[1].intValue
            let row = array.strides[2].intValue
            let scale = 640.0 / Double(max(width, height))
            let w = Double(width) * scale, h = Double(height) * scale
            let xPad = (640 - w) / 2, yPad = (640 - h) / 2
            let frame = CGRect(x: 0, y: 0, width: 1, height: 1)
            var candidates: [SeenObject] = []
            for i in 0..<8400 {
                let offset = i * row
                var confidence: Float = 0.45
                var category: Int?
                for c in labels.indices {
                    let score = values[(c + 4) * channel + offset]
                    if score > confidence && score.isFinite {
                        confidence = score
                        category = c
                    }
                }
                guard let category else { continue }
                let cx = Double(values[offset]), cy = Double(values[channel + offset])
                let bw = Double(values[2 * channel + offset]), bh = Double(values[3 * channel + offset])
                guard cx.isFinite, cy.isFinite, bw.isFinite, bh.isFinite, bw > 0, bh > 0 else { continue }
                let box = CGRect(x: (cx - bw / 2 - xPad) / w, y: (cy - bh / 2 - yPad) / h,
                                 width: bw / w, height: bh / h).intersection(frame)
                if !box.isEmpty { candidates.append(SeenObject(label: labels[category], box: box, confidence: confidence)) }
            }
            var kept: [SeenObject] = []
            for object in candidates.sorted(by: { $0.confidence > $1.confidence }) {
                if !kept.contains(where: { $0.label == object.label && $0.overlap(with: object) > 0.45 }) {
                    kept.append(object)
                    if kept.count == 30 { break }
                }
            }
            return kept
        }
    }
}
