import AVFoundation
import SwiftUI
import Vision

final class LiveCamera: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    @Published private(set) var status = "Starting camera…"
    @Published private(set) var ready = false
    @Published private(set) var objects: [SeenObject] = []
    @Published private(set) var newObject: SeenObject?

    private let queue = DispatchQueue(label: "seer.camera", qos: .userInitiated)
    private var configured = false
    private var active = false
    private var detecting = false
    private var detector: ObjectDetector?
    private var attemptedModel = false
    private var nextCheck = Date.distantPast
    private var readCompletion: ((String) -> Void)?
    private var presence = ObjectPresence()

    func setActive(_ value: Bool) {
        queue.async {
            self.active = value
            if !value {
                self.session.stopRunning()
                self.resetTracking()
                self.readCompletion = nil
                return
            }
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized: self.start()
            case .notDetermined:
                AVCaptureDevice.requestAccess(for: .video) { allowed in
                    self.queue.async {
                        guard self.active else { return }
                        if allowed { self.start() }
                        else { self.publish("Allow camera access in Settings.") }
                    }
                }
            default: self.publish("Allow camera access in Settings.")
            }
        }
    }

    func setDetecting(_ enabled: Bool) {
        queue.async {
            if self.detecting != enabled { self.resetTracking() }
            self.detecting = enabled
        }
    }

    func readText(_ completion: @escaping (String) -> Void) {
        queue.async {
            guard self.session.isRunning else {
                DispatchQueue.main.async { completion("Camera unavailable.") }
                return
            }
            self.readCompletion = completion
        }
    }

    func cancelReading() {
        queue.async { self.readCompletion = nil }
    }

    private func start() {
        if !configured {
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device) else {
                publish("A rear camera is required.")
                return
            }
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: queue)
            session.beginConfiguration()
            if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
            guard session.canAddInput(input), session.canAddOutput(output) else {
                session.commitConfiguration()
                publish("Camera setup failed.")
                return
            }
            session.addInput(input)
            session.addOutput(output)
            if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
                connection.videoRotationAngle = 90
            }
            session.commitConfiguration()
            configured = true
        }
        if !session.isRunning { session.startRunning() }
        if !attemptedModel {
            attemptedModel = true
            detector = try? ObjectDetector()
        }
        publish(detector == nil ? "Object model unavailable. Read Text is available." : "Live camera • On device", ready: true)
    }

    private func publish(_ message: String, ready: Bool = false) {
        DispatchQueue.main.async {
            self.status = message
            self.ready = ready
        }
    }

    private func resetTracking() {
        presence = ObjectPresence()
        nextCheck = .distantPast
        DispatchQueue.main.async { self.objects = []; self.newObject = nil }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard active, let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
        if let completion = readCompletion {
            readCompletion = nil
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            let message: String
            do {
                try VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([request])
                let text = request.results?.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n") ?? ""
                message = text.isEmpty ? "No readable text found." : text
            } catch {
                message = "Text reading failed. Please try again."
            }
            DispatchQueue.main.async { completion(message) }
            return
        }
        guard detecting, let detector, Date() >= nextCheck else { return }
        nextCheck = Date().addingTimeInterval(1)
        do {
            let detections = try detector.detect(pixels)
            let announcement = presence.newestObject(in: detections)
            DispatchQueue.main.async {
                self.objects = detections
                self.newObject = announcement
            }
        } catch ObjectDetector.Failure.unexpectedOutput {
            publish("The object model returned an unexpected result.", ready: true)
        } catch {
            publish("Object detection failed.", ready: true)
        }
    }
}
