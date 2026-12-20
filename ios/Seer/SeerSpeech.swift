import AVFoundation
import SwiftUI

@MainActor
final class SeerSpeech: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    private let speaker = AVSpeechSynthesizer()
    private var current: AVSpeechUtterance?
    private var speechEnded = ProcessInfo.processInfo.systemUptime - 5

    override init() {
        super.init()
        speaker.delegate = self
    }

    func announce(_ text: String, speed: Double) {
        guard current == nil, ProcessInfo.processInfo.systemUptime - speechEnded >= 5 else { return }
        speak(text, speed: speed)
    }

    func speak(_ text: String, speed: Double) {
        stop()
        let utterance = AVSpeechUtterance(string: text)
        utterance.rate = Float(speed)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        current = utterance
        speaker.speak(utterance)
    }

    func stop() {
        if current != nil { speechEnded = ProcessInfo.processInfo.systemUptime }
        current = nil
        speaker.stopSpeaking(at: .immediate)
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let finished = ObjectIdentifier(utterance)
        DispatchQueue.main.async {
            guard let current = self.current, ObjectIdentifier(current) == finished else { return }
            self.current = nil
            self.speechEnded = ProcessInfo.processInfo.systemUptime
        }
    }
}
