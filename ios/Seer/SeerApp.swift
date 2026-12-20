import SwiftUI
import AVFoundation

@main
struct SeerApp: App {
    var body: some Scene {
        WindowGroup { SeerView().preferredColorScheme(.dark) }
    }
}

private let accent = Color(red: 0.84, green: 0.97, blue: 0.48)
private let screenColor = Color(red: 0.07, green: 0.10, blue: 0.09)
private let panel = Color(red: 0.14, green: 0.19, blue: 0.16)

struct SeerView: View {
    @AppStorage("spokenAlerts") private var voice = true
    @AppStorage("speakingSpeed") private var speed = Double(AVSpeechUtteranceDefaultSpeechRate)
    @AppStorage("hapticFeedback") private var haptics = true
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var speech = SeerSpeech()
    @StateObject private var camera = LiveCamera()
    @State private var paused = false
    @State private var settings = false
    @State private var reading = false
    @State private var bottle = true
    @State private var lastAlert = "Listening for new objects"
    @State private var readingText = ""
    @State private var readingID = UUID()
    private let sampleText = "Platform 2. City centre. Next train, 4 minutes."

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading) {
                        Text("Seer").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                        Text(isDemo ? "Demo • Sample scene" : camera.status).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button { stopSpeaking(); settings = true } label: {
                        Image(systemName: "gearshape").font(.title2)
                            .frame(minWidth: 48, minHeight: 48)
                    }.accessibilityLabel("Settings")
                }
                preview
                    .aspectRatio(1.15, contentMode: .fit)
                    .clipShape(.rect(cornerRadius: 22))
                    .accessibilityHidden(true)
                    .overlay {
                        if paused {
                            Text("Detection paused").font(.headline).padding()
                                .background(screenColor, in: .capsule)
                        }
                    }
                VStack(alignment: .leading, spacing: 8) {
                    Label(paused ? "Paused" : lastAlert, systemImage: "waveform")
                        .font(.title2.bold())
                    Text(paused ? "Resume to hear new changes." : sceneDetail)
                        .foregroundStyle(.secondary)
                    Text(voice ? "Spoken alerts on" : "Spoken alerts off")
                        .font(.subheadline).foregroundStyle(.secondary)
                }.frame(maxWidth: .infinity, alignment: .leading)
                    .padding(16).background(panel, in: .rect(cornerRadius: 20))
                ViewThatFits(in: .horizontal) {
                    HStack { pauseButton; readButton }
                    VStack { pauseButton; readButton }
                }
            }.padding(18).frame(maxWidth: 540)
                .frame(maxWidth: .infinity)
        }
        .background(screenColor.ignoresSafeArea())
        .tint(accent)
        .sheet(isPresented: $reading, onDismiss: endReading) { readingSheet }
        .sheet(isPresented: $settings, onDismiss: stopSpeaking) { settingsSheet }
        .onChange(of: scenePhase, initial: true) { _, phase in
            if !isDemo { camera.setActive(phase == .active) }
            if phase != .active {
                endReading()
                reading = false
            }
        }
        .onChange(of: detectionEnabled, initial: true) { _, enabled in
            if !isDemo { camera.setDetecting(enabled) }
        }
        .onReceive(camera.$newObject) { object in
            if let object, detectionEnabled { announce(object.announcement) }
        }
        .task(id: detectionEnabled) {
            guard isDemo, detectionEnabled else { return }
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(7)) } catch { return }
                guard !Task.isCancelled else { return }
                bottle.toggle()
                if bottle { announce("Bottle ahead") }
            }
        }
    }

    private var isDemo: Bool {
        #if targetEnvironment(simulator)
        true
        #else
        false
        #endif
    }

    private var detectionEnabled: Bool {
        !paused && !reading && !settings && scenePhase == .active
    }

    private var sceneDetail: String {
        if isDemo { return "Door at 2 o’clock." }
        return camera.ready ? "\(camera.objects.count) objects in view" : "Waiting for camera"
    }

    @ViewBuilder private var preview: some View {
        if isDemo {
            SampleRoom(bottle: bottle, marking: !paused)
        } else {
            CameraPreview(session: camera.session)
                .background(.black)
        }
    }

    private func announce(_ message: String) {
        lastAlert = message
        if voice { speech.announce(message, speed: min(speed, 0.43)) }
        if haptics { UIImpactFeedbackGenerator(style: .light).impactOccurred() }
    }

    private var pauseButton: some View {
        Button {
            paused.toggle()
            if paused { stopSpeaking() }
        } label: {
            control(paused ? "Resume" : "Pause", icon: paused ? "play.fill" : "pause.fill")
                .foregroundStyle(screenColor).background(accent, in: .rect(cornerRadius: 15))
        }.buttonStyle(.plain)
    }

    private var readButton: some View {
        Button {
            reading = true
            if isDemo {
                readingText = sampleText
                speak(readingText)
            } else {
                stopSpeaking()
                readingText = ""
                let id = UUID()
                readingID = id
                camera.readText { text in
                    guard reading, id == readingID, scenePhase == .active else { return }
                    readingText = text
                    speak(text)
                }
            }
        } label: {
            control("Read text", icon: "text.viewfinder")
                .background(panel, in: .rect(cornerRadius: 15))
        }.buttonStyle(.plain).disabled(!isDemo && !camera.ready)
    }

    private func control(_ title: String, icon: String) -> some View {
        Label(title, systemImage: icon).font(.headline)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 14).padding(.vertical, 12)
            .frame(minHeight: 52).frame(maxWidth: .infinity)
    }

    private var readingSheet: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    Text(isDemo ? "Sample sign" : "Camera text").font(.subheadline).foregroundStyle(.secondary)
                    Text(readingText.isEmpty ? "Reading…" : readingText)
                        .font(.title.bold()).frame(maxWidth: .infinity, alignment: .leading)
                        .padding(24).foregroundStyle(screenColor)
                        .background(.white, in: .rect(cornerRadius: 18))
                    Button { speak(readingText) } label: {
                        control("Read again", icon: "speaker.wave.2.fill")
                            .foregroundStyle(screenColor)
                            .background(accent, in: .rect(cornerRadius: 15))
                    }.buttonStyle(.plain).disabled(readingText.isEmpty)
                }.padding(20)
            }.background(screenColor.ignoresSafeArea())
                .navigationTitle("Read text")
                .toolbar { ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { endReading(); reading = false }
                } }
        }.tint(accent)
    }

    private var settingsSheet: some View {
        NavigationStack {
            Form {
                Section("Voice and feedback") {
                    Toggle("Spoken alerts", isOn: $voice)
                    Toggle("Haptic feedback", isOn: $haptics)
                    VStack(alignment: .leading) {
                        Text("Speaking speed")
                        Slider(value: $speed, in: 0.3...0.65)
                            .accessibilityLabel("Speaking speed")
                        HStack { Text("Slower"); Spacer(); Text("Faster") }
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    Button("Test voice", systemImage: "speaker.wave.2.fill") {
                        speak("Bottle ahead. Door at two o’clock.")
                    }
                }
                Section("Preview") {
                    LabeledContent("Source", value: isDemo ? "Sample scene" : "Camera")
                    LabeledContent("Detection", value: isDemo ? "Simulated" : "On device")
                }
            }.navigationTitle("Settings")
                .toolbar { ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { stopSpeaking(); settings = false }
                } }
        }.tint(accent)
    }

    private func endReading() {
        readingID = UUID()
        camera.cancelReading()
        stopSpeaking()
    }

    private func speak(_ text: String) { speech.speak(text, speed: speed) }
    private func stopSpeaking() { speech.stop() }
}
