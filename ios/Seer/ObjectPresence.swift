import CoreGraphics

struct SeenObject {
    let label: String
    let box: CGRect
    let confidence: Float

    var announcement: String {
        let direction = box.midX < 0.33 ? "on the left" : box.midX > 0.67 ? "on the right" : "ahead"
        return "\(label) \(direction)"
    }

    func overlap(with other: SeenObject) -> CGFloat {
        let a = box, b = other.box
        let intersection = a.intersection(b)
        guard !intersection.isEmpty else { return 0 }
        let area = intersection.width * intersection.height
        return area / (a.width * a.height + b.width * b.height - area)
    }
}

struct ObjectPresence {
    private var tracks: [(object: SeenObject, misses: Int)] = []
    private var hasBaseline = false

    mutating func newestObject(in detections: [SeenObject]) -> SeenObject? {
        var used = Set<Int>()
        var matched = Set<Int>()
        var next: [(object: SeenObject, misses: Int)] = detections.map { ($0, 0) }
        for (index, object) in detections.enumerated() {
            let match = tracks.indices.filter {
                !used.contains($0) && tracks[$0].object.label == object.label
            }.max { tracks[$0].object.overlap(with: object) < tracks[$1].object.overlap(with: object) }
            if let match, tracks[match].object.overlap(with: object) >= 0.12 {
                used.insert(match)
                matched.insert(index)
            }
        }
        // Keep identities by category when the camera pans and boxes no longer overlap.
        var entered: SeenObject?
        for (index, object) in detections.enumerated() where !matched.contains(index) {
            if let match = tracks.indices.first(where: {
                !used.contains($0) && tracks[$0].object.label == object.label
            }) {
                used.insert(match)
            } else if entered == nil {
                entered = object
            }
        }
        for index in tracks.indices where !used.contains(index) && tracks[index].misses < 2 {
            next.append((tracks[index].object, tracks[index].misses + 1))
        }
        tracks = next
        let announcement = hasBaseline ? entered : nil
        hasBaseline = true
        return announcement
    }
}
