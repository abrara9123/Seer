import SwiftUI

struct SampleRoom: View {
    let bottle: Bool
    let marking: Bool
    private let highlight = Color(red: 0.84, green: 0.97, blue: 0.48)

    var body: some View {
        Canvas { context, size in
            func rect(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) -> CGRect {
                CGRect(x: x * size.width, y: y * size.height,
                       width: w * size.width, height: h * size.height)
            }
            func fill(_ area: CGRect, _ color: Color, radius: CGFloat = 0) {
                context.fill(Path(roundedRect: area, cornerRadius: radius), with: .color(color))
            }
            func marker(_ title: String, area: CGRect, x: CGFloat, y: CGFloat) {
                context.stroke(Path(roundedRect: area, cornerRadius: 4), with: .color(highlight), lineWidth: 2)
                let tag = Text(title).font(.system(size: 12, weight: .bold)).foregroundStyle(.black)
                let label = context.resolve(tag)
                let measured = label.measure(in: size)
                let origin = CGPoint(x: size.width * x, y: size.height * y)
                fill(CGRect(x: origin.x, y: origin.y, width: measured.width + 14,
                            height: measured.height + 8), highlight, radius: 6)
                context.draw(label, at: CGPoint(x: origin.x + 7, y: origin.y + 4), anchor: .topLeading)
            }

            fill(rect(0, 0, 1, 1), Color(red: 0.45, green: 0.51, blue: 0.46))
            fill(rect(0, 0.72, 1, 0.28), Color(red: 0.30, green: 0.36, blue: 0.31))
            fill(rect(0.10, 0.17, 0.25, 0.30), Color(red: 0.76, green: 0.81, blue: 0.75), radius: 3)
            fill(rect(0.218, 0.17, 0.012, 0.30), .gray)
            fill(rect(0.10, 0.311, 0.25, 0.012), .gray)
            fill(rect(0.68, 0.24, 0.23, 0.57), Color(red: 0.20, green: 0.27, blue: 0.22), radius: 4)
            fill(rect(0.70, 0.26, 0.19, 0.53), Color(red: 0.66, green: 0.70, blue: 0.63), radius: 3)
            fill(rect(0.85, 0.51, 0.013, 0.015), .black, radius: 3)
            let wood = Color(red: 0.77, green: 0.66, blue: 0.50)
            fill(rect(0.32, 0.69, 0.30, 0.045), wood, radius: 4)
            fill(rect(0.34, 0.73, 0.02, 0.20), wood)
            fill(rect(0.58, 0.73, 0.02, 0.20), wood)
            if bottle {
                fill(rect(0.445, 0.53, 0.035, 0.035), .white, radius: 3)
                fill(rect(0.435, 0.555, 0.055, 0.135), Color(red: 0.82, green: 0.87, blue: 0.79), radius: 6)
            }
            if marking {
                marker("Door / right", area: rect(0.66, 0.22, 0.27, 0.61), x: 0.62, y: 0.11)
                if bottle {
                    marker("Bottle / ahead", area: rect(0.416, 0.51, 0.095, 0.19), x: 0.31, y: 0.76)
                }
            }
        }
    }
}
