// Second opinion on the blurring: counts people and faces that Apple's Vision framework still finds.
// Independent of the detector used for blurring.   swiftc -O check_privacy.swift && ./check_privacy video.mp4 ...
import AVFoundation
import Vision

for path in CommandLine.arguments.dropFirst() {
  let asset = AVURLAsset(url: URL(fileURLWithPath: path))
  let gen = AVAssetImageGenerator(asset: asset)
  gen.requestedTimeToleranceBefore = .zero
  gen.requestedTimeToleranceAfter = .zero
  let seconds = CMTimeGetSeconds(asset.duration)
  var people = 0, faces = 0, looks = 0
  var found: [String] = []
  for t in stride(from: 0.0, to: seconds - 0.1, by: 0.5) {
    autoreleasepool {
      guard let img = try? gen.copyCGImage(at: CMTime(seconds: t, preferredTimescale: 600), actualTime: nil) else { return }
      let body = VNDetectHumanRectanglesRequest(), upper = VNDetectHumanRectanglesRequest(), face = VNDetectFaceRectanglesRequest()
      body.upperBodyOnly = false
      upper.upperBodyOnly = true
      try? VNImageRequestHandler(cgImage: img).perform([body, upper, face])
      let b = max(body.results?.count ?? 0, upper.results?.count ?? 0), f = face.results?.count ?? 0
      looks += 1; people += b; faces += f
      for r in (body.results ?? []) + (upper.results ?? []) {
        let q = r.boundingBox
        found.append(String(format: "t=%.1f x=%.2f y=%.2f w=%.2f h=%.2f conf=%.2f", t, q.minX, 1 - q.maxY, q.width, q.height, r.confidence))
      }
      for r in face.results ?? [] { found.append(String(format: "t=%.1f FACE x=%.2f y=%.2f", t, r.boundingBox.minX, 1 - r.boundingBox.maxY)) }
    }
  }
  print("\((path as NSString).lastPathComponent): \(looks) frames, \(people) people, \(faces) faces")
  if ProcessInfo.processInfo.environment["LIST"] != nil { found.forEach { print("   " + $0) } }
}
