// Page text and line boxes from Apple Vision text recognition (accurate level, language correction on, en-AU).
// Usage: vision-ocr <list-file> <workers>, where the list file holds one absolute PNG path per line.
// Prints one JSON object per image as it finishes:
//   {"path": ..., "width": px, "height": px, "revision": n, "seconds": s,
//    "lines": [{"text": ..., "confidence": c, "box": [x0, y0, x1, y1]}]}
// Boxes are normalised to the image with the origin at the top left. Recognised text is printed to
// stdout only; the caller keeps it inside the run folder.
import AppKit
import Foundation
import ImageIO
import Vision

let args = CommandLine.arguments
let listPath = args.count > 1 ? args[1] : ""
let workers = max(1, args.count > 2 ? (Int(args[2]) ?? 1) : 1)
guard let listText = try? String(contentsOfFile: listPath, encoding: .utf8) else {
  FileHandle.standardError.write("vision-ocr: cannot read list\n".data(using: .utf8)!)
  exit(2)
}
let paths = listText.split(separator: "\n").map(String.init).filter { !$0.isEmpty }

let lock = NSLock()
var next = 0

func emit(_ object: [String: Any]) {
  guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]),
        let line = String(data: data, encoding: .utf8) else { return }
  lock.lock()
  print(line)
  fflush(stdout)
  lock.unlock()
}

func recognise(_ path: String) -> [String: Any] {
  let started = Date()
  guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
        let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
    return ["path": path, "error": "unreadable"]
  }
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = .accurate
  request.usesLanguageCorrection = true
  request.recognitionLanguages = ["en-AU"]
  let handler = VNImageRequestHandler(cgImage: image, options: [:])
  do {
    try handler.perform([request])
  } catch {
    return ["path": path, "error": "vision_failed"]
  }
  var lines: [[String: Any]] = []
  for observation in request.results ?? [] {
    guard let candidate = observation.topCandidates(1).first else { continue }
    let box = observation.boundingBox
    lines.append([
      "text": candidate.string,
      "confidence": Double(candidate.confidence),
      "box": [Double(box.minX), Double(1.0 - box.maxY), Double(box.maxX), Double(1.0 - box.minY)],
    ])
  }
  return [
    "path": path, "width": image.width, "height": image.height, "revision": request.revision,
    "seconds": (Date().timeIntervalSince(started) * 1000).rounded() / 1000, "lines": lines,
  ]
}

DispatchQueue.concurrentPerform(iterations: min(workers, max(1, paths.count))) { _ in
  while true {
    lock.lock()
    let index = next
    next += 1
    lock.unlock()
    if index >= paths.count { break }
    emit(recognise(paths[index]))
  }
}
