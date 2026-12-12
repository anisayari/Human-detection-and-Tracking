"""Local video motion diagnostics and optional legacy recognition preview."""
import argparse
import sys
import time
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
font = cv2.FONT_HERSHEY_SIMPLEX


def load_recognition_models():
    global face_cascade, hog, recognizer, non_max_suppression
    from imutils.object_detection import non_max_suppression

    if not hasattr(cv2, "face"):
        raise RuntimeError("The optional recognition preview needs opencv-contrib-python.")
    model = ROOT / "model.yaml"
    if not model.is_file():
        raise RuntimeError("Missing local model.yaml.")
    face_cascade = cv2.CascadeClassifier(str(ROOT / "face_cascades" / "haarcascade_profileface.xml"))
    if face_cascade.empty():
        raise RuntimeError("Could not load the profile cascade.")
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(model))


def detect_people(frame):
    """
    detect humans using HOG descriptor
    Args:
        frame:
    Returns:
        processed frame
    """
    if frame.shape[0] < 128 or frame.shape[1] < 64:
        return frame
    (rects, weights) = hog.detectMultiScale(frame, winStride=(8, 8), padding=(16, 16), scale=1.06)
    rects = non_max_suppression(rects, probs=None, overlapThresh=0.65)
    for (x, y, w, h) in rects:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return frame


def detect_face(frame):
    """
    detect human faces in image using haar-cascade
    Args:
        frame:
    Returns:
    coordinates of detected faces
    """
    faces = face_cascade.detectMultiScale(frame, 1.1, 2, 0, (20, 20))
    return faces


def recognize_face(frame_orginal, faces):
    """
    recognize human faces using LBPH features
    Args:
        frame_orginal:
        faces:
    Returns:
        label of predicted person
    """
    predict_label = []
    for x, y, w, h in faces:
        frame_orginal_grayscale = cv2.cvtColor(frame_orginal[y: y + h, x: x + w], cv2.COLOR_BGR2GRAY)
        label, _ = recognizer.predict(frame_orginal_grayscale)
        predict_label.append(label)
    return predict_label


def draw_faces(frame, faces):
    """
    draw rectangle around detected faces
    Args:
        frame:
        faces:
    Returns:
    face drawn processed frame
    """
    for (x, y, w, h) in faces:
        xA = x
        yA = y
        xB = x + w
        yB = y + h
        cv2.rectangle(frame, (xA, yA), (xB, yB), (0, 255, 0), 2)
    return frame


def put_label_on_face(frame, faces, labels):
    """
    draw label on faces
    Args:
        frame:
        faces:
        labels:
    Returns:
        processed frame
    """
    i = 0
    for x, y, w, h in faces:
        cv2.putText(frame, str(labels[i]), (x, y), font, 1, (255, 255, 255), 2)
        i += 1
    return frame


def background_subtraction(previous, current, min_area):
    difference = cv2.absdiff(previous, current)
    threshold = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)[1]
    threshold = cv2.dilate(threshold, None, iterations=2)
    # OpenCV 3 and 4 both expose contours in the penultimate position.
    contours = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    return int(any(cv2.contourArea(contour) > min_area for contour in contours))


def video_files(directory):
    if not directory.is_dir():
        raise ValueError("Provide a directory of local video files.")
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def inspect_video(path, *, recognize=False):
    """Count motion frames without displaying or storing any image by default."""
    capture = cv2.VideoCapture(str(path))
    previous = None
    frames = changed = 0
    stopped = False
    start = time.perf_counter()
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open video.")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                if frames == 0:
                    raise ValueError("Video has no readable frames.")
                break
            frames += 1
            if frame.shape[1] > 800:
                height = max(1, round(frame.shape[0] * 800 / frame.shape[1]))
                frame = cv2.resize(frame, (800, height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None and previous.shape == gray.shape:
                if background_subtraction(previous, gray, (3000 / 800) * gray.shape[1]):
                    changed += 1
                    if recognize:
                        preview = detect_people(frame)
                        faces = detect_face(gray)
                        if len(faces):
                            preview = draw_faces(preview, faces)
                            preview = put_label_on_face(preview, faces, recognize_face(frame, faces))
                        cv2.imshow("Detected Human and face", preview)
            previous = gray
            if recognize and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                stopped = True
                break
    finally:
        capture.release()
    return frames, changed, time.perf_counter() - start, stopped


class RecordingParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse can echo an entire file path when a flag is mistyped.
        super().error("Choose one local directory. Use --help for the supported options.")


def main(argv=None):
    parser = RecordingParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?", type=Path)
    source.add_argument("-v", "--videos", type=Path, help="directory of local recordings")
    parser.add_argument("--recognize", action="store_true", help="show the legacy preview for consented footage")
    args = parser.parse_args(argv)
    try:
        videos = video_files(args.videos or args.directory)
    except (OSError, ValueError):
        parser.exit(2, "Cannot read the video directory. Check its location and permissions.\n")
    if not videos:
        parser.exit(2, "No supported video files found.\n")
    if args.recognize:
        try:
            load_recognition_models()
        except (OSError, ValueError, ImportError, RuntimeError, cv2.error):
            parser.exit(2, "Preview unavailable. Check the local prerequisites in README.md.\n")

    failed = False
    try:
        for index, video in enumerate(videos, 1):
            try:
                frames, changed, elapsed, stopped = inspect_video(video, recognize=args.recognize)
            except (OSError, RuntimeError):
                print(f"Video {index}: cannot continue processing.", file=sys.stderr)
                return 1
            except (ValueError, cv2.error):
                print(f"Video {index}: cannot process recording.", file=sys.stderr)
                failed = True
                continue
            print(f"Video {index}: {frames} frames, {changed} with motion, {elapsed:.3f}s")
            if stopped:
                break
    finally:
        if args.recognize:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                print("Could not close the preview windows.", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
