import cv2
from src.video import VideoReader
from src.face_detection import FaceDetector


def main():
    video = VideoReader("data/test.mp4")
    detector = None

    try:
        detector = FaceDetector("models/face_landmarker.task")
        metadata = video.get_metadata()

        for key, value in metadata.items():
            print(f"{key}: {value}")

        fps = metadata["fps"]

        if fps <= 0:
            raise ValueError("Invalid video FPS")

        frame_index = 0

        while True:
            success, frame = video.read_frame()

            if not success:
                break

            timestamp_ms = round(frame_index * 1000 / fps)

            landmarks = detector.detect(frame, timestamp_ms)

            display_frame = frame.copy()

            if landmarks is not None:
                detector.draw_landmarks(
                    display_frame, landmarks
                )

            cv2.imshow("Face detection", display_frame)

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        if detector is not None:
            detector.release()

        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()