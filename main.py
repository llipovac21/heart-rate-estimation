import cv2
from src.video import VideoReader


def main():
    video = VideoReader("data/test.mp4")

    try:
        metadata = video.get_metadata()

        for key, value in metadata.items():
            print(f"{key}: {value}")

        fps = metadata["fps"]
        delay = max(1, round(1000 / fps)) if fps > 0 else 33

        while True:
            success, frame = video.read_frame()

            if not success:
                break

            cv2.imshow("Video", frame)

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()