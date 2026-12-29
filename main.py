import cv2
import matplotlib.pyplot as plt

from src.video import VideoReader
from src.face_detection import FaceDetector
from src.roi import ROIExtractor
from src.signal_extraction import RGBSignalExtractor
from src.signal_processing import SignalProcessor


def plot_processed_signals(timestamps, signals):

    if not signals:
        print("No valid processed signals.")
        return

    fig, axes = plt.subplots(
        len(signals), 1,
        figsize=(12, 9),
        sharex=True,
        squeeze=False
    )

    for ax, (name, signal) in zip(
        axes[:, 0], signals.items()
    ):

        ax.plot(timestamps, signal, color="green")
        ax.set_title(name)
        ax.set_ylabel("Relative intensity")
        ax.grid(alpha=0.3)

    axes[-1, 0].set_xlabel("Time (seconds)")

    plt.tight_layout()
    plt.show()

def plot_rgb_signals(timestamps, signals):

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True
    )

    for ax, (name, signal) in zip(
        axes, signals.items()
    ):

        ax.plot(timestamps, signal[:, 0],
                color="red", label="Red")

        ax.plot(timestamps, signal[:, 1],
                color="green", label="Green")

        ax.plot(timestamps, signal[:, 2],
                color="blue", label="Blue")

        ax.set_title(name)
        ax.set_ylabel("Mean intensity")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    plt.tight_layout()
    plt.show()

    


def main():

    video = VideoReader("data/test.mp4")
    detector = None

    try:
        detector = FaceDetector(
            "models/face_landmarker.task"
        )

        roi_extractor = ROIExtractor()

        signal_extractor = RGBSignalExtractor(
            roi_extractor
        )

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

            landmarks = detector.detect(
                frame, timestamp_ms
            )

            regions = roi_extractor.extract_regions(
                frame, landmarks
            )

            signal_extractor.add_frame(
                frame,
                regions,
                frame_index / fps
            )

            display_frame = frame.copy()

            roi_extractor.draw_regions(
                display_frame, regions
            )

            cv2.imshow("ROI detection", display_frame)

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        if detector is not None:
            detector.release()

        video.release()
        cv2.destroyAllWindows()

    if frame_index == 0:
        print("No frames processed.")
        return

    signal_extractor.save_csv(
        "results/rgb_signals.csv"
    )

    print(f"Processed frames: {frame_index}")
    print("RGB signals saved to results/rgb_signals.csv")

    plot_rgb_signals(
        signal_extractor.get_timestamps(),
        signal_extractor.get_signals()
    )

    processor = SignalProcessor(fps)

    processed_signals = processor.process_green(
        signal_extractor.get_signals()
    )

    plot_processed_signals(
        signal_extractor.get_timestamps(),
        processed_signals
    )

    


if __name__ == "__main__":
    main()