import cv2
import matplotlib.pyplot as plt
from statistics import mean, median
from src.spectrum_fusion import SpectrumFusion
from src.video import VideoReader
from src.face_detection import FaceDetector
from src.roi import ROIExtractor
from src.signal_extraction import RGBSignalExtractor
from src.signal_processing import SignalProcessor
from src.heart_rate import HeartRateEstimator

def plot_fused_spectrum(fusion_result):

    if fusion_result is None:
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    frequencies = fusion_result["frequencies"]

    colors = {
        "forehead": "green",
        "left_cheek": "blue",
        "right_cheek": "red"
    }

    # Plot individual normalized spectra
    for name, power in (
        fusion_result["normalized_spectra"].items()
    ):

        ax.plot(
            frequencies * 60,
            power,
            label=name,
            color=colors.get(name),
            alpha=0.5
        )

    # Plot fused spectrum
    ax.plot(
        frequencies * 60,
        fusion_result["power"],
        color="black",
        linewidth=2.5,
        label="Fused spectrum"
    )

    ax.axvline(
        fusion_result["bpm"],
        color="orange",
        linestyle="--",
        label=f'Estimated HR: {fusion_result["bpm"]:.1f} BPM'
    )

    ax.set_title("ROI Spectrum Fusion")
    ax.set_xlabel("Heart rate (BPM)")
    ax.set_ylabel("Normalized spectral power")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()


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

    fig.tight_layout()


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

    fig.tight_layout()

    


def plot_frequency_spectra(results):

    if not results:
        print("No valid heart rate estimates.")
        return

    fig, axes = plt.subplots(
        len(results), 1,
        figsize=(12, 9),
        squeeze=False
    )

    for ax, (name, result) in zip(
        axes[:, 0], results.items()
    ):

        ax.plot(
            result["frequencies"],
            result["power"],
            color="green"
        )

        ax.axvline(
            result["peak_frequency"],
            color="red",
            linestyle="--",
            label=f'{result["bpm"]:.1f} BPM'
        )

        ax.set_xlim(0, 5)
        ax.set_title(name)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Spectral power")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()


def main():

    video = VideoReader("data/test7.mp4")
    detector = None

    try:

        # Initialize face detector
        detector = FaceDetector(
            "models/face_landmarker.task"
        )

        # Initialize ROI and RGB extractors
        roi_extractor = ROIExtractor(smoothing_alpha=0.1)

        signal_extractor = RGBSignalExtractor(
            roi_extractor
        )

        # Read video metadata
        metadata = video.get_metadata()

        print("\n--- Video Metadata ---")

        for key, value in metadata.items():
            print(f"{key}: {value}")

        fps = metadata["fps"]

        if fps <= 0:
            raise ValueError("Invalid video FPS")

        frame_index = 0

        # Process video frames
        while True:

            success, frame = video.read_frame()

            if not success:
                break

            timestamp_ms = round(
                frame_index * 1000 / fps
            )

            # Detect facial landmarks
            landmarks = detector.detect(
                frame, timestamp_ms
            )

            # Extract facial regions
            regions = roi_extractor.extract_regions(
                frame, landmarks
            )

            # Extract RGB values
            signal_extractor.add_frame(
                frame,
                regions,
                frame_index / fps
            )

            # Visualize ROI regions
            display_frame = frame.copy()

            roi_extractor.draw_regions(
                display_frame, regions
            )

            cv2.imshow(
                "ROI detection", display_frame
            )

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        if detector is not None:
            detector.release()

        video.release()
        cv2.destroyAllWindows()

    # Check processed frames
    if frame_index == 0:
        print("No frames processed.")
        return

    print(f"\nProcessed frames: {frame_index}")

    # Save raw RGB signals
    signal_extractor.save_csv(
        "results/rgb_signals.csv"
    )

    print("RGB signals saved to results/rgb_signals.csv")

    timestamps = signal_extractor.get_timestamps()
    rgb_signals = signal_extractor.get_signals()

    # Signal preprocessing
    processor = SignalProcessor(fps)

    processed_signals = processor.process_green(
        rgb_signals
    )

    # Heart rate estimation
    estimator = HeartRateEstimator(fps)

    results = estimator.estimate_all(
        processed_signals
    )

    # Print heart rate results
    print("\n--- Heart Rate Estimation ---")

    if not results:
        print("No valid heart rate estimates.")

    for name, result in results.items():

        print(
            f'{name}: {result["bpm"]:.1f} BPM'
        )

      # ROI spectrum fusion
    fusion = SpectrumFusion()

    fusion_result = fusion.fuse(results)

    print("\n--- Combined Heart Rate Estimation ---")

    if results:

        bpm_values = [
            result["bpm"]
            for result in results.values()
        ]

        print(f"Mean BPM: {mean(bpm_values):.1f}")
        print(f"Median BPM: {median(bpm_values):.1f}")

    if fusion_result is not None:

        print(
            f'Fused spectrum BPM: {fusion_result["bpm"]:.1f}'
        )

        print(
            f'Used ROIs: {fusion_result["roi_count"]}'
        )

    else:
        print("Not enough valid ROIs for spectrum fusion")

    # Visualize results
    plot_rgb_signals(timestamps, rgb_signals)

    plot_processed_signals(
        timestamps, processed_signals
    )

    plot_frequency_spectra(results)

    plot_fused_spectrum(fusion_result)

    plt.show()


if __name__ == "__main__":
    main()