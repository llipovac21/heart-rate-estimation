import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend


class SignalProcessor:

    def __init__(self, fps, lowcut=0.7,
                 highcut=3.5, order=4):

        self.fps = fps
        self.lowcut = lowcut
        self.highcut = highcut
        self.order = order

    def interpolate_missing(self, signal):

        signal = np.asarray(signal, dtype=float)

        valid = np.isfinite(signal)
        indices = np.arange(len(signal))

        if valid.sum() < 2:
            raise ValueError("Not enough valid samples")

        missing_ratio = 1 - valid.mean()

        if missing_ratio > 0.1:
            raise ValueError("Too many missing samples")

        missing = indices[~valid]

        if len(missing) > 0:

            gaps = np.split(
                missing,
                np.where(np.diff(missing) > 1)[0] + 1
            )

            longest_gap = max(len(gap) for gap in gaps)

            if longest_gap / self.fps > 0.25:
                raise ValueError("Missing signal gap too long")

        return np.interp(
            indices,
            indices[valid],
            signal[valid]
        )

    def normalize(self, signal):

        mean = np.mean(signal)

        if abs(mean) < 1e-10:
            raise ValueError("Signal mean is too close to zero")

        return signal / mean - 1

    def remove_trend(self, signal):

        return detrend(signal, type="linear")

    def bandpass_filter(self, signal):

        sos = butter(
            self.order,
            [self.lowcut, self.highcut],
            btype="bandpass",
            fs=self.fps,
            output="sos"
        )

        return sosfiltfilt(sos, signal)

    def preprocess(self, signal):

        if len(signal) / self.fps < 10:
            raise ValueError("Signal duration is too short")

        signal = self.interpolate_missing(signal)
        signal = self.normalize(signal)
        signal = self.remove_trend(signal)
        signal = self.bandpass_filter(signal)

        return signal

    def process_green(self, rgb_signals):

        processed = {}

        for name, rgb in rgb_signals.items():

            green = rgb[:, 1]

            try:
                processed[name] = self.preprocess(green)

            except ValueError as error:
                print(f"{name}: {error}")

        return processed