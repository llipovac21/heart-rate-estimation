import numpy as np


class HeartRateEstimator:

    def __init__(self, fps, lowcut=0.7, highcut=3.5):

        self.fps = fps
        self.lowcut = lowcut
        self.highcut = highcut

    def compute_fft(self, signal):

        signal = np.asarray(signal, dtype=float)

        if len(signal) < 2:
            raise ValueError("Signal is too short")

        if not np.all(np.isfinite(signal)):
            raise ValueError("Signal contains invalid values")

        if np.std(signal) < 1e-10:
            raise ValueError("Signal contains no variation")

        window = np.hanning(len(signal))

        windowed_signal = signal * window

        fft_values = np.fft.rfft(windowed_signal)

        frequencies = np.fft.rfftfreq(
            len(signal),
            d=1 / self.fps
        )

        power = np.abs(fft_values) ** 2

        return frequencies, power

    def estimate(self, signal):

        frequencies, power = self.compute_fft(signal)

        valid_band = (
            (frequencies >= self.lowcut) &
            (frequencies <= self.highcut)
        )

        valid_frequencies = frequencies[valid_band]
        valid_power = power[valid_band]

        if len(valid_frequencies) == 0:
            raise ValueError("No frequencies in valid band")

        peak_index = np.argmax(valid_power)

        peak_frequency = valid_frequencies[peak_index]

        bpm = peak_frequency * 60

        return {
            "bpm": bpm,
            "peak_frequency": peak_frequency,
            "frequencies": frequencies,
            "power": power,
            "resolution_bpm": 60 * self.fps / len(signal)
        }

    def estimate_all(self, signals):

        results = {}

        for name, signal in signals.items():

            try:
                results[name] = self.estimate(signal)

            except ValueError as error:
                print(f"{name}: {error}")

        return results