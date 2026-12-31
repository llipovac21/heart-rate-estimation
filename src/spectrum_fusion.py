import numpy as np


class SpectrumFusion:

    def __init__(self, lowcut=0.7, highcut=3.5):

        self.lowcut = lowcut
        self.highcut = highcut

    def normalize_spectrum(self, power):

        total_power = np.sum(power)

        if not np.isfinite(total_power) or total_power <= 0:
            raise ValueError("Invalid spectral power")

        return power / total_power

    def fuse(self, results):

        normalized_spectra = {}
        reference_frequencies = None

        for name, result in results.items():

            frequencies = result["frequencies"]
            power = result["power"]

            # Select physiological frequency band
            valid_band = (
                (frequencies >= self.lowcut) &
                (frequencies <= self.highcut)
            )

            frequencies = frequencies[valid_band]
            power = power[valid_band]

            if len(frequencies) == 0:
                continue

            try:
                normalized = self.normalize_spectrum(power)

            except ValueError as error:
                print(f"{name}: {error}")
                continue

            # Verify frequency alignment
            if reference_frequencies is None:

                reference_frequencies = frequencies

            elif (
                frequencies.shape != reference_frequencies.shape
                or not np.allclose(
                    frequencies, reference_frequencies
                )
            ):
                raise ValueError("Frequency spectra are not aligned")

            normalized_spectra[name] = normalized

        # Fusion requires at least two valid regions
        if len(normalized_spectra) < 2:
            return None

        # Combine normalized spectra
        fused_power = np.mean(
            list(normalized_spectra.values()),
            axis=0
        )

        # Find dominant frequency
        peak_index = np.argmax(fused_power)

        peak_frequency = reference_frequencies[peak_index]

        return {
            "bpm": peak_frequency * 60,
            "peak_frequency": peak_frequency,
            "frequencies": reference_frequencies,
            "power": fused_power,
            "normalized_spectra": normalized_spectra,
            "roi_count": len(normalized_spectra)
        }