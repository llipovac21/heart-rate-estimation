import cv2
import numpy as np
from pathlib import Path


class RGBSignalExtractor:

    def __init__(self, roi_extractor):
        self.roi_extractor = roi_extractor

        self.timestamps = []

        self.signals = {
            name: []
            for name in roi_extractor.REGIONS
        }

    def add_frame(self, frame, regions, timestamp_s):
        self.timestamps.append(timestamp_s)

        for name in self.signals:

            polygon = regions.get(name)

            if polygon is None:
                self.signals[name].append(
                    [np.nan, np.nan, np.nan]
                )
                continue

            mask = self.roi_extractor.create_mask(
                frame, polygon
            )

            if cv2.countNonZero(mask) == 0:
                self.signals[name].append(
                    [np.nan, np.nan, np.nan]
                )
                continue

            blue, green, red, _ = cv2.mean(
                frame, mask=mask
            )

            self.signals[name].append(
                [red, green, blue]
            )

    def get_signals(self):
        return {
            name: np.asarray(values).reshape(-1, 3)
            for name, values in self.signals.items()
        }

    def get_timestamps(self):
        return np.asarray(self.timestamps)

    def save_csv(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        columns = [self.get_timestamps()]
        headers = ["timestamp_s"]

        for name, signal in self.get_signals().items():
            columns.append(signal)

            headers.extend([
                f"{name}_R",
                f"{name}_G",
                f"{name}_B"
            ])

        np.savetxt(
            path,
            np.column_stack(columns),
            delimiter=",",
            header=",".join(headers),
            comments=""
        )