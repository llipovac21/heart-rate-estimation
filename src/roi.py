import cv2
import numpy as np


class ROIExtractor:

    REGIONS = {
        "forehead": [67, 297, 296, 66],
        "left_cheek": [349, 340, 411, 423],
        "right_cheek": [116, 120, 203, 147]
    }

    COLORS = {
        "forehead": (0, 255, 0),
        "left_cheek": (255, 0, 0),
        "right_cheek": (0, 0, 255)
    }

    def __init__(self, smoothing_alpha=0.35):

        if not 0 < smoothing_alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")

        self.alpha = smoothing_alpha
        self.previous_regions = {}

    def smooth_region(self, name, polygon):

        previous = self.previous_regions.get(name)

        if previous is not None:

            polygon = (
                self.alpha * polygon +
                (1 - self.alpha) * previous
            )

        self.previous_regions[name] = polygon.copy()

        return polygon

    def extract_regions(self, frame, landmarks):

        height, width = frame.shape[:2]
        regions = {}

        if landmarks is None:
            self.previous_regions.clear()
            return regions

        for name, indices in self.REGIONS.items():

            points = []

            for index in indices:

                landmark = landmarks[index]

                x = landmark.x * width
                y = landmark.y * height

                points.append([x, y])

            polygon = np.array(points, dtype=np.float32)

            # Adjust forehead ROI to exclude eyebrows
            if name == "forehead":

                offset = 0.25

                polygon[2] += offset * (
                    polygon[1] - polygon[2]
                )

                polygon[3] += offset * (
                    polygon[0] - polygon[3]
                )

            # Apply temporal smoothing
            polygon = self.smooth_region(name, polygon)

            polygon = np.rint(polygon).astype(np.int32)

            polygon = cv2.convexHull(
                polygon
            ).reshape(-1, 2)

            if cv2.contourArea(polygon) > 0:
                regions[name] = polygon
            else:
                self.previous_regions.pop(name, None)

        return regions

    def create_mask(self, frame, polygon):

        mask = np.zeros(
            frame.shape[:2], dtype=np.uint8
        )

        cv2.fillConvexPoly(mask, polygon, 255)

        return mask

    def draw_regions(self, frame, regions):

        for name, polygon in regions.items():

            color = self.COLORS[name]

            cv2.polylines(
                frame, [polygon], True, color, 2
            )

            x, y = polygon.min(axis=0)

            cv2.putText(
                frame,
                name,
                (int(x), max(15, int(y) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

        return frame