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

    def extract_regions(self, frame, landmarks):
        height, width = frame.shape[:2]
        regions = {}

        if landmarks is None:
            return regions

        for name, indices in self.REGIONS.items():
            points = []

            for index in indices:
                landmark = landmarks[index]

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append([x, y])

            polygon = np.array(points, dtype=np.float32)

            if name == "forehead":

                offset = 0.25

                polygon[2] += offset * (polygon[1] - polygon[2])
                polygon[3] += offset * (polygon[0] - polygon[3])

            polygon = np.rint(polygon).astype(np.int32)
            polygon = cv2.convexHull(polygon).reshape(-1, 2)

            if cv2.contourArea(polygon) > 0:
                regions[name] = polygon

        return regions

    def create_mask(self, frame, polygon):
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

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