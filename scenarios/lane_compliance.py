"""Detect sustained travel against the direction of the occupied lane."""

import math


class OpposingLaneRule:
    """Compare lane heading with both the planned route and the ego heading."""

    def __init__(self, route_points):
        self._segments = []
        for (x1, y1), (x2, y2) in zip(route_points, route_points[1:]):
            length = math.hypot(x2 - x1, y2 - y1)
            if length > 0.1:
                self._segments.append((x1, y1, (x2 - x1) / length, (y2 - y1) / length, length))
        if not self._segments:
            raise ValueError('Opposing-lane check needs a route with distinct waypoints')
        self._start = self._last = None
        self._distance = 0.0
        self.violation_frame = None

    def _route_direction(self, x, y):
        def distance_squared(segment):
            x1, y1, ux, uy, length = segment
            dx, dy = x - x1, y - y1
            along = min(length, max(0.0, dx * ux + dy * uy))
            return (dx - ux * along) ** 2 + (dy - uy * along) ** 2

        _, _, ux, uy, _ = min(self._segments, key=distance_squared)
        return ux, uy

    def observe(self, frame, time_s, position, ego_forward, lane_forward):
        """Return the starting frame once the incursion covers 3 m and lasts 0.6 s."""
        if self.violation_frame is not None:
            return self.violation_frame
        if lane_forward is not None:
            ux, uy = self._route_direction(*position)
            lx, ly = lane_forward
            ex, ey = ego_forward
            if lx * ux + ly * uy < -0.7 and lx * ex + ly * ey < -0.7:
                if self._start is None:
                    self._start = (frame, time_s)
                else:
                    self._distance += math.dist(self._last, position)
                self._last = position
                if time_s - self._start[1] >= 0.6 and self._distance >= 3.0:
                    self.violation_frame = self._start[0]
                return self.violation_frame
        self._start = self._last = None
        self._distance = 0.0
        return None
