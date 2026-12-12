"""Fit crossings of two calibrated image checkpoints on the captured clock."""

from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Checkpoint:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class CheckpointFlight:
    average_kmh: float
    min_kmh: float
    max_kmh: float
    release_ms: float
    arrival_ms: float


def measure_checkpoint_flight(samples, release, arrival, width, height, distance):
    if not (width > 0 and height > 0 and isfinite(distance) and distance > 0):
        return None
    dx = arrival.x - release.x
    dy = arrival.y - release.y
    length_squared = dx * dx + dy * dy
    if not length_squared >= 0.0025:
        return None

    def in_box(sample, checkpoint):
        return (abs(sample.x / width - checkpoint.x) <= checkpoint.width / 2
                and abs(sample.y / height - checkpoint.y) <= checkpoint.height / 2)

    def progress(sample):
        return ((sample.x / width - release.x) * dx + (sample.y / height - release.y) * dy) / length_squared

    def crossing_time(index, target, checkpoint):
        before, after = (point.timestamp_ms for point in samples[index - 1:index + 1])
        nearby = [(sample.timestamp_ms, progress(sample)) for sample in samples[max(0, index - 3):index + 3]
                  if before - 70 <= sample.timestamp_ms <= after + 70 and in_box(sample, checkpoint)]
        crossings = [left_ms + (right_ms - left_ms) * (target - left) / (right - left)
                     for left_ms, left in nearby if left < target
                     for right_ms, right in nearby if right >= target and 0 < right_ms - left_ms <= 135]
        return max(before, min(after, median(crossings) if crossings else (before + after) / 2))

    start = None
    for index in range(1, len(samples)):
        before, after = samples[index - 1:index + 1]
        if not 0 < after.timestamp_ms - before.timestamp_ms <= 100:
            continue
        left, right = progress(before), progress(after)
        if left < 0 <= right and in_box(before, release) and in_box(after, release):
            start = (before.timestamp_ms, after.timestamp_ms, crossing_time(index, 0, release))
        if not start or not (left < 1 <= right and in_box(before, arrival) and in_box(after, arrival)):
            continue
        shortest = before.timestamp_ms - start[1]
        longest = after.timestamp_ms - start[0]
        if shortest < 120 or longest > 1600:
            continue
        arrival_ms = crossing_time(index, 1, arrival)
        return CheckpointFlight(distance * 3600 / (arrival_ms - start[2]), distance * 3600 / longest,
                                distance * 3600 / shortest, start[2], arrival_ms)
    return None
