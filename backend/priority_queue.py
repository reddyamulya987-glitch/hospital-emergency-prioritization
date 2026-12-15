"""
Priority Queue Data Structure for Emergency Patient Prioritization.

Uses a binary min-heap (Python heapq) keyed by:
    (priority_rank, arrival_timestamp_epoch, insertion_sequence, patient_record)

Where:
    - priority_rank: Critical=1, High=2, Moderate=3, Low=4 (lower rank = higher urgency)
    - arrival_timestamp_epoch: Unix epoch seconds (earlier arrival wins ties - FIFO)
    - insertion_sequence: Monotonic counter preventing dict comparison on identical timestamps
"""

from datetime import datetime
import heapq
from typing import Optional

PRIORITY_RANK = {
    "Critical": 1,
    "High": 2,
    "Moderate": 3,
    "Low": 4,
}


def parse_arrival_epoch(arrival_time: str) -> float:
    """Convert stored arrival timestamp string into epoch seconds for exact tie-breaking."""
    if not arrival_time:
        return 0.0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(arrival_time, fmt).timestamp()
        except ValueError:
            continue
    return 0.0


class PatientPriorityQueue:
    """Min-heap Priority Queue ordering patients by urgency and arrival time."""

    def __init__(self):
        self._heap: list[tuple[int, float, int, dict]] = []
        self._counter: int = 0

    def push(self, patient: dict) -> None:
        """Insert a patient into the priority queue in O(log n) time."""
        priority_label = patient.get("predicted_priority", "Low")
        rank = PRIORITY_RANK.get(priority_label, 4)
        arrival_epoch = parse_arrival_epoch(patient.get("arrival_time", ""))
        self._counter += 1
        heapq.heappush(self._heap, (rank, arrival_epoch, self._counter, dict(patient)))

    def pop(self) -> Optional[dict]:
        """Remove and return the highest-priority patient in O(log n) time."""
        if not self._heap:
            return None
        rank, _, _, patient = heapq.heappop(self._heap)
        patient["priority_rank"] = rank
        return patient

    def peek(self) -> Optional[dict]:
        """Inspect the highest-priority patient without removing in O(1) time."""
        if not self._heap:
            return None
        rank, _, _, patient = self._heap[0]
        copy = dict(patient)
        copy["priority_rank"] = rank
        return copy

    def __len__(self) -> int:
        return len(self._heap)

    def to_ordered_list(self) -> list[dict]:
        """
        Return all queued patients in strict Priority Queue dequeue order
        (highest severity first, earliest arrival time first for ties).
        Does not mutate the internal heap.
        """
        heap_copy = list(self._heap)
        ordered = []
        position = 1
        while heap_copy:
            rank, _, _, patient = heapq.heappop(heap_copy)
            item = dict(patient)
            item["priority_rank"] = rank
            item["queue_position"] = position
            ordered.append(item)
            position += 1
        return ordered

    @classmethod
    def from_patients(cls, patients: list[dict], statuses: tuple[str, ...] | None = None) -> "PatientPriorityQueue":
        """Build a Priority Queue from an iterable of patient dicts, optionally filtered by status."""
        pq = cls()
        for patient in patients:
            if statuses is None or patient.get("status") in statuses:
                pq.push(patient)
        return pq


def prioritize_patients(patients: list[dict], statuses: tuple[str, ...] | None = None) -> list[dict]:
    """Convenience helper to sort patients through the min-heap Priority Queue."""
    pq = PatientPriorityQueue.from_patients(patients, statuses=statuses)
    return pq.to_ordered_list()
