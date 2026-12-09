from __future__ import annotations
import heapq
import random


class Counter(dict):
    def __getitem__(self, key):
        return dict.get(self, key, 0.0)

    def increment_all(self, keys, count):
        for key in keys:
            self[key] += count

    def arg_max(self):
        if not self:
            return None
        best_key, best_value = None, float("-inf")
        for key, value in self.items():
            if value > best_value:
                best_key, best_value = key, value
        return best_key

    def total_count(self):
        return sum(self.values())

    def normalize(self):
        total = float(self.total_count())
        if total == 0:
            return
        for key in list(self.keys()):
            self[key] /= total

    def copy(self):
        result = Counter()
        for key, value in self.items():
            result[key] = value
        return result


def flip_coin(probability: float) -> bool:
    return random.random() < probability


class PriorityQueue:
    def __init__(self):
        self.heap = []
        self.best_priorities = {}
        self.count = 0

    def push(self, item, priority):
        self.best_priorities[item] = priority
        heapq.heappush(self.heap, (priority, self.count, item))
        self.count += 1

    def update(self, item, priority):
        old_priority = self.best_priorities.get(item)
        if old_priority is None or priority < old_priority:
            self.push(item, priority)

    def pop(self):
        while self.heap:
            priority, _, item = heapq.heappop(self.heap)
            if self.best_priorities.get(item) == priority:
                del self.best_priorities[item]
                return item
        raise Exception("pop from empty PriorityQueue")

    def is_empty(self):
        while self.heap and self.best_priorities.get(self.heap[0][2]) != self.heap[0][0]:
            heapq.heappop(self.heap)
        return not self.heap
