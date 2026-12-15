"""Discrete simulation clock."""
from __future__ import annotations

from dataclasses import dataclass

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")  # by weekday()


def weekday(day: int) -> int:
    """Weekday (0=Monday) of 1-based simulation day; day 1 is Monday."""
    return (day - 1) % 7


@dataclass(frozen=True)
class Clock:
    ticks_per_day: int = 8
    start_hour: int = 7
    tick_minutes: int = 120

    def __post_init__(self) -> None:
        if self.ticks_per_day < 1:
            raise ValueError(f"ticks_per_day must be >= 1, got {self.ticks_per_day}")

    def day(self, tick: int) -> int:
        return tick // self.ticks_per_day + 1

    def tick_of_day(self, tick: int) -> int:
        return tick % self.ticks_per_day

    def time_str(self, tick: int) -> str:
        minutes = self.start_hour * 60 + self.tick_of_day(tick) * self.tick_minutes
        minutes %= 24 * 60
        return f"Day {self.day(tick)}, {minutes // 60:02d}:{minutes % 60:02d}"

    def tick_for(self, day: int, tick_of_day: int) -> int:
        return (day - 1) * self.ticks_per_day + tick_of_day
