"""Shared OpenDART endpoint and collection stop signal."""

BASE = "https://opendart.fss.or.kr/api/"


class StopFetch(Exception):
    """Pause collection while preserving its completed work."""
