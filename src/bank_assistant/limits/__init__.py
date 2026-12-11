"""Shared limits: per-user rate limiting and one-turn-at-a-time conversation locks (ADR 010).

Each has an in-process implementation (tests, a single API process) and a Redis one, so the
limits hold across every replica of the API.
"""
