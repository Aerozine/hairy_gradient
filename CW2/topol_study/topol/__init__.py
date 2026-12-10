"""Feature: write the TOPOL jobs and run them (parallel, invisible, with progress bars)."""
from .job import write_job
from .runner import run_cases

__all__ = ["write_job", "run_cases"]
