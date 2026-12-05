"""Small, explicit failure contract; operational errors are not edit evidence."""
from __future__ import annotations

from typing import Any


class ToolFailure(RuntimeError):
    def __init__(self, message: str, *, stage: str, next_action: str,
                 stop_run: bool = False, **details: Any):
        super().__init__(message)
        self.data = {"failure_stage": stage, "next_action": next_action,
                     "stop_run": stop_run, **details}


class ApiTimeoutExhausted(ToolFailure):
    def __init__(self, endpoint: str):
        super().__init__(
            f"API_TIMEOUT_EXHAUSTED: {endpoint} timed out on all 3 identical attempts. "
            "Stopped; do not change the prompt, target, or editing strategy.",
            stage="api_timeout", next_action="report_and_stop", stop_run=True,
            attempts=3, endpoint=endpoint,
        )


class ApiUpstreamExhausted(ToolFailure):
    def __init__(self, endpoint: str):
        super().__init__(f'API_UPSTREAM_EXHAUSTED: {endpoint} was temporarily unavailable on all 3 identical attempts.',
                         stage='api_unavailable', next_action='report_and_stop', stop_run=True,
                         attempts=3, endpoint=endpoint)


class RuntimeInfrastructureError(ToolFailure):
    def __init__(self, message: str, **details: Any):
        super().__init__(
            'RUNTIME_INFRASTRUCTURE_ERROR: ' + message +
            ' Repair the runtime and retry the same request; this is not evidence '
            'of a functional tool gap. Do not change the editing strategy or tool implementation.',
            stage='runtime_environment', next_action='repair_runtime_and_retry_same_request',
            stop_run=True, **details)


