"""API Exception Handlers and Request Middleware for structured JSON errors."""

import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def setup_exception_handlers(app: FastAPI) -> None:
    """Register custom exception handlers returning structured error JSON payloads."""

    @app.exception_handler(ValueError)
    def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "error_code": "INVALID_INPUT_VALUE",
                "message": str(exc),
                "timestamp": time.time(),
            },
        )

    @app.exception_handler(Exception)
    def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected server error occurred.",
                "details": str(exc),
                "timestamp": time.time(),
            },
        )
