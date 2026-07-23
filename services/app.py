"""FastAPI Application Entry Point for Enterprise BI Platform REST API Services."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


from services.middleware import setup_exception_handlers
from services.routers.analytics import router as analytics_router
from services.routers.forecasting import router as forecasting_router


def create_fastapi_app() -> FastAPI:
    """Instantiate and configure the Enterprise Statistical BI REST API application."""
    app = FastAPI(
        title="Enterprise Statistical BI Platform API",
        description="RESTful API services for Statistical Analytics, A/B Testing, Forecasting, and Real-Time Metrics.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Enable CORS for dashboard interop
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Setup Exception Handlers
    setup_exception_handlers(app)

    # Include API Routers
    app.include_router(analytics_router)
    app.include_router(forecasting_router)

    @app.get("/health", tags=["Health"])
    def health_check() -> dict[str, str]:
        """API Health Check Endpoint."""
        return {"status": "HEALTHY", "version": "1.0.0"}

    return app


app = create_fastapi_app()
