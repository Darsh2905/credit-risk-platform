"""
FastAPI Application Entry Point.
"""

from fastapi import FastAPI
from app.db.database import init_db
from app.api.routes import router

# Initialize the app
app = FastAPI(
    title="Credit Risk Intelligence Platform",
    description=(
        "Production ML system for predicting borrower default risk, "
        "generating interpretable risk scores, and simulating expected loss."
    ),
    version="1.0.0",
)

# Create database tables on startup
@app.on_event("startup")
def startup():
    init_db()

# Register routes
app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "name": "Credit Risk Intelligence Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }