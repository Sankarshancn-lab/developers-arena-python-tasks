"""Expose the churn prediction service through a validated REST API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.predict import (
    load_explanation_reference,
    load_model_bundle,
    predict_customer,
    rank_customers,
)


class CustomerRequest(BaseModel):
    """Validate individual customer prediction requests."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    Tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    Contract: str = Field(min_length=1, max_length=100)
    PaymentMethod: str = Field(min_length=1, max_length=100)
    PaperlessBilling: str = Field(min_length=1, max_length=100)


class IdentifiedCustomer(CustomerRequest):
    """Include a customer identifier for batch ranking."""

    CustomerID: str = Field(
        min_length=1,
        max_length=100,
    )


class RankingRequest(BaseModel):
    """Validate a batch ranking request."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    customers: list[IdentifiedCustomer] = Field(
        min_length=1,
        max_length=1000,
    )

    contact_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class PredictionDriver(BaseModel):
    """Describe an individual model sensitivity result."""

    feature: str
    customer_value: str | int | float
    reference_value: str | int | float
    reference_score: float
    score_difference: float


class PredictionResponse(BaseModel):
    """Describe the validated individual prediction response."""

    churn_probability: float
    probability_calibrated: bool
    predicted_churn: Literal[0, 1]
    risk_band: Literal["Low", "Medium", "High"]
    classification_threshold: float
    drivers: list[PredictionDriver]
    input_warnings: list[str]
    explanation_method: str
    explanation_limitation: str


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load model artifacts once when the service starts."""
    pipeline, metadata = load_model_bundle()

    reference = load_explanation_reference(metadata)

    application.state.pipeline = pipeline
    application.state.metadata = metadata
    application.state.reference = reference

    yield


app = FastAPI(
    title="Customer Churn Risk and Retention Intelligence API",
    description=(
        "Academic customer churn prediction and retention "
        "prioritization prototype. Model scores are uncalibrated "
        "and real-world predictive performance is unverified."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    """Return API identification and documentation links."""
    return {
        "service": "Customer Churn Intelligence API",
        "version": "1.0.0",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Confirm that the model service is available."""
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_id": request.app.state.metadata[
            "candidate_id"
        ],
    }


@app.get("/model-info")
def model_info(request: Request) -> dict[str, Any]:
    """Return relevant model configuration and limitations."""
    metadata = request.app.state.metadata

    return {
        "model_id": metadata["candidate_id"],
        "model_family": metadata["model_family"],
        "features": metadata["features"],
        "training_rows": metadata["training_rows"],
        "classification_threshold": metadata["threshold"],
        "probabilities_calibrated": metadata[
            "probabilities_calibrated"
        ],
        "limitations": metadata["limitations"],
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    payload: CustomerRequest,
    request: Request,
) -> dict[str, Any]:
    """Generate a validated individual customer prediction."""
    state = request.app.state

    try:
        return predict_customer(
            payload.model_dump(),
            state.pipeline,
            state.metadata,
            state.reference,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


@app.post("/rank")
def rank(
    payload: RankingRequest,
    request: Request,
) -> dict[str, Any]:
    """Rank customer records using the shared prediction service."""
    state = request.app.state

    data = pd.DataFrame(
        [
            customer.model_dump()
            for customer in payload.customers
        ]
    )

    try:
        ranked = rank_customers(
            data,
            state.pipeline,
            state.metadata,
            state.reference,
            contact_threshold=payload.contact_threshold,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    contact_threshold = (
        state.metadata["threshold"]
        if payload.contact_threshold is None
        else payload.contact_threshold
    )

    return {
        "customer_count": len(ranked),
        "classification_threshold": state.metadata["threshold"],
        "contact_threshold": contact_threshold,
        "probabilities_calibrated": False,
        "customers": ranked.to_dict(orient="records"),
    }