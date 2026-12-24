"""Pydantic request/response schemas."""
from typing import Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str


class ModelsResponse(BaseModel):
    models: list[str]
    details: dict[str, dict]


class SegmentRequest(BaseModel):
    customer_id: Optional[int] = None
    recency: Optional[float] = None
    frequency: Optional[float] = None
    monetary: Optional[float] = None


class SegmentResponse(BaseModel):
    customer_id: Optional[int]
    cluster: int
    business_label: str


class ChurnRequest(BaseModel):
    recency: float
    tenure_days: float
    frequency: float
    monetary: float
    n_distinct_products: float
    n_distinct_countries: float
    n_lines: float
    n_invoices: float
    avg_items_per_invoice: float
    avg_days_between: float
    std_days_between: float
    weekend_ratio: float
    n_active_months: float


class ChurnResponse(BaseModel):
    probability: float
    threshold: float
    is_churned: bool


class RecommendResponse(BaseModel):
    customer_id: int
    model_name: str
    recommendations: list[str]


class ForecastResponse(BaseModel):
    target: str
    dates: list[str]
    values: list[float]
