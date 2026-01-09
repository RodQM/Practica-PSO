from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class RunCreate(BaseModel):
    x0: Optional[List[float]] = None  # punto inicial opcional
    method: str = "SLSQP"
    maxiter: int = 500

class RunOut(BaseModel):
    id: int
    created_at: datetime
    method: str
    success: str
    message: str
    iterations: int
    fx: Optional[float]
    x: List[float]
    max_constraint_violation: float

    class Config:
        from_attributes = True
