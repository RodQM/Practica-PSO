from sqlalchemy import Column, Integer, Float, String, DateTime, Text
from datetime import datetime
from .db import Base

class OptimizationRun(Base):
    __tablename__ = "optimization_runs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    method = Column(String, default="SLSQP")
    success = Column(String, default="false")  # "true"/"false" para simple
    message = Column(Text, default="")
    iterations = Column(Integer, default=0)

    fx = Column(Float, nullable=True)

    # guardamos x como JSON string
    x_json = Column(Text, default="[]")

    # chequeo constraints
    max_constraint_violation = Column(Float, default=0.0)
