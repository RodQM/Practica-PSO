import json
from sqlalchemy.orm import Session
from .models import OptimizationRun

def create_run(db: Session, data: dict, method: str):
    run = OptimizationRun(
        method=method,
        success="true" if data["success"] else "false",
        message=data["message"],
        iterations=data["iterations"],
        fx=data["fx"],
        x_json=json.dumps(data["x"]),
        max_constraint_violation=data["max_constraint_violation"]
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run

def list_runs(db: Session, limit: int = 50):
    return db.query(OptimizationRun).order_by(OptimizationRun.id.desc()).limit(limit).all()

def get_run(db: Session, run_id: int):
    return db.query(OptimizationRun).filter(OptimizationRun.id == run_id).first()
