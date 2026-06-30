from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, JSON, Float
from sqlalchemy.sql import func
from backend.core.database import Base

class Dataset(Base):
    __tablename__ = "datasets"
    
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    file_name = Column(String)
    row_count = Column(Integer)
    column_count = Column(Integer)
    data_profile = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())