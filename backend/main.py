from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.core.database import engine, Base
from backend.core.config import settings

# Create tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AutoML Agent API",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "AutoML Agent API", "status": "running"}

@app.get("/health")
async def health():
    return {"status": "healthy"}