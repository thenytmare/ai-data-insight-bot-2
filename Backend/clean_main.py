# clean_main.py
import warnings
warnings.filterwarnings('ignore')

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI Data Insight Bot")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "🚀 Server is working!"}

@app.get("/test")
async def test():
    return {"status": "success", "message": "API is responding"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "AI Data Insight Bot"}

if __name__ == "__main__":
    import uvicorn
    print("✅ Starting clean server on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)