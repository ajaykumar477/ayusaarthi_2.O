"""Local development entry point. For Render, use uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT."""
import os
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8080")),
        reload=os.getenv("APP_ENV", "development").lower() != "production",
    )
