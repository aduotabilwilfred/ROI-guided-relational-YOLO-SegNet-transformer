import os
import uvicorn

if __name__ == "__main__":
    # One process owns one model. Reload/multiple workers duplicate model memory.
    uvicorn.run("api.main:app", host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "8000")), workers=1, reload=False)
