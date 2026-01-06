import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import uvicorn
import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.core.config import settings
from dotenv import load_dotenv


load_dotenv()

app = FastAPI(title=settings.PROJECT_NAME)

os.makedirs(settings.STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=settings.STATIC_DIR), name="static")

app.include_router(router, prefix="/api")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)