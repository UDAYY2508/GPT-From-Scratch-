from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from app.inference import MiniGPTInference



# Initialize FastAPI
app = FastAPI(
    title="MiniGPT API",
    description="A character-level GPT-style language model trained from scratch.",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model once when the application starts
generator = MiniGPTInference()


# Define the incoming request structure
class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=200, ge=1, le=500)


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "MiniGPT API is running"
    }


# Text generation endpoint
@app.post("/generate")
def generate(request: GenerateRequest):

    try:
        generated_text = generator.generate_text(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens
        )

        return {
            "generated_text": generated_text
        }

    except KeyError:
        raise HTTPException(
            status_code=400,
            detail="Prompt contains characters outside the model vocabulary."
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )