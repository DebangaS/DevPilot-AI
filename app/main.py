
from fastapi import FastAPI, HTTPException
from google.genai.errors import APIError
from pydantic import BaseModel

from app.agent.agent import ask_agent

app = FastAPI(title="DevPilot AI")


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {"message": "DevPilot AI is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        return {"response": ask_agent(request.message)}
    except APIError as error:
        raise HTTPException(
            status_code=500,
            detail="AI request failed. Check server logs."
        ) from error
