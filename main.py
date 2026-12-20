import os
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI(title="Customer Review & Complaint Analyzer")
from fastapi.staticfiles import StaticFiles

app.mount("/static", StaticFiles(directory="static"), name="static")

# Reads GEMINI_API_KEY from Render Environment Variables (or your terminal)
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None


class ReviewRequest(BaseModel):
    brand_name: str = Field(..., description="Name of the brand or product")
    reviews_text: str = Field(..., description="Raw customer reviews text")


class ComplaintAction(BaseModel):
    issue: str = Field(..., description="Short title of the recurring complaint")
    severity: str = Field(..., description="High, Medium, or Low")
    frequency: str = Field(..., description="Approximate count or % of reviews mentioning this")
    sample_quote: str = Field(..., description="One short representative customer quote")
    top_fix_idea: str = Field(..., description="The single best high-impact idea to fix this issue")


class NeutralOpportunity(BaseModel):
    theme: str = Field(..., description="What felt average or 'just okay'")
    upgrade_idea: str = Field(..., description="A small, practical tweak to turn this into a 5-star review")


class PositiveHighlight(BaseModel):
    strength: str = Field(..., description="What customers loved most")
    sample_quote: str = Field(..., description="Short positive quote from the reviews")
    amplify_idea: str = Field(..., description="How marketing/product teams can double down on this")


class AnalysisResponse(BaseModel):
    executive_summary: str
    positive_percent: int
    neutral_percent: int
    negative_percent: int
    negative_fixes: List[ComplaintAction] = Field(
        ..., description="Ranked from most urgent/highest impact to lowest"
    )
    neutral_opportunities: List[NeutralOpportunity]
    positive_highlights: List[PositiveHighlight]


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.post("/analyze", response_model=AnalysisResponse)
def analyze_reviews(data: ReviewRequest):
    if not client:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set in environment variables.",
        )

    prompt = f"""
You are a senior B2B Product & Customer Experience Analyst preparing an executive review report for **{data.brand_name}**.

Analyze the following customer reviews and return a structured JSON report:
1. **executive_summary**: A crisp 2-3 sentence summary of overall brand perception and the single biggest priority.
2. **positive_percent**, **neutral_percent**, **negative_percent**: Whole integers that add up to 100.
3. **negative_fixes**: Cluster the recurring complaints and rank the **highest-impact fixes at the very top**. For each complaint, give a practical, specific `top_fix_idea`.
4. **neutral_opportunities**: Identify themes where buyers felt "okay" or pointed out minor downsides, and suggest small `upgrade_idea` tweaks to turn them into 5-star reviews.
5. **positive_highlights**: Capture the top reasons customers love the product, with a short quote and an `amplify_idea` for marketing/retention teams.

Customer Reviews:
{data.reviews_text}
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AnalysisResponse,
                temperature=0.3,
            ),
        )
        return AnalysisResponse.model_validate_json(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    