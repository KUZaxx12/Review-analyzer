from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Customer Review & Complaint Analyzer")
@app.get("/")
def serve_dashboard():
    return FileResponse("index.html")

# Reads GEMINI_API_KEY from your terminal environment
client = genai.Client()

class ReviewInput(BaseModel):
    brand_name: str
    reviews_text: str

class ComplaintCluster(BaseModel):
    issue: str
    frequency_estimate: str
    sample_quote: str
    severity: str  # High / Medium / Low

class SentimentBreakdown(BaseModel):
    positive_percent: int
    neutral_percent: int
    negative_percent: int

class AnalysisReport(BaseModel):
    brand_name: str
    executive_summary: str
    sentiment: SentimentBreakdown
    top_complaints: List[ComplaintCluster]
    top_strengths: List[str]
    business_recommendations: List[str]

PROMPT_TEMPLATE = """
You are a senior business analyst and brand consultant.
Analyze the following customer reviews for the brand/product "{brand_name}".

Provide:
1. A concise 2-sentence executive summary of how customers feel.
2. Estimated sentiment percentages (positive_percent + neutral_percent + negative_percent must equal 100).
3. Top 3 recurring complaints (with issue name, rough frequency like "4 out of 10 reviews", a short exact quote, and severity: High/Medium/Low).
4. Top 3 strengths customers love.
5. 3 specific, actionable business recommendations for the marketing, product, or operations team.

Customer Reviews:
{reviews_text}
"""

@app.post("/analyze-reviews", response_model=AnalysisReport)
async def analyze_reviews(data: ReviewInput):
    if not data.reviews_text.strip():
        raise HTTPException(status_code=400, detail="Please paste at least one review.")

    prompt = PROMPT_TEMPLATE.format(
        brand_name=data.brand_name,
        reviews_text=data.reviews_text
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AnalysisReport,
                temperature=0.3,
            ),
        )
        return AnalysisReport.model_validate_json(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    