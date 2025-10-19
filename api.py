from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import spacy
import os

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("❌ Run: python -m spacy download en_core_web_sm")
    raise

# Load trained models
try:
    broad_clf = joblib.load("broad_classifier.pkl")
    admin_clf = joblib.load("admin_classifier.pkl")
    tech_clf = joblib.load("tech_classifier.pkl")
    print("✅ All 3 models loaded successfully")
except FileNotFoundError as e:
    print(f"❌ Model files not found: {e}")
    print("Please train models first: python model3.py")
    raise

app = FastAPI(
    title="NMIMS Grievance Classifier API",
    version="2.0",
    description="Hierarchical ML classification for NMIMS grievances"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Department name → Lovable app code mapping
DEPT_CODE_MAP = {
    # Admin Services (from your CSV)
    "Academics / Program Office": "ACAD_OFFICE",
    "Examination Cell": "EXAMS",
    "Registrar / Administration": "ACAD_OFFICE",
    "Dean's Office": "ACAD_OFFICE",
    "Accounts / Fees Department": "FEES",
    "Scholarship & Financial Aid Office": "FEES",
    "Library": "LIB",
    "IT Support / LMS (Blackboard / Portal Issues)": "IT_SUPPORT",
    "Hostel Office": "HOSTEL",
    "Mess Committee": "CANTEEN",
    "Security Office / ID Card Cell": "SECURITY",
    "Placement Cell / Corporate Relations": "PLACEMENT",
    "Internship & Industry Projects Office": "INTERNSHIPS",
    "NSS / Social Service Cell": "CULTURAL",
    "Sports Complex / Gymkhana": "SPORTS",
    "Cultural Committee (Sattva, intra-college fests, events)": "CULTURAL",
    "Clubs & Chapters (IEEE, CSI, I-Cell, etc.)": "CULTURAL",
    "Student Council (MPSTME)": "STU_COUNCIL",
    "Health Center / Medical Services": "INFRA",
    "Counseling & Wellness Center": "INFRA",
    "Transport Office (Bus/Travel)": "TRANSPORT",
    
    # Tech Departments (from your CSV)
    "AI & Data Science Department": "AIDS",
    "Computer Engineering Department": "CSE",
    "Computer Science & Business Systems": "CSE",
    "IT Engineering Department": "IT_ENG",
    "Electronics & Telecommunication Department": "EXTC",
    "Mechanical Engineering Department": "MECH",
    "Mechatronics Department": "MECH",
    "Civil Department": "CIVIL",
    "Chemical Engineering Department": "CHEM",
    "Lab Technicians (Tech Departments)": "LABS",
    
    # Fallback
    "General Inquiry": "ACAD_OFFICE"
}

def preprocess_text(text: str) -> str:
    """Preprocess text using spaCy (matches training preprocessing)"""
    doc = nlp(text.lower())
    tokens = [
        tok.lemma_
        for tok in doc
        if not tok.is_stop and not tok.is_punct and tok.is_alpha
    ]
    return " ".join(tokens)

def predict_department(query: str) -> tuple[str, float]:
    """Hierarchical prediction with confidence calculation"""
    processed = preprocess_text(query)
    
    # Step 1: Broad classification (Admin vs Tech)
    broad_pred = broad_clf.predict([processed])[0]
    
    # Step 2: Subclassification based on broad category
    if broad_pred == "Admin_Services":
        dept_name = admin_clf.predict([processed])[0]
        try:
            # Get decision scores for confidence
            scores = admin_clf.decision_function([processed])[0]
            max_score = scores.max()
            confidence = min(0.95, max(0.60, 1 / (1 + abs(scores.min() - max_score))))
        except:
            confidence = 0.75
    else:  # Tech_Departments
        dept_name = tech_clf.predict([processed])[0]
        try:
            scores = tech_clf.decision_function([processed])[0]
            max_score = scores.max()
            confidence = min(0.95, max(0.60, 1 / (1 + abs(scores.min() - max_score))))
        except:
            confidence = 0.75
    
    # Step 3: Map department name to Lovable app code
    dept_code = DEPT_CODE_MAP.get(dept_name, "ACAD_OFFICE")
    
    return dept_code, float(confidence)

class ClassifyRequest(BaseModel):
    title: str
    body: str

class ClassifyResponse(BaseModel):
    predicted_category: str
    confidence: float

@app.get("/")
def root():
    return {
        "service": "NMIMS Grievance Classifier API",
        "version": "2.0",
        "model": "Hierarchical SVM (Broad → Admin/Tech)",
        "dataset_size": "6,411 samples",
        "endpoints": {
            "/classify": "POST - Classify grievance",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": True,
        "models": ["broad_classifier", "admin_classifier", "tech_classifier"]
    }

@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    """
    Classify a grievance into a department code
    
    Args:
        title: Ticket title
        body: Ticket description
    
    Returns:
        predicted_category: Department code (e.g., 'EXAMS', 'IT_SUPPORT')
        confidence: Confidence score (0-1)
    """
    try:
        # Combine title and body
        full_query = f"{request.title}. {request.body}"
        
        # Get prediction
        dept_code, confidence = predict_department(full_query)
        
        return ClassifyResponse(
            predicted_category=dept_code,
            confidence=round(confidence, 2)
        )
    except Exception as e:
        print(f"❌ Classification error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"🚀 Starting server on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
