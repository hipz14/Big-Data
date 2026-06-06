"""
Real Estate Price Prediction API - Production Ready
Chỉ import các thư viện CẦN THIẾT cho inference (KHÔNG import gcsfs, pyarrow, optuna)
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from real_estate_inference import models, predict_price, prepare_row, results

app = FastAPI(title="Real Estate Price Prediction API")

# ============================================================
# CORS - Cho phép frontend gọi API từ localhost hoặc bất kỳ domain nào
# ============================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả origins (có thể thay bằng ['http://localhost:8000'] cho bảo mật hơn)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Định nghĩa cấu trúc input
# ============================================================
class PropertyInput(BaseModel):
    area_m2: float
    bedroom_count: int
    bathroom_count: int
    floor_count: int
    frontage_width: float
    property_type_group: str
    district_raw: str
    seller_type: str
    furniture_level: str
    direction: str
    car_access_type: str
    has_red_pink_book: bool
    has_security_flag: bool
    has_educated_community_flag: bool
    has_residential_area_flag: bool
    has_subdivision_flag: bool

print("✅ All artifacts loaded successfully!")


# ============================================================
# API Endpoints
# ============================================================
@app.get("/")
def root():
    return {
        "message": "Real Estate Price Prediction API",
        "status": "ready",
        "models_loaded": list(models.keys())
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(property: PropertyInput):
    try:
        input_dict = property.model_dump()
        return predict_price(input_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Run with: uvicorn app:app --host 0.0.0.0 --port 8080
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
