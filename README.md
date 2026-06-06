# 🏠 Hệ thống Dự đoán Giá Bất động sản Hà Nội

Hệ thống Machine Learning dự đoán giá bất động sản tại Hà Nội sử dụng Ensemble Model (LightGBM + XGBoost + CatBoost).

## 📋 Mục lục

- [Tính năng](#tính-năng)
- [Công nghệ sử dụng](#công-nghệ-sử-dụng)
- [Cài đặt](#cài-đặt)
- [Chạy ứng dụng](#chạy-ứng-dụng)
- [API Documentation](#api-documentation)
- [Frontend](#frontend)
- [Deploy lên Google Cloud](#deploy-lên-google-cloud)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Kết quả Model](#kết-quả-model)

## 🚀 Tính năng

- **Dự đoán giá BĐS**: Dự đoán giá bất động sản dựa trên 15 đặc trưng
- **Ensemble Model**: Kết hợp 3 model mạnh nhất (LightGBM, XGBoost, CatBoost)
- **RESTful API**: API chuẩn với FastAPI, hỗ trợ CORS
- **Frontend UI**: Giao diện web thân thiện, dễ sử dụng
- **Docker support**: Đóng gói container dễ dàng deploy

## 🛠 Công nghệ sử dụng

### Backend
- **Python 3.10+**
- **FastAPI** - Web framework
- **Uvicorn** - ASGI server
- **Scikit-learn** - Machine learning library
- **LightGBM, XGBoost, CatBoost** - Gradient boosting models
- **Pandas, NumPy** - Data manipulation

### Frontend
- **HTML5, CSS3, JavaScript** - Vanilla JS
- **Fetch API** - Gọi API

### DevOps
- **Docker** - Containerization
- **Google Cloud Build** - CI/CD
- **Google Cloud Run** - Serverless deployment

## 📦 Cài đặt

### Yêu cầu hệ thống
- Python 3.10 trở lên
- pip (Python package manager)
- Git

### Các bước cài đặt

1. **Clone repository:**
```bash
git clone <repository-url>
cd Big-data
```

2. **Tạo virtual environment (khuyến khích):**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

3. **Cài đặt dependencies:**
```bash
pip install -r requirements.txt
```

**Lưu ý:** Nếu gặp lỗi với Python 3.14+, hãy dùng phiên bản mới hơn của các package:
```bash
pip install --upgrade scikit-learn lightgbm xgboost catboost pandas numpy
```

4. **Kiểm tra cài đặt:**
```bash
python -c "import fastapi, sklearn, xgboost, lightgbm, catboost; print('✅ All packages installed successfully!')"
```

## 🏃 Chạy ứng dụng

### Chạy Backend API

```bash
# Chạy với uvicorn
python -m uvicorn app:app --host 0.0.0.0 --port 8080 --reload

# Hoặc chạy trực tiếp
python app.py
```

API sẽ chạy tại: **http://localhost:8080** hoặc bấm trực tiếp vào file index.html

### Truy cập API Documentation

Mở trình duyệt và truy cập:
- **Swagger UI:** http://localhost:8080/docs
- **ReDoc:** http://localhost:8080/redoc
- **Health check:** http://localhost:8080/health

### Chạy Frontend

1. **Mở file `index.html`** trực tiếp trong trình duyệt (double-click)
2. **Hoặc dùng extension Live Server** trong VS Code

**Lưu ý quan trọng:** Trong file `index.html`, sửa dòng 160 thành:
```javascript
const API_URL = 'http://localhost:8080';  // Dùng API local
```

### Visualize với Streamlit

```bash
streamlit run streamlit_app.py
```

Mở trình duyệt tại `http://localhost:8501`. Dashboard gồm 4 trang:

| Trang | Nội dung |
|-------|----------|
| **Dự đoán** | Form nhập căn, giá tổ hợp, so sánh model |
| **Phân tích kịch bản** | Đường cong giá theo diện tích, so sánh quận (sau khi áp dụng) |
| **Giải thích** | Mức độ quan trọng đặc trưng, biểu đồ tích lũy SHAP |
| **Chất lượng model** | R², MAPE, MAE trên tập test, so sánh từng model |

**Artifacts cho viz** (sidebar hiển thị trạng thái):

```bash
# Chỉ cập nhật metric tổ hợp (cần model + test_eval_subset.npz)
python scripts/refresh_viz_artifacts.py

# Train full pipeline (cần GCS)
python scripts/build_viz_artifacts.py
```

## 📚 API Documentation

### Endpoints

#### 1. Root Endpoint
```
GET /
```
**Response:**
```json
{
  "message": "Real Estate Price Prediction API",
  "status": "ready",
  "models_loaded": ["lgb", "xgb", "cat"]
}
```

#### 2. Health Check
```
GET /health
```
**Response:**
```json
{
  "status": "healthy"
}
```

#### 3. Predict (Dự đoán giá)
```
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "area_m2": 50,
  "bedroom_count": 2,
  "bathroom_count": 1,
  "floor_count": 5,
  "frontage_width": 4,
  "property_type_group": "Chung cư",
  "district_raw": "Cầu Giấy",
  "seller_type": "Chính chủ",
  "furniture_level": "Đầy đủ",
  "direction": "Đông Nam",
  "car_access_type": "Hẻm",
  "has_red_pink_book": true,
  "has_security_flag": false,
  "has_educated_community_flag": false,
  "has_residential_area_flag": false,
  "has_subdivision_flag": false
}
```

**Response:**
```json
{
  "predicted_price_vnd": 5301302401,
  "price_range": {
    "low": 4048021494,
    "high": 6602629695
  },
  "model_predictions": {
    "lightgbm": 4048021494,
    "xgboost": 5275187712,
    "catboost": 6602629695
  }
}
```

### Giải thích Response

- **predicted_price_vnd**: Giá dự đoán cuối cùng (weighted ensemble)
- **price_range**: Khoảng giá từ thấp nhất đến cao nhất trong 3 model
- **model_predictions**: Dự đoán riêng của từng model

## 🖥 Frontend

### Sử dụng Frontend

1. Mở file `index.html` trong trình duyệt
2. Điền đầy đủ thông tin bất động sản
3. Click **"🔮 Dự đoán giá"**
4. Xem kết quả hiển thị

### Các trường thông tin

| Trường | Mô tả | Ví dụ |
|--------|-------|-------|
| Diện tích | Diện tích (m²) | 50 |
| Số phòng ngủ | Số phòng ngủ | 2 |
| Số phòng tắm | Số phòng tắm | 1 |
| Số tầng | Số tầng của nhà | 5 |
| Mặt tiền | Chiều rộng mặt tiền (m) | 4 |
| Loại BĐS | Chung cư/Nhà mặt phố/Đất/Biệt thự | Chung cư |
| Quận | Quận/Huyện | Cầu Giấy |
| Loại người bán | Chính chủ/Chủ đầu tư/Môi giới | Chính chủ |
| Nội thất | Đầy đủ/Cơ bản/Trống/Không rõ | Đầy đủ |
| Hướng | Hướng nhà | Đông Nam |
| Lối vào ô tô | Hẻm/Mặt phố/Không có | Hẻm |
| Sổ đỏ/hồng | Có sổ đỏ/sổ hồng | ✓ |
| An ninh | Khu vực an ninh | ✓ |
| Khu tri thức | Khu vực có nhiều trí thức | ☐ |
| Khu dân cư | Khu dân cư hiện hữu | ✓ |
| Phân lô | Đất đã phân lô | ☐ |

## 🐳 Docker

### Build Docker Image

```bash
# Build image
docker build -t real-estate-api .

# Hoặc dùng Google Cloud Build
gcloud builds submit --tag gcr.io/bigdata-subject/real-estate-api
```

### Run Docker Container

```bash
# Chạy container local
docker run -p 8080:8080 real-estate-api

# Hoặc pull từ Google Container Registry
docker pull gcr.io/bigdata-subject/real-estate-api
docker run -p 8080:8080 gcr.io/bigdata-subject/real-estate-api
```

## ☁ Deploy lên Google Cloud

### Yêu cầu
- Google Cloud SDK đã cài đặt
- Project Google Cloud đã được tạo
- Cloud Build API đã được kích hoạt

### Các bước deploy

1. **Login vào Google Cloud:**
```bash
gcloud auth login
gcloud config set project bigdata-subject
```

2. **Build và push image:**
```bash
gcloud builds submit --tag gcr.io/bigdata-subject/real-estate-api
```

3. **Deploy lên Cloud Run:**
```bash
gcloud run deploy real-estate-api \
  --image gcr.io/bigdata-subject/real-estate-api \
  --platform managed \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 10 \
  --concurrency 80
```

4. **Lấy URL service:**
```bash
gcloud run services describe real-estate-api --platform managed --region asia-southeast1 --format 'value(status.url)'
```

5. **Cập nhật frontend:** Sửa `index.html` dòng 160:
```javascript
const API_URL = 'https://real-estate-api-368343147877.asia-southeast1.run.app';
```

## 📁 Cấu trúc dự án

```
Big-data/
├── app.py                          # FastAPI application
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker configuration
├── index.html                      # Frontend UI
├── real_estate_pipeline.py         # Training pipeline
├── models/                         # Trained models & artifacts
│   ├── model_global_lgb.pkl       # LightGBM model
│   ├── model_global_xgb.json      # XGBoost model
│   ├── model_global_cat.pkl       # CatBoost model
│   ├── label_encoders.pkl         # Label encoders
│   ├── features_list.json         # Feature names
│   ├── inference_mappings.json    # Mapping dictionaries
│   ├── results_summary.json       # Model performance metrics
│   └── test_eval_subset.npz       # Tập test phụ cho metric tổ hợp
├── streamlit_app.py               # Entry dashboard Streamlit
├── streamlit_viz/                 # Charts, theme, metrics, SHAP
├── pages/                         # 4 trang navigation Streamlit
└── README.md                       # This file
```

## 📊 Kết quả Model

### Model Performance (tập test)

| Model | R² (test) | MAPE (test) |
|-------|-----------|-------------|
| LightGBM | ~0.83 | ~24% |
| XGBoost | ~0.82 | ~23% |
| CatBoost | ~0.81 | ~23% |
| **Tổ hợp** | **~0.82** | **~23%** |

*Giá trị chính xác nằm trong `models/results_summary.json` sau mỗi lần train.*

### Features (15 đặc trưng)

1. **area_m2** - Diện tích (m²)
2. **bedroom_count** - Số phòng ngủ
3. **bathroom_count** - Số phòng tắm
4. **floor_count** - Số tầng
5. **frontage_width** - Mặt tiền (m)
6. **property_type_group** - Loại BĐS (encoded)
7. **district_raw** - Quận (encoded)
8. **seller_type** - Loại người bán (encoded)
9. **furniture_level** - Nội thất (encoded)
10. **direction** - Hướng (encoded)
11. **car_access_type** - Lối vào ô tô (encoded)
12. **has_red_pink_book** - Có sổ đỏ
13. **has_security_flag** - An ninh
14. **has_educated_community_flag** - Khu tri thức
15. **has_residential_area_flag** - Khu dân cư
16. **has_subdivision_flag** - Phân lô

### Engineered Features

- **district_tier** - Phân loại quận (inner/middle/outer)
- **district_price_rank** - Thứ hạng giá quận
- **district_median_price** - Giá trung vị quận
- **district_type_median_price** - Giá trung vị theo loại BĐS và quận
- **price_per_segment_median** - Tỷ lệ giá theo segment
- **area_x_floor** - Tương tác diện tích × số tầng
- **area_x_frontage** - Tương tác diện tích × mặt tiền
- **bedroom_per_floor** - Phòng ngủ trên mỗi tầng

## ⚠️ Lưu ý quan trọng

### Khi chạy local

1. **Python version**: Khuyến khích dùng Python 3.10-3.12. Python 3.14+ có thể cần update packages.

2. **Virtual environment**: Luôn sử dụng virtual environment để tránh xung đột dependencies.

3. **Frontend values**: Đảm bảo frontend gửi đúng giá trị tiếng Việt (đã được sửa trong `index.html`).

4. **API URL**: 
   - Local: `http://localhost:8080`
   - Cloud: `https://real-estate-api-368343147877.asia-southeast1.run.app`

### Khi deploy

1. **Memory**: Model cần tối thiểu 2GB RAM
2. **Cold start**: Set `--min-instances 0` để tiết kiệm chi phí
3. **Concurrency**: Điều chỉnh `--concurrency` dựa trên load thực tế
