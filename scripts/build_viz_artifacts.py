"""Train full pipeline và tạo toàn bộ artifacts viz (scatter, ensemble, test subset).

Cần GCS credentials và dữ liệu nguồn. Chỉ cập nhật metric tổ hợp (không retrain):
    python scripts/refresh_viz_artifacts.py
"""

from real_estate_pipeline import train_pipeline

if __name__ == "__main__":
    train_pipeline()
