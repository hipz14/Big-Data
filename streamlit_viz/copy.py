"""Chuỗi UI tiếng Việt tập trung cho dashboard Streamlit."""

APP_TITLE = "Định giá bất động sản Hà Nội"
APP_SUBTITLE = (
    "Dashboard nghiên cứu dùng ensemble LightGBM, XGBoost và CatBoost để phân tích giá/m², "
    "kịch bản nghiệp vụ và giải thích mô hình."
)

NAV_PREDICT = "Dự đoán"
NAV_SCENARIO = "Kịch bản"
NAV_EXPLAIN = "Giải thích"
NAV_QUALITY = "Chất lượng model"

PREDICT_TITLE = "Dự đoán giá/m²"
PREDICT_SUBTITLE = "Nhập hồ sơ bất động sản để ước lượng giá, giá/m² và mức lệch so với thị trường tham chiếu."
PREDICT_BTN = "Dự đoán"
PREDICT_SECTION_UNIT = "Thông số tài sản"
PREDICT_SECTION_LOCATION = "Vị trí và phân khúc"
PREDICT_SECTION_FLAGS = "Pháp lý và tín hiệu nghiệp vụ"
PREDICT_EMPTY_TITLE = "Chưa có kết quả dự đoán"
PREDICT_EMPTY_BODY = "Điền thông tin tài sản ở form trên và bấm **Dự đoán**."
PREDICT_STALE = "Kết quả bên dưới thuộc lần dự đoán trước. Bấm **Dự đoán** để cập nhật theo input mới."
PREDICT_ERROR = "Không thể dự đoán: {error}"
PREDICT_DETAIL_EXPANDER = "Chi tiết từng model"
PREDICT_RANGE_LABEL = "Phân kỳ model"
PREDICT_RANGE_HELP = "Khoảng thấp nhất đến cao nhất giữa 3 model, không phải confidence interval thống kê."
PREDICT_RANGE_NOTE = "Phân kỳ model phản ánh mức bất đồng giữa LightGBM, XGBoost và CatBoost."

SCENARIO_TITLE = "Phân tích kịch bản"
SCENARIO_SUBTITLE = "Giữ một hồ sơ gốc, thay đổi nhiều yếu tố nghiệp vụ để so sánh tác động lên giá/m²."
SCENARIO_EMPTY_TITLE = "Chưa có hồ sơ gốc"
SCENARIO_EMPTY_BODY = "Hãy nhập và dự đoán một tài sản ở trang **Dự đoán** trước."
SCENARIO_TAB_AREA = "Đường cong diện tích"
SCENARIO_TAB_DISTRICT = "Quận & thị trường"
SCENARIO_TAB_MULTI = "So sánh kịch bản"
SCENARIO_APPLY_BTN = "Áp dụng phân tích"
SCENARIO_NOT_APPLIED = "Chọn cấu hình kịch bản rồi bấm **Áp dụng phân tích**."
SCENARIO_SPINNER_AREA = "Đang tính đường cong giá ({n} điểm)..."
SCENARIO_SPINNER_DISTRICT = "Đang so sánh {n} quận..."
SCENARIO_SPINNER_MULTI = "Đang tính {n} kịch bản..."

EXPLAIN_TITLE = "Giải thích model"
EXPLAIN_SUBTITLE = "Diễn giải các yếu tố làm tăng/giảm giá cho tài sản đang phân tích."
EXPLAIN_EMPTY_TITLE = "Chưa có tài sản để giải thích"
EXPLAIN_EMPTY_BODY = "Nhập thông tin và dự đoán ở trang **Dự đoán** trước."
EXPLAIN_IMPORTANCE_HEADER = "Yếu tố quan trọng toàn cục"
EXPLAIN_IMPORTANCE_CAPTION = (
    "Biểu đồ dùng trung bình có trọng số `feature_importances_` từ ba model. "
    "Đây là góc nhìn tổng quát; SHAP cục bộ bên dưới phù hợp hơn cho từng tài sản."
)
EXPLAIN_SHAP_HEADER = "Diễn giải SHAP cho tài sản đang xem"
EXPLAIN_SHAP_EXPANDER = "Xem dạng thanh ngang"
EXPLAIN_SHAP_TABLE = "Bảng SHAP chi tiết"
EXPLAIN_SHAP_SPINNER = "Đang tính SHAP; lần sau sẽ nhanh hơn nhờ cache..."
EXPLAIN_SHAP_ERROR = "Không thể tính SHAP: {error}"
EXPLAIN_PRICE_MISMATCH = "Giá trang Dự đoán: **{predict}** · Giá từ waterfall SHAP: **{shap}**"
EXPLAIN_SHAP_NOTICE = (
    "**Cách đọc:** SHAP được tính trên log(giá). Quy đổi sang VND chỉ là xấp xỉ, "
    "nên dùng để hiểu chiều và độ mạnh tương đối của từng yếu tố."
)

QUALITY_TITLE = "Chất lượng model"
QUALITY_SUBTITLE = "Metric đánh giá và kiểm tra sai số trên tập test."
QUALITY_SUMMARY_ENSEMBLE = (
    "Ensemble được đánh giá trực tiếp trên tập test. Model đơn tốt nhất: {best} "
    "(MAPE {best_mape:.1f}%)."
)
QUALITY_SUMMARY_PROXY = (
    "Chưa có metric ensemble thật; R²/MAPE hiện là proxy có trọng số. "
    "Model đơn tốt nhất: {best} (MAPE {best_mape:.1f}%)."
)
QUALITY_PROXY_WARNING = (
    "Metric ensemble hiện tại là **ước lượng proxy**, chưa phải đánh giá trực tiếp trên tập test."
)
QUALITY_MISSING_ENSEMBLE = (
    "Thiếu `test_eval_subset.npz`; chưa thể đánh giá ensemble offline trên tập test phụ."
)
QUALITY_DIAGNOSTICS_MISSING = "Chưa có `test_eval_subset.npz` nên chưa có biểu đồ dự đoán vs thực tế."
QUALITY_TABLE_HEADER = "So sánh model"
QUALITY_DIAGNOSTICS_HEADER = "Kiểm tra dự đoán vs thực tế"

ARTIFACT_SIDEBAR_TITLE = "Trạng thái dữ liệu"
ARTIFACT_OK = "Đủ"
ARTIFACT_MISSING = "Thiếu"

CHART_PREDICTION = "Giá/m² theo từng model và trọng số ensemble"
CHART_R2 = "R² trên tập test (cao hơn = tốt hơn)"
CHART_MAPE = "MAPE trên tập test (thấp hơn = tốt hơn)"
CHART_AREA_CURVE = "Đường cong giá theo diện tích"
CHART_DISTRICT_COMPARE = "Giá/m² theo quận với cùng hồ sơ tài sản"
CHART_SCENARIO_COMPARE = "So sánh nhiều kịch bản theo giá/m²"
CHART_DISTRICT_MEDIAN = "Giá trung vị theo quận trong dữ liệu train"
CHART_IMPORTANCE = "Top 10 đặc trưng quan trọng nhất"
CHART_SHAP_WATERFALL = "Waterfall SHAP"
CHART_SHAP_BAR = "Top yếu tố tác động"
CHART_R2_FOOTNOTE = "Ensemble test là đánh giá trực tiếp; proxy chỉ là trung bình có trọng số từ model đơn."
CHART_MAPE_FOOTNOTE = "MAPE khoảng 20-25% nghĩa là sai lệch trung bình cỡ một phần tư giá thực tế."

LABEL_ENSEMBLE = "Ensemble (test)"
LABEL_PROXY = "Ước lượng có trọng số"
