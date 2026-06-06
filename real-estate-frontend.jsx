import { useState } from "react";

const API_URL = "https://real-estate-api-368343147877.asia-southeast1.run.app/predict";

const DISTRICTS = [
  "Ba Đình","Hoàn Kiếm","Tây Hồ","Long Biên","Cầu Giấy","Đống Đa","Hai Bà Trưng",
  "Hoàng Mai","Thanh Xuân","Sóc Sơn","Đông Anh","Gia Lâm","Nam Từ Liêm","Thanh Trì",
  "Bắc Từ Liêm","Mê Linh","Hà Đông","Sơn Tây","Ba Vì","Phúc Thọ","Đan Phượng",
  "Hoài Đức","Quốc Oai","Thạch Thất","Chương Mỹ","Thanh Oai","Thường Tín","Phú Xuyên",
  "Ứng Hòa","Mỹ Đức","Quận 1","Quận 2","Quận 3","Quận 4","Quận 5","Quận 6","Quận 7",
  "Quận 8","Quận 9","Quận 10","Quận 11","Quận 12","Bình Thạnh","Gò Vấp","Phú Nhuận",
  "Tân Bình","Tân Phú","Bình Tân","Thủ Đức","Củ Chi","Hóc Môn","Bình Chánh","Nhà Bè","Cần Giờ"
];

const DIRECTIONS = ["Đông","Tây","Nam","Bắc","Đông Nam","Đông Bắc","Tây Nam","Tây Bắc"];

const defaultForm = {
  area_m2: 75,
  bedroom_count: 2,
  bathroom_count: 2,
  floor_count: 3,
  frontage_width: 4.0,
  property_type_group: "apartment",
  district_raw: "Cầu Giấy",
  seller_type: "individual",
  furniture_level: "full",
  direction: "Đông",
  car_access_type: "alley",
  has_red_pink_book: true,
  has_security_flag: false,
  has_educated_community_flag: false,
  has_residential_area_flag: false,
  has_subdivision_flag: false,
};

function formatVND(n) {
  if (!n && n !== 0) return "—";
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)} tỷ`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(0)} triệu`;
  return n.toLocaleString("vi-VN") + " đ";
}

function ModelBar({ name, value, max, color }) {
  const pct = max > 0 ? Math.min((value / max) * 100, 100) : 0;
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5, fontSize: 13, color: "#94a3b8" }}>
        <span style={{ fontWeight: 600, textTransform: "uppercase", letterSpacing: 1 }}>{name}</span>
        <span style={{ color: "#e2e8f0", fontWeight: 700 }}>{formatVND(value)}</span>
      </div>
      <div style={{ height: 6, background: "#1e293b", borderRadius: 3, overflow: "hidden" }}>
        <div style={{
          height: "100%", width: `${pct}%`, background: color,
          borderRadius: 3, transition: "width 1s cubic-bezier(.4,0,.2,1)"
        }} />
      </div>
    </div>
  );
}

function Toggle({ label, checked, onChange }) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 10, cursor: "pointer", userSelect: "none" }}>
      <div onClick={onChange} style={{
        width: 42, height: 24, borderRadius: 12,
        background: checked ? "#f59e0b" : "#334155",
        position: "relative", transition: "background .2s", flexShrink: 0,
        border: "1px solid " + (checked ? "#f59e0b" : "#475569")
      }}>
        <div style={{
          position: "absolute", top: 3, left: checked ? 20 : 3,
          width: 16, height: 16, borderRadius: "50%", background: "#fff",
          transition: "left .2s", boxShadow: "0 1px 4px rgba(0,0,0,.4)"
        }} />
      </div>
      <span style={{ fontSize: 13, color: "#cbd5e1" }}>{label}</span>
    </label>
  );
}

export default function App() {
  const [form, setForm] = useState(defaultForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  const submit = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const body = {
        ...form,
        area_m2: parseFloat(form.area_m2),
        bedroom_count: parseInt(form.bedroom_count),
        bathroom_count: parseInt(form.bathroom_count),
        floor_count: parseInt(form.floor_count),
        frontage_width: parseFloat(form.frontage_width),
      };
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const maxPred = result
    ? Math.max(...Object.values(result.model_predictions).filter(v => typeof v === "number"))
    : 1;

  const modelColors = { lightgbm: "#f59e0b", xgboost: "#34d399", catboost: "#818cf8" };

  const inputStyle = {
    width: "100%", background: "#0f172a", border: "1px solid #334155",
    borderRadius: 8, color: "#e2e8f0", padding: "9px 12px",
    fontSize: 14, outline: "none", boxSizing: "border-box",
    transition: "border-color .2s",
  };
  const labelStyle = { fontSize: 12, color: "#64748b", fontWeight: 700, letterSpacing: 0.8, textTransform: "uppercase", marginBottom: 5, display: "block" };

  return (
    <div style={{
      minHeight: "100vh",
      background: "#060d1a",
      fontFamily: "'DM Sans', 'Segoe UI', sans-serif",
      color: "#e2e8f0",
      padding: "32px 16px",
    }}>
      {/* Google Font */}
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Playfair+Display:wght@700&display=swap');
        * { box-sizing: border-box; }
        select option { background: #0f172a; }
        input:focus, select:focus { border-color: #f59e0b !important; }
        ::-webkit-scrollbar { width: 6px; background: #0f172a; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
        @keyframes fadeUp { from { opacity:0; transform:translateY(20px); } to { opacity:1; transform:translateY(0); } }
        @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.4; } }
      `}</style>

      <div style={{ maxWidth: 860, margin: "0 auto" }}>
        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 40 }}>
          <div style={{ fontSize: 11, letterSpacing: 3, color: "#f59e0b", fontWeight: 700, textTransform: "uppercase", marginBottom: 10 }}>
            🏠 AI Real Estate Valuation
          </div>
          <h1 style={{
            fontFamily: "'Playfair Display', serif",
            fontSize: "clamp(28px, 5vw, 44px)", fontWeight: 700, margin: "0 0 8px",
            background: "linear-gradient(135deg, #f8fafc 30%, #f59e0b)",
            WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
          }}>
            Định Giá Bất Động Sản
          </h1>
          <p style={{ color: "#64748b", fontSize: 14, margin: 0 }}>
            Powered by LightGBM · XGBoost · CatBoost
          </p>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr", gap: 24 }}>
          {/* Form Card */}
          <div style={{
            background: "#0f172a", border: "1px solid #1e293b",
            borderRadius: 16, padding: "28px 24px",
            animation: "fadeUp .5s ease both",
          }}>
            <h2 style={{ margin: "0 0 24px", fontSize: 16, color: "#94a3b8", fontWeight: 600, letterSpacing: 0.5 }}>
              Thông tin bất động sản
            </h2>

            {/* Numeric row */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: 16, marginBottom: 20 }}>
              {[
                { k: "area_m2", label: "Diện tích (m²)", step: 1 },
                { k: "bedroom_count", label: "Phòng ngủ", step: 1 },
                { k: "bathroom_count", label: "Phòng tắm", step: 1 },
                { k: "floor_count", label: "Số tầng", step: 1 },
                { k: "frontage_width", label: "Mặt tiền (m)", step: 0.5 },
              ].map(({ k, label, step }) => (
                <div key={k}>
                  <label style={labelStyle}>{label}</label>
                  <input
                    type="number" step={step} value={form[k]}
                    onChange={e => set(k, e.target.value)}
                    style={inputStyle}
                  />
                </div>
              ))}
            </div>

            {/* Selects */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 16, marginBottom: 20 }}>
              <div>
                <label style={labelStyle}>Loại BĐS</label>
                <select value={form.property_type_group} onChange={e => set("property_type_group", e.target.value)} style={inputStyle}>
                  <option value="apartment">Căn hộ chung cư</option>
                  <option value="house">Nhà riêng</option>
                  <option value="villa">Biệt thự / Nhà liền kề</option>
                  <option value="land">Đất</option>
                  <option value="office">Văn phòng / Thương mại</option>
                </select>
              </div>
              <div>
                <label style={labelStyle}>Quận / Huyện</label>
                <select value={form.district_raw} onChange={e => set("district_raw", e.target.value)} style={inputStyle}>
                  {DISTRICTS.map(d => <option key={d} value={d}>{d}</option>)}
                </select>
              </div>
              <div>
                <label style={labelStyle}>Người bán</label>
                <select value={form.seller_type} onChange={e => set("seller_type", e.target.value)} style={inputStyle}>
                  <option value="individual">Cá nhân</option>
                  <option value="agency">Môi giới / Công ty</option>
                </select>
              </div>
              <div>
                <label style={labelStyle}>Nội thất</label>
                <select value={form.furniture_level} onChange={e => set("furniture_level", e.target.value)} style={inputStyle}>
                  <option value="full">Đầy đủ</option>
                  <option value="basic">Cơ bản</option>
                  <option value="none">Không có</option>
                </select>
              </div>
              <div>
                <label style={labelStyle}>Hướng</label>
                <select value={form.direction} onChange={e => set("direction", e.target.value)} style={inputStyle}>
                  {DIRECTIONS.map(d => <option key={d} value={d}>{d}</option>)}
                </select>
              </div>
              <div>
                <label style={labelStyle}>Đường vào</label>
                <select value={form.car_access_type} onChange={e => set("car_access_type", e.target.value)} style={inputStyle}>
                  <option value="alley">Hẻm xe máy</option>
                  <option value="car_alley">Hẻm ô tô</option>
                  <option value="frontage">Mặt tiền đường</option>
                </select>
              </div>
            </div>

            {/* Toggles */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 12 }}>
              {[
                { k: "has_red_pink_book", label: "Sổ đỏ / Sổ hồng" },
                { k: "has_security_flag", label: "An ninh 24/7" },
                { k: "has_educated_community_flag", label: "Khu dân trí cao" },
                { k: "has_residential_area_flag", label: "Khu dân cư" },
                { k: "has_subdivision_flag", label: "Khu phân lô" },
              ].map(({ k, label }) => (
                <Toggle key={k} label={label} checked={form[k]} onChange={() => set(k, !form[k])} />
              ))}
            </div>

            {/* Submit */}
            <button
              onClick={submit}
              disabled={loading}
              style={{
                marginTop: 28, width: "100%", padding: "14px",
                background: loading ? "#1e293b" : "linear-gradient(135deg, #f59e0b, #ef4444)",
                border: "none", borderRadius: 10, color: "#fff",
                fontSize: 15, fontWeight: 700, cursor: loading ? "not-allowed" : "pointer",
                letterSpacing: 0.5, transition: "opacity .2s",
                opacity: loading ? 0.7 : 1,
              }}
            >
              {loading ? "⏳ Đang định giá..." : "🔍 Định Giá Ngay"}
            </button>

            {error && (
              <div style={{
                marginTop: 16, padding: "12px 16px", background: "#1e0a0a",
                border: "1px solid #7f1d1d", borderRadius: 8,
                color: "#fca5a5", fontSize: 13
              }}>
                ⚠️ Lỗi: {error}
              </div>
            )}
          </div>

          {/* Result Card */}
          {result && (
            <div style={{
              background: "#0f172a", border: "1px solid #1e293b",
              borderRadius: 16, padding: "28px 24px",
              animation: "fadeUp .5s ease both",
            }}>
              <h2 style={{ margin: "0 0 24px", fontSize: 16, color: "#94a3b8", fontWeight: 600 }}>
                Kết quả định giá
              </h2>

              {/* Main price */}
              <div style={{
                textAlign: "center", padding: "28px 20px", marginBottom: 28,
                background: "linear-gradient(135deg, #0c1a0a, #0a1628)",
                border: "1px solid #1a3a1a", borderRadius: 12,
              }}>
                <div style={{ fontSize: 12, color: "#64748b", letterSpacing: 2, textTransform: "uppercase", marginBottom: 8 }}>
                  Giá dự đoán trung bình
                </div>
                <div style={{
                  fontFamily: "'Playfair Display', serif",
                  fontSize: "clamp(28px, 6vw, 48px)", fontWeight: 700,
                  background: "linear-gradient(135deg, #34d399, #f59e0b)",
                  WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
                }}>
                  {formatVND(result.predicted_price_vnd)}
                </div>
                <div style={{ fontSize: 13, color: "#475569", marginTop: 10 }}>
                  Khoảng: {formatVND(result.price_range?.low)} — {formatVND(result.price_range?.high)}
                </div>
              </div>

              {/* Per m² */}
              {form.area_m2 > 0 && (
                <div style={{
                  display: "flex", justifyContent: "center", gap: 32,
                  marginBottom: 28, padding: "16px",
                  background: "#0a0f1c", borderRadius: 10, border: "1px solid #1e293b"
                }}>
                  <div style={{ textAlign: "center" }}>
                    <div style={{ fontSize: 11, color: "#475569", letterSpacing: 1, marginBottom: 4 }}>GIÁ / M²</div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: "#f59e0b" }}>
                      {formatVND(result.predicted_price_vnd / parseFloat(form.area_m2))}
                    </div>
                  </div>
                  <div style={{ width: 1, background: "#1e293b" }} />
                  <div style={{ textAlign: "center" }}>
                    <div style={{ fontSize: 11, color: "#475569", letterSpacing: 1, marginBottom: 4 }}>DIỆN TÍCH</div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: "#818cf8" }}>{form.area_m2} m²</div>
                  </div>
                </div>
              )}

              {/* Model bars */}
              <div>
                <div style={{ fontSize: 12, color: "#475569", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 16 }}>
                  Chi tiết từng mô hình
                </div>
                {Object.entries(result.model_predictions).map(([name, val]) => (
                  <ModelBar
                    key={name} name={name} value={val} max={maxPred}
                    color={modelColors[name] || "#64748b"}
                  />
                ))}
              </div>

              {/* Disclaimer */}
              <div style={{ marginTop: 20, fontSize: 11, color: "#334155", textAlign: "center" }}>
                * Kết quả chỉ mang tính tham khảo. Giá thực tế có thể khác tùy thị trường.
              </div>
            </div>
          )}
        </div>

        <div style={{ textAlign: "center", marginTop: 32, fontSize: 12, color: "#1e293b" }}>
          Big Data Project · Deployed on Google Cloud Run
        </div>
      </div>
    </div>
  );
}
