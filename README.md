# 🛡️ ShelfGuard AI

**Dynamic Cold-Chain Shelf-Life Prediction & Save-Before-Spoil Surplus Router**  
Built for **HackOdisha 6.0** in 100% Python (**Streamlit + Pydantic + Plotly + XGBoost + SHAP + ONNX MobileNetV3 + Open-Meteo**).

---

## Why ShelfGuard AI?

In India, **30–40% of perishable produce, dairy, and poultry spoils in transit** because printed *"Best Before"* dates assume ideal cold-chain conditions. ShelfGuard AI replaces static expiry labels with **real-time remaining shelf-life prediction** and **automated surplus routing**, working both with sensor logs and via a **zero-hardware fallback** (route ambient weather + transit duration) for uninstrumented local trucks.

---

## Key Capabilities

1. **🚚 Cold-Chain Transit Simulator**
   - Uses a physics-calibrated **$Q_{10}$ Arrhenius + XGBoost regressor** (`models/spoilage_model.joblib`) enriched with live **Open-Meteo** route weather (`core_ml/weather.py`, with automatic offline city fallback).
   - Interactive **AC / Cooling Failure** slider visualizes the live decay trajectory against the static printed date.
   - **TreeSHAP** top-3 attribution explains *why* shelf life dropped (e.g., AC breakdown hours, elevated chamber humidity, route heat).

2. **📸 Produce Photo Quick-Scan**
   - Lightweight **MobileNetV3 ONNX** classifier (`models/produce_vision.onnx`, 12 classes across fresh/stale apple, banana, bitter gourd, capsicum, orange, and tomato) running on CPU via `onnxruntime`.
   - Supports **Auto-Detect** or constrained produce selection, combining visual freshness with display/storage temperature.

3. **🎯 Save-Before-Spoil Action Router & 📊 Impact Ledger**
   - `GREEN_STANDARD`: Clear for standard full-margin retail.
   - `AMBER_MARKDOWN`: Prioritize **FEFO** urban dark-store dispatch with dynamic `15%–40%` markdown.
   - `RED_RESCUE`: Trigger same-evening `50%–70%` flash rescue for cloud kitchens & local food-rescue NGOs.
   - `SPOILED_DISPOSE`: Food-safety hold; divert to biogas / composting.
   - **Impact Ledger** tracks total **food saved (kg)**, **merchant revenue recovered (₹)**, and **CO₂e emissions avoided (kg)** with CSV export.

---

## Architecture

| Path | Purpose |
| :--- | :--- |
| `schemas.py` | Shared Pydantic contracts (`TransitInput`, `TransitOutput`, `VisionOutput`, `RoutingDecision`, `ImpactEntry`) |
| `core_ml/transit_model.py` | XGBoost + TreeSHAP remaining shelf-life predictor |
| `core_ml/vision_model.py` | ONNX Runtime CPU MobileNetV3 produce freshness classifier |
| `core_ml/weather.py` | Live Open-Meteo geocoding & weather fetcher with cached offline fallback |
| `app/router.py` | Action & Surplus Router economics, dynamic markdown %, and CO₂e factors |
| `app/presets.py` | Pre-loaded Odisha & interstate transit scenarios + sample produce specs |
| `app/charts.py` | Plotly decay timeline and category sustainability charts |
| `app/ledger.py` | Session ledger aggregation, sample history, and CSV export |
| `streamlit_app.py` | Root entrypoint for local execution & Streamlit Community Cloud |

---

## Quickstart (Local Run)

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run the full automated test suite (18 unit + ONNX + SHAP + Streamlit E2E tests):
```bash
pytest -v
```

---

## 1-Click Cloud Deployment (Streamlit Community Cloud)

1. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
2. Select repository `rudrashissatapathy-source/shelfguard-ai`, branch `main`, and main file path **`streamlit_app.py`**.
3. Click **Deploy**.
