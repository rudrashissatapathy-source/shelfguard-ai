# 🛡️ ShelfGuard AI

**Dynamic Cold-Chain Shelf-Life Predictor & Save-Before-Spoil Surplus Router**  
Built for **HackOdisha 6.0** in 100% Python (Streamlit + Pydantic + Plotly + XGBoost/PyTorch).

---

## Architecture & Two-Person Ownership

| Folder / File | Owner | Branch | Purpose |
| :--- | :--- | :--- | :--- |
| `schemas.py` | Shared (Frozen) | `main` | Pydantic contract (`TransitInput`, `TransitOutput`, `VisionOutput`, `RoutingDecision`) |
| `core_ml/` | Teammate 1 | `feat/ml-engine` | Arrhenius/Q10 data, `spoilage_model.joblib`, SHAP top-3 factors, MobileNetV3 (`produce_vision.pth`), Open-Meteo route weather |
| `app/` & `streamlit_app.py` | Teammate 2 | `feat/product-ui` | Action & Surplus Router (`router.py`), 4 Demo Presets (`presets.py`), 3-Tab Streamlit UI (`streamlit_app.py`), Impact Ledger (`ledger.py`) |

---

## Frozen Interface (`core_ml/__init__.py`)

Teammate 2's UI calls **only** these two functions:
- `predict_transit_spoilage(payload: TransitInput | dict) -> TransitOutput`
- `predict_produce_image(image_bytes: bytes, product_hint: str | None = None, storage_temp_c: float = 24.0, batch_weight_kg: float = 100.0) -> VisionOutput`

When Teammate 1 finishes training in Phase 2, update `core_ml/__init__.py` to point these two functions to the live `.joblib`, `.pth`, and Open-Meteo modules—no edits to `app/` required.

---

## Quickstart (Local Run)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python scripts/generate_sample_images.py
streamlit run streamlit_app.py
```

Run tests:
```bash
pytest -q
```

---

## 1-Click Cloud Deployment (Streamlit Community Cloud)

1. Push `main` to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, and main file path: **`streamlit_app.py`**.
4. Click **Deploy** (takes ~2 minutes).
