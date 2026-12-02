# Astro - eVTOL - Dispatch Software
## Florida Tech Showcase - AI Hackathon

**Astro - eVTOL - Dispatch Software** is a local flight-feasibility, corridor-routing, vertipad vision, and dispatcher copilot application tailored for Central Florida / Lakeland operations (modeled around a Jetson ONE *"Astro"* eVTOL profile). It combines flight envelope and battery reserve math, 8-neighbor A* pathfinding around restricted/no-fly zones, computer vision pad hazard checks, live and fallback environmental/advisory feeds, and a local LLM dispatcher briefing assistant with human-in-the-loop authority.

> **Disclaimer:** This project is a local prototype/simulation for planning and demonstration purposes. Automated recommendations and telemetry estimates are advisory only - **final flight authorization and safety decisions always rest with a qualified human dispatcher/operator.**

---

## Project Structure

Adjust the directory tree below to match your exact folder layout:

```text
astro-evtol-dispatch/
├── desktop_app.py            # Desktop / local runner entry point
├── assets/
│   ├── IMG_6069.MOV          # Optional local camera feed video (also checks IMG_6068.MOV)
│   └── IMG_6068.MOV
├── backend/
│   ├── __init__.py
│   ├── main.py               # FastAPI app, flight envelope/metrics, external API integrations, endpoints
│   ├── pathfinder.py         # 8-neighbor A* corridor planner avoiding restricted zones
│   ├── physics.py            # Standalone flight envelope helper & thermal/weight/reserve calculation
│   ├── vision.py             # VertipadVisionEngine (OpenCV + optional YOLOv8 pad/FOD detection)
│   └── copilot.py            # Ollama (qwen3) structured briefing generator + deterministic fallback
├── ui/
│   └── console.html          # Dispatch operator web UI served at /ui
├── requirements.txt          # Python dependencies (create this if you don't have one yet)
└── README.md
```

---

## Setup Guide (macOS & Windows)

### Prerequisites
- **Python 3.10+** (Python 3.11 or 3.12 recommended)
- **Git**
- **(Optional) Ollama** if you want live LLM briefings via `qwen3` (the app automatically falls back to a deterministic briefing engine if Ollama isn't running)

---

### macOS Setup

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/stephraghu/AI-Hackathon---Florida-Poly
   cd AI-Hackathon---Florida-Poly
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Python dependencies:**
   If you have a `requirements.txt`, run:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   Or install the core packages directly:
   ```bash
   pip install fastapi uvicorn pydantic httpx opencv-python numpy ultralytics ollama pywebview
   ```

4. **(Optional) Install & start Ollama with `qwen3`:**
   Install Ollama from [ollama.com](https://ollama.com) or via Homebrew (`brew install ollama`), then pull the model:
   ```bash
   ollama serve
   # In a separate terminal:
   ollama pull qwen3
   ```

5. **Run the program:**
   ```bash
   python desktop_app.py
   ```

---

### Windows Setup (PowerShell)

1. **Clone the repository and enter the project folder:**
   ```powershell
   git clone https://github.com/stephraghu/AI-Hackathon---Florida-Poly
   cd AI-Hackathon---Florida-Poly
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   OR
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first.)*

3. **Install Python dependencies:**
   If you have a `requirements.txt`, run:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   Or install the core packages directly:
   ```powershell
   python -m pip install fastapi uvicorn pydantic httpx opencv-python numpy ultralytics ollama pywebview
   ```

4. **(Optional) Install & start Ollama with `qwen3`:**
   Download and install Ollama for Windows from [ollama.com](https://ollama.com), then in PowerShell run:
   ```powershell
   ollama pull qwen3
   ```

5. **Run the program:**
   ```powershell
   python desktop_app.py
   ```

---

## APIs, Data Sources & Libraries Used

### External Web APIs (with Local Fallbacks)
- **Open-Meteo Forecast API (`api.open-meteo.com/v1/forecast`)**: Fetches current and hourly weather (temperature, apparent temperature, humidity, wind speed/direction, weather codes, precipitation, cloud cover) for route/coordinate weather and altitude lapse adjustments. Includes a local weather fallback if offline or timed out.
- **OpenStreetMap Nominatim API (`nominatim.openstreetmap.org`)**:
  - `/reverse` for reverse-geocoding coordinates into city/town/county names.
  - `/search` for address/location search in `/api/v1/geocode`.
- **OpenFEMA API (`fema.gov/api/open/v2/DisasterDeclarationsSummaries`)**: Queries recent disaster declarations by state (`FL` by default) for `/api/v1/fema-advisories`, with a simulated advisory fallback.
- **OpenStreetMap Overpass API (`overpass-api.de/api/interpreter`)**: Queries map features (`aerodrome`, `helipad`, `military`, `office=government`, `courthouse`, `police`, `fire_station`, `townhall`) within a bounding box to build restricted/no-fly zones in `/api/v1/restricted-zones`, falling back to preset Central Florida zones if unavailable.
- **Simulated Local Incident Feed**: `/api/v1/police-incidents` currently serves simulated local incident/advisory entries for prototype dispatch testing.

### Local AI, Vision & Frameworks
- **FastAPI & Pydantic**: Web API framework, CORS middleware, request/response validation, and structured JSON schemas.
- **HTTPX**: Outbound HTTP client with timeouts for external API calls.
- **Ollama (`qwen3`)**: Local LLM client used in `backend/copilot.py` to generate structured plain-language and technical dispatch briefings, paired with a deterministic rule-based fallback.
- **Ultralytics YOLOv8 (`yolov8n.pt`) & OpenCV (`cv2`) / NumPy**: Used in `backend/vision.py` to process video streams (or synthesize a parking-lot + vertipad landing pad feed), detect potential pad hazards/FOD, annotate frames, and encode JPEG snapshots.

---

## Credits & Acknowledgments

- **Weather Data**: [Open-Meteo](https://open-meteo.com/)
- **Map & Geocoding Data**: [OpenStreetMap](https://www.openstreetmap.org/) contributors, [Nominatim](https://nominatim.org/), and [Overpass API](https://overpass-api.de/)
- **Disaster Declaration Data**: [OpenFEMA](https://www.fema.gov/about/openfema)
- **Computer Vision**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and [OpenCV](https://opencv.org/)
- **Local LLM Runtime & Model**: [Ollama](https://ollama.com/) and the `qwen3` model
- **Backend Framework**: [FastAPI](https://fastapi.tiangolo.com/) and [Pydantic](https://docs.pydantic.dev/)

## Project Members

- Stephen Raghunandan
- Jonathan Kim
- Luke Rhoden
- Charlize Gutierrez-Lopez
