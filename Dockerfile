# Minimal Debian Linux + Python 3.13 (~130 MB, uses glibc so ML wheels install fast)
FROM python:3.13-slim

# Install libgomp1 (OpenMP C++ library required by XGBoost on Linux), then delete apt cache
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Create and switch into /app inside the container
WORKDIR /app

# LAYER CACHING: Copy & install pinned libraries BEFORE app code
# Editing app.py/main.py later skips reinstalling xgboost/shap (1-second rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project code & mortgage_pipeline.pkl (.dockerignore blocks .env, .git, .venv)
COPY . .

# Grant Linux execute permission to start.sh (Windows files lack Linux +x bits)
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

# Security & HF Spaces requirement: drop root and run as non-root UID 1000
RUN useradd -m -u 1000 appuser
USER appuser

# Document the public Streamlit port expected by Hugging Face Spaces
EXPOSE 7860

# Run-time command executed every time the container starts (does NOT run during docker build)
CMD ["./start.sh"]