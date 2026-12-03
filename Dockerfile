# ---------------------------------------------------------------
# Dockerfile for the Multi-Agent Customer Support app (Streamlit)
# ---------------------------------------------------------------

# 1. Start from a small, official Python image
FROM python:3.12-slim

# 2. Create a normal (non-root) user with ID 1000 and switch to it
RUN useradd -m -u 1000 user
USER user

# 3. Settings inside the container
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    HF_HOME=/home/user/.cache/huggingface

# 4. Do all the work inside /home/user/app
WORKDIR $HOME/app

# 5. Install packages (before copying code, so these slow steps are cached)
#    5a. CPU-only PyTorch: skips ~20 unused NVIDIA GPU libraries
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

#    5b. The app's packages
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Download the embedding model at build time, so it is saved in the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 7. From now on, never try to download models: use the saved copy
ENV HF_HUB_OFFLINE=1

# 8. Copy the code and the FAQ files (data/), owned by our user
COPY --chown=user . .

# 9. Note which port the app uses
EXPOSE 8501

# 10. Start the Streamlit app
CMD ["streamlit", "run", "app.py"]