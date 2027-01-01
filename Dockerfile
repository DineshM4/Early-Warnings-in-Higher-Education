FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check

ENV MPLBACKEND=Agg \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY data/data.csv data/data.csv
COPY model.py evaluate.py features.py data_quality.py audit_data.py ./
RUN python model.py && python evaluate.py

COPY .streamlit/config.toml .streamlit/config.toml
COPY app.py .
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s \
    CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "app.py"]
