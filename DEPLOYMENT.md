# Running the Streamlit demo

## Docker Compose

Start Docker and run these commands from the repository root.

```sh
docker compose up --build -d
docker compose ps
curl --fail http://localhost:8501/_stcore/health
```

Wait for the container to become healthy, then open [localhost:8501](http://localhost:8501). Compose publishes port 8501 on the host. For a loopback-only demo, use the single-container command below instead. Stop Compose with `docker compose down`.

## Single container

```sh
docker build -t early-warnings-app .
docker run --rm -p 127.0.0.1:8501:8501 early-warnings-app
```

The image installs pinned packages on Python 3.12, trains from the checked-in CSV and renders evaluation outputs before starting Streamlit. Only application files, dependencies, configuration and the CSV enter the build. Rebuild after changing code, dependencies or data. A clean build can be checked with `docker compose build --no-cache`.

## Troubleshooting

- **Port occupied** — stop any previous local Streamlit process or map the single container to `127.0.0.1:8502:8501` and visit port 8502.
- **Build or startup failure** — inspect the failing build step or run `docker compose logs app`. The health endpoint checks the server. Also exercise both prediction modes and inspect the model evaluation page.
- **Missing or stale local artifacts** — in the same environment that will run Streamlit, execute `python model.py` followed by `python evaluate.py`. The app checks data, versions and artifact hashes. Only load trusted local joblib files. Checksums detect accidental mixing and do not authenticate downloaded models.
- **Source-only hosting** — a checkout does not include generated models or charts. A host must support the two build steps before launching `streamlit run app.py`. No external hosting service is required.
