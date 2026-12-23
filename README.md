# MLOps Platform

Jenkins trains models, a champion/challenger gate decides whether to deploy them, and one FastAPI gateway serves them. MLflow tracks experiments and Grafana shows the dashboards.

| Model | Status | Folder |
|---|---|---|
| Used-car price predictor (TND) | working (synthetic data) | `models/price_predictor` |
| Build failure predictor | working (synthetic data) | `models/build_failure` |
| Log anomaly detector | planned | `models/log_anomaly` |
| Image classifier | planned | `models/image_classifier` |

## 1. Develop locally with Anaconda

```bash
conda env create -f environment.yml
conda activate mlops-platform

export ARTIFACTS_DIR=./artifacts          # Windows PowerShell: $env:ARTIFACTS_DIR="./artifacts"
python models/price_predictor/train.py                      # synthetic demo data
python models/price_predictor/train.py --data data/cars.csv # your real data
```

Training exit codes: `0` = promoted, `2` = rejected by the gate (the model did not beat the current one). Use `--force` to skip the gate.

Real car data needs these columns: `brand, year, mileage_km, fuel, gearbox, horsepower, price`.

## 2. Run the platform with Docker

Install Docker Desktop, then:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Jenkins | http://localhost:8080 |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Model API (docs) | http://localhost:8000/docs |

In Jenkins, create a pipeline job from the `Jenkinsfile`, then "Build with Parameters" and pick a model.

## 3. Try the API

```bash
curl -X POST localhost:8000/predict/price -H 'Content-Type: application/json' \
  -d '{"brand":"peugeot","year":2018,"mileage_km":90000,"fuel":"diesel","gearbox":"manual","horsepower":110}'
```

## Roadmap
- [ ] Replace synthetic data with a real Tunisian used-car dataset
- [ ] Collector endpoint so Jenkins build results reach Postgres and Grafana (see TODO in `Jenkinsfile`)
- [ ] Log anomaly detector (autoencoder or LSTM on LogHub data)
- [ ] Image classifier (transfer learning, train on Colab)
- [ ] Drift detection, SHAP explanations, Trivy and Bandit security gates
