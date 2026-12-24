# MLOps Platform

Jenkins trains models, a champion/challenger gate decides whether to deploy them, and one FastAPI gateway serves them. MLflow tracks experiments and Grafana is available for PostgreSQL-backed dashboards.

| Model | Status | Folder |
|---|---|---|
| Used-car price predictor (TND) | working (real tayara.tn data) | `models/price_predictor` |
| Build failure predictor | working (synthetic data) | `models/build_failure` |
| Log anomaly detector | planned | `models/log_anomaly` |
| Image classifier | planned | `models/image_classifier` |

## Price model data

The price model is trained on used-car listings from two sources, used for educational purposes. The CSV files are not included in this repository.

- [CarFair-TN](https://github.com/abdelhedy/CarFair-TN) (tayara.tn): download [`tayara_cars_cleaned.csv`](https://raw.githubusercontent.com/abdelhedy/CarFair-TN/main/data/processed/tayara_cars_cleaned.csv)
- [automobile-tn-scrapper](https://github.com/alabenkhlifa/automobile-tn-scrapper): download `9annas_tn_used_cars.csv`

Put both files in `data/`, then create the training file:

```bash
python build_data.py   # writes data/cars.csv
```

It keeps used cars only, merges the two sources and removes obvious price errors. The model uses engine size and body type when known, and predicts the log of the price.

Current result: mean absolute error (MAE) of about **8,100 TND** in cross-validation.
## 1. Develop locally with Anaconda

```bash
conda env create -f environment.yml
conda activate mlops-platform

export ARTIFACTS_DIR=./artifacts          # Windows PowerShell: $env:ARTIFACTS_DIR="./artifacts"
python models/price_predictor/train.py                      # synthetic demo data
python models/price_predictor/train.py --data data/cars.csv # real data
```

Training exit codes: `0` = promoted, `2` = rejected by the gate (the model did not beat the current one). Use `--force` to skip the gate.

Real car data needs these columns:
`brand, model, year, mileage_km, fuel, gearbox, fiscal_power, price`.

`fiscal_power` is the Tunisian fiscal horsepower; it is not named `horsepower`.

## 2. Run the platform with Docker

Install Docker Desktop, then:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Jenkins | http://localhost:8081 |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Model API (docs) | http://localhost:8000/docs |

In Jenkins, create a pipeline job from the `Jenkinsfile`, then "Build with Parameters"
and pick a model. Before training the price model, copy the data into the Jenkins container:

```bash
docker compose cp data/cars.csv jenkins:/var/jenkins_home/cars.csv
```

## 3. Try the API

```bash
curl -X POST localhost:8000/predict/price -H 'Content-Type: application/json' \
  -d '{"brand":"peugeot","model":"208","year":2018,"mileage_km":90000,"fuel":"diesel","gearbox":"manual","fiscal_power":6}'
```

## Roadmap
- [x] Replace synthetic car data with a real Tunisian used-car dataset
- [x] Jenkins build results reach Postgres and Grafana (dashboard "MLOps builds")
- [ ] Log anomaly detector (autoencoder or LSTM on LogHub data)
- [ ] Image classifier (transfer learning, train on Colab)
- [ ] Drift detection, SHAP explanations, Trivy and Bandit security gates

## Dashboard

![MLOps builds](docs/dashboard.png)
