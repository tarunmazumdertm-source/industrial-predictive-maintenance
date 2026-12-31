# Industrial Predictive Maintenance

**Type:** Educational portfolio prototype | **Business owner:** Maintenance manager / plant operations

**Independent AI-assisted portfolio prototype.** Uses fictional or synthetic data; not a deployed commercial system or a claim of prior client work.

## Business problem

Predict the risk of a failure-related telemetry pattern and prioritize inspections before unnecessary downtime.

## Data and scope

Synthetic readings for 180 assets, with operating hours, load, vibration, temperature and pressure; artificial labels generated probabilistically.

## Architecture and implementation

Random forest; group-based train/validation/test splits by asset avoid leaking the same asset across splits. Threshold set on validation for recall.

```
Sensor readings → Feature preparation → Asset-grouped split → Random Forest → Risk score → Technician review
```

Source: [predictive_maintenance.py](predictive_maintenance.py)

## Run

From this repository root (Python 3.10+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run and test:

```bash
python run.py
python -m unittest -v
```

## Evaluation

ROC AUC 0.788; recall 75.2%; precision 33.1% (960 held-out readings). Low precision means many unnecessary inspections; assess inspection cost.

These results reflect simulated inputs only, not a production benchmark.

## Decision support and limitations

Technician receives an inspection queue and context, not a shutdown instruction.

## Path to production

Use time-aligned labeled failure history, test across machinery types, quantify downtime and inspection costs, drift-test sensor readings.

## Business impact and success measures

Track downtime avoided, inspection workload and missed failures; quantify with real maintenance records.

These are proposed business KPIs, not measured commercial outcomes.

## Evaluation artifact

See [sample-results.json](sample-results.json) for the actual offline demo output. Metrics reflect the generated data only.

## Optional interactive demo

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

The Streamlit interface is provided for local use and was not runtime-tested.

## Files

- `predictive_maintenance.py`: model or workflow and synthetic fixtures
- `common.py`: shared helper functions
- `run.py`: standalone command-line demo
- `test_project.py`: automated validation
- `app.py`: optional Streamlit interface
- `sample-results.json`: reproducible offline evaluation
