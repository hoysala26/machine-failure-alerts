# Machine Failure Alerts
[Try the live Streamlit demo](https://machine-failure-alerts.streamlit.app/)

A Streamlit demo that uses a Random Forest to flag machine readings
for maintenance review. Enter air temperature, process temperature,
rotational speed, torque, and tool wear to get a failure score.
The app displays an alert when the score reaches 20%.

## Test results

| Model | Failures caught | Failures missed | False alarms | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 13 | 55 | 3 | 19.12% | 81.25% |
| Random Forest at 0.20 | 56 | 12 | 52 | 82.35% | 51.85% |

Both models were evaluated on the same 2,000 test readings, which
included 68 actual failures. I selected the 0.20 threshold using
the validation set to prioritize catching more failures. On the test
set, the forest caught 43 more failures and raised 49 more false alarms
than the Decision Tree.

## Run locally

Download `ai4i2020.csv` from the
[UCI dataset page](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
and place it beside `explore_data.py`. In an active virtual environment, run:

```bash
python -m pip install pandas scikit-learn 
python -m pip install -r requirements.txtjoblib streamlit
python explore_data.py
python -m streamlit run app.py
```

`explore_data.py` trains and saves the model used by `app.py`.

## Dataset

The AI4I 2020 dataset contains synthetic machine readings.
The reported metrics measure performance on held-out rows from that dataset.