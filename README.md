# Network Intrusion Detection System

A Random Forest based cybersecurity dashboard that classifies network sessions as normal or suspicious.

### Features
- Synthetic network-traffic generation
- Random Forest classifier
- Accuracy and attack-rate metrics
- Confusion matrix
- Feature importance
- Interactive session classifier

### Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Future scope
Train on CIC-IDS2017/UNSW-NB15, ingest live packet data, add severity levels and compare multiple ML models.
