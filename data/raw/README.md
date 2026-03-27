# Raw data

This folder now contains a **subset of the UCI Beijing Multi-Site Air Quality dataset**:
- `uci_subset/PRSA_Data_Aotizhongxin_20130301-20170228.csv`
- `uci_subset/PRSA_Data_Changping_20130301-20170228.csv`
- `uci_subset/PRSA_Data_Dongsi_20130301-20170228.csv`

These are unmodified station CSV files corresponding to 3 of the 12 official PRSA station files.

You can use them directly with:

```bash
python main.py --run-all --raw-dir data/raw/uci_subset
```

If you want the full official dataset, use:

```bash
python main.py --download-real-data
```
