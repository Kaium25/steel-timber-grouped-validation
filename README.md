# Group-aware validation for steel-to-timber connections

Repeated tests from the same connection configuration share a group. Five-fold grouped cross-validation keeps each configuration together. A ridge model learns residuals relative to a simulated capacity reference, and the output reports pooled out-of-fold RMSE in kN.

## Run

```sh
python -m pip install -r requirements.txt
python demo.py
```

## Example output

```json
{
  "dataset": "synthetic",
  "specimens": 120,
  "connection_groups": 30,
  "reference_rmse_kn": 15.2251,
  "grouped_oof_rmse_kn": 2.5933
}
```

## Scope

The capacity reference is a toy expression. The synthetic measurements and reported errors illustrate the validation workflow and have no design or code-calibration application.
