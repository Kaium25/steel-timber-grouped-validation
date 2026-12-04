# Group-aware validation for steel-to-timber connections

Repeated tests from the same connection configuration share a group. Five-fold grouped cross-validation keeps each configuration together. A ridge model learns residuals relative to a simulated capacity reference, and the output reports pooled out-of-fold RMSE in kN.

## Run

```sh
python -m pip install -r requirements.txt
python demo.py
```

## Validation figure

![Predicted versus simulated load capacity for 120 specimens. Each prediction comes from a fold that excluded the specimen's entire connection group.](validation.png)

Predicted versus simulated load capacity for 120 specimens. Each prediction comes from a fold that excluded the specimen's entire connection group.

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

## Verification and citation

Run `python -m unittest -v` to repeat the automated checks. To regenerate the figure, install Matplotlib and run `python plot_validation.py`.

The [citation file](CITATION.cff) identifies this software for reference lists.
For the experimental study, see the [Scientific Reports paper](https://doi.org/10.1038/s41598-026-77344-5) and [archived analysis code](https://doi.org/10.5281/zenodo.21916212).
