# The informativeness of pulse excitation for quantifying capacity loss in retired lithium-ion batteries

This repository contains the processing and modelling code, 30 model-input workbooks, four example runs and source data for the five main figures. The study compares how accurately voltage responses to different pulse protocols predict remaining capacity. The sample comprises 102, 56 and 96 lithium iron phosphate (LFP) cells of nominal capacity 20, 35 and 68 Ah, respectively.

- [Raw data on Zenodo, v1.0.0](https://zenodo.org/records/25284388) · [Download and place the files](#2-raw-data-setup)
- [Code on GitHub](https://github.com/terencetaothucb/pulse-excitation-informativeness)
- [Processed inputs](01_Data_preprocessing_codes_with_Data/Data_Model_Input_Feature_Tables)
- [Experiments](02_Model_Experiment_Codes_with_Data)
- [Main figures](03_Main_Figure_Plotting_Codes_with_Data)

## 1. Getting started

Run the PowerShell examples from the repository root. For data preparation and plotting, use a Python 3.11 environment with `python -m pip install -r requirements.txt`. For modelling, create a separate Python 3.10 environment and install `python -m pip install -r requirements-model.txt`. The examples used PyTorch 2.6.0 with CUDA 11.8 support. Choose a PyTorch build compatible with your hardware.

The distributed workbooks are sufficient to check the pulse features and run the models. To verify the five feature columns against the voltage samples in all 30 workbooks, run

```powershell
$prep = "01_Data_preprocessing_codes_with_Data/Codes_PulseBat_raw_to_model_features"
python "$prep/step_4_model_inputs.py" --verify
```

## 2. Raw data setup

The [Zenodo dataset (v1.0.0)](https://zenodo.org/records/25284388) is a single 7z archive split into 18 parts. It includes both 68 Ah B6 workbooks and the two Chinese-to-English dictionaries.

### 2.1 Extract the split archive

1. Download all 18 files from `01_RawData_LFP.7z.001` through `01_RawData_LFP.7z.018` into the same folder. Keep the original filenames.
2. Create a `Data` folder in the repository root. In 7-Zip File Manager, select only `01_RawData_LFP.7z.001` and click **Test**. If the test fails, check for missing parts and compare each file's MD5 checksum with the value listed on Zenodo.
3. Once the test passes, select `01_RawData_LFP.7z.001` and click **Extract**. Set the destination to the repository's `Data` folder. 7-Zip reads the remaining parts automatically. The archive already contains the `01_RawData_LFP` folder.

### 2.2 Check the extracted files

Verify that the three cell folders are directly under `Data/01_RawData_LFP/` and that both B6 workbooks are present.

```text
Data/
└── 01_RawData_LFP/
    ├── 20Ah LFP/
    ├── 35Ah LFP/
    ├── 68Ah LFP/
    │   ├── LFP_C_68_B_6_SOC_5-80_Part_1-1_ID_02HCB68111211Y88F0000101.xlsx
    │   ├── LFP_C_68_B_6_SOC_50.5650_Part_1-1_ID_02HCB68111211Y88F0000101.xlsx
    │   └── ... other workbooks
    ├── Chinese_to_English_Dictionary.csv
    └── Chinese_to_English_Dictionary.json
```

Keep the Excel files unchanged. The B6 workbook containing `SOC_5-80` covers the discrete 5%–80% SOC measurements for 68 Ah cell B6 (16 setpoints × 10 pulse widths). These 160 response rows are already included in the distributed model inputs. The workbook containing `SOC_50.5650` records a separate random-SOC measurement.

The two dictionaries are optional references for the original worksheet names, column headings and labels. The scripts read the instrument's original Chinese workstep sheet by name.

## 3. Data coverage

One response row contains a bipolar sequence at one SOC and one pulse width, with five rate features. The aligned column counts the subset of discrete SOC rows from 5% through 75%.

| Format | Cells | Discrete SOC | Random SOC | All response rows | Aligned rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 Ah | 102 | 13,850 | 1,020 | 14,870 | 13,850 |
| 35 Ah | 56 | 8,530 | 560 | 9,090 | 8,260 |
| 68 Ah | 96 | 13,650 | 960 | 14,610 | 13,640 |
| Total | 254 | 36,030 | 2,540 | 38,570 | 35,750 |

The 30 input workbooks contain 192,850 rate-specific feature values when each response is counted once. The aligned grid uses 178,750 of these values. The feature verification command also checks the copies on individual SOC sheets.

Zenodo reports 670,888,642 time-series records after excluding duplicate workbooks and header rows. A response row summarizes a sequence of measurements.

## 4. Measurements and model inputs

The reference target is SOH = Q/Qn, where Q is the measured discharge capacity and Qn is nominal capacity, both in Ah. SOC setpoints use Qn. The measurement protocol covers 5% to 90% SOC in 5 percentage point steps. The maximum setpoint depends on the cell's SOH (Supplementary Table 3). Sample counts and SOH distributions can therefore vary across SOC. Only the common **5% to 75% design grid** enters the aligned single-PE comparisons in Supplementary Note 2.

Each sequence applies positive and negative pulses at 0.5, 1, 1.5, 2 and 2.5 C in ascending order. The ten widths are 30, 50, 70, 100, 300, 500, 700, 1000, 3000 and 5000 ms. Each pulse is followed by a rest lasting 15 pulse widths.

Each workbook represents a cell format and width. Sheets `SOC5`, `SOC10`, etc. contain the discrete setpoints. `SOC ALL` pools records and `SOC TEST RANDOM` contains the separately sampled SOC records. These sheets overlap. Stacking them would duplicate observations.

| Field | Meaning |
| --- | --- |
| `Qn`, `Q`, `SOH`, `SOC` | Nominal and measured capacities, fractional SOH and nominal SOC in percent |
| `U1` … `U41` | Voltage samples in V across the ten pulse blocks and final rest |
| `Fai_*C` | Bipolar response feature ϕ(C) in V, labelled `fai_irrev_*C` in experiment output |

For the five ascending rates, let k = 1, 9, 17, 25 or 33. The distributed feature equals (|U[k+4] − U[k]| + |U[k+8] − U[k+4]|)/2. For example, `Fai_0.5C` uses U1, U5 and U9. Figure 1c converts V to mV. This feature is distinct from the diffusion descriptor in Supplementary Note 7.

### 4.1 Optional regeneration from raw data

Complete the [raw data setup](#2-raw-data-setup) first. For an existing raw collection elsewhere, set `$env:LFP_RAW_ROOT` to the folder containing the three format directories. Run the complete sequence once per format.

```powershell
$prep = "01_Data_preprocessing_codes_with_Data/Codes_PulseBat_raw_to_model_features"
foreach ($capacity in "20Ah","35Ah","68Ah") {
    $env:LFP_FORMAT = "$capacity LFP"
    python "$prep/step_1_extract workstep sheet.py"
    python "$prep/step_2_feature extraction_complete.py"
    python "$prep/step_3_feature collection_complete.py"
    python "$prep/step_4_model_inputs.py" --format $capacity
}
```

Steps 1–3 extract the workstep sheet, collect voltage samples and group them by width and SOC. Step 4 retains complete sequences and exports the model columns to `Data/model_inputs`. The distributed inputs remain separate. Set `$env:DATA_ROOT = (Resolve-Path "Data/model_inputs").Path` to use the regenerated tables.

## 5. Model experiments

Each row below gives the number of conditions **per cell format**. The identifiers describe the two fixed axes of the combinational experiments.

| Protocol | Experiment | Conditions |
| --- | --- | ---: |
| Single PE | 5 rates × 10 widths × 15 SOC levels | 750 |
| Group rates | `soc_width` · 5 groups × 10 widths × 15 SOC levels | 750 |
| Group widths | `soc_crate` · 9 groups × 5 rates × 15 SOC levels | 675 |
| Group SOC | `crate_width` · 10 groups × 5 rates × 10 widths | 500 |

Figures 4 and 5 use the same 5% to 75% SOC grid (5 percentage point steps) for all three cell formats. Measurements outside this range remain in the source workbooks. Each format contributes 750 single-PE conditions, 750 C-rate combinations, 675 width combinations and 500 SOC combinations. Figure 4a uses all 8,025 linear regression results. Figure 4b and Figures 4f–g use 5,775 combinations per model (40,425 results across seven models). Figures 4c–e summarize the linear regression results for each combination group.

For Figure 4, each condition contributes its median test MAE and the standard deviation of test MAE across seeds. Group summaries report the median of each statistic across conditions. Figure 4a reports the percentage reduction relative to the single-PE median for the same format. Figures 4f–g rescale the seven model medians for MAE, MAE standard deviation, inference time per sample and fitting time to 0–100 (lower is better before scaling). The respective weights are 4:2:2:1 and 1:1:1:1.

The predefined SOC groups extend through 70%. The default 2,675 conditions per format give 267,500 evaluations per model and format over seeds 0–99. Each seed uses an 80/20 train/test split shared across models. The default models are linear regression, random forest, XGBoost, Gaussian process regression, MLP, Transformer and Informer. Set `MODELS=linear` for the linear comparisons. For combinations, the distributed tables use Qn and Q as matching keys. Check key uniqueness before using new datasets.

### 5.1 Reproducibility

Use the same workbooks, row order, software versions, thread counts and seeds. Each seed selects the same training and test cells for all seven models within a case. Compare test predictions in `predictions_all.csv` and test MAE in `metrics_by_seed.csv` by model and seed.

- Linear regression, random forest, XGBoost, Gaussian process regression and the scikit-learn MLP run on the CPU. Their predictions and MAE should agree within floating-point precision under the same conditions.
- Transformer and Informer use PyTorch on a GPU when available and otherwise on the CPU. Initial weights and nondeterministic GPU operations can lead to differences in predictions and MAE even with the same split seed.
- Training and inference times depend on hardware and system load.

### 5.2 Reproduce the four examples

The [example outputs](02_Model_Experiment_Codes_with_Data/Data-Model_Experiment_Results_Examples) cover the first 20 Ah case of each protocol. They use seven models and seeds 0, 1 and 2. The archived figure data use the study runs. Timing depends on hardware. Run the following in a fresh PowerShell session.

```powershell
$models = "02_Model_Experiment_Codes_with_Data"
$env:RESULT_BASE_DIR = "$PWD/$models/Reproduced_Model_Results"
$env:MODELS = "linear,rf,xgb,gpr,mlp,transformer,informer"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:SEEDS = "0,1,2"
$env:SLURM_ARRAY_TASK_ID = "0"
$env:PARTS_PER_MATERIAL = "3000"
python "$models/single_feature_experiments/experiment.py"
foreach ($experiment in "soc_width","soc_crate","crate_width") {
    $env:EXPERIMENTS = $experiment
    python "$models/Codes-Combinational_Feature_Experiments/experiment.py"
}
```

For the full study grid, start a fresh shell to clear the example overrides. In each experiment directory create `logs` and submit `sbatch run.sbatch`. The arrays cover tasks 0–287 for single PE and 0–95 for combinations.

## 6. Main figures

Run the panel scripts from the repository root.

```powershell
$fig = "03_Main_Figure_Plotting_Codes_with_Data"
python "$fig/Figure1/Figure1a/Figure1a.py" --from_summary
python "$fig/Figure2/Figure2b/Figure2b.py"
python "$fig/Figure4/run_all_figure4.py"  # Add --out_dir PATH to save all seven panels elsewhere.
python "$fig/Figure5/Figure5a/Figure5a.py"
```

| Figure | Source and interpretation |
| --- | --- |
| 1 | SOH distribution, measurement design, ϕ versus SOH and correlations at 5000 ms. Panel d reports Spearman rank correlations (ρ) between ϕ and SOH, with average ranks for ties. |
| 2 | Single-PE parity plots (a, c) and MAE profiles (b, d) for 20 and 68 Ah cells. |
| 3 | Rate combinations (a, c), matched MAE differences (b, d) and feature importance (e, f). A negative difference indicates lower error than the mean of the constituent single-PE errors. |
| 4 | Strategy and model comparisons (a, b). The panel c script produces c–e. Panels f and g use accuracy-prioritized and balanced weights, respectively (Supplementary Note 6). The scripts read the panel CSVs. |
| 5 | Normalized diffusion descriptor for single PE (a–c) and rate combinations (d–f). The design coordinate uses C-rate times the square root of duration in seconds, with the mean rate for rate groups. Panels b, c, e and f use fixed SOC. The column `linear_r` reports the signed linear correlation of the normalized descriptor with MAE, separately from the rank correlation in Figure 1d. |

Plot scripts can write regenerated CSVs beside the inputs. Use `--out_dir` with individual scripts to keep outputs separate. For panels with a `--results_root` option, supply a complete experiment directory when rebuilding from model results. Otherwise use the included source tables.

## 7. Funding and citation

The [dataset record](https://doi.org/10.5281/zenodo.25284388) lists support from  the European Union's Horizon Europe Marie Skłodowska-Curie Actions (101283078).

The manuscript is currently in preparation. Once the article is published, please cite it if you use this code or dataset in your research.

If you use the dataset, please also cite [Zenodo version 1.0.0](https://doi.org/10.5281/zenodo.25284388). The code is distributed under the [MIT license](LICENSE).
