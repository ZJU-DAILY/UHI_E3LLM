# Baseline References

Official repositories and references for the seven comparative baselines evaluated in the manuscript are listed below.

## Baseline models

| Model | Official repository / library | Reference |
|---|---|---|
| **ARMD** | <https://github.com/daxin007/ARMD> | Gao, J., Cao, Q. & Chen, Y. Auto-regressive moving diffusion models for time series forecasting. *Proc. AAAI Conf. Artif. Intell.* **39**, 16727–16735 (2025). |
| **FilterNet** | <https://github.com/aikunyi/FilterNet> | Yi, K. et al. FilterNet: harnessing frequency filters for time series forecasting. *Adv. Neural Inf. Process. Syst.* **37**, 55115–55140 (2024). |
| **ST-MTM** | <https://github.com/hwseo95/st-mtm> | Seo, H. & Lim, C. ST-MTM: masked time series modeling with seasonal-trend decomposition for time series forecasting. In *Proc. 31st ACM SIGKDD Conf. Knowl. Discov. Data Min.* 1209–1220 (ACM, 2025). |
| **XGBoost** | <https://github.com/dmlc/xgboost> (`xgboost.XGBRegressor`) | Chen, T. & Guestrin, C. XGBoost: a scalable tree boosting system. In *Proc. 22nd ACM SIGKDD Conf. Knowl. Discov. Data Min.* 785–794 (ACM, 2016). |
| **Random Forest** | <https://github.com/scikit-learn/scikit-learn> (`sklearn.ensemble.RandomForestRegressor`) | Breiman, L. Random forests. *Mach. Learn.* **45**, 5–32 (2001). |
| **LightGBM** | <https://github.com/microsoft/LightGBM> (`lightgbm.LGBMRegressor`) | Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. *Adv. Neural Inf. Process. Syst.* **30**, 3146–3154 (2017). |
| **MLP** | <https://github.com/pytorch/pytorch> (`torch.nn`) | Rumelhart, D. E., Hinton, G. E. & Williams, R. J. Learning representations by back-propagating errors. *Nature* **323**, 533–536 (1986). |

## Shared data splits and inputs

All baseline models are trained, validated, and evaluated on the same data partitions and input variables as UHI-E3LLM (see [`docs/DATASET_AND_SPLITS.md`](../docs/DATASET_AND_SPLITS.md) and [`docs/INPUT_FEATURES.md`](../docs/INPUT_FEATURES.md)).
