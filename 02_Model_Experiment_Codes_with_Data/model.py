"""Fit and evaluate SOH regressors on single or combined pulse features."""

import json
import math
import os
import re
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _get_cpu_njobs() -> int:
    """Best-effort: respect Slurm allocation to avoid oversubscription."""
    for key in ("SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        value = os.environ.get(key, "").strip()
        if value.isdigit():
            return max(1, int(value))
    return max(1, (os.cpu_count() or 1))


CPU_NJOBS = _get_cpu_njobs()


class CaseSkippedError(RuntimeError):
    def __init__(self, status: str, message: str, run_dir: Optional[Path] = None):
        super().__init__(message)
        self.status = str(status)
        self.run_dir = Path(run_dir) if run_dir is not None else None


_TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    _TORCH_AVAILABLE = True
except Exception:
    _TORCH_AVAILABLE = False


WIDTHS_MS = [30, 50, 70, 100, 300, 500, 700, 1000, 3000, 5000]
SOC_LEVELS_TO_70 = list(range(5, 75, 5))
C_RATES = ["0.5C", "1C", "1.5C", "2C", "2.5C"]
FEATURES = [f"Fai_{rate}" for rate in C_RATES]


def _now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime())


def _safe_name(value: Any) -> str:
    text = re.sub(r"[^\w\-\.\s]+", "_", str(value))
    text = text.strip().replace(" ", "_")
    return text


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return ("{:.6g}".format(float(value))).rstrip("0").rstrip(".")


def normalize_rate_label(value: Any) -> str:
    text = str(value).strip().upper().replace(" ", "")
    if not text:
        raise ValueError("Empty C-rate value.")
    if text.endswith("C"):
        text = text[:-1]
    text = text.rstrip("%")
    number = float(text)
    return "{}C".format(_format_number(number))


BASE_DIR = Path(__file__).resolve().parent
ENV_DATA_ROOT = os.environ.get("DATA_ROOT", "").strip()
ENV_OUT_DIR = os.environ.get("OUT_DIR", "").strip()

CONFIG = dict(
    data_root=ENV_DATA_ROOT if ENV_DATA_ROOT else None,
    material="20Ah LFP",
    width_ms=5000,
    soc=50,
    label_col="SOH",
    feature_spec=dict(mode="single", name="single__fai_irrev_2C", column="Fai_2C"),
    test_size=0.2,
    seeds=list(range(100)),
    models=["linear", "rf", "xgb", "gpr", "mlp", "transformer", "informer"],
    standardize=True,
    perm_repeats=10,
    topk_featimp=50,
    torch_device="auto",
    torch_epochs=200,
    torch_batch_size=64,
    torch_lr=1e-3,
    torch_weight_decay=1e-6,
    torch_patience=30,
    torch_seed_offset=12345,
    out_dir=ENV_OUT_DIR if ENV_OUT_DIR else str((BASE_DIR / "Results").resolve()),
    show_progress=True,
)


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_data_root(cfg: Dict[str, Any], project_root: Path) -> Path:
    default = project_root / "01_Data_preprocessing_codes_with_Data/Data_Model_Input_Feature_Tables"
    path = Path(cfg.get("data_root") or default).expanduser()
    if not path.is_absolute():
        path = project_root / path
    if not path.is_dir():
        raise FileNotFoundError(f"Missing feature tables: {path}")
    return path.resolve()


def resolve_run_dir(cfg: Dict[str, Any], run_tag: str) -> Path:
    out_dir = Path(cfg["out_dir"]).expanduser()
    out_dir = (script_dir() / out_dir).resolve() if not out_dir.is_absolute() else out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def find_xlsx(data_root: Path, material: str, width_ms: int) -> Path:
    path = data_root / material / f"LFP_{material.split()[0]}_W_{width_ms}.xlsx"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def resolve_feature_spec(cfg: Dict[str, Any]) -> Dict[str, Any]:
    spec = dict(cfg["feature_spec"])
    if spec["mode"] == "single":
        if spec["column"] not in FEATURES:
            raise ValueError(f"Select a column from {FEATURES}")
    elif spec["mode"] == "grid_family":
        rates = [normalize_rate_label(rate) for rate in spec["c_rates"]]
        if not rates or not set(rates).issubset(C_RATES):
            raise ValueError(f"Select rates from {C_RATES}")
        spec["c_rates"] = rates
    else:
        raise ValueError(f"Unknown mode: {spec['mode']}")
    return spec


def load_dataset(cfg, data_root, feature_spec):
    material = cfg["material"]
    single = feature_spec["mode"] == "single"
    widths = [cfg["width_ms"]] if single else feature_spec["widths_ms"]
    socs = [cfg["soc"]] if single else feature_spec["socs"]
    rates = [] if single else feature_spec["c_rates"]
    columns = [feature_spec["column"]] if single else [f"Fai_{rate}" for rate in rates]
    keys = ["Qn", "Q"]
    blocks = []
    merged = None
    features = []
    for width in widths:
        path = find_xlsx(data_root, material, width)
        with pd.ExcelFile(path, engine="openpyxl") as book:
            for soc in socs:
                sheet = f"SOC{soc}"
                frame = book.parse(sheet, usecols=keys + ["SOH", "SOC"] + columns)
                if frame.duplicated(keys).any():
                    raise ValueError(f"Ambiguous cell keys in {path.name}, {sheet}")
                names = [col.replace("Fai_", "fai_irrev_") for col in columns]
                labels = names if single else [f"{name}__W{width}__SOC{soc}" for name in names]
                block = frame.rename(columns=dict(zip(columns, labels)))
                if merged is None:
                    merged = block[keys + ["SOH"] + (["SOC"] if single else []) + labels]
                else:
                    merged = merged.merge(block[keys + ["SOH"] + labels], on=keys,
                                          how="inner", validate="one_to_one", suffixes=("", "_check"))
                    if not np.allclose(merged["SOH"], merged.pop("SOH_check"), atol=1e-8, rtol=0):
                        raise ValueError(f"SOH mismatch in {path.name}, {sheet}")
                features.extend(labels)
                blocks.append(dict(width_ms=width, soc=soc, xlsx=str(path), sheet=sheet,
                                   n_features=len(columns), matched_feature_preview=names))
    if merged is None:
        raise ValueError("No pulse conditions selected")
    merged = merged.dropna(subset=["SOH"] + features).reset_index(drop=True)
    meta = merged[keys + (["SOC"] if single else [])]
    info = dict(mode=feature_spec["mode"], block_count=len(blocks), blocks=blocks,
                widths_ms=widths, socs=socs, c_rates=rates, merge_keys=keys)
    return merged[features], merged["SOH"], features, "SOH", meta, info


def metric_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def summarize_metrics(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    rows = []
    for model_name, group in df.groupby("model"):
        row = {"model": model_name}
        for column in columns:
            row["{}_median".format(column)] = float(np.median(group[column].values))
            row["{}_std".format(column)] = float(np.std(group[column].values, ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def native_importance(estimator: Any, model_name: str, feature_names: Sequence[str]) -> Optional[pd.DataFrame]:
    model_key = model_name.lower()
    if model_key == "linear" and hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_).reshape(-1)
        df = pd.DataFrame({"feature": feature_names, "importance": np.abs(coef), "signed": coef})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)
    if model_key == "rf" and hasattr(estimator, "feature_importances_"):
        importance = np.asarray(estimator.feature_importances_).reshape(-1)
        df = pd.DataFrame({"feature": feature_names, "importance": importance})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)
    if model_key == "xgb":
        try:
            booster = estimator.get_booster()
            scores = booster.get_score(importance_type="gain")
            importance = np.zeros(len(feature_names), dtype=float)
            for key, value in scores.items():
                match = re.match(r"f(\d+)", key)
                if match:
                    index = int(match.group(1))
                    if 0 <= index < len(importance):
                        importance[index] = float(value)
            df = pd.DataFrame({"feature": feature_names, "importance": importance})
            return df.sort_values("importance", ascending=False).reset_index(drop=True)
        except Exception:
            return None
    return None


def permutation_importance_df(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    def _neg_mae(estimator: Any, X_values: np.ndarray, y_values: np.ndarray) -> float:
        pred = estimator.predict(X_values)
        return -metric_mae(y_values, pred)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=_neg_mae,
        n_repeats=int(n_repeats),
        random_state=int(seed),
        n_jobs=CPU_NJOBS,
    )
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def summarize_featimp(all_seed_imp: Sequence[pd.DataFrame], topk: Optional[int]) -> pd.DataFrame:
    pieces = []
    for seed_index, frame in enumerate(all_seed_imp):
        block = frame[["feature", "importance"]].copy()
        block["seed_idx"] = seed_index
        pieces.append(block)
    all_df = pd.concat(pieces, axis=0, ignore_index=True)
    agg = all_df.groupby("feature")["importance"].agg(["median", "std", "mean"]).reset_index()
    agg = agg.sort_values("median", ascending=False).reset_index(drop=True)
    agg = agg.rename(
        columns={
            "median": "importance_median",
            "std": "importance_std",
            "mean": "importance_mean",
        }
    )
    if topk is not None:
        agg = agg.head(int(topk)).reset_index(drop=True)
    return agg


def _resolve_torch_device(cfg: Dict[str, Any]) -> str:
    mode = str(cfg.get("torch_device", "auto")).lower()
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
    return "cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"


class _TabTransformerNet(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, nhead: int = 4, num_layers: int = 3, dim_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.value_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_features, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x = x.unsqueeze(-1)
        hidden = self.value_proj(x) + self.pos_emb
        hidden = self.encoder(hidden)
        hidden = hidden.mean(dim=1)
        return self.head(hidden).squeeze(-1)


class _InformerLiteNet(nn.Module):
    def __init__(self, n_features: int, d_model: int = 64, nhead: int = 4, num_layers: int = 4, dim_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.value_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_features, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        x = x.unsqueeze(-1)
        hidden = self.value_proj(x) + self.pos_emb
        hidden = self.encoder(hidden)
        hidden = hidden.mean(dim=1)
        return self.head(hidden).squeeze(-1)


class TorchRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, net: nn.Module, cfg: Dict[str, Any], seed: int):
        if not _TORCH_AVAILABLE:
            raise ImportError("torch not available.")

        self.cfg = cfg
        self.seed = int(seed)
        self.device = _resolve_torch_device(cfg)
        self.epochs = int(cfg.get("torch_epochs", 200))
        self.batch_size = int(cfg.get("torch_batch_size", 64))
        self.lr = float(cfg.get("torch_lr", 1e-3))
        self.weight_decay = float(cfg.get("torch_weight_decay", 1e-6))
        self.patience = int(cfg.get("torch_patience", 30))
        self.seed_offset = int(cfg.get("torch_seed_offset", 12345))
        self.net = net.to(self.device)
        self.is_fitted_ = False
        self.n_features_in_ = None
        try:
            torch.set_num_threads(int(CPU_NJOBS))
            torch.set_num_interop_threads(int(min(4, CPU_NJOBS)))
        except Exception:
            pass

    def _set_seed(self) -> None:
        seed_value = int(self.seed + self.seed_offset)
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchRegressor":
        self._set_seed()

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        self.n_features_in_ = int(X.shape[1])

        n = int(len(y))
        indices = np.arange(n)
        rng = np.random.RandomState(self.seed)
        rng.shuffle(indices)
        n_val = max(1, int(0.15 * n))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_val = X[val_idx]
        y_val = y[val_idx]

        ds_train = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        ds_val = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
        pin_memory = self.device == "cuda"
        dl_train = DataLoader(ds_train, batch_size=self.batch_size, shuffle=True, drop_last=False, num_workers=0, pin_memory=pin_memory)
        dl_val = DataLoader(ds_val, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=0, pin_memory=pin_memory)

        optimizer = optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        bad_epochs = 0

        for _ in range(self.epochs):
            self.net.train()
            for xb, yb in dl_train:
                xb = xb.to(self.device, non_blocking=pin_memory)
                yb = yb.to(self.device, non_blocking=pin_memory).view(-1)
                optimizer.zero_grad(set_to_none=True)
                pred = self.net(xb).view(-1)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()

            self.net.eval()
            with torch.no_grad():
                losses = []
                for xb, yb in dl_val:
                    xb = xb.to(self.device, non_blocking=pin_memory)
                    yb = yb.to(self.device, non_blocking=pin_memory).view(-1)
                    pred = self.net(xb).view(-1)
                    losses.append(loss_fn(pred, yb).item())
                val_loss = float(np.mean(losses)) if losses else float("inf")

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_state = dict((key, value.detach().cpu().clone()) for key, value in self.net.state_dict().items())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("TorchRegressor not fit yet.")

        X = np.asarray(X, dtype=np.float32)
        ds = TensorDataset(torch.from_numpy(X))
        pin_memory = self.device == "cuda"
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=0, pin_memory=pin_memory)

        self.net.eval()
        outputs = []
        with torch.no_grad():
            for (xb,) in dl:
                xb = xb.to(self.device, non_blocking=pin_memory)
                pred = self.net(xb).view(-1).detach().cpu().numpy()
                outputs.append(pred)
        return np.concatenate(outputs, axis=0)


def build_model(name: str, random_state: int, n_features: int, cfg: Dict[str, Any]) -> Any:
    name = name.lower().strip()

    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(n_estimators=600, random_state=random_state, n_jobs=CPU_NJOBS, min_samples_leaf=1)
    if name == "gpr":
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1e-5)
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=random_state)
    if name == "mlp":
        validation_fraction = 0.15
        early_stopping = True
        train_size_hint = cfg.get("_train_size_hint")
        min_train_for_validation = int(math.ceil(2.0 / validation_fraction))
        if train_size_hint is not None and int(train_size_hint) < min_train_for_validation:
            early_stopping = False
        return MLPRegressor(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-5,
            batch_size=64,
            learning_rate="adaptive",
            learning_rate_init=1e-3,
            max_iter=5000,
            random_state=random_state,
            early_stopping=early_stopping,
            n_iter_no_change=50,
            validation_fraction=validation_fraction,
        )
    if name == "xgb":
        try:
            import xgboost as xgb
        except Exception as exc:
            raise ImportError("xgboost not installed. Install xgboost or remove 'xgb' from models.") from exc
        return xgb.XGBRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=CPU_NJOBS,
            objective="reg:squarederror",
        )
    if name == "transformer":
        if not _TORCH_AVAILABLE:
            raise ImportError("torch not installed; cannot run transformer.")
        net = _TabTransformerNet(n_features=n_features, d_model=64, nhead=4, num_layers=3, dim_ff=128, dropout=0.1)
        return TorchRegressor(net=net, cfg=cfg, seed=random_state)
    if name == "informer":
        if not _TORCH_AVAILABLE:
            raise ImportError("torch not installed; cannot run informer.")
        net = _InformerLiteNet(n_features=n_features, d_model=64, nhead=4, num_layers=4, dim_ff=256, dropout=0.1)
        return TorchRegressor(net=net, cfg=cfg, seed=random_state)
    raise ValueError("Unknown model: {}".format(name))


def prog(message: str, enabled: bool = True) -> None:
    if enabled:
        print(message, flush=True)


def run(cfg: Dict[str, Any]) -> Path:
    project_root = BASE_DIR.parent
    data_root = resolve_data_root(cfg, project_root)
    show_progress = bool(cfg.get("show_progress", True))
    material = str(cfg["material"])

    feature_spec_resolved = resolve_feature_spec(cfg)
    feature_spec_public = feature_spec_resolved
    case_name = feature_spec_resolved["name"]
    feat_tag = _safe_name(case_name)
    mode = feature_spec_resolved["mode"]

    if mode == "grid_family":
        run_tag = "{}__{}__{}".format(_now_ts(), _safe_name(material), _safe_name(case_name))
    else:
        run_tag = "{}__{}__W{}__SOC{}__{}".format(
            _now_ts(),
            _safe_name(material),
            int(cfg["width_ms"]),
            int(cfg["soc"]),
            _safe_name(case_name),
        )

    run_dir = resolve_run_dir(cfg, run_tag)

    cfg_dump = dict(cfg)
    if mode != "single":
        cfg_dump.pop("width_ms", None)
        cfg_dump.pop("soc", None)
    cfg_dump["project_root_resolved"] = str(project_root)
    cfg_dump["data_root_resolved"] = str(data_root)
    cfg_dump["feature_spec_resolved"] = feature_spec_public
    (run_dir / "config.json").write_text(json.dumps(cfg_dump, indent=2, ensure_ascii=False), encoding="utf-8")

    Xdf, yser, feature_cols, label_col, meta_df, data_info = load_dataset(
        cfg=cfg,
        data_root=data_root,
        feature_spec=feature_spec_resolved,
    )

    X = Xdf.values.astype(float)
    y = yser.values.astype(float)
    sample_indices = np.arange(len(y))

    data_summary = dict(
        material=material,
        label_col=label_col,
        n_samples=int(len(yser)),
        n_features=int(len(feature_cols)),
        features=feature_cols,
        feature_spec=feature_spec_public,
        data_mode=data_info["mode"],
        block_count=int(data_info["block_count"]),
        blocks=data_info["blocks"],
        merge_keys=data_info["merge_keys"],
        y_min=float(np.min(y)) if len(y) else None,
        y_max=float(np.max(y)) if len(y) else None,
        y_mean=float(np.mean(y)) if len(y) else None,
        y_std=float(np.std(y)) if len(y) else None,
        torch_available=_TORCH_AVAILABLE,
    )
    (run_dir / "Exp_summary.json").write_text(json.dumps(data_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def _write_case_status(status: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload = dict(
            case_name=case_name,
            feature_tag=feat_tag,
            feature_name=feature_spec_resolved.get("name", ""),
            material=material,
            status=str(status),
            reason=str(reason),
            run_dir=str(run_dir),
        )
        if extra:
            payload.update(extra)
        (run_dir / "case_status.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        summary_payload = dict(data_summary)
        summary_payload["case_status"] = str(status)
        summary_payload["case_status_reason"] = str(reason)
        if extra:
            summary_payload.update(extra)
        (run_dir / "Exp_summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if len(y) < 2:
        reason = "Insufficient usable samples after filtering and merge: n_samples={}".format(len(y))
        _write_case_status(
            "unsupported_insufficient_samples",
            reason,
            extra=dict(n_samples=int(len(y)), n_features=int(X.shape[1])),
        )
        prog("[SKIP] {}".format(reason), show_progress)
        raise CaseSkippedError("unsupported_insufficient_samples", reason, run_dir=run_dir)

    seeds = list(cfg["seeds"])
    models = [str(model).lower().strip() for model in cfg["models"]]
    if not set(models).issubset(CONFIG["models"]):
        raise ValueError(f"Select models from {CONFIG['models']}")
    test_size = float(cfg["test_size"])
    standardize = bool(cfg.get("standardize", True))
    perm_repeats = int(cfg.get("perm_repeats", 10))
    topk_featimp = cfg.get("topk_featimp", 50)

    prog("[INFO] Data mode: {} | material={} | N={} | d={}".format(data_info["mode"], material, len(y), X.shape[1]), show_progress)
    prog("[INFO] FeatureSpec: {}".format(feature_spec_resolved), show_progress)
    prog("[INFO] Output dir: {}".format(run_dir), show_progress)
    if ("transformer" in models or "informer" in models) and (not _TORCH_AVAILABLE):
        prog("[WARN] torch not available: transformer/informer will be skipped.", show_progress)

    metrics_rows = []
    prediction_rows = []
    featimp_rows = []
    featimp_summary_rows = []
    model_failure_rows = []

    total_jobs = len(models) * len(seeds)
    done_jobs = 0

    for model_name in models:
        try:
            _ = build_model(model_name, random_state=0, n_features=X.shape[1], cfg=cfg)
        except Exception as exc:
            msg = "{}".format(exc)
            warnings.warn("[SKIP] {}: {}".format(model_name, msg))
            prog("[SKIP] {}: {}".format(model_name, msg), show_progress)
            model_failure_rows.append(
                dict(
                    case_name=case_name,
                    feature_tag=feat_tag,
                    feature_name=feature_spec_resolved.get("name", ""),
                    model=model_name,
                    seed="",
                    stage="build_model_precheck",
                    error_type=type(exc).__name__,
                    error_message=msg,
                    traceback="",
                )
            )
            continue

        featimp_by_seed = []

        for seed in seeds:
            done_jobs += 1
            prog("[{}/{}] Train/Test -> model={} | seed={}".format(done_jobs, total_jobs, model_name, seed), show_progress)
            try:
                idx_train, idx_test = train_test_split(sample_indices, test_size=test_size, random_state=seed, shuffle=True)
                X_train = X[idx_train]
                X_test = X[idx_test]
                y_train = y[idx_train]
                y_test = y[idx_test]

                cfg_for_model = dict(cfg)
                cfg_for_model["_train_size_hint"] = int(len(y_train))
                estimator = build_model(model_name, random_state=seed, n_features=X.shape[1], cfg=cfg_for_model)
                need_scaler = standardize and (model_name in ["linear", "gpr", "mlp", "transformer", "informer"])
                model = Pipeline([("scaler", StandardScaler()), ("est", estimator)]) if need_scaler and model_name not in ["rf", "xgb"] else estimator

                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                t1 = time.perf_counter()

                y_pred_train = model.predict(X_train)

                t2 = time.perf_counter()
                y_pred_test = model.predict(X_test)
                t3 = time.perf_counter()

                fit_time_s = float(t1 - t0)
                pred_time_test_s = float(t3 - t2)
                fit_ms_per_train_sample = fit_time_s / max(len(y_train), 1) * 1000.0
                pred_us_per_test_sample = pred_time_test_s / max(len(y_test), 1) * 1e6

                metrics_rows.append(
                    dict(
                        case_name=case_name,
                        feature_tag=feat_tag,
                        feature_name=feature_spec_resolved.get("name", ""),
                        model=model_name,
                        seed=seed,
                        n_train=len(y_train),
                        n_test=len(y_test),
                        mae_train=metric_mae(y_train, y_pred_train),
                        mae_test=metric_mae(y_test, y_pred_test),
                        fit_time_s=fit_time_s,
                        pred_time_test_s=pred_time_test_s,
                        fit_ms_per_train_sample=fit_ms_per_train_sample,
                        pred_us_per_test_sample=pred_us_per_test_sample,
                    )
                )

                def _pred_df(split: str, idx_values: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
                    base = meta_df.iloc[idx_values].reset_index(drop=True).copy()
                    pred_df = pd.DataFrame(
                        {
                            "sample_idx": idx_values,
                            "case_name": case_name,
                            "feature_tag": feat_tag,
                            "feature_name": feature_spec_resolved.get("name", ""),
                            "model": model_name,
                            "seed": seed,
                            "split": split,
                            "y_true": np.asarray(y_true).reshape(-1),
                            "y_pred": np.asarray(y_pred).reshape(-1),
                        }
                    )
                    pred_df["err"] = pred_df["y_pred"] - pred_df["y_true"]
                    pred_df["abs_err"] = np.abs(pred_df["err"])
                    if not base.empty:
                        pred_df = pd.concat([base, pred_df], axis=1)
                    return pred_df

                prediction_rows.append(_pred_df("train", idx_train, y_train, y_pred_train))
                prediction_rows.append(_pred_df("test", idx_test, y_test, y_pred_test))

                core_estimator = model.named_steps["est"] if hasattr(model, "named_steps") else model
                featimp_df = native_importance(core_estimator, model_name, feature_cols)
                if featimp_df is None:
                    featimp_df = permutation_importance_df(model, X_test, y_test, feature_cols, perm_repeats, seed)

                featimp_df["case_name"] = case_name
                featimp_df["feature_tag"] = feat_tag
                featimp_df["feature_name"] = feature_spec_resolved.get("name", "")
                featimp_df["model"] = model_name
                featimp_df["seed"] = seed
                featimp_rows.append(featimp_df.copy())
                featimp_by_seed.append(featimp_df.copy())

                prog(
                    "        test: MAE={:.6g} | fit={:.3f} ms/sample | pred={:.1f} us/sample".format(
                        metrics_rows[-1]["mae_test"],
                        metrics_rows[-1]["fit_ms_per_train_sample"],
                        metrics_rows[-1]["pred_us_per_test_sample"],
                    ),
                    show_progress,
                )
            except Exception as exc:
                msg = "{}".format(exc)
                model_failure_rows.append(
                    dict(
                        case_name=case_name,
                        feature_tag=feat_tag,
                        feature_name=feature_spec_resolved.get("name", ""),
                        model=model_name,
                        seed=seed,
                        stage="fit_or_predict",
                        error_type=type(exc).__name__,
                        error_message=msg,
                        traceback=traceback.format_exc(),
                    )
                )
                prog("        [MODEL-FAIL] {} seed={} -> {}".format(model_name, seed, msg), show_progress)
                continue

        if featimp_by_seed:
            summary_df = summarize_featimp(featimp_by_seed, topk=topk_featimp)
            summary_df.insert(0, "case_name", case_name)
            summary_df.insert(1, "feature_tag", feat_tag)
            summary_df.insert(2, "feature_name", feature_spec_resolved.get("name", ""))
            summary_df.insert(3, "model", model_name)
            featimp_summary_rows.append(summary_df)

    if model_failure_rows:
        pd.DataFrame(model_failure_rows).to_csv(run_dir / "model_failures.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    if metrics_df.empty:
        reason = "No model completed successfully for this case."
        _write_case_status(
            "all_models_failed",
            reason,
            extra=dict(model_failure_count=int(len(model_failure_rows)), n_samples=int(len(y)), n_features=int(X.shape[1])),
        )
        raise CaseSkippedError("all_models_failed", reason, run_dir=run_dir)

    metrics_df.to_csv(run_dir / "metrics_by_seed.csv", index=False)

    summary_columns = [
        "mae_test",
        "mae_train",
        "fit_time_s", "pred_time_test_s",
        "fit_ms_per_train_sample", "pred_us_per_test_sample",
    ]
    metrics_summary = summarize_metrics(metrics_df, summary_columns)
    metrics_summary.insert(0, "case_name", case_name)
    metrics_summary.insert(1, "feature_tag", feat_tag)
    metrics_summary.insert(2, "feature_name", feature_spec_resolved.get("name", ""))
    metrics_summary.to_csv(run_dir / "metrics_summary.csv", index=False)

    predictions_all = pd.concat(prediction_rows, ignore_index=True)
    predictions_all.to_csv(run_dir / "predictions_all.csv", index=False)

    featimp_all = pd.concat(featimp_rows, ignore_index=True)
    featimp_all.to_csv(run_dir / "featimp_all.csv", index=False)

    if featimp_summary_rows:
        featimp_summary_all = pd.concat(featimp_summary_rows, ignore_index=True)
    else:
        featimp_summary_all = pd.DataFrame(columns=["case_name", "feature_tag", "feature_name", "model"])
    featimp_summary_all.to_csv(run_dir / "featimp_summary_all_models.csv", index=False)

    if model_failure_rows:
        _write_case_status(
            "completed_with_model_failures",
            "At least one model/seed failed; see model_failures.csv",
            extra=dict(model_failure_count=int(len(model_failure_rows)), successful_metric_rows=int(len(metrics_rows))),
        )
    else:
        _write_case_status(
            "completed",
            "All requested model/seed runs completed.",
            extra=dict(successful_metric_rows=int(len(metrics_rows))),
        )

    prog("\n=== DONE ===", show_progress)
    prog("Run dir: {}".format(run_dir), show_progress)
    prog(
        "Saved: config.json, Exp_summary.json, predictions_all.csv, featimp_all.csv, featimp_summary_all_models.csv, metrics_by_seed.csv, metrics_summary.csv",
        show_progress,
    )

    return run_dir
