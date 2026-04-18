from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import warnings
import os

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
DEVICE = 'cpu'
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

POPULAR_SYMBOLS = [
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT', 'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT'
]

COINGECKO_ID_MAP = {
    'BTCUSDT': 'bitcoin',
    'ETHUSDT': 'ethereum',
    'BNBUSDT': 'binancecoin',
    'SOLUSDT': 'solana',
    'XRPUSDT': 'ripple',
    'ADAUSDT': 'cardano',
    'DOGEUSDT': 'dogecoin',
    'AVAXUSDT': 'avalanche-2',
}

FEATURE_COLUMNS = [
    'open', 'high', 'low', 'close', 'volume',
    'return_1', 'return_3', 'return_7',
    'ma_7', 'ma_30', 'rsi_14', 'macd', 'macd_signal',
    'bb_width', 'atr_14',
    'close_lag_1', 'close_lag_2', 'close_lag_3', 'close_lag_5', 'close_lag_7',
    'volume_lag_1', 'volume_lag_2', 'volume_lag_3', 'volume_lag_5', 'volume_lag_7',
    'return_lag_1', 'return_lag_2', 'return_lag_3', 'return_lag_5', 'return_lag_7',
]
REQUIRED_PRICE_COLUMNS = ['timestamp', 'open', 'high', 'low', 'close', 'volume']


@dataclass
class SplitData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(x)
        enc = self.encoder(z)
        return self.fc(enc.mean(dim=1)).squeeze(-1)


COLUMN_ALIASES = {
    'date': 'timestamp',
    'datetime': 'timestamp',
    'time': 'timestamp',
    'open_price': 'open',
    'high_price': 'high',
    'low_price': 'low',
    'close_price': 'close',
    'adj_close': 'close',
    'adjclose': 'close',
    'vol': 'volume',
    'trading_volume': 'volume',
}


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))



def normalise_market_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    for col in df.columns:
        key = col.strip().lower().replace(' ', '_')
        renamed[col] = COLUMN_ALIASES.get(key, key)
    out = df.rename(columns=renamed).copy()
    missing = [col for col in REQUIRED_PRICE_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f'CSV 缺少必要列: {", ".join(missing)}')
    out = out[REQUIRED_PRICE_COLUMNS].copy()
    out['timestamp'] = pd.to_datetime(out['timestamp'], errors='coerce', utc=False)
    for col in ['open', 'high', 'low', 'close', 'volume']:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    out = out.dropna().sort_values('timestamp').drop_duplicates(subset=['timestamp']).reset_index(drop=True)
    if len(out) < 220:
        raise ValueError('数据行数过少，至少需要 220 行有效日线数据。')
    return out



def load_demo_data(symbol: str) -> pd.DataFrame:
    path = DATA_DIR / f'{symbol.lower()}.csv'
    if not path.exists():
        raise FileNotFoundError(f'本地演示数据不存在: {path.name}')
    df = pd.read_csv(path)
    return normalise_market_dataframe(df)


@lru_cache(maxsize=32)
def fetch_binance_klines(symbol: str, lookback_days: int) -> pd.DataFrame:
    url = 'https://api.binance.com/api/v3/klines'
    params = {'symbol': symbol.upper(), 'interval': '1d', 'limit': lookback_days}
    response = requests.get(url, params=params, timeout=12)
    response.raise_for_status()
    raw = response.json()
    if isinstance(raw, dict) and raw.get('code'):
        raise RuntimeError(str(raw))
    df = pd.DataFrame(
        raw,
        columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
            'quote_asset_volume', 'trades', 'taker_base', 'taker_quote', 'ignore',
        ],
    )
    df = df[['open_time', 'open', 'high', 'low', 'close', 'volume']].copy()
    df.columns = REQUIRED_PRICE_COLUMNS
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df.dropna().reset_index(drop=True)



def fetch_coingecko_history(symbol: str, lookback_days: int) -> pd.DataFrame:
    coin_id = COINGECKO_ID_MAP.get(symbol.upper())
    if not coin_id:
        raise ValueError(f'CoinGecko 暂未内置 {symbol} 的映射，请优先使用 Binance 或上传 CSV。')

    base_url = os.getenv('COINGECKO_BASE_URL', 'https://api.coingecko.com/api/v3')
    api_key = os.getenv('COINGECKO_API_KEY')
    headers = {}
    if api_key:
        headers['x-cg-pro-api-key'] = api_key

    now = pd.Timestamp.utcnow()
    start = int((now - pd.Timedelta(days=lookback_days + 5)).timestamp())
    end = int(now.timestamp())

    ohlc_url = f'{base_url}/coins/{coin_id}/ohlc/range'
    ohlc_params = {'vs_currency': 'usd', 'from': start, 'to': end}
    ohlc_resp = requests.get(ohlc_url, params=ohlc_params, headers=headers, timeout=20)
    ohlc_resp.raise_for_status()
    ohlc_data = ohlc_resp.json()
    if not isinstance(ohlc_data, list) or not ohlc_data:
        raise RuntimeError('CoinGecko OHLC 数据为空。')

    ohlc_df = pd.DataFrame(ohlc_data, columns=['timestamp', 'open', 'high', 'low', 'close'])
    ohlc_df['timestamp'] = pd.to_datetime(ohlc_df['timestamp'], unit='ms').dt.floor('D')
    ohlc_df = ohlc_df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')

    market_url = f'{base_url}/coins/{coin_id}/market_chart/range'
    market_params = {'vs_currency': 'usd', 'from': start, 'to': end}
    market_resp = requests.get(market_url, params=market_params, headers=headers, timeout=20)
    market_resp.raise_for_status()
    market_data = market_resp.json()
    vols = market_data.get('total_volumes', []) if isinstance(market_data, dict) else []
    if not vols:
        raise RuntimeError('CoinGecko volume 数据为空。')
    vol_df = pd.DataFrame(vols, columns=['timestamp', 'volume'])
    vol_df['timestamp'] = pd.to_datetime(vol_df['timestamp'], unit='ms').dt.floor('D')
    vol_df = vol_df.groupby('timestamp', as_index=False)['volume'].last()

    merged = ohlc_df.merge(vol_df, on='timestamp', how='left')
    merged['volume'] = merged['volume'].ffill().bfill()
    merged = merged.dropna().tail(lookback_days).reset_index(drop=True)
    return normalise_market_dataframe(merged)



def fetch_market_data(symbol: str, lookback_days: int, provider: str = 'auto') -> tuple[pd.DataFrame, str]:
    p = provider.lower()
    symbol = symbol.upper()
    if p == 'binance':
        return fetch_binance_klines(symbol, lookback_days), 'binance'
    if p == 'coingecko':
        return fetch_coingecko_history(symbol, lookback_days), 'coingecko'
    if p == 'demo':
        return load_demo_data(symbol).tail(lookback_days).reset_index(drop=True), 'demo'
    if p != 'auto':
        raise ValueError(f'不支持的数据源: {provider}')

    try:
        return fetch_binance_klines(symbol, lookback_days), 'binance'
    except Exception:
        try:
            return fetch_coingecko_history(symbol, lookback_days), 'coingecko'
        except Exception:
            return load_demo_data(symbol).tail(lookback_days).reset_index(drop=True), 'demo'



def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)



def compute_macd(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal



def compute_bollinger_width(series: pd.Series, period: int = 20) -> pd.Series:
    ma = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = ma + 2 * std
    lower = ma - 2 * std
    return (upper - lower) / ma.replace(0, np.nan)



def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift(1)).abs()
    low_close = (df['low'] - df['close'].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['return_1'] = out['close'].pct_change(1)
    out['return_3'] = out['close'].pct_change(3)
    out['return_7'] = out['close'].pct_change(7)
    out['ma_7'] = out['close'].rolling(7).mean()
    out['ma_30'] = out['close'].rolling(30).mean()
    out['rsi_14'] = compute_rsi(out['close'])
    out['macd'], out['macd_signal'] = compute_macd(out['close'])
    out['bb_width'] = compute_bollinger_width(out['close'])
    out['atr_14'] = compute_atr(out)
    for lag in [1, 2, 3, 5, 7]:
        out[f'close_lag_{lag}'] = out['close'].shift(lag)
        out[f'volume_lag_{lag}'] = out['volume'].shift(lag)
        out[f'return_lag_{lag}'] = out['return_1'].shift(lag)
    out['target'] = (out['close'].shift(-1) > out['close']).astype(int)
    return out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)



def chronological_split(df: pd.DataFrame) -> SplitData:
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return SplitData(df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy())



def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    return {
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
        'precision': round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        'auc': round(float(auc), 4),
    }



def make_sequence_arrays(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, sequence_length: int):
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLUMNS])
    scaled_train = scaler.transform(train_df[FEATURE_COLUMNS])
    scaled_val = scaler.transform(val_df[FEATURE_COLUMNS])
    scaled_test = scaler.transform(test_df[FEATURE_COLUMNS])

    combined = np.vstack([scaled_train, scaled_val, scaled_test])
    combined_targets = pd.concat([train_df['target'], val_df['target'], test_df['target']]).to_numpy()

    def seq_from_index(start: int, end: int):
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for idx in range(start, end):
            if idx - sequence_length < 0:
                continue
            xs.append(combined[idx-sequence_length:idx])
            ys.append(int(combined_targets[idx]))
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    train_end = len(train_df)
    val_end = train_end + len(val_df)
    x_train, y_train = seq_from_index(sequence_length, train_end)
    x_val, y_val = seq_from_index(train_end, val_end)
    x_test, y_test = seq_from_index(val_end, len(combined))
    return x_train, y_train, x_val, y_val, x_test, y_test, scaler



def train_torch_model(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, epochs: int = 20, lr: float = 1e-3) -> nn.Module:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_train_t = torch.tensor(x_train, device=DEVICE)
    y_train_t = torch.tensor(y_train, device=DEVICE)
    x_val_t = torch.tensor(x_val, device=DEVICE)
    y_val_t = torch.tensor(y_val, device=DEVICE)
    best_state: dict[str, Any] | None = None
    best_val = float('inf')
    patience = 4

    model.to(DEVICE)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_train_t), y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val_t), y_val_t).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 4
        else:
            patience -= 1
            if patience <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model



def run_arima_model(full_df: pd.DataFrame, split: SplitData) -> dict[str, Any]:
    history = pd.concat([split.train['close'], split.val['close']]).reset_index(drop=True)
    y_true = split.test['target'].to_numpy(dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = ARIMA(history, order=(2, 1, 2)).fit()
        forecast_path = np.asarray(fit.forecast(steps=len(split.test)), dtype=float)

    prev = float(history.iloc[-1])
    scale = max(float(np.std(np.diff(history.tail(120)))) if len(history) > 20 else 1.0, 1.0)
    probs: list[float] = []
    for fc in forecast_path:
        probs.append(float(sigmoid((fc - prev) / scale)))
        prev = float(fc)
    metrics = compute_metrics(y_true, np.asarray(probs))

    full_window = full_df['close'].tail(180).reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        final_fit = ARIMA(full_window, order=(2, 1, 2)).fit()
        next_close = float(final_fit.forecast().iloc[0])
    last_close = float(full_df['close'].iloc[-1])
    next_prob = float(sigmoid((next_close - last_close) / max(float(np.std(np.diff(full_window))), 1.0)))
    return {
        'model': 'ARIMA',
        'next_direction': 'UP' if next_prob >= 0.5 else 'DOWN',
        'next_up_probability': round(next_prob, 4),
        'predicted_next_close': round(next_close, 4),
        'last_close': round(last_close, 4),
        'metrics': metrics,
    }



def run_lightgbm_model(full_df: pd.DataFrame, split: SplitData) -> dict[str, Any]:
    model = LGBMClassifier(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_SEED,
        verbose=-1,
        num_threads=1,
    )
    train_val = pd.concat([split.train, split.val])
    model.fit(train_val[FEATURE_COLUMNS], train_val['target'])
    y_prob = model.predict_proba(split.test[FEATURE_COLUMNS])[:, 1]
    metrics = compute_metrics(split.test['target'].to_numpy(), y_prob)

    latest = full_df.iloc[[-1]][FEATURE_COLUMNS]
    next_prob = float(model.predict_proba(latest)[:, 1][0])
    last_close = float(full_df['close'].iloc[-1])
    recent_change = float(full_df['return_1'].iloc[-1])
    next_close = last_close * (1 + recent_change * (0.6 if next_prob >= 0.5 else -0.6))
    return {
        'model': 'LightGBM',
        'next_direction': 'UP' if next_prob >= 0.5 else 'DOWN',
        'next_up_probability': round(next_prob, 4),
        'predicted_next_close': round(float(next_close), 4),
        'last_close': round(last_close, 4),
        'metrics': metrics,
    }



def run_sequence_model(full_df: pd.DataFrame, split: SplitData, model_name: str, sequence_length: int) -> dict[str, Any]:
    x_train, y_train, x_val, y_val, x_test, y_test, scaler = make_sequence_arrays(split.train, split.val, split.test, sequence_length)
    input_dim = x_train.shape[-1]
    model = LSTMClassifier(input_dim) if model_name == 'LSTM' else TransformerClassifier(input_dim)
    model = train_torch_model(model, x_train, y_train, x_val, y_val)
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(torch.tensor(x_test, device=DEVICE))).cpu().numpy()
    metrics = compute_metrics(y_test.astype(int), test_probs)

    scaled = scaler.transform(full_df[FEATURE_COLUMNS])
    latest_seq = scaled[-sequence_length:]
    with torch.no_grad():
        next_prob = float(torch.sigmoid(model(torch.tensor(latest_seq[np.newaxis, :, :], dtype=torch.float32, device=DEVICE))).item())
    last_close = float(full_df['close'].iloc[-1])
    recent_vol = float(full_df['atr_14'].iloc[-1]) if pd.notna(full_df['atr_14'].iloc[-1]) else last_close * 0.01
    next_close = last_close + recent_vol * (0.35 if next_prob >= 0.5 else -0.35)
    return {
        'model': model_name,
        'next_direction': 'UP' if next_prob >= 0.5 else 'DOWN',
        'next_up_probability': round(next_prob, 4),
        'predicted_next_close': round(float(next_close), 4),
        'last_close': round(last_close, 4),
        'metrics': metrics,
    }



def make_common_payload(*, symbol: str, provider: str, full_df: pd.DataFrame, split: SplitData, source_type: str, dataset_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    recent = full_df.tail(60).copy()
    payload = {
        'symbol': symbol,
        'provider': provider,
        'source_type': source_type,
        'sample_window': {
            'start': str(full_df['timestamp'].iloc[0].date()),
            'end': str(full_df['timestamp'].iloc[-1].date()),
            'rows': int(len(full_df)),
        },
        'split': {
            'train_rows': int(len(split.train)),
            'val_rows': int(len(split.val)),
            'test_rows': int(len(split.test)),
            'rule': '70/15/15 chronological split',
        },
        'recent_series': [
            {'date': str(ts.date()), 'close': round(float(close), 4)}
            for ts, close in zip(recent['timestamp'], recent['close'])
        ],
        'feature_groups': [
            'OHLCV', 'returns', 'moving averages', 'RSI', 'MACD', 'Bollinger width', 'ATR', 'lagged close / volume / return'
        ],
        'target': 'next-day direction classification',
    }
    if dataset_meta:
        payload['dataset_meta'] = {
            'dataset_id': dataset_meta['dataset_id'],
            'filename': dataset_meta['original_filename'],
            'rows': dataset_meta['row_count'],
            'start_date': dataset_meta['start_date'],
            'end_date': dataset_meta['end_date'],
            'symbol_hint': dataset_meta.get('symbol_hint'),
        }
    return payload



def prepare_dataset(*, raw_df: pd.DataFrame, symbol: str, provider: str) -> tuple[pd.DataFrame, SplitData, str, str]:
    feat_df = engineer_features(raw_df)
    if len(feat_df) < 180:
        raise ValueError('特征工程后有效样本不足，无法训练模型。')
    split = chronological_split(feat_df)
    return feat_df, split, symbol, provider



def run_single_model(*, raw_df: pd.DataFrame, symbol: str, provider: str, source_type: str, model_name: str, sequence_length: int, dataset_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    feat_df, split, symbol, provider = prepare_dataset(raw_df=raw_df, symbol=symbol, provider=provider)
    common = make_common_payload(symbol=symbol, provider=provider, full_df=feat_df, split=split, source_type=source_type, dataset_meta=dataset_meta)
    if model_name == 'ARIMA':
        result = run_arima_model(feat_df, split)
    elif model_name == 'LightGBM':
        result = run_lightgbm_model(feat_df, split)
    elif model_name in {'LSTM', 'Transformer'}:
        result = run_sequence_model(feat_df, split, model_name, sequence_length)
    else:
        raise ValueError(f'不支持的模型: {model_name}')
    return {**common, 'mode': 'single', 'result': result}



def compare_models(*, raw_df: pd.DataFrame, symbol: str, provider: str, source_type: str, sequence_length: int, dataset_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    feat_df, split, symbol, provider = prepare_dataset(raw_df=raw_df, symbol=symbol, provider=provider)
    common = make_common_payload(symbol=symbol, provider=provider, full_df=feat_df, split=split, source_type=source_type, dataset_meta=dataset_meta)
    results = [
        run_arima_model(feat_df, split),
        run_lightgbm_model(feat_df, split),
        run_sequence_model(feat_df, split, 'LSTM', sequence_length),
        run_sequence_model(feat_df, split, 'Transformer', sequence_length),
    ]
    leaderboard = sorted(results, key=lambda r: (r['metrics']['f1'], r['metrics']['auc']), reverse=True)
    return {**common, 'mode': 'compare', 'results': results, 'leaderboard': leaderboard}
