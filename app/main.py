from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .auth import create_login_session, hash_password, logout_token, optional_current_user, require_current_user, verify_password
from .forecasting import (
    POPULAR_SYMBOLS,
    compare_models,
    fetch_market_data,
    normalise_market_dataframe,
    run_single_model,
)
from .storage import (
    UPLOADS_DIR,
    create_user,
    get_prediction_run,
    get_uploaded_dataset,
    get_user_by_username,
    list_prediction_runs,
    list_uploaded_datasets,
    save_prediction_run,
    save_uploaded_dataset,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / 'frontend'

app = FastAPI(
    title='Crypto Forecast Final Edition',
    description='最终上线版：支持登录、用户账户、图表库、多数据源、导出结果与更正式首页。',
    version='3.0.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
app.mount('/static', StaticFiles(directory=str(FRONTEND_DIR)), name='static')


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    email: str | None = None
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


class ForecastRequest(BaseModel):
    source_type: Literal['symbol', 'dataset'] = 'symbol'
    symbol: str | None = 'BTCUSDT'
    dataset_id: str | None = None
    provider: Literal['auto', 'binance', 'coingecko', 'demo'] = 'auto'
    model: Literal['ARIMA', 'LightGBM', 'LSTM', 'Transformer', 'ALL'] = 'ALL'
    lookback_days: int = Field(default=420, ge=220, le=2000)
    sequence_length: int = Field(default=20, ge=10, le=90)
    save_result: bool = True

    @model_validator(mode='after')
    def validate_source(self):
        if self.source_type == 'dataset' and not self.dataset_id:
            raise ValueError('source_type=dataset 时必须传 dataset_id')
        if self.source_type == 'symbol' and not self.symbol:
            raise ValueError('source_type=symbol 时必须传 symbol')
        return self


@app.get('/')
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / 'index.html')


@app.get('/api/health')
def health() -> dict:
    return {'status': 'ok', 'version': '3.0.0'}


@app.get('/api/thesis-meta')
def thesis_meta() -> dict:
    return {
        'title': 'Cryptocurrency Price Forecasting: A Comparative Study of Time Series Models',
        'thesis_assets': ['BTC', 'ETH'],
        'supported_symbols': POPULAR_SYMBOLS,
        'providers': ['auto', 'binance', 'coingecko', 'demo', 'uploaded_csv'],
        'target': 'next-day direction classification',
        'split': '70/15/15 chronological',
        'feature_groups': ['OHLCV', 'returns', 'moving averages', 'RSI', 'MACD', 'Bollinger Band width', 'ATR', 'lagged features'],
        'models': ['ARIMA', 'LightGBM', 'LSTM', 'Transformer'],
        'deployment': ['Dockerfile', 'render.yaml', 'Procfile'],
    }


@app.post('/api/auth/register')
def register(req: RegisterRequest) -> dict:
    if get_user_by_username(req.username):
        raise HTTPException(status_code=400, detail='用户名已存在。')
    user = create_user(username=req.username, email=req.email, password_hash=hash_password(req.password))
    session = create_login_session(user['user_id'])
    return {
        'message': '注册成功',
        'token': session['token'],
        'expires_at': session['expires_at'],
        'user': {'user_id': user['user_id'], 'username': user['username'], 'email': user['email'], 'created_at': user['created_at']},
    }


@app.post('/api/auth/login')
def login(req: LoginRequest) -> dict:
    user = get_user_by_username(req.username)
    if not user or not verify_password(req.password, user['password_hash']):
        raise HTTPException(status_code=401, detail='用户名或密码错误。')
    session = create_login_session(user['user_id'])
    return {
        'message': '登录成功',
        'token': session['token'],
        'expires_at': session['expires_at'],
        'user': {'user_id': user['user_id'], 'username': user['username'], 'email': user['email'], 'created_at': user['created_at']},
    }


@app.post('/api/auth/logout')
def logout(authorization: str | None = Header(default=None)) -> dict:
    logout_token(authorization)
    return {'message': '已退出登录'}


@app.get('/api/me')
def me(user: dict = Depends(require_current_user)) -> dict:
    return {'user': {'user_id': user['user_id'], 'username': user['username'], 'email': user['email'], 'created_at': user['created_at']}}


@app.get('/api/symbols')
def symbols() -> dict:
    return {'symbols': POPULAR_SYMBOLS}


@app.post('/api/upload-csv')
async def upload_csv(
    file: UploadFile = File(...),
    symbol_hint: str | None = Form(default=None),
    user: dict = Depends(require_current_user),
) -> dict:
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(status_code=400, detail='请上传 CSV 文件。')

    safe_name = file.filename.replace(' ', '_')
    temp_path = UPLOADS_DIR / f'temp_{user["user_id"]}_{safe_name}'
    with temp_path.open('wb') as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        df = pd.read_csv(temp_path)
        clean = normalise_market_dataframe(df)
        final_name = f'dataset_{user["user_id"]}_{temp_path.stem}.csv'
        final_path = UPLOADS_DIR / final_name
        clean.to_csv(final_path, index=False)
        temp_path.unlink(missing_ok=True)
        meta = save_uploaded_dataset(
            user_id=user['user_id'],
            original_filename=file.filename,
            saved_path=final_path,
            symbol_hint=(symbol_hint or '').upper() or None,
            row_count=int(len(clean)),
            start_date=str(clean['timestamp'].iloc[0].date()),
            end_date=str(clean['timestamp'].iloc[-1].date()),
        )
        return {'message': '上传成功', 'dataset': meta}
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get('/api/datasets')
def datasets(limit: int = 50, user: dict = Depends(require_current_user)) -> dict:
    return {'datasets': list_uploaded_datasets(user['user_id'], limit=limit)}


@app.get('/api/history')
def history(limit: int = 50, user: dict = Depends(require_current_user)) -> dict:
    return {'history': list_prediction_runs(user['user_id'], limit=limit)}


@app.post('/api/predict')
def predict(req: ForecastRequest, user: dict | None = Depends(optional_current_user)) -> dict:
    try:
        if req.source_type == 'dataset':
            if not user:
                raise HTTPException(status_code=401, detail='上传数据集预测需要先登录。')
            dataset_meta = get_uploaded_dataset(req.dataset_id or '', user['user_id'])
            if not dataset_meta:
                raise HTTPException(status_code=404, detail='未找到该数据集。')
            df = pd.read_csv(dataset_meta['saved_path'])
            raw_df = normalise_market_dataframe(df).tail(req.lookback_days).reset_index(drop=True)
            symbol = dataset_meta.get('symbol_hint') or 'CUSTOM'
            provider = 'uploaded_csv'
        else:
            raw_df, provider = fetch_market_data(req.symbol or 'BTCUSDT', req.lookback_days, req.provider)
            dataset_meta = None
            symbol = (req.symbol or 'BTCUSDT').upper()

        if req.model == 'ALL':
            payload = compare_models(
                raw_df=raw_df,
                symbol=symbol,
                provider=provider,
                source_type=req.source_type,
                sequence_length=req.sequence_length,
                dataset_meta=dataset_meta,
            )
        else:
            payload = run_single_model(
                raw_df=raw_df,
                symbol=symbol,
                provider=provider,
                source_type=req.source_type,
                model_name=req.model,
                sequence_length=req.sequence_length,
                dataset_meta=dataset_meta,
            )

        if req.save_result and user:
            run_id = save_prediction_run(
                user_id=user['user_id'],
                source_type=req.source_type,
                symbol=payload.get('symbol'),
                dataset_id=req.dataset_id,
                provider=provider,
                model=req.model,
                lookback_days=req.lookback_days,
                sequence_length=req.sequence_length,
                payload=payload,
            )
            payload['run_id'] = run_id
        elif req.save_result and not user:
            payload['save_hint'] = '未登录，结果未保存。登录后可保存历史记录与导出。'
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get('/api/export/run/{run_id}.json')
def export_run_json(run_id: str, user: dict = Depends(require_current_user)) -> JSONResponse:
    record = get_prediction_run(run_id, user['user_id'])
    if not record:
        raise HTTPException(status_code=404, detail='未找到该记录。')
    return JSONResponse(content=record)


@app.get('/api/export/run/{run_id}.csv')
def export_run_csv(run_id: str, user: dict = Depends(require_current_user)) -> StreamingResponse:
    record = get_prediction_run(run_id, user['user_id'])
    if not record:
        raise HTTPException(status_code=404, detail='未找到该记录。')
    payload = record['payload']
    rows: list[dict] = []
    if payload['mode'] == 'single':
        result = payload['result']
        rows.append({
            'run_id': record['run_id'],
            'model': result['model'],
            'symbol': payload['symbol'],
            'provider': payload['provider'],
            'next_direction': result['next_direction'],
            'next_up_probability': result['next_up_probability'],
            'predicted_next_close': result['predicted_next_close'],
            'last_close': result['last_close'],
            **result['metrics'],
        })
    else:
        for rank, result in enumerate(payload['leaderboard'], start=1):
            rows.append({
                'run_id': record['run_id'],
                'rank': rank,
                'model': result['model'],
                'symbol': payload['symbol'],
                'provider': payload['provider'],
                'next_direction': result['next_direction'],
                'next_up_probability': result['next_up_probability'],
                'predicted_next_close': result['predicted_next_close'],
                'last_close': result['last_close'],
                **result['metrics'],
            })
    df = pd.DataFrame(rows)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="{run_id}.csv"'},
    )
