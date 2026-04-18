# CryptoForecast Pro — Final Launch Edition

这是在论文原型基础上继续升级的一版“最终上线版”项目。

## 这版新增了什么

- 用户注册、登录、登出
- 个人历史预测记录
- 个人上传 CSV 数据集
- JSON / CSV 结果导出
- 更正式的首页与产品化布局
- ECharts 图表展示
- 多数据源：`auto / binance / coingecko / demo / uploaded_csv`
- 自动回退逻辑：优先 Binance，失败再尝试 CoinGecko，再回退 demo

## 保留的论文核心逻辑

- BTC / ETH 日频 OHLCV 思路
- 统一技术指标特征工程
- 70 / 15 / 15 chronological split
- ARIMA、LightGBM、LSTM、Transformer 比较

## 项目结构

```text
crypto_forecast_final/
├── app/
│   ├── auth.py
│   ├── forecasting.py
│   ├── main.py
│   └── storage.py
├── data/
├── frontend/
├── runtime/
├── uploads/
├── Dockerfile
├── Procfile
├── render.yaml
├── .env.example
├── requirements.txt
└── README.md
```

## 本地运行

```bash
cd crypto_forecast_final
python -m venv .venv
source .venv/bin/activate  # Windows 用 .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

打开：

```text
http://127.0.0.1:8000
```

## 环境变量

可选环境变量：

- `COINGECKO_API_KEY`：如果你有 CoinGecko Pro / Demo key，可以放这里
- `COINGECKO_BASE_URL`：默认是 `https://api.coingecko.com/api/v3`

如果不设置，系统仍会优先尝试 Binance；Binance 不可达时再尝试 CoinGecko 公共基址；都不可用时，BTC / ETH 会回退到本地 demo 数据。

## CSV 格式要求

至少包含以下列：

- `timestamp` 或 `date`
- `open`
- `high`
- `low`
- `close`
- `volume`

建议使用日频数据，且至少提供 220 行有效记录。

## 账户与安全说明

这版实现了轻量用户系统：

- 密码使用 PBKDF2-HMAC-SHA256 加盐哈希
- 登录后生成 token session
- 历史记录、上传数据集和导出接口都按用户隔离

这已经足够用于课程展示和答辩，但如果你后续要正式商用，建议进一步接入：

- 邮箱验证
- 忘记密码流程
- 刷新令牌
- HTTPS 反向代理
- 更严格的权限与审计日志

## 部署

### Render

仓库根目录已经带有：

- `render.yaml`
- `Procfile`

推到 GitHub 后，可直接在 Render 里连仓库部署。

### Docker

```bash
docker build -t crypto-forecast-pro .
docker run -p 8000:8000 crypto-forecast-pro
```

## 上线时最重要的注意事项

默认情况下：

- SQLite 数据库在 `runtime/app.db`
- 上传文件在 `uploads/`

如果你的云平台文件系统不是持久化的，这些内容在重启或重新部署后可能丢失。正式上线请绑定持久卷，或把数据库改成 PostgreSQL / MySQL，把文件改成对象存储。
