const state = {
  token: localStorage.getItem('cf_token') || '',
  user: JSON.parse(localStorage.getItem('cf_user') || 'null'),
  authMode: 'login',
  activeTab: 'symbol',
  currentRunId: '',
  currentPayload: null,
  history: [],
  chart: null,
};

const els = {
  authModal: document.getElementById('authModal'),
  authMessage: document.getElementById('authMessage'),
  loginPanel: document.getElementById('loginPanel'),
  registerPanel: document.getElementById('registerPanel'),
  userMenu: document.getElementById('userMenu'),
  userGreeting: document.getElementById('userGreeting'),
  statusBadge: document.getElementById('statusBadge'),
  statusText: document.getElementById('statusText'),
  symbolPreset: document.getElementById('symbolPreset'),
  resultsArea: document.getElementById('resultsArea'),
  summaryBox: document.getElementById('summaryBox'),
  historyArea: document.getElementById('historyArea'),
  datasetSelect: document.getElementById('datasetSelect'),
  priceChart: document.getElementById('priceChart'),
};

function authHeaders() {
  return state.token ? { Authorization: `Bearer ${state.token}` } : {};
}

function setStatus(kind, text) {
  els.statusBadge.className = `status ${kind}`;
  els.statusBadge.textContent = text;
  els.statusText.textContent = text;
}

function formatPct(v) {
  return `${(Number(v) * 100).toFixed(2)}%`;
}

function formatPrice(v) {
  return Number(v).toLocaleString(undefined, { maximumFractionDigits: 4 });
}

function setAuth(token, user) {
  state.token = token || '';
  state.user = user || null;
  if (token) localStorage.setItem('cf_token', token); else localStorage.removeItem('cf_token');
  if (user) localStorage.setItem('cf_user', JSON.stringify(user)); else localStorage.removeItem('cf_user');
  renderUserState();
}

function renderUserState() {
  if (state.user) {
    els.userMenu.classList.remove('hidden');
    els.userGreeting.textContent = `你好，${state.user.username}`;
    document.getElementById('showLoginBtn').classList.add('hidden');
    document.getElementById('showRegisterBtn').classList.add('hidden');
  } else {
    els.userMenu.classList.add('hidden');
    document.getElementById('showLoginBtn').classList.remove('hidden');
    document.getElementById('showRegisterBtn').classList.remove('hidden');
  }
}

function openAuthModal(mode) {
  state.authMode = mode;
  syncAuthMode();
  els.authModal.classList.remove('hidden');
}

function closeAuthModal() {
  els.authModal.classList.add('hidden');
  els.authMessage.textContent = '';
}

function syncAuthMode() {
  document.querySelectorAll('[data-auth-tab]').forEach(btn => btn.classList.toggle('active', btn.dataset.authTab === state.authMode));
  els.loginPanel.classList.toggle('active', state.authMode === 'login');
  els.registerPanel.classList.toggle('active', state.authMode === 'register');
}

function getSelectedSymbol() {
  return document.getElementById('symbolCustom').value.trim().toUpperCase() || els.symbolPreset.value;
}

function syncDataTabs() {
  document.querySelectorAll('[data-tab]').forEach(btn => btn.classList.toggle('active', btn.dataset.tab === state.activeTab));
  document.getElementById('symbolTab').classList.toggle('active', state.activeTab === 'symbol');
  document.getElementById('datasetTab').classList.toggle('active', state.activeTab === 'dataset');
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}), ...authHeaders() };
  const response = await fetch(path, { ...options, headers });
  const isJson = (response.headers.get('content-type') || '').includes('application/json');
  const data = isJson ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = isJson ? (data.detail || JSON.stringify(data)) : data;
    throw new Error(detail || '请求失败');
  }
  return data;
}

function renderChart(series) {
  if (!window.echarts) {
    els.priceChart.innerHTML = '<div class="empty-box">ECharts 未加载，无法绘图。</div>';
    return;
  }
  if (!state.chart) state.chart = echarts.init(els.priceChart);
  const option = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: 20, right: 20, top: 30, bottom: 25, containLabel: true },
    xAxis: { type: 'category', data: series.map(s => s.date), axisLabel: { color: '#aeb8da' } },
    yAxis: { type: 'value', axisLabel: { color: '#aeb8da' }, splitLine: { lineStyle: { color: 'rgba(255,255,255,.08)' } } },
    series: [{ type: 'line', smooth: true, showSymbol: false, data: series.map(s => s.close), areaStyle: { opacity: .1 } }],
  };
  state.chart.setOption(option);
}

function renderSummary(payload) {
  const items = [
    ['数据来源', payload.source_type === 'dataset' ? `上传数据集 / ${payload.dataset_meta?.filename || payload.symbol}` : `${payload.symbol} / ${payload.provider}`],
    ['样本窗口', `${payload.sample_window.start} → ${payload.sample_window.end}（${payload.sample_window.rows} 行）`],
    ['切分方式', `${payload.split.rule} / Train ${payload.split.train_rows} / Val ${payload.split.val_rows} / Test ${payload.split.test_rows}`],
    ['目标', payload.target],
    ['特征组', payload.feature_groups.join('、')],
  ];
  if (payload.run_id) items.push(['保存记录', payload.run_id]);
  if (payload.save_hint) items.push(['保存提示', payload.save_hint]);
  els.summaryBox.className = 'summary-list';
  els.summaryBox.innerHTML = items.map(([k, v]) => `<div class="summary-item"><strong>${k}</strong>${v}</div>`).join('');
}

function resultCard(result, rank = null) {
  const dirClass = result.next_direction === 'UP' ? 'up' : 'down';
  return `
    <article class="result-card">
      <h3>${rank ? `#${rank} ` : ''}${result.model}</h3>
      <div class="result-meta">
        <span class="pill ${dirClass}">${result.next_direction}</span>
        ${rank ? `<span class="pill rank">排行榜</span>` : ''}
      </div>
      <div>上涨概率：<strong>${formatPct(result.next_up_probability)}</strong></div>
      <div>预测下一日价格：<strong>${formatPrice(result.predicted_next_close)}</strong></div>
      <div>最新收盘价：<strong>${formatPrice(result.last_close)}</strong></div>
      <div class="metric-grid">
        <div class="metric"><span>Accuracy</span><strong>${result.metrics.accuracy}</strong></div>
        <div class="metric"><span>Precision</span><strong>${result.metrics.precision}</strong></div>
        <div class="metric"><span>Recall</span><strong>${result.metrics.recall}</strong></div>
        <div class="metric"><span>F1</span><strong>${result.metrics.f1}</strong></div>
        <div class="metric"><span>AUC</span><strong>${result.metrics.auc}</strong></div>
      </div>
    </article>
  `;
}

function renderResults(payload) {
  els.resultsArea.classList.remove('empty-box');
  if (payload.mode === 'single') {
    els.resultsArea.innerHTML = resultCard(payload.result);
  } else {
    els.resultsArea.innerHTML = payload.leaderboard.map((row, idx) => resultCard(row, idx + 1)).join('');
  }
}

function renderHistory(records) {
  state.history = records;
  if (!records.length) {
    els.historyArea.className = 'history-list empty-box';
    els.historyArea.textContent = state.user ? '还没有保存记录。' : '登录后可查看历史记录。';
    return;
  }
  els.historyArea.className = 'history-list';
  els.historyArea.innerHTML = records.map((rec) => {
    const top = rec.payload.mode === 'single' ? rec.payload.result : rec.payload.leaderboard[0];
    return `
      <article class="history-item ${rec.run_id === state.currentRunId ? 'active' : ''}" data-run-id="${rec.run_id}">
        <div class="history-top"><strong>${rec.model}</strong><span>${rec.created_at.replace('T', ' ').replace('+00:00',' UTC')}</span></div>
        <div>来源：${rec.source_type === 'dataset' ? (rec.dataset_id || 'dataset') : rec.symbol}</div>
        <div>最佳结果：${top.model} / ${top.next_direction} / ${formatPct(top.next_up_probability)}</div>
        <div class="muted">Run ID：${rec.run_id}</div>
      </article>
    `;
  }).join('');
  els.historyArea.querySelectorAll('[data-run-id]').forEach(el => {
    el.addEventListener('click', () => {
      const runId = el.dataset.runId;
      const rec = state.history.find(item => item.run_id === runId);
      if (!rec) return;
      state.currentRunId = runId;
      state.currentPayload = rec.payload;
      renderSummary(rec.payload);
      renderResults(rec.payload);
      renderChart(rec.payload.recent_series);
      renderHistory(state.history);
      setStatus('success', `已加载历史记录 ${runId}`);
    });
  });
}

async function loadSymbols() {
  const data = await api('/api/symbols');
  els.symbolPreset.innerHTML = data.symbols.map(s => `<option value="${s}">${s}</option>`).join('');
}

async function loadMe() {
  if (!state.token) return;
  try {
    const data = await api('/api/me');
    setAuth(state.token, data.user);
  } catch {
    setAuth('', null);
  }
}

async function loadDatasets() {
  if (!state.token) {
    els.datasetSelect.innerHTML = '<option value="">请先登录后上传</option>';
    return;
  }
  const data = await api('/api/datasets');
  const options = ['<option value="">请选择数据集</option>'];
  data.datasets.forEach(ds => {
    options.push(`<option value="${ds.dataset_id}">${ds.original_filename} · ${ds.row_count} rows · ${ds.created_at}</option>`);
  });
  els.datasetSelect.innerHTML = options.join('');
}

async function loadHistory() {
  if (!state.token) {
    renderHistory([]);
    return;
  }
  const data = await api('/api/history?limit=20');
  renderHistory(data.history || []);
}

async function registerSubmit() {
  const payload = {
    username: document.getElementById('registerUsername').value.trim(),
    email: document.getElementById('registerEmail').value.trim() || null,
    password: document.getElementById('registerPassword').value,
  };
  try {
    const data = await api('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    setAuth(data.token, data.user);
    els.authMessage.textContent = '注册成功，已自动登录。';
    closeAuthModal();
    await loadDatasets();
    await loadHistory();
    setStatus('success', '注册并登录成功');
  } catch (err) {
    els.authMessage.textContent = err.message;
  }
}

async function loginSubmit() {
  const payload = {
    username: document.getElementById('loginUsername').value.trim(),
    password: document.getElementById('loginPassword').value,
  };
  try {
    const data = await api('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    setAuth(data.token, data.user);
    els.authMessage.textContent = '登录成功。';
    closeAuthModal();
    await loadDatasets();
    await loadHistory();
    setStatus('success', '登录成功');
  } catch (err) {
    els.authMessage.textContent = err.message;
  }
}

async function logout() {
  if (state.token) {
    try { await api('/api/auth/logout', { method: 'POST' }); } catch {}
  }
  setAuth('', null);
  state.currentRunId = '';
  await loadDatasets();
  await loadHistory();
  setStatus('waiting', '已退出登录');
}

async function uploadCsv() {
  if (!state.token) {
    openAuthModal('login');
    return;
  }
  const file = document.getElementById('csvFileInput').files[0];
  if (!file) {
    setStatus('error', '请先选择 CSV 文件');
    return;
  }
  const formData = new FormData();
  formData.append('file', file);
  formData.append('symbol_hint', document.getElementById('symbolHintInput').value.trim().toUpperCase());
  setStatus('running', '正在上传 CSV...');
  try {
    const response = await fetch('/api/upload-csv', { method: 'POST', headers: authHeaders(), body: formData });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '上传失败');
    await loadDatasets();
    els.datasetSelect.value = data.dataset.dataset_id;
    state.activeTab = 'dataset';
    syncDataTabs();
    setStatus('success', `上传成功：${data.dataset.original_filename}`);
  } catch (err) {
    setStatus('error', err.message);
  }
}

function buildPredictPayload() {
  const payload = {
    model: document.getElementById('modelSelect').value,
    lookback_days: Number(document.getElementById('lookbackInput').value),
    sequence_length: Number(document.getElementById('sequenceInput').value),
    save_result: !!state.token,
  };
  if (state.activeTab === 'dataset') {
    return { ...payload, source_type: 'dataset', dataset_id: els.datasetSelect.value };
  }
  return {
    ...payload,
    source_type: 'symbol',
    symbol: getSelectedSymbol(),
    provider: document.getElementById('providerSelect').value,
  };
}

async function runPrediction() {
  const payload = buildPredictPayload();
  if (payload.source_type === 'dataset' && !payload.dataset_id) {
    setStatus('error', '请先选择已上传的数据集');
    return;
  }
  if (payload.source_type === 'symbol' && !payload.symbol) {
    setStatus('error', '请输入交易对');
    return;
  }
  setStatus('running', '正在拉取数据并训练模型...');
  els.resultsArea.className = 'results-grid empty-box';
  els.resultsArea.textContent = '模型运行中';
  try {
    const data = await api('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    state.currentPayload = data;
    state.currentRunId = data.run_id || '';
    renderSummary(data);
    renderResults(data);
    renderChart(data.recent_series);
    if (state.token) await loadHistory();
    setStatus('success', `运行完成：${data.symbol} / ${data.provider}`);
  } catch (err) {
    els.resultsArea.className = 'results-grid empty-box';
    els.resultsArea.textContent = err.message;
    setStatus('error', err.message);
  }
}

function triggerDownload(url) {
  window.open(url, '_blank');
}

function exportCurrent(kind) {
  if (!state.token) {
    openAuthModal('login');
    return;
  }
  if (!state.currentRunId) {
    setStatus('error', '当前没有可导出的保存记录');
    return;
  }
  triggerDownload(`/api/export/run/${state.currentRunId}.${kind}`);
}

function bindEvents() {
  document.getElementById('showLoginBtn').addEventListener('click', () => openAuthModal('login'));
  document.getElementById('showRegisterBtn').addEventListener('click', () => openAuthModal('register'));
  document.getElementById('closeAuthModal').addEventListener('click', closeAuthModal);
  document.querySelectorAll('[data-auth-tab]').forEach(btn => btn.addEventListener('click', () => {
    state.authMode = btn.dataset.authTab;
    syncAuthMode();
  }));
  document.getElementById('loginSubmitBtn').addEventListener('click', loginSubmit);
  document.getElementById('registerSubmitBtn').addEventListener('click', registerSubmit);
  document.getElementById('logoutBtn').addEventListener('click', logout);
  document.getElementById('uploadBtn').addEventListener('click', uploadCsv);
  document.getElementById('refreshDatasetsBtn').addEventListener('click', loadDatasets);
  document.getElementById('refreshHistoryBtn').addEventListener('click', loadHistory);
  document.getElementById('runBtn').addEventListener('click', runPrediction);
  document.getElementById('exportJsonBtn').addEventListener('click', () => exportCurrent('json'));
  document.getElementById('exportCsvBtn').addEventListener('click', () => exportCurrent('csv'));
  document.getElementById('resetBtn').addEventListener('click', () => {
    state.activeTab = 'symbol';
    syncDataTabs();
    els.symbolPreset.value = 'BTCUSDT';
    document.getElementById('symbolCustom').value = '';
    document.getElementById('providerSelect').value = 'auto';
    document.getElementById('modelSelect').value = 'ALL';
    document.getElementById('lookbackInput').value = 420;
    document.getElementById('sequenceInput').value = 20;
    setStatus('waiting', '已恢复默认设置');
  });
  document.querySelectorAll('[data-tab]').forEach(btn => btn.addEventListener('click', () => {
    state.activeTab = btn.dataset.tab;
    syncDataTabs();
  }));
  window.addEventListener('resize', () => { if (state.chart) state.chart.resize(); });
}

(async function init() {
  bindEvents();
  renderUserState();
  syncAuthMode();
  syncDataTabs();
  setStatus('waiting', '等待运行');
  await loadSymbols();
  await loadMe();
  await loadDatasets();
  await loadHistory();
})();
