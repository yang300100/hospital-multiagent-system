/**
 * 心脏疾病患者身体跟踪监控 — 前端逻辑
 * 实时 Chart.js 图表 + Socket.IO 数据更新 + 告警管理
 */

(function () {
    'use strict';

    // ======================================================================
    // 状态
    // ======================================================================
    const state = {
        patientId: '',
        condition: 'normal',
        monitoring: false,
        socket: null,
        connected: false,
        vitalsData: { heart_rate: [], spo2: [], bp_systolic: [], bp_diastolic: [], temperature: [], ecg: [] },
        maxDataPoints: 60,  // 保留最近 60 个数据点（60 秒 @ 1Hz）
        alerts: [],
        alertAudio: null,
        // 设备选择状态
        selectedDeviceId: '',
        selectedDevice: null,
        devices: [],
        // 缓存最近一次完整的生命体征数据（防止多设备交替推送导致显示闪烁）
        _lastVitals: { heart_rate: null, spo2: null, bp_systolic: null, bp_diastolic: null, temperature: null, ecg_abnormal: false },
    };

    // ======================================================================
    // Chart.js 实例
    // ======================================================================
    let charts = {};

    function createChart(canvasId, type, label, color, yMin, yMax) {
        const ctx = document.getElementById(canvasId).getContext('2d');
        return new Chart(ctx, {
            type: type,
            data: {
                labels: [],
                datasets: [{
                    label: label,
                    data: [],
                    borderColor: color,
                    backgroundColor: color.replace(')', ',0.1)').replace('rgb', 'rgba'),
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.3,
                    fill: true,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 200 },
                scales: {
                    x: { display: true, ticks: { color: '#718096', maxTicksLimit: 10, font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { min: yMin, max: yMax, ticks: { color: '#718096', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                },
                plugins: {
                    legend: { display: false },
                },
            },
        });
    }

    function createBPChart(canvasId) {
        const ctx = document.getElementById(canvasId).getContext('2d');
        return new Chart(ctx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: '收缩压', data: [], borderColor: 'rgb(237,137,54)', backgroundColor: 'rgba(237,137,54,0.1)', borderWidth: 2, pointRadius: 0, tension: 0.3, fill: true },
                    { label: '舒张压', data: [], borderColor: 'rgb(160,174,192)', backgroundColor: 'rgba(160,174,192,0.1)', borderWidth: 2, pointRadius: 0, tension: 0.3, fill: true },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 200 },
                scales: {
                    x: { display: true, ticks: { color: '#718096', maxTicksLimit: 10, font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { min: 40, max: 200, ticks: { color: '#718096', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                },
                plugins: { legend: { display: true, labels: { color: '#a0aec0', font: { size: 10 }, boxWidth: 12 } } },
            },
        });
    }

    function createECGChart(canvasId) {
        var ctx = document.getElementById(canvasId).getContext('2d');
        return new Chart(ctx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'ECG',
                    data: [],
                    borderColor: 'rgb(72,187,120)',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    tension: 0,
                    fill: false,
                    // 平滑锯齿线，适合 ECG 波形
                    stepped: false,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,  // 关闭动画避免波形撕裂
                scales: {
                    x: {
                        display: false  // 隐藏 x 轴标签（无需显示采样点序号）
                    },
                    y: {
                        min: -1.8,
                        max: 1.8,
                        ticks: { color: '#718096', font: { size: 10 } },
                        grid: { color: 'rgba(255,255,255,0.08)' },
                    },
                },
                plugins: { legend: { display: false } },
            },
        });
    }

    function initCharts() {
        charts.hr = createChart('chartHR', 'line', I18N.t('monitor.heartRate'), 'rgb(229,62,62)', 30, 180);
        charts.spo2 = createChart('chartSpO2', 'line', I18N.t('monitor.spo2'), 'rgb(66,153,225)', 80, 100);
        charts.bp = createBPChart('chartBP');
        charts.temp = createChart('chartTemp', 'line', I18N.t('monitor.temperature'), 'rgb(236,201,75)', 34, 41);
        charts.ecg = createECGChart('chartECG');
    }

    function destroyCharts() {
        Object.values(charts).forEach(c => { try { c.destroy(); } catch (e) { /* ignore */ } });
        charts = {};
    }

    // ======================================================================
    // 图表数据更新
    // ======================================================================

    function updateChart(chart, label, value) {
        chart.data.labels.push(label);
        chart.data.datasets[0].data.push(value);
        if (chart.data.labels.length > state.maxDataPoints) {
            chart.data.labels.shift();
            chart.data.datasets[0].data.shift();
        }
        chart.update('none');
    }

    function updateBPChart(label, systolic, diastolic) {
        charts.bp.data.labels.push(label);
        charts.bp.data.datasets[0].data.push(systolic);
        charts.bp.data.datasets[1].data.push(diastolic);
        if (charts.bp.data.labels.length > state.maxDataPoints) {
            charts.bp.data.labels.shift();
            charts.bp.data.datasets[0].data.shift();
            charts.bp.data.datasets[1].data.shift();
        }
        charts.bp.update('none');
    }

    // ECG 图表更新节流 — 最多每 500ms 渲染一次，防止高频数据引起画面撕裂
    var _lastEcgUpdateTime = 0;

    function updateECGChart(waveform) {
        if (!waveform) return;

        // 节流：500ms 内只更新一次
        var now = Date.now();
        if (now - _lastEcgUpdateTime < 500) return;
        _lastEcgUpdateTime = now;

        // 兼容两种 ECG 波形数据格式:
        // 1) 数组 [0.12, 0.34, ...] — WearableSimulator 单导联波形
        // 2) 字典 {"I": [...], "II": [...], ...} — ECGMonitorDevice 多导联波形
        var flatWaveform;
        if (Array.isArray(waveform)) {
            flatWaveform = waveform;
        } else if (typeof waveform === 'object') {
            // 多导联格式: 优先取 II 导联（最常用临床导联），其次取第一个导联
            flatWaveform = waveform['II'] || waveform['ii'] || waveform['I'] || waveform['i'];
            if (!flatWaveform) {
                // 取第一个可用的导联
                var firstKey = Object.keys(waveform)[0];
                flatWaveform = firstKey ? waveform[firstKey] : null;
            }
        }
        if (!flatWaveform || !flatWaveform.length) return;

        // 限制波形点数，避免过长导致渲染性能问题
        var maxPoints = 200;
        if (flatWaveform.length > maxPoints) {
            var step = Math.floor(flatWaveform.length / maxPoints);
            var sampled = [];
            for (var i = 0; i < flatWaveform.length; i += step) {
                sampled.push(flatWaveform[i]);
            }
            flatWaveform = sampled;
        }

        // ECG 使用独立波形数据 — 替换全部 labels 和 data
        var labels = flatWaveform.map(function (_, i) { return i; });
        charts.ecg.data.labels = labels;
        charts.ecg.data.datasets[0].data = flatWaveform;
        charts.ecg.update('none');
    }

    function getTimeLabel() {
        const now = new Date();
        return now.getHours().toString().padStart(2, '0') + ':' +
               now.getMinutes().toString().padStart(2, '0') + ':' +
               now.getSeconds().toString().padStart(2, '0');
    }

    // ======================================================================
    // Socket.IO
    // ======================================================================

    function connectSocket() {
        if (state.socket) {
            state.socket.disconnect();
        }
        state.socket = io();
        state.socket.on('connect', () => {
            state.connected = true;
            updateConnectionBadge();
            console.log('[Monitor] Socket.IO 已连接');
            // 如果已有活跃患者，重新订阅
            if (state.patientId && state.monitoring) {
                state.socket.emit('monitor_subscribe', { patient_id: state.patientId });
            }
        });
        state.socket.on('disconnect', () => {
            state.connected = false;
            updateConnectionBadge();
            console.log('[Monitor] Socket.IO 已断开');
        });

        // 实时体征数据
        state.socket.on('vital_sign_update', (reading) => {
            onVitalSignUpdate(reading);
        });

        // 告警
        state.socket.on('alert_triggered', (alert) => {
            onAlertTriggered(alert);
        });

        // 订阅确认
        state.socket.on('monitor_subscribed', (data) => {
            console.log('[Monitor] 已订阅:', data.patient_id);
        });

        // 设备状态变更
        state.socket.on('device_status_changed', (data) => {
            console.log('[Monitor] 设备状态变更:', data.device_id, data.old_status, '->', data.new_status);
            // 立即更新选中设备的状态和按钮（如果状态变更的是当前选中的设备）
            if (data.device && data.device_id === state.selectedDeviceId) {
                state.selectedDevice = data.device;
                _lastLocalUpdateTime = Date.now();
                updateDeviceSelectionUI();
            }
            refreshAllDevices();
        });

        // 设备注册事件
        state.socket.on('device_registered', (data) => {
            console.log('[Monitor] 新设备注册:', data.device);
            refreshAllDevices();
        });

        // 设备控制操作结果
        state.socket.on('device_control_result', (data) => {
            console.log('[Monitor] 设备控制结果:', data.device_id, data.action, data.success);
            if (!data.success) {
                console.warn('[Monitor] 设备操作失败:', data.action);
            }
            // 立即更新选中设备的状态和按钮（如果操作的是当前选中的设备）
            if (data.device && data.device_id === state.selectedDeviceId) {
                state.selectedDevice = data.device;
                _lastLocalUpdateTime = Date.now();
                updateDeviceSelectionUI();
            }
            refreshAllDevices();
        });

        // 病情切换
        state.socket.on('condition_changed', (data) => {
            console.log('[Monitor] 病情已切换:', data);
        });
    }

    function updateConnectionBadge() {
        const badge = document.getElementById('connectionBadge');
        if (!badge) return;
        if (state.connected) {
            badge.className = 'badge badge-connected';
            badge.innerHTML = '<i class="fas fa-circle"></i> ' + I18N.t('monitor.connected');
        } else {
            badge.className = 'badge badge-disconnected';
            badge.innerHTML = '<i class="fas fa-circle"></i> ' + I18N.t('monitor.disconnected');
        }
    }

    // ======================================================================
    // 数据处理
    // ======================================================================

    function onVitalSignUpdate(reading) {
        if (!state.monitoring) return;

        // 合并缓存：当 ECG 设备发送不完整数据（缺 SpO₂/BP/Temp）时，
        // 用上次缓存的值补齐，防止显示闪烁和图表断裂
        if (reading.heart_rate != null) state._lastVitals.heart_rate = reading.heart_rate;
        if (reading.spo2 != null) state._lastVitals.spo2 = reading.spo2;
        if (reading.bp_systolic != null) state._lastVitals.bp_systolic = reading.bp_systolic;
        if (reading.bp_diastolic != null) state._lastVitals.bp_diastolic = reading.bp_diastolic;
        if (reading.temperature != null) state._lastVitals.temperature = reading.temperature;
        if (reading.ecg_abnormal != null) state._lastVitals.ecg_abnormal = reading.ecg_abnormal;

        var merged = {
            heart_rate: reading.heart_rate != null ? reading.heart_rate : state._lastVitals.heart_rate,
            spo2: reading.spo2 != null ? reading.spo2 : state._lastVitals.spo2,
            bp_systolic: reading.bp_systolic != null ? reading.bp_systolic : state._lastVitals.bp_systolic,
            bp_diastolic: reading.bp_diastolic != null ? reading.bp_diastolic : state._lastVitals.bp_diastolic,
            temperature: reading.temperature != null ? reading.temperature : state._lastVitals.temperature,
            ecg_abnormal: reading.ecg_abnormal != null ? reading.ecg_abnormal : state._lastVitals.ecg_abnormal,
        };

        var timeLabel = getTimeLabel();

        // 仅在实际有新值时才更新对应图表，避免在 ECG 设备的空数据上增加空洞点
        if (reading.heart_rate != null) {
            updateChart(charts.hr, timeLabel, reading.heart_rate);
        }
        if (reading.spo2 != null) {
            updateChart(charts.spo2, timeLabel, reading.spo2);
        }
        if (reading.bp_systolic != null && reading.bp_diastolic != null) {
            updateBPChart(timeLabel, reading.bp_systolic, reading.bp_diastolic);
        }
        if (reading.temperature != null) {
            updateChart(charts.temp, timeLabel, reading.temperature);
        }

        // ECG 波形：当 ECG 设备在传输时，优先用它专用的 lead_ii_waveform；
        // 当只有 WearableSimulator 时（空数组或小数组），尝试用 ecg_waveform
        var ecgData = reading.lead_ii_waveform || reading.ecg_waveform;
        if (ecgData) {
            if (Array.isArray(ecgData) && ecgData.length > 0) {
                updateECGChart(ecgData);
            } else if (typeof ecgData === 'object' && Object.keys(ecgData).length > 0) {
                updateECGChart(ecgData);
            }
        }

        // 用合并后的完整数据显示患者信息卡（不再闪烁为 "--"）
        updatePatientVitalDisplay(merged);
    }

    function updatePatientVitalDisplay(reading) {
        const infoDiv = document.getElementById('patientInfo');
        if (!infoDiv) return;
        const hr = reading.heart_rate != null ? reading.heart_rate + ' bpm' : '--';
        const spo2 = reading.spo2 != null ? reading.spo2 + '%' : '--';
        const bp = (reading.bp_systolic != null && reading.bp_diastolic != null)
            ? reading.bp_systolic + '/' + reading.bp_diastolic + ' mmHg' : '--';
        const temp = reading.temperature != null ? reading.temperature + '°C' : '--';
        const ecgStatus = reading.ecg_abnormal ? '<span style="color:#e53e3e;">⚠ ' + I18N.t('monitor.abnormal') + '</span>' : '<span style="color:#48bb78;">✓ ' + I18N.t('monitor.normal') + '</span>';

        infoDiv.innerHTML = `
            <p><strong>${I18N.t('monitor.vitalData')}</strong></p>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:13px;">
                <div>❤️ ${I18N.t('monitor.heartRate')}: <span style="color:#e53e3e;font-weight:700;">${hr}</span></div>
                <div>🫁 ${I18N.t('monitor.spo2')}: <span style="color:#4299e1;font-weight:700;">${spo2}</span></div>
                <div>💉 ${I18N.t('monitor.bloodPressure')}: <span style="color:#ed8936;font-weight:700;">${bp}</span></div>
                <div>🌡️ ${I18N.t('monitor.temperature')}: <span style="color:#ecc94b;font-weight:700;">${temp}</span></div>
                <div>📊 ${I18N.t('monitor.ecg')}: ${ecgStatus}</div>
            </div>
        `;
    }

    function onAlertTriggered(alert) {
        state.alerts.unshift(alert);
        if (state.alerts.length > 100) state.alerts.pop();
        renderAlerts();

        // 播放提示音（仅高危告警）
        if (alert.severity === 'critical') {
            playAlertSound();
        }
    }

    function playAlertSound() {
        try {
            if (!state.alertAudio) {
                state.alertAudio = new Audio('data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACAf39/f4B/f3+AgH9/f3+Af39/gIB/f39/gH9/f4CAf39/f4B/f3+AgH9/f3+Af39/gIB/f39/gH9/f4CAf39/f4B/f3+AgH9/f3+Af39/gIB/f39/gH9/f4CAf39/f4B/f38=');
                state.alertAudio.volume = 0.3;
            }
            state.alertAudio.play().catch(() => {});
        } catch (e) { /* ignore */ }
    }

    // ======================================================================
    // 告警渲染
    // ======================================================================

    function renderAlerts() {
        const list = document.getElementById('alertList');
        const count = document.getElementById('alertCount');
        if (!list || !count) return;

        count.textContent = state.alerts.length;
        if (state.alerts.length === 0) {
            list.innerHTML = '<p class="placeholder">' + I18N.t('monitor.noAlerts') + '</p>';
            return;
        }

        const html = state.alerts.slice(0, 30).map(a => {
            const sevClass = a.severity || 'info';
            const sevLabel = { critical: '危急', warning: '警告', info: '提示' }[sevClass] || sevClass;
            const time = (a.timestamp_utc || '').substring(11, 19) || '--:--:--';
            const vitalInfo = a.vital_snapshot
                ? `HR:${a.vital_snapshot.heart_rate || '--'} SpO₂:${a.vital_snapshot.spo2 || '--'} BP:${a.vital_snapshot.bp_systolic || '--'}/${a.vital_snapshot.bp_diastolic || '--'}`
                : '';
            return `
            <div class="alert-card ${sevClass}">
                <div class="alert-header">
                    <span class="alert-type">${escapeHtml(a.alert_type || '?')}</span>
                    <span class="alert-severity ${sevClass}-sev">${sevLabel}</span>
                </div>
                <div class="alert-message">${escapeHtml(a.message || '')}</div>
                <div class="alert-vitals">${escapeHtml(vitalInfo)}</div>
                <div class="alert-time">${time}</div>
            </div>`;
        }).join('');

        list.innerHTML = html;
    }

    // ======================================================================
    // REST API 交互
    // ======================================================================

    async function apiCall(url, method = 'GET', body = null) {
        const opts = { method, headers: { 'Content-Type': 'application/json' } };
        if (body) opts.body = JSON.stringify(body);
        const resp = await fetch(url, opts);
        return resp.json();
    }

    async function loadPatients() {
        try {
            const data = await apiCall('/api/monitor/patients');
            const select = document.getElementById('patientSelect');
            if (select && data.patients) {
                select.innerHTML = '<option value="">' + I18N.t('monitor.selectPatient') + '</option>' +
                    data.patients.map(p =>
                        `<option value="${escapeHtml(p.patient_id)}">${escapeHtml(p.name || p.patient_id)} ${p.is_monitored ? '🟢' : ''}</option>`
                    ).join('');
            }
        } catch (e) {
            console.error('加载患者列表失败:', e);
        }
    }

    async function loadConditions() {
        try {
            const data = await apiCall('/api/monitor/conditions');
            const select = document.getElementById('conditionSelect');
            if (select && data.conditions) {
                select.innerHTML = data.conditions.map(c =>
                    `<option value="${escapeHtml(c.id)}" ${c.id === 'normal' ? 'selected' : ''}>${escapeHtml(c.label)}</option>`
                ).join('');
            }
        } catch (e) {
            console.error('加载病情列表失败:', e);
        }
    }

    // ======================================================================
    // 按钮操作
    // ======================================================================

    window.startMonitoring = async function () {
        const patientId = document.getElementById('patientSelect').value;
        const condition = document.getElementById('conditionSelect').value;
        if (!patientId) { alert(I18N.t('monitor.selectPatient')); return; }

        try {
            const data = await apiCall('/api/monitor/start', 'POST', { patient_id: patientId, condition });
            if (data.status === 'success') {
                state.patientId = patientId;
                state.condition = condition;
                state.monitoring = true;
                state.alerts = [];
                resetCharts();
                updateButtons();
                renderAlerts();

                // 如果有选中的外部设备, 也启动该设备的数据流
                if (state.selectedDeviceId && state.socket && state.connected) {
                    state.socket.emit('monitor_control_device', {
                        device_id: state.selectedDeviceId,
                        action: 'start',
                        kwargs: { patient_id: patientId, condition: condition }
                    });
                    console.log('[Monitor] 已启动选中设备:', state.selectedDeviceId);
                }

                // Socket.IO 订阅
                if (state.socket && state.connected) {
                    state.socket.emit('monitor_subscribe', { patient_id: patientId });
                }

                // 加载患者信息
                loadPatientInfo(patientId);
                console.log('[Monitor] 已启动监护:', patientId, condition);
            } else {
                alert(I18N.t('common.error') + ': ' + (data.message || ''));
            }
        } catch (e) {
            console.error('启动监护失败:', e);
            alert(I18N.t('common.error'));
        }
    };

    window.stopMonitoring = async function () {
        if (!state.patientId) return;
        try {
            await apiCall('/api/monitor/stop', 'POST', { patient_id: state.patientId });
            if (state.socket) {
                state.socket.emit('monitor_unsubscribe', { patient_id: state.patientId });
            }
            state.monitoring = false;
            updateButtons();
            console.log('[Monitor] 已停止监护');
        } catch (e) {
            console.error('停止监护失败:', e);
        }
    };

    window.analyzeTrends = async function () {
        if (!state.patientId) return;
        const btn = document.getElementById('btnAnalyze');
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> ' + I18N.t('common.loading');
        try {
            const data = await apiCall('/api/monitor/analyze_trends', 'POST', {
                patient_id: state.patientId,
                time_window_seconds: 300,
            });
            renderAnalysis(data);
        } catch (e) {
            console.error('趋势分析失败:', e);
            alert(I18N.t('common.error'));
        } finally {
            btn.disabled = false;
            btn.innerHTML = '<i class="fas fa-brain"></i> ' + I18N.t('monitor.trendAnalysis');
        }
    };

    window.generateReport = async function () {
        if (!state.patientId) return;
        const btn = document.getElementById('btnReport');
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> ' + I18N.t('common.loading');
        try {
            const data = await apiCall('/api/monitor/generate_report', 'POST', {
                patient_id: state.patientId,
            });
            renderReport(data);
        } catch (e) {
            console.error('生成报告失败:', e);
            alert(I18N.t('common.error'));
        } finally {
            btn.disabled = false;
            btn.innerHTML = '<i class="fas fa-file-medical-alt"></i> ' + I18N.t('monitor.generateReport');
        }
    };

    // ======================================================================
    // UI 更新
    // ======================================================================

    function updateButtons() {
        const btnStart = document.getElementById('btnStart');
        const btnStop = document.getElementById('btnStop');
        const btnAnalyze = document.getElementById('btnAnalyze');
        const btnReport = document.getElementById('btnReport');
        if (btnStart) btnStart.disabled = state.monitoring;
        if (btnStop) btnStop.disabled = !state.monitoring;
        if (btnAnalyze) btnAnalyze.disabled = !state.monitoring;
        if (btnReport) btnReport.disabled = !state.monitoring;
    }

    function resetCharts() {
        destroyCharts();
        initCharts();
        // 清空生命体征缓存，避免旧数据残留
        state._lastVitals = { heart_rate: null, spo2: null, bp_systolic: null, bp_diastolic: null, temperature: null, ecg_abnormal: false };
    }

    async function loadPatientInfo(patientId) {
        try {
            const data = await apiCall('/api/patient/' + patientId + '/profile');
            if (data.status === 'success') {
                const info = data.info || {};
                document.getElementById('patientInfo').innerHTML = `
                    <p><strong>${escapeHtml(info.name || I18N.t('common.noData'))}</strong></p>
                    <p>年龄: ${escapeHtml(String(info.age || I18N.t('common.noData')))} | 电话: ${escapeHtml(info.phone || I18N.t('common.noData'))}</p>
                    <p>诊断历史: ${data.diagnoses ? data.diagnoses.length + ' 条' : I18N.t('common.noData')}</p>
                `;
            }
        } catch (e) {
            console.error('加载患者信息失败:', e);
        }
    }

    function renderAnalysis(data) {
        const panel = document.getElementById('analysisPanel');
        const content = document.getElementById('analysisContent');
        if (!panel || !content) return;
        panel.style.display = 'block';

        const analysis = data.trend_analysis || {};
        const summary = data.vital_signs_summary || {};
        const riskLevel = analysis.risk_level || 'unknown';

        let html = '';
        if (riskLevel !== 'unknown') {
            html += `<span class="risk-badge ${riskLevel}">${riskLevel.toUpperCase()}</span>`;
        }
        if (analysis.pattern_summary) {
            html += `<p style="color:#e2e8f0;margin:8px 0;">${escapeHtml(analysis.pattern_summary)}</p>`;
        }
        if (analysis.trend_direction) {
            html += `<p style="color:#a0aec0;font-size:13px;">趋势方向: ${escapeHtml(analysis.trend_direction)}</p>`;
        }
        if (analysis.key_findings && analysis.key_findings.length) {
            html += '<p class="section-title">关键发现</p>';
            analysis.key_findings.forEach(f => {
                html += `<div class="finding-item">🔍 ${escapeHtml(f)}</div>`;
            });
        }
        if (analysis.recommendations && analysis.recommendations.length) {
            html += '<p class="section-title">建议</p>';
            analysis.recommendations.forEach(r => {
                html += `<div class="finding-item">💡 ${escapeHtml(r)}</div>`;
            });
        }
        if (summary.total_readings) {
            html += `<p class="section-title">${I18N.t('monitor.vitalData')}</p>`;
            html += `<p style="font-size:12px;color:#718096;">共 ${summary.total_readings} 条读数</p>`;
        }

        content.innerHTML = html;
    }

    function renderReport(data) {
        const panel = document.getElementById('reportPanel');
        const content = document.getElementById('reportContent');
        if (!panel || !content) return;
        panel.style.display = 'block';

        const report = data.monitor_report || {};
        const patientInfo = data.patient_info || {};
        const vitalSummary = data.vital_summary || {};

        let html = '';
        if (patientInfo.name) {
            html += `<p style="color:#e2e8f0;margin:0 0 8px 0;">患者: ${escapeHtml(patientInfo.name)} / ${escapeHtml(String(patientInfo.age || '?'))}岁</p>`;
        }
        if (report.report_title) {
            html += `<h4>${escapeHtml(report.report_title)}</h4>`;
        }
        if (report.summary) {
            html += `<div class="report-block"><p style="color:#a0aec0;font-size:13px;">${escapeHtml(report.summary)}</p></div>`;
        }
        if (report.risk_assessment) {
            html += `<div class="report-block"><p class="section-title">风险评估</p><p style="font-size:13px;color:#a0aec0;">${escapeHtml(report.risk_assessment)}</p></div>`;
        }
        if (report.key_findings && report.key_findings.length) {
            html += '<p class="section-title">关键发现</p>';
            report.key_findings.forEach(f => {
                html += `<div class="finding-item">📋 ${escapeHtml(f)}</div>`;
            });
        }
        if (report.recommendations && report.recommendations.length) {
            html += '<p class="section-title">建议</p>';
            report.recommendations.forEach(r => {
                html += `<div class="finding-item">💡 ${escapeHtml(r)}</div>`;
            });
        }
        if (data.alert_count != null) {
            html += `<p style="font-size:12px;color:#718096;margin-top:8px;">${I18N.t('monitor.alerts')}: ${data.alert_count}</p>`;
        }
        if (data.generated_at) {
            html += `<p style="font-size:11px;color:#718096;">生成时间: ${data.generated_at}</p>`;
        }

        content.innerHTML = html;
    }

    // ======================================================================
    // 工具函数
    // ======================================================================

    function escapeHtml(str) {
        if (!str) return '';
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    // ======================================================================
    // 初始化
    // ======================================================================

    document.addEventListener('DOMContentLoaded', () => {
        initCharts();
        connectSocket();
        loadPatients();
        loadConditions();
        refreshAllDevices();
        updateButtons();

        // 监听语言切换事件，重建图表以更新翻译标签
        window.addEventListener('languageChanged', () => {
            resetCharts();
            updateConnectionBadge();
            renderAlerts();
            if (state.patientId) {
                loadPatientInfo(state.patientId);
            }
        });

        // 监听病情选择器变化
        const conditionSelect = document.getElementById('conditionSelect');
        if (conditionSelect) {
            conditionSelect.addEventListener('change', () => {
                if (state.monitoring && state.patientId) {
                    const condition = conditionSelect.value;
                    state.socket && state.socket.emit('monitor_set_condition', {
                        patient_id: state.patientId,
                        condition: condition,
                    });
                    state.condition = condition;
                }
            });
        }

        // 监听患者选择器变化，自动过滤设备
        const patientSelect = document.getElementById('patientSelect');
        if (patientSelect) {
            patientSelect.addEventListener('change', () => {
                refreshAllDevices();
            });
        }
    });

    // ======================================================================
    // 设备管理
    // ======================================================================

    // 导出到全局作用域（HTML onclick 处理器需要）
    window.toggleDevicePanel = function () {
        const body = document.getElementById('devicePanelBody');
        if (body) body.style.display = body.style.display === 'none' ? 'block' : 'none';
    };

    window.showRegisterDeviceForm = function () {
        loadDeviceTypes();
        // 重置弹窗状态
        document.getElementById('registerResult').style.display = 'none';
        document.getElementById('registerDeviceForm').style.display = 'flex';
        document.getElementById('registerDeviceForm').reset();
        const modal = document.getElementById('registerDeviceModal');
        if (modal) modal.style.display = 'flex';
    };

    window.closeModal = function (modalId) {
        const modal = document.getElementById(modalId);
        if (modal) modal.style.display = 'none';
    };

    window.copyApiKey = function () {
        const code = document.getElementById('resultApiKey');
        if (code && code.textContent) {
            navigator.clipboard.writeText(code.textContent).then(function () {
                alert('API Key 已复制到剪贴板');
            }).catch(function () {
                const ta = document.createElement('textarea');
                ta.value = code.textContent;
                document.body.appendChild(ta);
                ta.select();
                document.execCommand('copy');
                document.body.removeChild(ta);
                alert('API Key 已复制');
            });
        }
    };

    window.registerExternalDevice = async function (e) {
        e.preventDefault();
        var payload = {
            device_type: document.getElementById('regDeviceType').value,
            device_name: document.getElementById('regDeviceName').value,
            patient_id: document.getElementById('regPatientId').value,
            manufacturer: document.getElementById('regManufacturer').value,
            model: document.getElementById('regModel').value,
            connection_type: document.getElementById('regConnectionType').value,
        };
        try {
            var resp = await fetch('/api/devices/register-external', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            var data = await resp.json();
            if (data.status === 'success') {
                document.getElementById('resultDeviceId').textContent = data.device_id;
                document.getElementById('resultApiKey').textContent = data.api_key;
                document.getElementById('registerResult').style.display = 'block';
                document.getElementById('registerDeviceForm').style.display = 'none';
                refreshAllDevices();
            } else {
                alert('注册失败: ' + (data.message || '未知错误'));
            }
        } catch (err) {
            alert('注册请求失败: ' + err.message);
        }
    };

    // ======================================================================
    // 设备选择
    // ======================================================================

    /** 点击设备卡片选中/取消设备 */
    window.selectDevice = function (deviceId) {
        if (state.selectedDeviceId === deviceId) {
            // 取消选择
            state.selectedDeviceId = '';
            state.selectedDevice = null;
            document.getElementById('deviceSelect').value = '';
        } else {
            state.selectedDeviceId = deviceId;
            state.selectedDevice = state.devices.find(function (d) { return d.device_id === deviceId; }) || null;
            document.getElementById('deviceSelect').value = deviceId;
        }
        updateDeviceSelectionUI();
    };

    /** 设备下拉选择器变更 */
    window.onDeviceSelectChange = function () {
        var deviceId = document.getElementById('deviceSelect').value;

        // 先取消之前的设备订阅
        if (state.selectedDeviceId && state.socket && state.connected) {
            state.socket.emit('monitor_unsubscribe', { patient_id: 'device_' + state.selectedDeviceId });
        }

        if (!deviceId) {
            state.selectedDeviceId = '';
            state.selectedDevice = null;
        } else {
            state.selectedDeviceId = deviceId;
            state.selectedDevice = state.devices.find(function (d) { return d.device_id === deviceId; }) || null;

            // 订阅设备状态更新
            if (state.socket && state.connected) {
                state.socket.emit('monitor_device_subscribe', { device_id: deviceId });
            }
        }
        updateDeviceSelectionUI();
        // 高亮对应的设备卡片
        highlightSelectedDeviceCard();
    };

    function updateDeviceSelectionUI() {
        var badge = document.getElementById('selectedDeviceBadge');
        var nameSpan = document.getElementById('selectedDeviceName');
        var btnConnect = document.getElementById('btnDeviceConnect');
        var btnStart = document.getElementById('btnDeviceStart');
        var btnStop = document.getElementById('btnDeviceStop');
        var btnDisconnect = document.getElementById('btnDeviceDisconnect');

        if (state.selectedDeviceId && state.selectedDevice) {
            if (badge) badge.style.display = 'inline-block';
            if (nameSpan) nameSpan.textContent = state.selectedDevice.device_name;
            if (btnConnect) btnConnect.style.display = 'inline-block';
            if (btnStart) btnStart.style.display = 'inline-block';
            if (btnStop) btnStop.style.display = 'inline-block';
            if (btnDisconnect) btnDisconnect.style.display = 'inline-block';

            // 根据设备状态调整按钮禁用状态
            var devStatus = state.selectedDevice.status;
            if (btnConnect) btnConnect.disabled = (devStatus === 'online' || devStatus === 'streaming');
            if (btnStart) btnStart.disabled = (devStatus === 'streaming');
            if (btnStop) btnStop.disabled = (devStatus !== 'streaming');
            if (btnDisconnect) btnDisconnect.disabled = (devStatus === 'offline' || devStatus === 'disconnected');
        } else {
            if (badge) badge.style.display = 'none';
            if (btnConnect) btnConnect.style.display = 'none';
            if (btnStart) btnStart.style.display = 'none';
            if (btnStop) btnStop.style.display = 'none';
            if (btnDisconnect) btnDisconnect.style.display = 'none';
        }
    }

    function highlightSelectedDeviceCard() {
        // 移除所有卡片的高亮
        var cards = document.querySelectorAll('.device-card');
        cards.forEach(function (card) { card.style.borderColor = '#e2e8f0'; });

        // 高亮选中设备的卡片
        if (state.selectedDeviceId) {
            var selectedCard = document.querySelector('.device-card[data-device-id="' + state.selectedDeviceId + '"]');
            if (selectedCard) selectedCard.style.borderColor = '#4299e1';
        }
    }

    // ======================================================================
    // 设备操作（REST API + Socket.IO 双重通道）
    // ======================================================================

    /** 设备操作后刷新选中设备状态和按钮，然后异步刷新设备列表 */
    function refreshSelectedDevice(updatedDevice) {
        if (updatedDevice && updatedDevice.device_id === state.selectedDeviceId) {
            state.selectedDevice = updatedDevice;
            _lastLocalUpdateTime = Date.now();  // 标记本地更新时间，防止后续 API 刷新覆盖
        }
        updateDeviceSelectionUI();
        // 立即刷新设备列表（immediate 模式跳过防抖）
        refreshAllDevices(true);
    }

    window.connectSelectedDevice = async function () {
        if (!state.selectedDeviceId) { alert('请先选择一个设备'); return; }
        var deviceId = state.selectedDeviceId;
        try {
            var resp = await fetch('/api/devices/' + deviceId + '/connect', { method: 'POST' });
            var data = await resp.json();
            if (data.status === 'success') {
                console.log('[Monitor] 设备已连接:', deviceId);
                refreshSelectedDevice(data.device);
            } else {
                alert('连接失败: ' + (data.message || ''));
            }
        } catch (e) {
            console.error('设备连接失败:', e);
        }
    };

    window.startSelectedDevice = async function () {
        if (!state.selectedDeviceId) { alert('请先选择一个设备'); return; }
        var deviceId = state.selectedDeviceId;
        var patientId = document.getElementById('patientSelect').value;
        try {
            var resp = await fetch('/api/devices/' + deviceId + '/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ patient_id: patientId || '', condition: state.condition })
            });
            var data = await resp.json();
            if (data.status === 'success') {
                console.log('[Monitor] 设备已启动:', deviceId);
                refreshSelectedDevice(data.device);
            } else {
                alert('启动失败: ' + (data.message || ''));
            }
        } catch (e) {
            console.error('设备启动失败:', e);
        }
    };

    window.stopSelectedDevice = async function () {
        if (!state.selectedDeviceId) { alert('请先选择一个设备'); return; }
        var deviceId = state.selectedDeviceId;
        try {
            var resp = await fetch('/api/devices/' + deviceId + '/stop', { method: 'POST' });
            var data = await resp.json();
            if (data.status === 'success') {
                console.log('[Monitor] 设备已停止:', deviceId);
                refreshSelectedDevice(data.device);
            } else {
                alert('停止失败: ' + (data.message || ''));
            }
        } catch (e) {
            console.error('设备停止失败:', e);
        }
    };

    window.disconnectSelectedDevice = async function () {
        if (!state.selectedDeviceId) { alert('请先选择一个设备'); return; }
        var deviceId = state.selectedDeviceId;
        try {
            var resp = await fetch('/api/devices/' + deviceId + '/disconnect', { method: 'POST' });
            var data = await resp.json();
            if (data.status === 'success') {
                console.log('[Monitor] 设备已断开:', deviceId);
                refreshSelectedDevice(data.device);
            } else {
                alert('断开失败: ' + (data.message || ''));
            }
        } catch (e) {
            console.error('设备断开失败:', e);
        }
    };

    // ======================================================================
    // 内部辅助
    // ======================================================================

    // 防止 refreshAllDevices 被短时间内多次调用导致竞态条件
    var _refreshPending = false;
    var _refreshTimer = null;
    var _lastLocalUpdateTime = 0;  // 记录本地更新的时间戳

    /** 统一刷新：一次 API 调用更新下拉选择器 + 设备卡片列表 + 选中设备状态
     *  内置防抖：300ms 内的多次调用合并为一次 */
    async function refreshAllDevices(immediate) {
        // immediate=true 时跳过防抖，直接执行（用于用户操作后的刷新）
        if (immediate) {
            _doRefreshAllDevices();
            return;
        }
        // 防抖：如果已有待执行的刷新，取消并重新计时
        if (_refreshPending) {
            clearTimeout(_refreshTimer);
        }
        _refreshPending = true;
        _refreshTimer = setTimeout(function () {
            _refreshPending = false;
            _doRefreshAllDevices();
        }, 300);
    }

    async function _doRefreshAllDevices() {
        try {
            var resp = await fetch('/api/devices');
            var data = await resp.json();
            if (data.status !== 'success') return;

            var allDevices = data.devices || [];
            state.devices = allDevices;

            // 同步更新选中设备的状态
            // 仅在本地没有更新过（即 2 秒内无本地操作）时才用 API 数据覆盖
            var now = Date.now();
            var fromLocalUpdate = (now - _lastLocalUpdateTime) < 2000;
            if (state.selectedDeviceId) {
                if (!fromLocalUpdate) {
                    // 无近期本地操作，直接用 API 数据覆盖
                    var freshDevice = allDevices.find(function (d) { return d.device_id === state.selectedDeviceId; });
                    if (freshDevice) {
                        state.selectedDevice = freshDevice;
                    } else {
                        // 设备已被注销
                        state.selectedDeviceId = '';
                        state.selectedDevice = null;
                    }
                }
                // 有近期本地操作时，保持本地已更新的状态，只刷新列表
            }
            updateDeviceSelectionUI();

            // 更新下拉选择器
            var select = document.getElementById('deviceSelect');
            if (select) {
                var prevValue = state.selectedDeviceId;
                select.innerHTML = '<option value="">-- 默认模拟器 --</option>';
                allDevices.forEach(function (d) {
                    var label = escHtml(d.device_name) + ' [' + (d.device_type_label || d.device_type) + ']';
                    var selected = (d.device_id === prevValue) ? ' selected' : '';
                    select.insertAdjacentHTML('beforeend',
                        '<option value="' + escHtml(d.device_id) + '"' + selected + '>' + label + '</option>');
                });
                if (prevValue && select.value !== prevValue) {
                    select.value = prevValue;
                }
            }

            // 更新设备卡片列表（按当前选中患者过滤）
            var patientId = document.getElementById('patientSelect').value;
            var filteredDevices = patientId
                ? allDevices.filter(function (d) { return d.patient_id === patientId; })
                : allDevices;
            renderDeviceList(filteredDevices);
            var countEl = document.getElementById('deviceCount');
            if (countEl) countEl.textContent = '(' + filteredDevices.length + ' 台设备)';

        } catch (e) {
            console.error('刷新设备列表失败:', e);
        }
    }

    async function loadDeviceSelector() {
        // 委托给统一刷新
        await refreshAllDevices();
    }

    async function loadDeviceTypes() {
        try {
            var resp = await fetch('/api/devices/types');
            var data = await resp.json();
            if (data.status === 'success') {
                var select = document.getElementById('regDeviceType');
                if (select) {
                    select.innerHTML = '<option value="">-- 选择设备类型 --</option>';
                    data.device_types.forEach(function (t) {
                        var option = document.createElement('option');
                        option.value = t.type;
                        option.textContent = t.label + ' (' + t.type + ')';
                        select.appendChild(option);
                    });
                }
            }
        } catch (e) {
            console.error('加载设备类型失败:', e);
        }
    }

    async function loadDeviceList() {
        // 委托给统一刷新
        await refreshAllDevices();
    }

    function renderDeviceList(devices) {
        var container = document.getElementById('deviceList');
        if (!container) return;

        if (!devices || devices.length === 0) {
            container.innerHTML = '<p class="placeholder" style="color:#a0aec0;font-size:13px;">暂无设备，点击"注册外部设备"添加</p>';
            return;
        }

        // 注意: state.devices 和 state.selectedDevice 已由 refreshAllDevices 同步

        var isSelected = state.selectedDeviceId;

        container.innerHTML = devices.map(function (d) {
            var isExternal = d.is_external || false;
            var statusColor = {
                'online': '#48bb78', 'streaming': '#4299e1',
                'connecting': '#ecc94b', 'offline': '#a0aec0',
                'error': '#fc8181', 'disconnected': '#a0aec0',
                'calibrating': '#ed8936'
            };
            var color = statusColor[d.status] || '#a0aec0';
            var statusLabel = {
                'online': '在线', 'streaming': '传输中', 'connecting': '连接中',
                'offline': '离线', 'error': '故障', 'disconnected': '已断开',
                'calibrating': '标定中'
            };
            var label = statusLabel[d.status] || d.status;

            var lastSeenHtml = '';
            if (isExternal && d.last_seen_seconds_ago != null) {
                lastSeenHtml = '<div style="font-size:10px;color:#a0aec0;margin-top:2px;">' + d.last_seen_seconds_ago + ' 秒前</div>';
            }

            var badge = isExternal
                ? '<span style="font-size:10px;background:#e2e8f0;color:#4a5568;padding:1px 6px;border-radius:3px;margin-left:4px;">外部</span>'
                : '<span style="font-size:10px;background:#ebf8ff;color:#2b6cb0;padding:1px 6px;border-radius:3px;margin-left:4px;">模拟器</span>';

            var selected = (d.device_id === isSelected);
            var borderColor = selected ? '#4299e1' : '#e2e8f0';
            var bg = selected ? '#ebf8ff' : '#fff';

            return '<div class="device-card" data-device-id="' + escHtml(d.device_id) + '" ' +
                'onclick="selectDevice(\'' + escHtml(d.device_id) + '\')" ' +
                'style="background:' + bg + ';border:2px solid ' + borderColor + ';border-radius:8px;padding:12px;min-width:220px;flex:1;cursor:pointer;transition:border-color 0.2s;">' +
                '<div style="display:flex;justify-content:space-between;align-items:center;">' +
                    '<strong style="font-size:13px;color:#2d3748;">' + escHtml(d.device_name) + '</strong>' +
                    '<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:' + color + ';" title="' + label + '"></span>' +
                '</div>' +
                '<div style="font-size:11px;color:#718096;margin-top:4px;">' +
                    '<span>' + (d.device_type_label || d.device_type) + '</span>' + badge +
                '</div>' +
                '<div style="font-size:11px;color:#a0aec0;margin-top:2px;">' +
                    'ID: <code style="font-size:10px;">' + escHtml(d.device_id) + '</code>' +
                    (d.patient_id ? ' | 患者: <code style="font-size:10px;">' + escHtml(d.patient_id) + '</code>' : '') +
                '</div>' +
                '<div style="font-size:11px;color:#4a5568;margin-top:2px;">' + label + (selected ? ' <span style="color:#2b6cb0;">✓ 已选中</span>' : '') + '</div>' +
                lastSeenHtml +
                '<div style="font-size:11px;color:#a0aec0;margin-top:4px;">点击选择 / 取消选择</div>' +
            '</div>';
        }).join('');
    }

    function escHtml(str) {
        var div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    // 每 10 秒自动刷新设备列表（初始加载已由 DOMContentLoaded 处理）
    setInterval(refreshAllDevices, 10000);

})();
