document.addEventListener('DOMContentLoaded', () => {
    const select = document.getElementById('materialPatient');
    const list = document.getElementById('materialList');
    const status = document.getElementById('materialStatus');
    const title = document.getElementById('materialTitle');
    const viewer = document.getElementById('reportViewer');
    const reportContent = document.getElementById('reportContent');
    let currentMaterials = [];
    const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
    const labels = {comprehensive_report: '综合健康报告', periodic_assessment: '周期健康评定', diagnosis: '诊断记录', prescription: '处方记录', monitor_report: '健康监测报告', rehab_report: '康复报告'};

    function formatValue(value) {
        if (value === null || value === undefined || value === '') return '暂无';
        if (Array.isArray(value)) return value.length ? value.map((item) => formatValue(item)).join('、') : '暂无';
        if (typeof value === 'object') {
            return Object.entries(value).map(([key, item]) => `<div><strong>${escapeHtml(key)}：</strong>${formatValue(item)}</div>`).join('');
        }
        return escapeHtml(value);
    }

    function showReport(item) {
        const report = item.data || {};
        const generatedAt = item.metadata?.timestamp_utc || report.generated_at || '';
        document.getElementById('reportType').textContent = labels[item.type] || item.type || '健康报告';
        document.getElementById('reportTitle').textContent = report.title || labels[item.type] || '健康资料详情';
        document.getElementById('reportMeta').textContent = `${report.patient_name || ''}${report.patient_id ? ` · ${report.patient_id}` : ''}${generatedAt ? ` · ${generatedAt.replace('T', ' ').slice(0, 19)}` : ''}`;

        const summary = report.summary && typeof report.summary === 'object'
            ? `<section><h3>健康摘要</h3><div class="report-summary-grid">${Object.entries(report.summary).map(([key, value]) => `<div><span>${escapeHtml(key)}</span><strong>${escapeHtml(value)}</strong></div>`).join('')}</div></section>`
            : '';
        const highlights = Array.isArray(report.highlights) && report.highlights.length
            ? `<section><h3>重点记录</h3><div class="report-highlights">${report.highlights.map((highlight) => `<div><header><strong>${escapeHtml(highlight.type || '健康记录')}</strong><time>${escapeHtml((highlight.time || '').replace('T', ' ').slice(0, 19))}</time></header><div>${formatValue(highlight.data)}</div></div>`).join('')}</div></section>`
            : '';
        const knownKeys = new Set(['report_id', 'title', 'report_type', 'patient_id', 'patient_name', 'period_days', 'generated_at', 'summary', 'highlights', 'conclusion', 'disclaimer']);
        const extraEntries = Object.entries(report).filter(([key]) => !knownKeys.has(key));
        const extras = extraEntries.length
            ? `<section><h3>详细资料</h3><div class="report-details">${extraEntries.map(([key, value]) => `<div><strong>${escapeHtml(key)}：</strong>${formatValue(value)}</div>`).join('')}</div></section>`
            : '';

        reportContent.innerHTML = `
            ${summary}
            ${highlights}
            ${extras}
            <section class="report-conclusion"><h3>结论与建议</h3><p>${escapeHtml(report.conclusion || '该资料已归档至患者健康档案。')}</p></section>
            ${report.disclaimer ? `<footer><i class="fas fa-info-circle"></i> ${escapeHtml(report.disclaimer)}</footer>` : ''}
        `;
        viewer.classList.remove('hidden');
        history.replaceState(null, '', `#report-${encodeURIComponent(report.report_id || item.memory_id || '')}`);
        viewer.scrollIntoView({behavior: 'smooth', block: 'start'});
    }

    async function loadPatients() {
        const response = await fetch('/api/patients');
        const data = await response.json();
        const requested = new URLSearchParams(location.search).get('patient_id') || localStorage.getItem('active_patient_id') || '';
        (data.patients || []).forEach((patient) => select.add(new Option(`${patient.name} · ${patient.patient_id}`, patient.patient_id)));
        if ([...select.options].some((option) => option.value === requested)) select.value = requested;
        if (select.value) await loadMaterials();
    }

    async function loadMaterials() {
        if (!select.value) return;
        viewer.classList.add('hidden');
        localStorage.setItem('active_patient_id', select.value);
        status.textContent = '正在加载...';
        const response = await fetch(`/api/patient/${encodeURIComponent(select.value)}/materials`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.message || '加载失败');
        title.textContent = `${data.patient.name || data.patient.patient_id}的健康资料`;
        status.textContent = `共 ${data.materials.length} 份资料`;
        currentMaterials = data.materials || [];
        list.innerHTML = currentMaterials.length ? currentMaterials.map((item, index) => {
            const report = item.data || {};
            const time = item.metadata?.timestamp_utc || report.generated_at || '';
            return `<article class="material-card"><div class="material-icon"><i class="fas fa-file-medical-alt"></i></div><div><span>${escapeHtml(labels[item.type] || item.type)}</span><h3>${escapeHtml(report.title || labels[item.type] || '健康资料')}</h3><p>${escapeHtml(report.conclusion || '已归档到患者健康资料。')}</p><small>${escapeHtml(time.replace('T', ' ').slice(0, 19))}</small></div><div class="material-actions"><button class="material-detail" data-index="${index}">在页面中查看</button><button class="patient-danger material-delete" data-index="${index}">删除资料</button></div></article>`;
        }).join('') : '<div class="patient-empty"><i class="fas fa-folder-open"></i><h3>暂无健康资料</h3><p>可在上方生成综合报告或周期评定。</p></div>';
        list.querySelectorAll('.material-detail').forEach((button) => button.onclick = () => {
            showReport(currentMaterials[Number(button.dataset.index)]);
        });
        list.querySelectorAll('.material-delete').forEach((button) => button.onclick = async () => {
            const item = currentMaterials[Number(button.dataset.index)];
            const reportName = item.data?.title || labels[item.type] || '这份资料';
            if (!window.confirm(`确定删除“${reportName}”吗？此操作无法撤销。`)) return;
            button.disabled = true;
            const response = await fetch(`/api/patient/${encodeURIComponent(select.value)}/materials/${encodeURIComponent(item.memory_id)}`, {method: 'DELETE'});
            const result = await response.json();
            if (!response.ok) {
                button.disabled = false;
                status.textContent = result.message || '删除失败';
                return;
            }
            viewer.classList.add('hidden');
            await loadMaterials();
        });
    }

    async function generate(kind) {
        if (!select.value) { status.textContent = '请先选择患者'; return; }
        const response = await fetch(`/api/patient/${encodeURIComponent(select.value)}/reports/${kind}`, {method:'POST', headers:{'Content-Type':'application/json'}, body: kind === 'periodic' ? JSON.stringify({days:30}) : '{}'});
        const data = await response.json();
        if (!response.ok) throw new Error(data.message || '生成失败');
        await loadMaterials();
        const generated = currentMaterials.find((item) => item.data?.report_id === data.report?.report_id);
        if (generated) showReport(generated);
    }

    select.onchange = () => loadMaterials().catch((error) => { status.textContent = error.message; });
    document.getElementById('makeComprehensive').onclick = () => generate('comprehensive').catch((error) => { status.textContent = error.message; });
    document.getElementById('makePeriodic').onclick = () => generate('periodic').catch((error) => { status.textContent = error.message; });
    document.getElementById('closeReport').onclick = () => {
        viewer.classList.add('hidden');
        history.replaceState(null, '', `${location.pathname}${location.search}`);
    };
    loadPatients().catch((error) => { status.textContent = error.message; });
});
