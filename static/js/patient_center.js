document.addEventListener('DOMContentLoaded', () => {
    const modal = document.getElementById('registerModal');
    const form = document.getElementById('registerForm');
    const list = document.getElementById('patientList');
    const count = document.getElementById('patientCount');
    const message = document.getElementById('registerMessage');
    const escapeHtml = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));

    const setModal = (visible) => modal.classList.toggle('hidden', !visible);
    document.getElementById('openRegister').onclick = () => setModal(true);
    document.getElementById('closeRegister').onclick = () => setModal(false);
    document.getElementById('cancelRegister').onclick = () => setModal(false);

    async function loadPatients() {
        const response = await fetch('/api/patients');
        const data = await response.json();
        const patients = data.patients || [];
        count.textContent = `共 ${patients.length} 位正式患者`;
        if (!patients.length) {
            list.innerHTML = '<div class="patient-empty"><i class="fas fa-user-plus"></i><h3>还没有患者档案</h3><p>点击“注册患者”建立第一份正式档案。</p></div>';
            return;
        }
        list.innerHTML = patients.map((patient) => `
            <article class="patient-card">
                <div class="patient-avatar">${escapeHtml((patient.name || '患').slice(0, 1))}</div>
                <div><h3>${escapeHtml(patient.name || '未命名患者')}</h3><p>${escapeHtml(patient.patient_id)} · ${escapeHtml(patient.gender || '性别未填')} · ${patient.age ?? '年龄未填'}</p><small>${escapeHtml(patient.phone || '未填写手机号')}</small></div>
                <div class="patient-card-actions">
                    <button data-select="${escapeHtml(patient.patient_id)}">选择患者</button>
                    <a href="/patient_materials?patient_id=${encodeURIComponent(patient.patient_id)}">查看资料</a>
                    <button class="patient-danger" data-delete="${escapeHtml(patient.patient_id)}" data-name="${escapeHtml(patient.name || patient.patient_id)}">删除档案</button>
                </div>
            </article>`).join('');
        list.querySelectorAll('[data-select]').forEach((button) => {
            button.onclick = () => {
                localStorage.setItem('active_patient_id', button.dataset.select);
                window.location.href = '/';
            };
        });
        list.querySelectorAll('[data-delete]').forEach((button) => {
            button.onclick = async () => {
                const confirmed = window.confirm(`确定删除“${button.dataset.name}”的患者档案吗？\n该患者的报告、问诊和监测资料也会一并删除，此操作无法撤销。`);
                if (!confirmed) return;
                button.disabled = true;
                const response = await fetch(`/api/patient/${encodeURIComponent(button.dataset.delete)}`, {method: 'DELETE'});
                const data = await response.json();
                if (!response.ok) {
                    button.disabled = false;
                    window.alert(data.message || '删除失败');
                    return;
                }
                if (localStorage.getItem('active_patient_id') === button.dataset.delete) {
                    localStorage.removeItem('active_patient_id');
                }
                await loadPatients();
            };
        });
    }

    form.addEventListener('submit', async (event) => {
        event.preventDefault();
        message.textContent = '正在创建档案...';
        const payload = Object.fromEntries(new FormData(form).entries());
        const response = await fetch('/api/patients', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
        const data = await response.json();
        if (!response.ok) {
            message.textContent = data.message || '创建失败';
            return;
        }
        localStorage.setItem('active_patient_id', data.patient.patient_id);
        form.reset();
        message.textContent = '';
        setModal(false);
        await loadPatients();
    });

    loadPatients().catch((error) => { count.textContent = `加载失败：${error.message}`; });
});
