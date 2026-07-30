/**
 * 私人医生系统 - 前端交互脚本
 * 最终完整版本 - 清晰结构 v14 (Final escapeHtml Fix)
 */

console.log("app.js: Final Clear Version v14 (Final escapeHtml Fix) - Script loaded.");

document.addEventListener('DOMContentLoaded', () => {
    console.log("app.js: Final Clear Version v14 - DOMContentLoaded event fired.");

    try {
        // --- Get DOM Elements ---
        const consultationDialog = document.getElementById('consultationDialog');
        const dialogContent = document.getElementById('dialogContent');
        const dialogInput = document.getElementById('dialogInput');
        const patientResponse = document.getElementById('patientResponse');
        const submitResponse = document.getElementById('submitResponse');
        const diagnosisResultDiv = document.getElementById('diagnosisResult');
        let diagnosisContent = null;
        const interactionLogArea = document.getElementById('interactionLog');

        if (!consultationDialog || !dialogContent || !dialogInput || !patientResponse || !submitResponse || !diagnosisResultDiv || !interactionLogArea) {
            console.error("app.js: CRITICAL ERROR - Essential HTML elements not found!");
            throw new Error("页面初始化失败：缺少必要的HTML元素。");
        } else {
            console.log("app.js: Base elements and interaction log area found.");
            diagnosisContent = diagnosisResultDiv.querySelector('.result-content');
            if (!diagnosisContent) { console.error("app.js: CRITICAL ERROR - '.result-content' child missing!"); }
            else { console.log("app.js: Diagnosis result content area found."); }
        }

        // --- State Variables ---
        let currentConsultationId = null;
        let isConsultationActive = false;
        let currentMode = 'standard';
        const activePatientSelect = document.getElementById('activePatientSelect');
        const patientContextHint = document.getElementById('patientContextHint');

        function getActivePatientId() {
            return activePatientSelect?.value || localStorage.getItem('active_patient_id') || '';
        }

        async function loadRegisteredPatients() {
            const response = await fetch('/api/patients');
            const data = await response.json();
            const patients = data.patients || [];
            const savedId = localStorage.getItem('active_patient_id') || '';
            activePatientSelect.innerHTML = '<option value="">请先选择患者</option>';
            patients.forEach((patient) => {
                const option = document.createElement('option');
                option.value = patient.patient_id;
                option.textContent = `${patient.name || '未命名患者'} · ${patient.patient_id}`;
                activePatientSelect.appendChild(option);
            });
            if (patients.some((patient) => patient.patient_id === savedId)) {
                activePatientSelect.value = savedId;
            } else {
                localStorage.removeItem('active_patient_id');
            }
            patientContextHint.textContent = patients.length
                ? (activePatientSelect.value ? '已选择患者，可以开始咨询' : '请选择患者后开始咨询')
                : '暂无患者，请先注册患者';
        }

        activePatientSelect.addEventListener('change', () => {
            currentConsultationId = null;
            isConsultationActive = false;
            if (activePatientSelect.value) {
                localStorage.setItem('active_patient_id', activePatientSelect.value);
                patientContextHint.textContent = '已切换患者，请选择问诊模式';
                showModeSelection();
            } else {
                localStorage.removeItem('active_patient_id');
                patientContextHint.textContent = '选择患者后才能开始健康咨询';
                showModeSelection();
            }
        });

        // --- Helper Functions ---

        function initAutoResize(textarea) { /* ... (same) ... */
            let dt; function pr(){try{textarea.style.height='auto';textarea.style.height=(textarea.scrollHeight+2)+'px'}catch(e){console.error("AR:",e)}} function dr(){clearTimeout(dt);dt=setTimeout(pr,50)} textarea.addEventListener('input',dr);textarea.addEventListener('focus',pr);setTimeout(pr,50); console.debug("AR init.");
         }

        // --- escapeHtml function with ROBUST error checking ---
        function escapeHtml(unsafe) {
            try {
                // First, log what we received for debugging
                console.debug(`escapeHtml received: type=${typeof unsafe}, value=`, unsafe);
                
                // Handle null or undefined
                if (unsafe === null || unsafe === undefined) {
                    console.warn("escapeHtml: Received null or undefined value");
                    return '';
                }
                
                // Convert to string safely
                let safeString;
                try {
                    safeString = String(unsafe);
                } catch (e) {
                    console.error("escapeHtml: Failed to convert to string:", e);
                    return ''; // Return empty string on conversion failure
                }
                
                // Double check that we have a valid string before running replace operations
                if (typeof safeString !== 'string') {
                    console.error("escapeHtml: Failed to get string after conversion, type=", typeof safeString);
                    return '';
                }
                
                // Now safely perform the replacements
                try {
                    return safeString
                        .replace(/&/g, "&amp;")
                        .replace(/</g, "&lt;")
                        .replace(/>/g, "&gt;")
                        .replace(/"/g, "&quot;")
                        .replace(/'/g, "&#039;");
                } catch (e) {
                    console.error("escapeHtml: Error during string replacements:", e);
                    // Last resort: return the input if we can, or empty string
                    return typeof safeString === 'string' ? safeString : '';
                }
            } catch (e) {
                console.error("escapeHtml: Critical error:", e);
                return ''; // Return empty string on any failure
            }
        }
        // --- End escapeHtml function ---


        function appendMessage(role, message, isLoading = false) {
            console.debug(`Appending: R=${role}, L=${isLoading}, M=${typeof message === 'string' ? message.substring(0, 70) : 'non-string'}...`);
            
            if (!dialogContent) {
                console.error("No dialogContent.");
                return;
            }
            
            try {
                // Create message elements
                const wrapper = document.createElement("div");
                wrapper.className = `message ${role}-message`;
                
                const avatar = document.createElement("div");
                avatar.className = "message-avatar";
                
                // Safe avatar mapping
                const iconMap = {
                    receptionist: "R",
                    patient: "P",
                    doctor: "D",
                    pharmacist: "Ph",
                    system: "S"
                };
                avatar.textContent = iconMap[role] || "?";
                
                const content = document.createElement("div");
                content.className = "message-content";
                
                // Process message content safely
                if (isLoading) {
                    // Loading indicator plus escaped message
                    content.innerHTML = `<i class="fas fa-spinner fa-spin"></i> ${escapeHtml(message)}`;
                } else {
                    // Regular message with newlines converted to <br> tags
                    try {
                        // Use our enhanced escapeHtml function which already handles null/undefined
                        const escapedHtml = escapeHtml(message);
                        
                        // Now safely try to replace newlines
                        let htmlWithLineBreaks;
                        try {
                            htmlWithLineBreaks = escapedHtml.replace(/\n/g, "<br>");
                        } catch (replaceErr) {
                            console.error("Failed to replace newlines:", replaceErr);
                            htmlWithLineBreaks = escapedHtml;
                        }
                        
                        content.innerHTML = htmlWithLineBreaks;
                    } catch (contentErr) {
                        console.error("Failed to process message content:", contentErr);
                        content.textContent = "[无法显示消息内容]";
                    }
                }
                
                // Build and append the message
                wrapper.appendChild(avatar);
                wrapper.appendChild(content);
                dialogContent.appendChild(wrapper);
                
                // Scroll to the new message
                dialogContent.scrollTo({
                    top: dialogContent.scrollHeight,
                    behavior: "smooth"
                });

                // 为非患者消息添加朗读按钮
                if (!isLoading && role !== 'patient') {
                    addSpeakButtonToMessage(wrapper, message);
                }
            } catch (e) {
                console.error("AppendMsg err:", e);
            }
        }

        function removeLastMessage() { /* ... (same) ... */
            if(!dialogContent)return;try{const l=dialogContent.lastElementChild;if(l&&l.classList.contains("system-message")&&l.querySelector(".fa-spinner")){dialogContent.removeChild(l);console.debug("Removed loading.")}}catch(e){console.error("RemoveMsg err:",e)}
        }

        function clearResultsArea() { /* ... (same) ... */
            if(diagnosisContent){diagnosisContent.innerHTML=''} if(diagnosisResultDiv){diagnosisResultDiv.classList.add('hidden')} console.debug("Cleared results.")
        }

        function displayDiagnosisInfo(diagnosisInfo) {
            console.log("Displaying detailed diagnosis report:", diagnosisInfo);

            if (!diagnosisContent || !diagnosisResultDiv) {
                console.error("Cannot display diagnosis: Missing DOM elements");
                return;
            }

            if (!diagnosisInfo || typeof diagnosisInfo !== 'object' || !diagnosisInfo.condition) {
                console.warn("Invalid diagnosis info:", diagnosisInfo);
                return;
            }

            try {
                clearResultsArea();

                // ── 严重程度徽章颜色 ──
                const severityBadge = (sev) => {
                    const s = (sev || '').toLowerCase();
                    const sevLower = s.toLowerCase();
                    if (sevLower.includes('mild') || s.includes('轻度')) return 'sev-mild';
                    if (sevLower.includes('moderate') || s.includes('中度')) return 'sev-moderate';
                    if (sevLower.includes('severe') || s.includes('重度')) return 'sev-severe';
                    if (sevLower.includes('critical') || s.includes('危重')) return 'sev-critical';
                    return 'sev-unknown';
                };

                // ── 列表辅助函数 ──
                const renderList = (items, icon) => {
                    if (!items || !Array.isArray(items) || items.length === 0) return '';
                    let listItems = items.map(item => {
                        if (typeof item === 'string') return `<li>${escapeHtml(item)}</li>`;
                        if (typeof item === 'object' && item !== null) {
                            // symptom_analysis items
                            if (item.symptom) {
                                const cl = (item.concern_level || '').toLowerCase();
                                const cls = cl.includes('高') ? 'concern-high' : (cl.includes('中') ? 'concern-mid' : 'concern-low');
                                return `<li><strong>${escapeHtml(item.symptom)}</strong> <span class="concern-badge ${cls}">${escapeHtml(item.concern_level || '')}</span><br><span class="dim">${escapeHtml(item.meaning || '')}</span></li>`;
                            }
                            // 简单对象
                            try { return `<li>${escapeHtml(JSON.stringify(item))}</li>`; } catch(e) { return ''; }
                        }
                        return '';
                    }).filter(Boolean).join('');
                    if (!listItems) return '';
                    const iconHtml = icon ? `<i class="fas fa-${icon}"></i> ` : '';
                    return `<ul class="diag-list">${listItems}</ul>`;
                };

                // ── 构建报告 HTML ──
                let h = '';

                // ▼ 报告标题
                h += `<div class="diag-report-header">
                    <h3><i class="fas fa-file-medical-alt"></i> ${I18N.t('diagnosis.title')}</h3>
                    <span class="diag-timestamp">${new Date().toLocaleString(I18N.currentLang === 'en' ? 'en-US' : 'zh-CN')}</span>
                </div>`;

                // ▼ 1. 诊断结果卡片
                h += `<div class="diag-card diag-card-primary">
                    <div class="diag-card-title"><i class="fas fa-stethoscope"></i> ${I18N.t('diagnosis.result')}</div>
                    <div class="diag-card-body">
                        <p class="diag-condition">${escapeHtml(diagnosisInfo.condition)}</p>`;
                if (diagnosisInfo.severity) {
                    h += `<p><strong>${I18N.t('diagnosis.severity')}：</strong><span class="severity-badge ${severityBadge(diagnosisInfo.severity)}">${escapeHtml(diagnosisInfo.severity)}</span></p>`;
                }
                h += `</div></div>`;

                // ▼ 2. 病情分析
                h += `<div class="diag-card">
                    <div class="diag-card-title"><i class="fas fa-microscope"></i> ${I18N.t('diagnosis.symptomAnalysis')}</div>
                    <div class="diag-card-body">
                        <p>${escapeHtml(diagnosisInfo.explanation || I18N.t('diagnosis.noDetail')).replace(/\n/g, '<br>')}</p>
                    </div></div>`;

                // ▼ 3. 症状解读
                if (diagnosisInfo.symptom_analysis && Array.isArray(diagnosisInfo.symptom_analysis) && diagnosisInfo.symptom_analysis.length > 0) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-list-alt"></i> ${I18N.t('diagnosis.symptomInterpret')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.symptom_analysis, '')}
                        </div></div>`;
                }

                // ▼ 4. 鉴别诊断
                if (diagnosisInfo.differential_diagnosis && Array.isArray(diagnosisInfo.differential_diagnosis) && diagnosisInfo.differential_diagnosis.length > 0) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-balance-scale"></i> ${I18N.t('diagnosis.differentialDiag')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.differential_diagnosis, '')}
                        </div></div>`;
                }

                // ▼ 5. 建议检查
                if (diagnosisInfo.diagnostic_tests && Array.isArray(diagnosisInfo.diagnostic_tests) && diagnosisInfo.diagnostic_tests.length > 0) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-vial"></i> ${I18N.t('diagnosis.suggestedTests')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.diagnostic_tests, '')}
                        </div></div>`;
                }

                // ▼ 6. 治疗方案
                const tp = diagnosisInfo.treatment_plan || {};
                const hasTreatment = (tp.immediate_actions && tp.immediate_actions.length > 0) ||
                                     (tp.medications && tp.medications.length > 0) ||
                                     (tp.procedures && tp.procedures.length > 0);
                if (hasTreatment) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-prescription"></i> ${I18N.t('diagnosis.treatmentPlan')}</div>
                        <div class="diag-card-body">`;
                    if (tp.immediate_actions && tp.immediate_actions.length > 0) {
                        h += `<p><strong>⚡ ${I18N.t('diagnosis.immediateActions')}：</strong></p>${renderList(tp.immediate_actions, '')}`;
                    }
                    if (tp.medications && tp.medications.length > 0) {
                        h += `<p><strong>💊 ${I18N.t('diagnosis.medicationPlan')}：</strong></p>`;
                        h += `<div class="med-table-wrap"><table class="med-table"><thead><tr><th>${I18N.t('diagnosis.drug')}</th><th>${I18N.t('diagnosis.dosage')}</th><th>${I18N.t('diagnosis.frequency')}</th><th>${I18N.t('diagnosis.duration')}</th><th>${I18N.t('diagnosis.purpose')}</th></tr></thead><tbody>`;
                        tp.medications.forEach(m => {
                            if (typeof m === 'object' && m.name) {
                                h += `<tr>
                                    <td><strong>${escapeHtml(m.name)}</strong></td>
                                    <td>${escapeHtml(m.dosage || '-')}</td>
                                    <td>${escapeHtml(m.frequency || '-')}</td>
                                    <td>${escapeHtml(m.duration || '-')}</td>
                                    <td><span class="dim">${escapeHtml(m.purpose || '-')}</span></td>
                                </tr>`;
                            } else if (typeof m === 'string') {
                                h += `<tr><td colspan="5">${escapeHtml(m)}</td></tr>`;
                            }
                        });
                        h += `</tbody></table></div>`;
                    }
                    if (tp.procedures && tp.procedures.length > 0) {
                        h += `<p><strong>🏥 ${I18N.t('diagnosis.possibleProcedures')}：</strong></p>${renderList(tp.procedures, '')}`;
                    }
                    h += `</div></div>`;
                }

                // ▼ 7. 生活建议
                const la = diagnosisInfo.lifestyle_advice || {};
                const hasLifestyle = (la.diet && la.diet.length > 0) || (la.exercise && la.exercise.length > 0) ||
                                     (la.rest && la.rest.length > 0) || (la.monitoring && la.monitoring.length > 0);
                if (hasLifestyle) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-heart"></i> ${I18N.t('diagnosis.lifestyleAdvice')}</div>
                        <div class="diag-card-body">`;
                    if (la.diet && la.diet.length > 0) {
                        h += `<p><strong>🥗 ${I18N.t('diagnosis.diet')}：</strong></p>${renderList(la.diet, '')}`;
                    }
                    if (la.exercise && la.exercise.length > 0) {
                        h += `<p><strong>🏃 ${I18N.t('diagnosis.exercise')}：</strong></p>${renderList(la.exercise, '')}`;
                    }
                    if (la.rest && la.rest.length > 0) {
                        h += `<p><strong>😴 ${I18N.t('diagnosis.rest')}：</strong></p>${renderList(la.rest, '')}`;
                    }
                    if (la.monitoring && la.monitoring.length > 0) {
                        h += `<p><strong>📋 ${I18N.t('diagnosis.selfMonitor')}：</strong></p>${renderList(la.monitoring, '')}`;
                    }
                    h += `</div></div>`;
                }

                // ▼ 8. 警示信号
                if (diagnosisInfo.warning_signs && Array.isArray(diagnosisInfo.warning_signs) && diagnosisInfo.warning_signs.length > 0) {
                    h += `<div class="diag-card diag-card-warning">
                        <div class="diag-card-title"><i class="fas fa-exclamation-triangle"></i> ${I18N.t('diagnosis.warningSigns')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.warning_signs, 'exclamation-circle')}
                        </div></div>`;
                }

                // ▼ 9. 预期恢复
                if (diagnosisInfo.expected_recovery) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-clock"></i> ${I18N.t('diagnosis.expectedRecovery')}</div>
                        <div class="diag-card-body">
                            <p>${escapeHtml(diagnosisInfo.expected_recovery)}</p>
                        </div></div>`;
                }

                // ▼ 10. 随访建议
                if (diagnosisInfo.follow_up) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-calendar-check"></i> ${I18N.t('diagnosis.followup')}</div>
                        <div class="diag-card-body">
                            <p>${escapeHtml(diagnosisInfo.follow_up)}</p>
                        </div></div>`;
                }

                // ▼ 11. 预防措施
                if (diagnosisInfo.prevention && Array.isArray(diagnosisInfo.prevention) && diagnosisInfo.prevention.length > 0) {
                    h += `<div class="diag-card">
                        <div class="diag-card-title"><i class="fas fa-shield-alt"></i> ${I18N.t('diagnosis.prevention')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.prevention, '')}
                        </div></div>`;
                }

                // ▼ 12. 参考文献
                if (diagnosisInfo.references && Array.isArray(diagnosisInfo.references) && diagnosisInfo.references.length > 0) {
                    h += `<div class="diag-card diag-card-ref">
                        <div class="diag-card-title"><i class="fas fa-book"></i> ${I18N.t('diagnosis.references')}</div>
                        <div class="diag-card-body">
                            ${renderList(diagnosisInfo.references, '')}
                        </div></div>`;
                }

                // ▼ 免责声明
                h += `<div class="diag-disclaimer">
                    <i class="fas fa-info-circle"></i>
                    ${I18N.t('chat.disclaimer')}
                </div>`;

                // Update DOM
                diagnosisContent.innerHTML = h;
                diagnosisResultDiv.classList.remove('hidden');
                console.debug("Displayed detailed diagnosis report successfully");

                // Scroll to make visible
                diagnosisResultDiv.scrollIntoView({behavior: "smooth", block: "start"});

            } catch (e) {
                console.error("Error displaying diagnosis info:", e);
                try {
                    diagnosisContent.innerHTML =
                        `<h4>${I18N.t('diagnosis.title')}</h4>
                        <p><strong>${I18N.t('diagnosis.result')}:</strong> ${escapeHtml(diagnosisInfo.condition || I18N.t('common.unknown'))}</p>
                        <p><em>${I18N.t('diagnosis.displayFailed')}</em></p>`;
                    diagnosisResultDiv.classList.remove('hidden');
                } catch (fallbackErr) {
                    console.error("Even fallback display failed:", fallbackErr);
                }
            }
        }

        function displayPrescription(prescription) {
            console.log("Displaying prescription:", prescription);
            
            // Check for required elements and valid input
            if (!diagnosisContent || !diagnosisResultDiv) {
                console.error("Cannot display prescription: Missing DOM elements");
                return;
            }
            
            // Check for valid prescription data
            let hasValidMedications = false;
            if (prescription && 
                typeof prescription === 'object' && 
                Array.isArray(prescription.medications) && 
                prescription.medications.length > 0) {
                
                // Check that at least one medication has a name
                hasValidMedications = prescription.medications.some(m => 
                    m && typeof m === 'object' && m.name);
            }
            
            // If no valid medications, show a message if appropriate
            if (!hasValidMedications) {
                console.info("No valid medications in prescription");
                
                // Only add "No prescription" message if we're displaying a diagnosis and don't already have this message
                if (!diagnosisResultDiv.classList.contains('hidden') &&
                    !diagnosisContent.querySelector('.prescription-details')) {

                    const noMed = I18N.t('prescription.noMedication');
                    const noValid = I18N.t('prescription.noValidMeds');
                    if (!diagnosisContent.textContent.includes(noMed) &&
                        !diagnosisContent.textContent.includes(noValid)) {

                        diagnosisContent.innerHTML += `<p>${noValid}</p>`;
                    }
                }
                return;
            }
            
            try {
                // Start building prescription HTML
                let h = '';
                
                // Determine if we need headers
                const needsHeader = diagnosisResultDiv.classList.contains('hidden') || 
                                 !diagnosisContent.querySelector('.prescription-details');
                
                // If diagnosis area is hidden, clear it first
                if (diagnosisResultDiv.classList.contains('hidden')) {
                    clearResultsArea();
                }
                
                // Add header if needed
                if (needsHeader) {
                    h += `<hr><h4>${I18N.t('prescription.title')}</h4>`;
                }

                // Start prescription details section
                h += `<div class="prescription-details">
                      <div class="medications">
                      <h5>${I18N.t('prescription.medicationList')}：</h5><ul>`;

                // Add medications
                prescription.medications.forEach((m, index) => {
                    try {
                        if (m && typeof m === 'object' && m.name) {
                            const medName = escapeHtml(m.name);
                            const dosage = escapeHtml(m.dosage || I18N.t('prescription.takeAsDirected'));
                            const frequency = escapeHtml(m.frequency || I18N.t('prescription.takeAsDirected'));
                            h += `<li><strong>${medName}</strong>: ${dosage}, ${frequency}</li>`;
                        } else {
                            console.warn(`Invalid medication at index ${index}:`, m);
                        }
                    } catch (medErr) {
                        console.error(`Error processing medication[${index}]:`, medErr);
                    }
                });

                h += `</ul></div>`;

                // Add instructions if available
                try {
                    const instructions = Array.isArray(prescription.instructions) ?
                        prescription.instructions.join('\n') :
                        prescription.instructions;

                    if (typeof instructions === 'string' && instructions.trim()) {
                        const safeInstructions = escapeHtml(instructions);
                        // Safely replace newlines with <br>
                        let instructionsWithBreaks;
                        try {
                            instructionsWithBreaks = safeInstructions.replace(/\n/g, "<br>");
                        } catch (replaceErr) {
                            console.warn("Failed to replace newlines in instructions:", replaceErr);
                            instructionsWithBreaks = safeInstructions;
                        }
                        h += `<div class="instructions">
                             <h5>${I18N.t('prescription.instructions')}：</h5>
                             <p>${instructionsWithBreaks}</p>
                             </div>`;
                    }
                } catch (instrErr) {
                    console.error("Error processing instructions:", instrErr);
                }

                // Add notes if available
                try {
                    const notes = prescription.notes;
                    if (typeof notes === 'string' && notes.trim()) {
                        const safeNotes = escapeHtml(notes);
                        // Safely replace newlines with <br>
                        let notesWithBreaks;
                        try {
                            notesWithBreaks = safeNotes.replace(/\n/g, "<br>");
                        } catch (replaceErr) {
                            console.warn("Failed to replace newlines in notes:", replaceErr);
                            notesWithBreaks = safeNotes;
                        }
                        h += `<div class="notes">
                             <h5>${I18N.t('prescription.notes')}：</h5>
                             <p>${notesWithBreaks}</p>
                             </div>`;
                    }
                } catch (notesErr) {
                    console.error("Error processing notes:", notesErr);
                }
                
                // Add pharmacist notes if available
                try {
                    const pharmNotes = prescription.pharmacist_notes;
                    if (typeof pharmNotes === 'string' && pharmNotes.trim()) {
                        const safePharmNotes = escapeHtml(pharmNotes);
                        // Safely replace newlines with <br>
                        let pharmNotesWithBreaks;
                        try {
                            pharmNotesWithBreaks = safePharmNotes.replace(/\n/g, "<br>");
                        } catch (replaceErr) {
                            console.warn("Failed to replace newlines in pharmacist notes:", replaceErr);
                            pharmNotesWithBreaks = safePharmNotes;
                        }
                        h += `<div class="notes">
                             <h5>${I18N.t('prescription.pharmacistNotes')}：</h5>
                             <p>${pharmNotesWithBreaks}</p>
                             </div>`;
                    }
                } catch (pharmNotesErr) {
                    console.error("Error processing pharmacist notes:", pharmNotesErr);
                }
                
                // Close prescription details
                h += `</div>`;
                
                // Remove existing prescription if any
                const existingPrescription = diagnosisContent.querySelector('.prescription-details');
                if (existingPrescription) {
                    existingPrescription.remove();
                    console.debug("Removed existing prescription details");
                }
                
                // Remove any "no prescription" messages
                const noPrescriptionMsg = Array.from(diagnosisContent.querySelectorAll('p'))
                    .find(p => p.textContent.includes("无需药物处方") || 
                               p.textContent.includes("未开具有效药物处方"));
                if (noPrescriptionMsg) {
                    noPrescriptionMsg.remove();
                }
                
                // Add the new prescription to the content
                diagnosisContent.innerHTML += h;
                diagnosisResultDiv.classList.remove('hidden');
                console.debug("Displayed prescription successfully");
                
                // Scroll to view
                diagnosisResultDiv.scrollIntoView({behavior: 'smooth', block: 'end'});
                
            } catch (e) {
                console.error("Error displaying prescription:", e);
                try {
                    // Fallback display in case of error
                    if (!diagnosisResultDiv.classList.contains('hidden')) {
                        diagnosisContent.innerHTML += 
                            `<p><strong>处方信息：</strong> 处方信息显示失败，但您可以询问医生或药剂师获取详情。</p>`;
                    }
                } catch (fallbackErr) {
                    console.error("Even fallback prescription display failed:", fallbackErr);
                }
            }
        }

        function setInputEnabled(enabled) { /* ... (same) ... */
             if(!patientResponse||!submitResponse||!dialogInput){console.error("setInputEnabled failed.");return} patientResponse.disabled=!enabled;submitResponse.disabled=!enabled;dialogInput.classList.toggle("disabled",!enabled); if(enabled){patientResponse.placeholder="请输入您想咨询的内容...";patientResponse.style.minHeight='';try{setTimeout(()=>{patientResponse.dispatchEvent(new Event('input'))},0)}catch(e){console.error("Resize err:",e)}console.log(`Input ENABLED.`)}else{patientResponse.placeholder="请等待回复或咨询已结束...";try{patientResponse.style.height='auto';patientResponse.style.minHeight='initial';console.log("Height reset.")}catch(e){console.error("Reset height err:",e)}console.log(`Input DISABLED.`)}
        }

        function displayInteractionEvents(events) {
            if (!interactionLogArea) return;
            
            console.debug("Processing interaction events:", events);
            
            // Handle invalid events array
            if (!events || !Array.isArray(events)) {
                interactionLogArea.innerHTML = '<p><i>' + I18N.t('log.loadError') + '</i></p>';
                return;
            }
            
            // Handle empty events array
            if (events.length === 0) {
                interactionLogArea.innerHTML = '<p><i>暂无记录。</i></p>';
                return;
            }
            
            // Filter out unwanted "System → 错误" messages
            const filteredEvents = events.filter(event => {
                // Skip events that are System errors without specific details
                if (event && 
                    event.source === "System" && 
                    event.action === "错误" && 
                    (!event.details || !event.details.message || event.details.message === "")) {
                    console.debug("Filtering out generic System error event:", event);
                    return false;
                }
                return true;
            });
            
            // If all events were filtered out
            if (filteredEvents.length === 0) {
                interactionLogArea.innerHTML = '<p><i>暂无有效记录。</i></p>';
                return;
            }
            
            let h = '<ul class="interaction-log-list">';
            
            try {
                filteredEvents.forEach((e, index) => {
                    try {
                        // Safe access of timestamp
                        const timestamp = (e && e.timestamp) ? e.timestamp : '??:??:??';
                        // Process timestamp safely
                        let timeStr = '??:??:??';
                        try {
                            if (typeof timestamp === 'string' && timestamp.includes('T')) {
                                timeStr = timestamp.split('T')[1].replace('Z', '');
                            } else if (typeof timestamp === 'string') {
                                timeStr = timestamp;
                            } else {
                                timeStr = String(timestamp);
                            }
                        } catch (timeErr) {
                            console.warn(`Event[${index}]: Failed to parse timestamp:`, timeErr);
                        }
                        
                        // Safe access of other fields
                        const source = (e && typeof e.source !== 'undefined') ? e.source : 'Unk';
                        const target = (e && typeof e.target !== 'undefined') ? e.target : 'Unk';
                        const action = (e && typeof e.action !== 'undefined') ? e.action : 'Unk Action';
                        
                        // Get human readable description if available
                        let humanReadable = '';
                        if (e && e.human_readable && typeof e.human_readable === 'string') {
                            humanReadable = e.human_readable;
                        }
                        
                        // Format details safely
                        let detailsString = '';
                        
                        if (e && e.details && typeof e.details === 'object') {
                            // New approach: Show status description if available
                            if (e.details.status_description) {
                                detailsString += `${escapeHtml(e.details.status_description)}`;
                            } else if (e.details.status) {
                                detailsString += `状态: ${escapeHtml(e.details.status)}`;
                            } else if (e.details.error) {
                                const errorText = typeof e.details.error === 'string' ? 
                                    e.details.error : 
                                    (e.details.error instanceof Error ? 
                                        e.details.error.message : 
                                        String(e.details.error));
                                detailsString += `错误: ${escapeHtml(errorText.substring(0, 100))}...`;
                            } else if (e.details.message_snippet) {
                                detailsString += `${escapeHtml(e.details.message_snippet)}`;
                            } else if (e.details.request_type) {
                                detailsString += `请求类型: ${escapeHtml(e.details.request_type)}`;
                            } else {
                                try {
                                    const detailsJson = JSON.stringify(e.details);
                                    if (detailsJson && detailsJson !== '{}') {
                                        detailsString = escapeHtml(detailsJson.substring(0, 80));
                                        if (detailsJson.length > 80) detailsString += '...';
                                    }
                                } catch (jsonErr) {
                                    detailsString = '[details]';
                                    console.warn(`Event[${index}]: Failed to stringify details:`, jsonErr);
                                }
                            }
                        }
                        
                        // Use roles for CSS classes
                        const sourceClass = getAgentClass(source);
                        const targetClass = getAgentClass(target);
                        
                        // Build HTML with human readable description as the primary content
                        let eventDisplay;
                        if (humanReadable) {
                            // Primary display is human readable description
                            eventDisplay = escapeHtml(humanReadable);
                            
                            // Add details if available and not redundant
                            if (detailsString && !humanReadable.includes(detailsString)) {
                                eventDisplay += ` <span class="log-details">${detailsString}</span>`;
                            }
                        } else {
                            // Fallback to traditional format
                            eventDisplay = `<span class="log-source ${sourceClass}">${escapeHtml(source)}</span>→
                                <span class="log-target ${targetClass}">${escapeHtml(target)}</span>
                                <span class="log-action">${escapeHtml(action)}</span>`;
                            
                            if (detailsString) {
                                eventDisplay += ` <span class="log-details">${detailsString}</span>`;
                            }
                        }
                        
                        h += `<li>
                            <span class="log-timestamp">${escapeHtml(timeStr)}</span>
                            <span class="log-content">${eventDisplay}</span>
                        </li>`;
                    } catch (eventErr) {
                        console.error(`Error processing event[${index}]:`, eventErr, e);
                        // Add a fallback entry that won't break the display
                        h += '<li><span class="log-timestamp">??:??:??</span><span class="log-content">处理日志项时出错</span></li>';
                    }
                });
            } catch (eventsErr) {
                console.error("Failed to process events array:", eventsErr);
                h += '<li><span class="log-timestamp">??:??:??</span><span class="log-content">处理日志列表时出错</span></li>';
            }
            
            h += '</ul>';
            interactionLogArea.innerHTML = h;
            interactionLogArea.scrollTop = interactionLogArea.scrollHeight;
        }

        // Helper function to get CSS class for agent role
        function getAgentClass(role) {
            const roleMap = {
                'receptionist': 'role-receptionist',
                'doctor': 'role-doctor',
                'pharmacist': 'role-pharmacist',
                'system': 'role-system',
                'user': 'role-user',
                'User': 'role-user',
                'Orchestrator': 'role-system'
            };
            return roleMap[role] || 'role-unknown';
        }


        // --- Mode Selection ---
        function showModeSelection() {
            if (!dialogContent) return;
            setInputEnabled(false);
            dialogContent.innerHTML = `
                <div class="mode-selection" id="modeSelectionContainer" style="text-align:center;padding:40px 20px;">
                    <h3 style="color:#2d3748;margin-bottom:10px;">${I18N.t('chat.modeSelectTitle')}</h3>
                    <p style="color:#718096;margin-bottom:25px;font-size:14px;">${I18N.t('chat.modeSelectDesc')}</p>
                    <div style="display:flex;gap:20px;justify-content:center;flex-wrap:wrap;">
                        <div class="mode-card" data-mode="fast" style="cursor:pointer;border:2px solid #e2e8f0;border-radius:12px;padding:20px;width:240px;transition:all 0.2s;background:#fff;">
                            <div style="font-size:36px;margin-bottom:12px;">⚡</div>
                            <h4 style="margin:0 0 8px;color:#2d3748;">${I18N.t('chat.modeFast')}</h4>
                            <p style="color:#718096;font-size:13px;margin:0;line-height:1.5;">${I18N.t('chat.modeFastDesc')}</p>
                            <div style="margin-top:12px;font-size:12px;color:#e53e3e;font-weight:500;">${I18N.t('chat.modeFastWarn')}</div>
                        </div>
                        <div class="mode-card" data-mode="standard" style="cursor:pointer;border:2px solid #e2e8f0;border-radius:12px;padding:20px;width:240px;transition:all 0.2s;background:#fff;">
                            <div style="font-size:36px;margin-bottom:12px;">🏥</div>
                            <h4 style="margin:0 0 8px;color:#2d3748;">${I18N.t('chat.modeStandard')}</h4>
                            <p style="color:#718096;font-size:13px;margin:0;line-height:1.5;">${I18N.t('chat.modeStandardDesc')}</p>
                            <div style="margin-top:12px;font-size:12px;color:#38a169;font-weight:500;">${I18N.t('chat.modeStandardTip')}</div>
                        </div>
                        <div class="mode-card" data-mode="video" style="cursor:pointer;border:2px solid #e2e8f0;border-radius:12px;padding:20px;width:240px;transition:all 0.2s;background:#fff;">
                            <div style="font-size:36px;margin-bottom:12px;">📹</div>
                            <h4 style="margin:0 0 8px;color:#2d3748;">${I18N.t('chat.modeVideo')}</h4>
                            <p style="color:#718096;font-size:13px;margin:0;line-height:1.5;">${I18N.t('chat.modeVideoDesc')}</p>
                            <div style="margin-top:12px;font-size:12px;color:#4299e1;font-weight:500;">${I18N.t('chat.modeVideoTip')}</div>
                        </div>
                    </div>
                </div>
            `;
            dialogContent.querySelectorAll('.mode-card').forEach(card => {
                card.addEventListener('click', () => selectMode(card.dataset.mode));
                card.addEventListener('mouseenter', () => { card.style.borderColor = '#4299e1'; card.style.boxShadow = '0 4px 12px rgba(66,153,225,0.15)'; });
                card.addEventListener('mouseleave', () => { card.style.borderColor = '#e2e8f0'; card.style.boxShadow = 'none'; });
            });
        }

        function selectMode(mode) {
            if (!getActivePatientId()) {
                patientContextHint.textContent = '请先选择或注册一位患者';
                activePatientSelect.focus();
                return;
            }
            currentMode = mode;
            console.log("Mode selected:", mode);
            if (mode === 'video') {
                // 跳转到视频问诊页面
                window.location.href = '/video_room';
                return;
            }
            if (dialogContent) dialogContent.innerHTML = '';
            initReceptionist(mode);
        }
        // --- End Mode Selection ---

        // --- Initialization and Event Listeners ---
        try { initAutoResize(patientResponse); } catch (e) { console.error("Failed initAutoResize:", e); }
        setInputEnabled(false);
        try { /* ... (keydown listener same) ... */
            patientResponse.addEventListener('keydown',(event)=>{if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();if(!submitResponse.disabled){console.log("Enter, submit.");submitResponse.click()}else{console.log("Enter, disabled.")}}});console.log("Keydown listener added.");
        } catch (e) { console.error("Failed keydown listener:", e); }

        async function initReceptionist(mode = 'standard') { /* ... (same) ... */
            console.log("initR called, mode:", mode);isConsultationActive=false;setInputEnabled(false);clearResultsArea();appendMessage("system","连接中...",true);try{console.log("Fetching start...");const r=await fetch("/api/start_consultation",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:mode,patient_id:getActivePatientId()})});console.log(`Start status: ${r.status}`);removeLastMessage();if(!r.ok){let m=`HTTP ${r.status}`;try{const d=await r.json();m=d.message||JSON.stringify(d)}catch(e){}throw new Error(`无法开始 (${m})`)}const d=await r.json();console.log("Start data:",d);if(d&&d.status==="success"&&d.initial_message&&typeof d.initial_message==='object'){currentConsultationId=d.consultation_id;console.log("Started, ID:",currentConsultationId);const a=d.initial_message.agent_type||"receptionist";const t=d.initial_message.message;if(typeof t==="string"&&t.trim()!==""){console.log("Appending initial from:",a);appendMessage(a,t);setInputEnabled(true);isConsultationActive=true;patientResponse.focus();console.log("Init successful.");displayInteractionEvents([])}else{console.error("Initial msg invalid:",d.initial_message);throw new Error("无效初始问候语。")}}else{console.error("Invalid start response:",d);throw new Error(d.message||"无效初始信息。")}}catch(e){console.error("init FAILED:",e);removeLastMessage();appendMessage("system",`初始化失败: ${escapeHtml(e.message||"未知错误")} 请刷新。`);setInputEnabled(false);isConsultationActive=false}
        }


        // --- Submit User Message ---
        try {
            console.log("Adding submit click listener.");
            submitResponse.addEventListener('click', async () => {
                console.log("Submit clicked.");
                if (!isConsultationActive) { console.log("Submit blocked: Inactive."); return; }
                const messageText = patientResponse.value.trim();
                if (!messageText) { console.log("Submit blocked: Empty msg."); return; }

                console.log("Sending message:", messageText);
                setInputEnabled(false);

                try {
                    appendMessage("patient", messageText);
                    patientResponse.value = "";
                    patientResponse.dispatchEvent(new Event("input"));
                    appendMessage("system", "正在处理...", true);

                    console.log("Fetching /api/conversation...");
                    const response = await fetch("/api/conversation", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ consultation_id: currentConsultationId, message: messageText })
                    });
                    console.log(`Conversation response status: ${response.status}`);
                    removeLastMessage();

                    if (!response.ok) { throw new Error(`发送消息失败 (HTTP ${response.status})`); }

                    const responseData = await response.json();
                    console.log("Received response:", responseData);

                    if (responseData && responseData.agent_type && responseData.message) {
                        appendMessage(responseData.agent_type, responseData.message);
                        if (responseData.diagnosis_info) { displayDiagnosisInfo(responseData.diagnosis_info); }
                        if (responseData.prescription) { displayPrescription(responseData.prescription); }
                        else if (responseData.status === 'completed_no_prescription') {
                             const noMedMsg = I18N.t('prescription.noMedication');
                             if(diagnosisContent&&!diagnosisResultDiv.classList.contains('hidden')&&!diagnosisContent.querySelector('.prescription-details')){if(!diagnosisContent.textContent.includes(noMedMsg)){diagnosisContent.innerHTML+=`<p>${noMedMsg}</p>`}}
                         }
                        if (responseData.interaction_log) { displayInteractionEvents(responseData.interaction_log); }

                        const backendStatus = responseData.status || "in_progress";
                        const terminalStatuses = ["completed_no_prescription", "completed_prescription", "error_prescription_rejected", "error"];

                        if (terminalStatuses.includes(backendStatus)) {
                           console.log(`Ended: ${backendStatus}`); isConsultationActive=false;setInputEnabled(false);patientResponse.placeholder=I18N.t("chat.placeholderWaiting"); let endMsg=I18N.t("consult_end"); if(backendStatus.startsWith("error")||backendStatus==="error_prescription_rejected"){endMsg=I18N.t("consult_error_end")} if(!responseData.message.includes(I18N.t("consult_complete"))&&!responseData.message.includes("审核未通过")){appendMessage("system",endMsg)}
                        } else if (backendStatus === "prescription_pending" || backendStatus === "info_displayed") {
                           console.log(`Status ${backendStatus}. Input enabled.`); setInputEnabled(true); if(backendStatus==="prescription_pending"){patientResponse.placeholder=I18N.currentLang==='en'?"Processing prescription...":"处方处理中..."} patientResponse.focus();
                        } else { /* ... handle default in_progress state ... */
                           console.log("In progress, enabling input."); setInputEnabled(true); patientResponse.focus();
                        }

                    } else { throw new Error("收到服务器返回的未知格式响应。"); }

                } catch (error) {
                    console.error("Error during submitResponse handler:", error);
                    removeLastMessage();
                    let displayErrorMessage = I18N.t('chat.unknownError');
                    if (error instanceof Error) { displayErrorMessage = error.message || I18N.t('chat.errorOccurred'); }
                    else if (error) { try { displayErrorMessage = String(error); } catch (e) { displayErrorMessage = I18N.t('chat.unknownError'); } }
                    if (typeof displayErrorMessage !== 'string') {
                        displayErrorMessage = I18N.t('chat.unknownError');
                    }
                    appendMessage("system", `${I18N.t('chat.connectionError')}`);
                    setInputEnabled(true);
                }
            });
            console.log("Click listener added successfully.");
        } catch (error) {
            console.error("Failed add click listener:", error);
            if (submitResponse) submitResponse.disabled = true;
            if (patientResponse) patientResponse.disabled = true;
            appendMessage('system', '无法初始化发送，请刷新。');
        }

        // --- 用药提醒功能 ---
        async function loadReminders() {
            try {
                // 尝试从 consultation context 或页面状态获取 patient_id
                // 由于前端没有直接存储 patient_id，这里我们提供一个手动输入的简易方式
                // 或当对话结束时从后端获取（当前后端未在响应中返回 patient_id）
                // 简化处理：如果用户知道 patient_id，可以手动查看
                // 这里实现一个基于当前会话的简化版本
                const reminderContent = document.getElementById('reminderContent');
                if (!reminderContent) return;
                reminderContent.innerHTML = '<p style="color:#718096;font-size:0.9em;"><i class="fas fa-spinner fa-spin"></i> 加载中...</p>';

                // 由于前端不直接持有 patient_id，提示用户到档案页查看
                reminderContent.innerHTML = `
                    <p style="color:#718096;font-size:0.9em;">
                        <i class="fas fa-info-circle"></i>
                        用药提醒功能需要关联患者ID。<br><br>
                        问诊完成后，系统会自动记录处方信息。<br>
                        您可以前往 <a href="/profile" target="_blank">健康档案</a> 查看详细用药记录。
                    </p>`;
            } catch (e) {
                console.error("加载提醒失败:", e);
            }
        }

        const reminderToggle = document.getElementById('reminderToggle');
        const reminderPanel = document.getElementById('reminderPanel');
        if (reminderToggle && reminderPanel) {
            reminderToggle.addEventListener('click', () => {
                const isHidden = reminderPanel.classList.contains('hidden');
                if (isHidden) {
                    reminderPanel.classList.remove('hidden');
                    reminderToggle.classList.add('hidden');
                    loadReminders();
                }
            });
        }

        // --- 语音输入/输出功能 ---
        const voiceInputBtn = document.getElementById('voiceInputBtn');
        let recognition = null;
        if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            recognition = new SpeechRecognition();
            recognition.lang = 'zh-CN';
            recognition.continuous = false;
            recognition.interimResults = false;

            recognition.onstart = () => {
                voiceInputBtn.style.color = '#e53e3e';
                voiceInputBtn.innerHTML = '<i class="fas fa-microphone-alt"></i>';
                patientResponse.placeholder = '正在聆听...';
            };
            recognition.onend = () => {
                voiceInputBtn.style.color = '#718096';
                voiceInputBtn.innerHTML = '<i class="fas fa-microphone"></i>';
                patientResponse.placeholder = '请输入您想咨询的内容...';
            };
            recognition.onresult = (event) => {
                const transcript = event.results[0][0].transcript;
                patientResponse.value += transcript;
                patientResponse.dispatchEvent(new Event('input'));
            };
            recognition.onerror = (event) => {
                console.error('语音识别错误:', event.error);
                voiceInputBtn.style.color = '#718096';
                voiceInputBtn.innerHTML = '<i class="fas fa-microphone"></i>';
            };

            voiceInputBtn.addEventListener('click', () => {
                try {
                    if (voiceInputBtn.style.color === 'rgb(229, 62, 62)') {
                        recognition.stop();
                    } else {
                        recognition.start();
                    }
                } catch (e) {
                    console.error('语音识别启动失败:', e);
                }
            });
        } else {
            if (voiceInputBtn) voiceInputBtn.style.display = 'none';
            console.log('浏览器不支持语音识别');
        }

        // 语音输出（朗读系统回复）
        function speakText(text) {
            if (!text || !window.speechSynthesis) return;
            // 取消之前的朗读
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.lang = 'zh-CN';
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            window.speechSynthesis.speak(utterance);
        }

        // 为每条系统消息添加朗读按钮
        function addSpeakButtonToMessage(wrapper, text) {
            if (!window.speechSynthesis) return;
            const speakBtn = document.createElement('button');
            speakBtn.innerHTML = '<i class="fas fa-volume-up"></i>';
            speakBtn.style.cssText = 'background:none;border:none;cursor:pointer;color:#a0aec0;margin-left:8px;font-size:12px;';
            speakBtn.title = '朗读';
            speakBtn.onclick = () => speakText(text);
            const contentDiv = wrapper.querySelector('.message-content');
            if (contentDiv) {
                const header = document.createElement('div');
                header.style.cssText = 'display:flex;align-items:center;justify-content:space-between;';
                const textDiv = document.createElement('div');
                textDiv.innerHTML = contentDiv.innerHTML;
                header.appendChild(textDiv);
                header.appendChild(speakBtn);
                contentDiv.innerHTML = '';
                contentDiv.appendChild(header);
            }
        }

        document.querySelectorAll('.report-action').forEach((button) => {
            button.addEventListener('click', async () => {
                const patientId = getActivePatientId();
                if (!patientId) {
                    patientContextHint.textContent = '请先选择患者再生成资料';
                    activePatientSelect.focus();
                    return;
                }
                button.disabled = true;
                try {
                    const suffix = button.dataset.report === 'periodic' ? 'periodic' : 'comprehensive';
                    const response = await fetch(`/api/patient/${encodeURIComponent(patientId)}/reports/${suffix}`, {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: suffix === 'periodic' ? JSON.stringify({days: 30}) : '{}'
                    });
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.message || '生成失败');
                    window.location.href = `/patient_materials?patient_id=${encodeURIComponent(patientId)}`;
                } catch (error) {
                    patientContextHint.textContent = error.message;
                    button.disabled = false;
                }
            });
        });

        console.log("正在加载患者列表...");
        loadRegisteredPatients().catch((error) => {
            patientContextHint.textContent = `患者列表加载失败：${error.message}`;
        }).finally(showModeSelection);

    } catch (error) {
        console.error("GLOBAL ERROR:", error);
        try {
            const errorDisplay = document.getElementById('dialogContent') || document.body;
            if (errorDisplay) {
                errorDisplay.innerHTML = `
                    <div style="padding:20px;color:red;font-weight:bold;border:1px solid red;margin:10px;">
                        页面脚本初始化错误！<br>
                        错误: ${escapeHtml(error.message)}<br>
                        请检查控制台(F12)。
                    </div>`;
            } else {
                alert(`页面脚本初始化错误！\n${escapeHtml(error.message)}`);
            }
        } catch (displayError) {
            console.error("Error displaying global error:", displayError);
            alert(`页面脚本初始化错误！\n${escapeHtml(error.message)}`);
        }

        try {
            const patientInput = document.getElementById('patientResponse');
            const submitButton = document.getElementById('submitResponse');
            const dialogInput = document.getElementById('dialogInput');
            
            if (patientInput) patientInput.disabled = true;
            if (submitButton) submitButton.disabled = true;
            if (dialogInput) dialogInput.classList.add('disabled');
        } catch (disableError) {
            console.error("Error disabling inputs:", disableError);
        }
    }
}); // End DOMContentLoaded

console.log("app.js: Final Clear Version v14 (Final escapeHtml Fix) - Script finished loading.");
