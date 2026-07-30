/**
 * 私人医生系统 — 中英双语国际化模块
 * Personal Doctor System — Bilingual I18N Module
 *
 * 特性：
 * - 嵌套字典 + 点号 key 查找 (e.g. I18N.t('chat.title'))
 * - 支持 data-i18n / data-i18n-placeholder / data-i18n-title / data-i18n-html
 * - localStorage 持久化 + 后端同步 (/api/language)
 * - languageChanged 自定义事件，供其他 JS 模块响应
 *
 * 用法：
 *   HTML:  <span data-i18n="common.home">首页</span>
 *   JS:    I18N.t('common.loading')
 *   Event: document.addEventListener('languageChanged', () => { ... })
 */
const I18N = {
    currentLang: localStorage.getItem('app_lang') || 'zh',

    /**
     * 翻译字典 — 嵌套结构，按类别组织
     * 新增 key 时请同时添加 zh 和 en 条目
     */
    dict: {
        zh: {
            // ================================================================
            // 通用 / Common（所有页面共享）
            // ================================================================
            common: {
                home: '首页',
                back: '返回',
                backToHome: '返回首页',
                backToConsultation: '返回问诊',
                loading: '加载中...',
                noData: '暂无数据',
                confirm: '确认',
                cancel: '取消',
                save: '保存',
                delete: '删除',
                close: '关闭',
                search: '查询',
                refresh: '刷新',
                error: '出错',
                success: '成功',
                unknown: '未知',
                switchLang: 'English',
                systemName: '私人医生系统',
                systemLogin: '系统登录',
                copy: '复制',
                export: '导出',
                selectAll: '全选',
                deselect: '取消选择',
                more: '更多',
                detail: '详情',
                status: '状态',
            },

            // ================================================================
            // 导航 / Navigation
            // ================================================================
            nav: {
                profile: '健康档案',
                queue: '队列看板',
                history: '历史日志',
                videoRoom: '视频问诊',
                doctorLobby: '医生大厅',
                heartMonitor: '心脏监护',
                rehabAssessment: '康复评定',
            },

            // ================================================================
            // 主聊天页 / Chat (index.html)
            // ================================================================
            chat: {
                title: '私人医生 · 个人健康陪伴中心',
                placeholder: '请输入您想咨询的内容...',
                placeholderWaiting: '请等待回复或咨询已结束...',
                send: '发送',
                voiceInput: '语音输入',
                listening: '正在聆听...',
                modeSelectTitle: '请选择问诊模式',
                modeSelectDesc: '您可随时刷新页面重新选择',
                modeFast: '快速模式',
                modeFastDesc: '跳过身份验证，医生直接基于症状给出初步诊断。适合轻症自查、快速导诊。',
                modeFastWarn: '⚠ 初步诊断，仅供参考',
                modeStandard: '标准模式',
                modeStandardDesc: '完整问诊流程，支持身份确认、历史病历关联、多轮追问。适合首次就诊和复杂病情。',
                modeStandardTip: '✓ 推荐首次使用',
                modeVideo: '视频问诊',
                modeVideoDesc: '面对面视频问诊，真人医生远程看诊，AI 智能辅助诊断。适合需要远程视频咨询的患者。',
                modeVideoTip: '📹 实时视频 + AI 辅助',
                disclaimer: '本报告由AI辅助生成，仅供健康参考，不能替代专业医生的诊断和治疗建议。如有不适，请及时前往正规医疗机构就诊。',
                processing: '正在处理...',
                connectionError: '通信错误: 请检查网络并重试。',
                unknownError: '未知错误',
                errorOccurred: '发生了一个错误',
                cannotDisplay: '无法显示消息内容',
            },

            // ================================================================
            // 诊断报告 / Diagnosis Report
            // ================================================================
            diagnosis: {
                title: '诊断报告',
                result: '诊断结果',
                condition: '诊断结果',
                severity: '严重程度',
                explanation: '说明',
                mild: '轻度',
                moderate: '中度',
                severe: '重度',
                critical: '危重',
                symptomAnalysis: '病情分析',
                symptomInterpret: '症状解读',
                differentialDiag: '鉴别诊断',
                suggestedTests: '建议检查项目',
                treatmentPlan: '治疗方案',
                immediateActions: '即时处理',
                medicationPlan: '用药方案',
                possibleProcedures: '可能操作',
                lifestyleAdvice: '生活建议',
                diet: '饮食',
                exercise: '运动',
                rest: '作息',
                selfMonitor: '自我监测',
                warningSigns: '⚠️ 危险信号',
                warningSignsNote: '出现以下情况请立即就医',
                expectedRecovery: '预期恢复',
                followup: '随访建议',
                prevention: '预防建议',
                references: '参考依据',
                drug: '药物',
                dosage: '用法用量',
                frequency: '频次',
                duration: '疗程',
                purpose: '目的',
                noDetail: '暂无详细分析。',
                displayFailed: '部分诊断信息显示失败',
            },

            // ================================================================
            // 处方 / Prescription
            // ================================================================
            prescription: {
                title: '处方信息',
                medicationList: '药品清单',
                instructions: '用药说明/建议',
                notes: '注意事项/随访',
                pharmacistNotes: '药剂师建议',
                noMedication: '本次诊断无需药物处方。',
                noValidMeds: '未开具有效药物处方。',
                displayFailed: '处方信息显示失败，但您可以询问医生或药剂师获取详情。',
                takeAsDirected: '遵医嘱',
            },

            // ================================================================
            // 用药提醒 / Reminder
            // ================================================================
            reminder: {
                title: '用药提醒',
                noReminders: '暂无用药提醒...',
                loadingReminders: '加载中...',
                info: '用药提醒功能需要关联患者ID。问诊完成后，系统会自动记录处方信息。您可以前往健康档案查看详细用药记录。',
            },

            // ================================================================
            // 交互日志 / Interaction Log
            // ================================================================
            log: {
                title: '交互日志',
                hint: '交互过程将显示在此处...',
                viewHistory: '查看所有历史交互日志',
                noLogs: '暂无记录。',
                noValidLogs: '暂无有效记录。',
                loadError: '无法加载日志。',
                processError: '处理日志项时出错',
                listError: '处理日志列表时出错',
            },

            // ================================================================
            // 健康档案 / Profile
            // ================================================================
            profile: {
                title: '个人健康档案',
                enterPatientId: '输入患者ID查询档案...',
                searchPrompt: '请输入患者ID以查看健康档案',
                basicInfo: '基本信息',
                diagnosisRecords: '诊断记录',
                prescriptionRecords: '处方记录',
                healthSummary: '健康摘要',
                exportRecord: '导出病历',
                exportJson: '导出 JSON',
                exportTxt: '导出 TXT',
                noRecords: '暂无医疗记录',
                patientId: '患者ID',
                name: '姓名',
                age: '年龄',
                phone: '电话',
                source: '来源',
            },

            // ================================================================
            // 队列看板 / Queue
            // ================================================================
            queue: {
                title: '实时患者队列看板',
                currentQueue: '当前排队',
                inReception: '接待中',
                inConsultation: '问诊中',
                waitingDoctor: '等待医生',
                autoRefresh: '每5秒自动刷新',
                noQueue: '当前没有排队患者',
                consultationId: '问诊ID',
                stage: '阶段',
                lastUpdated: '最后更新',
            },

            // ================================================================
            // 日志查看器 / Logs Viewer
            // ================================================================
            logs: {
                title: '交互日志',
                availableLogs: '可用日志列表',
                selectSession: '选择一个会话ID查看详细交互日志',
                sessionId: '会话ID',
                modifiedTime: '修改时间',
                fileSize: '大小',
                action: '操作',
                view: '查看',
                logDetail: '交互日志详情',
                emptyLog: '暂无可用日志',
                emptyFile: '此日志文件为空',
                loadError: '加载日志列表出错',
                detailError: '加载日志详情出错',
                refreshLogs: '刷新日志列表',
            },

            // ================================================================
            // 视频问诊 / Video Room
            // ================================================================
            video: {
                title: '视频问诊',
                waitingDoctor: '正在等待医生接入...',
                keepNetwork: '请保持网络畅通',
                cancelWaiting: '取消等待',
                me: '我',
                mic: '麦克风',
                camera: '摄像头',
                screenShare: '屏幕共享',
                endCall: '结束通话',
                chat: '文字聊天',
                aiAssistant: 'AI助手',
                settings: '设置',
                startCall: '开始视频问诊',
                setupTitle: '发起视频问诊',
                setupDesc: '填写以下信息以开始视频问诊',
                yourName: '您的称呼',
                department: '意向科室',
                symptoms: '主要症状（选填）',
                roomId: '房间',
                transcriber: '实时字幕',
                medicalRecord: '医疗记录',
                noMedicalRecord: '尚无医疗记录',
                aiSuggestion: 'AI建议',
                noSuggestion: '暂无AI建议',
                connectionStatus: '连接状态',
                connected: '已连接',
                disconnected: '未连接',
                connecting: '连接中...',
                callEnded: '通话已结束',
                endedBy: '结束了视频问诊',
                patient: '患者',
                doctor: '医生',
                sendMessage: '发送消息',
                typeMessage: '输入消息...',
                startScreenShare: '开始屏幕共享',
                stopScreenShare: '停止屏幕共享',
            },

            // ================================================================
            // 心脏监护 / Body Monitor
            // ================================================================
            monitor: {
                title: '心脏疾病患者身体跟踪监控',
                selectPatient: '选择患者',
                selectDevice: '选择设备',
                selectCondition: '模拟病情',
                startMonitoring: '开始监护',
                stopMonitoring: '停止监护',
                trendAnalysis: 'LLM趋势分析',
                generateReport: '生成监护报告',
                deviceManagement: '设备管理',
                heartRate: '心率',
                spo2: '血氧饱和度',
                bloodPressure: '血压',
                temperature: '体温',
                ecg: '心电波形',
                bpm: 'bpm',
                mmhg: 'mmHg',
                celsius: '°C',
                connected: '已连接',
                disconnected: '未连接',
                normal: '正常',
                abnormal: '异常',
                alert: '告警',
                alerts: '告警历史',
                noAlerts: '暂无告警',
                vitalData: '生命体征数据窗口',
                recentReadings: '近期读数',
                noPatients: '暂无被监护患者',
                analysisResult: 'LLM分析结果',
                reportResult: '监护报告',
                startingMonitor: '正在启动监护...',
                stoppingMonitor: '正在停止监护...',
            },

            // ================================================================
            // 康复评定 / Rehab Assessment
            // ================================================================
            rehab: {
                title: '智能康复管理',
                selectPatient: '选择患者',
                startCamera: '开启摄像头',
                stopCamera: '关闭摄像头',
                jointSelect: '关节选择',
                measurePlane: '测量平面',
                sagittal: '矢状面',
                coronal: '冠状面',
                romMeasure: 'ROM测量',
                currentAngle: '当前角度',
                startROM: '开始ROM',
                stopROM: '停止ROM',
                gaitAnalysis: '步态分析',
                startGait: '开始录制步态',
                stopGait: '停止录制',
                saveBaseline: '保存基线',
                compareBaseline: '基线对比',
                progressReport: '康复进展报告',
                generateReport: '生成报告',
                measurementHistory: '测量历史',
                noMeasurements: '暂无测量数据',
                batchSave: '批量保存测量',
                saveMeasurement: '保存测量',
                sideLeft: '左侧',
                sideRight: '右侧',
                baslineSaved: '基线已保存',
                jointShoulder: '肩关节',
                jointElbow: '肘关节',
                jointHip: '髋关节',
                jointKnee: '膝关节',
                jointAnkle: '踝关节',
                jointWrist: '腕关节',
                degrees: '°',
                cameraNotReady: '摄像头未就绪',
                recording: '录制中...',
                processingPose: '正在处理姿态...',
            },

            // ================================================================
            // 医生大厅 / Doctor Lobby
            // ================================================================
            lobby: {
                title: '医生视频问诊大厅',
                subtitle: '实时查看等待患者',
                waiting: '等待中',
                inCall: '问诊中',
                longestWait: '最长等待',
                todayTotal: '今日总计',
                waitingAccess: '等待接入',
                inProgress: '进行中',
                noWaiting: '暂无等待患者',
                noActive: '暂无进行中的视频问诊',
                autoRefresh: '每10秒自动刷新',
                refreshNow: '立即刷新',
                joinCall: '接入问诊',
                endCall: '结束',
                viewCall: '查看',
                symptoms: '症状',
                department: '科室',
                noSymptoms: '未填写症状',
                noDepartment: '未指定科室',
                waitTime: '等待时间',
                seconds: '秒',
                minutes: '分钟',
            },
        },

        en: {
            // ================================================================
            // Common
            // ================================================================
            common: {
                home: 'Home',
                back: 'Back',
                backToHome: 'Back to Home',
                backToConsultation: 'Back to Consultation',
                loading: 'Loading...',
                noData: 'No data available',
                confirm: 'Confirm',
                cancel: 'Cancel',
                save: 'Save',
                delete: 'Delete',
                close: 'Close',
                search: 'Search',
                refresh: 'Refresh',
                error: 'Error',
                success: 'Success',
                unknown: 'Unknown',
                switchLang: '中文',
                systemName: 'Personal Doctor System',
                systemLogin: 'System Login',
                copy: 'Copy',
                export: 'Export',
                selectAll: 'Select All',
                deselect: 'Deselect',
                more: 'More',
                detail: 'Details',
                status: 'Status',
            },

            // ================================================================
            // Navigation
            // ================================================================
            nav: {
                profile: 'Health Profile',
                queue: 'Queue Board',
                history: 'History Logs',
                videoRoom: 'Video Consult',
                doctorLobby: 'Doctor Lobby',
                heartMonitor: 'Heart Monitor',
                rehabAssessment: 'Rehab Assessment',
            },

            // ================================================================
            // Chat
            // ================================================================
            chat: {
                title: 'Personal Doctor · Health Companion',
                placeholder: 'Please enter your question...',
                placeholderWaiting: 'Please wait or consultation has ended...',
                send: 'Send',
                voiceInput: 'Voice Input',
                listening: 'Listening...',
                modeSelectTitle: 'Select Consultation Mode',
                modeSelectDesc: 'You can refresh the page anytime to reselect',
                modeFast: 'Fast Mode',
                modeFastDesc: 'Skip ID verification. Doctor provides preliminary diagnosis based on symptoms. Suitable for minor self-checks and quick triage.',
                modeFastWarn: '⚠ Preliminary diagnosis, for reference only',
                modeStandard: 'Standard Mode',
                modeStandardDesc: 'Full consultation with ID confirmation, medical history linkage, and multi-turn follow-up. Suitable for first visits and complex conditions.',
                modeStandardTip: '✓ Recommended for first-time users',
                modeVideo: 'Video Consultation',
                modeVideoDesc: 'Face-to-face video consultation with real doctors, AI-assisted diagnosis. Suitable for patients needing remote video consultation.',
                modeVideoTip: '📹 Real-time Video + AI Assistance',
                disclaimer: 'This report is AI-generated for health reference only and does not replace professional medical diagnosis and treatment advice. If you feel unwell, please visit a licensed medical facility promptly.',
                processing: 'Processing...',
                connectionError: 'Communication error: Please check your network and try again.',
                unknownError: 'Unknown error',
                errorOccurred: 'An error occurred',
                cannotDisplay: 'Cannot display message content',
            },

            // ================================================================
            // Diagnosis Report
            // ================================================================
            diagnosis: {
                title: 'Diagnosis Report',
                result: 'Diagnosis Result',
                condition: 'Condition',
                severity: 'Severity',
                explanation: 'Explanation',
                mild: 'Mild',
                moderate: 'Moderate',
                severe: 'Severe',
                critical: 'Critical',
                symptomAnalysis: 'Symptom Analysis',
                symptomInterpret: 'Symptom Interpretation',
                differentialDiag: 'Differential Diagnosis',
                suggestedTests: 'Recommended Tests',
                treatmentPlan: 'Treatment Plan',
                immediateActions: 'Immediate Actions',
                medicationPlan: 'Medication Plan',
                possibleProcedures: 'Possible Procedures',
                lifestyleAdvice: 'Lifestyle Advice',
                diet: 'Diet',
                exercise: 'Exercise',
                rest: 'Rest',
                selfMonitor: 'Self-Monitoring',
                warningSigns: '⚠️ Warning Signs',
                warningSignsNote: 'Seek immediate medical attention if the following occur',
                expectedRecovery: 'Expected Recovery',
                followup: 'Follow-up Advice',
                prevention: 'Prevention Tips',
                references: 'References',
                drug: 'Drug',
                dosage: 'Dosage',
                frequency: 'Frequency',
                duration: 'Duration',
                purpose: 'Purpose',
                noDetail: 'No detailed analysis available.',
                displayFailed: 'Partial diagnosis information display failed',
            },

            // ================================================================
            // Prescription
            // ================================================================
            prescription: {
                title: 'Prescription Information',
                medicationList: 'Medication List',
                instructions: 'Instructions',
                notes: 'Notes/Follow-up',
                pharmacistNotes: 'Pharmacist Notes',
                noMedication: 'No medication prescription needed for this diagnosis.',
                noValidMeds: 'No valid medication prescription was issued.',
                displayFailed: 'Prescription display failed, but you can ask the doctor or pharmacist for details.',
                takeAsDirected: 'As directed',
            },

            // ================================================================
            // Reminder
            // ================================================================
            reminder: {
                title: 'Medication Reminder',
                noReminders: 'No medication reminders yet...',
                loadingReminders: 'Loading...',
                info: 'Medication reminders require a patient ID. After consultation, the system will automatically record prescription info. You can visit Health Profile for detailed records.',
            },

            // ================================================================
            // Interaction Log
            // ================================================================
            log: {
                title: 'Interaction Log',
                hint: 'Interaction logs will appear here...',
                viewHistory: 'View all historical interaction logs',
                noLogs: 'No records yet.',
                noValidLogs: 'No valid records yet.',
                loadError: 'Unable to load logs.',
                processError: 'Error processing log entry',
                listError: 'Error processing log list',
            },

            // ================================================================
            // Profile
            // ================================================================
            profile: {
                title: 'Personal Health Profile',
                enterPatientId: 'Enter patient ID to look up profile...',
                searchPrompt: 'Please enter a patient ID to view their health profile',
                basicInfo: 'Basic Information',
                diagnosisRecords: 'Diagnosis Records',
                prescriptionRecords: 'Prescription Records',
                healthSummary: 'Health Summary',
                exportRecord: 'Export Record',
                exportJson: 'Export JSON',
                exportTxt: 'Export TXT',
                noRecords: 'No medical records yet',
                patientId: 'Patient ID',
                name: 'Name',
                age: 'Age',
                phone: 'Phone',
                source: 'Source',
            },

            // ================================================================
            // Queue
            // ================================================================
            queue: {
                title: 'Real-time Patient Queue Board',
                currentQueue: 'Current Queue',
                inReception: 'In Reception',
                inConsultation: 'In Consultation',
                waitingDoctor: 'Waiting for Doctor',
                autoRefresh: 'Auto-refreshes every 5 seconds',
                noQueue: 'No patients currently in queue',
                consultationId: 'Consultation ID',
                stage: 'Stage',
                lastUpdated: 'Last Updated',
            },

            // ================================================================
            // Logs Viewer
            // ================================================================
            logs: {
                title: 'Interaction Logs',
                availableLogs: 'Available Logs',
                selectSession: 'Select a session ID to view detailed interaction logs',
                sessionId: 'Session ID',
                modifiedTime: 'Modified Time',
                fileSize: 'Size',
                action: 'Action',
                view: 'View',
                logDetail: 'Interaction Log Detail',
                emptyLog: 'No logs available',
                emptyFile: 'This log file is empty',
                loadError: 'Error loading log list',
                detailError: 'Error loading log details',
                refreshLogs: 'Refresh Log List',
            },

            // ================================================================
            // Video Room
            // ================================================================
            video: {
                title: 'Video Consultation',
                waitingDoctor: 'Waiting for a doctor to join...',
                keepNetwork: 'Please keep your network connection stable',
                cancelWaiting: 'Cancel Waiting',
                me: 'Me',
                mic: 'Microphone',
                camera: 'Camera',
                screenShare: 'Screen Share',
                endCall: 'End Call',
                chat: 'Chat',
                aiAssistant: 'AI Assistant',
                settings: 'Settings',
                startCall: 'Start Video Consultation',
                setupTitle: 'Start Video Consultation',
                setupDesc: 'Fill in the information below to start',
                yourName: 'Your Name',
                department: 'Preferred Department',
                symptoms: 'Main Symptoms (optional)',
                roomId: 'Room',
                transcriber: 'Live Captions',
                medicalRecord: 'Medical Record',
                noMedicalRecord: 'No medical record yet',
                aiSuggestion: 'AI Suggestion',
                noSuggestion: 'No AI suggestions available',
                connectionStatus: 'Connection Status',
                connected: 'Connected',
                disconnected: 'Disconnected',
                connecting: 'Connecting...',
                callEnded: 'Call Ended',
                endedBy: 'ended the video consultation',
                patient: 'Patient',
                doctor: 'Doctor',
                sendMessage: 'Send Message',
                typeMessage: 'Type a message...',
                startScreenShare: 'Start Screen Share',
                stopScreenShare: 'Stop Screen Share',
            },

            // ================================================================
            // Body Monitor
            // ================================================================
            monitor: {
                title: 'Heart Disease Patient Body Tracking Monitor',
                selectPatient: 'Select Patient',
                selectDevice: 'Select Device',
                selectCondition: 'Simulated Condition',
                startMonitoring: 'Start Monitoring',
                stopMonitoring: 'Stop Monitoring',
                trendAnalysis: 'LLM Trend Analysis',
                generateReport: 'Generate Report',
                deviceManagement: 'Device Management',
                heartRate: 'Heart Rate',
                spo2: 'SpO₂',
                bloodPressure: 'Blood Pressure',
                temperature: 'Temperature',
                ecg: 'ECG Waveform',
                bpm: 'bpm',
                mmhg: 'mmHg',
                celsius: '°C',
                connected: 'Connected',
                disconnected: 'Disconnected',
                normal: 'Normal',
                abnormal: 'Abnormal',
                alert: 'Alert',
                alerts: 'Alert History',
                noAlerts: 'No alerts',
                vitalData: 'Vital Signs Data Window',
                recentReadings: 'Recent Readings',
                noPatients: 'No patients being monitored',
                analysisResult: 'LLM Analysis Result',
                reportResult: 'Monitoring Report',
                startingMonitor: 'Starting monitoring...',
                stoppingMonitor: 'Stopping monitoring...',
            },

            // ================================================================
            // Rehab Assessment
            // ================================================================
            rehab: {
                title: 'Smart Rehabilitation Management',
                selectPatient: 'Select Patient',
                startCamera: 'Start Camera',
                stopCamera: 'Stop Camera',
                jointSelect: 'Joint Selection',
                measurePlane: 'Measurement Plane',
                sagittal: 'Sagittal Plane',
                coronal: 'Coronal Plane',
                romMeasure: 'ROM Measurement',
                currentAngle: 'Current Angle',
                startROM: 'Start ROM',
                stopROM: 'Stop ROM',
                gaitAnalysis: 'Gait Analysis',
                startGait: 'Start Gait Recording',
                stopGait: 'Stop Recording',
                saveBaseline: 'Save Baseline',
                compareBaseline: 'Compare Baseline',
                progressReport: 'Rehab Progress Report',
                generateReport: 'Generate Report',
                measurementHistory: 'Measurement History',
                noMeasurements: 'No measurement data',
                batchSave: 'Batch Save',
                saveMeasurement: 'Save Measurement',
                sideLeft: 'Left',
                sideRight: 'Right',
                baslineSaved: 'Baseline saved',
                jointShoulder: 'Shoulder',
                jointElbow: 'Elbow',
                jointHip: 'Hip',
                jointKnee: 'Knee',
                jointAnkle: 'Ankle',
                jointWrist: 'Wrist',
                degrees: '°',
                cameraNotReady: 'Camera not ready',
                recording: 'Recording...',
                processingPose: 'Processing pose...',
            },

            // ================================================================
            // Doctor Lobby
            // ================================================================
            lobby: {
                title: 'Doctor Video Consultation Lobby',
                subtitle: 'Real-time waiting patient overview',
                waiting: 'Waiting',
                inCall: 'In Call',
                longestWait: 'Longest Wait',
                todayTotal: 'Today Total',
                waitingAccess: 'Waiting',
                inProgress: 'In Progress',
                noWaiting: 'No waiting patients',
                noActive: 'No active video consultations',
                autoRefresh: 'Auto-refresh every 10 seconds',
                refreshNow: 'Refresh Now',
                joinCall: 'Join Call',
                endCall: 'End',
                viewCall: 'View',
                symptoms: 'Symptoms',
                department: 'Department',
                noSymptoms: 'No symptoms provided',
                noDepartment: 'No department specified',
                waitTime: 'Wait Time',
                seconds: 's',
                minutes: 'm',
            },
        },
    },

    // ================================================================
    // 核心方法
    // ================================================================

    /**
     * 翻译 — 支持点号嵌套 key (e.g. 'chat.title')
     * @param {string} key - 点号分隔的翻译 key
     * @returns {string} 翻译后的文本，或 key 本身作为回退
     */
    t(key) {
        if (!key || typeof key !== 'string') return String(key);
        const parts = key.split('.');
        let val = this.dict[this.currentLang];
        for (const p of parts) {
            if (val && typeof val === 'object') {
                val = val[p];
            } else {
                // 当前语言中找不到 → 回退到中文
                val = this._fallback(key, parts);
                break;
            }
        }
        return val !== undefined && val !== null ? String(val) : key;
    },

    /** 回退到中文翻译 */
    _fallback(key, parts) {
        let val = this.dict['zh'];
        for (const p of parts) {
            if (val && typeof val === 'object') val = val[p];
            else return key;
        }
        return val !== undefined && val !== null ? String(val) : key;
    },

    /**
     * 设置语言并应用
     * @param {string} lang - 'zh' 或 'en'
     */
    setLang(lang) {
        if (lang !== 'zh' && lang !== 'en') return;
        if (this.currentLang === lang) return;
        this.currentLang = lang;
        localStorage.setItem('app_lang', lang);
        this.apply();
        // 同步到后端
        this._syncToBackend(lang);
        // 派发自定义事件，供其他 JS 模块监听
        document.dispatchEvent(new CustomEvent('languageChanged', { detail: { lang } }));
    },

    /** 同步语言到后端 /api/language */
    _syncToBackend(lang) {
        try {
            fetch('/api/language', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ language: lang }),
            }).catch(() => { /* 后端不可用时静默失败 */ });
        } catch (_) { /* ignore */ }
    },

    /** 切换中/英 */
    toggle() {
        this.setLang(this.currentLang === 'zh' ? 'en' : 'zh');
    },

    /**
     * 应用翻译到 DOM
     * 支持属性：
     *   data-i18n             → textContent（或 placeholder，对于 input/textarea）
     *   data-i18n-placeholder → placeholder
     *   data-i18n-title      → title
     *   data-i18n-html       → innerHTML（慎用）
     */
    apply() {
        // data-i18n → textContent / placeholder
        document.querySelectorAll('[data-i18n]').forEach(el => {
            const key = el.getAttribute('data-i18n');
            const text = this.t(key);
            if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
                // 如果 key 包含 'placeholder' 则设置 placeholder
                if (key.includes('placeholder')) {
                    el.placeholder = text;
                }
            } else {
                el.textContent = text;
            }
        });

        // data-i18n-placeholder → placeholder（明确指定）
        document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
            el.placeholder = this.t(el.getAttribute('data-i18n-placeholder'));
        });

        // data-i18n-title → title 属性
        document.querySelectorAll('[data-i18n-title]').forEach(el => {
            el.title = this.t(el.getAttribute('data-i18n-title'));
        });

        // data-i18n-html → innerHTML（仅用于需要 HTML 的场景，如链接+图标）
        document.querySelectorAll('[data-i18n-html]').forEach(el => {
            el.innerHTML = this.t(el.getAttribute('data-i18n-html'));
        });

        // 更新 <html lang="">
        document.documentElement.lang = this.currentLang;
    },

    /** 页面加载时自动应用 */
    init() {
        this.apply();
        // 从后端同步语言设置（后端可能有更准确的语言检测）
        this._loadFromBackend();
    },

    /** 从后端加载语言偏好 */
    _loadFromBackend() {
        try {
            fetch('/api/language')
                .then(r => r.json())
                .then(data => {
                    if (data.status === 'success' && data.language && data.language !== this.currentLang) {
                        this.currentLang = data.language;
                        localStorage.setItem('app_lang', data.language);
                        this.apply();
                        document.dispatchEvent(new CustomEvent('languageChanged', { detail: { lang: data.language } }));
                    }
                })
                .catch(() => { /* 后端不可用时忽略 */ });
        } catch (_) { /* ignore */ }
    },
};

// 自动应用
document.addEventListener('DOMContentLoaded', () => I18N.init());

// 暴露到全局
window.I18N = I18N;
