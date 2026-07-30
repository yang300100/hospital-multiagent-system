/**
 * 视频问诊系统 - WebRTC 客户端 v2
 * 支持实时视频通话、屏幕共享、AI 助手、文字聊天、语音转录
 * 改进: 修复信令竞态、ICE 服务器动态获取、房间设置表单、取消等待
 */
console.log("video_consultation.js: v2 脚本加载中...");

document.addEventListener('DOMContentLoaded', () => {
    console.log("video_consultation.js: DOMContentLoaded 事件触发");

    // ===================================================================
    // DOM 元素引用
    // ===================================================================
    const $ = (id) => {
        const el = document.getElementById(id);
        if (!el) console.warn("video_consultation.js: 元素未找到: #" + id);
        return el;
    };

    const dom = {
        // 设置表单
        roomSetupOverlay: $('roomSetupOverlay'),
        setupName: $('setupName'),
        setupDepartment: $('setupDepartment'),
        setupSymptoms: $('setupSymptoms'),
        setupStartBtn: $('setupStartBtn'),

        // 视频
        remoteVideo: $('remoteVideo'),
        localVideo: $('localVideo'),
        remoteVideoContainer: $('remoteVideoContainer'),
        localVideoContainer: $('localVideoContainer'),
        waitingOverlay: $('waitingOverlay'),
        waitingDepartment: $('waitingDepartment'),
        waitingTime: $('waitingTime'),
        remoteLabel: $('remoteLabel'),
        transcriptionOverlay: $('transcriptionOverlay'),
        transcriptionContent: $('transcriptionContent'),
        roomIdBadge: $('roomIdBadge'),
        callTimer: $('callTimer'),
        connectionIndicator: $('connectionIndicator'),
        videoControls: $('videoControls'),

        // Toast
        errorToast: $('errorToast'),
        errorToastMsg: $('errorToastMsg'),

        // 控制按钮
        micBtn: $('micBtn'),
        cameraBtn: $('cameraBtn'),
        screenShareBtn: $('screenShareBtn'),
        endCallBtn: $('endCallBtn'),
        chatToggleBtn: $('chatToggleBtn'),
        aiPanelToggleBtn: $('aiPanelToggleBtn'),
        settingsBtn: $('settingsBtn'),
        cancelWaitingBtn: $('cancelWaitingBtn'),

        // 面板
        aiSuggestionPanel: $('aiSuggestionPanel'),
        aiSuggestionContent: $('aiSuggestionContent'),
        aiPanelCloseBtn: $('aiPanelCloseBtn'),
        chatPanel: $('chatPanel'),
        chatMessages: $('chatMessages'),
        chatInput: $('chatInput'),
        chatSendBtn: $('chatSendBtn'),
        chatPanelCloseBtn: $('chatPanelCloseBtn'),
        settingsPanel: $('settingsPanel'),
        cameraSelect: $('cameraSelect'),
        micSelect: $('micSelect'),
        speakerSelect: $('speakerSelect'),
        settingsCloseBtn: $('settingsCloseBtn'),

        // 医疗记录
        medicalRecordOverlay: $('medicalRecordOverlay'),
        recordBody: $('recordBody'),
        recordCloseBtn: $('recordCloseBtn'),
        recordEditBtn: $('recordEditBtn'),
        recordSaveBtn: $('recordSaveBtn'),
    };

    // 检查必要元素
    const required = ['remoteVideo', 'localVideo', 'endCallBtn'];
    const missingRequired = required.filter(id => !dom[id]);
    if (missingRequired.length > 0) {
        console.error("video_consultation.js: 缺少必要元素:", missingRequired);
        return;
    }

    // ===================================================================
    // 状态变量
    // ===================================================================
    let state = {
        roomId: '',
        role: 'patient',
        userId: '',
        userName: '访客',
        roomStatus: 'waiting',
        peerConnected: false,
        micOn: true,
        cameraOn: true,
        screenSharing: false,
        callStartTime: null,
        callTimerInterval: null,
        reconnecting: false,
        iceServers: null,             // 从后端获取的 ICE 服务器列表
    };

    // WebRTC 对象
    let peerConnection = null;
    let localStream = null;
    let screenStream = null;
    let socket = null;

    // 转录
    let speechRecognition = null;
    let transcriptionEnabled = true;
    let lastTranscriptionText = '';
    let toastHideTimer = null;

    // ===================================================================
    // 工具函数
    // ===================================================================

    function escapeHtml(unsafe) {
        if (unsafe === null || unsafe === undefined) return '';
        try { return String(unsafe).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;"); }
        catch (e) { return ''; }
    }

    function formatCallTime(seconds) {
        const m = Math.floor(seconds / 60), s = seconds % 60;
        return String(m).padStart(2,'0') + ':' + String(s).padStart(2,'0');
    }

    function setConnectionStatus(status) {
        if (dom.connectionIndicator) dom.connectionIndicator.className = 'connection-indicator ' + status;
    }

    function showToast(message, durationMs) {
        if (!dom.errorToast || !dom.errorToastMsg) return;
        dom.errorToastMsg.textContent = message;
        dom.errorToast.classList.remove('hidden');
        if (toastHideTimer) clearTimeout(toastHideTimer);
        if (durationMs === undefined) durationMs = 5000;
        if (durationMs > 0) toastHideTimer = setTimeout(() => dom.errorToast.classList.add('hidden'), durationMs);
    }

    // ===================================================================
    // 计时器
    // ===================================================================

    function startCallTimer() {
        state.callStartTime = Date.now();
        if (state.callTimerInterval) clearInterval(state.callTimerInterval);
        state.callTimerInterval = setInterval(() => {
            const elapsed = Math.floor((Date.now() - state.callStartTime) / 1000);
            if (dom.callTimer) dom.callTimer.textContent = formatCallTime(elapsed);
        }, 1000);
    }

    function stopCallTimer() {
        if (state.callTimerInterval) { clearInterval(state.callTimerInterval); state.callTimerInterval = null; }
    }

    // ===================================================================
    // Socket.IO 连接（页面加载时立刻连接，消除竞态）
    // ===================================================================

    function connectSocket() {
        console.log("video_consultation.js: 连接 Socket.IO...");

        socket = io({
            transports: ['websocket', 'polling'],
            reconnection: true,
            reconnectionAttempts: 10,
            reconnectionDelay: 1000,
            reconnectionDelayMax: 5000,
        });

        socket.on('connect', () => {
            console.log("video_consultation.js: Socket.IO 已连接, SID:", socket.id);
            setConnectionStatus('connected');
            // 如果此时已有 roomId（重连场景），自动重新加入房间
            if (state.roomId) {
                console.log("video_consultation.js: 自动重新加入房间", state.roomId);
                joinRoom();
            }
        });
        socket.on('disconnect', (reason) => {
            console.warn("video_consultation.js: Socket.IO 断开:", reason);
            setConnectionStatus('disconnected');
            state.peerConnected = false;
            if (state.roomId) showToast(I18N.t('video.disconnected'));
        });
        socket.on('reconnect', (attemptNumber) => {
            console.log("video_consultation.js: 重连成功 (尝试", attemptNumber, ")");
            setConnectionStatus('connected');
            if (state.roomId) joinRoom();
        });
        socket.on('reconnect_attempt', (attemptNumber) => {
            console.log("video_consultation.js: 重连尝试 #", attemptNumber);
            setConnectionStatus('connecting');
        });

        // 信令事件
        socket.on('room_joined', handleRoomJoined);
        socket.on('peer_joined', handlePeerJoined);
        socket.on('signal', handleSignal);
        socket.on('ice_candidate', handleIceCandidate);
        socket.on('peer_disconnected', handlePeerDisconnected);
        socket.on('room_ended', handleRoomEnded);
        socket.on('error', handleSocketError);

        // 功能事件
        socket.on('transcription_update', handleTranscriptionUpdate);
        socket.on('ai_suggestion', handleAISuggestion);
        socket.on('chat_message', handleChatMessage);
        socket.on('screen_share_started', handleScreenShareNotification);
        socket.on('screen_share_stopped', handleScreenShareNotification);
        socket.on('medical_record_updated', handleMedicalRecordUpdated);
        socket.on('connected', () => console.log("video_consultation.js: 服务端确认连接"));
    }

    function joinRoom() {
        if (!state.roomId) { console.error("无 roomId"); return; }
        if (!socket) { console.error("无 socket 实例"); return; }

        if (!socket.connected) {
            // socket 还没连上，等待 connect 事件自动加入
            console.log("video_consultation.js: socket 尚未连接，等待 connect 事件自动 join");
            socket.once('connect', () => {
                console.log("video_consultation.js: socket 已连接，执行延迟 join");
                socket.emit('join_room', {
                    room_id: state.roomId, role: state.role,
                    user_id: state.userId, user_name: state.userName,
                });
            });
            return;
        }

        socket.emit('join_room', {
            room_id: state.roomId, role: state.role,
            user_id: state.userId, user_name: state.userName,
        });
    }

    // ===================================================================
    // 房间事件处理 — 修复信令竞态
    // ===================================================================

    function handleRoomJoined(data) {
        console.log("video_consultation.js: 已加入房间:", data);
        state.roomStatus = data.status || 'waiting';
        // 缓存后端下发的 ICE 服务器
        if (data.ice_servers && data.ice_servers.length > 0) {
            state.iceServers = data.ice_servers;
        }

        if (dom.roomIdBadge) {
            dom.roomIdBadge.textContent = I18N.t('video.roomId') + ': ' + (data.room_id || state.roomId).substring(0, 12);
        }

        if (data.status === 'active') {
            // 房间已激活（医生端正常流程，或患者重连/竞态）
            hideWaitingOverlay();
            startCallTimer();
            setConnectionStatus('connected');
            state.peerConnected = true;
            // 更新远程标签
            if (dom.remoteLabel) {
                const peerName = data.peer_name || (state.role === 'patient' ? I18N.t('video.doctor') : I18N.t('video.patient'));
                dom.remoteLabel.textContent = peerName;
            }
            startLocalStream();  // 会初始化 PeerConnection
            startSpeechRecognition();

            // ★ 患者重连活跃房间：医生的 offer 可能已丢失，2 秒后若仍未连接则主动创建 offer
            if (state.role === 'patient') {
                setTimeout(() => {
                    if (!state.peerConnected && peerConnection && localStream) {
                        console.log("video_consultation.js: 患者重连，主动创建 offer");
                        createOffer();
                    }
                }, 2000);
            }
        } else {
            // 等待医生
            showWaitingOverlay(data.patient_info || data);
            setConnectionStatus('connected');
            startLocalStream(); // 仅本地预览
        }
    }

    function handlePeerJoined(data) {
        console.log("video_consultation.js: 对方加入:", data);
        // 避免重复处理（room_joined 已经处理了 active 状态）
        if (state.roomStatus === 'active') {
            console.log("video_consultation.js: 房间已是活跃状态，跳过 peer_joined 处理");
            return;
        }
        state.roomStatus = 'active';
        hideWaitingOverlay();
        startCallTimer();
        setConnectionStatus('connected');
        state.peerConnected = true;

        if (dom.remoteLabel) dom.remoteLabel.textContent = data.name || (state.role === 'patient' ? I18N.t('video.doctor') : I18N.t('video.patient'));

        // 初始化 PeerConnection（在 startLocalStream 中已初始化则跳过）
        if (!peerConnection && localStream) {
            initPeerConnection();
        }

        // 启动语音识别
        startSpeechRecognition();
    }

    function handleSignal(data) {
        // ★ 关键修复: 如果 peerConnection 还不存在（竞态），先初始化
        if (!peerConnection) {
            console.log("video_consultation.js: 收到信令时 PeerConnection 未就绪，先初始化");
            initPeerConnection();
        }

        const sdp = data.sdp;
        const fromRole = data.from_role;
        console.log("video_consultation.js: 收到信令, 来自:", fromRole, "类型:", sdp.type);

        try {
            if (sdp.type === 'offer') {
                peerConnection.setRemoteDescription(new RTCSessionDescription(sdp))
                    .then(() => peerConnection.createAnswer())
                    .then(answer => peerConnection.setLocalDescription(answer))
                    .then(() => {
                        socket.emit('signal', {
                            room_id: state.roomId, sdp: peerConnection.localDescription, from_role: state.role,
                        });
                    })
                    .catch(err => console.error("处理 offer 失败:", err));
            } else if (sdp.type === 'answer') {
                peerConnection.setRemoteDescription(new RTCSessionDescription(sdp))
                    .catch(err => console.error("设置 answer 失败:", err));
            }
        } catch (e) {
            console.error("处理信令失败:", e);
        }
    }

    function handleIceCandidate(data) {
        if (!peerConnection) return;
        const candidate = data.candidate;
        try {
            if (candidate && candidate.candidate) {
                peerConnection.addIceCandidate(new RTCIceCandidate(candidate))
                    .catch(err => console.warn("添加 ICE 候选失败:", err));
            }
        } catch (e) { console.error("ICE 候选处理失败:", e); }
    }

    function handlePeerDisconnected(data) {
        console.log("video_consultation.js: 对方离开:", data);
        state.peerConnected = false;
        showWaitingOverlay({ message: I18N.t('video.disconnected') });
        setConnectionStatus('disconnected');
        if (dom.remoteVideo) dom.remoteVideo.srcObject = null;
    }

    function handleRoomEnded(data) {
        console.log("video_consultation.js: 房间已结束:", data);
        state.roomStatus = 'completed';
        stopCallTimer();
        stopSpeechRecognition();
        cleanupPeerConnection();
        stopLocalStream();
        if (data.medical_record) {
            showMedicalRecord(data.medical_record);
        } else {
            showMedicalRecordPlaceholder();
        }
    }

    function handleSocketError(data) {
        console.error("video_consultation.js: Socket.IO 错误:", data);
        showToast(I18N.t('common.error') + ': ' + (data.message || ''), 8000);
    }

    // ===================================================================
    // ICE 服务器获取
    // ===================================================================

    async function fetchIceServers() {
        if (!state.roomId) return;
        try {
            const resp = await fetch('/api/video/rooms/' + state.roomId);
            if (!resp.ok) return;
            const data = await resp.json();
            if (data.status === 'success' && data.ice_servers && data.ice_servers.length > 0) {
                state.iceServers = data.ice_servers;
                console.log("video_consultation.js: 已获取 ICE 服务器:", data.ice_servers.length, "个");
            }
        } catch (e) {
            console.warn("video_consultation.js: 获取 ICE 服务器失败:", e);
        }
    }

    // ===================================================================
    // 取消等待 — 患者取消等待
    // ===================================================================

    async function cancelWaiting() {
        if (!confirm(I18N.t('video.cancelWaiting'))) return;
        stopCallTimer();
        stopSpeechRecognition();

        // REST API 确保房间被取消
        const roomIdToCancel = state.roomId;
        try {
            await fetch('/api/video/rooms/' + roomIdToCancel + '/end', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ended_by: 'patient' }),
            });
        } catch (e) { console.warn('REST end_room 失败:', e); }

        if (socket && socket.connected) {
            socket.emit('end_room', { room_id: roomIdToCancel, ended_by: 'patient' });
            socket.emit('leave_room', { room_id: roomIdToCancel, role: state.role });
            socket.disconnect();
        }
        cleanupPeerConnection();
        stopLocalStream();
        state.roomStatus = 'cancelled';
        window.location.href = '/';
        window.location.href = '/';
    }

    // ===================================================================
    // 等待覆盖层
    // ===================================================================

    function showWaitingOverlay(info) {
        if (dom.waitingOverlay) dom.waitingOverlay.classList.remove('hidden');
        if (dom.waitingDepartment) {
            dom.waitingDepartment.textContent = I18N.t('video.department') + ': ' + (info.department || '未指定');
        }
        if (dom.waitingTime) {
            dom.waitingTime.textContent = info.message || I18N.t('video.waitingDoctor');
        }
    }

    function hideWaitingOverlay() {
        if (dom.waitingOverlay) dom.waitingOverlay.classList.add('hidden');
    }

    // ===================================================================
    // WebRTC 媒体流
    // ===================================================================

    async function startLocalStream() {
        try {
            console.log("video_consultation.js: 获取本地媒体流...");
            localStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
                audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
            });

            if (dom.localVideo) dom.localVideo.srcObject = localStream;
            if (dom.localVideoContainer) dom.localVideoContainer.classList.remove('hidden');
            console.log("video_consultation.js: 本地媒体流已获取");
            await populateDeviceList();

            // ★ 医生端: 房间已激活时，初始化 PeerConnection 并创建 offer
            if (state.roomStatus === 'active' && !peerConnection) {
                // 先获取 ICE 服务器再初始化
                await fetchIceServers();
                initPeerConnection();
                if (state.role === 'doctor') {
                    // 延迟一小段时间确保患者已准备好
                    setTimeout(() => createOffer(), 500);
                }
            }

        } catch (err) {
            console.error("video_consultation.js: 获取媒体流失败:", err);
            if (err.name === 'NotAllowedError') {
                showToast(I18N.t('common.error'), 10000);
            } else if (err.name === 'NotFoundError') {
                showToast(I18N.t('common.error'), 8000);
            } else {
                showToast(I18N.t('common.error') + ': ' + (err.message || ''), 8000);
            }
            // 降级：仅音频
            try {
                localStream = await navigator.mediaDevices.getUserMedia({ video: false, audio: true });
                if (dom.localVideoContainer) dom.localVideoContainer.classList.add('hidden');
                console.log("video_consultation.js: 降级为纯音频模式");
                // 对于医生端，仍然初始化 PeerConnection
                if (state.roomStatus === 'active' && !peerConnection) {
                    await fetchIceServers();
                    initPeerConnection();
                    if (state.role === 'doctor') setTimeout(() => createOffer(), 500);
                }
            } catch (audioErr) {
                console.error("video_consultation.js: 无法获取任何媒体流:", audioErr);
                showToast(I18N.t('common.error'), 0);
            }
        }
    }

    function stopLocalStream() {
        if (localStream) { localStream.getTracks().forEach(t => t.stop()); localStream = null; }
        if (screenStream) { screenStream.getTracks().forEach(t => t.stop()); screenStream = null; }
        if (dom.localVideo) dom.localVideo.srcObject = null;
        if (dom.remoteVideo) dom.remoteVideo.srcObject = null;
    }

    async function populateDeviceList() {
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const populate = (selectEl, kind) => {
                if (!selectEl) return;
                selectEl.innerHTML = '';
                devices.filter(d => d.kind === kind).forEach(d => {
                    const opt = document.createElement('option');
                    opt.value = d.deviceId;
                    opt.textContent = d.label || (kind === 'videoinput' ? I18N.t('video.camera') : kind === 'audioinput' ? I18N.t('video.mic') : '扬声器') + ' ' + (selectEl.options.length + 1);
                    selectEl.appendChild(opt);
                });
            };
            populate(dom.cameraSelect, 'videoinput');
            populate(dom.micSelect, 'audioinput');
            populate(dom.speakerSelect, 'audiooutput');
        } catch (e) { console.warn("获取设备列表失败:", e); }
    }

    // ===================================================================
    // PeerConnection 管理 — 使用后端 ICE 服务器
    // ===================================================================

    function initPeerConnection() {
        console.log("video_consultation.js: 初始化 PeerConnection...");

        // 使用后端下发的 ICE 服务器，或默认 STUN
        const iceServers = (state.iceServers && state.iceServers.length > 0)
            ? state.iceServers
            : [
                { urls: 'stun:stun.l.google.com:19302' },
                { urls: 'stun:stun1.l.google.com:19302' },
                { urls: 'stun:stun2.l.google.com:19302' },
            ];

        console.log("video_consultation.js: ICE 服务器:", iceServers);
        const config = { iceServers: iceServers };
        peerConnection = new RTCPeerConnection(config);

        // 添加本地流
        if (localStream) {
            localStream.getTracks().forEach(track => {
                try { peerConnection.addTrack(track, localStream); } catch (e) { console.warn("添加 track 失败:", e); }
            });
        }

        // ICE 候选
        peerConnection.onicecandidate = (event) => {
            if (event.candidate) {
                socket.emit('ice_candidate', {
                    room_id: state.roomId, candidate: event.candidate, from_role: state.role,
                });
            }
        };

        // ICE 连接状态
        peerConnection.oniceconnectionstatechange = () => {
            console.log("video_consultation.js: ICE 状态:", peerConnection.iceConnectionState);
            switch (peerConnection.iceConnectionState) {
                case 'connected': case 'completed':
                    setConnectionStatus('connected'); state.peerConnected = true; break;
                case 'disconnected':
                    setConnectionStatus('disconnected'); state.peerConnected = false;
                    showToast(I18N.t('video.disconnected'));
                    break;
                case 'failed':
                    setConnectionStatus('disconnected'); state.peerConnected = false;
                    showToast(I18N.t('common.error'), 10000);
                    break;
                case 'checking': setConnectionStatus('connecting'); break;
            }
        };

        // 连接状态
        peerConnection.onconnectionstatechange = () => {
            console.log("video_consultation.js: 连接状态:", peerConnection.connectionState);
            if (peerConnection.connectionState === 'failed' || peerConnection.connectionState === 'closed') {
                setConnectionStatus('disconnected');
            }
        };

        // 接收远程流
        peerConnection.ontrack = (event) => {
            console.log("video_consultation.js: 收到远程轨道:", event.track.kind);
            if (dom.remoteVideo && event.streams[0]) {
                dom.remoteVideo.srcObject = event.streams[0];
                hideWaitingOverlay();
            }
        };

        peerConnection.onsignalingstatechange = () => {
            console.log("video_consultation.js: 信令状态:", peerConnection.signalingState);
        };
    }

    async function createOffer() {
        if (!peerConnection) initPeerConnection();

        // 检查信令状态，避免在 non-stable 状态创建 offer
        if (peerConnection.signalingState !== 'stable') {
            console.warn("video_consultation.js: 信令状态非 stable (", peerConnection.signalingState, ")，跳过创建 offer");
            return;
        }

        try {
            console.log("video_consultation.js: 创建 offer...");
            const offer = await peerConnection.createOffer();
            await peerConnection.setLocalDescription(offer);
            socket.emit('signal', {
                room_id: state.roomId, sdp: peerConnection.localDescription, from_role: state.role,
            });
        } catch (err) {
            console.error("video_consultation.js: 创建 offer 失败:", err);
            showToast(I18N.t('common.error'), 8000);
        }
    }

    function cleanupPeerConnection() {
        if (peerConnection) {
            peerConnection.onicecandidate = null;
            peerConnection.ontrack = null;
            peerConnection.oniceconnectionstatechange = null;
            peerConnection.onconnectionstatechange = null;
            peerConnection.onsignalingstatechange = null;
            peerConnection.close();
            peerConnection = null;
            console.log("video_consultation.js: PeerConnection 已清理");
        }
    }

    // ===================================================================
    // 屏幕共享
    // ===================================================================

    async function toggleScreenShare() {
        if (state.screenSharing) { stopScreenShare(); } else { await startScreenShare(); }
    }

    async function startScreenShare() {
        try {
            console.log("video_consultation.js: 开始屏幕共享...");
            screenStream = await navigator.mediaDevices.getDisplayMedia({ video: { cursor: 'always' }, audio: false });
            if (peerConnection) {
                const senders = peerConnection.getSenders();
                const videoSender = senders.find(s => s.track && s.track.kind === 'video');
                const screenTrack = screenStream.getVideoTracks()[0];
                if (videoSender) { await videoSender.replaceTrack(screenTrack); }
                else { peerConnection.addTrack(screenTrack, screenStream); }
            }
            screenStream.getVideoTracks()[0].onended = () => stopScreenShare();
            state.screenSharing = true;
            if (dom.screenShareBtn) {
                dom.screenShareBtn.classList.add('active');
                dom.screenShareBtn.innerHTML = '<i class="fas fa-desktop" style="color:#facc15;"></i>';
            }
            socket.emit('screen_share_started', { room_id: state.roomId });
        } catch (err) { console.error("屏幕共享失败:", err); }
    }

    function stopScreenShare() {
        if (screenStream) { screenStream.getTracks().forEach(t => t.stop()); screenStream = null; }
        if (peerConnection && localStream) {
            const senders = peerConnection.getSenders();
            const videoSender = senders.find(s => s.track && s.track.kind === 'video');
            const cameraTrack = localStream.getVideoTracks()[0];
            if (videoSender && cameraTrack) { videoSender.replaceTrack(cameraTrack).catch(() => {}); }
        }
        state.screenSharing = false;
        if (dom.screenShareBtn) {
            dom.screenShareBtn.classList.remove('active');
            dom.screenShareBtn.innerHTML = '<i class="fas fa-desktop"></i>';
        }
        socket.emit('screen_share_stopped', { room_id: state.roomId });
    }

    // ===================================================================
    // 语音识别（转录）
    // ===================================================================

    function startSpeechRecognition() {
        if (speechRecognition && speechRecognition.running) return;
        const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognitionAPI) { console.warn("浏览器不支持语音识别"); return; }

        try {
            speechRecognition = new SpeechRecognitionAPI();
            speechRecognition.lang = 'zh-CN'; speechRecognition.continuous = true;
            speechRecognition.interimResults = true; speechRecognition.maxAlternatives = 1;

            speechRecognition.onresult = (event) => {
                let interim = '', final = '';
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    const result = event.results[i];
                    if (result.isFinal) { final += result[0].transcript; } else { interim += result[0].transcript; }
                }
                const displayText = final || interim;
                if (displayText && dom.transcriptionContent) {
                    dom.transcriptionContent.textContent = displayText;
                    if (dom.transcriptionOverlay) dom.transcriptionOverlay.classList.remove('hidden');
                }
                if (final && final !== lastTranscriptionText && socket && socket.connected) {
                    lastTranscriptionText = final;
                    socket.emit('transcription', { room_id: state.roomId, speaker: state.role, text: final });
                }
            };
            speechRecognition.onerror = (event) => {
                console.warn("语音识别错误:", event.error);
                if (event.error === 'not-allowed') { transcriptionEnabled = false; }
            };
            speechRecognition.onend = () => {
                if (transcriptionEnabled && state.roomStatus !== 'completed') {
                    setTimeout(() => { try { speechRecognition.start(); } catch (e) {} }, 500);
                }
            };
            speechRecognition.start(); speechRecognition.running = true;
        } catch (e) { console.error("启动语音识别失败:", e); }
    }

    function stopSpeechRecognition() {
        if (speechRecognition) {
            try { speechRecognition.stop(); speechRecognition.running = false; } catch (e) {}
            speechRecognition = null;
        }
    }

    function handleTranscriptionUpdate(data) {
        if (data.speaker !== state.role && dom.transcriptionContent) {
            dom.transcriptionContent.textContent = (data.speaker === 'doctor' ? '【' + I18N.t('video.doctor') + '】' : '【' + I18N.t('video.patient') + '】') + ' ' + data.text;
            if (dom.transcriptionOverlay) dom.transcriptionOverlay.classList.remove('hidden');
            clearTimeout(dom.transcriptionOverlay._hideTimeout);
            dom.transcriptionOverlay._hideTimeout = setTimeout(() => {
                if (dom.transcriptionContent) dom.transcriptionContent.textContent = '';
                if (dom.transcriptionOverlay) dom.transcriptionOverlay.classList.add('hidden');
            }, 4000);
        }
    }

    function handleScreenShareNotification(data) {
        console.log("video_consultation.js: 屏幕共享通知:", data);
    }

    // ===================================================================
    // AI 建议
    // ===================================================================

    function handleAISuggestion(data) {
        if (!dom.aiSuggestionContent) return;
        const placeholder = dom.aiSuggestionContent.querySelector('.panel-placeholder');
        if (placeholder) placeholder.remove();

        const card = document.createElement('div'); card.className = 'ai-suggestion-card';
        const typeMap = {
            diagnostic_hint:'诊断提示', question_suggestion:'建议追问', warning:'⚠ 警告',
            drug_interaction:'药物作用', info_lookup:'参考信息', general:'AI 建议',
        };
        const typeLabel = typeMap[data.type] || data.type || I18N.t('video.aiSuggestion');
        card.innerHTML = `<span class="suggestion-type ${data.type||'general'}">${typeLabel}</span>
            <div class="suggestion-content">${escapeHtml(data.content||'')}</div>
            <div class="suggestion-confidence">置信度: ${Math.round((data.confidence||0.5)*100)}%</div>`;
        dom.aiSuggestionContent.insertBefore(card, dom.aiSuggestionContent.firstChild);
        while (dom.aiSuggestionContent.children.length > 20) { dom.aiSuggestionContent.lastChild.remove(); }
    }

    // ===================================================================
    // 文字聊天
    // ===================================================================

    function sendChatMessage() {
        if (!dom.chatInput) return;
        const text = dom.chatInput.value.trim(); if (!text) return;
        if (socket && socket.connected) {
            socket.emit('chat_message', { room_id: state.roomId, text: text, sender_role: state.role });
            appendChatMessage(state.role, text);
        }
        dom.chatInput.value = '';
    }

    function handleChatMessage(data) { appendChatMessage(data.sender_role, data.text, data.timestamp); }

    function appendChatMessage(senderRole, text, timestamp) {
        if (!dom.chatMessages) return;
        const placeholder = dom.chatMessages.querySelector('.panel-placeholder');
        if (placeholder) placeholder.remove();
        const msg = document.createElement('div'); msg.className = 'chat-message ' + senderRole;
        const time = timestamp ? new Date(timestamp).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})
            : new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'});
        const senderLabel = senderRole === 'doctor' ? '👨‍⚕️ ' + I18N.t('video.doctor') : '🧑 ' + I18N.t('video.patient');
        msg.innerHTML = `<div class="chat-sender">${senderLabel}</div>
            <div class="chat-text">${escapeHtml(text)}</div><div class="chat-time">${time}</div>`;
        dom.chatMessages.appendChild(msg);
        dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
    }

    // ===================================================================
    // 医疗记录
    // ===================================================================

    function showMedicalRecordPlaceholder() {
        if (dom.medicalRecordOverlay) dom.medicalRecordOverlay.classList.remove('hidden');
        if (dom.recordBody) dom.recordBody.innerHTML = `<div class="diag-disclaimer">
            <i class="fas fa-info-circle"></i> ${I18N.t('video.callEnded')}，医疗记录将由 AI 生成。</div>`;
    }

    function showMedicalRecord(record) {
        if (dom.medicalRecordOverlay) dom.medicalRecordOverlay.classList.remove('hidden');
        if (!dom.recordBody) return;
        let html = '<div class="diag-report-header"><h3><i class="fas fa-file-medical-alt"></i> ' + I18N.t('video.medicalRecord') + '</h3>';
        html += '<span class="diag-timestamp">' + new Date().toLocaleString('zh-CN') + '</span></div>';
        if (record.condition) {
            html += '<div class="diag-card diag-card-primary"><div class="diag-card-title"><i class="fas fa-stethoscope"></i> 诊断结果</div>';
            html += '<div class="diag-card-body"><p class="diag-condition">' + escapeHtml(record.condition) + '</p>';
            if (record.severity) html += '<p><strong>严重程度：</strong>' + escapeHtml(record.severity) + '</p>';
            html += '</div></div>';
        }
        if (record.explanation) {
            html += '<div class="diag-card"><div class="diag-card-title"><i class="fas fa-microscope"></i> 病情分析</div>';
            html += '<div class="diag-card-body"><p>' + escapeHtml(record.explanation).replace(/\n/g,'<br>') + '</p></div></div>';
        }
        const meds = record.medications || record.treatment_plan?.medications;
        if (meds && Array.isArray(meds) && meds.length > 0) {
            html += '<div class="diag-card"><div class="diag-card-title"><i class="fas fa-prescription"></i> 用药方案</div>';
            html += '<div class="diag-card-body"><div class="med-table-wrap"><table class="med-table"><thead><tr><th>药物</th><th>用法用量</th><th>频次</th><th>疗程</th></tr></thead><tbody>';
            meds.forEach(m => {
                if (m && m.name) html += '<tr><td><strong>' + escapeHtml(m.name) + '</strong></td><td>' + escapeHtml(m.dosage||'-') + '</td><td>' + escapeHtml(m.frequency||'-') + '</td><td>' + escapeHtml(m.duration||'-') + '</td></tr>';
            });
            html += '</tbody></table></div></div></div>';
        }
        if (record.follow_up) {
            html += '<div class="diag-card"><div class="diag-card-title"><i class="fas fa-calendar-check"></i> 随访建议</div>';
            html += '<div class="diag-card-body"><p>' + escapeHtml(record.follow_up) + '</p></div></div>';
        }
        if (record.warning_signs && Array.isArray(record.warning_signs) && record.warning_signs.length > 0) {
            html += '<div class="diag-card diag-card-warning"><div class="diag-card-title"><i class="fas fa-exclamation-triangle"></i> ⚠️ 危险信号</div>';
            html += '<div class="diag-card-body"><ul>';
            record.warning_signs.forEach(s => { html += '<li>' + escapeHtml(s) + '</li>'; });
            html += '</ul></div></div>';
        }
        html += '<div class="diag-disclaimer"><i class="fas fa-info-circle"></i> 本记录由 AI 辅助生成，经医生审核确认。</div>';
        dom.recordBody.innerHTML = html;
    }

    function handleMedicalRecordUpdated(data) { console.log("病历已更新:", data); }

    // ===================================================================
    // 控制按钮
    // ===================================================================

    function toggleMic() {
        if (!localStream) return;
        const audioTracks = localStream.getAudioTracks();
        state.micOn = !state.micOn;
        audioTracks.forEach(t => { t.enabled = state.micOn; });
        if (dom.micBtn) {
            if (state.micOn) { dom.micBtn.classList.remove('off'); dom.micBtn.innerHTML = '<i class="fas fa-microphone"></i>'; }
            else { dom.micBtn.classList.add('off'); dom.micBtn.innerHTML = '<i class="fas fa-microphone-slash"></i>'; }
        }
    }

    function toggleCamera() {
        if (!localStream) return;
        const videoTracks = localStream.getVideoTracks();
        state.cameraOn = !state.cameraOn;
        videoTracks.forEach(t => { t.enabled = state.cameraOn; });
        if (dom.cameraBtn) {
            if (state.cameraOn) { dom.cameraBtn.classList.remove('off'); dom.cameraBtn.innerHTML = '<i class="fas fa-video"></i>'; }
            else { dom.cameraBtn.classList.add('off'); dom.cameraBtn.innerHTML = '<i class="fas fa-video-slash"></i>'; }
        }
    }

    function endCall() {
        if (!confirm(I18N.t('video.endCall'))) return;
        stopCallTimer(); stopSpeechRecognition();

        // ★ 双层保障：REST API + Socket.IO
        const roomIdToEnd = state.roomId;
        const role = state.role;

        // 1. 通过 REST API 结束房间（最可靠）
        try {
            fetch('/api/video/rooms/' + roomIdToEnd + '/end', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ended_by: role }),
            }).catch(() => {});
        } catch (e) {}

        // 2. 通过 Socket.IO 通知对方
        if (socket && socket.connected) {
            socket.emit('end_room', { room_id: roomIdToEnd, ended_by: role });
            socket.emit('leave_room', { room_id: roomIdToEnd, role: role });
        }

        cleanupPeerConnection(); stopLocalStream();
        state.roomStatus = 'completed';
        showMedicalRecordPlaceholder();
        if (dom.remoteVideoContainer) {
            dom.remoteVideoContainer.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:100%;color:#94a3b8;">
                <div style="text-align:center;"><i class="fas fa-check-circle" style="font-size:48px;color:#22c55e;margin-bottom:16px;"></i>
                <h3>${I18N.t('video.callEnded')}</h3><p>感谢您的使用，AI 正在生成医疗记录...</p>
                <a href="/" style="color:#4299e1;margin-top:12px;display:inline-block;">返回首页</a></div></div>`;
        }
    }

    function togglePanel(panel) {
        if (!panel) return;
        const isHidden = panel.classList.contains('hidden');
        [dom.aiSuggestionPanel, dom.chatPanel, dom.settingsPanel].forEach(p => { if (p) p.classList.add('hidden'); });
        if (isHidden) panel.classList.remove('hidden');
    }

    // ===================================================================
    // 房间设置 & 初始化
    // ===================================================================

    function getQueryParams() {
        const params = new URLSearchParams(window.location.search);
        return {
            roomId: params.get('room_id') || '',
            role: params.get('role') || '',
            userId: params.get('user_id') || '',
            userName: params.get('user_name') || '',
        };
    }

    // 从设置表单启动视频问诊（患者发起）
    // Socket.IO 已在页面加载时连好，这里只需创建房间并加入
    async function startVideoCall() {
        const patientSelect = document.getElementById('setupPatient');
        const patientId = patientSelect ? patientSelect.value : '';
        const selectedOption = patientSelect && patientSelect.selectedOptions[0];
        const name = selectedOption ? selectedOption.dataset.name : '';
        const department = (dom.setupDepartment && dom.setupDepartment.value) || '';
        const symptomsRaw = (dom.setupSymptoms && dom.setupSymptoms.value.trim()) || '';
        const symptoms = symptomsRaw ? symptomsRaw.split(/[,，;；\s]+/).filter(s => s.length > 0) : [];

        if (!patientId) {
            showToast('请先选择已注册患者', 0);
            if (patientSelect) patientSelect.focus();
            return;
        }

        if (dom.setupStartBtn) dom.setupStartBtn.disabled = true;
        state.userName = name;
        state.role = 'patient';
        state.symptoms = symptoms;
        state.department = department;

        try {
            // 第 1 步：创建视频房间
            console.log("video_consultation.js: 创建视频房间...");
            const resp = await fetch('/api/video/rooms', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    patient_id: patientId,
                    patient_name: name,
                    department: department || undefined,
                    symptoms: symptoms.length > 0 ? symptoms : undefined,
                }),
            });
            if (!resp.ok) throw new Error('HTTP ' + resp.status);
            const data = await resp.json();
            if (data.status !== 'success') throw new Error(data.message || '创建房间失败');

            state.roomId = data.room_id;
            console.log("video_consultation.js: 房间已创建:", state.roomId);

            // 缓存 ICE 服务器
            if (data.ice_servers) state.iceServers = data.ice_servers;

            // 隐藏设置表单，显示视频控件
            if (dom.roomSetupOverlay) dom.roomSetupOverlay.classList.add('hidden');
            if (dom.videoControls) dom.videoControls.classList.remove('hidden');

            // 第 2 步：加入 Socket.IO 房间（socket 已在页面加载时连好）
            joinRoom();
            console.log("video_consultation.js: 已发送 join_room 请求，等待医生...");

        } catch (err) {
            console.error("video_consultation.js: 启动视频问诊失败:", err);
            showToast(I18N.t('common.error') + ': ' + (err.message || ''), 0);
            if (dom.setupStartBtn) dom.setupStartBtn.disabled = false;
        }
    }

    // 暴露 startVideoCall 到全局作用域（供 onclick 调用）
    window.startVideoCall = startVideoCall;

    async function loadRegisteredPatientsForVideo() {
        const select = document.getElementById('setupPatient');
        const hint = document.getElementById('setupPatientHint');
        if (!select) return;
        const response = await fetch('/api/patients');
        const data = await response.json();
        if (!response.ok) throw new Error(data.message || '患者列表加载失败');
        const patients = data.patients || [];
        select.innerHTML = '<option value="">请选择患者</option>';
        patients.forEach((patient) => {
            const option = new Option(`${patient.name || '未命名患者'} · ${patient.patient_id}`, patient.patient_id);
            option.dataset.name = patient.name || patient.patient_id;
            select.add(option);
        });
        const savedId = localStorage.getItem('active_patient_id') || '';
        if (patients.some((patient) => patient.patient_id === savedId)) select.value = savedId;
        if (hint) hint.textContent = patients.length ? '本次视频问诊会归入所选患者档案。' : '暂无患者，请先前往患者中心注册。';
        if (dom.setupStartBtn) dom.setupStartBtn.disabled = patients.length === 0;
    }

    async function initVideoConsultation() {
        console.log("video_consultation.js: 初始化视频问诊...");
        const qp = getQueryParams();

        // ★ 第一件事：立刻连接 Socket.IO（无论哪种流程都需要）
        connectSocket();

        if (qp.roomId) {
            // 有 room_id：医生接入或患者重连
            state.roomId = qp.roomId;
            state.role = qp.role || 'patient';
            state.userId = qp.userId || '';
            state.userName = qp.userName || '访客';

            // 获取 ICE 服务器
            await fetchIceServers();

            // 隐藏设置表单
            if (dom.roomSetupOverlay) dom.roomSetupOverlay.classList.add('hidden');
            if (dom.videoControls) dom.videoControls.classList.remove('hidden');

            // socket 的 connect 事件处理函数中会自动调用 joinRoom()
            // （因为此时 state.roomId 已经设置）
            if (socket.connected) {
                joinRoom();
            }
            // 如果 socket 还没连上，connect 事件处理函数会补调用
        } else {
            // 无 room_id：选择正式患者后再发起问诊
            state.role = 'patient';
            await loadRegisteredPatientsForVideo().catch((error) => {
                showToast(error.message || '患者列表加载失败', 0);
                if (dom.setupStartBtn) dom.setupStartBtn.disabled = true;
            });
            if (dom.roomSetupOverlay) dom.roomSetupOverlay.classList.remove('hidden');
            if (dom.videoControls) dom.videoControls.classList.add('hidden');
            // socket 已在后台连接中，用户填写表单期间自然会连上
            console.log("video_consultation.js: 显示房间设置表单，Socket.IO 后台连接中...");
        }
    }

    // ===================================================================
    // 事件绑定
    // ===================================================================

    if (dom.micBtn) dom.micBtn.addEventListener('click', toggleMic);
    if (dom.cameraBtn) dom.cameraBtn.addEventListener('click', toggleCamera);
    if (dom.screenShareBtn) dom.screenShareBtn.addEventListener('click', toggleScreenShare);
    if (dom.endCallBtn) dom.endCallBtn.addEventListener('click', endCall);
    if (dom.cancelWaitingBtn) dom.cancelWaitingBtn.addEventListener('click', cancelWaiting);

    if (dom.chatToggleBtn) dom.chatToggleBtn.addEventListener('click', () => togglePanel(dom.chatPanel));
    if (dom.aiPanelToggleBtn) dom.aiPanelToggleBtn.addEventListener('click', () => togglePanel(dom.aiSuggestionPanel));
    if (dom.settingsBtn) dom.settingsBtn.addEventListener('click', () => togglePanel(dom.settingsPanel));
    if (dom.aiPanelCloseBtn) dom.aiPanelCloseBtn.addEventListener('click', () => { if (dom.aiSuggestionPanel) dom.aiSuggestionPanel.classList.add('hidden'); });
    if (dom.chatPanelCloseBtn) dom.chatPanelCloseBtn.addEventListener('click', () => { if (dom.chatPanel) dom.chatPanel.classList.add('hidden'); });
    if (dom.settingsCloseBtn) dom.settingsCloseBtn.addEventListener('click', () => { if (dom.settingsPanel) dom.settingsPanel.classList.add('hidden'); });
    if (dom.chatSendBtn) dom.chatSendBtn.addEventListener('click', sendChatMessage);
    if (dom.chatInput) dom.chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChatMessage(); } });

    if (dom.recordCloseBtn) dom.recordCloseBtn.addEventListener('click', () => {
        if (dom.medicalRecordOverlay) dom.medicalRecordOverlay.classList.add('hidden');
        window.location.href = '/';
    });
    if (dom.recordSaveBtn) dom.recordSaveBtn.addEventListener('click', () => {
        showToast(I18N.t('video.medicalRecord'), 3000);
        setTimeout(() => window.location.href = '/', 1000);
    });
    if (dom.recordEditBtn) dom.recordEditBtn.addEventListener('click', () => {
        if (dom.recordBody) dom.recordBody.contentEditable = 'true';
        showToast('现在可以编辑病历内容。编辑完成后请点击"保存"。', 4000);
    });

    // 设备切换
    if (dom.cameraSelect) {
        dom.cameraSelect.addEventListener('change', async () => {
            try {
                const deviceId = dom.cameraSelect.value;
                const newStream = await navigator.mediaDevices.getUserMedia({
                    video: { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: true,
                });
                if (localStream && peerConnection) {
                    const oldVideoTrack = localStream.getVideoTracks()[0];
                    const newVideoTrack = newStream.getVideoTracks()[0];
                    const sender = peerConnection.getSenders().find(s => s.track && s.track.kind === 'video');
                    if (sender) await sender.replaceTrack(newVideoTrack);
                    if (oldVideoTrack) oldVideoTrack.stop();
                }
                if (localStream) { localStream.getTracks().forEach(t => t.stop()); }
                localStream = newStream;
                if (dom.localVideo) dom.localVideo.srcObject = localStream;
            } catch (e) { console.error("切换摄像头失败:", e); }
        });
    }

    // 键盘快捷键
    document.addEventListener('keydown', (e) => {
        if (e.ctrlKey || e.metaKey) {
            switch (e.key.toLowerCase()) {
                case 'm': e.preventDefault(); toggleMic(); break;
                case 'e':
                    if (socket && socket.connected) { e.preventDefault(); socket.emit('request_ai_suggestion', { room_id: state.roomId }); }
                    break;
            }
        }
    });

    window.addEventListener('beforeunload', () => {
        stopCallTimer(); stopSpeechRecognition();
        if (socket && socket.connected) { socket.emit('leave_room', { room_id: state.roomId, role: state.role }); socket.disconnect(); }
        cleanupPeerConnection(); stopLocalStream();
    });

    // ===================================================================
    // 启动
    // ===================================================================

    initVideoConsultation();
    console.log("video_consultation.js: v2 初始化完成");
});
        if (!patientId) {
            showToast('请先选择已注册患者', 0);
            if (patientSelect) patientSelect.focus();
            return;
        }
