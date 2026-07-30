/**
 * 残疾患者外骨骼三维评定 — 前端逻辑
 * Three.js 3D 骨骼渲染 + MediaPipe Pose 姿态估计 + ROM/步态分析
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

(function () {
    'use strict';

    // ★ 页面内诊断日志 — 在页面底部状态栏和 Console 同步输出
    var _diagLines = [];
    var _diagMaxLines = 8;
    function _diag(msg) {
        console.log('[Rehab] ' + msg);
        _diagLines.push(new Date().toLocaleTimeString() + ' ' + msg);
        if (_diagLines.length > _diagMaxLines) _diagLines.shift();
        var bar = document.getElementById('diagBar');
        if (bar) bar.textContent = _diagLines.join(' | ');
    }
    // 全局 JS 错误捕获
    window.addEventListener('error', function (e) {
        _diag('!! JS错误: ' + e.message + ' @ ' + e.filename + ':' + e.lineno);
    });

    // ======================================================================
    // 全局状态
    // ======================================================================
    const state = {
        patientId: '',
        webcamActive: false,
        mediaPipeReady: false,
        moveNetReady: false,
        preferMultiPerson: false,  // ★ 默认单人模式
        selectedJoint: 'knee',
        selectedSide: 'right',
        selectedPlane: 'sagittal',
        // ROM
        romActive: false,
        romAngles: [],
        // 步态
        gaitRecording: false,
        gaitFrames: [],
        // 测量缓存
        latestKeypoints: null,
        latestAngles: {},
        // 基线
        baseline: null,
        // Feature 4: Multi-person
        multiPersonMode: false,
        persons: {},           // Map<personId, {keypoints, color, lastSeen, smoothedKeypoints}>
        selectedPersonId: null,
        personIdCounter: 0,
        // Feature 1: Posture alerts
        postureAlerts: [],
        postureAlertEnabled: true,
        anomalyJoints: {},     // {jointIndex: severity} for color-coding
        // Feature 2: Fall detection
        fallDetected: false,
        fallAlertActive: false,
        // Feature 3: Exercise
        exerciseActive: false,
        exerciseTemplate: null,
        exerciseReps: 0,
        exerciseRepTarget: 10,
        exerciseFormScores: [],
        exercisePhase: 'down',
        exerciseLastAngle: null,
        // Socket.IO for backend analysis
        rehabSocket: null,
        lastKeypointSendTime: 0,
        keypointSendInterval: 200,  // Send at ~5fps
    };

    const PERSON_COLORS = ['#ff6b6b', '#48dbfb', '#feca57', '#ff9ff3', '#54a0ff', '#5f27cd'];

    // ======================================================================
    // Module-level geometry & material caches (FIX: memory leak — Bug #2)
    // All geometries/materials created ONCE and reused across frames
    // ======================================================================
    const GEOM_CACHE = {
        jointSphere: new THREE.SphereGeometry(0.04, 8, 8),
        anomalySphere: new THREE.SphereGeometry(0.06, 12, 12),
        labelSphere: new THREE.SphereGeometry(0.06, 8, 8),
        ringTorus: new THREE.TorusGeometry(0.08, 0.012, 8, 16),
        refJointSphere: new THREE.SphereGeometry(0.04, 8, 8),
    };

    const MAT_POOL = {
        jointMats: {},
        lineMats: {},
        highlight: null,
        anomalyMats: {},
        label: null,
        ring: null,
    };

    function _getOrCreateJointMat(colorHex, opacity) {
        const key = colorHex + '_' + opacity.toFixed(2);
        if (!MAT_POOL.jointMats[key]) {
            MAT_POOL.jointMats[key] = new THREE.MeshPhongMaterial({
                color: new THREE.Color(colorHex),
                opacity: opacity,
                transparent: opacity < 1.0,
                depthWrite: opacity >= 1.0,
            });
        }
        return MAT_POOL.jointMats[key];
    }

    function _getOrCreateLineMat(colorHex, opacity) {
        const key = colorHex + '_' + opacity.toFixed(2);
        if (!MAT_POOL.lineMats[key]) {
            MAT_POOL.lineMats[key] = new THREE.LineBasicMaterial({
                color: new THREE.Color(colorHex),
                opacity: opacity,
                transparent: opacity < 1.0,
            });
        }
        return MAT_POOL.lineMats[key];
    }

    function _getHighlightMat() {
        if (!MAT_POOL.highlight) {
            MAT_POOL.highlight = new THREE.MeshPhongMaterial({
                color: 0x805ad5,
                emissive: new THREE.Color(0x402080),
            });
        }
        return MAT_POOL.highlight;
    }

    function _getAnomalyMat(severity) {
        if (!MAT_POOL.anomalyMats[severity]) {
            const color = severity === 'critical' ? 0xe53e3e
                        : severity === 'warning' ? 0xed8936 : 0xecc94b;
            MAT_POOL.anomalyMats[severity] = new THREE.MeshPhongMaterial({
                color: color,
                emissive: new THREE.Color(color).multiplyScalar(0.5),
            });
        }
        return MAT_POOL.anomalyMats[severity];
    }

    function _getLabelMat() {
        if (!MAT_POOL.label) {
            MAT_POOL.label = new THREE.MeshBasicMaterial({ color: 0x805ad5 });
        }
        return MAT_POOL.label;
    }

    function _getRingMat() {
        if (!MAT_POOL.ring) {
            MAT_POOL.ring = new THREE.MeshBasicMaterial({ color: 0x805ad5 });
        }
        return MAT_POOL.ring;
    }

    // ======================================================================
    // FPS measurement (FIX: Bug #4 — replaces hardcoded 30fps)
    // ======================================================================
    const _fpsTimestamps = [];
    const FPS_WINDOW_MS = 2000;

    function measureFPS() {
        const now = performance.now();
        _fpsTimestamps.push(now);
        while (_fpsTimestamps.length > 0 && now - _fpsTimestamps[0] > FPS_WINDOW_MS) {
            _fpsTimestamps.shift();
        }
        if (_fpsTimestamps.length < 2) return 30;
        const elapsedSec = (_fpsTimestamps[_fpsTimestamps.length - 1] - _fpsTimestamps[0]) / 1000;
        return Math.round((_fpsTimestamps.length - 1) / Math.max(elapsedSec, 0.001));
    }

    // ======================================================================
    // Keypoint confidence threshold (FIX: Bug #9 — filter unreliable keypoints)
    // ======================================================================
    const MIN_KEYPOINT_CONFIDENCE = 0.5;

    function _isKeypointReliable(kp) {
        if (!kp) return false;
        if (kp.visibility != null && kp.visibility < MIN_KEYPOINT_CONFIDENCE) return false;
        return true;
    }

    // ======================================================================
    // 统一坐标转换 (FIX: Bug #3 — deduplicated, single source of truth)
    // ======================================================================
    function convertKeypointsTo3D(keypoints, smoothedKps) {
        const converted = {};
        for (let i = 0; i < keypoints.length; i++) {
            const kp = (smoothedKps && smoothedKps[i]) || keypoints[i];
            if (!kp) continue;
            converted[i] = [
                (0.5 - kp.x) * 3,
                (0.5 - kp.y) * 3,
                -(kp.z || 0) * 2,
            ];
        }
        return converted;
    }


    // ======================================================================
    // Three.js 场景
    // ======================================================================
    let scene, camera, renderer, controls;
    let skeletonGroup, referenceSkeletonGroup;
    let angleArc;
    let animationId;

    const SKELETON_CONNECTIONS = [
        [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],  // 上肢
        [11, 23], [12, 24], [23, 24],  // 躯干
        [23, 25], [25, 27], [24, 26], [26, 28],  // 下肢
        [27, 29], [27, 31], [28, 30], [28, 32],  // 脚部
        [0, 11], [0, 12],  // 头-肩
    ];

    const JOINT_SPHERES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

    function initThreeJS() {
        const canvas = document.getElementById('threeCanvas');
        if (!canvas) return;

        // 场景
        scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0a0a1a);
        scene.fog = new THREE.Fog(0x0a0a1a, 5, 15);

        // 相机
        const w = canvas.clientWidth || window.innerWidth;
        const h = canvas.clientHeight || window.innerHeight;
        camera = new THREE.PerspectiveCamera(60, w / Math.max(h, 1), 0.1, 50);
        camera.position.set(0, 0.5, 3.5);
        camera.lookAt(0, -0.4, 0);

        // 渲染器
        renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
        renderer.setSize(w, h);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.shadowMap.enabled = true;

        // OrbitControls
        // FIX: Bug #10 — WebGL context loss / recovery
        renderer.domElement.addEventListener('webglcontextlost', function (event) {
            event.preventDefault();
            console.warn('[Rehab] WebGL context lost — pausing render');
            if (animationId) {
                cancelAnimationFrame(animationId);
                animationId = null;
            }
        });
        renderer.domElement.addEventListener('webglcontextrestored', function () {
            console.log('[Rehab] WebGL context restored — resuming render');
            function resumeAnimate() {
                animationId = requestAnimationFrame(resumeAnimate);
                controls.update();
                renderer.render(scene, camera);
            }
            resumeAnimate();
        });

        controls = new OrbitControls(camera, renderer.domElement);
        controls.target.set(0, -0.3, 0);
        controls.enableDamping = true;
        controls.dampingFactor = 0.1;
        controls.minDistance = 1.5;
        controls.maxDistance = 8;
        controls.maxPolarAngle = Math.PI * 0.8;
        controls.update();

        // 灯光
        const ambient = new THREE.AmbientLight(0x404060, 0.6);
        scene.add(ambient);
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
        dirLight.position.set(3, 5, 3);
        dirLight.castShadow = true;
        scene.add(dirLight);
        const backLight = new THREE.DirectionalLight(0x805ad5, 0.3);
        backLight.position.set(-2, 1, -2);
        scene.add(backLight);

        // 地面网格
        const gridHelper = new THREE.PolarGridHelper(2, 32, 24, 64, 0x333355, 0x222244);
        scene.add(gridHelper);

        // 骨骼组
        skeletonGroup = new THREE.Group();
        scene.add(skeletonGroup);
        referenceSkeletonGroup = new THREE.Group();
        scene.add(referenceSkeletonGroup);

        // 创建参考骨骼（绿色半透明）
        createReferenceSkeleton();

        // 角度弧线
        angleArc = new THREE.Group();
        scene.add(angleArc);

        // 窗口大小调整
        window.addEventListener('resize', onResize);

        // 立即隐藏加载覆盖层
        document.getElementById('loadingOverlay').style.display = 'none';

        // ★ SIMPLE render loop — directly renders skeleton from latest data, no interpolation complexity
        function animate() {
            animationId = requestAnimationFrame(animate);

            // Single-person: render from dedicated render buffer (MediaPipe)
            if (!state.multiPersonMode && _renderBufferReady) {
                _renderLiveSkeletonDirect();
            }
            // Multi-person: skeleton positions set by onMultiPersonResults, animate only renders the scene
            // (renderAllSkeletons is called from onMultiPersonResults at MoveNet frame rate)

            controls.update();
            renderer.render(scene, camera);
        }
        animate();
    }

    function createReferenceSkeleton() {
        // 创建 T-pose 参考骨骼（半透明绿色）
        const material = new THREE.MeshPhongMaterial({ color: 0x48bb78, opacity: 0.3, transparent: true });
        const lineMaterial = new THREE.LineBasicMaterial({ color: 0x48bb78, opacity: 0.4, transparent: true });
        const sphereGeo = GEOM_CACHE.refJointSphere;

        // 参考 T-pose 关键点
        const refPose = {
            11: [0.3, -0.2, 0], 12: [-0.3, -0.2, 0],  // 肩
            13: [0.45, -0.45, 0], 14: [-0.45, -0.45, 0],  // 肘
            15: [0.6, -0.7, 0], 16: [-0.6, -0.7, 0],  // 腕
            23: [0.15, -0.7, 0], 24: [-0.15, -0.7, 0],  // 髋
            25: [0.15, -1.2, 0], 26: [-0.15, -1.2, 0],  // 膝
            27: [0.15, -1.7, 0], 28: [-0.15, -1.7, 0],  // 踝
        };

        for (const [k, pos] of Object.entries(refPose)) {
            const sphere = new THREE.Mesh(sphereGeo, material);
            sphere.position.set(pos[0], pos[1], pos[2]);
            referenceSkeletonGroup.add(sphere);
        }

        // 连接线
        for (const [i, j] of SKELETON_CONNECTIONS) {
            if (refPose[i] && refPose[j]) {
                const points = [new THREE.Vector3(...refPose[i]), new THREE.Vector3(...refPose[j])];
                const geo = new THREE.BufferGeometry().setFromPoints(points);
                const line = new THREE.Line(geo, lineMaterial);
                referenceSkeletonGroup.add(line);
            }
        }
    }

    function onResize() {
        const canvas = document.getElementById('threeCanvas');
        if (!canvas || !renderer || !camera) return;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight || window.innerHeight;
        camera.aspect = w / Math.max(h, 1);
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
    }

    // ======================================================================
    // 骨骼更新
    // ======================================================================

    const smoothedKeypoints = {};  // EMA 平滑缓存

    // ★ 单模式骨架节点池 — 创建一次, 每帧只更新位置
    const _singleSkelNodes = {
        joints: [],      // {mesh, idx}
        highlights: [],  // {mesh, idx}
        bones: [],       // {line, i, j}  — geometry 复用
        built: false,
    };

    function _ensureSingleSkelNodes() {
        var needRebuild = false;
        if (_singleSkelNodes.built && _singleSkelNodes.joints.length > 0) {
            var firstMesh = _singleSkelNodes.joints[0].mesh;
            if (!firstMesh || !firstMesh.parent) {
                needRebuild = true;
                _singleSkelNodes.built = false;
                _singleSkelNodes.joints.length = 0;
                _singleSkelNodes.highlights.length = 0;
                _singleSkelNodes.bones.length = 0;
            }
        }

        if (_singleSkelNodes.built && !needRebuild) return;
        // Clear any orphans from previous teardown
        while (skeletonGroup.children.length > 0) {
            skeletonGroup.remove(skeletonGroup.children[0]);
        }

        // ★ BIG joints so they are absolutely impossible to miss
        var jointGeo = new THREE.SphereGeometry(0.08, 16, 16);
        var jointMat = new THREE.MeshPhongMaterial({ color: 0xff5500, emissive: new THREE.Color(0x441100) });
        for (var ji2 = 0; ji2 < JOINT_SPHERES.length; ji2++) {
            var idx = JOINT_SPHERES[ji2];
            var mesh = new THREE.Mesh(jointGeo, jointMat);
            mesh.name = 'liveJoint' + idx;
            skeletonGroup.add(mesh);
            _singleSkelNodes.joints.push({ mesh: mesh, idx: idx });
        }
        // Highlight joints (CYAN glow — very visible)
        var hlGeo = new THREE.SphereGeometry(0.10, 16, 16);
        var hlMat = new THREE.MeshPhongMaterial({ color: 0x00ffff, emissive: new THREE.Color(0x004444) });
        for (var h2 = 0; h2 < 3; h2++) {
            var hlm = new THREE.Mesh(hlGeo, hlMat);
            hlm.name = 'liveHighlight' + h2;
            skeletonGroup.add(hlm);
            _singleSkelNodes.highlights.push(hlm);
        }
        // ★ THICK bones, WHITE/YELLOW, very visible
        var lineMat = new THREE.LineBasicMaterial({ color: 0xffffff });
        for (var bi = 0; bi < SKELETON_CONNECTIONS.length; bi++) {
            var i2 = SKELETON_CONNECTIONS[bi][0], j2 = SKELETON_CONNECTIONS[bi][1];
            var geo = new THREE.BufferGeometry();
            geo.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 0,0,0], 3));
            var line = new THREE.Line(geo, lineMat);
            line.name = 'liveBone' + i2 + '_' + j2;
            skeletonGroup.add(line);
            _singleSkelNodes.bones.push({ line: line, i: i2, j: j2 });
        }
        _singleSkelNodes.built = true;
        skeletonGroup.visible = true;
        console.log('[Rehab] 跟踪骨架已创建 — 橘色大关节(0.08) + 白色骨骼线, 共计 ' + (JOINT_SPHERES.length) + ' 关节 + ' + SKELETON_CONNECTIONS.length + ' 骨骼');
    }

    function _teardownSingleSkelNodes() {
        if (!_singleSkelNodes.built) return;
        // ★ BUGFIX: Only remove meshes from scene — DO NOT dispose geometries!
        // The geometries come from GEOM_CACHE which is shared across all modes.
        // Disposing them would corrupt the cache and permanently break 3D rendering.
        for (var jj2 = 0; jj2 < _singleSkelNodes.joints.length; jj2++) {
            var jt2 = _singleSkelNodes.joints[jj2];
            if (jt2.mesh.parent) jt2.mesh.parent.remove(jt2.mesh);
            // Dispose only per-instance materials (not shared geometries)
            if (jt2.mesh.material && jt2.mesh.material !== MAT_POOL.jointMats['#e2e8f0_1.00']) {
                jt2.mesh.material.dispose();
            }
        }
        for (var hh2 = 0; hh2 < _singleSkelNodes.highlights.length; hh2++) {
            var hl2 = _singleSkelNodes.highlights[hh2];
            if (hl2.parent) hl2.parent.remove(hl2);
            if (hl2.material) hl2.material.dispose();
        }
        for (var bb2 = 0; bb2 < _singleSkelNodes.bones.length; bb2++) {
            var bn2 = _singleSkelNodes.bones[bb2];
            if (bn2.line.parent) bn2.line.parent.remove(bn2.line);
            if (bn2.line.material) bn2.line.material.dispose();
        }
        _singleSkelNodes.joints.length = 0;
        _singleSkelNodes.highlights.length = 0;
        _singleSkelNodes.bones.length = 0;
        _singleSkelNodes.built = false;
    }

    // ★ UNIFIED ROM — shared between single-person (MediaPipe) and multi-person (MoveNet)
    // ★ ALL_JOINTS_TO_MEASURE — computes angles for ALL major joints, not just selected
    var ALL_JOINTS_TO_MEASURE = [
        { joint: 'knee', side: 'right' },
        { joint: 'knee', side: 'left' },
        { joint: 'hip', side: 'right' },
        { joint: 'hip', side: 'left' },
        { joint: 'shoulder', side: 'right' },
        { joint: 'shoulder', side: 'left' },
        { joint: 'elbow', side: 'right' },
        { joint: 'elbow', side: 'left' },
    ];

    function _measureRom(keypoints) {
        if (!keypoints || keypoints.length < 33) return;
        // Lazy-init ring buffer: last 300 points per joint (~60s at 5 measurements/s)
        if (!state._localHistory) {
            state._localHistory = {};
            state._localTimestamps = [];
            for (var ji = 0; ji < ALL_JOINTS_TO_MEASURE.length; ji++) {
                var cfg = ALL_JOINTS_TO_MEASURE[ji];
                state._localHistory[cfg.joint + '_' + cfg.side + '_flexion'] = [];
            }
        }
        var nowTs = performance.now();
        var cv = convertKeypointsTo3D(keypoints, null);
        for (var ji = 0; ji < ALL_JOINTS_TO_MEASURE.length; ji++) {
            var cfg = ALL_JOINTS_TO_MEASURE[ji];
            var indices = getJointKeypointIndices(cfg.joint, cfg.side);
            if (!indices || indices.length !== 3) continue;
            var a = cv[indices[0]], b = cv[indices[1]], c = cv[indices[2]];
            if (!a || !b || !c) continue;
            var angle = calcAngle3D(a, b, c, state.selectedPlane);
            var key = cfg.joint + '_' + cfg.side + '_flexion';
            state.latestAngles[key] = angle;
            // ★ Push to ring buffer for live chart
            var buf = state._localHistory[key];
            buf.push(angle);
            if (buf.length > 300) buf.shift();  // keep last 300
        }
        state._localTimestamps.push(nowTs);
        if (state._localTimestamps.length > 300) state._localTimestamps.shift();
        // Update display for the SELECTED joint only
        var selKey = state.selectedJoint + '_' + state.selectedSide + '_flexion';
        var selAngle = state.latestAngles[selKey];
        var el = document.getElementById('romCurrentAngle');
        if (el && typeof selAngle === 'number') el.textContent = selAngle.toFixed(1) + '°';
        // ROM: collect the selected joint's angle
        if (state.romActive && typeof selAngle === 'number') {
            state.romAngles.push(selAngle); updateROMDisplay();
        }
        // Gait: collect full keypoints
        if (state.gaitRecording) {
            state.gaitFrames.push(keypoints);
            var gs = document.getElementById('gaitStatus');
            if (gs) gs.textContent = (I18N.t('rehab.recording') || 'Recording') + ' ' + state.gaitFrames.length + ' 帧';
        }
    }

    // ★ DEDICATED RENDER BUFFER — a flat array of 33 entries, never shared with any other module
    var _renderBuffer = new Array(33);
    var _renderBufferReady = false;

    function updateSkeleton(keypoints, smoothingFactor) {
        if (smoothingFactor === undefined) smoothingFactor = 0.30;
        _measureRom(keypoints);
        if (!keypoints || keypoints.length < 33) return;

        for (let i = 0; i < keypoints.length; i++) {
            var kp = keypoints[i];
            if (!kp) { _renderBuffer[i] = null; continue; }
            if (!smoothedKeypoints[i]) {
                smoothedKeypoints[i] = { x: kp.x, y: kp.y, z: kp.z || 0 };
            } else {
                smoothedKeypoints[i].x = smoothedKeypoints[i].x * smoothingFactor + kp.x * (1 - smoothingFactor);
                smoothedKeypoints[i].y = smoothedKeypoints[i].y * smoothingFactor + kp.y * (1 - smoothingFactor);
                smoothedKeypoints[i].z = smoothedKeypoints[i].z * smoothingFactor + (kp.z || 0) * (1 - smoothingFactor);
            }
            // ★ COPY by value into render buffer — never shares reference with smoothedKeypoints
            if (!_renderBuffer[i]) _renderBuffer[i] = {};
            _renderBuffer[i].x = smoothedKeypoints[i].x;
            _renderBuffer[i].y = smoothedKeypoints[i].y;
            _renderBuffer[i].z = smoothedKeypoints[i].z;
        }
        _renderBufferReady = true;
        state._lastMediaPipeUpdate = performance.now();
        state.latestKeypoints = keypoints;
    }

    // Simple direct render — reads _renderBuffer (dedicated, never shared) and puts model on screen NOW
    // ======================================================================
    // ★ UNIFIED SKELETON RENDER — works in BOTH single & multi-person modes
    // Called from animate() at 60fps with whatever latest keypoints are available
    // ======================================================================
    var _renderCount = 0;
    var _firstRenderDone = false;
    var _diagnosticsEl = null;

    function _ensureDiagEl() {
        if (_diagnosticsEl) return;
        _diagnosticsEl = document.createElement('div');
        _diagnosticsEl.id = 'skelDiagnostics';
        _diagnosticsEl.style.cssText = 'position:absolute;top:60px;left:10px;color:#0f0;font-size:10px;font-family:monospace;z-index:10;pointer-events:none;background:rgba(0,0,0,0.7);padding:4px 8px;border-radius:4px;';
        var main = document.querySelector('.rehab-main');
        if (main) main.appendChild(_diagnosticsEl);
    }

    function _updateDiag(msg) {
        _ensureDiagEl();
        if (_diagnosticsEl) _diagnosticsEl.innerHTML = msg;
    }

    function _renderLiveSkeletonDirect() {
        _renderCount++;
        var mode = state.multiPersonMode ? 'MULTI' : 'SINGLE';

        if (!_renderBufferReady) {
            if (_renderCount % 120 === 0) _updateDiag(mode + ' | render buffer not ready');
            return;
        }

        var kps = _renderBuffer;

        // Convert normalized coords to 3D world
        var SCALE = 6;
        var converted = {};
        var count = 0;
        for (var i = 0; i < 33; i++) {
            var kp = kps[i];
            if (!kp) continue;
            converted[i] = [(0.5 - kp.x) * SCALE, (0.5 - kp.y) * SCALE, -(kp.z || 0) * (SCALE * 0.67)];
            count++;
        }
        if (count < 10) {
            if (_renderCount % 120 === 0) _updateDiag(mode + ' | only ' + count + ' keypoints');
            return;
        }

        // First render: auto-center + hide reference
        if (!_firstRenderDone) {
            _firstRenderDone = true;
            _diag('3D骨骼渲染开始! ' + count + '个关键点');
            referenceSkeletonGroup.visible = false;
            _skelMode = 1;
            state._trackingActive = true;
            var btn = document.getElementById('btnToggleSkeleton');
            if (btn) btn.innerHTML = '<i class="fas fa-bone" style="color:#ff5500;"></i> <span style="color:#ff5500;">LIVE</span>';
            var tsEl = document.getElementById('trackingStatus');
            if (tsEl) tsEl.style.display = 'inline';
            var dsEl = document.getElementById('detectionStatus');
            if (dsEl) dsEl.style.display = 'none';
            // Auto-center camera on hip position
            if (converted[23] && converted[24]) {
                var hx = (converted[23][0] + converted[24][0]) / 2;
                var hy = (converted[23][1] + converted[24][1]) / 2;
                controls.target.set(hx, hy, 0);
                camera.position.set(hx, hy + 1.5, 4);
                controls.update();
            }
            console.log('[Rehab] ★ FIRST RENDER: skeleton live, ' + count + ' pts, mode=' + mode + ', joints=' + JOINT_SPHERES.length);
        }

        if (_skelMode === 2) { skeletonGroup.visible = false; referenceSkeletonGroup.visible = true; return; }

        // Build skeleton nodes (once, reused)
        if (!_singleSkelNodes.built) _ensureSingleSkelNodes();

        skeletonGroup.visible = true;
        referenceSkeletonGroup.visible = false;
        var hlIdx = getJointKeypointIndices(state.selectedJoint, state.selectedSide) || [];

        // Update all mesh positions
        for (var jj = 0; jj < _singleSkelNodes.joints.length; jj++) {
            var jt = _singleSkelNodes.joints[jj];
            if (converted[jt.idx]) {
                jt.mesh.visible = true;
                jt.mesh.position.set(converted[jt.idx][0], converted[jt.idx][1], converted[jt.idx][2]);
            } else { jt.mesh.visible = false; }
        }
        for (var hh = 0; hh < _singleSkelNodes.highlights.length; hh++) {
            var hm = _singleSkelNodes.highlights[hh];
            var hi = hlIdx[hh];
            if (hi !== undefined && converted[hi]) {
                hm.visible = true;
                hm.position.set(converted[hi][0], converted[hi][1], converted[hi][2]);
            } else { hm.visible = false; }
        }
        for (var bb = 0; bb < _singleSkelNodes.bones.length; bb++) {
            var bn = _singleSkelNodes.bones[bb];
            if (converted[bn.i] && converted[bn.j]) {
                bn.line.visible = true;
                var bp = bn.line.geometry.attributes.position;
                bp.setXYZ(0, converted[bn.i][0], converted[bn.i][1], converted[bn.i][2]);
                bp.setXYZ(1, converted[bn.j][0], converted[bn.j][1], converted[bn.j][2]);
                bp.needsUpdate = true;
            } else { bn.line.visible = false; }
        }

        // Diagnostic every 30 frames
        if (_renderCount % 30 === 0) {
            var jVis = 0, bVis = 0;
            for (var jj2 = 0; jj2 < _singleSkelNodes.joints.length; jj2++) { if (_singleSkelNodes.joints[jj2].mesh.visible) jVis++; }
            for (var bb2 = 0; bb2 < _singleSkelNodes.bones.length; bb2++) { if (_singleSkelNodes.bones[bb2].line.visible) bVis++; }
            var midX = converted[11] && converted[12] ? ((converted[11][0]+converted[12][0])/2).toFixed(1) : '?';
            var midY = converted[11] && converted[12] ? ((converted[11][1]+converted[12][1])/2).toFixed(1) : '?';
            _updateDiag(mode + ' | frame:' + _renderCount + ' | joints:' + jVis + '/' + _singleSkelNodes.joints.length + ' bones:' + bVis + '/' + _singleSkelNodes.bones.length + ' | pos:(' + midX + ',' + midY + ') | skelVis:' + skeletonGroup.visible);
        }
    }

    function getJointKeypointIndices(joint, side) {
        const s = side === 'right' ? 'right_' : 'left_';
        const map = {
            'shoulder': { pro: s + 'elbow', cen: s + 'shoulder', dis: s + 'hip' },
            'elbow': { pro: s + 'shoulder', cen: s + 'elbow', dis: s + 'wrist' },
            'hip': { pro: s + 'shoulder', cen: s + 'hip', dis: s + 'knee' },
            'knee': { pro: s + 'hip', cen: s + 'knee', dis: s + 'ankle' },
            'ankle': { pro: s + 'knee', cen: s + 'ankle', dis: s + 'foot_index' },
        };
        const mapping = map[joint];
        if (!mapping) return null;
        const kpMap = { right_shoulder: 12, right_elbow: 14, right_wrist: 16, right_hip: 24, right_knee: 26, right_ankle: 28, right_foot_index: 32,
                        left_shoulder: 11, left_elbow: 13, left_wrist: 15, left_hip: 23, left_knee: 25, left_ankle: 27, left_foot_index: 31 };
        return [kpMap[mapping.pro], kpMap[mapping.cen], kpMap[mapping.dis]];
    }

    // FIX: Bug #5 — more robust angle calculation with auto 2D fallback
    function calcAngle3D(a, b, c, plane) {
        if (!a || !b || !c) return 0;
        // Auto-detect if z values are reliable (single-camera: z ~= 0)
        const hasZ = Math.abs(a[2] || 0) > 0.05 || Math.abs(b[2] || 0) > 0.05 || Math.abs(c[2] || 0) > 0.05;

        if (!hasZ || plane === 'sagittal' || plane === 'coronal') {
            // 2D calculation on x-y plane
            var ba0 = a[0] - b[0], ba1 = a[1] - b[1];
            var bc0 = c[0] - b[0], bc1 = c[1] - b[1];
            var dot = ba0 * bc0 + ba1 * bc1;
            var magA = Math.sqrt(ba0 * ba0 + ba1 * ba1);
            var magC = Math.sqrt(bc0 * bc0 + bc1 * bc1);
            if (magA < 1e-6 || magC < 1e-6) return 0;
            var rawAngle = Math.acos(Math.max(-1, Math.min(1, dot / (magA * magC)))) * 180 / Math.PI;
            return Math.round((180 - rawAngle) * 10) / 10;
        }

        // Full 3D calculation (depth camera / multi-camera)
        var ba0 = a[0] - b[0], ba1 = a[1] - b[1], ba2 = a[2] - b[2];
        var bc0 = c[0] - b[0], bc1 = c[1] - b[1], bc2 = c[2] - b[2];
        var dot = ba0 * bc0 + ba1 * bc1 + ba2 * bc2;
        var magA = Math.sqrt(ba0 * ba0 + ba1 * ba1 + ba2 * ba2);
        var magC = Math.sqrt(bc0 * bc0 + bc1 * bc1 + bc2 * bc2);
        if (magA < 1e-6 || magC < 1e-6) return 0;
        var rawAngle = Math.acos(Math.max(-1, Math.min(1, dot / (magA * magC)))) * 180 / Math.PI;
        return Math.round((180 - rawAngle) * 10) / 10;
    }

    // ======================================================================
    // 测量更新 (纯数据, 不渲染) — 多人模式和单模式共用
    // ======================================================================

    function updateMeasurementsFromKeypoints(rawKeypoints) {
        _measureRom(rawKeypoints);
    }

    // ======================================================================
    // MediaPipe Pose
    // ======================================================================

    let poseInstance = null;
    let _poseModelLoadFailed = false;  // ★ 标记模型文件是否加载失败
    let _poseFirstResultTime = 0;     // ★ 首次 onPoseResults 触发时间

    // ★ 备用 CDN 列表（jsDelivr 在国内经常不可用）
    const _POSE_CDN_URLS = [
        'https://cdn.jsdelivr.net/npm/@mediapipe/pose@0.5/',
        'https://unpkg.com/@mediapipe/pose@0.5/',
        'https://cdn.bootcdn.net/ajax/libs/mediapipe/0.5/pose/',  // bootcdn 国内镜像
    ];
    let _poseCdnIndex = 0;

    async function initMediaPipe() {
        try {
            document.getElementById('loadingText').textContent = I18N.t('rehab.processingPose');
            document.getElementById('loadingOverlay').style.display = 'flex';

            // ★ 使用当前 CDN 索引的 URL
            var cdnUrl = _POSE_CDN_URLS[_poseCdnIndex];
            console.log('[Rehab] 使用 CDN: ' + cdnUrl);

            poseInstance = new Pose({
                locateFile: (file) => cdnUrl + file,
            });

            poseInstance.setOptions({
                modelComplexity: 1,      // ★ 降为 1，减少模型大小和加载时间
                smoothLandmarks: true,
                enableSegmentation: false,
                minDetectionConfidence: 0.5,
                minTrackingConfidence: 0.5,
            });

            poseInstance.onResults(onPoseResults);

            // ★ 不调用 initialize() — MediaPipe v0.5 中该方法可能永久挂起
            // 模型文件在首次 send() 时按需加载

            state.mediaPipeReady = true;
            document.getElementById('loadingOverlay').style.display = 'none';
            _diag('MediaPipe就绪 CDN=' + cdnUrl.split('/')[2]);
            console.log('[Rehab] MediaPipe Pose 就绪 (CDN: ' + cdnUrl + ')');
        } catch (e) {
            _diag('MediaPipe初始化失败: ' + (e.message || e));
            console.error('[Rehab] MediaPipe 初始化失败:', e);
            state.mediaPipeReady = false;
            document.getElementById('loadingText').textContent = I18N.t('common.error');
        }
    }

    // FIX: Bug #11 — error boundary around pose results callback
    var _poseResultLogCounter = 0;
    var _lastPoseResultTime = 0;
    var _lastPersonSeen = 0;

    function _showModelLoadError() {
        // ★ 所有 CDN 都尝试过了，模型文件无法加载
        _diag('模型加载失败! 所有CDN不可用');
        _poseModelLoadFailed = true;
        var dsErr = document.getElementById('detectionStatus');
        if (dsErr) {
            dsErr.innerHTML = '<i class="fas fa-exclamation-triangle" style="font-size:24px;display:block;margin-bottom:6px;color:#e53e3e;"></i><span style="color:#e53e3e;font-weight:bold;">AI 模型加载失败</span><br><span style="color:#a0aec0;font-size:12px;">jsDelivr CDN 可能被屏蔽<br>请尝试使用 VPN 或联系管理员</span>';
            dsErr.style.display = 'block';
        }
        console.error('[Rehab] ❌ 所有 CDN 不可用，MediaPipe 模型文件加载失败。建议: 1) 使用 VPN 2) 切换网络 3) 联系管理员部署本地模型文件');
    }

    function onPoseResults(results) {
        try {
            // ★ 首次收到结果 → 清除模型加载超时
            if (_poseFirstResultTime === 0) {
                _poseFirstResultTime = performance.now();
                clearTimeout(state._modelLoadTimeout);
                _diag('首次Pose结果! 延迟=' + (_poseFirstResultTime - state._webcamStartTime).toFixed(0) + 'ms');
                console.log('[Rehab] ★★★ 首次 onPoseResults 触发！模型加载成功，延迟: ' + (_poseFirstResultTime - state._webcamStartTime).toFixed(0) + 'ms');
            }
            _poseResultLogCounter++;
            var now2 = performance.now();
            var hasPerson = results.poseLandmarks && results.poseLandmarks.length > 0;
            if (hasPerson) _lastPersonSeen = now2;
            // Log every ~2s
            if (now2 - _lastPoseResultTime > 2000) {
                console.log('[Rehab] onPoseResults: 2秒内收到 ' + _poseResultLogCounter + ' 帧, 人体检测=' + hasPerson);
                _poseResultLogCounter = 0;
                _lastPoseResultTime = now2;
            }
            // Show detection status on canvas
            var dsEl = document.getElementById('detectionStatus');
            if (dsEl && !state._trackingActive) {
                if (state.webcamActive && !hasPerson && now2 - _lastPersonSeen > 3000) {
                    dsEl.innerHTML = '<i class="fas fa-search" style="font-size:24px;display:block;margin-bottom:6px;color:#ed8936;"></i><span style="color:#a0aec0;">摄像头工作中…<br>请站在画面中央<br>确保全身可见</span>';
                    dsEl.style.display = 'block';
                } else if (state.webcamActive && hasPerson) {
                    dsEl.innerHTML = '<i class="fas fa-check-circle" style="font-size:24px;display:block;margin-bottom:6px;color:#48bb78;"></i><span style="color:#a0aec0;">人体已检测到</span>';
                    dsEl.style.display = 'block';
                }
            }
            if (results.poseLandmarks && results.poseLandmarks.length > 0) {
                const keypoints = results.poseLandmarks;
                updateSkeleton(keypoints);
                if (!state.multiPersonMode) {
                    state.latestKeypoints = keypoints;
                    if (_shouldSendToBackend()) {
                        const now = Date.now();
                        if (now - state.lastKeypointSendTime > state.keypointSendInterval) {
                            sendKeypointFrame(keypoints);
                            state.lastKeypointSendTime = now;
                        }
                    }
                }
            }
        } catch (e) {
            console.error('[Rehab] onPoseResults error:', e);
        }
    }

    // ======================================================================
    // Feature 4: MoveNet MultiPose — Multi-Person Tracking
    // ======================================================================

    // MoveNet keypoint indices (17) → MediaPipe-style index mapping
    const MOVENET_TO_MEDIAPIPE = {
        0: 0,   // nose -> nose
        1: 2,   // left_eye -> left_eye (approximate)
        2: 5,   // right_eye -> right_eye (approximate)
        3: 7,   // left_ear -> left_ear
        4: 8,   // right_ear -> right_ear
        5: 11,  // left_shoulder -> left_shoulder
        6: 12,  // right_shoulder -> right_shoulder
        7: 13,  // left_elbow -> left_elbow
        8: 14,  // right_elbow -> right_elbow
        9: 15,  // left_wrist -> left_wrist
        10: 16, // right_wrist -> right_wrist
        11: 23, // left_hip -> left_hip
        12: 24, // right_hip -> right_hip
        13: 25, // left_knee -> left_knee
        14: 26, // right_knee -> right_knee
        15: 27, // left_ankle -> left_ankle
        16: 28, // right_ankle -> right_ankle
    };

    let moveNetDetector = null;
    let moveNetAnimationId = null;

    function convertMoveNetToMediaPipe(moveNetKeypoints) {
        // Convert MoveNet 17-keypoint to MediaPipe 33-keypoint format
        // Unmapped indices get null
        const mediaPipeKps = new Array(33).fill(null);
        for (const [mkIdx, mpIdx] of Object.entries(MOVENET_TO_MEDIAPIPE)) {
            const mkp = moveNetKeypoints[parseInt(mkIdx)];
            if (mkp) {
                mediaPipeKps[mpIdx] = {
                    x: mkp.x,           // MoveNet returns normalized [0,1] like MediaPipe
                    y: mkp.y,
                    z: mkp.z || 0,
                    visibility: mkp.score || 1.0,
                };
            }
        }
        // Approximate foot keypoints from ankles
        if (mediaPipeKps[27]) { // left_ankle
            mediaPipeKps[29] = { x: mediaPipeKps[27].x, y: mediaPipeKps[27].y + 0.02, z: mediaPipeKps[27].z, visibility: 0.8 };
            mediaPipeKps[31] = { x: mediaPipeKps[27].x + 0.02, y: mediaPipeKps[27].y + 0.02, z: mediaPipeKps[27].z, visibility: 0.8 };
        }
        if (mediaPipeKps[28]) { // right_ankle
            mediaPipeKps[30] = { x: mediaPipeKps[28].x, y: mediaPipeKps[28].y + 0.02, z: mediaPipeKps[28].z, visibility: 0.8 };
            mediaPipeKps[32] = { x: mediaPipeKps[28].x - 0.02, y: mediaPipeKps[28].y + 0.02, z: mediaPipeKps[28].z, visibility: 0.8 };
        }
        return mediaPipeKps;
    }

    async function initMoveNet() {
        try {
            document.getElementById('loadingOverlay').style.display = 'flex';
            document.getElementById('loadingText').textContent = 'Loading MoveNet MultiPose...';
            moveNetDetector = await poseDetection.createDetector(
                poseDetection.SupportedModels.MoveNet,
                { modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING }
            );
            state.moveNetReady = true;
            document.getElementById('loadingOverlay').style.display = 'none';
            console.log('[Rehab] MoveNet MultiPose 就绪');
        } catch (e) {
            console.warn('[Rehab] MoveNet 不可用 (非关键):', e.message || e);
            state.moveNetReady = false;
            document.getElementById('loadingOverlay').style.display = 'none';
        }
    }

    async function startMoveNetCamera() {
        const video = document.getElementById('webcamVideo');
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' }
            });
            video.srcObject = stream;
            await video.play();
            // ★ 重置多人追踪状态, 清除上次会话残留
            state.persons = {};
            state.selectedPersonId = null;
            state.latestKeypoints = null;
            clearAllSkeletons();
            state.webcamActive = true;
            state.multiPersonMode = true;
            video.classList.add('active');
            document.getElementById('webcamStatus').className = 'status-dot status-on';
            document.getElementById('btnWebcam').innerHTML = '<i class="fas fa-camera"></i> ' + I18N.t('rehab.stopCamera');
            document.getElementById('btnWebcam').classList.add('recording');
            document.getElementById('personSelectSection').style.display = 'block';

            // ★ 更新 detectionStatus — 摄像头已开启，等待检测
            var dsEl4 = document.getElementById('detectionStatus');
            if (dsEl4) {
                dsEl4.innerHTML = '<i class="fas fa-spinner fa-spin" style="font-size:24px;display:block;margin-bottom:6px;color:#00d4ff;"></i><span style="color:#a0aec0;">摄像头已开启<br>正在初始化人体检测…</span>';
                dsEl4.style.display = 'block';
            }

            runMoveNetLoop();
            console.log('[Rehab] MoveNet 摄像头已启动 (多人模式)');
            state._localHistory = null;  // reset ring buffer for new session
        } catch (e) {
            console.error('[Rehab] MoveNet 摄像头启动失败:', e);
            // Fallback to MediaPipe single-person
            startWebcam();
        }
    }

    async function runMoveNetLoop() {
        var video = document.getElementById('webcamVideo');
        if (!video || !state.webcamActive || !state.multiPersonMode) return;

        try {
            if (moveNetDetector && typeof moveNetDetector.estimatePoses === 'function') {
                var poses = await moveNetDetector.estimatePoses(video);
                if (poses && Array.isArray(poses)) {
                    onMultiPersonResults(poses);
                }
            }
        } catch (e) {
            console.warn('[Rehab] MoveNet frame error (non-fatal):', e.message || e);
            // Don't crash — continue to next frame
        }
        if (state.webcamActive && state.multiPersonMode) {
            moveNetAnimationId = requestAnimationFrame(runMoveNetLoop);
        }
    }

    // 多人跟踪: 严格控制增殖
    const PERSON_LOCK_GRACE_PERIOD = 300;   // 短宽限期: 300ms ≈ 4-5帧 @15fps
    const MAX_PERSONS = 6;                  // 硬上限
    const MIN_MATCH_THRESHOLD = 0.15;       // 匹配阈值收紧
    const DEDUP_DISTANCE = 0.04;            // 去重距离
    const MIN_DETECTION_SCORE = 0.30;       // 最低姿势置信度

    function _poseScore(pose) {
        // Average keypoint score — filters out hallucinated detections
        var kp = pose.keypoints;
        if (!kp || kp.length < 5) return 0;
        var sum = 0, count = 0;
        for (var i = 0; i < kp.length; i++) {
            if (kp[i] && typeof kp[i].score === 'number') {
                sum += kp[i].score;
                count++;
            }
        }
        return count > 0 ? sum / count : 0;
    }

    function _computePersonFeature(pose) {
        var kp = pose.keypoints;
        if (!kp || kp.length < 17) return null;
        var ls = kp[5], rs = kp[6], lh = kp[11], rh = kp[12];
        if (!ls || !rs) return null;
        var smx = (ls.x + rs.x) / 2, smy = (ls.y + rs.y) / 2;
        var sw = Math.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2);
        var hmx = (lh && rh) ? (lh.x + rh.x) / 2 : smx;
        var hmy = (lh && rh) ? (lh.y + rh.y) / 2 : smy;
        var torsoH = Math.sqrt((smx - hmx) ** 2 + (smy - hmy) ** 2);
        return { smx: smx, smy: smy, sw: sw, hmx: hmx, hmy: hmy, torsoH: torsoH };
    }

    function _featureDistance(f1, f2) {
        if (!f1 || !f2) return 999;
        var dx = f1.smx - f2.smx, dy = f1.smy - f2.smy;
        var posDist = Math.sqrt(dx * dx + dy * dy);
        var sizeDiff = Math.abs(f1.sw - f2.sw) + Math.abs(f1.torsoH - f2.torsoH);
        var hdx = f1.hmx - f2.hmx, hdy = f1.hmy - f2.hmy;
        var hipDist = Math.sqrt(hdx * hdx + hdy * hdy);
        return posDist * 0.50 + sizeDiff * 1.5 + hipDist * 0.20;
    }

    function onMultiPersonResults(poses) {
        measureFPS();
        var now = Date.now();

        // ----- 0. Filter & deduplicate detections -----
        var cleanPoses = [];
        if (poses && poses.length > 0) {
            // Score each pose
            var scored = [];
            for (var i = 0; i < poses.length; i++) {
                var sc = _poseScore(poses[i]);
                if (sc >= MIN_DETECTION_SCORE) scored.push({ pose: poses[i], score: sc });
            }
            // Sort by confidence (best first)
            scored.sort(function (a, b) { return b.score - a.score; });
            // Deduplicate: if two detections are very close, keep the higher-scored one
            for (var si = 0; si < scored.length; si++) {
                var ft = _computePersonFeature(scored[si].pose);
                if (!ft) continue;
                var isDup = false;
                for (var sj = 0; sj < cleanPoses.length; sj++) {
                    var ft2 = _computePersonFeature(cleanPoses[sj]);
                    if (ft2 && _featureDistance(ft, ft2) < DEDUP_DISTANCE) {
                        isDup = true; break;
                    }
                }
                if (!isDup) cleanPoses.push(scored[si].pose);
            }
        }

        // ----- 1. Empty frame: expire all -----
        if (cleanPoses.length === 0) {
            state.persons = {};
            state.latestKeypoints = null;
            updatePersonSelector();
            clearAllSkeletons();
            // ★ 更新 detectionStatus — 未检测到人体
            var dsEmpty = document.getElementById('detectionStatus');
            if (dsEmpty && !state._trackingActive && state.webcamActive && now - _lastPersonSeen > 3000) {
                dsEmpty.innerHTML = '<i class="fas fa-search" style="font-size:24px;display:block;margin-bottom:6px;color:#ed8936;"></i><span style="color:#a0aec0;">摄像头工作中…<br>请站在画面中央<br>确保全身可见</span>';
                dsEmpty.style.display = 'block';
            }
            return;
        }

        var detFeatures = [];
        for (var di = 0; di < cleanPoses.length; di++) {
            var ft = _computePersonFeature(cleanPoses[di]);
            if (ft) { ft.index = di; ft.pose = cleanPoses[di]; detFeatures.push(ft); }
        }
        if (detFeatures.length === 0) return;

        // ----- 2. Build cost matrix -----
        var histIds = Object.keys(state.persons);
        var costMatrix = [];
        for (var di = 0; di < detFeatures.length; di++) {
            costMatrix[di] = [];
            for (var hi = 0; hi < histIds.length; hi++) {
                var hFt = state.persons[histIds[hi]]._lastFeature;
                costMatrix[di][hi] = hFt ? _featureDistance(detFeatures[di], hFt) : 999;
            }
        }

        // ----- 3. Greedy optimal assignment -----
        var assignments = [];
        for (var di = 0; di < detFeatures.length; di++) {
            for (var hi = 0; hi < histIds.length; hi++) {
                if (costMatrix[di][hi] < 999) assignments.push({ di: di, hi: hi, cost: costMatrix[di][hi] });
            }
        }
        assignments.sort(function (a, b) { return a.cost - b.cost; });

        var assignedDet = new Set(), assignedHist = new Set();
        var matches = {};

        for (var ai = 0; ai < assignments.length; ai++) {
            var a = assignments[ai];
            if (assignedDet.has(a.di) || assignedHist.has(a.hi)) continue;
            if (a.cost > MIN_MATCH_THRESHOLD) break;
            matches[a.di] = histIds[a.hi];
            assignedDet.add(a.di);
            assignedHist.add(a.hi);
        }

        // ----- 3b. Locked person rescue -----
        if (state.selectedPersonId) {
            var lIdx = histIds.indexOf(state.selectedPersonId);
            if (lIdx >= 0 && !assignedHist.has(lIdx)) {
                for (var di = 0; di < detFeatures.length; di++) {
                    if (!assignedDet.has(di) && costMatrix[di][lIdx] < 0.25) {
                        matches[di] = state.selectedPersonId;
                        assignedDet.add(di); assignedHist.add(lIdx);
                        break;
                    }
                }
            }
        }

        // ----- 4. Create or update persons -----
        var newPersons = {};
        for (var di = 0; di < detFeatures.length; di++) {
            var personId;
            if (matches[di]) {
                personId = matches[di];
            } else {
                // ★ KEY FIX: Only create a new person if we're under the limit
                // AND we don't already have stable persons
                if (Object.keys(newPersons).length + Object.keys(state.persons).length >= MAX_PERSONS) {
                    continue;  // skip this detection — don't create more
                }
                personId = 'p' + (state.personIdCounter++);
            }
            var existing = state.persons[personId];
            newPersons[personId] = {
                keypoints: convertMoveNetToMediaPipe(cleanPoses[di].keypoints || detFeatures[di].pose.keypoints),
                color: PERSON_COLORS[parseInt(personId.substring(1)) % PERSON_COLORS.length],
                lastSeen: now,
                smoothedKeypoints: existing ? existing.smoothedKeypoints : {},
                _lastFeature: detFeatures[di],
                _matchCount: (existing ? (existing._matchCount || 0) : 0) + 1,
            };
        }

        // ----- 5. ★ DO NOT preserve unmatched persons — this was the main leak -----
        // Old behavior: kept unmatched persons for 1500ms → ID explosion
        // New behavior: only keep persons that were successfully matched in THIS frame
        // Exception: keep the locked person for 2 extra frames even if unmatched

        state.persons = newPersons;

        // Clean up person counter
        var pids = Object.keys(state.persons);
        if (pids.length > MAX_PERSONS) {
            pids.sort(function (a, b) {
                return (state.persons[a]._matchCount || 0) - (state.persons[b]._matchCount || 0);
            });
            for (var ri = 0; ri < pids.length - MAX_PERSONS; ri++) {
                delete state.persons[pids[ri]];
                if (state.selectedPersonId === pids[ri]) state.selectedPersonId = null;
            }
        }

        updatePersonSelector();

        // ★ 修复: 锁定逻辑 — 优先保留之前的选择, 不在无选择时才自动分配
        if (state.selectedPersonId && state.persons[state.selectedPersonId]) {
            // 选中人员仍在, 保持锁定
        } else if (state.selectedPersonId && !state.persons[state.selectedPersonId]) {
            // 选中人员已丢失超过宽限期 — 自动回退到第一个可用人员
            console.log('[Rehab] 🔓 锁定人员丢失, 自动切换');
            state.selectedPersonId = null;
            const firstId = Object.keys(state.persons)[0];
            if (firstId) {
                state.selectedPersonId = firstId;
            }
        } else if (!state.selectedPersonId) {
            // 没有选择 — 自动选第一个
            const firstId = Object.keys(state.persons)[0];
            if (firstId) {
                state.selectedPersonId = firstId;
            }
        }

        // 始终从选中人员获取最新关键点
        if (state.selectedPersonId && state.persons[state.selectedPersonId]) {
            state.latestKeypoints = state.persons[state.selectedPersonId].keypoints;
            _lastPersonSeen = now;
        } else {
            state.latestKeypoints = null;
        }

        // ★ 更新 detectionStatus — 有人体检测到时显示
        var dsMulti = document.getElementById('detectionStatus');
        if (dsMulti && state.webcamActive && state.latestKeypoints) {
            dsMulti.innerHTML = '<i class="fas fa-check-circle" style="font-size:24px;display:block;margin-bottom:6px;color:#48bb78;"></i><span style="color:#a0aec0;">人体已检测到</span>';
            dsMulti.style.display = 'block';
        }

        // ★ BUGFIX: Do NOT call clearAllSkeletons() per-frame!
        // renderAllSkeletons() already handles stale person cleanup at lines 1169-1183.
        // Per-frame clearAllSkeletons() was destroying the _personSkelPool every frame,
        // forcing full recreation of all geometries/materials, causing flickering,
        // and resetting _singleSkelNodes.built which permanently broke single-person 3D tracking.

        // ★ FIX: Bug #11 — error boundary around render
        // 统一渲染：renderAllSkeletons 负责所有骨架绘制
        try {
            renderAllSkeletons();
        } catch (e) {
            console.error('[Rehab] renderAllSkeletons error — attempting recovery:', e);
            clearAllSkeletons();
        }

        // 更新测量数据（角度/ROM/步态）— 仅对选中人员，不重复渲染
        if (state.latestKeypoints) {
            updateMeasurementsFromKeypoints(state.latestKeypoints);

            // ★ 仅在有分析需求时才发送后端
            if (_shouldSendToBackend() && now - state.lastKeypointSendTime > state.keypointSendInterval) {
                sendKeypointFrame(state.latestKeypoints);
                state.lastKeypointSendTime = now;
            }
        }
    }

    function clearAllSkeletons() {
        // ★ BUGFIX: DO NOT clear skeletonGroup.children — those are the
        // single-person skeleton nodes managed by _singleSkelNodes pool.
        // Clearing them without resetting _singleSkelNodes.built permanently
        // breaks 3D tracking in single-person mode.

        // ★ 清理多人骨架对象池（仅在模式切换时调用，非每帧）
        for (const pid of Object.keys(_personSkelPool)) {
            const skel = _personSkelPool[pid];
            if (skel.group) {
                skel.group.traverse(function (obj) {
                    if (obj.material) {
                        if (Array.isArray(obj.material)) { obj.material.forEach(function (m) { m.dispose(); }); }
                        else { obj.material.dispose(); }
                    }
                    // ★ BUGFIX: only dispose GEOMETRY that we OWN (not from GEOM_CACHE)
                    // We skip geometry.dispose() here because all geometries come from GEOM_CACHE
                });
                if (skel.group.parent) skel.group.parent.remove(skel.group);
            }
        }
        for (const key of Object.keys(_personSkelPool)) {
            delete _personSkelPool[key];
        }
        // 清除所有人员专属骨架组 (legacy, for safety)
        for (let i = 0; i < 32; i++) {
            const oldGroup = scene.getObjectByName('skeletonPerson' + i);
            if (oldGroup) {
                oldGroup.traverse(function (obj) {
                    if (obj.material) {
                        if (Array.isArray(obj.material)) {
                            obj.material.forEach(function (m) { m.dispose(); });
                        } else {
                            obj.material.dispose();
                        }
                    }
                });
                scene.remove(oldGroup);
            }
        }

        // ★ BUGFIX: Reset single-person skeleton built flag so nodes are
        // re-created when returning to single-person mode
        _singleSkelNodes.built = false;
    }

    // Geometry & material caches moved to module level (GEOM_CACHE, MAT_POOL)

        // ======================================================================
    // Multi-Person Skeleton Object Pool (FIX: Bug #1 + #2 + #6 + #7 + #8)
    // No per-frame geometry/material creation; reuse via GEOM_CACHE and MAT_POOL
    // Single for-loop (removed duplicate block from original)
    // ======================================================================
    const _personSkelPool = {};  // pid -> {group, joints, bones, highlights, anomalySpheres, labelMesh, ringMesh, jointMatKey, lineMatKey}

    function _createOrResetPersonSkel(pid, colorHex, opacity, converted) {
        let skel = _personSkelPool[pid];
        if (skel) {
            var newJointKey = colorHex + '_' + opacity.toFixed(2);
            var newLineKey = colorHex + '_' + opacity.toFixed(2);
            if (skel.jointMatKey !== newJointKey || skel.lineMatKey !== newLineKey) {
                // ★ BUGFIX: Only dispose materials, NOT geometries (they come from GEOM_CACHE)
                skel.group.traverse(function (obj) {
                    if (obj.material) {
                        if (Array.isArray(obj.material)) { obj.material.forEach(function (m) { m.dispose(); }); }
                        else { obj.material.dispose(); }
                    }
                    // ★ DON'T dispose geometry — shared from GEOM_CACHE
                });
                if (skel.group.parent) skel.group.parent.remove(skel.group);
                delete _personSkelPool[pid];
                skel = null;
            }
        }
        if (!skel) {
            const group = new THREE.Group();
            group.name = 'skeletonPerson' + pid.substring(1);
            const jointMat = _getOrCreateJointMat(colorHex, opacity);
            const lineMat = _getOrCreateLineMat(colorHex, opacity);
            const jointMatKey = colorHex + '_' + opacity.toFixed(2);
            const lineMatKey = colorHex + '_' + opacity.toFixed(2);

            const joints = [];
            for (const idx of JOINT_SPHERES) {
                const mesh = new THREE.Mesh(GEOM_CACHE.jointSphere, jointMat);
                mesh.visible = false;
                group.add(mesh);
                joints.push({ mesh: mesh, idx: idx });
            }

            const bones = [];
            for (const [i, j] of SKELETON_CONNECTIONS) {
                const geo = new THREE.BufferGeometry();
                geo.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 0,0,0], 3));
                const line = new THREE.Line(geo, lineMat);
                line.visible = false;
                group.add(line);
                bones.push({ line: line, i: i, j: j });
            }

            const highlights = [];
            const hlMat = _getHighlightMat();
            const hlIndices = getJointKeypointIndices(state.selectedJoint, state.selectedSide) || [];
            for (const idx of hlIndices) {
                const mesh = new THREE.Mesh(GEOM_CACHE.hlSphere, hlMat);
                mesh.visible = false;
                group.add(mesh);
                highlights.push({ mesh: mesh, idx: idx });
            }

            const anomalySpheres = {};

            const labelMesh = new THREE.Mesh(GEOM_CACHE.labelSphere, _getLabelMat());
            labelMesh.visible = false;
            group.add(labelMesh);

            const ringMesh = new THREE.Mesh(GEOM_CACHE.ringTorus, _getRingMat());
            ringMesh.visible = false;
            ringMesh.rotation.x = Math.PI / 2;
            group.add(ringMesh);

            skel = {
                group: group, joints: joints, bones: bones, highlights: highlights,
                anomalySpheres: anomalySpheres, labelMesh: labelMesh, ringMesh: ringMesh,
                jointMatKey: jointMatKey, lineMatKey: lineMatKey,
            };
            _personSkelPool[pid] = skel;
            scene.add(group);
        }

        // Refresh highlight indices (may have changed via UI)
        const hlIndices = getJointKeypointIndices(state.selectedJoint, state.selectedSide) || [];
        for (let h = 0; h < skel.highlights.length; h++) {
            skel.highlights[h].idx = hlIndices[h] !== undefined ? hlIndices[h] : -1;
        }
        return skel;
    }

    function _updatePersonSkel(skel, converted, isSelected) {
        for (const {mesh, idx} of skel.joints) {
            if (converted[idx]) {
                mesh.visible = true;
                mesh.position.set(converted[idx][0], converted[idx][1], converted[idx][2]);
            } else {
                mesh.visible = false;
            }
        }
        for (const {mesh, idx} of skel.highlights) {
            if (idx >= 0 && converted[idx]) {
                mesh.visible = true;
                mesh.position.set(converted[idx][0], converted[idx][1], converted[idx][2]);
            } else {
                mesh.visible = false;
            }
        }
        for (const {line, i, j} of skel.bones) {
            if (converted[i] && converted[j]) {
                line.visible = true;
                const pos = line.geometry.attributes.position;
                pos.setXYZ(0, converted[i][0], converted[i][1], converted[i][2]);
                pos.setXYZ(1, converted[j][0], converted[j][1], converted[j][2]);
                pos.needsUpdate = true;
            } else {
                line.visible = false;
            }
        }
        const currentAnomalies = new Set(Object.keys(state.anomalyJoints).map(Number));
        for (const [jointIdxStr, severity] of Object.entries(state.anomalyJoints)) {
            const jointIdx = parseInt(jointIdxStr);
            if (converted[jointIdx] && isSelected) {
                let mesh = skel.anomalySpheres[jointIdx];
                if (!mesh) {
                    mesh = new THREE.Mesh(GEOM_CACHE.anomalySphere, _getAnomalyMat(severity));
                    skel.group.add(mesh);
                    skel.anomalySpheres[jointIdx] = mesh;
                }
                mesh.visible = true;
                mesh.position.set(converted[jointIdx][0], converted[jointIdx][1], converted[jointIdx][2]);
                currentAnomalies.delete(jointIdx);
            }
        }
        for (const jointIdx of currentAnomalies) {
            const mesh = skel.anomalySpheres[jointIdx];
            if (mesh) mesh.visible = false;
        }
        if (converted[0]) {
            skel.labelMesh.visible = true;
            skel.labelMesh.position.set(converted[0][0], converted[0][1] + 0.15, converted[0][2]);
            _getLabelMat().color.set(isSelected ? 0x805ad5 : new THREE.Color(skel.jointMatKey.split('_')[0]));
            skel.ringMesh.visible = isSelected;
            if (isSelected) {
                skel.ringMesh.position.copy(skel.labelMesh.position);
            }
        } else {
            skel.labelMesh.visible = false;
            skel.ringMesh.visible = false;
        }
    }

    function renderAllSkeletons() {
        // ★ FIX: Bug #1 — single for-loop (duplicate removed), object pool (Bug #2 + #8)
        const currentPids = new Set(Object.keys(state.persons));

        // Remove skeletons for persons no longer present
        for (const pid of Object.keys(_personSkelPool)) {
            if (!currentPids.has(pid)) {
                const skel = _personSkelPool[pid];
                skel.group.traverse(function (obj) {
                    if (obj.material) {
                        if (Array.isArray(obj.material)) { obj.material.forEach(function (m) { m.dispose(); }); }
                        else { obj.material.dispose(); }
                    }
                    if (obj.geometry) obj.geometry.dispose();
                });
                scene.remove(skel.group);
                delete _personSkelPool[pid];
            }
        }

        // Single pass through all persons
        for (const [pid, pdata] of Object.entries(state.persons)) {
            const isSelected = pid === state.selectedPersonId;
            const colorHex = pdata.color;
            const opacity = isSelected ? 1.0 : 0.6;

            const smoothedKps = pdata.smoothedKeypoints;
            const smoothFrames = smoothedKps._frameCount || 0;
            smoothedKps._frameCount = smoothFrames + 1;
            const sf = isSelected
                ? Math.min(0.7, 0.2 + smoothFrames * 0.02)
                : Math.min(0.5, 0.15 + smoothFrames * 0.02);

            for (let i = 0; i < pdata.keypoints.length; i++) {
                const kp = pdata.keypoints[i];
                // ★ FIX: Bug #9 — confidence filtering
                if (!_isKeypointReliable(kp)) continue;
                if (!smoothedKps[i]) {
                    smoothedKps[i] = { x: kp.x, y: kp.y, z: kp.z || 0 };
                } else {
                    smoothedKps[i].x = smoothedKps[i].x * sf + kp.x * (1 - sf);
                    smoothedKps[i].y = smoothedKps[i].y * sf + kp.y * (1 - sf);
                    smoothedKps[i].z = smoothedKps[i].z * sf + (kp.z || 0) * (1 - sf);
                }
            }

            // ★ FIX: Bug #3 — unified coordinate conversion
            const converted = convertKeypointsTo3D(pdata.keypoints, smoothedKps);

            // Object pool: create or reuse skeleton, then update positions
            const skel = _createOrResetPersonSkel(pid, colorHex, opacity, converted);
            _updatePersonSkel(skel, converted, isSelected);
        }

        // ★ 首次成功渲染：隐藏 detectionStatus，标记跟踪已激活
        if (!state._trackingActive && Object.keys(state.persons).length > 0) {
            state._trackingActive = true;
            var dsHide = document.getElementById('detectionStatus');
            if (dsHide) dsHide.style.display = 'none';
            var tsEl3 = document.getElementById('trackingStatus');
            if (tsEl3) tsEl3.style.display = 'inline';
            console.log('[Rehab] ★ Multi-person tracking ACTIVE — detectionStatus hidden');
        }
    }
function updatePersonSelector() {
        const container = document.getElementById('personSelector');
        const countSpan = document.getElementById('personCount');
        const section = document.getElementById('personSelectSection');
        if (!container || !countSpan || !section) return;

        const personEntries = Object.entries(state.persons);
        countSpan.textContent = personEntries.length;

        if (personEntries.length <= 1 && !state.multiPersonMode) {
            section.style.display = 'none';
            return;
        }
        section.style.display = 'block';

        container.innerHTML = personEntries.map(([pid, pdata]) => {
            const isSelected = pid === state.selectedPersonId;
            const selClass = isSelected ? ' selected' : '';
            const lockIcon = isSelected ? '<i class="fas fa-lock" style="margin-left:auto;color:#805ad5;font-size:11px;" title="已锁定"></i>' : '';
            return `<button class="person-btn${selClass}" onclick="selectPerson('${pid}')">
                <span class="person-color-dot" style="background:${pdata.color};"></span>
                <span>人员 ${pid.substring(1)}</span>
                ${lockIcon}
            </button>`;
        }).join('');
    }

    window.selectPerson = function (personId) {
        if (!state.persons[personId]) return;
        const wasDifferent = state.selectedPersonId !== personId;
        state.selectedPersonId = personId;
        state.latestKeypoints = state.persons[personId].keypoints;
        // ★ 重置该人员平滑状态以实现快速重新锁定
        if (wasDifferent) {
            state.persons[personId].smoothedKeypoints = {};
            state.persons[personId].smoothedKeypoints._frameCount = 0;
        }
        updatePersonSelector();
        console.log('[Rehab] 🔒 锁定人员:', personId);
    };

    window.deselectPerson = function () {
        state.selectedPersonId = null;
        updatePersonSelector();
        console.log('[Rehab] 🔓 取消锁定');
    };

    async function startWebcam() {
        if (typeof Pose === 'undefined') {
            console.error('[Rehab] MediaPipe Pose 库未加载');
            alert('MediaPipe Pose 库加载失败，请检查网络后刷新页面');
            return;
        }
        if (typeof Camera === 'undefined') {
            console.error('[Rehab] MediaPipe Camera 库未加载');
            alert('MediaPipe Camera 库加载失败，请检查网络');
            return;
        }
        if (!poseInstance) {
            console.error('[Rehab] MediaPipe Pose 实例未初始化，尝试重新初始化…');
            try { await initMediaPipe(); } catch (e) { console.error(e); }
            if (!poseInstance) {
                alert('姿势检测引擎未就绪，请刷新页面后重试');
                return;
            }
        }
        // ★ 防止重复启动
        if (state._webcamStarting) {
            console.log('[Rehab] 摄像头启动已在进行中，忽略重复调用');
            return;
        }
        state._webcamStarting = true;
        var video = document.getElementById('webcamVideo');
        try {
            var stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
            video.srcObject = stream;

            // ★ Make video visible BEFORE play() — hidden elements cannot play in some browsers
            video.classList.add('active');
            video.style.display = 'block';
            document.getElementById('webcamStatus').className = 'status-dot status-on';
            document.getElementById('btnWebcam').innerHTML = '<i class="fas fa-camera"></i> ' + I18N.t('rehab.stopCamera');
            document.getElementById('btnWebcam').classList.add('recording');

            await video.play();
            console.log('[Rehab] 视频播放中 — readyState=' + video.readyState + ', videoWidth=' + video.videoWidth + ', videoHeight=' + video.videoHeight);

            // Wait until video has valid dimensions
            var waitCount = 0;
            while ((video.videoWidth === 0 || video.videoHeight === 0) && waitCount < 50) {
                await new Promise(function (r) { setTimeout(r, 100); });
                waitCount++;
            }
            console.log('[Rehab] 视频就绪 — ' + video.videoWidth + 'x' + video.videoHeight + ' (等待 ' + waitCount * 100 + 'ms)');

            // Reset smooth cache
            for (var sk in smoothedKeypoints) { delete smoothedKeypoints[sk]; }

            state.webcamActive = true;
            state._localHistory = null;
            state._frameCount = 0;
            _poseFirstResultTime = 0;
            state._webcamStartTime = performance.now();  // ★ 记录启动时间，用于计算延迟

            // ★ 更新 detectionStatus — 摄像头已开启，等待模型加载
            var dsEl2 = document.getElementById('detectionStatus');
            if (dsEl2) {
                dsEl2.innerHTML = '<i class="fas fa-spinner fa-spin" style="font-size:24px;display:block;margin-bottom:6px;color:#00d4ff;"></i><span style="color:#a0aec0;">摄像头已开启<br>正在下载 AI 模型文件…</span>';
                dsEl2.style.display = 'block';
            }

            console.log('[Rehab] 正在启动 MediaPipe Camera...');
            var cameraInstance = new Camera(video, {
                onFrame: async function () {
                    state._frameCount = (state._frameCount || 0) + 1;
                    if (state._frameCount % 30 === 1) {
                        console.log('[Rehab] Camera onFrame #' + state._frameCount + ' — sending to Pose');
                    }
                    try {
                        await poseInstance.send({ image: video });
                    } catch (sendErr) {
                        // ★ 捕获 send() 异常 — 通常是 WASM 或模型文件加载失败
                        if (state._frameCount <= 5) {
                            console.error('[Rehab] ❌ poseInstance.send() 失败 (帧#' + state._frameCount + '):', sendErr.message || sendErr);
                            console.error('[Rehab] 这通常表示 MediaPipe 模型文件 (WASM/TFLite) 无法从 CDN 加载。');
                            _showModelLoadError();
                        }
                    }
                },
                width: 640, height: 480,
            });
            cameraInstance.start();
            _diag('摄像头已启动,等待Pose...');
            console.log('[Rehab] Camera.start() 已调用 — 等待 onPoseResults 回调...');
            state._cameraInstance = cameraInstance;

            // ★ 模型加载超时检测：10 秒后若 onPoseResults 从未触发，则尝试切换 CDN
            state._modelLoadTimeout = setTimeout(async function () {
                if (_poseFirstResultTime === 0 && state.webcamActive) {
                    _diag('超时!切换CDN...');
                    console.warn('[Rehab] ⚠ 10 秒内未收到任何 Pose 结果！模型文件可能加载失败。尝试备用 CDN…');
                    _poseCdnIndex++;
                    if (_poseCdnIndex < _POSE_CDN_URLS.length) {
                        // 停止当前摄像头，用新 CDN 重新初始化
                        state._cameraInstance = null;
                        var oldStream = video.srcObject;
                        if (oldStream) {
                            oldStream.getTracks().forEach(function (t) { t.stop(); });
                            video.srcObject = null;
                        }
                        state.webcamActive = false;
                        clearTimeout(state._modelLoadTimeout);
                        // 重建 Pose 实例（使用新 CDN）
                        poseInstance = null;
                        state.mediaPipeReady = false;
                        await initMediaPipe();
                        if (state.mediaPipeReady && poseInstance) {
                            console.log('[Rehab] 使用备用 CDN 重试…');
                            state._webcamStarting = false;
                            await startWebcam();
                        } else {
                            _showModelLoadError();
                        }
                    } else {
                        _showModelLoadError();
                    }
                }
            }, 10000);

        } catch (e) {
            console.error('[Rehab] 摄像头启动失败:', e);
            state.webcamActive = false;
            clearTimeout(state._modelLoadTimeout);
            if (e.name === 'NotAllowedError') {
                alert('摄像头权限被拒绝。请在浏览器设置中允许摄像头访问。');
            } else if (e.name === 'NotFoundError') {
                alert('未检测到摄像头设备。');
            } else {
                alert(I18N.t('rehab.cameraNotReady') + ': ' + (e.message || ''));
            }
        } finally {
            state._webcamStarting = false;
        }
    }

    function stopWebcam() {
        // ★ 清除模型加载超时
        clearTimeout(state._modelLoadTimeout);
        _poseModelLoadFailed = false;
        _poseFirstResultTime = 0;
        // ★ 重置 CDN 索引，下次启动从首选 CDN 开始
        _poseCdnIndex = 0;
        // ★ 重置重复启动守卫
        state._webcamStarting = false;
        state._cameraInstance = null;
        const video = document.getElementById('webcamVideo');
        if (video && video.srcObject) {
            video.srcObject.getTracks().forEach(t => t.stop());
            video.srcObject = null;
        }
        // Stop MoveNet loop if running
        if (moveNetAnimationId) {
            cancelAnimationFrame(moveNetAnimationId);
            moveNetAnimationId = null;
        }
        video.classList.remove('active');
        state.webcamActive = false;
        state.multiPersonMode = false;
        state.persons = {};
        state.selectedPersonId = null;
        state.latestKeypoints = null;
        // ★ 重置单模式平滑缓存, 防止下次启动时残影
        for (const key of Object.keys(smoothedKeypoints)) {
            delete smoothedKeypoints[key];
        }
        _teardownSingleSkelNodes();
        clearAllSkeletons();
        // Reset tracking state — show reference skeleton again
        state._trackingActive = false;
        _renderBufferReady = false;
        for (var ri = 0; ri < _renderBuffer.length; ri++) _renderBuffer[ri] = null;
        state._lastMediaPipeUpdate = 0;
        referenceSkeletonGroup.visible = true;
        skeletonGroup.visible = true;
        _skelMode = 0;  // reset to dual mode
        var btn2 = document.getElementById('btnToggleSkeleton');
        if (btn2) btn2.innerHTML = '<i class="fas fa-bone"></i> <span>参考</span>';
        var tsEl2 = document.getElementById('trackingStatus');
        if (tsEl2) tsEl2.style.display = 'none';
        var dsEl3 = document.getElementById('detectionStatus');
        if (dsEl3) {
            dsEl3.innerHTML = '<i class="fas fa-camera" style="font-size:24px;display:block;margin-bottom:6px;"></i><span>点击"开启摄像头"开始</span>';
            dsEl3.style.display = 'block';
        }
        document.getElementById('webcamStatus').className = 'status-dot status-off';
        document.getElementById('btnWebcam').innerHTML = '<i class="fas fa-camera"></i> ' + I18N.t('rehab.startCamera');
        document.getElementById('btnWebcam').classList.remove('recording');
        document.getElementById('personSelectSection').style.display = 'none';
        updatePersonSelector();
    }

    // ======================================================================
    // 骨骼模式切换 & 视角重置
    // ======================================================================
    var _skelMode = 0;  // 0=both, 1=live only, 2=ref only

    window.toggleSkeletonMode = function () {
        _skelMode = (_skelMode + 1) % 3;
        var btn = document.getElementById('btnToggleSkeleton');
        if (_skelMode === 0) {
            referenceSkeletonGroup.visible = true;
            skeletonGroup.visible = true;
            if (btn) btn.innerHTML = '<i class="fas fa-bone"></i> <span>双模</span>';
        } else if (_skelMode === 1) {
            referenceSkeletonGroup.visible = false;
            skeletonGroup.visible = true;
            if (btn) btn.innerHTML = '<i class="fas fa-bone" style="color:#00d4ff;"></i> <span style="color:#00d4ff;">实时</span>';
        } else {
            referenceSkeletonGroup.visible = true;
            skeletonGroup.visible = false;
            if (btn) btn.innerHTML = '<i class="fas fa-bone" style="color:#48bb78;"></i> <span style="color:#48bb78;">参考</span>';
        }
    };

    window.resetCameraView = function () {
        if (!controls || !camera) return;
        // Smooth animate back to front-facing view centered on skeleton
        var targetX = 0, targetY = -0.3, targetZ = 3.5;
        var startX = controls.target.x, startY = controls.target.y, startZ = controls.target.z;
        var startCamX = camera.position.x, startCamY = camera.position.y, startCamZ = camera.position.z;
        var startTime = performance.now();
        var duration = 600;  // ms
        function _animReset(ts) {
            var t = Math.min((ts - startTime) / duration, 1.0);
            // easeOutCubic
            var e = 1 - Math.pow(1 - t, 3);
            controls.target.set(
                startX + (targetX - startX) * e,
                startY + (targetY - startY) * e,
                startZ + (targetZ - startZ) * e
            );
            camera.position.set(
                startCamX + (0 - startCamX) * e,
                startCamY + (0.5 - startCamY) * e,
                startCamZ + (3.5 - startCamZ) * e
            );
            camera.lookAt(controls.target);
            if (t < 1) requestAnimationFrame(_animReset);
        }
        requestAnimationFrame(_animReset);
    };

    window.toggleWebcam = function () {
        _diag('toggleWebcam active=' + state.webcamActive + ' mpReady=' + state.mediaPipeReady + ' mvReady=' + state.moveNetReady);
        if (state.webcamActive) {
            stopWebcam();
        } else {
            // ★ 默认使用 MediaPipe 单模式（更稳定），MoveNet 多人模式通过按钮手动切换
            if (state.preferMultiPerson && state.moveNetReady) {
                startMoveNetCamera();
            } else {
                startWebcam();
            }
        }
    };

    // ★ 切换到多人跟踪模式
    window.toggleMultiPerson = function () {
        state.preferMultiPerson = !state.preferMultiPerson;
        var btn = document.getElementById('btnMultiPerson');
        if (state.preferMultiPerson) {
            if (btn) btn.innerHTML = '<i class="fas fa-users"></i> <span style="color:#00d4ff;">多人</span>';
            // 如果摄像头已开启，重启为多人模式
            if (state.webcamActive) {
                stopWebcam();
                setTimeout(function () { startMoveNetCamera(); }, 300);
            }
        } else {
            if (btn) btn.innerHTML = '<i class="fas fa-user"></i> <span>单人</span>';
            if (state.webcamActive) {
                stopWebcam();
                setTimeout(function () { startWebcam(); }, 300);
            }
        }
    };

    // ======================================================================
    // ROM 测量
    // ======================================================================

    window.startROM = function () {
        state.romActive = true;
        state.romAngles = [];
        document.getElementById('btnRomStart').disabled = true;
        document.getElementById('btnRomStop').disabled = false;
        document.getElementById('romRange').innerHTML = '<span>' + I18N.t('rehab.recording') + '</span>';
        console.log('[Rehab] ROM 测量开始 —', state.selectedJoint, state.selectedSide);
    };

    window.stopROM = async function () {
        state.romActive = false;
        document.getElementById('btnRomStart').disabled = false;
        document.getElementById('btnRomStop').disabled = true;
        updateROMDisplay();
        // ★ Auto-save ROM session to backend
        var pid = getSelectedPatientId();
        if (pid && state.romAngles.length >= 3) {
            var maxAngle = Math.max.apply(null, state.romAngles);
            var minAngle = Math.min.apply(null, state.romAngles);
            var rom = maxAngle - minAngle;
            var jn = state.selectedJoint + '_' + state.selectedSide + '_flexion';
            try {
                // Save as a measurement with ROM data
                await apiCall('/api/rehab/save_measurement', 'POST', {
                    patient_id: pid,
                    joint_name: jn,
                    angle: parseFloat(maxAngle.toFixed(1)),
                    plane: state.selectedPlane,
                    side: state.selectedSide,
                    notes: 'ROM session: min=' + minAngle.toFixed(1) + ', max=' + maxAngle.toFixed(1) + ', rom=' + rom.toFixed(1) + ', samples=' + state.romAngles.length,
                });
                console.log('[Rehab] ROM 会话已保存:', rom.toFixed(1), '° (', state.romAngles.length, '样本)');
            } catch (e) { console.error('保存 ROM 会话失败:', e); }
        }
        console.log('[Rehab] ROM 测量结束 —', state.romAngles.length, '个数据点');
    };

    function updateROMDisplay() {
        const angles = state.romAngles;
        if (angles.length === 0) {
            document.getElementById('romRange').innerHTML = '<span>最小: --°</span><span>最大: --°</span><span>ROM: --°</span>';
            return;
        }
        const min = Math.min(...angles).toFixed(1);
        const max = Math.max(...angles).toFixed(1);
        const rom = (max - min).toFixed(1);
        document.getElementById('romRange').innerHTML = `<span>最小: ${min}°</span><span>最大: ${max}°</span><span style="color:#805ad5;font-weight:700;">ROM: ${rom}°</span>`;
    }

    // ======================================================================
    // 步态录制
    // ======================================================================

    window.startGaitRecording = function () {
        state.gaitRecording = true;
        state.gaitFrames = [];
        document.getElementById('btnGaitStart').disabled = true;
        document.getElementById('btnGaitStop').disabled = false;
        document.getElementById('gaitStatus').textContent = I18N.t('rehab.recording') + ' 0 帧';
        console.log('[Rehab] 步态录制开始');
    };

    window.stopGaitRecording = function () {
        state.gaitRecording = false;
        document.getElementById('btnGaitStart').disabled = false;
        document.getElementById('btnGaitStop').disabled = true;
        document.getElementById('gaitStatus').textContent = I18N.t('rehab.gaitAnalysis') + ' — ' + state.gaitFrames.length + ' 帧';
        console.log('[Rehab] 步态录制结束 —', state.gaitFrames.length, '帧');
    };

    // ======================================================================
    // REST API 调用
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
                select.innerHTML = '<option value="">-- ' + I18N.t('rehab.selectPatient') + ' --</option>' +
                    data.patients.map(p => `<option value="${escapeHtml(p.patient_id)}">${escapeHtml(p.name || p.patient_id)}</option>`).join('');
            }
        } catch (e) { console.error('加载患者失败:', e); }
    }

    function getSelectedPatientId() {
        const sel = document.getElementById('patientSelect');
        const val = sel ? sel.value : '';
        if (!val) alert(I18N.t('rehab.selectPatient'));
        return val;
    }

    window.saveCurrentMeasurement = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        // ★ Save ALL 8 joint angles at once, not just the selected one
        var batch = [];
        var keys = Object.keys(state.latestAngles);
        if (keys.length === 0) { alert(I18N.t('rehab.cameraNotReady')); return; }
        for (var ki = 0; ki < keys.length; ki++) {
            var angle = state.latestAngles[keys[ki]];
            if (typeof angle !== 'number') continue;
            var parts = keys[ki].split('_');
            var joint = parts[0], side = parts[1] || 'right';
            batch.push({
                joint_name: keys[ki],
                angle: parseFloat(angle.toFixed(1)),
                plane: state.selectedPlane,
                side: side,
            });
        }
        if (batch.length === 0) { alert(I18N.t('rehab.cameraNotReady')); return; }
        try {
            var resp = await apiCall('/api/rehab/save_batch_measurements', 'POST', {
                patient_id: pid,
                measurements: batch,
            });
            console.log('[Rehab] 批量保存完成:', resp.saved_count || batch.length, '条');
            alert((I18N.t('rehab.saveMeasurement') || '已保存') + ' (' + batch.length + ' 个关节)');
            loadMeasurementHistory(pid);
        } catch (e) { console.error('保存失败:', e); }
    };

    window.saveAsBaseline = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        // 收集所有当前可见的关节角度
        const measurements = {};
        for (const key of Object.keys(state.latestAngles)) {
            if (typeof state.latestAngles[key] === 'number')
                measurements[key] = parseFloat(state.latestAngles[key].toFixed(1));
        }
        if (Object.keys(measurements).length === 0) { alert(I18N.t('rehab.noMeasurements')); return; }
        try {
            // ★ Also save all current measurements before setting baseline
            try {
                var batch = Object.entries(measurements).map(function (e) { return {
                    joint_name: e[0], angle: e[1],
                    plane: state.selectedPlane, side: e[0].includes('_left') ? 'left' : 'right',
                };});
                await apiCall('/api/rehab/save_batch_measurements', 'POST', { patient_id: pid, measurements: batch });
            } catch (ignored) {}
            await apiCall('/api/rehab/save_baseline', 'POST', { patient_id: pid, measurements });
            alert(I18N.t('rehab.baslineSaved') + ' (8 个关节基线已保存)');
            state.baseline = { measurements };
        } catch (e) { console.error('保存基线失败:', e); }
    };

    window.loadBaseline = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        try {
            const data = await apiCall('/api/rehab/baseline/' + pid);
            if (data.baseline) {
                state.baseline = data.baseline;
                alert(I18N.t('rehab.compareBaseline'));
                updateMeasurementDisplay();
            } else {
                alert(I18N.t('common.noData'));
            }
        } catch (e) { console.error('加载基线失败:', e); }
    };

    window.assessROM = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        const angles = state.romAngles;
        if (angles.length < 3) { alert(I18N.t('rehab.romMeasure')); return; }
        const maxAngle = Math.max(...angles);
        const minAngle = Math.min(...angles);
        const rom = maxAngle - minAngle;
        try {
            const data = await apiCall('/api/rehab/assess_rom', 'POST', {
                patient_id: pid,
                joint_name: state.selectedJoint + '_' + state.selectedSide + '_flexion',
                rom_data: {
                    plane: state.selectedPlane, side: state.selectedSide,
                    flexion_max: parseFloat(maxAngle.toFixed(1)),
                    extension_max: parseFloat(minAngle.toFixed(1)),
                    rom: parseFloat(rom.toFixed(1)),
                },
            });
            renderLLMResult(data.rom_assessment, I18N.t('rehab.romMeasure'));
        } catch (e) { console.error('ROM 评定失败:', e); }
    };

    window.assessGait = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        if (state.gaitFrames.length < 10) { alert(I18N.t('rehab.gaitAnalysis')); return; }
        // 本地简单提取步态参数
        const gaitParams = extractLocalGaitParams(state.gaitFrames);
        try {
            const data = await apiCall('/api/rehab/assess_gait', 'POST', {
                patient_id: pid, gait_parameters: gaitParams,
            });
            renderLLMResult(data.gait_assessment, I18N.t('rehab.gaitAnalysis'));
        } catch (e) { console.error('步态评定失败:', e); }
    };

    window.generateProgressReport = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        // ★ Send current live measurements so backend always has data
        var currentData = {};
        if (state.romAngles.length >= 3) {
            var maxA = Math.max.apply(null, state.romAngles);
            var minA = Math.min.apply(null, state.romAngles);
            currentData['rom_session'] = {
                joint: state.selectedJoint + '_' + state.selectedSide + '_flexion',
                plane: state.selectedPlane, side: state.selectedSide,
                min: parseFloat(minA.toFixed(1)), max: parseFloat(maxA.toFixed(1)),
                rom: parseFloat((maxA - minA).toFixed(1)), samples: state.romAngles.length,
            };
        }
        if (Object.keys(state.latestAngles).length > 0) {
            currentData['latest_angles'] = {};
            for (var k in state.latestAngles) {
                if (typeof state.latestAngles[k] === 'number')
                    currentData['latest_angles'][k] = parseFloat(state.latestAngles[k].toFixed(1));
            }
        }
        try {
            var data = await apiCall('/api/rehab/generate_report', 'POST', {
                patient_id: pid,
                current_data: currentData,
            });
            renderLLMResult(data.progress_report, I18N.t('rehab.progressReport'));
        } catch (e) { console.error('生成报告失败:', e); }
    };

    function extractLocalGaitParams(frames) {
        const rightAnkleX = frames.map(f => f[28] ? f[28].x : 0);
        const stepLengths = [];
        for (let i = 1; i < rightAnkleX.length; i++) {
            const dx = Math.abs(rightAnkleX[i] - rightAnkleX[i - 1]);
            if (dx > 0.002) stepLengths.push(dx * 100);
        }
        return {
            avg_step_length_cm: stepLengths.length ? (stepLengths.reduce((a, b) => a + b, 0) / stepLengths.length).toFixed(2) : 0,
            estimated_cadence_steps_per_min: stepLengths.length ? (stepLengths.length / (frames.length / Math.max(measureFPS(), 1)) * 60).toFixed(1) : 0,
            frame_count: frames.length,
            estimated_fps: measureFPS(),
            stance_swing_ratio_estimated: 0.6,
        };
    }

    function renderLLMResult(result, title) {
        const div = document.getElementById('llmResult');
        if (!div || !result) return;
        let html = `<div class="result-card"><h4>${escapeHtml(title)}</h4>`;
        if (result.severity) {
            html += `<span class="severity-tag ${result.severity}">${result.severity.toUpperCase()}</span>`;
        }
        if (result.deficit_analysis || result.overall_assessment || result.summary) {
            html += `<p>${escapeHtml(result.deficit_analysis || result.overall_assessment || result.summary)}</p>`;
        }
        if (result.deficit_percentage != null) {
            html += `<p>活动受限: ${result.deficit_percentage}%</p>`;
        }
        const recs = result.exoskeleton_recommendations || result.rehabilitation_exercises || result.recommendations || result.rehabilitation_plan;
        if (recs && recs.length) {
            html += '<p style="margin-top:4px;font-weight:600;">建议:</p><ul style="margin:2px 0;padding-left:16px;">';
            recs.forEach(r => { html += `<li style="font-size:11px;color:#a0aec0;">${escapeHtml(r)}</li>`; });
            html += '</ul>';
        }
        html += '</div>';
        div.innerHTML = html;
    }

    async function loadMeasurementHistory(pid) {
        try {
            const data = await apiCall('/api/rehab/measurements/' + pid + '?limit=20');
            renderHistoryChart(data.measurements || []);
        } catch (e) { console.error('加载历史失败:', e); }
    }

    // ======================================================================
    // Chart.js 实时历史趋势 (server data + live local ring buffer)
    // ======================================================================

    var historyChart = null;
    var _chartJointKeys = [];     // joint keys shown in chart
    var _chartColors = ['#805ad5', '#e53e3e', '#4299e1', '#48bb78', '#ed8936', '#ecc94b', '#f6ad55', '#9b59b6'];
    var _lastChartUpdate = 0;
    var _serverMeasurements = []; // cached server data

    function renderHistoryChart(measurements) {
        _serverMeasurements = measurements || [];
        _buildOrRefreshChart(true);
    }

    function _updateLiveChartDelta() {
        var now = performance.now();
        if (now - _lastChartUpdate < 900) return;  // throttle to ~1Hz
        _lastChartUpdate = now;
        var hist = state._localHistory;
        if (!hist) return;
        // If no chart yet but we have live data, create one
        _buildOrRefreshChart(!historyChart);
    }

    function _buildOrRefreshChart(rebuild) {
        var ctx = document.getElementById('historyChart');
        if (!ctx) return;

        var hist = state._localHistory;
        var liveKeys = hist ? Object.keys(hist).filter(function (k) { return hist[k].length >= 3; }) : [];
        var serverKeys = [];
        var serverGrouped = {};
        _serverMeasurements.forEach(function (m) {
            var jn = m.joint_name || 'unknown';
            if (!serverGrouped[jn]) serverGrouped[jn] = [];
            serverGrouped[jn].push(m.angle);
        });
        serverKeys = Object.keys(serverGrouped).filter(function (k) { return serverGrouped[k].length >= 1; });

        // Merge: prefer live keys, supplement with server keys
        var allKeys = liveKeys.slice();
        serverKeys.forEach(function (k) { if (allKeys.indexOf(k) < 0) allKeys.push(k); });
        if (allKeys.length === 0) return;
        // Cap at 8 datasets for readability
        if (allKeys.length > 8) allKeys = allKeys.slice(0, 8);

        if (rebuild || !historyChart || _chartJointKeys.join(',') !== allKeys.join(',')) {
            if (historyChart) historyChart.destroy();
            _chartJointKeys = allKeys.slice();

            var datasets = [];
            for (var ki = 0; ki < allKeys.length; ki++) {
                var jn = allKeys[ki];
                var serverVals = serverGrouped[jn] || [];
                var liveVals = hist ? (hist[jn] || []) : [];
                // Use live data if it's more recent, otherwise fallback to server
                var data = liveVals.length > serverVals.length ? liveVals : (serverVals.length > 0 ? serverVals : liveVals);
                if (data.length === 0) data = [0];  // placeholder
                datasets.push({
                    label: jn.replace(/_/g, ' '),
                    data: data.slice(-250),  // show last 250 points
                    borderColor: _chartColors[ki % _chartColors.length],
                    borderWidth: 2, pointRadius: 0, tension: 0.2, fill: false,
                });
            }

            historyChart = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: datasets[0] ? datasets[0].data.map(function (_, i) { return i + 1; }) : [],
                    datasets: datasets,
                },
                options: {
                    responsive: true, maintainAspectRatio: false,
                    animation: { duration: 0 },  // no animation for live updates
                    scales: {
                        x: { display: false },
                        y: { min: 0, max: 180, ticks: { color: '#718096', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    },
                    plugins: { legend: { display: true, labels: { color: '#a0aec0', font: { size: 10 } } } },
                },
            });
        } else {
            // In-place update: refresh dataset data without full rebuild
            for (var di = 0; di < historyChart.data.datasets.length && di < allKeys.length; di++) {
                var jn2 = allKeys[di];
                var liveVals2 = hist ? (hist[jn2] || []) : [];
                var serverVals2 = serverGrouped[jn2] || [];
                var data2 = liveVals2.length > serverVals2.length ? liveVals2 : (serverVals2.length > 0 ? serverVals2 : liveVals2);
                if (data2.length === 0) continue;
                historyChart.data.datasets[di].data = data2.slice(-250);
                historyChart.data.labels = data2.slice(-250).map(function (_, i) { return i + 1; });
            }
            historyChart.update('none');  // silent update
        }
    }

    function updateMeasurementDisplay() {
        const div = document.getElementById('measurementResults');
        if (!div) return;
        let html = '';
        for (const [key, angle] of Object.entries(state.latestAngles)) {
            if (angle == null) continue;
            const baseAngle = state.baseline ? state.baseline.measurements?.[key] : null;
            const diff = baseAngle != null ? (angle - baseAngle).toFixed(1) : null;
            const diffStr = diff ? (diff > 0 ? ` <span style="color:#48bb78;">↑${diff}</span>` : ` <span style="color:#e53e3e;">↓${Math.abs(diff)}</span>`) : '';
            html += `<div class="measurement-item">
                <span>${escapeHtml(key.replace(/_/g, ' '))}</span>
                <span class="angle-value">${angle.toFixed(1)}°${diffStr}</span>
            </div>`;
        }
        if (!html) html = '<p class="placeholder-text">' + I18N.t('rehab.processingPose') + '</p>';
        div.innerHTML = html;
    }

    // ======================================================================
    // Feature 1+2+3: Socket.IO for Backend Analysis
    // ======================================================================

    function connectRehabSocket() {
        state.rehabSocket = io();
        state.rehabSocket.on('connect', () => {
            console.log('[Rehab] Socket.IO 已连接');
            if (state.patientId) {
                state.rehabSocket.emit('rehab_subscribe', { patient_id: state.patientId });
            }
        });
        state.rehabSocket.on('disconnect', () => {
            console.log('[Rehab] Socket.IO 已断开');
        });

        // Feature 1: Posture anomaly alerts
        state.rehabSocket.on('posture_anomaly_alert', (alert) => { handlePostureAlert(alert); });
        state.rehabSocket.on('posture_alert_history', (data) => { renderPostureAlertHistory(data); });
        state.rehabSocket.on('posture_deterioration_alert', (alert) => { handlePostureAlert(alert); });

        // Feature 2: Fall detection
        state.rehabSocket.on('fall_detected', (event) => { handleFallDetected(event); });
        state.rehabSocket.on('fall_alert_history', (data) => { renderFallAlertHistory(data); });
        state.rehabSocket.on('pre_fall_warning', (event) => { handlePreFallWarning(event); });

        // Feature 3: Exercise guidance
        state.rehabSocket.on('exercise_guidance', (guidance) => { handleExerciseGuidance(guidance); });
        state.rehabSocket.on('exercise_completed', (summary) => { handleExerciseCompleted(summary); });

        // Feature 5: Exoskeleton calibration
        state.rehabSocket.on('rehab_calibration_profile', (profile) => { handleCalibrationProfile(profile); });
        state.rehabSocket.on('rehab_calibration_applied', (result) => { handleCalibrationApplied(result); });
        state.rehabSocket.on('exoskeleton_alert', (alert) => { handleExoskeletonAlert(alert); });

        // Feature 6: ADL assessment
        state.rehabSocket.on('adl_assessment_result', (result) => { handleADLAssessmentResult(result); });

        // Feature 7: Trend analysis
        state.rehabSocket.on('trend_analysis_result', (result) => { handleTrendAnalysisResult(result); });

        // Feature 8: Gait analysis
        state.rehabSocket.on('gait_phase_update', (data) => { handleGaitPhaseUpdate(data); });
        state.rehabSocket.on('gait_cycle_complete', (data) => { handleGaitCycleComplete(data); });

        // Feature 9: Report export
        state.rehabSocket.on('report_generation_started', (data) => { handleReportGenerationStarted(data); });
        state.rehabSocket.on('report_generation_complete', (data) => { handleReportGenerationComplete(data); });

        // General
        state.rehabSocket.on('rehab_subscribed', (data) => { console.log('[Rehab] 已订阅:', data.patient_id); });
        state.rehabSocket.on('rehab_unsubscribed', (data) => { console.log('[Rehab] 已取消订阅:', data.patient_id); });
        state.rehabSocket.on('alert_acknowledged', (data) => { console.log('[Rehab] 告警已确认:', data.alert_id); });
    }

    function _shouldSendToBackend() {
        // ★ 仅当至少一项分析功能活跃时才发送后端
        return state.romActive
            || state.gaitRecording
            || state.exerciseActive
            || state.postureAlertEnabled
            || state.calibrationRequested
            || state.adlAssessmentActive;
    }

    function sendKeypointFrame(keypoints) {
        if (!state.rehabSocket || !state.rehabSocket.connected) return;
        if (!state.patientId) return;
        // Convert keypoints to plain array for JSON serialization
        const kpArray = keypoints.map(kp => kp ? { x: kp.x, y: kp.y, z: kp.z || 0 } : null);
        state.rehabSocket.emit('rehab_keypoint_frame', {
            patient_id: state.patientId,
            keypoints: kpArray,
            person_id: state.selectedPersonId,
            timestamp: Date.now() / 1000,
        });
    }

    // ======================================================================
    // Feature 1: Posture Alert Handling
    // ======================================================================

    function handlePostureAlert(alert) {
        state.postureAlerts.unshift(alert);
        if (state.postureAlerts.length > 100) state.postureAlerts.pop();

        // Color-code anomalous joints on skeleton
        if (alert.affected_joints && alert.affected_joints.length) {
            const severity = alert.severity || 'warning';
            // Map joint names to keypoint indices
            const jointMap = {
                'shoulder_right': 12, 'shoulder_left': 11,
                'hip_right': 24, 'hip_left': 23,
                'knee_right': 26, 'knee_left': 25,
                'elbow_right': 14, 'elbow_left': 13,
                'spine': 23, 'trunk': 0,
            };
            alert.affected_joints.forEach(jn => {
                const idx = jointMap[jn];
                if (idx !== undefined) {
                    state.anomalyJoints[idx] = severity;
                }
            });
            // Clear anomaly highlights after 5 seconds
            setTimeout(() => {
                alert.affected_joints.forEach(jn => {
                    const idx = jointMap[jn];
                    if (idx !== undefined) delete state.anomalyJoints[idx];
                });
            }, 5000);
        }

        renderPostureAlerts();
    }

    function renderPostureAlerts() {
        const feed = document.getElementById('postureAlertFeed');
        const badge = document.getElementById('postureAlertBadge');
        if (!feed || !badge) return;

        if (state.postureAlerts.length === 0) {
            feed.innerHTML = '<p class="placeholder-text">暂无姿态告警</p>';
            badge.style.display = 'none';
            return;
        }

        badge.textContent = state.postureAlerts.length;
        badge.style.display = 'inline-block';

        const sevLabels = { info: '提示', warning: '警告', critical: '⚠危急' };
        feed.innerHTML = state.postureAlerts.slice(0, 20).map(a => {
            const sevClass = a.severity || 'info';
            const sevLabel = sevLabels[sevClass] || sevClass;
            const time = (a.timestamp_utc || '').substring(11, 19) || '--:--:--';
            return `<div class="alert-item ${sevClass}">
                <span class="alert-type">${sevLabel} ${escapeHtml(a.anomaly_type || '')}</span>
                <span class="alert-msg">${escapeHtml(a.message || '')}</span>
                <span class="alert-time">${time}</span>
            </div>`;
        }).join('');
    }

    // ======================================================================
    // Feature 2: Fall Detection Handling
    // ======================================================================

    function handleFallDetected(event) {
        state.fallDetected = true;
        state.fallAlertActive = true;

        // Show red overlay
        const overlay = document.getElementById('fallOverlay');
        const msg = document.getElementById('fallOverlayMsg');
        if (overlay) overlay.style.display = 'flex';
        if (msg) msg.textContent = event.message || '检测到可能的跌倒事件';

        // Add to alert feed
        state.postureAlerts.unshift({
            alert_id: event.alert_id,
            anomaly_type: 'FALL_DETECTED',
            severity: 'critical',
            message: event.message || '跌倒事件检测',
            timestamp_utc: event.timestamp_utc || new Date().toISOString(),
            affected_joints: [],
        });
        if (state.postureAlerts.length > 100) state.postureAlerts.pop();
        renderPostureAlerts();

        // Play alert sound
        playFallAlertSound();

        console.warn('[Rehab] 跌倒检测!', event);
    }

    window.dismissFallAlert = function () {
        state.fallAlertActive = false;
        const overlay = document.getElementById('fallOverlay');
        if (overlay) overlay.style.display = 'none';
    };

    function playFallAlertSound() {
        try {
            const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            // Create a distinctive alarm tone
            [800, 600, 800, 600].forEach((freq, i) => {
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.frequency.value = freq;
                osc.type = 'square';
                gain.gain.value = 0.15;
                osc.start(audioCtx.currentTime + i * 0.15);
                osc.stop(audioCtx.currentTime + i * 0.15 + 0.12);
            });
        } catch (e) { /* ignore */ }
    }

    // ======================================================================
    // Feature 3: Exercise Guidance
    // ======================================================================

    async function loadExerciseTemplates() {
        try {
            const data = await apiCall('/api/rehab/exercise_templates');
            const select = document.getElementById('exerciseTemplateSelect');
            if (select && data.templates) {
                select.innerHTML = '<option value="">-- 选择训练动作 --</option>' +
                    data.templates.map(t => `<option value="${escapeHtml(t.id)}">${escapeHtml(t.label_zh || t.name)}</option>`).join('');
            }
        } catch (e) {
            // Templates might not be available yet (Phase 4), load defaults
            const defaults = [
                { id: 'knee_bend', label_zh: '膝弯曲' },
                { id: 'arm_raise_front', label_zh: '前举臂' },
                { id: 'arm_raise_lateral', label_zh: '侧举臂' },
                { id: 'squat', label_zh: '深蹲' },
                { id: 'elbow_curl', label_zh: '肘屈伸' },
            ];
            const select = document.getElementById('exerciseTemplateSelect');
            if (select) {
                select.innerHTML = '<option value="">-- 选择训练动作 --</option>' +
                    defaults.map(t => `<option value="${escapeHtml(t.id)}">${escapeHtml(t.label_zh)}</option>`).join('');
            }
        }
    }

    window.startExercise = function () {
        const templateId = document.getElementById('exerciseTemplateSelect').value;
        if (!templateId) { alert('请选择训练动作'); return; }
        if (!state.patientId) { alert('请先选择患者'); return; }

        state.exerciseActive = true;
        state.exerciseTemplate = templateId;
        state.exerciseReps = 0;
        state.exerciseFormScores = [];
        state.exercisePhase = 'down';
        state.exerciseLastAngle = null;

        document.getElementById('btnExerciseStart').disabled = true;
        document.getElementById('btnExerciseStop').disabled = false;
        document.getElementById('exerciseProgress').style.display = 'block';
        document.getElementById('repCount').textContent = '0';
        const repTargetEl = document.getElementById('repTarget');
        if (repTargetEl) repTargetEl.textContent = state.exerciseRepTarget;
        document.getElementById('formScore').textContent = '--';
        document.getElementById('exerciseProgressBar').style.width = '0%';
        document.getElementById('exerciseCue').textContent = '准备开始...';
        document.getElementById('exerciseCue').className = 'exercise-cue';

        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_start_exercise', {
                patient_id: state.patientId,
                template_id: templateId,
                person_id: state.selectedPersonId,
            });
        }
        console.log('[Rehab] 训练开始:', templateId);
    };

    window.stopExercise = function () {
        state.exerciseActive = false;

        document.getElementById('btnExerciseStart').disabled = false;
        document.getElementById('btnExerciseStop').disabled = true;
        document.getElementById('exerciseCue').textContent = '训练已停止';
        document.getElementById('exerciseCue').className = 'exercise-cue';

        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_stop_exercise', { patient_id: state.patientId });
        }
        console.log('[Rehab] 训练结束');
    };

    function handleExerciseGuidance(guidance) {
        if (!state.exerciseActive) return;

        // Update rep counter
        if (guidance.rep_count !== undefined) {
            state.exerciseReps = guidance.rep_count;
            document.getElementById('repCount').textContent = guidance.rep_count;
        }

        // Update progress bar
        if (guidance.current_rep_progress !== undefined) {
            document.getElementById('exerciseProgressBar').style.width = guidance.current_rep_progress + '%';
        }

        // Update form score
        if (guidance.form_score !== undefined) {
            document.getElementById('formScore').textContent = Math.round(guidance.form_score);
        }

        // Update cue text
        const cueDiv = document.getElementById('exerciseCue');
        if (guidance.cue_text) {
            cueDiv.textContent = guidance.cue_text;
            const formScore = guidance.form_score || 100;
            if (formScore >= 80) {
                cueDiv.className = 'exercise-cue good';
            } else if (formScore >= 50) {
                cueDiv.className = 'exercise-cue warn';
            } else {
                cueDiv.className = 'exercise-cue';
            }
        }

        // Rep completion audio cue
        if (guidance.current_rep_progress !== undefined && guidance.current_rep_progress < 5 && state.exerciseReps > 0) {
            playRepBeep();
        }

        // Exercise complete
        if (guidance.exercise_complete) {
            handleExerciseCompleted(guidance);
        }
    }

    function handleExerciseCompleted(summary) {
        state.exerciseActive = false;
        document.getElementById('btnExerciseStart').disabled = false;
        document.getElementById('btnExerciseStop').disabled = true;
        const cueDiv = document.getElementById('exerciseCue');
        cueDiv.textContent = `完成! 共 ${summary.total_reps || state.exerciseReps} 次, 平均质量 ${Math.round(summary.avg_form_score || 0)}%`;
        cueDiv.className = 'exercise-cue good';
        // Play completion sound
        [523, 659, 784].forEach((freq, i) => {
            try {
                const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.frequency.value = freq;
                osc.type = 'sine';
                gain.gain.value = 0.1;
                osc.start(audioCtx.currentTime + i * 0.15);
                osc.stop(audioCtx.currentTime + i * 0.15 + 0.12);
            } catch (e) { /* ignore */ }
        });
        console.log('[Rehab] 训练完成:', summary);
    }

    function playRepBeep() {
        try {
            const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.frequency.value = 880;
            osc.type = 'sine';
            gain.gain.value = 0.08;
            osc.start(audioCtx.currentTime);
            osc.stop(audioCtx.currentTime + 0.05);
        } catch (e) { /* ignore */ }
    }

    // ======================================================================
    // Feature 5: Exoskeleton Calibration — Socket.IO handlers + API
    // ======================================================================

    function handleCalibrationProfile(profile) {
        console.log('[Rehab] 收到校准配置:', profile);
        state.calibrationProfile = profile;
        const div = document.getElementById('llmResult');
        if (div) {
            div.innerHTML = `<div class="result-card"><h4>🔧 外骨骼校准配置</h4><pre style="font-size:10px;color:#a0aec0;">${escapeHtml(JSON.stringify(profile, null, 2))}</pre></div>`;
        }
    }

    function handleCalibrationApplied(result) {
        console.log('[Rehab] 校准已应用:', result);
        alert('外骨骼校准已应用');
    }

    function handleExoskeletonAlert(alert) {
        state.postureAlerts.unshift({ ...alert, anomaly_type: 'EXO_' + (alert.alert_type || 'ALERT') });
        if (state.postureAlerts.length > 100) state.postureAlerts.pop();
        renderPostureAlerts();
    }

    window.requestCalibration = function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_request_calibration', { patient_id: pid });
        }
    };

    window.applyCalibration = function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_apply_calibration', { patient_id: pid });
        }
    };

    // ======================================================================
    // Feature 6: ADL Assessment — Socket.IO handlers + API
    // ======================================================================

    function handleADLAssessmentResult(result) {
        console.log('[Rehab] ADL 评估结果:', result);
        const div = document.getElementById('llmResult');
        if (div && result) {
            div.innerHTML = `<div class="result-card"><h4>🏥 ADL 评估</h4><pre style="font-size:10px;color:#a0aec0;">${escapeHtml(JSON.stringify(result, null, 2))}</pre></div>`;
        }
    }

    window.requestADLAssessment = function (type) {
        const pid = getSelectedPatientId();
        if (!pid) return;
        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_request_adl_assessment', {
                patient_id: pid,
                assessment_type: type || 'barthel',
            });
        }
    };

    window.assessADL = async function (type) {
        const pid = getSelectedPatientId();
        if (!pid) return;
        try {
            const data = await apiCall('/api/rehab/adl_assessment', 'POST', {
                patient_id: pid,
                assessment_type: type || 'barthel',
            });
            handleADLAssessmentResult(data);
        } catch (e) { console.error('ADL 评估失败:', e); }
    };

    // ======================================================================
    // Feature 7: Trend Analysis — Socket.IO handlers + API
    // ======================================================================

    function handleTrendAnalysisResult(result) {
        console.log('[Rehab] 趋势分析结果:', result);
        const div = document.getElementById('llmResult');
        if (div && result) {
            div.innerHTML = `<div class="result-card"><h4>📈 趋势分析</h4><pre style="font-size:10px;color:#a0aec0;">${escapeHtml(JSON.stringify(result, null, 2))}</pre></div>`;
        }
    }

    window.requestTrendAnalysis = function (metric) {
        const pid = getSelectedPatientId();
        if (!pid) return;
        if (state.rehabSocket && state.rehabSocket.connected) {
            state.rehabSocket.emit('rehab_request_trend_analysis', {
                patient_id: pid,
                metric: metric || 'all',
            });
        }
    };

    window.getTrendAnalysis = async function (metric) {
        const pid = getSelectedPatientId();
        if (!pid) return;
        try {
            const data = await apiCall('/api/rehab/trend_analysis/' + pid + (metric ? '?metric=' + metric : ''));
            handleTrendAnalysisResult(data);
        } catch (e) { console.error('趋势分析失败:', e); }
    };

    // ======================================================================
    // Feature 8: Gait Phase & Detailed Analysis
    // ======================================================================

    function handleGaitPhaseUpdate(data) {
        const indicator = document.getElementById('gaitPhaseDisplay');
        if (indicator) {
            const phase = data.gait_phase || 'unknown';
            indicator.innerHTML = `<span class="gait-phase-badge ${phase}">${phase}</span>`;
        }
    }

    function handleGaitCycleComplete(data) {
        console.log('[Rehab] 步态周期完成:', data.cycle_count || 0);
    }

    window.getDetailedGaitAnalysis = async function () {
        const pid = getSelectedPatientId();
        if (!pid) return;
        try {
            const data = await apiCall('/api/rehab/gait_analysis/' + pid);
            renderLLMResult(data, '步态分析详情');
        } catch (e) { console.error('步态分析失败:', e); }
    };

    // ======================================================================
    // Feature 9: Report Export
    // ======================================================================

    function handleReportGenerationStarted(data) {
        console.log('[Rehab] 报告生成开始:', data.format);
    }

    function handleReportGenerationComplete(data) {
        console.log('[Rehab] 报告生成完成:', data.format);
        if (data.download_url) {
            window.open(data.download_url, '_blank');
        }
    }

    window.exportReport = async function (format) {
        const pid = getSelectedPatientId();
        if (!pid) return;
        const fmt = format || 'json';
        try {
            if (fmt === 'json') {
                const data = await apiCall('/api/rehab/export_report/' + pid + '?format=json');
                const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'rehab_report_' + pid + '_' + new Date().toISOString().slice(0, 10) + '.json';
                a.click();
                URL.revokeObjectURL(url);
            } else if (fmt === 'csv') {
                const data = await apiCall('/api/rehab/export_report/' + pid + '?format=csv');
                const blob = new Blob([data.csv_data || JSON.stringify(data)], { type: 'text/csv' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'rehab_data_' + pid + '_' + new Date().toISOString().slice(0, 10) + '.csv';
                a.click();
                URL.revokeObjectURL(url);
            } else if (fmt === 'pdf') {
                window.print();
            }
        } catch (e) { console.error('导出报告失败:', e); }
    };

    // ======================================================================
    // Feature 10: Posture Alert History Display
    // ======================================================================

    function renderPostureAlertHistory(data) {
        if (!data.alerts || !data.alerts.length) return;
        state.postureAlerts = data.alerts;
        renderPostureAlerts();
    }

    function renderFallAlertHistory(data) {
        if (!data.events || !data.events.length) return;
        console.log('[Rehab] 跌倒事件历史:', data.events.length, '条');
    }

    function handlePreFallWarning(event) {
        console.warn('[Rehab] 跌倒预警:', event.message);
        const feed = document.getElementById('postureAlertFeed');
        if (feed) {
            const warning = `<div class="alert-item warning" style="animation:pulse 0.5s infinite;">⚠ 跌倒预警: ${escapeHtml(event.message || '')}</div>`;
            feed.insertAdjacentHTML('afterbegin', warning);
        }
    }

    // ======================================================================
    // UI Event Binding (continued)

    function bindUIEvents() {
        // 关节按钮
        document.querySelectorAll('.joint-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.joint-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                state.selectedJoint = btn.dataset.joint;
                state.selectedSide = btn.dataset.side;
                console.log('[Rehab] 选中关节:', state.selectedJoint, state.selectedSide);
            });
        });

        // 平面选择器
        document.getElementById('planeSelect').addEventListener('change', (e) => {
            state.selectedPlane = e.target.value;
        });

        // 患者选择器变化时加载历史
        document.getElementById('patientSelect').addEventListener('change', (e) => {
            state.patientId = e.target.value;
            // ★ Clear local ring buffer when switching patients
            state._localHistory = null;
            state._localTimestamps = [];
            if (state.patientId) {
                loadMeasurementHistory(state.patientId);
                loadBaseline();
            }
        });

        // 周期性更新测量显示
        setInterval(function () {
            if (state.webcamActive && state.latestKeypoints) {
                updateMeasurementDisplay();
                _updateLiveChartDelta();   // ★ live chart refresh
            }
        }, 1000);
    }

    // ======================================================================
    // 工具函数
    // ======================================================================

    function escapeHtml(str) {
        if (!str) return '';
        const div = document.createElement('div');
        div.textContent = String(str);
        return div.innerHTML;
    }

    // ======================================================================
    // 初始化
    // ======================================================================

    document.addEventListener('DOMContentLoaded', async () => {
        try {
            initThreeJS();
            await initMediaPipe();
            // Feature 4: Try loading MoveNet for multi-person mode
            try {
                await initMoveNet();
            } catch (e) {
                console.warn('[Rehab] MoveNet 不可用，使用 MediaPipe 单模式:', e);
            }
            loadPatients();
            loadExerciseTemplates();
            bindUIEvents();
            connectRehabSocket();
            console.log('[Rehab] 外骨骼三维评定系统初始化完成 (MoveNet: ' + state.moveNetReady + ', MediaPipe: ' + state.mediaPipeReady + ')');
        } catch (e) {
            console.error('[Rehab] 初始化失败:', e);
            document.getElementById('loadingText').textContent =
                I18N.t('common.error') + ': ' + (e.message || 'unknown error');
            document.getElementById('loadingOverlay').style.background = 'rgba(229, 62, 62, 0.15)';
        }
    });

})();
