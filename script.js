// ============================================================
//  SMART WEED REMOVAL SYSTEM — Browser JavaScript
//  Algorithm: Rule-Based CV  HSV + ExG + Contours + Area Rule
// ============================================================

'use strict';

// ── State ────────────────────────────────────────────────────
let cvReady = false;
let srcMat = null;          // Full resolution source Mat
let simScrollY = 0;         // Simulation scroll position
let simSpeed = 2;
let appMode = 'simulation'; // 'simulation' | 'live' | 'static'

// Machine state machine
const MS = { IDLE:'IDLE', SCANNING:'SCANNING', DETECTED:'DETECTED', MOVING:'MOVING', PLUCKING:'PLUCKING', REMOVED:'REMOVED' };
let machineState = MS.IDLE;
let targetWeed = null;      // { x, y, w, h }
let armPos = { x: 0, y: 0 };
let armTarget = { x: 0, y: 0 };
let pluckTimer = 0;
let weedsRemoved = 0;
let totalWeedsDetected = 0;
let totalCropsDetected = 0;
let weedIndexCounter = 0;
let animFrameId = null;
let webcamStream = null;

// ── DOM Cache ────────────────────────────────────────────────
const canvas       = document.getElementById('canvas-field');
const ctx          = canvas.getContext('2d');
const imgSrc       = document.getElementById('img-source');
const webcamSrc    = document.getElementById('webcam-source');
const logEl        = document.getElementById('action-log');
const cvLoading    = document.getElementById('cv-loading');
const cvLoadText   = document.getElementById('cv-loading-text');

// Mini canvases
const miniHSV   = document.getElementById('mini-hsv');
const miniClean = document.getElementById('mini-clean');
const miniWeed  = document.getElementById('mini-weed');
const miniCrop  = document.getElementById('mini-crop');

// ── Sliders ──────────────────────────────────────────────────
const sliderMeta = [
    ['area_threshold','val-area'],['exg_threshold','val-exg'],
    ['hsv_h_min','val-hmin'],['hsv_h_max','val-hmax'],
    ['hsv_s_min','val-smin'],['hsv_s_max','val-smax'],
    ['hsv_v_min','val-vmin'],['hsv_v_max','val-vmax'],
    ['morph_open','val-mopen'],['morph_close','val-mclose'],
    ['sim_speed','val-speed'],
];
sliderMeta.forEach(([id, vid]) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('input', e => {
        document.getElementById(vid).textContent = e.target.value;
        if (id === 'sim_speed') simSpeed = parseInt(e.target.value);
    });
});

document.getElementById('image-upload').addEventListener('change', e => {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    imgSrc.onload = () => { loadMatFromImage(imgSrc); };
    imgSrc.src = url;
});

// ── OpenCV Init ──────────────────────────────────────────────
function onOpenCvReady() {
    cvReady = true;
    cvLoading.style.opacity = '0';
    setTimeout(() => cvLoading.style.display = 'none', 600);
    log('OpenCV.js ready. Loading sample image...', 'green');
    imgSrc.onload = () => { loadMatFromImage(imgSrc); startSimulation(); };
    imgSrc.onerror = () => { log('Sample image not found. Upload your own in Static mode.', 'red'); startSimulation(); };
    imgSrc.src = 'data/sample_images/sample1.jpg';
}

if (typeof cv !== 'undefined' && cv.imread) {
    onOpenCvReady();
} else {
    const t = setInterval(() => {
        if (typeof cv !== 'undefined' && cv.imread) { clearInterval(t); onOpenCvReady(); }
    }, 150);
}

function loadMatFromImage(imgEl) {
    if (!cvReady || imgEl.naturalWidth === 0) return;
    if (srcMat) { srcMat.delete(); srcMat = null; }
    let raw = cv.imread(imgEl);
    const MAX = 1280;
    if (raw.cols > MAX) {
        const sc = MAX / raw.cols;
        const dst = new cv.Mat();
        cv.resize(raw, dst, new cv.Size(Math.round(raw.cols*sc), Math.round(raw.rows*sc)), 0, 0, cv.INTER_AREA);
        raw.delete(); srcMat = dst;
    } else {
        srcMat = raw;
    }
    log(`Source image loaded: ${srcMat.cols}×${srcMat.rows}`, 'green');
}

// ── Mode Switching ───────────────────────────────────────────
window.startSimulation = function() {
    appMode = 'simulation';
    stopLive();
    document.getElementById('btn-simulation').classList.add('active');
    document.getElementById('btn-live').classList.remove('active');
    document.getElementById('btn-static').classList.remove('active');
    document.getElementById('static-upload-section').style.display = 'none';
    document.getElementById('hud-mode').textContent = 'SIM';
    document.getElementById('hud-cam').textContent = 'SIM CAM';
    simScrollY = 0;
    resetMachine();
    machineState = MS.SCANNING;
    log('MODE: Simulation started. Machine scanning field...', 'green');
    setStatus('SIMULATION');
    if (animFrameId) cancelAnimationFrame(animFrameId);
    loop();
};

window.startLiveCamera = function() {
    appMode = 'live';
    document.getElementById('btn-live').classList.add('active');
    document.getElementById('btn-simulation').classList.remove('active');
    document.getElementById('btn-static').classList.remove('active');
    document.getElementById('static-upload-section').style.display = 'none';
    document.getElementById('hud-mode').textContent = 'LIVE';
    document.getElementById('hud-cam').textContent = 'WEBCAM';
    resetMachine();
    machineState = MS.SCANNING;
    log('MODE: Opening webcam...', 'yellow');
    setStatus('CONNECTING...');

    navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } })
        .then(stream => {
            webcamStream = stream;
            webcamSrc.srcObject = stream;
            webcamSrc.onloadedmetadata = () => {
                webcamSrc.play();
                log('Webcam connected. Live detection active.', 'green');
                setStatus('LIVE CAMERA');
                if (animFrameId) cancelAnimationFrame(animFrameId);
                loop();
            };
        })
        .catch(err => {
            log(`Webcam error: ${err.message}`, 'red');
            setStatus('CAM FAILED');
        });
};

window.startStatic = function() {
    appMode = 'static';
    stopLive();
    document.getElementById('btn-static').classList.add('active');
    document.getElementById('btn-simulation').classList.remove('active');
    document.getElementById('btn-live').classList.remove('active');
    document.getElementById('static-upload-section').style.display = 'block';
    document.getElementById('hud-mode').textContent = 'STATIC';
    document.getElementById('hud-cam').textContent = 'IMAGE';
    log('MODE: Static analysis. Upload a field image.', 'green');
    setStatus('STATIC MODE');
    if (animFrameId) cancelAnimationFrame(animFrameId);
    if (srcMat) processAndDraw(srcMat);
};

function stopLive() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(t => t.stop());
        webcamStream = null;
    }
}

// ── Main Loop ────────────────────────────────────────────────
function loop() {
    if (appMode === 'static') return;
    if (!cvReady) { animFrameId = requestAnimationFrame(loop); return; }

    let frame = null;

    if (appMode === 'simulation') {
        if (!srcMat) { animFrameId = requestAnimationFrame(loop); return; }
        const imgH = srcMat.rows, imgW = srcMat.cols;
        const cropH = Math.min(720, imgH);
        // Only scroll when scanning (not locked on a weed)
        if (machineState === MS.SCANNING) {
            simScrollY = (simScrollY + simSpeed) % Math.max(1, imgH - cropH);
        }
        const roi = new cv.Rect(0, simScrollY, imgW, cropH);
        frame = srcMat.roi(roi);
    } else if (appMode === 'live') {
        if (!webcamSrc.readyState || webcamSrc.readyState < 2) {
            animFrameId = requestAnimationFrame(loop); return;
        }
        // Draw webcam to offscreen canvas then read
        const offscreen = document.createElement('canvas');
        offscreen.width = webcamSrc.videoWidth;
        offscreen.height = webcamSrc.videoHeight;
        offscreen.getContext('2d').drawImage(webcamSrc, 0, 0);
        frame = cv.imread(offscreen);
    }

    if (!frame || frame.empty()) { animFrameId = requestAnimationFrame(loop); return; }

    const result = processAndDraw(frame);

    // Machine state logic
    runMachineLogic(result, frame);

    frame.delete();

    animFrameId = requestAnimationFrame(loop);
}

// ── Core CV Pipeline ─────────────────────────────────────────
function getParams() {
    const g = id => parseInt(document.getElementById(id).value);
    return {
        area: g('area_threshold'), exg: g('exg_threshold'),
        hMin: g('hsv_h_min'), hMax: g('hsv_h_max'),
        sMin: g('hsv_s_min'), sMax: g('hsv_s_max'),
        vMin: g('hsv_v_min'), vMax: g('hsv_v_max'),
        mOpen: g('morph_open'), mClose: g('morph_close'),
    };
}

// Flash pipeline step
function pipeFlash(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.add('running');
    setTimeout(() => el.classList.remove('running'), 300);
}

function processAndDraw(frameMat) {
    const p = getParams();
    const h = frameMat.rows, w = frameMat.cols;

    let blurred = new cv.Mat();
    cv.GaussianBlur(frameMat, blurred, new cv.Size(5,5), 0, 0, cv.BORDER_DEFAULT);

    // 1. HSV
    pipeFlash('pipe-hsv');
    let hsv = new cv.Mat();
    cv.cvtColor(blurred, hsv, cv.COLOR_RGBA2RGB);
    let hsvImg = new cv.Mat();
    cv.cvtColor(hsv, hsvImg, cv.COLOR_RGB2HSV);
    let lo = new cv.Mat(h, w, hsvImg.type(), [p.hMin, p.sMin, p.vMin, 0]);
    let hi = new cv.Mat(h, w, hsvImg.type(), [p.hMax, p.sMax, p.vMax, 255]);
    let hsvMask = new cv.Mat();
    cv.inRange(hsvImg, lo, hi, hsvMask);

    // 2. ExG
    pipeFlash('pipe-exg');
    let rgb = new cv.MatVector();
    cv.split(blurred, rgb);
    let bCh = rgb.get(0), gCh = rgb.get(1), rCh = rgb.get(2);
    let g2 = new cv.Mat(), rb = new cv.Mat(), exgMat = new cv.Mat(), exgMask = new cv.Mat();
    cv.addWeighted(gCh, 2.0, gCh, 0.0, 0.0, g2);
    cv.addWeighted(rCh, 1.0, bCh, 1.0, 0.0, rb);
    cv.subtract(g2, rb, exgMat);

    // 3. Threshold
    pipeFlash('pipe-thresh');
    cv.threshold(exgMat, exgMask, p.exg, 255, cv.THRESH_BINARY);
    let combined = new cv.Mat();
    cv.bitwise_and(hsvMask, exgMask, combined);

    // 4. Morphology
    pipeFlash('pipe-morph');
    let cleanMask = new cv.Mat(); combined.copyTo(cleanMask);
    if (p.mOpen > 0) {
        let k = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(p.mOpen, p.mOpen));
        cv.morphologyEx(cleanMask, cleanMask, cv.MORPH_OPEN, k); k.delete();
    }
    if (p.mClose > 0) {
        let k = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(p.mClose, p.mClose));
        cv.morphologyEx(cleanMask, cleanMask, cv.MORPH_CLOSE, k); k.delete();
    }

    // 5. Contours
    pipeFlash('pipe-contour');
    let contours = new cv.MatVector(), hier = new cv.Mat();
    cv.findContours(cleanMask, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    // 6. Classify
    pipeFlash('pipe-classify');
    const weeds = [], crops = [];
    for (let i = 0; i < contours.size(); i++) {
        const cnt = contours.get(i);
        const area = cv.contourArea(cnt);
        if (area < 10) { cnt.delete(); continue; }
        const r = cv.boundingRect(cnt);
        if (area > p.area) crops.push({ r, area });
        else weeds.push({ r, area });
        cnt.delete();
    }

    // 7. Draw to main canvas
    pipeFlash('pipe-target');
    canvas.width = w;
    canvas.height = h;

    // Draw base frame
    cv.imshow(canvas, frameMat);

    // Draw crop overlays (blue)
    ctx.save();
    crops.forEach(c => {
        ctx.strokeStyle = 'rgba(0,150,255,0.9)';
        ctx.lineWidth = 2;
        ctx.fillStyle = 'rgba(0,150,255,0.15)';
        ctx.fillRect(c.r.x, c.r.y, c.r.width, c.r.height);
        ctx.strokeRect(c.r.x, c.r.y, c.r.width, c.r.height);
    });

    // Draw weed bounding boxes (red)
    weeds.forEach((weed, idx) => {
        ctx.strokeStyle = '#ff4c4c';
        ctx.lineWidth = 2;
        ctx.fillStyle = 'rgba(255,76,76,0.12)';
        ctx.fillRect(weed.r.x, weed.r.y, weed.r.width, weed.r.height);
        ctx.strokeRect(weed.r.x, weed.r.y, weed.r.width, weed.r.height);
        // Label
        ctx.fillStyle = '#ff4c4c';
        ctx.font = 'bold 11px JetBrains Mono, monospace';
        ctx.fillText(`WEED #${idx+1}`, weed.r.x + 3, weed.r.y - 5);
        // Corner ticks
        drawCornerTicks(ctx, weed.r, '#ff4c4c');
    });
    ctx.restore();

    // Draw robotic arm if active
    drawArm(w, h, weeds);

    // Update mini pipeline views
    updateMini(miniHSV, hsvMask);
    updateMini(miniClean, cleanMask);

    // Build weed-only mask
    let weedMaskDraw = cv.Mat.zeros(h, w, cv.CV_8UC1);
    let cropMaskDraw = cv.Mat.zeros(h, w, cv.CV_8UC1);
    contours.delete(); // re-find just for masks
    let conts2 = new cv.MatVector(), hier2 = new cv.Mat();
    cv.findContours(cleanMask, conts2, hier2, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < conts2.size(); i++) {
        const cnt = conts2.get(i);
        const area = cv.contourArea(cnt);
        if (area < 10) { cnt.delete(); continue; }
        if (area > p.area) cv.drawContours(cropMaskDraw, conts2, i, new cv.Scalar(255), cv.FILLED);
        else cv.drawContours(weedMaskDraw, conts2, i, new cv.Scalar(255), cv.FILLED);
        cnt.delete();
    }
    updateMini(miniWeed, weedMaskDraw);
    updateMini(miniCrop, cropMaskDraw);

    // Update live stats
    totalCropsDetected = crops.length;
    totalWeedsDetected = weeds.length;
    document.getElementById('stat-crops').textContent = totalCropsDetected;
    document.getElementById('stat-weeds').textContent = totalWeedsDetected;
    document.getElementById('stat-removed').textContent = weedsRemoved;
    const totalPx = crops.reduce((a, c) => a + c.area, 0) + weeds.reduce((a, w) => a + w.area, 0);
    const cropPx = crops.reduce((a, c) => a + c.area, 0);
    const cov = totalPx > 0 ? ((cropPx / (w * h)) * 100).toFixed(1) : '0.0';
    document.getElementById('stat-coverage').textContent = cov + '%';

    // Weed alert HUD
    const alert = document.getElementById('hud-weed-alert');
    alert.style.display = weeds.length > 0 ? 'inline' : 'none';
    document.getElementById('hud-pos').textContent = `ARM: (${Math.round(armPos.x)}, ${Math.round(armPos.y)})`;

    // Cleanup
    blurred.delete(); hsv.delete(); hsvImg.delete(); lo.delete(); hi.delete(); hsvMask.delete();
    rgb.delete(); bCh.delete(); gCh.delete(); rCh.delete();
    g2.delete(); rb.delete(); exgMat.delete(); exgMask.delete();
    combined.delete(); cleanMask.delete(); hier.delete();
    weedMaskDraw.delete(); cropMaskDraw.delete(); conts2.delete(); hier2.delete();

    return { weeds, crops, w, h };
}

function drawCornerTicks(ctx, r, col) {
    const L = 8, lw = 2;
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw;
    // TL
    ctx.beginPath(); ctx.moveTo(r.x, r.y+L); ctx.lineTo(r.x, r.y); ctx.lineTo(r.x+L, r.y); ctx.stroke();
    // TR
    ctx.beginPath(); ctx.moveTo(r.x+r.width-L, r.y); ctx.lineTo(r.x+r.width, r.y); ctx.lineTo(r.x+r.width, r.y+L); ctx.stroke();
    // BL
    ctx.beginPath(); ctx.moveTo(r.x, r.y+r.height-L); ctx.lineTo(r.x, r.y+r.height); ctx.lineTo(r.x+L, r.y+r.height); ctx.stroke();
    // BR
    ctx.beginPath(); ctx.moveTo(r.x+r.width-L, r.y+r.height); ctx.lineTo(r.x+r.width, r.y+r.height); ctx.lineTo(r.x+r.width, r.y+r.height-L); ctx.stroke();
    ctx.restore();
}

function updateMini(miniCanvas, mat) {
    if (mat.empty()) return;
    // Draw at full res, canvas CSS clips it
    const tmp = document.createElement('canvas');
    cv.imshow(tmp, mat);
    const mctx = miniCanvas.getContext('2d');
    miniCanvas.width = 160; miniCanvas.height = Math.round(mat.rows * 160 / mat.cols) || 80;
    mctx.drawImage(tmp, 0, 0, miniCanvas.width, miniCanvas.height);
}

// ── Arm Drawing ──────────────────────────────────────────────
function drawArm(w, h, weeds) {
    if (machineState === MS.SCANNING || machineState === MS.IDLE) {
        // Draw a small idle robot at bottom center
        drawRobotBody(ctx, w/2, h - 10, false);
        return;
    }

    // Draw the arm line from machine base to arm tip
    ctx.save();
    ctx.strokeStyle = 'rgba(200,200,200,0.8)';
    ctx.lineWidth = 5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(w/2, h - 10);
    ctx.lineTo(armPos.x, armPos.y);
    ctx.stroke();

    // Draw a joint circle midpoint
    const jx = (w/2 + armPos.x) / 2, jy = (h-10 + armPos.y) / 2;
    ctx.fillStyle = '#aaa';
    ctx.beginPath(); ctx.arc(jx, jy, 5, 0, Math.PI*2); ctx.fill();

    // Draw machine base
    drawRobotBody(ctx, w/2, h - 10, true);

    // Draw end effector
    const isPlucking = machineState === MS.PLUCKING;
    ctx.fillStyle = isPlucking ? '#f5c842' : '#4fc3f7';
    ctx.beginPath(); ctx.arc(armPos.x, armPos.y, isPlucking ? 10 : 7, 0, Math.PI*2); ctx.fill();

    if (isPlucking) {
        // Pluck animation: radiate circles
        ctx.strokeStyle = 'rgba(245,200,66,0.5)';
        ctx.lineWidth = 2;
        const r = 15 + (pluckTimer % 10) * 2;
        ctx.beginPath(); ctx.arc(armPos.x, armPos.y, r, 0, Math.PI*2); ctx.stroke();

        ctx.fillStyle = '#f5c842';
        ctx.font = 'bold 12px JetBrains Mono';
        ctx.fillText('PLUCKING', armPos.x + 14, armPos.y - 6);
    }

    if (machineState === MS.REMOVED) {
        ctx.fillStyle = 'rgba(79,195,247,0.8)';
        ctx.font = 'bold 13px JetBrains Mono';
        ctx.fillText('✓ REMOVED', armPos.x + 12, armPos.y - 6);
    }

    // Draw target crosshair
    if (targetWeed) {
        const tx = targetWeed.x + targetWeed.w/2, ty = targetWeed.y + targetWeed.h/2;
        ctx.strokeStyle = 'rgba(245,200,66,0.8)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4,4]);
        ctx.beginPath(); ctx.moveTo(tx-16, ty); ctx.lineTo(tx+16, ty); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(tx, ty-16); ctx.lineTo(tx, ty+16); ctx.stroke();
        ctx.setLineDash([]);
    }
    ctx.restore();
}

function drawRobotBody(ctx, x, y, active) {
    ctx.save();
    ctx.fillStyle = active ? '#3ddc84' : '#555';
    const bw = 28, bh = 14;
    ctx.beginPath();
    ctx.roundRect(x-bw/2, y-bh, bw, bh, 4);
    ctx.fill();
    // Wheel suggestion
    ctx.fillStyle = '#111';
    ctx.beginPath(); ctx.ellipse(x-10, y, 5, 3, 0, 0, Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(x+10, y, 5, 3, 0, 0, Math.PI*2); ctx.fill();
    ctx.restore();
}

// ── Machine Logic ────────────────────────────────────────────
function runMachineLogic(result, frame) {
    const { weeds, w, h } = result;

    setSteps(machineState);

    if (machineState === MS.SCANNING) {
        document.getElementById('sc-action').textContent = 'SCANNING FIELD';
        document.getElementById('sc-action').className = 'sc-value green';
        document.getElementById('sc-detection').textContent = 'SEARCHING';

        if (weeds.length > 0 && appMode !== 'static') {
            // Lock onto the first detected weed
            const w0 = weeds[0].r;
            targetWeed = { x: w0.x, y: w0.y, w: w0.width, h: w0.height };
            armTarget = { x: w0.x + w0.width/2, y: w0.y + w0.height/2 };
            armPos = { x: w/2, y: h - 10 };
            weedIndexCounter++;
            machineState = MS.DETECTED;
            document.getElementById('sc-target').textContent = `WEED #${weedIndexCounter}`;
            document.getElementById('hud-target').textContent = `TARGET: WEED #${weedIndexCounter}`;
            log(`⚡ Weed #${weedIndexCounter} detected at (${Math.round(armTarget.x)}, ${Math.round(armTarget.y)})`, 'red');
        } else {
            armPos = { x: w/2, y: h - 10 };
        }
    }
    else if (machineState === MS.DETECTED) {
        machineState = MS.MOVING;
        document.getElementById('sc-action').textContent = 'MOVING TO TARGET';
        document.getElementById('sc-action').className = 'sc-value yellow';
        log(`🦾 Arm moving to target...`, 'yellow');
    }
    else if (machineState === MS.MOVING) {
        const dx = armTarget.x - armPos.x;
        const dy = armTarget.y - armPos.y;
        const dist = Math.sqrt(dx*dx + dy*dy);
        const speed = 8;
        if (dist < speed) {
            armPos = { ...armTarget };
            machineState = MS.PLUCKING;
            pluckTimer = 40;
            document.getElementById('sc-action').textContent = 'PLUCKING WEED';
            document.getElementById('sc-action').className = 'sc-value red';
            log(`✂️ Plucking weed #${weedIndexCounter}...`, 'yellow');
        } else {
            armPos.x += (dx/dist) * speed;
            armPos.y += (dy/dist) * speed;
        }
    }
    else if (machineState === MS.PLUCKING) {
        pluckTimer--;
        if (pluckTimer <= 0) {
            weedsRemoved++;
            machineState = MS.REMOVED;
            document.getElementById('stat-removed').textContent = weedsRemoved;
            document.getElementById('sc-action').textContent = 'WEED REMOVED ✓';
            document.getElementById('sc-action').className = 'sc-value blue';
            log(`✅ Weed #${weedIndexCounter} successfully removed.`, 'blue');
        }
    }
    else if (machineState === MS.REMOVED) {
        targetWeed = null;
        setTimeout(() => {
            machineState = MS.SCANNING;
            document.getElementById('sc-detection').textContent = 'SEARCHING';
            document.getElementById('sc-target').textContent = '–';
            document.getElementById('hud-target').textContent = 'TARGET: –';
            log('🔄 Resuming scan...', 'green');
        }, 800);
    }
}

function setSteps(state) {
    const steps = ['scan','detect','move','pluck','done'];
    const stateMap = {
        [MS.IDLE]: -1,
        [MS.SCANNING]: 0,
        [MS.DETECTED]: 1,
        [MS.MOVING]: 2,
        [MS.PLUCKING]: 3,
        [MS.REMOVED]: 4,
    };
    const cur = stateMap[state] ?? 0;
    steps.forEach((s, i) => {
        const el = document.getElementById(`mstep-${s}`);
        if (!el) return;
        el.className = 'mstep';
        if (i < cur) el.classList.add('active');
        else if (i === cur) el.classList.add('current');
    });
}

function resetMachine() {
    machineState = MS.IDLE;
    targetWeed = null;
    armPos = { x: 0, y: 0 };
    pluckTimer = 0;
    simScrollY = 0;
}

// ── Logging ──────────────────────────────────────────────────
function log(msg, cls='') {
    const line = document.createElement('div');
    line.className = 'log-line' + (cls ? ' '+cls : '');
    const ts = new Date().toLocaleTimeString('en', {hour12:false});
    line.textContent = `[${ts}] ${msg}`;
    logEl.appendChild(line);
    logEl.scrollTop = logEl.scrollHeight;
    // Keep log manageable
    while (logEl.children.length > 30) logEl.removeChild(logEl.firstChild);
}

function setStatus(text) {
    document.getElementById('status-label').textContent = text;
}

// ── Start ────────────────────────────────────────────────────
// Default mode is simulation, which will start once OpenCV is ready
