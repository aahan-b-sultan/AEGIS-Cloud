/* AEGIS dashboard controller: authenticated API access, range-Doppler playback,
   calibrated classification, telemetry, history, feedback and reporting. */

const TOKEN_KEY = 'aegis_token';
const EXPIRY_KEY = 'aegis_expires_at';
const SESSION_KEY = 'aegis_session_id';
const API = '/api/v1';

const CLASS_META = {
    car: { label: 'Car', color: '#f59e0b', note: 'VEHICLE' },
    truck: { label: 'Truck', color: '#94a3b8', note: 'HEAVY VEHICLE' },
    cyclist: { label: 'Cyclist', color: '#a3e635', note: 'VULNERABLE ROAD USER' },
    human: { label: 'Human', color: '#45e3ff', note: 'NEUTRAL' },
    drone: { label: 'Drone', color: '#ff7582', note: 'THREAT' },
    bird: { label: 'Bird', color: '#c084fc', note: 'AERIAL CLUTTER' },
    uncertain: { label: 'Uncertain', color: '#fbbf24', note: 'ABSTAIN' },
};
let MODEL_CLASSES = Object.keys(CLASS_META).filter((name) => name !== 'uncertain');

const RANGE_BINS = 11;
const DOPPLER_BINS = 61;
const RANGE_RESOLUTION_M = 9.658 / RANGE_BINS;
const DOPPLER_RESOLUTION_KMH = 20 / DOPPLER_BINS;

const RANGE_CENTERS = Array.from(
    { length: RANGE_BINS },
    (_, index) => Number(((index + 0.5) * RANGE_RESOLUTION_M).toFixed(3)),
);
const DOPPLER_CENTERS = Array.from(
    { length: DOPPLER_BINS },
    (_, index) => Number(((index - (DOPPLER_BINS - 1) / 2) * DOPPLER_RESOLUTION_KMH).toFixed(3)),
);

const PLOT_CONFIG = { displayModeBar: false, responsive: true };
const AXIS_STYLE = {
    gridcolor: '#1e293b',
    zerolinecolor: '#475569',
    linecolor: '#334155',
    tickfont: { color: '#94a3b8', size: 10 },
    titlefont: { color: '#cbd5e1', size: 11 },
};

let isScanning = false;
let scanTimeout = null;
let sessionActive = false;
let lastLogLabel = null;
let lastLogAt = 0;
let lastScanState = null;
let mixedActive = false;
let mixedSegmentCount = 0;
let mixedRequestToken = 0;
let mixedLoadPromise = null;
let sessionGeneration = 0;
let scanRequestSeq = 0;
let frameIntervalMs = 400;
let lastFrameAt = 0;

/* ------------------------------------------------------------------ auth */

function getToken() {
    return localStorage.getItem(TOKEN_KEY);
}

function getSessionId() {
    try {
        let id = sessionStorage.getItem(SESSION_KEY);
        if (!id) {
            id = (window.crypto?.randomUUID?.()) ||
                `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
            sessionStorage.setItem(SESSION_KEY, id);
        }
        return id;
    } catch (error) {
        return `sess-${Date.now()}`;
    }
}

function handleAuthFailure() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(EXPIRY_KEY);
    if (!window.location.pathname.startsWith('/login')) {
        window.location.href = '/login?expired=1';
    }
}

function assertSession() {
    const token = getToken();
    if (!token) {
        window.location.href = '/login';
        return false;
    }
    const expiry = Number(localStorage.getItem(EXPIRY_KEY) || 0);
    if (expiry && Date.now() > expiry) {
        handleAuthFailure();
        return false;
    }
    return true;
}

async function apiFetch(path, options = {}) {
    const { raw = false, ...init } = options;
    const headers = new Headers(init.headers || {});
    headers.set('Authorization', `Bearer ${getToken()}`);
    headers.set('X-Session-ID', getSessionId());
    if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
        headers.set('Content-Type', 'application/json');
    }
    const response = await fetch(path, { ...init, headers });
    if (response.status === 401) {
        handleAuthFailure();
        throw new Error('Session expired. Sign in again.');
    }
    if (!response.ok) {
        let detail = `Request failed (${response.status})`;
        try {
            const payload = await response.json();
            detail = payload.detail || payload.message || detail;
            if (Array.isArray(detail)) {
                detail = detail.map((item) => item.msg || String(item)).join('; ');
            }
        } catch (error) {
            /* keep generic detail */
        }
        const error = new Error(detail);
        error.status = response.status;
        throw error;
    }
    if (raw) return response;
    if (response.status === 204) return null;
    return response.json();
}

/* ------------------------------------------------------------- plot setup */

function emptyHeatmap() {
    return Array.from({ length: RANGE_BINS }, () => Array(DOPPLER_BINS).fill(-125));
}

function heatmapLayout() {
    return {
        paper_bgcolor: '#05080f',
        plot_bgcolor: '#05080f',
        margin: { l: 58, r: 12, t: 10, b: 46 },
        uirevision: 'aegis-heatmap',
        xaxis: {
            ...AXIS_STYLE,
            title: { text: 'Radial velocity (km/h)', font: { color: '#94a3b8', size: 11 } },
            zeroline: true,
            zerolinewidth: 1,
        },
        yaxis: {
            ...AXIS_STYLE,
            title: { text: 'Range (m)', font: { color: '#94a3b8', size: 11 } },
        },
        hoverlabel: {
            bgcolor: '#0f172a',
            bordercolor: '#334155',
            font: { color: '#e2e8f0', family: 'JetBrains Mono, monospace', size: 11 },
        },
    };
}

function heatmapTraces(z, telemetry, rangeOffset = 0) {
    const rangeAxis = RANGE_CENTERS.map(
        (value) => Number((value + rangeOffset).toFixed(3)),
    );
    const traces = [{
        z,
        x: DOPPLER_CENTERS,
        y: rangeAxis,
        type: 'heatmap',
        colorscale: [
            [0.0, '#020617'],
            [0.18, '#0b1f3a'],
            [0.38, '#0e4f6e'],
            [0.58, '#0e7490'],
            [0.76, '#22d3ee'],
            [0.9, '#fbbf24'],
            [1.0, '#fff7ed'],
        ],
        zmin: -135,
        zmax: -65,
        showscale: true,
        colorbar: {
            title: { text: 'dBm', font: { color: '#94a3b8', size: 10 } },
            tickfont: { color: '#94a3b8', size: 9 },
            tickvals: [-130, -110, -90, -70],
            thickness: 10,
            len: 0.92,
            outlinewidth: 0,
        },
        hovertemplate:
            '<b>Range</b> %{y:.2f} m<br>' +
            '<b>Radial velocity</b> %{x:.2f} km/h<br>' +
            '<b>Power</b> %{z:.1f} dBm<extra></extra>',
    }];
    if (telemetry && Number.isFinite(telemetry.range_m) && Number.isFinite(telemetry.radial_velocity_kmh)) {
        traces.push({
            x: [telemetry.radial_velocity_kmh],
            y: [telemetry.range_m],
            type: 'scatter',
            mode: 'markers+text',
            marker: {
                symbol: 'circle-open',
                size: 20,
                color: 'rgba(255,255,255,0)',
                line: { color: '#ffffff', width: 2 },
            },
            text: ['PEAK'],
            textposition: 'top center',
            textfont: { color: '#ffffff', size: 9, family: 'JetBrains Mono, monospace' },
            hoverinfo: 'skip',
            showlegend: false,
        });
    }
    return traces;
}

function profileLayout(xTitle, yTitle) {
    return {
        paper_bgcolor: '#05080f',
        plot_bgcolor: '#05080f',
        margin: { l: 46, r: 8, t: 8, b: 34 },
        uirevision: 'aegis-profile',
        xaxis: {
            ...AXIS_STYLE,
            title: { text: xTitle, font: { color: '#94a3b8', size: 9 } },
            tickfont: { color: '#64748b', size: 8 },
        },
        yaxis: {
            ...AXIS_STYLE,
            title: { text: yTitle, font: { color: '#94a3b8', size: 9 } },
            tickfont: { color: '#64748b', size: 8 },
            range: [-135, -65],
        },
        hoverlabel: {
            bgcolor: '#0f172a',
            bordercolor: '#334155',
            font: { color: '#e2e8f0', family: 'JetBrains Mono, monospace', size: 10 },
        },
    };
}

function initialisePlots() {
    Plotly.newPlot(
        'radar-heatmap',
        heatmapTraces(emptyHeatmap(), null),
        heatmapLayout(),
        PLOT_CONFIG,
    );
    Plotly.newPlot(
        'range-profile',
        [{
            x: RANGE_CENTERS,
            y: Array(RANGE_BINS).fill(-125),
            type: 'bar',
            marker: { color: '#0e7490' },
            hovertemplate: '%{y:.1f} dBm<extra></extra>',
        }],
        profileLayout('Range (m)', 'Mean power (dBm)'),
        PLOT_CONFIG,
    );
    Plotly.newPlot(
        'doppler-profile',
        [{
            x: DOPPLER_CENTERS,
            y: Array(DOPPLER_BINS).fill(-125),
            type: 'scatter',
            mode: 'lines',
            line: { color: '#22d3ee', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(34,211,238,0.10)',
            hovertemplate: '%{y:.1f} dBm<extra></extra>',
        }],
        profileLayout('Radial velocity (km/h)', 'Mean power (dBm)'),
        PLOT_CONFIG,
    );
}

function watchPlotResize() {
    if (typeof ResizeObserver === 'undefined' || !window.Plotly) return;
    const sizes = new WeakMap();
    const observer = new ResizeObserver((entries) => {
        entries.forEach((entry) => {
            const { width, height } = entry.contentRect;
            if (!width || !height) return;
            const previous = sizes.get(entry.target);
            sizes.set(entry.target, { width, height });
            if (previous &&
                Math.abs(previous.width - width) < 2 &&
                Math.abs(previous.height - height) < 2) {
                return;
            }
            window.Plotly.Plots.resize(entry.target);
        });
    });
    ['radar-heatmap', 'range-profile', 'doppler-profile'].forEach((id) => {
        const element = document.getElementById(id);
        if (element) observer.observe(element);
    });
}

function updatePlots(data) {
    const z = data.heatmap_data;
    const rangeOffset = Number(data.range_offset_m) || 0;
    Plotly.react(
        'radar-heatmap',
        heatmapTraces(z, data.telemetry, rangeOffset),
        heatmapLayout(),
        PLOT_CONFIG,
    );
    const rangeAxis = RANGE_CENTERS.map(
        (value) => Number((value + rangeOffset).toFixed(3)),
    );

    const rangeProfile = z.map((row) => row.reduce((sum, value) => sum + value, 0) / row.length);
    const dopplerProfile = Array.from({ length: DOPPLER_BINS }, (_, column) => {
        let total = 0;
        for (let row = 0; row < RANGE_BINS; row += 1) total += z[row][column];
        return total / RANGE_BINS;
    });

    Plotly.react(
        'range-profile',
        [{
            x: rangeAxis,
            y: rangeProfile,
            type: 'bar',
            marker: { color: '#0e7490' },
            hovertemplate: '%{y:.1f} dBm<extra></extra>',
        }],
        profileLayout('Range (m)', 'Mean power (dBm)'),
        PLOT_CONFIG,
    );
    Plotly.react(
        'doppler-profile',
        [{
            x: DOPPLER_CENTERS,
            y: dopplerProfile,
            type: 'scatter',
            mode: 'lines',
            line: { color: '#22d3ee', width: 1.5 },
            fill: 'tozeroy',
            fillcolor: 'rgba(34,211,238,0.10)',
            hovertemplate: '%{y:.1f} dBm<extra></extra>',
        }],
        profileLayout('Radial velocity (km/h)', 'Mean power (dBm)'),
        PLOT_CONFIG,
    );
}

/* --------------------------------------------------------------- controls */

function setScenarioStatus(message, tone = 'muted') {
    const node = document.getElementById('scenario-status');
    if (!node) return;
    node.textContent = message;
    node.className = 'text-xs leading-relaxed';
    const tones = {
        muted: 'text-slate-500',
        info: 'text-[#45e3ff]',
        success: 'text-emerald-400',
        warn: 'text-amber-300',
        error: 'text-[#ff7582]',
    };
    node.classList.add(...(tones[tone] || tones.muted).split(' '));
}

function setSessionInfo(payload) {
    sessionActive = Boolean(payload && (payload.active || payload.status === 'ready'));
    const source = document.getElementById('session-source');
    const recording = document.getElementById('session-recording');
    const frames = document.getElementById('session-frames');
    if (source) source.textContent = payload?.source ? payload.source.toUpperCase() : '—';
    if (recording) {
        const id = payload?.recording_id || payload?.filename || '—';
        recording.textContent = id;
    }
    if (frames) {
        frames.textContent = payload?.frame_count
            ? `${payload.frame_count.toLocaleString()} frames${payload.segment_count ? ` · ${payload.segment_count} seg` : ''}`
            : '—';
    }
}

function setMixedUi(enabled, detail) {
    mixedActive = Boolean(enabled);
    const toggle = document.getElementById('mixed-toggle');
    if (toggle) toggle.checked = Boolean(enabled);
    const label = document.getElementById('mixed-label');
    if (label) {
        label.textContent = detail || (enabled ? 'LIVE · 6-CLASS MIX' : 'OFF · SINGLE RECORDING');
        label.className = enabled
            ? 'mt-0.5 text-[9px] tracking-wider text-[#c4a7ff]'
            : 'mt-0.5 text-[9px] tracking-wider text-slate-600';
    }
}

function clearMixedFlow() {
    if (!mixedActive) return;
    mixedRequestToken += 1;
    mixedSegmentCount = 0;
    setMixedUi(false);
}

async function toggleMixedFlow(enabled) {
    if (!enabled) {
        const token = ++mixedRequestToken;
        if (isScanning) toggleRadar(false);
        mixedSegmentCount = 0;
        sessionGeneration += 1;
        lastScanState = null;
        setMixedUi(false);
        setScenarioStatus('Mixed flow disabled. Clearing stream session…', 'info');
        addLog('Mixed flow disabled. Clearing mixed stream session.', 'info');
        try {
            if (mixedLoadPromise) await mixedLoadPromise.catch(() => {});
            if (token !== mixedRequestToken) return;
            const data = await apiFetch(`${API}/radar/session/clear`, { method: 'POST' });
            if (token !== mixedRequestToken) return;
            setSessionInfo(data);
            applyEvalMode(data);
            showGroundTruth(null);
            setScenarioStatus('Mixed flow disabled. Select a scenario to resume.', 'info');
        } catch (error) {
            if (token !== mixedRequestToken) return;
            setSessionInfo({ active: false });
            showGroundTruth(null);
            setScenarioStatus(`Mixed flow disabled, session clear failed: ${error.message}`, 'warn');
            addLog(`Session clear failed: ${error.message}`, 'error');
        }
        return;
    }

    const token = ++mixedRequestToken;
    sessionGeneration += 1;
    if (isScanning) toggleRadar(false);
    lastScanState = null;
    showGroundTruth(null);
    setSessionInfo({ active: false });
    setMixedUi(true, 'STITCHING 6-CLASS FLOW…');
    setScenarioStatus('Stitching a long mixed flow from random six-class recordings…', 'info');
    addLog('Sensor: assembling mixed six-class stream from random recordings', 'info');
    const request = apiFetch(`${API}/radar/load-mixed`, { method: 'POST' });
    mixedLoadPromise = request;
    try {
        const data = await request;
        if (token !== mixedRequestToken) return;
        sessionGeneration += 1;
        lastScanState = null;
        mixedSegmentCount = data.segment_count || 0;
        setSessionInfo({
            active: true,
            source: data.source,
            recording_id: data.recording_id,
            frame_count: data.frame_count,
            segment_count: data.segment_count,
            eval_mode: data.eval_mode,
        });
        applyEvalMode(data);
        setMixedUi(true, `LIVE · ${mixedSegmentCount} SEGMENTS`);
        setScenarioStatus(
            `MIXED FLOW · ${Number(data.frame_count).toLocaleString()} frames · ${mixedSegmentCount} shuffled segments · six classes`,
            'success',
        );
        addLog(
            `Sensor: mixed flow locked (${Number(data.frame_count).toLocaleString()} frames, ${mixedSegmentCount} segments across six classes).`,
            'success',
        );
        showGroundTruth(data.eval_mode ? 'mixed' : null);
        toggleRadar(true);
    } catch (error) {
        if (token !== mixedRequestToken) return;
        mixedSegmentCount = 0;
        setMixedUi(false);
        setScenarioStatus(`Mixed flow failed: ${error.message}`, 'error');
        addLog(`Mixed flow failed: ${error.message}`, 'error');
    } finally {
        if (mixedLoadPromise === request) mixedLoadPromise = null;
    }
}

async function loadScenario(type) {
    clearMixedFlow();
    mixedRequestToken += 1;
    sessionGeneration += 1;
    if (isScanning) toggleRadar(false);
    lastScanState = null;
    showGroundTruth(null);
    const generation = sessionGeneration;
    setScenarioStatus(`Requesting ${type} recording…`, 'info');
    addLog(`Sensor: requesting ${type} scenario`, 'info');
    try {
        const data = await apiFetch(`${API}/radar/load-scenario/${type}`, { method: 'POST' });
        if (generation !== sessionGeneration) return;
        setSessionInfo({
            active: true,
            source: data.source,
            recording_id: data.recording_id,
            frame_count: data.frame_count,
            eval_mode: data.eval_mode,
        });
        applyEvalMode(data);
        showGroundTruth(data.eval_mode ? data.scenario_class : null);
        setScenarioStatus(
            `LOCKED · ${data.recording_id} · ${data.frame_count} frames · ${data.nominal_frame_interval_ms} ms cadence`,
            'success',
        );
        addLog(`Sensor: ${type} recording ${data.recording_id} loaded (${data.frame_count} frames)`, 'success');
    } catch (error) {
        if (generation !== sessionGeneration) return;
        setScenarioStatus(`Load failed: ${error.message}`, 'error');
        addLog(`Load failed: ${error.message}`, 'error');
    }
}

async function loadRandom() {
    clearMixedFlow();
    mixedRequestToken += 1;
    sessionGeneration += 1;
    if (isScanning) toggleRadar(false);
    lastScanState = null;
    showGroundTruth(null);
    const generation = sessionGeneration;
    setScenarioStatus('Searching for a blind signal…', 'info');
    addLog('Sensor: blind signal acquisition', 'info');
    try {
        const data = await apiFetch(`${API}/radar/load-random`, { method: 'POST' });
        if (generation !== sessionGeneration) return;
        setSessionInfo({
            active: true,
            source: data.source,
            recording_id: data.recording_id,
            frame_count: data.frame_count,
            eval_mode: data.eval_mode,
        });
        applyEvalMode(data);
        showGroundTruth(data.eval_mode ? data.scenario_class : null);
        setScenarioStatus(
            data.eval_mode && data.scenario_class
                ? `BLIND LOCK · ${data.frame_count} frames · evaluation on`
                : `BLIND LOCK · ${data.frame_count} frames · ground truth hidden`,
            'warn',
        );
        addLog('Sensor: blind signal locked. Classifier-only output.', 'warn');
    } catch (error) {
        if (generation !== sessionGeneration) return;
        setScenarioStatus(`Blind load failed: ${error.message}`, 'error');
        addLog(`Blind load failed: ${error.message}`, 'error');
    }
}

async function uploadFile(file) {
    clearMixedFlow();
    mixedRequestToken += 1;
    sessionGeneration += 1;
    if (isScanning) toggleRadar(false);
    lastScanState = null;
    showGroundTruth(null);
    const generation = sessionGeneration;
    const formData = new FormData();
    formData.append('file', file);
    setScenarioStatus(`Uploading ${file.name}…`, 'info');
    addLog(`Upload: ${file.name}`, 'info');
    try {
        const data = await apiFetch(`${API}/radar/upload`, { method: 'POST', body: formData });
        if (generation !== sessionGeneration) return;
        setSessionInfo({
            active: true,
            source: data.source,
            recording_id: data.filename,
            frame_count: data.frame_count,
            eval_mode: false,
        });
        applyEvalMode(data);
        showGroundTruth(null);
        setScenarioStatus(`EXTERNAL SOURCE · ${file.name}`, 'success');
        addLog(`Upload accepted: ${file.name}`, 'success');
    } catch (error) {
        if (generation !== sessionGeneration) return;
        setScenarioStatus(`Upload failed: ${error.message}`, 'error');
        addLog(`Upload failed: ${error.message}`, 'error');
    }
}

function applyEvalMode(data) {
    if (!data || typeof data.eval_mode === 'undefined' || data.eval_mode === null) return;
    const enabled = Boolean(data.eval_mode);
    const toggle = document.getElementById('eval-toggle');
    if (toggle) toggle.checked = enabled;
    const label = document.getElementById('eval-label');
    if (label) label.textContent = enabled ? 'EVALUATION ON' : 'EVALUATION OFF';
}

function showGroundTruth(label) {
    const row = document.getElementById('ground-truth-row');
    if (!row) return;
    row.classList.remove('hidden');
    const truth = document.getElementById('ground-truth-val');
    const result = document.getElementById('eval-result');
    if (!label) {
        if (truth) truth.textContent = 'HIDDEN';
        if (result) {
            result.textContent = 'OFF';
            result.style.color = '#94a3b8';
        }
        return;
    }
    if (truth) truth.textContent = label.toUpperCase();
    if (!result) return;
    if (label === 'mixed') {
        result.textContent = 'PER-FRAME';
        result.style.color = '#c4a7ff';
        return;
    }
    if (!lastScanState) {
        result.textContent = 'AWAITING SCAN';
        result.style.color = '#94a3b8';
        return;
    }
    const match = lastScanState.target_class === label;
    result.textContent = match ? 'MATCH' : 'MISS';
    result.style.color = match ? '#34d399' : '#ff7582';
}

async function toggleEvalMode(enabled) {
    const generation = sessionGeneration;
    try {
        const data = await apiFetch(`${API}/radar/eval-mode`, {
            method: 'POST',
            body: JSON.stringify({ enabled }),
        });
        if (generation !== sessionGeneration) return;
        applyEvalMode(data);
        const truth = data.eval_mode ? data.scenario_class : null;
        showGroundTruth(truth);
        addLog(
            data.eval_mode
                ? (truth
                    ? `Evaluation mode enabled: ground truth is ${truth.toUpperCase()}.`
                    : 'Evaluation mode enabled: load a labeled scenario to reveal ground truth.')
                : 'Evaluation mode disabled: ground truth hidden.',
            data.eval_mode ? 'warn' : 'info',
        );
    } catch (error) {
        if (generation !== sessionGeneration) return;
        addLog(`Evaluation toggle failed: ${error.message}`, 'error');
        const toggle = document.getElementById('eval-toggle');
        if (toggle) toggle.checked = !enabled;
    }
}

async function resetSession() {
    sessionGeneration += 1;
    if (isScanning) toggleRadar(false);
    lastScanState = null;
    const generation = sessionGeneration;
    try {
        const data = await apiFetch(`${API}/radar/reset`, { method: 'POST' });
        if (generation !== sessionGeneration) return;
        setSessionInfo({
            active: true,
            source: data.source,
            recording_id: data.recording_id,
            frame_count: data.frame_count,
            segment_count: data.segment_count,
            eval_mode: data.eval_mode,
        });
        applyEvalMode(data);
        showGroundTruth(data.eval_mode ? data.scenario_class : null);
        if (data.source === 'mixed') {
            setMixedUi(true, `ARMED · ${data.segment_count} SEGMENTS`);
            setScenarioStatus('Mixed flow reset to frame 0. Initiate scan to replay.', 'info');
        }
        addLog('Playback cursor reset to frame 0.', 'info');
    } catch (error) {
        addLog(`Reset failed: ${error.message}`, 'error');
    }
}

function toggleRadar(active) {
    if (active && isScanning) return;
    if (scanTimeout) clearTimeout(scanTimeout);
    scanTimeout = null;
    scanRequestSeq += 1;

    if (active && !sessionActive) {
        setScenarioStatus('Load a scenario or upload a CSV before scanning.', 'error');
        addLog('Scan refused: no active playback session.', 'error');
        return;
    }

    isScanning = active;
    const startButton = document.getElementById('btn-start');
    const stopButton = document.getElementById('btn-stop');
    if (startButton) startButton.disabled = active;
    if (stopButton) stopButton.disabled = !active;

    if (active) {
        addLog('Scan loop started.', 'success');
        lastFrameAt = 0;
        if (mixedActive) setMixedUi(true, `LIVE · ${mixedSegmentCount} SEGMENTS`);
        fetchFrame();
    } else {
        addLog('Scan loop halted.', 'info');
        if (mixedActive) setMixedUi(true, `PAUSED · ${mixedSegmentCount} SEGMENTS`);
        const status = document.getElementById('scan-state');
        if (status) {
            status.textContent = 'STANDBY';
            status.className = 'text-[10px] tracking-widest text-slate-500';
        }
    }
}

async function fetchFrame() {
    if (!isScanning) return;
    const generation = sessionGeneration;
    const requestId = ++scanRequestSeq;
    const started = performance.now();
    try {
        const data = await apiFetch(`${API}/radar/scan`);
        if (!isScanning || generation !== sessionGeneration || requestId !== scanRequestSeq) return;
        updateDashboard(data);
        updatePlots(data);
        const now = performance.now();
        const roundTrip = now - started;
        const latency = document.getElementById('latency-val');
        const inference = document.getElementById('inference-val');
        const fps = document.getElementById('fps-val');
        if (latency) latency.textContent = `${roundTrip.toFixed(1)} ms`;
        if (inference) inference.textContent = `${data.inference_ms.toFixed(2)} ms`;
        if (fps) {
            const cadence = lastFrameAt
                ? 1000 / Math.max(now - lastFrameAt, 1)
                : 1000 / Math.max(frameIntervalMs, 1);
            fps.textContent = `${cadence.toFixed(1)} Hz`;
        }
        lastFrameAt = now;
        const scanState = document.getElementById('scan-state');
        if (scanState) {
            scanState.textContent = 'LIVE';
            scanState.className = 'text-[10px] tracking-widest text-emerald-400';
        }
    } catch (error) {
        if (!isScanning || generation !== sessionGeneration || requestId !== scanRequestSeq) return;
        if (error.status === 409 && mixedActive) {
            toggleRadar(false);
            setMixedUi(true, `COMPLETE · ${mixedSegmentCount} SEGMENTS`);
            setScenarioStatus(
                `MIXED FLOW COMPLETE · ${mixedSegmentCount} segments played. Reset cursor to replay or toggle mixed flow off.`,
                'warn',
            );
            addLog('Mixed flow reached end of stream. Reset cursor to replay, or toggle mixed flow off.', 'info');
            return;
        }
        addLog(`Scan error: ${error.message}`, 'error');
        toggleRadar(false);
        return;
    }
    if (isScanning && generation === sessionGeneration && requestId === scanRequestSeq) {
        scanTimeout = setTimeout(fetchFrame, frameIntervalMs);
    }
}

/* ------------------------------------------------------------ presentation */

function classMeta(label) {
    return CLASS_META[label] || CLASS_META.uncertain;
}

function renderClassUI(classes) {
    const names = (classes && classes.length ? classes : MODEL_CLASSES)
        .filter((name) => CLASS_META[name]);
    if (!names.length) return;
    MODEL_CLASSES = names;

    const scenarioBox = document.getElementById('scenario-buttons');
    if (scenarioBox) {
        scenarioBox.replaceChildren();
        scenarioBox.style.gridTemplateColumns =
            `repeat(${names.length === 4 ? 2 : names.length}, minmax(0, 1fr))`;
        names.forEach((name) => {
            const meta = CLASS_META[name];
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'scenario-btn';
            button.style.setProperty('--class-color', meta.color);
            button.textContent = meta.label.toUpperCase();
            button.addEventListener('click', () => loadScenario(name));
            scenarioBox.append(button);
        });
    }

    const probabilityBox = document.getElementById('probability-list');
    if (probabilityBox) {
        probabilityBox.replaceChildren();
        names.forEach((name) => {
            const meta = CLASS_META[name];
            const row = document.createElement('div');
            const head = document.createElement('div');
            head.className = 'mb-1 flex justify-between text-[10px]';
            const label = document.createElement('span');
            label.style.color = meta.color;
            label.textContent = meta.label.toUpperCase();
            const value = document.createElement('span');
            value.id = `prob-${name}-val`;
            value.className = 'text-slate-400';
            value.textContent = '0.0%';
            head.append(label, value);
            const track = document.createElement('div');
            track.className = 'h-1.5 overflow-hidden rounded-full bg-slate-800';
            const bar = document.createElement('div');
            bar.id = `prob-${name}`;
            bar.className = 'h-full w-0 rounded-full transition-all duration-300';
            bar.style.backgroundColor = meta.color;
            track.append(bar);
            row.append(head, track);
            probabilityBox.append(row);
        });
    }

    const feedbackBox = document.getElementById('feedback-options');
    if (feedbackBox) {
        feedbackBox.replaceChildren();
        names.forEach((name) => {
            const meta = CLASS_META[name];
            const button = document.createElement('button');
            button.type = 'button';
            button.className =
                'rounded border px-4 py-3 text-left text-xs font-bold tracking-wider transition-colors';
            button.style.color = meta.color;
            button.style.borderColor = `${meta.color}b3`;
            button.style.backgroundColor = `${meta.color}0d`;
            button.textContent = `${meta.label.toUpperCase()} · ${meta.note}`;
            button.addEventListener('mouseenter', () => {
                button.style.backgroundColor = meta.color;
                button.style.color = name === 'drone' ? '#ffffff' : '#05080f';
            });
            button.addEventListener('mouseleave', () => {
                button.style.backgroundColor = `${meta.color}0d`;
                button.style.color = meta.color;
            });
            button.addEventListener('click', () => submitCorrection(name));
            feedbackBox.append(button);
        });
    }
}

function updateDashboard(data) {
    lastScanState = data;
    frameIntervalMs = Number(data.frame_interval_ms) || frameIntervalMs;
    const rangeOffset = Number(data.range_offset_m) || 0;
    const ranked = Object.entries(data.probabilities || {})
        .filter(([, value]) => Number.isFinite(Number(value)))
        .sort((a, b) => Number(b[1]) - Number(a[1]));
    const topClass = ranked.length ? ranked[0][0] : data.target_class;
    const displayClass = data.is_uncertain ? topClass : data.target_class;
    const meta = classMeta(displayClass);
    const confidence = Math.max(0, Math.min(1, data.confidence));
    const percent = confidence * 100;

    const target = document.getElementById('target-label');
    const confValue = document.getElementById('conf-val');
    const confBar = document.getElementById('conf-bar');
    const panel = document.getElementById('threat-panel');
    const badge = document.getElementById('threat-badge');

    if (target) {
        target.textContent = displayClass.toUpperCase();
        target.style.color = meta.color;
        target.title = data.is_uncertain
            ? 'Top class shown, but confidence is below the abstention threshold.'
            : '';
    }
    if (confValue) confValue.textContent = `${percent.toFixed(1)}%`;
    if (confBar) {
        confBar.style.width = `${percent}%`;
        confBar.style.backgroundColor = meta.color;
    }
    if (panel) {
        panel.style.borderColor = meta.color;
        panel.style.backgroundColor = `${meta.color}0d`;
    }
    if (badge) {
        const status = data.is_uncertain
            ? 'ABSTAIN · LOW CONFIDENCE'
            : (data.is_threat ? 'THREAT' : 'NON-THREAT');
        badge.textContent = status;
        badge.style.color = meta.color;
        badge.style.borderColor = `${meta.color}66`;
        badge.style.backgroundColor = `${meta.color}14`;
    }

    MODEL_CLASSES.forEach((label) => {
        const probability = Math.max(0, Math.min(1, data.probabilities?.[label] ?? 0));
        const bar = document.getElementById(`prob-${label}`);
        const value = document.getElementById(`prob-${label}-val`);
        if (bar) {
            bar.style.width = `${probability * 100}%`;
            bar.style.backgroundColor = classMeta(label).color;
        }
        if (value) value.textContent = `${(probability * 100).toFixed(1)}%`;
    });

    const telemetry = data.telemetry || {};
    setText('telemetry-range', formatNumber(telemetry.range_m, 2, ' m'));
    setText('telemetry-velocity', formatNumber(telemetry.radial_velocity_kmh, 2, ' km/h'));
    setText('telemetry-snr', formatNumber(telemetry.snr_proxy_db, 1, ' dB'));
    setText('telemetry-peak', formatNumber(telemetry.peak_power_dbm, 1, ' dBm'));
    setText('telemetry-spread', formatNumber(telemetry.doppler_spread_kmh, 2, ' km/h'));
    setText('telemetry-extent', formatNumber(telemetry.range_extent_m, 2, ' m'));

    setText('frame-counter', `${(data.frame_index + 1).toLocaleString()} / ${data.total_frames.toLocaleString()}`);
    setText('session-offset', formatNumber(rangeOffset, 2, ' m'));
    if (data.scan_id) setText('scan-id', `#${data.scan_id}`);
    setText('source-id', data.filename || data.recording_id || '—');
    setText('model-version', data.model_version || '—');

    showGroundTruth(data.eval_mode && data.ground_truth ? data.ground_truth : null);

    const now = Date.now();
    const shouldLog = displayClass !== lastLogLabel ||
        data.is_uncertain ||
        now - lastLogAt > 5000;
    if (shouldLog) {
        lastLogLabel = displayClass;
        lastLogAt = now;
        const confidenceText = `${(confidence * 100).toFixed(1)}%`;
        addLog(
            `${displayClass.toUpperCase()} · ${confidenceText} · range ${formatNumber(telemetry.range_m, 1, ' m')} · ${data.is_uncertain ? 'abstained' : (data.is_threat ? 'threat' : 'non-threat')}`,
            data.is_uncertain ? 'warn' : (data.is_threat ? 'error' : 'success'),
        );
    }
}

function setText(id, value) {
    const node = document.getElementById(id);
    if (node) node.textContent = value;
}

function formatNumber(value, digits, suffix = '') {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
    return `${Number(value).toFixed(digits)}${suffix}`;
}

function addLog(message, level = 'info') {
    const logs = document.getElementById('logs');
    if (!logs) return;
    const entry = document.createElement('div');
    entry.className = 'flex gap-2 leading-relaxed';
    const time = document.createElement('span');
    time.className = 'text-slate-600 shrink-0';
    time.textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
    const text = document.createElement('span');
    const colors = {
        info: 'text-slate-400',
        success: 'text-emerald-400',
        warn: 'text-amber-300',
        error: 'text-[#ff7582]',
    };
    text.className = colors[level] || colors.info;
    text.textContent = message;
    entry.append(time, text);
    logs.prepend(entry);
    while (logs.children.length > 100) logs.lastElementChild.remove();
}

/* --------------------------------------------------------------- history */

function openModal(id) {
    const modal = document.getElementById(id);
    if (!modal) return;
    modal.classList.remove('hidden');
    modal.classList.add('flex');
    modal.setAttribute('aria-hidden', 'false');
    const panel = modal.firstElementChild;
    if (panel) {
        panel.classList.remove('modal-animate');
        void panel.offsetWidth;
        panel.classList.add('modal-animate');
    }
}

function closeModal(id) {
    const modal = document.getElementById(id);
    if (!modal) return;
    modal.classList.add('hidden');
    modal.classList.remove('flex');
    modal.setAttribute('aria-hidden', 'true');
}

function toggleHistory(show) {
    if (show) {
        openModal('history-modal');
        loadHistoryData();
    } else {
        closeModal('history-modal');
    }
}

function toggleAnalytics(show) {
    if (show) {
        openModal('analytics-modal');
        loadAnalytics();
    } else {
        closeModal('analytics-modal');
    }
}

function openFeedback(id, currentLabel = '') {
    setText('display-scan-id', `#${id}`);
    const hidden = document.getElementById('feedback-scan-id');
    if (hidden) hidden.value = String(id);
    setText('feedback-current', currentLabel ? currentLabel.toUpperCase() : '—');
    openModal('feedback-modal');
}

function closeFeedback() {
    closeModal('feedback-modal');
}

function closeFeedbackOutside(event) {
    if (event.target.id === 'feedback-modal') closeFeedback();
}

async function loadHistoryData() {
    const tbody = document.getElementById('history-body');
    if (!tbody) return;
    tbody.replaceChildren();
    const loading = document.createElement('tr');
    const cell = document.createElement('td');
    cell.colSpan = 7;
    cell.className = 'p-4 text-center text-slate-500';
    cell.textContent = 'Loading audit trail…';
    loading.append(cell);
    tbody.append(loading);

    try {
        const rows = await apiFetch(`${API}/radar/history?limit=100`);
        tbody.replaceChildren();
        if (!rows.length) {
            const empty = document.createElement('tr');
            const emptyCell = document.createElement('td');
            emptyCell.colSpan = 7;
            emptyCell.className = 'p-6 text-center text-slate-500';
            emptyCell.textContent = 'No scans recorded yet. Start a scan to populate the audit trail.';
            empty.append(emptyCell);
            tbody.append(empty);
            return;
        }

        rows.forEach((row) => {
            const tr = document.createElement('tr');
            tr.className = 'border-b border-slate-800/80 hover:bg-slate-800/40';

            const timestamp = document.createElement('td');
            timestamp.className = 'p-2.5 whitespace-nowrap text-slate-400';
            timestamp.textContent = new Date(row.timestamp).toLocaleString('en-GB', {
                day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit',
            });

            const source = document.createElement('td');
            source.className = 'p-2.5 font-mono text-[10px] text-slate-500 max-w-[180px] truncate';
            source.textContent = row.filename || row.recording_id || '—';
            source.title = row.filename || '';

            const predicted = document.createElement('td');
            predicted.className = 'p-2.5 font-bold tracking-wider';
            predicted.style.color = classMeta(row.target_class).color;
            predicted.textContent = row.target_class.toUpperCase();
            if (row.true_label) {
                const truth = document.createElement('div');
                truth.className = 'mt-0.5 text-[9px] font-normal tracking-normal text-amber-300/80';
                truth.textContent = `GT ${row.true_label.toUpperCase()}`;
                predicted.append(truth);
            }

            const confidence = document.createElement('td');
            confidence.className = 'p-2.5 text-slate-300';
            confidence.textContent = `${(row.confidence * 100).toFixed(1)}%`;

            const status = document.createElement('td');
            status.className = 'p-2.5';
            const statusBadge = document.createElement('span');
            const effective = row.corrected_label || row.target_class;
            const color = classMeta(effective).color;
            statusBadge.className = 'border px-2 py-1 rounded text-[10px] font-bold';
            statusBadge.style.color = color;
            statusBadge.style.borderColor = `${color}66`;
            statusBadge.style.backgroundColor = `${color}12`;
            statusBadge.textContent = row.user_verified ? 'VERIFIED' : (row.is_uncertain ? 'ABSTAIN' : (row.is_threat ? 'THREAT' : 'NON-THREAT'));
            status.append(statusBadge);
            if (row.true_label) {
                const evaluation = document.createElement('div');
                evaluation.className = `mt-1 text-[9px] font-bold ${row.is_correct ? 'text-emerald-400' : 'text-[#ff7582]'}`;
                evaluation.textContent = row.is_correct ? '✓ MATCH' : '✗ MISS';
                status.append(evaluation);
            }

            const verify = document.createElement('td');
            verify.className = 'p-2.5 text-center';
            if (row.user_verified) {
                const verified = document.createElement('span');
                verified.className = 'text-[10px] font-bold text-emerald-400';
                verified.textContent = `✓ ${(row.corrected_label || '').toUpperCase()}`;
                verify.append(verified);
            } else {
                const button = document.createElement('button');
                button.type = 'button';
                button.className = 'text-[10px] text-slate-400 border border-slate-600 px-2 py-1 rounded hover:text-white hover:border-[#45e3ff] transition-colors';
                button.textContent = 'VERIFY';
                button.addEventListener('click', () => openFeedback(row.id, row.target_class));
                verify.append(button);
            }

            const report = document.createElement('td');
            report.className = 'p-2.5 text-right';
            const download = document.createElement('button');
            download.type = 'button';
            download.className = 'text-[10px] text-[#6f88fc] border border-[#6f88fc]/60 bg-[#6f88fc]/10 px-2 py-1 rounded hover:bg-[#6f88fc]/25 transition-colors';
            download.textContent = 'PDF';
            download.addEventListener('click', () => downloadReport(row.id));
            report.append(download);

            tr.append(timestamp, source, predicted, confidence, status, verify, report);
            tbody.append(tr);
        });
    } catch (error) {
        tbody.replaceChildren();
        const tr = document.createElement('tr');
        const cell = document.createElement('td');
        cell.colSpan = 7;
        cell.className = 'p-4 text-center text-[#ff7582]';
        cell.textContent = `Audit trail unavailable: ${error.message}`;
        tr.append(cell);
        tbody.append(tr);
    }
}

async function submitCorrection(label) {
    const id = Number(document.getElementById('feedback-scan-id')?.value);
    if (!id) return;
    try {
        await apiFetch(`${API}/radar/feedback`, {
            method: 'PUT',
            body: JSON.stringify({ scan_id: id, corrected_label: label }),
        });
        closeFeedback();
        addLog(`Feedback recorded for scan #${id}: ${label.toUpperCase()}`, 'success');
        await loadHistoryData();
    } catch (error) {
        addLog(`Feedback failed: ${error.message}`, 'error');
    }
}

async function downloadReport(id) {
    try {
        const response = await apiFetch(`${API}/radar/report/${id}`, { raw: true });
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = `aegis-report-${id}.pdf`;
        document.body.append(anchor);
        anchor.click();
        anchor.remove();
        URL.revokeObjectURL(url);
        addLog(`PDF report downloaded for scan #${id}.`, 'success');
    } catch (error) {
        addLog(`Report download failed: ${error.message}`, 'error');
    }
}

/* --------------------------------------------------------------- analytics */

function chartTheme() {
    return {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#94a3b8', family: 'JetBrains Mono, monospace', size: 10 },
        margin: { t: 8, b: 34, l: 42, r: 12 },
        xaxis: { ...AXIS_STYLE, gridcolor: '#1e293b' },
        yaxis: { ...AXIS_STYLE, gridcolor: '#1e293b' },
    };
}

async function loadAnalytics() {
    try {
        const [stats, model] = await Promise.all([
            apiFetch(`${API}/radar/stats`),
            apiFetch(`${API}/radar/model`),
        ]);

        setText('analytics-total', stats.total_scans.toLocaleString());
        setText('analytics-threats', stats.threats.toLocaleString());
        setText('analytics-accuracy', stats.accuracy === null ? '—' : `${(stats.accuracy * 100).toFixed(1)}%`);
        setText('analytics-coverage', stats.evaluated ? `${stats.evaluated.toLocaleString()} evaluated` : 'Eval mode off');

        const labels = MODEL_CLASSES;
        const counts = labels.map((label) => stats.effective_counts?.[label] || 0);
        Plotly.newPlot('chart-pie', [{
            values: counts,
            labels: labels.map((label) => CLASS_META[label].label),
            type: 'pie',
            hole: 0.55,
            marker: { colors: labels.map((label) => CLASS_META[label].color) },
            textinfo: 'percent',
            hovertemplate: '%{label}: %{value}<extra></extra>',
        }], { ...chartTheme(), showlegend: true, margin: { t: 8, b: 8, l: 8, r: 8 } }, PLOT_CONFIG);

        const predicted = labels.map((label) => stats.predicted_counts?.[label] || 0);
        Plotly.newPlot('chart-bar', [{
            x: labels.map((label) => CLASS_META[label].label),
            y: predicted,
            type: 'bar',
            marker: { color: labels.map((label) => CLASS_META[label].color) },
            hovertemplate: '%{x}: %{y}<extra></extra>',
        }], chartTheme(), PLOT_CONFIG);

        const timeline = stats.timeline || [];
        Plotly.newPlot('chart-timeline', [{
            x: timeline.map((point) => point.hour),
            y: timeline.map((point) => point.count),
            type: 'scatter',
            mode: 'lines+markers',
            line: { color: '#a163f7', width: 2 },
            marker: { size: 5, color: '#a163f7' },
            fill: 'tozeroy',
            fillcolor: 'rgba(161,99,247,0.10)',
            hovertemplate: '%{x}<br>%{y} scans<extra></extra>',
        }], { ...chartTheme(), margin: { t: 8, b: 40, l: 42, r: 12 } }, PLOT_CONFIG);

        const metrics = model.metadata?.metrics;
        const modelBox = document.getElementById('model-metrics');
        if (modelBox) {
            modelBox.replaceChildren();
            const rows = metrics ? [
                ['Held-out accuracy', `${(metrics.accuracy * 100).toFixed(2)}%`],
                ['Macro F1', metrics.macro_f1.toFixed(4)],
                ['Accepted accuracy', `${(metrics.accepted_accuracy * 100).toFixed(2)}%`],
                ['Coverage', `${(metrics.coverage * 100).toFixed(1)}%`],
                ['Test samples', metrics.test_samples.toLocaleString()],
                ['Parameters', model.metadata?.training?.parameters?.toLocaleString() || '—'],
                ['Provider', model.provider || '—'],
            ] : [['Model metadata', model.error || 'Unavailable']];
            rows.forEach(([label, value]) => {
                const row = document.createElement('div');
                row.className = 'flex justify-between gap-4 border-b border-slate-800/70 py-1.5';
                const key = document.createElement('span');
                key.className = 'text-slate-500';
                key.textContent = label;
                const val = document.createElement('span');
                val.className = 'text-slate-200 text-right';
                val.textContent = value;
                row.append(key, val);
                modelBox.append(row);
            });
        }
    } catch (error) {
        addLog(`Analytics failed: ${error.message}`, 'error');
    }
}

/* ------------------------------------------------------------------ boot */

async function loadModelInfo() {
    try {
        const [health, model] = await Promise.all([
            fetch(`${API}/health`).then((response) => response.json()),
            apiFetch(`${API}/radar/model`),
        ]);
        setText('model-chip', model.model_version || 'unavailable');
        renderClassUI(model.metadata?.classes);
        setText('provider-chip', (model.provider || 'CPU').replace('ExecutionProvider', ''));
        setText('dataset-chip', `${health.dataset_recordings} rec · ${health.dataset_frames.toLocaleString()} frames`);
        setText('uptime-chip', `${Math.round(health.uptime_seconds)} s`);
        const footerModel = document.getElementById('footer-model');
        if (footerModel) {
            footerModel.textContent = `${model.model_version || 'unavailable'} · ${model.provider || 'CPU'}`;
        }
    } catch (error) {
        setText('model-chip', 'unavailable');
        addLog(`Model status unavailable: ${error.message}`, 'warn');
    }
}

async function loadSessionInfo() {
    try {
        const data = await apiFetch(`${API}/radar/session`);
        setSessionInfo(data);
        applyEvalMode(data);
        const mixed = data.source === 'mixed';
        mixedSegmentCount = mixed ? (data.segment_count || 0) : 0;
        if (mixed) {
            setMixedUi(true, `${data.complete ? 'COMPLETE' : 'ARMED'} · ${mixedSegmentCount} SEGMENTS`);
        } else {
            setMixedUi(false);
        }
        showGroundTruth(
            data.eval_mode ? (mixed ? 'mixed' : data.scenario_class) : null,
        );
        if (data.active) {
            setScenarioStatus(`Session active · ${data.recording_id || data.filename || 'source'}`, 'success');
        }
    } catch (error) {
        addLog(`Session status unavailable: ${error.message}`, 'warn');
    }
}

function updateClock() {
    const node = document.getElementById('utc-clock');
    if (!node) return;
    const now = new Date();
    node.textContent = now.toISOString().slice(11, 19) + 'Z';
}

function logout() {
    if (!window.confirm('Terminate the operator session?')) return;
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(EXPIRY_KEY);
    try {
        sessionStorage.removeItem(SESSION_KEY);
    } catch (error) {
        /* ignore */
    }
    window.location.href = '/';
}

function boot() {
    if (!assertSession()) return;

    initialisePlots();
    watchPlotResize();
    updateClock();
    window.setInterval(updateClock, 1000);
    addLog('Operator session established. Range-Doppler console online.', 'success');

    const uploadInput = document.getElementById('manual-upload');
    if (uploadInput) {
        uploadInput.addEventListener('change', (event) => {
            const file = event.target.files?.[0];
            if (file) uploadFile(file);
            event.target.value = '';
        });
    }

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') {
            closeModal('history-modal');
            closeModal('analytics-modal');
            closeModal('feedback-modal');
        }
    });

    loadModelInfo();
    loadSessionInfo();
}

document.addEventListener('DOMContentLoaded', boot);
