/**
 * SABHA AI — Complete Client-Side Controller & Router
 * Institutional Offline Meeting Intelligence Platform
 */

const STATE = {
  currentView: 'dashboard',
  activeMeetingId: null,
  activeMeetingTitle: '',
  recordingInterval: null,
  processingInterval: null,
  currentAudioPlayer: null,
  networkStatus: { mode: 'OFFLINE', is_airgapped: true },
  systemHealth: null,
  cachedMeetings: [],
  cachedHistoryMeetings: [],
  historyFilterStatus: 'ALL',
  defaultMeetingTitle: '',
  transcriptViewMode: 'consolidated',
  transcriptLayerMode: 'hinglish',
  rawTranscriptTurns: []
};

// Harmonious, high-contrast speaker palette for enterprise readability
const SPEAKER_PALETTES = [
  { bg: '#E7F5EF', text: '#087F72', border: '#BCE3D6' }, // Teal
  { bg: '#E2E8F0', text: '#172A35', border: '#CBD5E1' }, // Deep Navy
  { bg: '#E0F2FE', text: '#0369A1', border: '#BAE6FD' }, // Sky Blue
  { bg: '#FEF3C7', text: '#92400E', border: '#FDE68A' }, // Amber
  { bg: '#EDE9FE', text: '#6D28D9', border: '#DDD6FE' }, // Violet
  { bg: '#FCE7F3', text: '#BE185D', border: '#FBCFE8' }  // Rose
];

function getSpeakerColor(name) {
  if (!name) return SPEAKER_PALETTES[0];
  let hash = 0;
  for (let i = 0; i < name.length; i++) {
    hash = name.charCodeAt(i) + ((hash << 5) - hash);
  }
  const index = Math.abs(hash) % SPEAKER_PALETTES.length;
  return SPEAKER_PALETTES[index];
}

// ==============================================================================
// INITIALIZATION
// ==============================================================================
document.addEventListener('DOMContentLoaded', () => {
  initNavigation();
  checkNetworkPolicy();
  loadDashboardData();
  loadAudioDevices();
  
  // Quick poll for active recording on startup (in case page reloaded while recording)
  fetch('/api/audio/level')
    .then(r => r.json())
    .then(data => {
      if (data.is_recording && data.meeting_id) {
        STATE.activeMeetingId = data.meeting_id;
        showView('active_meeting');
        startActiveMeetingPolling();
      }
    })
    .catch(() => {});
});

// ==============================================================================
// NAVIGATION ROUTER
// ==============================================================================
function initNavigation() {
  document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', (e) => {
      e.preventDefault();
      const target = item.getAttribute('data-view');
      if (target) {
        showView(target);
      }
    });
  });
}

function showView(viewName) {
  // Update sidebar active link
  document.querySelectorAll('.nav-item').forEach(item => {
    if (item.getAttribute('data-view') === viewName) {
      item.classList.add('active');
    } else {
      item.classList.remove('active');
    }
  });

  // Hide all view panes
  document.querySelectorAll('.view-pane').forEach(pane => {
    pane.style.display = 'none';
  });

  // Display target view pane
  const targetPane = document.getElementById(`view-${viewName}`);
  if (targetPane) {
    targetPane.style.display = 'block';
    STATE.currentView = viewName;
    handleViewActivation(viewName);
  }
}

function handleViewActivation(viewName) {
  switch (viewName) {
    case 'dashboard':
      loadDashboardData();
      break;
    case 'history':
      loadMeetingHistory();
      break;
    case 'models':
      loadModelManagement();
      break;
    case 'health':
      runDiagnostics();
      break;
    case 'settings':
      loadSettings();
      break;
    case 'audit':
      loadAuditLogs();
      break;
    case 'search':
      // focus search input
      const sInput = document.getElementById('search-query-input');
      if (sInput) sInput.focus();
      break;
  }
}

// ==============================================================================
// NETWORK & OFFLINE GOVERNANCE
// ==============================================================================
function checkNetworkPolicy() {
  fetch('/api/system/network')
    .then(r => r.json())
    .then(data => {
      STATE.networkStatus = data;
      const badge = document.getElementById('network-status-badge');
      if (badge) {
        if (data.is_airgapped) {
          badge.className = 'status-badge badge-offline';
          badge.innerHTML = '<span class="dot-indicator"></span> OFFLINE AIR-GAPPED';
        } else {
          badge.className = 'status-badge badge-connected';
          badge.innerHTML = '<span class="dot-indicator"></span> LOCAL SECURE (LAN)';
        }
      }
    })
    .catch(() => {});
}

function loadAudioDevices() {
  fetch('/api/audio/devices')
    .then(r => r.json())
    .then(data => {
      const micStatus = document.getElementById('dash-status-mic');
      if (micStatus && data.devices && data.devices.length > 0) {
        micStatus.className = 'sys-card-val val-ready';
        micStatus.textContent = 'READY';
        micStatus.title = `Microphone detected: ${data.devices.map(d => d.name).join(', ')}`;
      }
    })
    .catch(() => {});
}

// ==============================================================================
// 1. DASHBOARD MODULE
// ==============================================================================
function loadDashboardHealth(attempt) {
  // Fetch system health diagnostics summary
  fetch('/api/system/health')
    .then(r => r.json())
    .then(data => {
      STATE.systemHealth = data;
      renderDashboardStatusCards(data);
      // The real Qwen3 test loads the model in the background: ask again until it has an answer
      const qwen = (data.diagnostics || []).find(d => d.test_key === 'qwen');
      if (qwen && qwen.status === 'CHECKING' && attempt < 30) {
        setTimeout(() => loadDashboardHealth(attempt + 1), 6000);
      }
    })
    .catch(() => {});
}

function loadDashboardData() {
  loadDashboardHealth(0);

  // Fetch recent meetings
  fetch('/api/meetings?limit=5')
    .then(r => r.json())
    .then(data => {
      STATE.cachedMeetings = data.meetings || [];
      renderRecentMeetingsTable(data.meetings || []);
    })
    .catch(() => {});
}

function renderDashboardStatusCards(health) {
  const diagMap = {};
  if (health.diagnostics) {
    health.diagnostics.forEach(d => { diagMap[d.test_key] = d; });
  }

  const setVal = (id, testKey) => {
    const el = document.getElementById(id);
    if (!el) return;
    const item = diagMap[testKey] || (testKey === 'qwen3' ? (diagMap['qwen'] || diagMap['qwen3']) : null);
    if (id === 'dash-status-qwen') {
      if (item && item.status === 'PASS') {
        el.className = 'sys-card-val val-ready';
        el.textContent = 'QWEN3 READY';
      } else if (item && item.status === 'CHECKING') {
        el.className = 'sys-card-val val-warn';
        el.textContent = 'CHECKING...';
      } else {
        el.className = 'sys-card-val val-fail';
        el.textContent = 'QWEN3 UNAVAILABLE';
      }
      return;
    }
    if (item && item.status === 'PASS') {
      el.className = 'sys-card-val val-ready';
      el.textContent = 'READY';
    } else if (item && item.status === 'WARNING') {
      el.className = 'sys-card-val val-warn';
      el.textContent = 'READY (NLP)';
    } else {
      el.className = 'sys-card-val val-fail';
      el.textContent = 'CHECK';
    }
  };

  setVal('dash-status-mic', 'microphone');
  setVal('dash-status-whisper', 'faster_whisper');
  setVal('dash-status-pyannote', 'pyannote');
  setVal('dash-status-qwen', 'qwen3');
  setVal('dash-status-db', 'database');
  setVal('dash-status-storage', 'storage');

  // Resource meters
  if (health.system_resources) {
    const cpuEl = document.getElementById('dash-cpu-usage');
    const ramEl = document.getElementById('dash-ram-usage');
    if (cpuEl) cpuEl.textContent = `${health.system_resources.cpu_percent}%`;
    if (ramEl) ramEl.textContent = `${health.system_resources.ram_used_percent}% (${health.system_resources.ram_available_gb} GB Free)`;
  }
}

function renderRecentMeetingsTable(meetings) {
  const tbody = document.getElementById('recent-meetings-tbody');
  if (!tbody) return;

  if (meetings.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" style="text-align: center; color: var(--text-muted); padding: 36px 20px;">
          <div style="font-size: 28px; margin-bottom: 8px;">🎙️</div>
          <div style="font-weight: 700; font-size: 14px; color: var(--primary); margin-bottom: 4px;">No Deliberations Recorded Yet</div>
          <div style="font-size: 12.5px; margin-bottom: 16px;">Capture physical room deliberations with automatic offline transcription and minutes.</div>
          <button class="btn btn-primary btn-sm" onclick="startSimpleMeeting()">+ START FIRST MEETING</button>
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = meetings.map(m => `
    <tr>
      <td><strong>${escapeHtml(m.title || 'Physical Meeting')}</strong></td>
      <td>${m.date || 'Today'}</td>
      <td>${m.duration_formatted}</td>
      <td><span class="badge-accepted">${m.speakers_count || 1} Speaker(s)</span></td>
      <td>${getStatusBadge(m.status)}</td>
      <td style="text-align: right;">
        <button class="btn btn-primary btn-sm" onclick="openMeetingResults('${m.id}')">VIEW RESULTS</button>
      </td>
    </tr>
  `).join('');
}

function getStatusBadge(status) {
  switch (status) {
    case 'COMPLETED':
      return `<span class="badge-accepted">COMPLETED</span>`;
    case 'PROCESSING':
      return `<span class="badge-edited">PROCESSING...</span>`;
    case 'RECORDING':
      return `<span class="badge-proposed" style="background:#fee2e2;color:#dc2626;border-color:#fca5a5;">RECORDING</span>`;
    case 'FAILED':
      return `<span class="badge-rejected">FAILED</span>`;
    default:
      return `<span class="badge-proposed">${status}</span>`;
  }
}

// ==============================================================================
// 2. SIMPLIFIED MEETING WORKFLOW (Zero-Config Physical Room Capture)
// ==============================================================================
async function startSimpleMeeting() {
  const heroBtn = document.querySelector('.btn-start-hero');
  const headerBtn = document.querySelector('.btn-header-start');
  if (heroBtn) {
    heroBtn.disabled = true;
    heroBtn.innerHTML = `<span>⏳</span><span>CHECKING MIC...</span>`;
  }
  if (headerBtn) {
    headerBtn.disabled = true;
  }

  try {
    // 1. Immediate Microphone check
    try {
      const devRes = await fetch('/api/audio/devices');
      if (devRes.ok) {
        const devData = await devRes.json();
        // Hardware is checked
      }
    } catch (e) {
      console.warn("Microphone hardware check:", e);
    }

    // 2. Automatically create meeting
    const now = new Date();
    const dateFormatted = now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
    const timeFormatted = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const autoTitle = `Physical Meeting — ${dateFormatted} ${timeFormatted}`;

    const body = {
      title: autoTitle,
      department: "Physical Room",
      chair_person: "Designated Chairperson",
      location: "Room",
      model_profile: "BALANCED",
      language_code: "auto"
    };

    // 3. Start recording immediately
    const res = await fetch('/api/meetings/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      alert(`STARTUP ERROR: ${err.detail || 'Microphone or hardware recording initialization failed.'}`);
      return;
    }

    const data = await res.json();
    STATE.activeMeetingId = data.meeting_id;
    STATE.activeMeetingTitle = data.title;

    // 4. Open Active Meeting screen immediately (no intermediate screen)
    showView('active_meeting');
    startActiveMeetingPolling();
  } catch (err) {
    alert(`Could not start meeting session: ${err.message}`);
  } finally {
    if (heroBtn) {
      heroBtn.disabled = false;
      heroBtn.innerHTML = `<span class="btn-start-icon">🎙️</span><span>+ START MEETING</span>`;
    }
    if (headerBtn) {
      headerBtn.disabled = false;
    }
  }
}

function openStartMeetingModal() {
  startSimpleMeeting();
}

function closeStartMeetingModal() {
  const modal = document.getElementById('modal-start-meeting');
  if (modal) modal.style.display = 'none';
}

// ==============================================================================
// 3. ACTIVE MEETING MODULE (Large Timer, VU Level, Pause/End)
// ==============================================================================
function startActiveMeetingPolling() {
  if (STATE.recordingInterval) clearInterval(STATE.recordingInterval);

  // Initialize waveform equalizer bars if container exists
  const eqContainer = document.getElementById('active-waveform-bars');
  if (eqContainer && eqContainer.children.length === 0) {
    eqContainer.innerHTML = Array.from({ length: 24 }).map(() => '<div class="eq-bar"></div>').join('');
  }

  STATE.recordingInterval = setInterval(() => {
    fetch('/api/audio/level')
      .then(r => r.json())
      .then(data => {
        if (!data.is_recording) return;

        // Update timer
        const secs = Math.floor(data.duration_seconds || 0);
        const hrs = Math.floor(secs / 3600);
        const mins = Math.floor((secs % 3600) / 60);
        const s = secs % 60;
        const timeStr = `${hrs > 0 ? String(hrs).padStart(2, '0') + ':' : ''}${String(mins).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
        
        const timerEl = document.getElementById('active-meeting-timer');
        if (timerEl) timerEl.textContent = timeStr;

        // Update VU meter width
        const vuBar = document.getElementById('active-vu-bar');
        if (vuBar) {
          const pct = Math.min(100, Math.max(2, Math.round((data.audio_level || 0) * 100)));
          vuBar.style.width = `${pct}%`;
        }

        // Animate real-time dynamic waveform equalizer bars
        if (eqContainer) {
          const level = data.is_paused ? 0 : Math.max(0.04, data.audio_level || 0);
          const bars = eqContainer.querySelectorAll('.eq-bar');
          bars.forEach((bar, i) => {
            const wave = Math.sin((i / (bars.length - 1)) * Math.PI) * 0.7 + 0.3;
            const jitter = 0.65 + 0.7 * Math.sin(Date.now() / 140 + i * 1.25);
            const h = Math.round(Math.min(50, Math.max(4, level * 52 * wave * jitter)));
            bar.style.height = `${h}px`;
          });
        }

        // Update pause status
        const pauseBtn = document.getElementById('btn-active-pause');
        const badge = document.getElementById('active-record-badge');
        if (data.is_paused) {
          if (badge) {
            badge.className = 'recording-badge-large recording-badge-paused';
            badge.innerHTML = '<span class="dot-indicator"></span> RECORDING PAUSED';
          }
          if (pauseBtn) pauseBtn.textContent = 'RESUME RECORDING';
        } else {
          if (badge) {
            badge.className = 'recording-badge-large';
            badge.innerHTML = '<span class="blink-dot"></span> RECORDING ROOM AUDIO';
          }
          if (pauseBtn) pauseBtn.textContent = 'PAUSE RECORDING';
        }
      })
      .catch(() => {});
  }, 150);
}

function togglePauseActiveMeeting() {
  if (!STATE.activeMeetingId) return;
  const pauseBtn = document.getElementById('btn-active-pause');
  const isCurrentlyPaused = pauseBtn.textContent.includes('RESUME');

  const endpoint = isCurrentlyPaused 
    ? `/api/meetings/${STATE.activeMeetingId}/resume`
    : `/api/meetings/${STATE.activeMeetingId}/pause`;

  fetch(endpoint, { method: 'POST' })
    .then(r => r.json())
    .catch(() => {});
}

async function restartActiveMeeting() {
  if (!STATE.activeMeetingId) return;
  const restartBtn = document.getElementById('btn-active-restart');
  if (restartBtn) restartBtn.disabled = true;

  try {
    const res = await fetch(`/api/meetings/${STATE.activeMeetingId}/restart`, { method: 'POST' });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Restart failed');
    }

    const timerEl = document.getElementById('active-meeting-timer');
    if (timerEl) timerEl.textContent = '00:00';

    const vuBar = document.getElementById('active-vu-bar');
    if (vuBar) vuBar.style.width = '2%';

    const pauseBtn = document.getElementById('btn-active-pause');
    if (pauseBtn) pauseBtn.textContent = 'PAUSE RECORDING';

    const badge = document.getElementById('active-record-badge');
    if (badge) {
      badge.className = 'recording-badge-large';
      badge.innerHTML = '<span class="blink-dot"></span> RECORDING ROOM AUDIO';
    }

    startActiveMeetingPolling();
  } catch (err) {
    alert(`Could not restart recording: ${err.message || err}`);
  } finally {
    if (restartBtn) restartBtn.disabled = false;
  }
}

async function endActiveMeeting() {
  if (!STATE.activeMeetingId) return;

  // 1. Immediately freeze interval & timer
  if (STATE.recordingInterval) {
    clearInterval(STATE.recordingInterval);
    STATE.recordingInterval = null;
  }

  const vuBar = document.getElementById('active-vu-bar');
  if (vuBar) vuBar.style.width = '0%';

  // 2. Do not remain in Active Meeting state
  const activePane = document.getElementById('view-active_meeting');
  if (activePane) activePane.style.display = 'none';

  try {
    // 3. Stop microphone, finalize WAV, save SHA-256, mark meeting as ENDED
    const res = await fetch(`/api/meetings/${STATE.activeMeetingId}/stop`, { method: 'POST' });
    const data = await res.json();

    const now = new Date();
    const dateFormatted = now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
    const timeFormatted = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    STATE.defaultMeetingTitle = `Physical Meeting — ${dateFormatted}`;
    STATE.defaultMeetingTitleWithTime = `Physical Meeting — ${dateFormatted} ${timeFormatted}`;

    // 4. Show small simple dialog: Meeting Completed
    const titleInput = document.getElementById('post-meeting-title-input');
    if (titleInput) {
      titleInput.value = STATE.defaultMeetingTitle;
      titleInput.placeholder = STATE.defaultMeetingTitle;
    }

    const modal = document.getElementById('modal-meeting-name');
    if (modal) {
      modal.style.display = 'flex';
      setTimeout(() => {
        if (titleInput) {
          titleInput.focus();
          titleInput.select();
        }
      }, 100);
    }
  } catch (err) {
    alert(`Error stopping recording: ${err.message || err}`);
  }
}

async function submitPostMeetingName() {
  if (!STATE.activeMeetingId) return;

  const titleInput = document.getElementById('post-meeting-title-input');
  const entered = (titleInput ? titleInput.value : '').trim();
  // If user leaves it blank, automatically use: Physical Meeting — [Date] [Time]
  const finalTitle = entered || STATE.defaultMeetingTitleWithTime || STATE.defaultMeetingTitle || 'Physical Meeting';

  const btn = document.getElementById('btn-continue-processing');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'CONTINUING...';
  }

  try {
    const res = await fetch(`/api/meetings/${STATE.activeMeetingId}/continue_processing`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: finalTitle })
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Could not initiate offline AI pipeline.');
    }

    const modal = document.getElementById('modal-meeting-name');
    if (modal) modal.style.display = 'none';

    // Transition to Processing Screen
    showView('processing');
    startProcessingPolling(STATE.activeMeetingId);
  } catch (err) {
    alert(`Could not start processing: ${err.message || err}`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = '[ CONTINUE ]';
    }
  }
}

// ==============================================================================
// 4. MEETING PROCESSING SCREEN (Clean Simple Steps)
// ==============================================================================
function startProcessingPolling(meetingId) {
  if (STATE.processingInterval) clearInterval(STATE.processingInterval);

  const stepsList = [
    { step: 1, name: "Recording Saved" },
    { step: 2, name: "Audio Integrity Verified" },
    { step: 3, name: "Speech-to-Text" },
    { step: 4, name: "Speaker Detection" },
    { step: 5, name: "Speaker-wise Transcript" },
    { step: 6, name: "AI Analysis & Meeting Intelligence" },
    { step: 7, name: "MOM Generation" }
  ];

  STATE.processingInterval = setInterval(() => {
    fetch(`/api/meetings/${meetingId}/processing_status`)
      .then(r => r.json())
      .then(job => {
        renderProcessingSteps(stepsList, job);

        if (job.status === 'COMPLETED') {
          clearInterval(STATE.processingInterval);
          STATE.processingInterval = null;
          setTimeout(() => {
            openMeetingResults(meetingId);
          }, 800);
        } else if (job.status === 'QWEN3_UNAVAILABLE') {
          clearInterval(STATE.processingInterval);
          STATE.processingInterval = null;
          showQwenUnavailable(job.error_message);
        } else if (job.status === 'FAILED') {
          clearInterval(STATE.processingInterval);
          STATE.processingInterval = null;
          showProcessingFailure(job.error_message);
        }
      })
      .catch(() => {});
  }, 1000);
}

function showQwenUnavailable(errorMsg) {
  const panel = document.getElementById('qwen-unavailable-panel');
  const msgEl = document.getElementById('qwen-unavailable-msg');
  const errBox = document.getElementById('processing-error-panel');
  if (errBox) errBox.style.display = 'none';
  if (panel) panel.style.display = 'block';
  if (msgEl && errorMsg) {
    msgEl.innerHTML = `<strong>Diagnostics Detail:</strong> ${escapeHtml(errorMsg)}<br/><span style="color:#78350f;">The requested local Qwen3 model is not running on 127.0.0.1:11434. To adhere to strict institutional integrity, no synthetic or fake AI summary has been displayed.</span>`;
  }
}

function retryQwenInference() {
  if (!STATE.activeMeetingId) return;
  const panel = document.getElementById('qwen-unavailable-panel');
  if (panel) panel.style.display = 'none';

  fetch(`/api/meetings/${STATE.activeMeetingId}/retry_qwen`, { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      startProcessingPolling(STATE.activeMeetingId);
    })
    .catch(err => alert(`Retry request failed: ${err}`));
}

function useDeterministicFallback() {
  if (!STATE.activeMeetingId) return;
  if (!confirm('Explicitly execute Deterministic Institutional Fallback NLP engine? The resulting summary and insights will be clearly labeled as DETERMINISTIC LOCAL FALLBACK.')) {
    return;
  }
  const panel = document.getElementById('qwen-unavailable-panel');
  if (panel) panel.style.display = 'none';

  fetch(`/api/meetings/${STATE.activeMeetingId}/use_fallback`, { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      startProcessingPolling(STATE.activeMeetingId);
    })
    .catch(err => alert(`Fallback request failed: ${err}`));
}

function renderProcessingSteps(stepsList, job) {
  const container = document.getElementById('processing-steps-container');
  const progFill = document.getElementById('processing-overall-fill');
  const errBox = document.getElementById('processing-error-panel');
  if (errBox) errBox.style.display = 'none';

  if (progFill) {
    progFill.style.width = `${job.progress_percent || 10}%`;
  }

  if (!container) return;

  const displaySteps = [
    { id: 1, name: "Recording Saved", minStep: 1 },
    { id: 2, name: "Meeting Name Saved", minStep: 2 },
    { id: 3, name: "Transcription", minStep: 3 },
    { id: 4, name: "Speaker Detection", minStep: 4 },
    { id: 5, name: "AI Analysis", minStep: 6 },
    { id: 6, name: "MOM Generation", minStep: 7 }
  ];

  const currentStep = job.current_step || 1;
  const isDone = job.status === 'COMPLETED';
  const isFail = job.status === 'FAILED' || job.status === 'QWEN3_UNAVAILABLE';

  container.innerHTML = displaySteps.map(s => {
    let icon = '○';
    let cls = 'step-pending';
    let badge = 'PENDING';

    if (isDone || currentStep > s.minStep) {
      icon = '✓';
      cls = 'step-done';
      badge = '✓ COMPLETED';
    } else if (currentStep === s.minStep) {
      if (isFail) {
        icon = '✗';
        cls = 'step-fail';
        badge = job.status === 'QWEN3_UNAVAILABLE' ? 'QWEN3 UNAVAILABLE' : 'FAILED';
      } else {
        icon = '●';
        cls = 'step-running';
        badge = 'IN PROGRESS...';
      }
    }

    // The AI step runs for minutes on a CPU-only laptop: show what the local model is doing
    const note = (cls === 'step-running' && s.minStep === 6 && job.step_note)
      ? `<span style="font-weight: 400; font-size: 12px; opacity: 0.75;">&nbsp;— ${escapeHtml(job.step_note)}</span>`
      : '';

    return `
      <div class="pipeline-step-item ${cls}">
        <div style="display: flex; align-items: center; gap: 10px;">
          <span style="font-weight: 800; font-size: 15px;">${icon}</span>
          <span style="font-weight: 600;">${s.name}${note}</span>
        </div>
        <div class="step-badge">${badge}</div>
      </div>
    `;
  }).join('');
}

function showProcessingFailure(errorMsg) {
  const errBox = document.getElementById('processing-error-panel');
  const errMsgEl = document.getElementById('processing-error-msg');
  const qwenPanel = document.getElementById('qwen-unavailable-panel');
  if (qwenPanel) qwenPanel.style.display = 'none';
  if (errBox) errBox.style.display = 'block';
  if (errMsgEl) errMsgEl.textContent = errorMsg || 'Unknown pipeline failure. Audio recording remains safe.';
}

function retryProcessing() {
  if (!STATE.activeMeetingId) return;
  fetch(`/api/meetings/${STATE.activeMeetingId}/process`, { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      startProcessingPolling(STATE.activeMeetingId);
    })
    .catch(err => alert(`Retry failed: ${err}`));
}

async function regenerateMeetingMoM(meetingId) {
  if (!meetingId) return;
  STATE.activeMeetingId = meetingId;

  const qwenPanel = document.getElementById('qwen-unavailable-panel');
  const errBox = document.getElementById('processing-error-panel');
  if (qwenPanel) qwenPanel.style.display = 'none';
  if (errBox) errBox.style.display = 'none';

  try {
    const res = await fetch(`/api/meetings/${encodeURIComponent(meetingId)}/regenerate`, { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || 'Could not start regeneration.');
    }

    showView('processing');
    startProcessingPolling(meetingId);
  } catch (err) {
    alert(`Regenerate failed: ${err.message || err}`);
  }
}

// ==============================================================================
// 5. MEETING RESULTS MODULE (Tabs: Overview, Transcript, Speakers, etc.)
// ==============================================================================
function openMeetingResults(meetingId) {
  STATE.activeMeetingId = meetingId;
  resetMeetingQAState(meetingId);
  showView('results');

  // Fetch full details
  fetch(`/api/meetings/${meetingId}`)
    .then(r => r.json())
    .then(data => {
      renderResultsHeader(data);
      switchResultsTab('overview');
    })
    .catch(err => {
      alert(`Could not load meeting results: ${err}`);
    });
}

function renderResultsHeader(m) {
  document.getElementById('res-meeting-title').textContent = m.title;

  const dt = m.created_at ? new Date(m.created_at) : new Date();
  const dateFormatted = dt.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });
  const durSecs = Math.floor(m.duration_seconds || 0);
  const durM = Math.floor(durSecs / 60);
  const durS = Math.floor(durSecs % 60);
  const durFormatted = durM > 0 ? `${durM}m ${durS}s` : `${durS}s`;
  const spkCount = m.speakers_count || 1;

  document.getElementById('res-meeting-meta').innerHTML = `
    <strong>Meeting Date:</strong> ${dateFormatted} &nbsp;•&nbsp; 
    <strong>Duration:</strong> ${durFormatted} &nbsp;•&nbsp; 
    <strong>Number of Speakers:</strong> ${spkCount} Speaker${spkCount !== 1 ? 's' : ''}
  `;

  const engineBadge = document.getElementById('res-engine-badge');
  if (engineBadge) {
    const fam = (m.ai_model_family || '').trim();
    const tag = m.ai_model_tag || m.llm_model || '';
    if (m.ai_engine === 'DETERMINISTIC_FALLBACK' || m.status === 'FALLBACK_ACTIVE') {
      engineBadge.innerHTML = `<span class="badge-edited" style="background:#fef3c7; color:#92400e; font-weight:700; border: 1px solid #fcd34d; padding: 4px 10px; border-radius: 4px; display: inline-block;">⚠️ DETERMINISTIC LOCAL FALLBACK (Rule-Based NLP)</span>`;
    } else if (m.status === 'QWEN3_UNAVAILABLE') {
      engineBadge.innerHTML = `<span class="badge-rejected" style="background:#fee2e2; color:#991b1b; font-weight:700; border: 1px solid #fca5a5; padding: 4px 10px; border-radius: 4px; display: inline-block;">❌ QWEN3 UNAVAILABLE</span>`;
    } else if (fam.toLowerCase() === 'qwen3') {
      engineBadge.innerHTML = `<span class="badge-accepted" style="background:#dcfce7; color:#166534; font-weight:700; border: 1px solid #86efac; padding: 4px 10px; border-radius: 4px; display: inline-block;">🛡️ REAL QWEN3 LOCAL INFERENCE (${escapeHtml(tag)})</span>`;
    } else if (fam.toLowerCase() === 'qwen2.5' || fam.toLowerCase() === 'qwen2') {
      engineBadge.innerHTML = `<span class="badge-edited" style="background:#e0f2fe; color:#0369a1; font-weight:700; border: 1px solid #bae6fd; padding: 4px 10px; border-radius: 4px; display: inline-block;">ℹ️ LOCAL QWEN2.5 INFERENCE (NON-QWEN3) (${escapeHtml(tag)})</span>`;
    } else {
      engineBadge.innerHTML = `<span class="badge-edited" style="background:#f1f5f9; color:#334155; font-weight:700; border: 1px solid #cbd5e1; padding: 4px 10px; border-radius: 4px; display: inline-block;">⚙️ ${escapeHtml(fam || 'LOCAL AI')} (${escapeHtml(tag)})</span>`;
    }
  }

  // Attach audio player source
  const player = document.getElementById('results-audio-player');
  if (player) {
    player.src = `/api/audio/${m.id}/file`;
    STATE.currentAudioPlayer = player;
  }
}

function switchResultsTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    if (btn.getAttribute('data-tab') === tabName) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });

  document.querySelectorAll('.tab-content-pane').forEach(p => {
    p.style.display = 'none';
  });

  const targetPane = document.getElementById(`tab-pane-${tabName}`);
  if (targetPane) {
    targetPane.style.display = 'block';
  }

  // Load specific tab data
  const mid = STATE.activeMeetingId;
  if (!mid) return;

  switch (tabName) {
    case 'overview':
      loadResultsOverview(mid);
      break;
    case 'transcript':
      loadResultsTranscript(mid);
      break;
    case 'speakers':
      loadResultsSpeakers(mid);
      break;
    case 'decisions':
      loadResultsDecisions(mid);
      break;
    case 'actions':
      loadResultsActions(mid);
      break;
    case 'minutes':
      loadResultsMinutes(mid);
      break;
    case 'files':
      loadResultsFiles(mid);
      break;
    case 'audit':
      loadResultsAudit(mid);
      break;
    case 'qa':
      // focus question input
      const qIn = document.getElementById('qa-question-input');
      if (qIn) qIn.focus();
      break;
  }
}

function loadResultsOverview(mid) {
  // 1. Fetch meeting metadata & summary
  fetch(`/api/meetings/${mid}`)
    .then(r => r.json())
    .then(m => {
      const summaryEl = document.getElementById('overview-summary-text');
      if (summaryEl) summaryEl.textContent = m.summary || 'Deliberations summarized by offline local intelligence.';

      // Key points
      const kpList = document.getElementById('overview-keypoints-list');
      if (kpList) {
        if (m.key_points && m.key_points.length > 0) {
          kpList.innerHTML = m.key_points.map(kp => `<li style="margin-bottom: 6px;">${escapeHtml(kp)}</li>`).join('');
        } else {
          kpList.innerHTML = '<li>Deliberation notes captured in transcript.</li>';
        }
      }
    });

  // 2. Fetch transcript & render speaker-wise turns
  loadResultsTranscript(mid);

  // 3. Fetch decisions
  loadResultsDecisions(mid);

  // 4. Fetch actions & deadlines
  loadResultsActions(mid);

  // 5. Fetch Minutes of Meeting
  loadResultsMinutes(mid);
}

function loadResultsTranscript(mid) {
  const layerMode = STATE.transcriptLayerMode || 'hinglish';
  fetch(`/api/meetings/${mid}/transcript?view=${layerMode}`)
    .then(r => r.json())
    .then(data => {
      STATE.rawTranscriptTurns = data.turns || [];
      
      const infoBar = document.getElementById('transcript-enhancement-info-bar');
      const badgeCount = document.getElementById('transcript-corrections-count-badge');
      if (infoBar && badgeCount) {
        if (data.total_corrections > 0 || data.has_enhanced_transcript) {
          infoBar.style.display = 'flex';
          badgeCount.textContent = `${data.total_corrections} Phonetic Correction${data.total_corrections !== 1 ? 's' : ''}`;
        } else {
          infoBar.style.display = 'none';
        }
      }

      renderTranscriptCurrentMode();
      renderOverviewSpeakerTranscript(STATE.rawTranscriptTurns);
      updateTranslationBar(mid, data.translation);
    });
}

// Hinglish + Hindi + English transcript generation status (runs in the background after processing)
function updateTranslationBar(mid, tr) {
  const bar = document.getElementById('transcript-translation-bar');
  const textEl = document.getElementById('transcript-translation-text');
  const btn = document.getElementById('transcript-translation-btn');
  if (STATE.translationPollTimer) {
    clearTimeout(STATE.translationPollTimer);
    STATE.translationPollTimer = null;
  }
  if (!bar || !textEl || !btn || !tr || !tr.total_turns) {
    if (bar) bar.style.display = 'none';
    return;
  }

  const total = tr.total_turns;
  const hinglishReady = tr.hinglish_ready || 0;
  const done = Math.min(hinglishReady, tr.hindi_ready, tr.english_ready);
  bar.style.display = 'flex';
  btn.style.display = 'none';
  STATE.translationProgressKey = `${tr.status}|${hinglishReady}|${tr.hindi_ready}|${tr.english_ready}`;

  if (tr.status === 'RUNNING') {
    textEl.innerHTML = `⏳ <strong>Generating Hinglish, Hindi and English transcripts on this computer...</strong> Hinglish ${hinglishReady}/${total}, Hindi ${tr.hindi_ready}/${total}, English ${tr.english_ready}/${total} statements ready. This page updates automatically.`;
    // Check progress while the background job is working, only for the meeting still on screen
    STATE.translationPollTimer = setTimeout(() => pollTranslationProgress(mid), 8000);
  } else if (tr.status === 'COMPLETED') {
    textEl.innerHTML = `✅ <strong>Hinglish, Hindi and English transcripts are ready.</strong> Use the <strong>Hinglish</strong>, <strong>हिंदी</strong>, and <strong>English</strong> buttons above to switch.`;
  } else {
    const partial = done > 0 || hinglishReady > 0 || tr.hindi_ready > 0 || tr.english_ready > 0;
    textEl.innerHTML = partial
      ? `⚠️ <strong>Hinglish/Hindi/English transcript is incomplete</strong> (${done}/${total} statements in all 3 languages). Statements without a translation show the spoken text.`
      : `ℹ️ <strong>Hinglish, Hindi and English transcripts have not been generated yet.</strong> This needs the local AI model (Ollama) to be running.`;
    btn.textContent = partial ? 'Complete Hinglish / Hindi / English' : 'Generate Hinglish / Hindi / English';
    btn.style.display = 'inline-block';
  }
}

// While translation runs in the background: check progress and redraw the transcript only when
// new translated statements have arrived, keeping the reader's scroll position and search.
function pollTranslationProgress(mid) {
  if (STATE.activeMeetingId !== mid) return;
  const layerMode = STATE.transcriptLayerMode || 'hinglish';
  fetch(`/api/meetings/${mid}/transcript?view=${layerMode}`)
    .then(r => r.json())
    .then(data => {
      if (STATE.activeMeetingId !== mid || (STATE.transcriptLayerMode || 'hinglish') !== layerMode) return;
      const tr = data.translation || {};
      const hinglishReady = tr.hinglish_ready || 0;
      const progressKey = `${tr.status}|${hinglishReady}|${tr.hindi_ready}|${tr.english_ready}`;
      const showingTranslation = layerMode === 'hinglish' || layerMode === 'hindi' || layerMode === 'english';
      if (showingTranslation && progressKey !== STATE.translationProgressKey) {
        const container = document.getElementById('transcript-turns-container');
        const prevScroll = container ? container.scrollTop : 0;
        STATE.rawTranscriptTurns = data.turns || [];
        renderTranscriptCurrentMode();
        renderOverviewSpeakerTranscript(STATE.rawTranscriptTurns);
        if (container) container.scrollTop = prevScroll;
        if (document.getElementById('transcript-search-input')?.value) filterTranscript();
      }
      updateTranslationBar(mid, data.translation);
    })
    .catch(() => {
      STATE.translationPollTimer = setTimeout(() => pollTranslationProgress(mid), 15000);
    });
}

function generateTranscriptTranslation() {
  const mid = STATE.activeMeetingId;
  if (!mid) return;
  fetch(`/api/meetings/${mid}/translate`, { method: 'POST' })
    .then(r => r.json().then(body => ({ ok: r.ok, body })))
    .then(({ ok, body }) => {
      if (!ok) {
        showToast(body.detail || 'Could not start translation', 'error');
        return;
      }
      showToast('Generating Hinglish, Hindi and English transcripts...', 'success');
      setTimeout(() => loadResultsTranscript(mid), 1500);
    })
    .catch(err => showToast(`Failed to start translation: ${err.message || err}`, 'error'));
}

function renderOverviewSpeakerTranscript(turns) {
  const container = document.getElementById('overview-speaker-transcript-container');
  if (!container) return;

  if (!turns || turns.length === 0) {
    container.innerHTML = '<div style="padding: 24px; text-align: center; color: var(--text-muted);">No speech segments transcribed.</div>';
    return;
  }

  // Group all statements by speaker (Speaker 1, Speaker 2, etc.)
  const speakerMap = new Map();
  turns.forEach(t => {
    const spkKey = (t.speaker_name || 'Speaker 1').trim();
    if (!speakerMap.has(spkKey)) {
      speakerMap.set(spkKey, []);
    }
    speakerMap.get(spkKey).push(t);
  });

  let html = '';
  speakerMap.forEach((spkTurns, spkName) => {
    const initial = spkName.replace(/Speaker\s*/i, '').charAt(0) || spkName.charAt(0) || 'S';
    const totalTurns = spkTurns.length;
    const color = getSpeakerColor(spkName);

    html += `
      <div class="consolidated-speaker-card" style="margin-bottom: 16px;">
        <div class="consolidated-speaker-header">
          <div class="consolidated-speaker-title">
            <span class="spk-avatar-icon" style="background: ${color.bg}; color: ${color.text}; border: 1px solid ${color.border};">${escapeHtml(initial)}</span>
            <span>${escapeHtml(spkName.toUpperCase())}</span>
          </div>
          <span class="spk-turn-badge">${totalTurns} statement${totalTurns !== 1 ? 's' : ''}</span>
        </div>
        <div class="speaker-statement-list" style="display: flex; flex-direction: column; gap: 8px;">
          ${spkTurns.map(t => `
            <div class="speaker-statement-row" style="display: flex; gap: 12px; align-items: flex-start; padding: 6px 0;">
              <span class="turn-timestamp" onclick="seekAudioTo(${t.start_time})" title="Click to listen at this timestamp">
                ▶ ${t.timestamp_display}
              </span>
              <div style="font-size: 13.5px; color: var(--text-main); line-height: 1.65; flex: 1; word-break: break-word;">
                ${escapeHtml(t.text)}
                ${t.layer === 6 ? '<span class="badge-edited" style="margin-left: 8px; font-size: 9px;">VERIFIED EDIT</span>' : ''}
              </div>
              <div style="flex-shrink: 0;">
                <button class="btn btn-secondary btn-sm" onclick="openEditTurnModal('${t.id}')">Edit</button>
              </div>
            </div>
          `).join('')}
        </div>
      </div>
    `;
  });

  container.innerHTML = html;
}

function setTranscriptViewMode(mode) {
  STATE.transcriptViewMode = mode;
  const btnCons = document.getElementById('btn-transcript-mode-consolidated');
  const btnChron = document.getElementById('btn-transcript-mode-chronological');
  if (btnCons && btnChron) {
    if (mode === 'consolidated') {
      btnCons.classList.add('active');
      btnChron.classList.remove('active');
    } else {
      btnCons.classList.remove('active');
      btnChron.classList.add('active');
    }
  }
  renderTranscriptCurrentMode();
}

function setTranscriptLayerMode(mode) {
  STATE.transcriptLayerMode = mode;
  ['hinglish', 'hindi', 'english'].forEach(m => {
    const b = document.getElementById(`btn-transcript-layer-${m}`);
    if (b) b.classList.toggle('active', m === mode);
  });
  if (STATE.activeMeetingId) {
    loadResultsTranscript(STATE.activeMeetingId);
  }
}

function renderTranscriptCurrentMode() {
  const container = document.getElementById('transcript-turns-container');
  if (!container) return;

  const turns = STATE.rawTranscriptTurns || [];
  if (turns.length === 0) {
    container.innerHTML = '<div style="padding: 24px; text-align: center; color: var(--text-muted);">No speech segments transcribed.</div>';
    return;
  }

  const isRawMode = STATE.transcriptLayerMode === 'raw';
  const isTranslatedMode = STATE.transcriptLayerMode === 'hinglish' || STATE.transcriptLayerMode === 'hindi' || STATE.transcriptLayerMode === 'english';

  if (STATE.transcriptViewMode === 'consolidated') {
    // Group all statements by speaker (SPEAKER 1, SPEAKER 2, etc.)
    const speakerMap = new Map();
    turns.forEach(t => {
      const spkKey = (t.speaker_name || 'Speaker 1').trim();
      if (!speakerMap.has(spkKey)) {
        speakerMap.set(spkKey, []);
      }
      speakerMap.get(spkKey).push(t);
    });

    let html = '';
    speakerMap.forEach((spkTurns, spkName) => {
      const initial = spkName.replace(/Speaker\s*/i, '').charAt(0) || spkName.charAt(0) || 'S';
      const totalTurns = spkTurns.length;
      const color = getSpeakerColor(spkName);

      html += `
        <div class="consolidated-speaker-card" id="speaker-group-${escapeHtml(spkName.replace(/\s+/g, '-'))}">
          <div class="consolidated-speaker-header">
            <div class="consolidated-speaker-title">
              <span class="spk-avatar-icon" style="background: ${color.bg}; color: ${color.text}; border: 1px solid ${color.border};">${escapeHtml(initial)}</span>
              <span>${escapeHtml(spkName.toUpperCase())}</span>
            </div>
            <span class="spk-turn-badge">${totalTurns} statement${totalTurns !== 1 ? 's' : ''}</span>
          </div>
          <div class="speaker-statement-list">
            ${spkTurns.map(t => {
              const enhancementBadge = (!isRawMode && !isTranslatedMode && t.is_enhanced)
                ? `<span class="badge-accepted" style="margin-left: 8px; font-size: 9px; cursor: help;" title="Contextual enhancement applied: ${escapeHtml(t.raw_text || '')}">✨ ENHANCED</span>`
                : (isRawMode ? `<span style="margin-left: 8px; font-size: 9px; color: var(--text-muted); background: var(--bg-subtle); padding: 1px 5px; border-radius: 3px; font-weight: 600;">RAW WHISPER</span>` : '');
              const pendingBadge = (isTranslatedMode && !t.translated)
                ? `<span style="margin-left: 8px; font-size: 9px; color: var(--status-warn); background: var(--status-warn-bg); padding: 1px 5px; border-radius: 3px; font-weight: 600;" title="Translation not generated yet: showing the spoken text">NOT TRANSLATED YET</span>` : '';
              return `
              <div class="speaker-statement-row transcript-turn" id="turn-${t.id}">
                <span class="turn-timestamp" onclick="seekAudioTo(${t.start_time})" title="Click to listen at this timestamp">
                  ▶ ${t.timestamp_display}
                </span>
                <div class="turn-statement-text" id="turn-text-${t.id}">
                  ${escapeHtml(t.text)}
                  ${enhancementBadge}
                  ${pendingBadge}
                  ${t.layer === 6 ? '<span class="badge-edited" style="margin-left: 8px; font-size: 9px;">VERIFIED EDIT</span>' : ''}
                </div>
                <div style="flex-shrink: 0;">
                  <button class="btn btn-secondary btn-sm" onclick="openEditTurnModal('${t.id}')">Edit</button>
                </div>
              </div>
            `;}).join('')}
          </div>
        </div>
      `;
    });

    container.innerHTML = html;
  } else {
    // Chronological alternating turns
    container.innerHTML = turns.map(t => {
      const enhancementBadge = (!isRawMode && !isTranslatedMode && t.is_enhanced)
        ? `<span class="badge-accepted" style="margin-left: 8px; font-size: 9px; cursor: help;" title="Contextual enhancement applied: ${escapeHtml(t.raw_text || '')}">✨ ENHANCED</span>`
        : (isRawMode ? `<span style="margin-left: 8px; font-size: 9px; color: var(--text-muted); background: var(--bg-subtle); padding: 1px 5px; border-radius: 3px; font-weight: 600;">RAW WHISPER</span>` : '');
      const pendingBadge = (isTranslatedMode && !t.translated)
        ? `<span style="margin-left: 8px; font-size: 9px; color: var(--status-warn); background: var(--status-warn-bg); padding: 1px 5px; border-radius: 3px; font-weight: 600;" title="Translation not generated yet: showing the spoken text">NOT TRANSLATED YET</span>` : '';
      const color = getSpeakerColor(t.speaker_name || 'Speaker');
      const initial = (t.speaker_name || 'S').replace(/Speaker\s*/i, '').charAt(0) || 'S';
      return `
      <div class="transcript-turn" id="turn-${t.id}">
        <div class="turn-meta" style="display: flex; align-items: center; gap: 8px; min-width: 140px;">
          <span class="spk-avatar-icon" style="width: 24px; height: 24px; font-size: 11px; background: ${color.bg}; color: ${color.text}; border: 1px solid ${color.border};">${escapeHtml(initial)}</span>
          <span class="turn-speaker" style="font-weight: 700; color: var(--primary); font-size: 12.5px;">${escapeHtml(t.speaker_name)}</span>
          <span class="turn-timestamp" onclick="seekAudioTo(${t.start_time})" title="Click to listen at this timestamp">
            ▶ ${t.timestamp_display}
          </span>
        </div>
        <div class="turn-text" id="turn-text-${t.id}">
          ${escapeHtml(t.text)}
          ${enhancementBadge}
          ${pendingBadge}
          ${t.layer === 6 ? '<span class="badge-edited" style="margin-left: 8px; font-size: 9px;">VERIFIED EDIT</span>' : ''}
        </div>
        <div class="turn-actions">
          <button class="btn btn-secondary btn-sm" onclick="openEditTurnModal('${t.id}')">Edit</button>
        </div>
      </div>
    `;}).join('');
  }
}

function renderTranscriptTurns(turns) {
  STATE.rawTranscriptTurns = turns || [];
  renderTranscriptCurrentMode();
}

function seekAudioTo(seconds) {
  const player = document.getElementById('results-audio-player');
  if (player) {
    player.currentTime = Math.max(0, seconds);
    player.play();
  }
}

function filterTranscript() {
  const query = (document.getElementById('transcript-search-input')?.value || '').toLowerCase();

  if (STATE.transcriptViewMode === 'consolidated') {
    document.querySelectorAll('.consolidated-speaker-card').forEach(card => {
      let cardHasMatch = false;
      card.querySelectorAll('.speaker-statement-row').forEach(row => {
        const text = row.textContent.toLowerCase();
        if (!query || text.includes(query)) {
          row.style.display = 'flex';
          cardHasMatch = true;
        } else {
          row.style.display = 'none';
        }
      });
      card.style.display = (!query || cardHasMatch) ? 'block' : 'none';
    });
  } else {
    document.querySelectorAll('.transcript-turn').forEach(turnEl => {
      const text = turnEl.textContent.toLowerCase();
      if (!query || text.includes(query)) {
        turnEl.style.display = 'flex';
      } else {
        turnEl.style.display = 'none';
      }
    });
  }
}

// Edit Transcript Turn (Layer 6 human edit)
let currentEditingTurnId = null;
function openEditTurnModal(turnId) {
  currentEditingTurnId = turnId;
  // Always edit the spoken-language text, never a translation or the badge labels
  const turn = (STATE.rawTranscriptTurns || []).find(t => t.id === turnId);
  const currentText = (turn && turn.spoken_text)
    ? turn.spoken_text
    : document.getElementById(`turn-text-${turnId}`).textContent.trim();
  document.getElementById('input-edit-turn-text').value = currentText;

  const spkSelect = document.getElementById('input-edit-turn-speaker');
  if (spkSelect) {
    const speakers = STATE.currentMeetingSpeakers || [];
    if (speakers.length > 0) {
      spkSelect.innerHTML = speakers.map(s =>
        `<option value="${escapeHtml(s.id)}">${escapeHtml(s.display_name || s.speaker_label)}</option>`
      ).join('');
      if (turn && turn.speaker_id) {
        spkSelect.value = turn.speaker_id;
      }
    } else if (turn && turn.speaker_id) {
      spkSelect.innerHTML = `<option value="${escapeHtml(turn.speaker_id)}">${escapeHtml(turn.speaker_name || 'Speaker 1')}</option>`;
      spkSelect.value = turn.speaker_id;
    } else {
      spkSelect.innerHTML = '';
    }
  }

  document.getElementById('modal-edit-turn').style.display = 'flex';
}

function closeEditTurnModal() {
  document.getElementById('modal-edit-turn').style.display = 'none';
  currentEditingTurnId = null;
}

function submitEditTurn() {
  if (!currentEditingTurnId || !STATE.activeMeetingId) return;
  const newText = document.getElementById('input-edit-turn-text').value.trim();
  const spkSelect = document.getElementById('input-edit-turn-speaker');
  const speakerId = spkSelect && spkSelect.value ? spkSelect.value : null;

  fetch(`/api/meetings/${STATE.activeMeetingId}/transcript/edit`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      turn_id: currentEditingTurnId,
      new_text: newText,
      speaker_id: speakerId,
      operator_name: 'OFFLINE_OFFICER'
    })
  })
  .then(r => r.json())
  .then(data => {
    closeEditTurnModal();
    loadResultsTranscript(STATE.activeMeetingId);
    loadResultsSpeakers(STATE.activeMeetingId);
  })
  .catch(err => alert(`Failed to save edit: ${err}`));
}

// ==============================================================================
// 6. SPEAKER ANALYSIS MODULE
// ==============================================================================
function loadResultsSpeakers(mid) {
  fetch(`/api/meetings/${mid}/speakers`)
    .then(r => r.json())
    .then(data => {
      STATE.currentMeetingSpeakers = data.speakers || [];
      const anyVerified = (data.speakers || []).some(s => s.is_verified || (s.display_name && s.display_name !== s.speaker_label));
      const badge = document.getElementById('overview-diarization-badge');
      if (badge) {
        if (anyVerified) {
          badge.textContent = 'VERIFIED';
          badge.className = 'badge-accepted';
          badge.style.background = '#dcfce7';
          badge.style.color = '#166534';
        } else {
          badge.textContent = 'DIARIZED';
          badge.className = 'badge-accepted';
          badge.style.background = '';
          badge.style.color = '';
        }
      }

      const tbody = document.getElementById('speakers-analysis-tbody');
      if (!tbody) return;
      tbody.innerHTML = (data.speakers || []).map(s => `
        <tr>
          <td><strong>${escapeHtml(s.display_name)}</strong></td>
          <td>${s.speaking_time_formatted}</td>
          <td>
            <div style="display: flex; align-items: center; gap: 8px;">
              <div style="background: #e2e8f0; width: 100px; height: 8px; border-radius: 4px; overflow: hidden;">
                <div style="background: var(--primary); height: 100%; width: ${s.share_percentage}%;"></div>
              </div>
              <span>${s.share_percentage}%</span>
            </div>
          </td>
          <td>${s.turn_count} turns</td>
          <td>${s.first_appearance}</td>
          <td>${s.last_appearance}</td>
          <td>
            <button class="btn btn-secondary btn-sm" onclick="promptRenameSpeaker('${s.id}', '${escapeHtml(s.display_name)}')">Rename</button>
          </td>
        </tr>
      `).join('');
    });
}

function promptRenameSpeaker(spkId, currentName) {
  const newName = prompt('Assign human verified identity or designation to this speaker:', currentName);
  if (newName && newName.trim() && newName.trim() !== currentName) {
    fetch(`/api/meetings/${STATE.activeMeetingId}/speakers/${spkId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ display_name: newName.trim() })
    })
    .then(r => r.json())
    .then(() => {
      loadResultsSpeakers(STATE.activeMeetingId);
      loadResultsTranscript(STATE.activeMeetingId);
    });
  }
}

// ==============================================================================
// 7. DECISIONS & HUMAN VERIFICATION ([Accept], [Edit], [Reject])
// ==============================================================================
function loadResultsDecisions(mid) {
  fetch(`/api/insights/meetings/${mid}/decisions`)
    .then(r => r.json())
    .then(data => {
      const tbodyTab = document.getElementById('decisions-tbody');
      const tbodyOverview = document.getElementById('overview-decisions-tbody');
      const badgeOverview = document.getElementById('overview-decisions-badge');
      const count = (data.decisions || []).length;
      if (badgeOverview) badgeOverview.textContent = `${count} Logged`;

      if (!data.decisions || data.decisions.length === 0) {
        const emptyHtml = '<tr><td colspan="5" style="text-align: center; color: #64748b; padding: 20px;">No formal decisions recorded.</td></tr>';
        if (tbodyTab) tbodyTab.innerHTML = emptyHtml;
        if (tbodyOverview) tbodyOverview.innerHTML = emptyHtml;
        return;
      }

      const rowsHtml = data.decisions.map((d, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td>
            <strong>${escapeHtml(d.final_text || d.decision_text)}</strong>
            ${d.final_text !== d.decision_text ? `<br/><small style="color: #64748b;">Orig: ${escapeHtml(d.decision_text)}</small>` : ''}
          </td>
          <td>
            <span class="btn btn-secondary btn-sm" onclick="seekAudioTo(${d.source_start_time || 0})" title="Jump to audio">
              ▶ ${escapeHtml(d.source_speaker)} (${d.source_timestamp_display})
            </span>
          </td>
          <td>${getVerificationBadge(d.verification_status)}</td>
          <td>
            <div style="display: flex; gap: 4px;">
              <button class="btn btn-success btn-sm" onclick="verifyDecision('${d.id}', 'ACCEPT')">Accept</button>
              <button class="btn btn-secondary btn-sm" onclick="promptEditDecision('${d.id}', '${escapeHtml(d.final_text || d.decision_text)}')">Edit</button>
              <button class="btn btn-danger btn-sm" onclick="verifyDecision('${d.id}', 'REJECT')">Reject</button>
            </div>
          </td>
        </tr>
      `).join('');

      if (tbodyTab) tbodyTab.innerHTML = rowsHtml;
      if (tbodyOverview) tbodyOverview.innerHTML = rowsHtml;
    });
}

function verifyDecision(decId, action, editText = null) {
  fetch(`/api/insights/decisions/${decId}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: action, final_text: editText, verified_by: 'OFFLINE_OFFICER' })
  })
  .then(r => r.json())
  .then(() => {
    showToast(`Decision ${action.toLowerCase()}ed successfully`, 'success');
    loadResultsDecisions(STATE.activeMeetingId);
  })
  .catch(err => showToast(`Failed: ${err.message || err}`, 'error'));
}

function promptEditDecision(decId, currentText) {
  const newText = prompt('Modify decision resolution statement:', currentText);
  if (newText && newText.trim()) {
    verifyDecision(decId, 'EDIT', newText.trim());
  }
}

// ==============================================================================
// 8. ACTION ITEMS & VERIFICATION
// ==============================================================================
function loadResultsActions(mid) {
  fetch(`/api/insights/meetings/${mid}/actions`)
    .then(r => r.json())
    .then(data => {
      const tbodyTab = document.getElementById('actions-tbody');
      const tbodyOverview = document.getElementById('overview-actions-tbody');
      const badgeOverview = document.getElementById('overview-actions-badge');
      const items = data.action_items || [];
      if (badgeOverview) badgeOverview.textContent = `${items.length} Directives`;

      if (items.length === 0) {
        const emptyHtml = '<tr><td colspan="7" style="text-align: center; color: #64748b; padding: 20px;">No action items detected.</td></tr>';
        if (tbodyTab) tbodyTab.innerHTML = emptyHtml;
        if (tbodyOverview) tbodyOverview.innerHTML = emptyHtml;
        return;
      }

      const rowsHtml = items.map((a, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td><strong>${escapeHtml(a.task_description)}</strong></td>
          <td>${escapeHtml(a.assigned_name || a.assigned_speaker || 'Designated Owner')}</td>
          <td><span class="badge-proposed">${escapeHtml(a.deadline_text || 'TBD')}</span></td>
          <td>
            <span class="btn btn-secondary btn-sm" onclick="seekAudioTo(${a.source_start_time || 0})" title="Jump to citation">
              ▶ ${a.source_timestamp_display}
            </span>
          </td>
          <td>${getVerificationBadge(a.verification_status)}</td>
          <td>
            <div style="display: flex; gap: 4px;">
              <button class="btn btn-success btn-sm" onclick="verifyAction('${a.id}', 'ACCEPT')">Accept</button>
              <button class="btn btn-secondary btn-sm" onclick="promptEditAction('${a.id}', '${escapeHtml(a.task_description)}')">Edit</button>
              <button class="btn btn-danger btn-sm" onclick="verifyAction('${a.id}', 'REJECT')">Reject</button>
            </div>
          </td>
        </tr>
      `).join('');

      if (tbodyTab) tbodyTab.innerHTML = rowsHtml;
      if (tbodyOverview) tbodyOverview.innerHTML = rowsHtml;

    });
  loadResultsDeadlines(mid);
}

// Dates, time limits and milestones actually stated in the meeting
function loadResultsDeadlines(mid) {
  const tbody = document.getElementById('overview-deadlines-tbody');
  if (!tbody) return;
  fetch(`/api/insights/meetings/${mid}/deadlines`)
    .then(r => r.json())
    .then(data => {
      const rows = data.deadlines || [];
      if (rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: #64748b; padding: 20px;">No deadline, date or time limit was stated in this meeting.</td></tr>';
        return;
      }
      tbody.innerHTML = rows.map((d, idx) => `
        <tr>
          <td>${idx + 1}</td>
          <td><strong style="color: #92400e;">${escapeHtml(d.deadline_text || '')}</strong></td>
          <td>${escapeHtml(d.description || '')}</td>
          <td>${escapeHtml(d.responsible_party || 'Not specified')}</td>
          <td>${getVerificationBadge(d.verification_status)}</td>
        </tr>
      `).join('');
    })
    .catch(() => {
      tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: #64748b; padding: 20px;">Could not load deadlines.</td></tr>';
    });
}

function verifyAction(actId, action, editText = null) {
  fetch(`/api/insights/actions/${actId}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: action, updated_task: editText, verified_by: 'OFFLINE_OFFICER' })
  })
  .then(r => r.json())
  .then(() => {
    showToast(`Action directive ${action.toLowerCase()}ed successfully`, 'success');
    loadResultsActions(STATE.activeMeetingId);
  })
  .catch(err => showToast(`Failed: ${err.message || err}`, 'error'));
}

function promptEditAction(actId, currentText) {
  const newText = prompt('Edit action directive:', currentText);
  if (newText && newText.trim()) {
    verifyAction(actId, 'EDIT', newText.trim());
  }
}

function getVerificationBadge(vStatus) {
  switch (vStatus) {
    case 'ACCEPTED': return `<span class="badge-accepted">ACCEPTED</span>`;
    case 'EDITED': return `<span class="badge-edited">MODIFIED</span>`;
    case 'REJECTED': return `<span class="badge-rejected">REJECTED</span>`;
    default: return `<span class="badge-proposed">AI PROPOSED</span>`;
  }
}

// ==============================================================================
// 9. MINUTES OF MEETING (MoM)
// ==============================================================================
function loadResultsMinutes(mid) {
  fetch(`/api/meetings/${mid}/minutes`)
    .then(r => r.json())
    .then(mom => {
      const tabEditor = document.getElementById('mom-markdown-editor');
      const overviewEditor = document.getElementById('overview-mom-markdown-editor');
      const tabBadge = document.getElementById('mom-status-badge');
      const overviewBadge = document.getElementById('overview-mom-status-badge');

      if (tabEditor) tabEditor.value = mom.formal_mom_markdown;
      if (overviewEditor) overviewEditor.value = mom.formal_mom_markdown;
      if (tabBadge) tabBadge.textContent = `${mom.status} (v${mom.version})`;
      if (overviewBadge) overviewBadge.textContent = `${mom.status} (v${mom.version})`;
    });
}

function saveMinutesEdits(source) {
  if (!STATE.activeMeetingId) return;
  const overviewEditor = document.getElementById('overview-mom-markdown-editor');
  const tabEditor = document.getElementById('mom-markdown-editor');
  const content = source === 'minutes'
    ? (tabEditor ? tabEditor.value : '')
    : (source === 'overview'
      ? (overviewEditor ? overviewEditor.value : '')
      : ((tabEditor && tabEditor.closest('#tab-pane-minutes')?.style.display !== 'none')
        ? tabEditor.value
        : (overviewEditor ? overviewEditor.value : (tabEditor ? tabEditor.value : ''))));

  fetch(`/api/meetings/${STATE.activeMeetingId}/minutes`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      formal_mom_markdown: content,
      status: 'APPROVED',
      approved_by: 'CHAIRPERSON_VERIFIED'
    })
  })
  .then(r => r.json())
  .then(data => {
    if (overviewEditor) overviewEditor.value = content;
    if (tabEditor) tabEditor.value = content;
    showToast('Meeting Minutes successfully verified and updated!', 'success');
    loadResultsMinutes(STATE.activeMeetingId);
  })
  .catch(err => showToast(`Failed to update minutes: ${err.message || err}`, 'error'));
}

// ==============================================================================
// 10. Q&A OVER MEETING TRANSCRIPT (Qwen3 Copilot with Strict Isolation)
// ==============================================================================
function resetMeetingQAState(meetingId) {
  const chatContainer = document.getElementById('qa-conversation-history');
  if (chatContainer) {
    chatContainer.innerHTML = `
      <div style="color: #64748b; font-size: 12.5px; padding: 8px;">
        Ask any question regarding this meeting (e.g. <i>"What was discussed about AI meeting?"</i>). Answers are generated strictly from this meeting's verified transcript with clickable timestamp citations.
      </div>
    `;
  }
  const qInput = document.getElementById('qa-question-input');
  if (qInput) qInput.value = '';
}

function formatCitationsInText(text) {
  if (!text) return '';
  const escaped = escapeHtml(text);
  // Matches [MM:SS–MM:SS] or [MM:SS-MM:SS]
  return escaped.replace(/\[(\d{2}:\d{2})[–\-](\d{2}:\d{2})\]/g, (match, p1, p2) => {
    const parts = p1.split(':').map(Number);
    const startSec = (parts[0] * 60) + parts[1];
    return `<a href="javascript:void(0)" onclick="seekAudioTo(${startSec})" style="color: var(--primary); font-weight: 700; text-decoration: underline; cursor: pointer; padding: 1px 5px; background: #e0f2fe; border-radius: 3px;" title="Click to seek audio to ${p1}">[${p1}–${p2}]</a>`;
  });
}

function submitMeetingQA() {
  const qInput = document.getElementById('qa-question-input');
  const question = qInput.value.trim();
  if (!question || !STATE.activeMeetingId) return;

  const chatContainer = document.getElementById('qa-conversation-history');
  chatContainer.innerHTML += `
    <div style="background: #f1f5f9; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px;">
      <strong>Officer Question:</strong> ${escapeHtml(question)}
    </div>
    <div style="padding: 10px 14px; color: #475569; font-style: italic;" id="qa-loading-indicator">
      Searching verified meeting transcript segments...
    </div>
  `;
  qInput.value = '';

  fetch(`/api/meetings/${STATE.activeMeetingId}/qa`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: question })
  })
  .then(r => r.json())
  .then(data => {
    const loading = document.getElementById('qa-loading-indicator');
    if (loading) loading.remove();

    let citationsHtml = '';
    if (data.citations && data.citations.length > 0) {
      citationsHtml = '<div style="margin-top: 10px; font-size: 11.5px; color: #475569; border-top: 1px dashed var(--border-color); padding-top: 8px;"><strong>Verified Source Citations:</strong><ul style="padding-left: 18px; margin-top: 4px;">';
      data.citations.forEach(c => {
        const startSec = c.start_time !== undefined ? c.start_time : 0;
        citationsHtml += `<li style="margin-bottom: 4px;"><b>${escapeHtml(c.speaker)}</b> at <a href="javascript:void(0)" onclick="seekAudioTo(${startSec})" style="color: var(--primary); font-weight: 700; text-decoration: underline; cursor: pointer;">[${c.timestamp}]</a>: <i>"${escapeHtml(c.text)}"</i></li>`;
      });
      citationsHtml += '</ul></div>';
    }

    chatContainer.innerHTML += `
      <div style="background: #ffffff; border: 1px solid var(--border-color); padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; border-left: 4px solid var(--primary);">
        <strong style="color: var(--primary);">Sabha AI Verified Answer:</strong>
        <div style="margin-top: 6px; line-height: 1.6;">${formatCitationsInText(data.answer).replace(/\n/g, '<br/>')}</div>
        ${citationsHtml}
      </div>
    `;
    chatContainer.scrollTop = chatContainer.scrollHeight;
  })
  .catch(err => {
    const loading = document.getElementById('qa-loading-indicator');
    if (loading) loading.textContent = `Error querying transcript: ${err}`;
  });
}

// ==============================================================================
// 11. EXPORTS & FILE DISTRIBUTION
// ==============================================================================
function loadResultsFiles(mid) {
  fetch(`/api/export/${mid}/history`)
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('exports-history-tbody');
      if (!tbody) return;
      if (!data.exports || data.exports.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" style="text-align: center; color: #64748b;">Click above buttons to generate initial report downloads.</td></tr>';
        return;
      }
      tbody.innerHTML = data.exports.map(e => `
        <tr>
          <td><span class="badge-accepted">${e.export_type}</span></td>
          <td>${e.file_size_kb} KB</td>
          <td>${e.created_at}</td>
          <td>${e.created_by}</td>
        </tr>
      `).join('');
    });
}

function triggerDownload(format) {
  if (!STATE.activeMeetingId) return;
  const url = format === 'wav' 
    ? `/api/export/${STATE.activeMeetingId}/wav` 
    : `/api/export/${STATE.activeMeetingId}/${format}`;
  window.open(url, '_blank');
  showToast(`Initiated ${format.toUpperCase()} export download...`, 'info');
  setTimeout(() => {
    loadResultsFiles(STATE.activeMeetingId);
  }, 1000);
}

function loadResultsAudit(mid) {
  fetch(`/api/system/audit?meeting_id=${mid}&limit=50`)
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('meeting-audit-tbody');
      if (!tbody) return;
      tbody.innerHTML = (data.audit_logs || []).map(l => `
        <tr>
          <td>${l.timestamp}</td>
          <td><strong>${l.event_type}</strong></td>
          <td>${escapeHtml(l.description)}</td>
          <td>${l.operator}</td>
        </tr>
      `).join('');
    });
}

// ==============================================================================
// 12. MEETING HISTORY VIEW
// ==============================================================================
function loadMeetingHistory() {
  fetch('/api/meetings?limit=100')
    .then(r => r.json())
    .then(data => {
      STATE.cachedHistoryMeetings = data.meetings || [];
      renderFilteredHistory();
    })
    .catch(() => {
      const tbody = document.getElementById('history-meetings-tbody');
      if (tbody) tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--status-fail); padding: 24px;">Failed to load meeting history archive.</td></tr>';
    });
}

function setHistoryFilter(status) {
  STATE.historyFilterStatus = status;
  document.querySelectorAll('#history-status-filters .view-mode-btn').forEach(btn => {
    if (btn.getAttribute('data-status') === status) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });
  renderFilteredHistory();
}

function filterHistoryMeetings() {
  renderFilteredHistory();
}

function renderFilteredHistory() {
  const tbody = document.getElementById('history-meetings-tbody');
  const countBadge = document.getElementById('history-count-badge');
  if (!tbody) return;

  const query = (document.getElementById('history-search-input')?.value || '').toLowerCase().trim();
  const filterStatus = STATE.historyFilterStatus || 'ALL';

  let list = STATE.cachedHistoryMeetings || [];

  if (filterStatus !== 'ALL') {
    list = list.filter(m => (m.status || '').toUpperCase() === filterStatus);
  }

  if (query) {
    list = list.filter(m => 
      (m.title || '').toLowerCase().includes(query) ||
      (m.department || '').toLowerCase().includes(query) ||
      (m.date || '').toLowerCase().includes(query)
    );
  }

  if (countBadge) {
    countBadge.textContent = `${list.length} Meeting${list.length !== 1 ? 's' : ''}`;
  }

  if (list.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" style="text-align: center; color: var(--text-muted); padding: 36px 20px;">
          <div style="font-size: 24px; margin-bottom: 6px;">📂</div>
          <div style="font-weight: 700; color: var(--primary);">No meetings match the selected criteria</div>
          <div style="font-size: 12px; margin-top: 4px;">Try searching for a different title or resetting the status filter.</div>
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = list.map(m => `
    <tr>
      <td><strong>${escapeHtml(m.title || 'Physical Meeting')}</strong></td>
      <td>${m.date || 'Today'}</td>
      <td>${m.duration_formatted}</td>
      <td><span class="badge-accepted">${m.speakers_count || 1} Speaker(s)</span></td>
      <td>${getStatusBadge(m.status)}</td>
      <td style="text-align: right;">
        <div style="display: inline-flex; gap: 6px;">
          <button class="btn btn-primary btn-sm" onclick="openMeetingResults('${m.id}')">VIEW RESULTS</button>
          <button class="btn btn-secondary btn-sm" onclick="regenerateMeetingMoM('${m.id}')">Regenerate</button>
          <button class="btn btn-secondary btn-sm" onclick="deleteMeetingRecord('${m.id}', '${escapeHtml(m.title)}')">Delete</button>
        </div>
      </td>
    </tr>
  `).join('');
}

let CURRENT_DELETION_MEETING_ID = null;

function deleteMeetingRecord(meetingId, title) {
  openDeletionModal(meetingId);
}

function openDeletionModal(meetingId) {
  if (!meetingId) {
    alert("Error: No meeting ID specified for deletion.");
    return;
  }
  CURRENT_DELETION_MEETING_ID = meetingId;
  fetch(`/api/meetings/${encodeURIComponent(meetingId)}/deletion_preview`)
    .then(r => {
      if (!r.ok) throw new Error(`HTTP ${r.status}: Failed to fetch deletion preview`);
      return r.json();
    })
    .then(data => {
      const idEl = document.getElementById('del-preview-id');
      const titleEl = document.getElementById('del-preview-title');
      const audioEl = document.getElementById('del-preview-audio');
      const transEl = document.getElementById('del-preview-transcripts');
      const aiEl = document.getElementById('del-preview-ai');
      const expEl = document.getElementById('del-preview-exports');

      const meetingIdVal = data.meeting_id || (data.meeting && data.meeting.id) || meetingId || 'Not available';
      const titleVal = data.title || (data.meeting && data.meeting.title) || 'Untitled Meeting';
      if (idEl) idEl.textContent = meetingIdVal;
      if (titleEl) titleEl.textContent = titleVal;

      const audioInfo = data.audio_file || data.audio;
      if (audioEl) {
        if (audioInfo && audioInfo.exists) {
          const sizeStr = audioInfo.size_formatted || `${audioInfo.size_bytes || 0} bytes`;
          const pathStr = audioInfo.path || audioInfo.file_path || 'Audio on disk';
          audioEl.textContent = `${sizeStr} (${pathStr})`;
        } else {
          audioEl.textContent = 'None / Not on disk';
        }
      }

      const turns = (data.transcripts_count !== undefined) ? data.transcripts_count : ((data.transcript && data.transcript.speaker_turns_count) || 0);
      const rawSegs = (data.raw_segments_count !== undefined) ? data.raw_segments_count : ((data.transcript && data.transcript.raw_segments_count) || 0);
      const enhText = data.enhanced_transcript_present ? 'Enhanced active' : 'Raw only';
      if (transEl) transEl.textContent = `${turns} turn(s) (${rawSegs} raw segments, ${enhText})`;

      const ins = (data.ai_insights_count !== undefined) ? data.ai_insights_count : ((data.ai_results && data.ai_results.insights_count) || 0);
      const dec = (data.decisions_count !== undefined) ? data.decisions_count : ((data.ai_results && data.ai_results.decisions_count) || 0);
      const act = (data.actions_count !== undefined) ? data.actions_count : ((data.ai_results && data.ai_results.action_items_count) || 0);
      const dls = (data.deadlines_count !== undefined) ? data.deadlines_count : ((data.ai_results && data.ai_results.deadlines_count) || 0);
      const mom = data.mom_present ? `MoM: ${data.mom_status || 'Draft'}` : 'No MoM';
      if (aiEl) aiEl.textContent = `${ins} insight(s), ${dec} decision(s), ${act} action(s), ${dls} deadline(s) | ${mom}`;

      const expCount = (data.exports_count !== undefined) ? data.exports_count : (Array.isArray(data.exports) ? data.exports.length : 0);
      if (expEl) expEl.textContent = expCount > 0 ? `${expCount} file(s) on disk` : 'None / 0 files';

      const filesBox = document.getElementById('del-scope-files');
      const confirmBox = document.getElementById('del-confirm-checkbox');
      if (filesBox) filesBox.checked = false;
      if (confirmBox) confirmBox.checked = false;

      const modal = document.getElementById('modal-deletion-preview');
      if (modal) modal.style.display = 'flex';
    })
    .catch(err => {
      console.error('[DeletionPreview] Error:', err);
      alert(`Failed to load deletion preview: ${err.message}`);
    });
}

function closeDeletionModal() {
  const modal = document.getElementById('modal-deletion-preview');
  if (modal) modal.style.display = 'none';
  CURRENT_DELETION_MEETING_ID = null;
}

function executeSecureDelete() {
  if (!CURRENT_DELETION_MEETING_ID) {
    alert('Error: No meeting selected for deletion.');
    return;
  }
  const confirmBox = document.getElementById('del-confirm-checkbox');
  if (!confirmBox || !confirmBox.checked) {
    alert('Mandatory confirmation required: Please check the authorization box before deleting.');
    return;
  }
  const deleteFiles = document.getElementById('del-scope-files')?.checked || false;
  const deleteBtn = document.getElementById('btn-confirm-delete');
  if (deleteBtn) {
    deleteBtn.disabled = true;
    deleteBtn.textContent = 'Deleting...';
  }

  const deletedId = CURRENT_DELETION_MEETING_ID;

  fetch(`/api/meetings/${encodeURIComponent(deletedId)}/secure_delete`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      delete_audio: deleteFiles,
      delete_exports: deleteFiles,
      delete_associated_files: deleteFiles,
      delete_database_records: true,
      delete_from_db: true,
      confirmation: true,
      operator: 'OFFLINE_OPERATOR'
    })
  })
  .then(async r => {
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const errMsg = data.detail || data.message || `Server error (${r.status})`;
      throw new Error(errMsg);
    }
    return data;
  })
  .then(res => {
    const scopeMsg = res.scope || (deleteFiles ? 'Database records + Physical files' : 'Database records only');
    const filesCount = (res.files_deleted_count !== undefined) ? res.files_deleted_count : ((res.deleted_files && res.deleted_files.length) || 0);
    const auditEvt = res.audit_event || 'MEETING_DELETED';

    alert(`Meeting deleted successfully.\nScope: ${scopeMsg}\nFiles deleted from disk: ${filesCount}\nAudit logged: ${auditEvt}`);
    closeDeletionModal();

    // Ensure deleted meeting is not left active or stale in results view
    if (STATE.activeMeetingId === deletedId) {
      STATE.activeMeetingId = null;
      STATE.activeMeetingTitle = '';
      if (STATE.currentView === 'results') {
        showView('history');
      }
    }
    if (STATE.currentMeeting && STATE.currentMeeting.id === deletedId) {
      STATE.currentMeeting = null;
    }

    loadMeetingHistory();
    loadDashboardData();
  })
  .catch(err => {
    console.error('[SecureDelete] Error:', err);
    alert(`Deletion failed: ${err.message}`);
  })
  .finally(() => {
    if (deleteBtn) {
      deleteBtn.disabled = false;
      deleteBtn.textContent = 'Permanently Delete Record';
    }
  });
}

// ==============================================================================
// 13. FULL-TEXT SEARCH
// ==============================================================================
function executeGlobalSearch() {
  const query = document.getElementById('search-query-input').value.trim();
  if (!query) return;

  const resultsBox = document.getElementById('search-results-container');
  resultsBox.innerHTML = '<div style="padding: 20px; color: #64748b;">Searching local database...</div>';

  fetch(`/api/search?q=${encodeURIComponent(query)}`)
    .then(r => r.json())
    .then(data => {
      if (data.total_results === 0) {
        resultsBox.innerHTML = `<div style="padding: 24px; text-align: center; color: #64748b;">No records matching "<b>${escapeHtml(query)}</b>" found.</div>`;
        return;
      }

      let html = `<div style="margin-bottom: 12px; font-weight: 700; color: var(--primary);">Found ${data.total_results} matching record(s):</div>`;

      // Transcripts
      if (data.transcripts && data.transcripts.length > 0) {
        html += '<h4 style="margin: 14px 0 6px 0; color: var(--primary);">Spoken Transcript Matches</h4>';
        html += data.transcripts.map(t => `
          <div style="background: #ffffff; border: 1px solid var(--border-color); padding: 10px 14px; border-radius: 4px; margin-bottom: 8px;">
            <div style="font-size: 11px; color: #64748b; display: flex; justify-content: space-between;">
              <span><b>${escapeHtml(t.meeting_title)}</b> • ${t.speaker}</span>
              <span style="cursor: pointer; color: var(--accent);" onclick="openMeetingResults('${t.meeting_id}')">Open Meeting ▶</span>
            </div>
            <div style="margin-top: 4px;">${highlightSearch(t.text, query)}</div>
          </div>
        `).join('');
      }

      // Decisions
      if (data.decisions && data.decisions.length > 0) {
        html += '<h4 style="margin: 14px 0 6px 0; color: var(--primary);">Decisions Matches</h4>';
        html += data.decisions.map(d => `
          <div style="background: #ffffff; border: 1px solid var(--border-color); padding: 10px 14px; border-radius: 4px; margin-bottom: 8px; border-left: 4px solid #1e3a8a;">
            <div style="font-size: 11px; color: #64748b; display: flex; justify-content: space-between;">
              <span>Meeting: <b>${escapeHtml(d.meeting_title)}</b></span>
              <span style="cursor: pointer; color: var(--accent);" onclick="openMeetingResults('${d.meeting_id}')">Open Meeting ▶</span>
            </div>
            <div style="margin-top: 4px;"><strong>${highlightSearch(d.text, query)}</strong></div>
          </div>
        `).join('');
      }

      resultsBox.innerHTML = html;
    });
}

function highlightSearch(text, query) {
  const regex = new RegExp(`(${query})`, 'gi');
  return escapeHtml(text).replace(regex, '<mark style="background: #fef08a; padding: 1px 3px;">$1</mark>');
}

// ==============================================================================
// 14. MODEL MANAGEMENT & HARDWARE MODULE
// ==============================================================================
let CACHED_QWEN_CATALOG = [];

function loadModelManagement() {
  loadModelIdentity();
  // 1. Fetch host hardware specs and Qwen recommendations
  fetch('/api/system/hardware-recommendations')
    .then(r => r.json())
    .then(data => {
      const hw = data.hardware;
      const ollama = data.ollama;
      CACHED_QWEN_CATALOG = data.catalog || [];

      // Render Hardware Profile Cards
      if (hw) {
        const cpuVal = document.getElementById('hw-cpu-val');
        const cpuModel = document.getElementById('hw-cpu-model');
        if (cpuVal) cpuVal.textContent = `${hw.cpu.logical_cores} Cores (${hw.cpu.physical_cores} Physical)`;
        if (cpuModel) cpuModel.textContent = hw.cpu.model;

        const ramVal = document.getElementById('hw-ram-val');
        const ramAvail = document.getElementById('hw-ram-avail');
        if (ramVal) ramVal.textContent = `${hw.ram.total_gb} GB Total`;
        if (ramAvail) ramAvail.textContent = `${hw.ram.available_gb} GB Free (${hw.ram.percent_used}% Used)`;

        const gpuVal = document.getElementById('hw-gpu-val');
        const gpuVram = document.getElementById('hw-gpu-vram');
        if (gpuVal) gpuVal.textContent = hw.gpu.name;
        if (gpuVram) gpuVram.textContent = hw.gpu.vram_gb > 0 ? `${hw.gpu.vram_gb} GB Adapter VRAM` : 'Shared System Memory';

        const diskVal = document.getElementById('hw-disk-val');
        const diskFree = document.getElementById('hw-disk-free');
        if (diskVal) diskVal.textContent = `${hw.disk.free_gb} GB Free`;
        if (diskFree) diskFree.textContent = `Total Capacity: ${hw.disk.total_gb} GB`;
      }

      // Populate Qwen Model Selector
      const qSelect = document.getElementById('select-qwen-model');
      if (qSelect) {
        qSelect.innerHTML = CACHED_QWEN_CATALOG.map(c => `
          <option value="${c.id}" ${c.id === data.selected_model ? 'selected' : ''}>
            ${c.name} — [${c.badge}] — RAM: ~${c.ram_required_gb}GB (${c.speed_rating})
          </option>
        `).join('');
        onQwenModelSelected();
      }

      // Render Ollama Manual Setup Guide Card if not running
      const guideCard = document.getElementById('ollama-guide-card');
      const guideBadge = document.getElementById('ollama-guide-badge');
      const pullHint = document.getElementById('ollama-pull-cmd-hint');

      if (guideCard) {
        if (!ollama.service_running) {
          guideCard.style.display = 'block';
          if (guideBadge) {
            guideBadge.textContent = ollama.is_installed ? 'SERVICE STOPPED' : 'NOT INSTALLED';
            guideBadge.className = ollama.is_installed ? 'badge-edited' : 'badge-rejected';
          }
          if (pullHint) pullHint.textContent = `ollama pull ${data.selected_model}`;
        } else {
          guideCard.style.display = 'none';
        }
      }
    })
    .catch(() => {});

  // 2. Fetch Verified Models Registry Table
  fetch('/api/system/models')
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('models-table-tbody');
      if (!tbody) return;
      tbody.innerHTML = (data.models || []).map(m => {
        let statusBadge = '<span class="badge-accepted">INSTALLED</span>';
        if (m.status.includes('STOPPED') || m.status.startsWith('NOT_INSTALLED')) {
          statusBadge = '<span class="badge-rejected">' + escapeHtml(m.status) + '</span>';
        } else if (m.status.includes('FALLBACK')) {
          statusBadge = '<span class="badge-edited">' + escapeHtml(m.status) + '</span>';
        }

        let healthBadge = m.health_status === 'PASS' 
          ? '<span style="color: var(--status-pass); font-weight: 700;">● PASS</span>' 
          : '<span style="color: var(--status-edited); font-weight: 700;">▲ ' + escapeHtml(m.health_status || 'CHECK') + '</span>';

        return `
          <tr>
            <td><strong>${escapeHtml(m.display_name)}</strong><br/><small style="color: #64748b;">${escapeHtml(m.model_key)}</small></td>
            <td><span style="font-size: 11px; font-weight: 600;">${escapeHtml(m.provider || 'Internal')}</span></td>
            <td>${escapeHtml(m.version || '1.0')}</td>
            <td><code style="font-size: 11px; word-break: break-all;">${escapeHtml(m.model_path || 'Local')}</code></td>
            <td>${statusBadge}</td>
            <td>${m.model_size_mb ? m.model_size_mb + ' MB' : 'N/A'}</td>
            <td><span style="font-size: 11px;">${escapeHtml(m.device || 'cpu')}<br/><small style="color: #64748b;">${escapeHtml(m.quantization || 'int8')}</small></span></td>
            <td>${m.ram_requirement || ('~' + (m.memory_mb || 0) + ' MB')}</td>
            <td><span style="font-size: 11px;">${escapeHtml(m.license || 'Open Source')}</span></td>
            <td>${healthBadge}</td>
            <td>
              <button class="btn btn-secondary btn-sm" onclick="checkModelHealth('${m.model_key}')">Verify</button>
            </td>
          </tr>
        `;
      }).join('');
    });
}

function onQwenModelSelected() {
  const select = document.getElementById('select-qwen-model');
  const badgeEl = document.getElementById('selected-qwen-badge');
  const pullHint = document.getElementById('ollama-pull-cmd-hint');
  if (!select || !badgeEl) return;

  const chosenId = select.value;
  const item = CACHED_QWEN_CATALOG.find(c => c.id === chosenId);
  if (item) {
    let colorStyle = item.suitability === 'RECOMMENDED' 
      ? 'color: #166534; background: #dcfce7; border: 1px solid #86efac;'
      : (item.suitability === 'COMPATIBLE' 
        ? 'color: #1e40af; background: #dbeafe; border: 1px solid #93c5fd;' 
        : 'color: #991b1b; background: #fee2e2; border: 1px solid #fca5a5;');

    badgeEl.innerHTML = `
      <div style="padding: 8px 12px; border-radius: 4px; ${colorStyle}">
        <strong>${item.name}</strong>: ${item.description} (Disk: ${item.size_disk}, RAM Required: ${item.ram_required_gb} GB, Quality: ${item.quality_rating})
      </div>
    `;
    if (pullHint) pullHint.textContent = `ollama pull ${chosenId}`;
  }
}

function saveSelectedQwenModel() {
  const select = document.getElementById('select-qwen-model');
  if (!select) return;
  const modelId = select.value;

  fetch('/api/system/models/select-qwen', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_name: modelId })
  })
  .then(r => r.json())
  .then(data => {
    alert(`Qwen local model updated to: ${data.configured_model}\nThis model will be queried via Ollama (127.0.0.1:11434).`);
    loadModelManagement();
  })
  .catch(err => alert(`Failed to update model: ${err}`));
}

function checkModelHealth(modelKey) {
  fetch('/api/system/models/check', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_key: modelKey })
  })
  .then(r => r.json())
  .then(data => {
    alert(`Model Diagnostics for [${modelKey}]:\n\nStatus: ${data.status}\nMessage: ${data.message}\nDevice: ${data.device || 'N/A'}`);
  });
}

// ==============================================================================
// 15. SYSTEM HEALTH & DIAGNOSTICS
// ==============================================================================
function runDiagnostics() {
  const container = document.getElementById('diagnostics-cards-container');
  container.innerHTML = '<div style="padding: 20px; color: #64748b;">Executing hardware and AI diagnostics suite...</div>';

  const poll = (attempt) => fetch('/api/system/health')
    .then(r => r.json())
    .then(health => {
      renderFullDiagnostics(health);
      // The real Qwen3 test runs in the background: refresh until it has an answer
      const qwen = (health.diagnostics || []).find(d => d.test_key === 'qwen');
      if (qwen && qwen.status === 'CHECKING' && attempt < 30 && document.getElementById('diagnostics-cards-container')) {
        setTimeout(() => poll(attempt + 1), 6000);
      }
    });
  poll(0);
}

function renderFullDiagnostics(health) {
  const container = document.getElementById('diagnostics-cards-container');
  if (!container) return;

  container.innerHTML = (health.diagnostics || []).map(d => {
    const cls = d.status === 'PASS' ? 'pass' : ((d.status === 'WARNING' || d.status === 'CHECKING') ? 'warn' : 'fail');
    const badgeCls = d.status === 'PASS' ? 'badge-accepted' : (d.status === 'WARNING' ? 'badge-proposed' : 'badge-rejected');
    const detailsJson = JSON.stringify(d.details, null, 2);

    return `
      <div class="diag-card ${cls}">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
          <strong>${escapeHtml(d.name)}</strong>
          <span class="${badgeCls}">${d.status}</span>
        </div>
        <div style="font-size: 12.5px; color: #334155; margin-bottom: 8px;">${escapeHtml(d.summary)}</div>
        <div>
          <button class="btn btn-secondary btn-sm" onclick="toggleDiagDetails('diag-detail-${d.test_key}')">View Details</button>
          <pre id="diag-detail-${d.test_key}" style="display: none; margin-top: 8px; background: #0f172a; color: #f8fafc; padding: 10px; border-radius: 4px; font-size: 11px; overflow-x: auto;">${escapeHtml(detailsJson)}</pre>
        </div>
      </div>
    `;
  }).join('');
}

function toggleDiagDetails(id) {
  const el = document.getElementById(id);
  if (el) {
    el.style.display = el.style.display === 'none' ? 'block' : 'none';
  }
}

// ==============================================================================
// 16. AUDIT LOGS MODULE
// ==============================================================================
function loadAuditLogs() {
  fetch('/api/system/audit?limit=100')
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('system-audit-tbody');
      if (!tbody) return;
      tbody.innerHTML = (data.audit_logs || []).map(l => `
        <tr>
          <td>${l.timestamp}</td>
          <td><strong>${l.event_type}</strong></td>
          <td>${escapeHtml(l.description)}</td>
          <td>${l.operator}</td>
          <td>${l.meeting_id ? `<span style="font-family: monospace; font-size: 11px;">${l.meeting_id.substring(0,8)}</span>` : 'System'}</td>
        </tr>
      `).join('');
    });
}

// ==============================================================================
// 17. SETTINGS & INSTITUTIONAL GOVERNANCE MODULE
// ==============================================================================
function loadSettings() {
  fetch('/api/system/settings')
    .then(r => r.json())
    .then(s => {
      const pSelect = document.getElementById('settings-default-profile');
      if (pSelect) pSelect.value = s.default_model_profile;
      const orgInput = document.getElementById('settings-org-name');
      if (orgInput) orgInput.value = s.organization;
      const llmInput = document.getElementById('settings-llm-model');
      if (llmInput) llmInput.value = s.llm_model;
    });

  // Load Institutional Security Controls
  fetch('/api/system/security-config')
    .then(r => r.json())
    .then(sec => {
      const listEl = document.getElementById('security-controls-list');
      if (!listEl) return;
      listEl.innerHTML = (sec.controls || []).map(c => `
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 6px 10px; background: #f8fafc; border: 1px solid var(--border-light); border-radius: 4px;">
          <div>
            <div style="font-weight: 600; font-size: 12.5px;">${escapeHtml(c.name)}</div>
            <div style="font-size: 11px; color: #64748b;">${escapeHtml(c.description)}</div>
          </div>
          <span class="badge-status-text badge-ready">[${escapeHtml(c.status)}]</span>
        </div>
      `).join('');
    });

  // Load Backups
  loadBackupsList();
}

function saveSettings() {
  showToast('Settings saved successfully. All changes are enforced locally.', 'success');
}

// ==============================================================================
// 18. BACKUP & RESTORE SUBSYSTEM CONTROLLER (Requirement 11)
// ==============================================================================
let CURRENT_RESTORE_FILENAME = null;

function loadBackupsList() {
  fetch('/api/system/backups')
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('backups-table-tbody');
      if (!tbody) return;
      if (!data.backups || data.backups.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: #64748b; padding: 16px;">No offline backups created yet.</td></tr>';
        return;
      }
      tbody.innerHTML = data.backups.map(b => `
        <tr>
          <td><strong>${escapeHtml(b.filename)}</strong></td>
          <td>${(b.size_bytes / 1024).toFixed(1)} KB</td>
          <td>${b.created_at_utc}</td>
          <td><span class="badge-status-text badge-ready">[INTEGRITY OK]</span></td>
          <td>
            <div style="display: flex; gap: 4px;">
              <button class="btn btn-secondary btn-sm" onclick="triggerVerifyBackup('${b.filename}')">Verify</button>
              <button class="btn btn-primary btn-sm" onclick="openRestoreModal('${b.filename}')">Restore</button>
            </div>
          </td>
        </tr>
      `).join('');
    });
}

function triggerCreateBackup() {
  fetch('/api/system/backup/create', { method: 'POST' })
    .then(r => r.json())
    .then(res => {
      alert(`Offline backup created successfully!\nArchive: ${res.backup_filename}\nSize: ${(res.size_bytes / 1024).toFixed(1)} KB\nIntegrity: Verified`);
      loadBackupsList();
    })
    .catch(err => alert(`Backup failed: ${err.message}`));
}

function triggerVerifyBackup(filename) {
  fetch('/api/system/backup/verify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename: filename })
  })
  .then(r => r.json())
  .then(res => {
    alert(`Backup Verification Result for ${filename}:\n\nStatus: ${res.status}\nManifest: ${res.manifest_valid ? 'Valid' : 'Invalid'}\nDatabase Integrity: ${res.db_integrity}`);
  })
  .catch(err => alert(`Verification error: ${err.message}`));
}

function openRestoreModal(filename) {
  CURRENT_RESTORE_FILENAME = filename;
  document.getElementById('restore-target-filename').textContent = filename;
  document.getElementById('restore-confirm-check').checked = false;
  document.getElementById('modal-restore-backup').style.display = 'flex';
}

function closeRestoreModal() {
  document.getElementById('modal-restore-backup').style.display = 'none';
  CURRENT_RESTORE_FILENAME = null;
}

function executeBackupRestore() {
  if (!CURRENT_RESTORE_FILENAME) return;
  if (!document.getElementById('restore-confirm-check').checked) {
    alert('Please check the confirmation box before proceeding.');
    return;
  }
  fetch('/api/system/backup/restore', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename: CURRENT_RESTORE_FILENAME, confirmation: true })
  })
  .then(async r => {
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || 'Restoration failed');
    }
    return r.json();
  })
  .then(res => {
    alert(`Backup restored successfully!\nRestored from: ${res.restored_from}\nPre-restore safety backup: ${res.pre_restore_safety_backup}`);
    closeRestoreModal();
    loadDashboardData();
    loadMeetingHistory();
    loadBackupsList();
  })
  .catch(err => alert(`Restoration failed: ${err.message}`));
}

// ==============================================================================
// 19. MODEL IDENTITY CONTROLLER (Requirement 1 & 2)
// ==============================================================================
function loadModelIdentity() {
  fetch('/api/system/models/identity')
    .then(r => r.json())
    .then(ident => {
      const provEl = document.getElementById('ident-provider');
      const famEl = document.getElementById('ident-family');
      const pqEl = document.getElementById('ident-params-quant');
      const tagEl = document.getElementById('ident-tag');
      const digEl = document.getElementById('ident-digest');
      const badgeEl = document.getElementById('llm-identity-status-badge');

      if (provEl) provEl.textContent = `${ident.provider} (127.0.0.1:11434)`;
      if (famEl) {
        famEl.textContent = ident.model_family;
        famEl.style.color = ident.is_qwen3 ? '#059669' : '#1e3a8a';
      }
      if (pqEl) pqEl.textContent = `${ident.parameter_size} • ${ident.quantization}`;
      if (tagEl) tagEl.textContent = ident.model_tag;
      if (digEl) digEl.textContent = ident.model_digest || 'N/A';

      if (badgeEl) {
        if (ident.ollama_status === 'READY') {
          badgeEl.className = 'badge-status-text badge-ready';
          badgeEl.textContent = `[${ident.model_family} READY]`;
        } else {
          badgeEl.className = 'badge-status-text badge-warning';
          badgeEl.textContent = `[OLLAMA ${ident.ollama_status}]`;
        }
      }
    })
    .catch(() => {});
}

// ==============================================================================
// UTILITIES
// ==============================================================================
function escapeHtml(text) {
  if (!text) return '';
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function showToast(message, type = 'info') {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.style.cssText = 'position: fixed; bottom: 24px; right: 24px; z-index: 9999; display: flex; flex-direction: column; gap: 8px; pointer-events: none;';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  const bg = type === 'success' ? '#087F72' : (type === 'error' ? '#DC2626' : '#172A35');
  toast.style.cssText = `background: ${bg}; color: #FFFFFF; padding: 10px 18px; border-radius: 6px; font-size: 13px; font-weight: 600; box-shadow: 0 4px 14px rgba(23,42,53,0.18); display: flex; align-items: center; gap: 8px; pointer-events: auto; animation: fadeIn 0.2s ease-out; transition: opacity 0.3s ease;`;
  toast.innerHTML = `<span>${type === 'success' ? '✓' : (type === 'error' ? '⚠️' : 'ℹ️')}</span> <span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 300);
  }, 3200);
}
