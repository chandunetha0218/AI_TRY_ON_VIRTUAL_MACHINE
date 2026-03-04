/**
 * AI Virtual Try-On — Frontend JavaScript Application
 * 
 * Responsibilities:
 *  1. File upload handling and preview rendering
 *  2. Form submission → POST /api/v1/tasks/generate
 *  3. Polling loop → GET /api/v1/tasks/{id}/status every 3 seconds
 *  4. DOM state machine: idle → processing → done | error
 *  5. Navbar scroll behavior
 *  6. Drag-and-drop image upload
 */

// ── Configuration ──────────────────────────────────────────────────────────────
const API_BASE_URL = 'http://localhost:8000';   // Change to your deployed API URL
const POLL_INTERVAL_MS = 3000;                  // Poll status every 3 seconds
const MAX_POLL_ATTEMPTS = 200;                  // 200 × 3s = 10 minutes max

// ── State ──────────────────────────────────────────────────────────────────────
let currentTaskId = null;
let pollTimer = null;
let pollAttempts = 0;
let personFile = null;
let faceFile = null;
let garmentFiles = [];

// ── DOM References ─────────────────────────────────────────────────────────────
const vtonForm = document.getElementById('vton-form');
const generateBtn = document.getElementById('generate-btn');
const generateBtnText = document.getElementById('generate-btn-text');
const generateBtnLoading = document.getElementById('generate-btn-loading');

const personFileInput = document.getElementById('person-file-input');
const faceFileInput = document.getElementById('face-file-input');
const garmentFileInput = document.getElementById('garment-file-input');

const personUploadZone = document.getElementById('person-upload-zone');
const faceUploadZone = document.getElementById('face-upload-zone');
const garmentUploadZone = document.getElementById('garment-upload-zone');

// Result panel states
const resultsIdle = document.getElementById('results-idle');
const resultsProcessing = document.getElementById('results-processing');
const resultsDone = document.getElementById('results-done');
const resultsError = document.getElementById('results-error');

// Processing step indicators
const procStepB = document.getElementById('proc-step-b');
const procStepC = document.getElementById('proc-step-c');
const procStepD = document.getElementById('proc-step-d');

// ══════════════════════════════════════════════════════════════════════════════
// FILE UPLOAD HANDLING
// ══════════════════════════════════════════════════════════════════════════════

/**
 * Handles file selection (from click or drag-and-drop) for a given upload target.
 * Generates a preview and updates the form validation state.
 */
function handleFileSelect(file, type) {
    if (!file || !file.type.startsWith('image/')) {
        showToast('Please select a valid image file (JPG, PNG, WebP).');
        return;
    }

    if (type === 'person') {
        personFile = file;
        showImagePreview(file, 'person-preview-img', 'person-preview-wrap', 'person-upload-zone');
        document.getElementById('person-upload-card').classList.add('has-image');
    } else if (type === 'face') {
        faceFile = file;
        showImagePreview(file, 'face-preview-img', 'face-preview-wrap', 'face-upload-zone');
        document.getElementById('face-upload-card').classList.add('has-image');
    } else {
        garmentFiles.push(file);
        renderGarmentThumbnails();
        document.getElementById('garment-preview-wrap').classList.remove('hidden');
        document.getElementById('garment-upload-zone').classList.add('hidden');
        document.getElementById('garment-upload-card').classList.add('has-image');
    }

    validateForm();
}

function showImagePreview(file, imgId, wrapId, zoneId) {
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById(imgId).src = e.target.result;
        document.getElementById(wrapId).classList.remove('hidden');
        document.getElementById(zoneId).classList.add('hidden');
    };
    reader.readAsDataURL(file);
}

/**
 * Removes the selected image and resets the upload zone for that type.
 */
window.removeImage = function (type) {
    if (type === 'person') {
        personFile = null;
        document.getElementById('person-file-input').value = '';
        document.getElementById('person-preview-wrap').classList.add('hidden');
        document.getElementById('person-upload-zone').classList.remove('hidden');
        document.getElementById('person-upload-card').classList.remove('has-image');
    } else if (type === 'face') {
        faceFile = null;
        document.getElementById('face-file-input').value = '';
        document.getElementById('face-preview-wrap').classList.add('hidden');
        document.getElementById('face-upload-zone').classList.remove('hidden');
        document.getElementById('face-upload-card').classList.remove('has-image');
    } else {
        garmentFiles = [];
        document.getElementById('garment-file-input').value = '';
        document.getElementById('garment-thumbnails').innerHTML = '';
        document.getElementById('garment-preview-wrap').classList.add('hidden');
        document.getElementById('garment-upload-zone').classList.remove('hidden');
        document.getElementById('garment-upload-card').classList.remove('has-image');
    }
    validateForm();
};

function renderGarmentThumbnails() {
    const container = document.getElementById('garment-thumbnails');
    container.innerHTML = '';
    garmentFiles.forEach((file, index) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const div = document.createElement('div');
            div.className = 'multi-preview-item';
            div.innerHTML = `
                <img src="${e.target.result}" alt="Garment ${index + 1}">
                <button type="button" class="remove-btn" onclick="removeSingleGarment(${index}); event.stopPropagation();">✕</button>
            `;
            container.appendChild(div);
        };
        reader.readAsDataURL(file);
    });
}

window.removeSingleGarment = function (index) {
    garmentFiles.splice(index, 1);
    if (garmentFiles.length === 0) {
        window.removeImage('garment');
    } else {
        renderGarmentThumbnails();
    }
    validateForm();
}

function validateForm() {
    generateBtn.disabled = !(personFile && garmentFiles.length > 0);
}

// File input event listeners
personFileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFileSelect(e.target.files[0], 'person');
});

faceFileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFileSelect(e.target.files[0], 'face');
});

garmentFileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        Array.from(e.target.files).forEach(file => handleFileSelect(file, 'garment'));
    }
});

// ── Web Camera Logic ──────────────────────────────────────────────────────────
let cameraStream = null;
let currentCameraType = null; // 'person' or 'face'

window.openCamera = async function (type) {
    currentCameraType = type;
    document.getElementById('camera-title').textContent = type === 'face' ? 'Take Face Photo' : 'Take Body Photo';

    // Try to get media
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }
        });
        const videoElement = document.getElementById('camera-video');
        videoElement.srcObject = cameraStream;

        document.getElementById('camera-modal').classList.remove('hidden');
    } catch (err) {
        console.error("Camera access error:", err);
        showToast("Could not access camera. Please check permissions or use 'Upload File' instead.");
    }
};

window.closeCamera = function () {
    document.getElementById('camera-modal').classList.add('hidden');
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
    currentCameraType = null;
};

window.takePhoto = function () {
    if (!cameraStream) return;

    const video = document.getElementById('camera-video');
    const canvas = document.getElementById('camera-canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext('2d');
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob((blob) => {
        const file = new File([blob], `camera_capture_${Date.now()}.jpg`, { type: 'image/jpeg' });
        handleFileSelect(file, currentCameraType);
        closeCamera();
    }, 'image/jpeg', 0.9);
};

// ── Garment Gallery Logic ─────────────────────────────────────────────────────
window.toggleGarmentGallery = function (e) {
    if (e) e.stopPropagation();
    const gallery = document.getElementById('garment-gallery');
    gallery.classList.toggle('hidden');
};

window.selectSampleGarment = async function (url) {
    try {
        const response = await fetch(url);
        if (!response.ok) throw new Error("Failed to fetch image");

        const blob = await response.blob();
        const file = new File([blob], 'sample_garment.jpg', { type: blob.type });
        handleFileSelect(file, 'garment');

        // Hide the gallery again after selection
        document.getElementById('garment-gallery').classList.add('hidden');
    } catch (err) {
        console.error("Error loading sample garment:", err);
        showToast("Failed to load sample garment.");
    }
};

// ── Drag-and-Drop ─────────────────────────────────────────────────────────────
function setupDragDrop(zone, type) {
    if (!zone) return;
    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.style.borderColor = 'var(--border-accent)';
        zone.style.background = 'var(--bg-card-hover)';
    });

    zone.addEventListener('dragleave', () => {
        zone.style.borderColor = '';
        zone.style.background = '';
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.style.borderColor = '';
        zone.style.background = '';
        const file = e.dataTransfer.files[0];
        if (file) handleFileSelect(file, type);
    });
}

setupDragDrop(personUploadZone, 'person');
setupDragDrop(faceUploadZone, 'face');
setupDragDrop(garmentUploadZone, 'garment');

// ══════════════════════════════════════════════════════════════════════════════
// FORM SUBMISSION & API INTERACTION
// ══════════════════════════════════════════════════════════════════════════════

let activeTasksCount = 0;

vtonForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!personFile || garmentFiles.length === 0) return;

    // ── Switch UI to loading state ─────────────────────────────────────────────
    setGenerateButtonLoading(true);
    showResultsState('processing');

    // Clear out old results grid
    const resultsGrid = document.getElementById('result-image-grid');
    resultsGrid.innerHTML = '';

    activeTasksCount = garmentFiles.length;

    // Dispatch a request for EVERY garment selected
    garmentFiles.forEach((gFile, index) => {
        dispatchTryOnTask(gFile, index);
    });
});

async function dispatchTryOnTask(garmentFile, index) {
    const formData = new FormData();
    formData.append('person_image', personFile);
    if (faceFile) formData.append('face_image', faceFile);
    formData.append('garment_image', garmentFile);

    const height = document.getElementById('height-input').value;
    const weight = document.getElementById('weight-input').value;
    if (height) formData.append('user_height_cm', height);
    if (weight) formData.append('user_weight_kg', weight);

    // Create a placeholder block in the grid for this task
    const resultsGrid = document.getElementById('result-image-grid');
    const itemWrap = document.createElement('div');
    itemWrap.className = 'result-image-wrap';
    itemWrap.id = `result-wrap-${index}`;
    itemWrap.innerHTML = `
        <div class="result-placeholder" style="width: 100%; aspect-ratio: 3/4; background: var(--bg-primary); border-radius: 4px; display:flex; align-items:center; justify-content:center; border: 1px solid var(--border);">
            <div class="spinner"></div><span style="margin-left:8px; font-size:0.8rem;">Processing...</span>
        </div>
    `;
    resultsGrid.appendChild(itemWrap);

    try {
        const response = await fetch(`${API_BASE_URL}/api/v1/tasks/generate`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) throw new Error(`Server error: ${response.status}`);
        const data = await response.json();

        // Start independent polling loop for this specific task
        pollTaskStatus(data.task_id, index);

    } catch (err) {
        console.error(`[StyleAI] Submission error for garment ${index}:`, err);
        markTaskFailed(index, err.message);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// INDEPENDENT STATUS POLLING
// ══════════════════════════════════════════════════════════════════════════════

function pollTaskStatus(taskId, index) {
    let attempts = 0;

    const timer = setInterval(async () => {
        attempts++;

        if (attempts > MAX_POLL_ATTEMPTS) {
            clearInterval(timer);
            markTaskFailed(index, 'Timed out');
            return;
        }

        try {
            const response = await fetch(`${API_BASE_URL}/api/v1/tasks/${taskId}/status`);
            if (!response.ok) throw new Error(`Status check failed: ${response.status}`);

            const data = await response.json();

            if (data.status === 'done') {
                clearInterval(timer);
                renderTaskSuccess(index, data);
            } else if (data.status === 'failed') {
                clearInterval(timer);
                markTaskFailed(index, data.error_message || 'Inference failed.');
            }
        } catch (err) { }
    }, POLL_INTERVAL_MS);
}

function checkAllTasksComplete() {
    activeTasksCount--;
    if (activeTasksCount <= 0) {
        setGenerateButtonLoading(false);
        showResultsState('done');
    }
}

function renderTaskSuccess(index, data) {
    const itemWrap = document.getElementById(`result-wrap-${index}`);
    if (!itemWrap) return;

    itemWrap.innerHTML = `
        <img src="${data.result_image_url}" alt="Virtual Try-On result" style="width: 100%; border-radius: 4px; box-shadow: 0 10px 40px rgba(0,0,0,0.05);" />
        <div class="result-image-actions" style="margin-top:12px; display:flex; gap:8px;">
            <a href="${data.result_image_url}" download="tryon_result_${index}.png" class="action-btn" style="flex:1; text-align:center;">Download</a>
            <button class="action-btn" onclick="zoomImageEx('${data.result_image_url}')">Zoom</button>
        </div>
    `;
    checkAllTasksComplete();
}

function markTaskFailed(index, errorMessage) {
    const itemWrap = document.getElementById(`result-wrap-${index}`);
    if (!itemWrap) return;

    itemWrap.innerHTML = `
        <div class="result-placeholder" style="width: 100%; aspect-ratio: 3/4; background: rgba(239,68,68,0.05); color: #ef4444; border-radius: 4px; display:flex; flex-direction:column; align-items:center; justify-content:center; border: 1px solid rgba(239,68,68,0.3); text-align:center; padding: 16px;">
            <div style="font-size:1.5rem; margin-bottom:8px;">⚠</div>
            <span style="font-size:0.8rem;">Failed: ${errorMessage}</span>
        </div>
    `;
    checkAllTasksComplete();
}

// Global zoom helper for dynamic elements
window.zoomImageEx = function (src) {
    document.getElementById('zoom-image').src = src;
    document.getElementById('zoom-modal').classList.remove('hidden');
};

// ══════════════════════════════════════════════════════════════════════════════
// RESULTS DISPLAY
// ══════════════════════════════════════════════════════════════════════════════

// Old display logic removed since we now use renderTaskSuccess

// ── Tab Switching ─────────────────────────────────────────────────────────────
window.switchTab = function (tab) {
    document.getElementById('tab-image').classList.remove('active');
    document.getElementById('tab-video').classList.remove('active');
    document.getElementById('result-content-image').classList.add('hidden');
    document.getElementById('result-content-video').classList.add('hidden');

    document.getElementById(`tab-${tab}`).classList.add('active');
    document.getElementById(`result-content-${tab}`).classList.remove('hidden');
};

// ── Image Zoom ─────────────────────────────────────────────────────────────────
window.zoomImage = function () {
    // left for backwards compat with video tab if needed
};

// ══════════════════════════════════════════════════════════════════════════════
// UI STATE MACHINE
// ══════════════════════════════════════════════════════════════════════════════

function showResultsState(state, errorMsg = '') {
    resultsIdle.classList.add('hidden');
    resultsProcessing.classList.add('hidden');
    resultsDone.classList.add('hidden');
    resultsError.classList.add('hidden');

    if (state === 'idle') resultsIdle.classList.remove('hidden');
    if (state === 'processing') resultsProcessing.classList.remove('hidden');
    if (state === 'done') resultsDone.classList.remove('hidden');
    if (state === 'error') {
        resultsError.classList.remove('hidden');
        document.getElementById('error-message').textContent = errorMsg;
    }
}

function setGenerateButtonLoading(isLoading) {
    if (isLoading) {
        generateBtnText.classList.add('hidden');
        generateBtnLoading.classList.remove('hidden');
        generateBtn.disabled = true;
    } else {
        generateBtnText.classList.remove('hidden');
        generateBtnLoading.classList.add('hidden');
        generateBtn.disabled = false;
    }
}

window.resetUI = function () {
    activeTasksCount = 0;
    setGenerateButtonLoading(false);
    validateForm();
    showResultsState('idle');
};

/**
 * Animates the processing step indicators to give the user visual feedback
 * about which stage the backend pipeline is currently in.
 * 
 * Steps are purely time-estimated (no real-time feedback from backend).
 * In production, the backend could emit SSE events to update these accurately.
 */
function animateProcessingSteps() {
    // Reset all steps
    [procStepB, procStepC, procStepD].forEach(s => s.classList.remove('active', 'done'));

    // Step B: immediate (pre-processing starts first)
    procStepB.classList.add('active');

    // Step C: show after ~15s (estimated pre-processing time)
    setTimeout(() => {
        procStepB.classList.remove('active');
        procStepB.classList.add('done');
        procStepC.classList.add('active');
    }, 15000);

    // Step D: show after ~50s (estimated diffusion time)
    setTimeout(() => {
        procStepC.classList.remove('active');
        procStepC.classList.add('done');
        procStepD.classList.add('active');
    }, 50000);
}

// ══════════════════════════════════════════════════════════════════════════════
// NAVBAR SCROLL BEHAVIOR
// ══════════════════════════════════════════════════════════════════════════════

const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
    if (window.scrollY > 50) {
        navbar.classList.add('scrolled');
    } else {
        navbar.classList.remove('scrolled');
    }
}, { passive: true });

// ── Toast Notification ────────────────────────────────────────────────────────
function showToast(message) {
    const toast = document.createElement('div');
    toast.style.cssText = `
    position: fixed;
    bottom: 32px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.35);
    color: #fca5a5;
    padding: 14px 24px;
    border-radius: 12px;
    font-size: 0.9rem;
    font-weight: 500;
    z-index: 99999;
    backdrop-filter: blur(12px);
    animation: fadeIn 0.2s ease;
  `;
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 3500);
}

// ── Initial State ─────────────────────────────────────────────────────────────
showResultsState('idle');
console.log('[StyleAI] Application initialized. API target:', API_BASE_URL);
