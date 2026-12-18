/**
 * API client for communicating with the RIYA FastAPI backend.
 */

const API_BASE =
  import.meta.env.VITE_API_BASE ||
  (import.meta.env.DEV ? '' : 'http://127.0.0.1:8001');

export async function checkBackendHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) {
    throw new Error('Backend server is unreachable.');
  }
  return response.json();
}

export async function detectFrame(imageBlob, sessionId = 'default') {
  const formData = new FormData();
  formData.append('file', imageBlob, 'frame.jpg');
  formData.append('session_id', sessionId);

  const response = await fetch(`${API_BASE}/api/detect`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || 'Frame detection failed.');
  }
  return response.json();
}

export async function askRiyaQuestion(question, sessionId = 'default', cameraActive = true) {
  const response = await fetch(`${API_BASE}/api/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      session_id: sessionId,
      camera_active: cameraActive,
    }),
  });

  if (!response.ok) {
    throw new Error('Failed to reach Riya assistant backend.');
  }
  return response.json();
}

export async function resetVisionSession(sessionId = 'default') {
  try {
    await fetch(`${API_BASE}/api/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch {
    // Ignore reset errors if backend is offline
  }
}
