import React, { useCallback, useEffect, useRef, useState } from 'react';
import './App.css';
import {
  askRiyaQuestion,
  detectFrame,
  resetVisionSession,
} from './services/api';
import {
  createContinuousListener,
  ensureMicrophonePermission,
  isSpeechRecognitionSupported,
  isSpeechSynthesisSupported,
  isStopCommand,
  isWakePhrase,
  playCue,
  selectFemaleVoice,
  speakText,
  stopSpeaking,
  stripWakeWord,
} from './services/voice';

const GREETING_MESSAGE =
  "Hello! I'm Riya, your vision assistant. Say Hey Riya whenever you want to ask me something.";
const FRAME_INTERVAL_MS = 750;
const FRESH_DETECTION_TTL_MS = 650;
const QUESTION_WINDOW_MS = 18000;
const SESSION_ID = 'riya-main-session';

const STOP_WATCHING_PATTERN =
  /\b(stop watching|pause watching|stop detecting|stop detection|pause detecting|pause detection|disable detection)\b/i;
const START_WATCHING_PATTERN =
  /\b(start watching|resume watching|start detecting|start detection|resume detecting|resume detection|enable detection)\b/i;
const CAMERA_ON_PATTERN =
  /\b(on the camera|turn on( the)? camera|turn( the)? camera on|start( the)? camera|open( the)? camera|camera on|switch on( the)? camera|switch( the)? camera on|enable( the)? camera)\b/i;
const CAMERA_OFF_PATTERN =
  /\b(off the camera|turn off( the)? camera|turn( the)? camera off|stop( the)? camera|close( the)? camera|camera off|switch off( the)? camera|switch( the)? camera off|disable( the)? camera)\b/i;
const STOP_SPEAKING_PATTERN =
  /\b(stop speaking|stop talking|be quiet|quiet please|shut up|stop voice)\b/i;
const REPEAT_PATTERN =
  /\b(repeat( that)?|say that again|say again|what did you say)\b/i;
const OCR_QUERY_PATTERN =
  /\b(read|written|text|calendar|page|sign|board|document|what does it say)\b/i;
const IDENTIFY_QUERY_PATTERN =
  /\b(what is this|what's this|whats this|identify|showing you|in my hand|what am i holding)\b/i;
const MEMORY_QUERY_PATTERN =
  /\b(where is|where's|wheres|where did|have you seen|did you see|find my|locate my|remember|last seen)\b/i;

const POSE_EDGES = [
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

const STATE_DESCRIPTIONS = {
  'Waiting for wake word': 'Say "Riya" or "Hey Riya" anytime to ask a question',
  'Wake word detected': 'Wake word detected — activating question listening',
  'Listening to your question': 'Listening to your question — speak now',
  Processing: 'Analyzing camera view and preparing your answer',
  Speaking: 'Speaking response (say "Hey Riya" or "Stop" to interrupt)',
};

function formatCameraError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Camera permission was denied. Allow Camera in browser site settings (lock icon near the URL) and reload or click Start Watching.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No camera device was detected. Connect a webcam and click Start Watching.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Camera is currently busy in another app or browser tab. Close the other camera app and click Start Watching.';
  }
  if (name === 'SecurityError') {
    return 'Camera access requires localhost, 127.0.0.1, or HTTPS.';
  }
  return `Could not access the camera (${err?.message || name || 'device error'}). Please check your device camera and permissions.`;
}

function App() {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const loopTimerRef = useRef(null);
  const cameraActiveRef = useRef(false);
  const cameraIntentRef = useRef(true);
  const cameraLockRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const reconnectAttemptRef = useRef(0);
  const mountedRef = useRef(true);
  const detectionActiveRef = useRef(true);
  const isDetectingRef = useRef(false);
  const inFlightDetectPromiseRef = useRef(null);
  const detectSeqRef = useRef(0);
  const lastDetectAtRef = useRef(0);

  const isSpeakingRef = useRef(false);
  const lastSpokenTextRef = useRef('');
  const lastAnswerRef = useRef(GREETING_MESSAGE);
  const lastSpeechEndedAtRef = useRef(0);
  const userHearingRef = useRef(false);
  const isHandlingCommandRef = useRef(false);
  const commandSeqRef = useRef(0);
  const queuedCommandRef = useRef(null);
  const suppressAutoUntilRef = useRef(0);
  const pendingInitialSceneRef = useRef('');
  const listenerRef = useRef(null);
  const pendingGreetingRef = useRef(true);
  const riyaModeRef = useRef('Waiting for wake word');
  const questionActiveRef = useRef(false);
  const questionWindowTimerRef = useRef(null);
  const wakeCuePlayedAtRef = useRef(0);
  const handleSpokenCommandRef = useRef(null);
  const handleUserBargeInRef = useRef(null);
  const handleWakeHintRef = useRef(null);

  const [cameraStatus, setCameraStatus] = useState('Off'); // Active | Off | Error
  const [micStatus, setMicStatus] = useState('Off'); // Listening | Off | Error
  const [riyaMode, setRiyaMode] = useState('Waiting for wake word'); // Waiting for wake word | Wake word detected | Listening to your question | Processing | Speaking
  const [detectionActive, setDetectionActive] = useState(true);
  const [userHearing, setUserHearing] = useState(false);
  const [lastUserSpeech, setLastUserSpeech] = useState('');
  const [lastRiyaReply, setLastRiyaReply] = useState(GREETING_MESSAGE);
  const [errorDetail, setErrorDetail] = useState('');

  const cameraActive = cameraStatus === 'Active';

  const setRiyaModeSynced = useCallback((mode) => {
    riyaModeRef.current = mode;
    setRiyaMode(mode);
  }, []);

  const clearQuestionWindow = useCallback(() => {
    questionActiveRef.current = false;
    if (questionWindowTimerRef.current) {
      window.clearTimeout(questionWindowTimerRef.current);
      questionWindowTimerRef.current = null;
    }
  }, []);

  const openQuestionWindow = useCallback(() => {
    if (questionWindowTimerRef.current) {
      window.clearTimeout(questionWindowTimerRef.current);
    }
    questionActiveRef.current = true;
    questionWindowTimerRef.current = window.setTimeout(() => {
      questionActiveRef.current = false;
      if (!isSpeakingRef.current && !isHandlingCommandRef.current) {
        setRiyaModeSynced('Waiting for wake word');
      }
    }, QUESTION_WINDOW_MS);
  }, [setRiyaModeSynced]);

  const clearOverlay = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const drawOverlay = useCallback((items) => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const width = video.clientWidth || video.videoWidth || 640;
    const height = video.clientHeight || video.videoHeight || 480;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);

    items.forEach((det) => {
      const [nx1, ny1, nx2, ny2] = det.normalized_bbox || [0, 0, 0, 0];
      const x = nx1 * width;
      const y = ny1 * height;
      const w = Math.max(2, (nx2 - nx1) * width);
      const h = Math.max(2, (ny2 - ny1) * height);

      const isThreat = det.threat_level && det.threat_level !== 'none';
      const isActive = det.movement !== 'stationary' || det.walking || det.gesture;
      const boxColor = isThreat
        ? '#dc2626'
        : det.uncertain
        ? '#7c3aed'
        : isActive
        ? '#d97706'
        : det.is_user
        ? '#16a34a'
        : det.is_personal
        ? '#4f46e5'
        : det.priority
        ? '#0284c7'
        : '#0d9488';

      ctx.lineWidth = isThreat ? 4 : 3;
      ctx.strokeStyle = boxColor;
      ctx.strokeRect(x, y, w, h);

      const confPct = Math.round((det.confidence || 0) * 100);
      const nameText =
        det.uncertain && det.alternatives?.length >= 2
          ? `${det.alternatives[0]} / ${det.alternatives[1]}?`
          : det.is_user
          ? `${det.display_name || det.label} (YOU)`
          : det.display_name || det.label;
      const tag = isThreat
        ? det.threat_level === 'attack'
          ? 'URGENT THREAT'
          : 'AGGRESSIVE APPROACH'
        : det.activity || det.gesture || det.posture || det.position;
      const labelText = `${nameText} ${confPct}% (${tag})`;

      ctx.font = 'bold 12px "Segoe UI", sans-serif';
      const tw = ctx.measureText(labelText).width;
      const labelY = y - 22 >= 0 ? y - 22 : y;
      ctx.fillStyle = boxColor;
      ctx.fillRect(x, labelY, tw + 12, 22);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, x + 6, labelY + 15);

      if (Array.isArray(det.keypoints) && det.keypoints.length >= 17) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#38bdf8';
        POSE_EDGES.forEach(([a, b]) => {
          const ka = det.keypoints[a];
          const kb = det.keypoints[b];
          if (ka && kb && ka[2] >= 0.4 && kb[2] >= 0.4) {
            ctx.beginPath();
            ctx.moveTo(ka[0] * width, ka[1] * height);
            ctx.lineTo(kb[0] * width, kb[1] * height);
            ctx.stroke();
          }
        });
      }
    });
  }, []);

  const captureAndDetectCurrentFrame = useCallback(async () => {
    if (!cameraActiveRef.current || !detectionActiveRef.current) {
      return null;
    }

    // If a frame detection is already in progress, await it so callers never get null/stale results
    if (isDetectingRef.current && inFlightDetectPromiseRef.current) {
      return inFlightDetectPromiseRef.current;
    }

    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth <= 0) return null;

    isDetectingRef.current = true;
    const reqSeq = ++detectSeqRef.current;

    const runPromise = (async () => {
      try {
        if (!captureCanvasRef.current) {
          captureCanvasRef.current = document.createElement('canvas');
        }
        const captureCanvas = captureCanvasRef.current;
        const targetW = Math.min(800, video.videoWidth);
        const scale = targetW / video.videoWidth;
        const targetH = Math.max(1, Math.round(video.videoHeight * scale));

        captureCanvas.width = targetW;
        captureCanvas.height = targetH;
        const ctx = captureCanvas.getContext('2d');
        ctx.drawImage(video, 0, 0, targetW, targetH);

        const blob = await new Promise((resolve) =>
          captureCanvas.toBlob(resolve, 'image/jpeg', 0.90)
        );
        if (!blob || !cameraActiveRef.current || !detectionActiveRef.current) return null;

        const result = await detectFrame(blob, SESSION_ID);
        if (
          cameraActiveRef.current &&
          detectionActiveRef.current &&
          reqSeq === detectSeqRef.current
        ) {
          lastDetectAtRef.current = Date.now();
          drawOverlay(result.detections || []);
        }
        return result;
      } finally {
        isDetectingRef.current = false;
        inFlightDetectPromiseRef.current = null;
      }
    })();

    inFlightDetectPromiseRef.current = runPromise;
    return runPromise;
  }, [drawOverlay]);

  const speak = useCallback(
    async (text, { interrupt = true, nextMode = 'Waiting for wake word' } = {}) => {
      if (!text) return false;
      if (!interrupt && isSpeakingRef.current) return false;

      lastSpokenTextRef.current = text;
      setLastRiyaReply(text);

      const started = await speakText(text, {
        interrupt,
        onStart: () => {
          isSpeakingRef.current = true;
          pendingGreetingRef.current = false;
          setRiyaModeSynced('Speaking');
        },
        onEnd: (cancelledByBargeIn) => {
          isSpeakingRef.current = false;
          lastSpeechEndedAtRef.current = Date.now();

          if (cancelledByBargeIn) {
            setRiyaModeSynced(
              questionActiveRef.current ? 'Listening to your question' : 'Waiting for wake word'
            );
            return;
          }

          if (
            pendingInitialSceneRef.current &&
            detectionActiveRef.current &&
            cameraActiveRef.current &&
            !questionActiveRef.current &&
            !isHandlingCommandRef.current &&
            Date.now() >= suppressAutoUntilRef.current
          ) {
            const queuedScene = pendingInitialSceneRef.current;
            pendingInitialSceneRef.current = '';
            speak(queuedScene, { interrupt: false, nextMode: 'Waiting for wake word' });
            return;
          }

          setRiyaModeSynced(
            questionActiveRef.current && nextMode === 'Listening to your question'
              ? 'Listening to your question'
              : nextMode
          );
        },
        onBlocked: () => {
          isSpeakingRef.current = false;
          setRiyaModeSynced(
            questionActiveRef.current && nextMode === 'Listening to your question'
              ? 'Listening to your question'
              : nextMode
          );
        },
      });

      return started;
    },
    [setRiyaModeSynced]
  );

  const processNextFrame = useCallback(async () => {
    if (!cameraActiveRef.current || !detectionActiveRef.current) return;

    try {
      if (!isHandlingCommandRef.current) {
        const result = await captureAndDetectCurrentFrame();
        if (
          result?.urgent_warning &&
          cameraActiveRef.current &&
          detectionActiveRef.current
        ) {
          pendingInitialSceneRef.current = '';
          speak(result.urgent_warning, {
            interrupt: true,
            nextMode: questionActiveRef.current
              ? 'Listening to your question'
              : 'Waiting for wake word',
          });
        } else {
          const canAutoSpeak =
            result &&
            cameraActiveRef.current &&
            detectionActiveRef.current &&
            Array.isArray(result.announcements) &&
            result.announcements.length > 0 &&
            !userHearingRef.current &&
            !isHandlingCommandRef.current &&
            riyaModeRef.current === 'Waiting for wake word' &&
            Date.now() >= suppressAutoUntilRef.current;

          if (canAutoSpeak) {
            const message = result.announcements.join(' ');
            if (isSpeakingRef.current) {
              if (!pendingInitialSceneRef.current) {
                pendingInitialSceneRef.current = message;
              }
            } else {
              speak(message, { interrupt: false, nextMode: 'Waiting for wake word' });
            }
          }
        }
      }
    } catch {
      // Keep loop resilient across transient frame hiccups
    }

    if (cameraActiveRef.current && detectionActiveRef.current) {
      loopTimerRef.current = window.setTimeout(processNextFrame, FRAME_INTERVAL_MS);
    }
  }, [captureAndDetectCurrentFrame, speak]);

  const stopCameraTracks = useCallback(() => {
    if (loopTimerRef.current) {
      window.clearTimeout(loopTimerRef.current);
      loopTimerRef.current = null;
    }
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const acquireCameraStream = useCallback(async () => {
    const attemptList = [
      {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      },
      { video: true, audio: false },
    ];

    let lastErr = null;
    for (const constraints of attemptList) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastErr = err;
        if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError' || err?.name === 'SecurityError') {
          throw err;
        }
      }
    }

    // Retry once after short delay and enumerate individual videoinput devices (handles busy/index quirks)
    await new Promise((r) => window.setTimeout(r, 250));
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === 'videoinput' && d.deviceId);
      for (const dev of videoDevices) {
        try {
          return await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { exact: dev.deviceId } },
            audio: false,
          });
        } catch (err) {
          lastErr = err;
        }
      }
    } catch {
      // ignore enumerateDevices failure
    }
    throw lastErr || new Error('Camera unavailable');
  }, []);

  const startCamera = useCallback(
    async ({ announce = false, enableDetection = false } = {}) => {
      cameraIntentRef.current = true;
      if (enableDetection) {
        detectionActiveRef.current = true;
        setDetectionActive(true);
      }

      if (cameraActiveRef.current && streamRef.current) {
        const liveTrack = streamRef.current.getVideoTracks().some((t) => t.readyState === 'live');
        if (liveTrack) {
          if (detectionActiveRef.current && !loopTimerRef.current) {
            loopTimerRef.current = window.setTimeout(processNextFrame, 150);
          }
          if (announce) {
            await speak('The camera is already on.');
          }
          return true;
        }
      }

      if (cameraLockRef.current) {
        return cameraLockRef.current;
      }

      const runStart = (async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          const msg = 'Camera access is not supported in this browser. Please use Chrome or Edge on localhost.';
          setCameraStatus('Error');
          setErrorDetail(msg);
          await speak(msg);
          return false;
        }

        try {
          setErrorDetail('');
          if (streamRef.current) {
            stopCameraTracks();
            await new Promise((r) => window.setTimeout(r, 150));
          }

          const stream = await acquireCameraStream();
          if (!mountedRef.current || !cameraIntentRef.current) {
            stream.getTracks().forEach((t) => t.stop());
            return false;
          }

          streamRef.current = stream;
          const video = videoRef.current;
          if (video) {
            video.srcObject = stream;
            await new Promise((resolve) => {
              if (video.readyState >= 1) {
                resolve();
                return;
              }
              const timer = window.setTimeout(resolve, 1500);
              video.onloadedmetadata = () => {
                window.clearTimeout(timer);
                resolve();
              };
            });
            try {
              await video.play();
            } catch (playErr) {
              if (playErr?.name !== 'AbortError') {
                throw playErr;
              }
            }
          }

          const [videoTrack] = stream.getVideoTracks();
          if (videoTrack) {
            videoTrack.onended = () => {
              if (!mountedRef.current || !cameraIntentRef.current) return;
              cameraActiveRef.current = false;
              setCameraStatus('Error');
              if (reconnectAttemptRef.current < 3) {
                reconnectAttemptRef.current += 1;
                reconnectTimerRef.current = window.setTimeout(() => {
                  if (mountedRef.current && cameraIntentRef.current) {
                    startCamera({ announce: false });
                  }
                }, 800 * reconnectAttemptRef.current);
              } else {
                const msg = 'Camera disconnected and could not reconnect automatically. Please check your device camera.';
                setErrorDetail(msg);
                speak(msg);
              }
            };
          }

          reconnectAttemptRef.current = 0;
          cameraActiveRef.current = true;
          lastDetectAtRef.current = 0;
          pendingInitialSceneRef.current = '';
          setCameraStatus('Active');
          playCue('camera-on');

          if (announce) {
            await speak('Okay, I have turned on the camera.');
          }

          if (loopTimerRef.current) {
            window.clearTimeout(loopTimerRef.current);
          }
          if (detectionActiveRef.current) {
            loopTimerRef.current = window.setTimeout(processNextFrame, 180);
          }
          return true;
        } catch (err) {
          cameraActiveRef.current = false;
          setCameraStatus('Error');
          const msg = formatCameraError(err);
          setErrorDetail(msg);
          await speak(msg);
          return false;
        } finally {
          cameraLockRef.current = null;
        }
      })();

      cameraLockRef.current = runStart;
      return runStart;
    },
    [acquireCameraStream, processNextFrame, speak, stopCameraTracks]
  );

  const stopCamera = useCallback(
    async ({ announce = false, spokenText = 'Okay, I have turned off the camera.' } = {}) => {
      cameraIntentRef.current = false;
      const wasActive = cameraActiveRef.current || Boolean(streamRef.current);
      cameraActiveRef.current = false;
      lastDetectAtRef.current = 0;
      pendingInitialSceneRef.current = '';
      setCameraStatus('Off');
      stopCameraTracks();

      clearOverlay();
      resetVisionSession(SESSION_ID);
      playCue('camera-off');

      if (announce) {
        await speak(wasActive ? spokenText : 'The camera is already turned off.');
      }
    },
    [clearOverlay, speak, stopCameraTracks]
  );

  const stopWatching = useCallback(async () => {
    stopSpeaking();
    isSpeakingRef.current = false;
    pendingInitialSceneRef.current = '';
    detectionActiveRef.current = false;
    setDetectionActive(false);
    await stopCamera({
      announce: true,
      spokenText: 'Okay, I have stopped watching and turned off the camera. Say Hey Riya, start watching whenever you need me.',
    });
  }, [stopCamera]);

  const startWatching = useCallback(async () => {
    detectionActiveRef.current = true;
    setDetectionActive(true);
    pendingInitialSceneRef.current = '';
    lastDetectAtRef.current = 0;
    resetVisionSession(SESSION_ID);

    const ok = await startCamera({ announce: false, enableDetection: true });
    if (ok) {
      await speak('Okay, I have started watching and observing your surroundings.');
    }
  }, [speak, startCamera]);

  const handleWakeHint = useCallback(() => {
    pendingInitialSceneRef.current = '';
    suppressAutoUntilRef.current = Date.now() + 15000;
    if (isSpeakingRef.current) {
      stopSpeaking();
      isSpeakingRef.current = false;
      lastSpeechEndedAtRef.current = Date.now();
    }
    questionActiveRef.current = true;
    setRiyaModeSynced('Wake word detected');
    if (Date.now() - wakeCuePlayedAtRef.current > 1000) {
      wakeCuePlayedAtRef.current = Date.now();
      playCue('listen');
    }
  }, [setRiyaModeSynced]);

  const handleUserBargeIn = useCallback(() => {
    pendingInitialSceneRef.current = '';
    suppressAutoUntilRef.current = Date.now() + 12000;
    if (isSpeakingRef.current) {
      stopSpeaking();
      isSpeakingRef.current = false;
      lastSpeechEndedAtRef.current = Date.now();
    }
    if (questionActiveRef.current) {
      setRiyaModeSynced('Listening to your question');
    }
  }, [setRiyaModeSynced]);

  const handleSpokenCommand = useCallback(
    async (transcript, { forceDirect = false } = {}) => {
      const cleaned = transcript.trim();
      if (!cleaned) return;

      const hasWake = isWakePhrase(cleaned);
      const inQuestionMode = questionActiveRef.current;

      // Ignore background chatter unless Riya was called by wake word or is in active question mode
      if (!forceDirect && !hasWake && !inQuestionMode) {
        if (isStopCommand(cleaned) && isSpeakingRef.current) {
          handleUserBargeIn();
          setRiyaModeSynced('Waiting for wake word');
        }
        return;
      }

      if (isHandlingCommandRef.current) {
        queuedCommandRef.current = { transcript: cleaned, forceDirect };
        return;
      }

      handleUserBargeIn();

      const commandText = hasWake ? stripWakeWord(cleaned) : cleaned;

      // Standalone wake word ("Riya" / "Hey Riya") -> confirm & listen without locking command intake
      if (hasWake && !commandText) {
        setLastUserSpeech(cleaned);
        openQuestionWindow();
        setRiyaModeSynced('Wake word detected');
        if (Date.now() - wakeCuePlayedAtRef.current > 900) {
          wakeCuePlayedAtRef.current = Date.now();
          playCue('listen');
        }
        listenerRef.current?.start();
        speak("Yes, I'm listening.", {
          interrupt: true,
          nextMode: 'Listening to your question',
        });
        return;
      }

      clearQuestionWindow();
      setLastUserSpeech(cleaned);

      const isCameraControlOrWatchCmd =
        STOP_WATCHING_PATTERN.test(commandText) ||
        START_WATCHING_PATTERN.test(commandText) ||
        CAMERA_OFF_PATTERN.test(commandText) ||
        CAMERA_ON_PATTERN.test(commandText);

      if (
        !isCameraControlOrWatchCmd &&
        (STOP_SPEAKING_PATTERN.test(commandText) || isStopCommand(commandText))
      ) {
        stopSpeaking();
        isSpeakingRef.current = false;
        setRiyaModeSynced('Waiting for wake word');
        listenerRef.current?.start();
        return;
      }

      const myCmdId = ++commandSeqRef.current;
      isHandlingCommandRef.current = true;
      setRiyaModeSynced('Processing');
      let answerToSpeak = '';

      try {
        if (REPEAT_PATTERN.test(commandText)) {
          answerToSpeak =
            lastAnswerRef.current || "I haven't answered anything yet. How can I help you?";
        } else if (STOP_WATCHING_PATTERN.test(commandText)) {
          await stopWatching();
        } else if (START_WATCHING_PATTERN.test(commandText)) {
          await startWatching();
        } else if (CAMERA_OFF_PATTERN.test(commandText)) {
          await stopCamera({ announce: true });
        } else if (CAMERA_ON_PATTERN.test(commandText)) {
          await startCamera({ announce: true, enableDetection: true });
        } else {
          const isMemoryQuery = MEMORY_QUERY_PATTERN.test(commandText);
          if (!detectionActiveRef.current && !isMemoryQuery) {
            answerToSpeak =
              'Visual processing is stopped. Say Hey Riya, start watching when you want me to look.';
            lastAnswerRef.current = answerToSpeak;
          } else {
            const isOcrRequest = OCR_QUERY_PATTERN.test(commandText);
            const isIdentifyRequest = IDENTIFY_QUERY_PATTERN.test(commandText);
            const observationStale =
              Date.now() - lastDetectAtRef.current > FRESH_DETECTION_TTL_MS;

            if (
              cameraActiveRef.current &&
              detectionActiveRef.current &&
              (isOcrRequest || isIdentifyRequest || observationStale)
            ) {
              try {
                await captureAndDetectCurrentFrame();
              } catch {
                // Fall back to latest stored detection
              }
            }

            const data = await askRiyaQuestion(
              commandText,
              SESSION_ID,
              cameraActiveRef.current
            );
            answerToSpeak =
              data?.answer || "I'm sorry, I didn't catch that. Could you say it again?";
            lastAnswerRef.current = answerToSpeak;
            setErrorDetail('');
          }
        }
      } catch {
        answerToSpeak =
          'I am having trouble connecting to my vision server right now. Please try again in a moment.';
        setErrorDetail(answerToSpeak);
      } finally {
        isHandlingCommandRef.current = false;
        suppressAutoUntilRef.current = Date.now() + 5500;
        listenerRef.current?.start();
      }

      const queued = queuedCommandRef.current;
      if (queued) {
        queuedCommandRef.current = null;
        handleSpokenCommandRef.current?.(queued.transcript, {
          forceDirect: queued.forceDirect,
        });
        return;
      }

      if (answerToSpeak && myCmdId === commandSeqRef.current) {
        suppressAutoUntilRef.current = Date.now() + 5500;
        speak(answerToSpeak, { interrupt: true, nextMode: 'Waiting for wake word' });
      } else if (!isSpeakingRef.current) {
        setRiyaModeSynced(
          questionActiveRef.current ? 'Listening to your question' : 'Waiting for wake word'
        );
      }
    },
    [
      captureAndDetectCurrentFrame,
      clearQuestionWindow,
      handleUserBargeIn,
      openQuestionWindow,
      setRiyaModeSynced,
      speak,
      startCamera,
      startWatching,
      stopCamera,
      stopWatching,
    ]
  );

  handleSpokenCommandRef.current = handleSpokenCommand;
  handleUserBargeInRef.current = handleUserBargeIn;
  handleWakeHintRef.current = handleWakeHint;

  useEffect(() => {
    mountedRef.current = true;
    if (isSpeechSynthesisSupported()) {
      window.speechSynthesis.onvoiceschanged = () => {
        selectFemaleVoice();
      };
      selectFemaleVoice();
    }

    const listener = isSpeechRecognitionSupported()
      ? createContinuousListener({
          onFinalTranscript: (txt) => handleSpokenCommandRef.current?.(txt),
          onWakeDetectedHint: () => handleWakeHintRef.current?.(),
          onUserBargeIn: () => handleUserBargeInRef.current?.(),
          onMicStateChange: (status, errMsg) => {
            setMicStatus(status);
            if (status === 'Error' && errMsg) {
              setErrorDetail(errMsg);
            } else if (status === 'Listening') {
              setErrorDetail((prev) =>
                prev &&
                (prev.toLowerCase().includes('microphone') ||
                  prev.toLowerCase().includes('speech recognition'))
                  ? ''
                  : prev
              );
            }
          },
          onSpeechActivity: (active) => {
            userHearingRef.current = active;
            setUserHearing(active);
            if (active) {
              suppressAutoUntilRef.current = Date.now() + 8000;
            }
          },
          onPermissionDenied: () => {
            const msg =
              'Microphone permission was denied. Allow Microphone in your browser site settings and click Ask Riya.';
            setMicStatus('Error');
            setErrorDetail(msg);
            speak(msg);
          },
          getSpokenContext: () => ({
            isSpeaking: isSpeakingRef.current,
            isSpeakingOrRecent:
              isSpeakingRef.current ||
              Date.now() - lastSpeechEndedAtRef.current <
                (questionActiveRef.current ? 650 : 1200),
            spokenText: lastSpokenTextRef.current,
            inQuestionMode: questionActiveRef.current,
          }),
        })
      : null;

    listenerRef.current = listener;

    const initMicrophone = async () => {
      if (!isSpeechRecognitionSupported()) {
        setMicStatus('Error');
        setErrorDetail(
          'Speech recognition is not supported in this browser. Please use Google Chrome or Microsoft Edge.'
        );
        return;
      }
      const micPerm = await ensureMicrophonePermission();
      if (!mountedRef.current) return;
      if (micPerm.granted) {
        setMicStatus('Listening');
        setRiyaModeSynced('Waiting for wake word');
        listener?.start();
      } else {
        setMicStatus('Error');
        if (micPerm.error) {
          setErrorDetail(micPerm.error);
        }
      }
    };

    const initializeAssistant = async () => {
      // Start microphone wake-word listening and camera stream independently in parallel
      await Promise.allSettled([
        initMicrophone(),
        startCamera({ announce: false, enableDetection: true }),
      ]);

      if (mountedRef.current) {
        await speak(GREETING_MESSAGE, { interrupt: true, nextMode: 'Waiting for wake word' });
      }
    };

    initializeAssistant();

    const unlockAudioOnFirstGesture = (event) => {
      const clickedButton = Boolean(event?.target?.closest?.('button'));
      if (
        pendingGreetingRef.current &&
        !clickedButton &&
        !questionActiveRef.current &&
        !isHandlingCommandRef.current &&
        !isSpeakingRef.current &&
        !userHearingRef.current
      ) {
        speak(GREETING_MESSAGE, { interrupt: true, nextMode: 'Waiting for wake word' });
      }
      pendingGreetingRef.current = false;
      listenerRef.current?.start();
      window.removeEventListener('pointerdown', unlockAudioOnFirstGesture);
      window.removeEventListener('keydown', unlockAudioOnFirstGesture);
    };

    window.addEventListener('pointerdown', unlockAudioOnFirstGesture);
    window.addEventListener('keydown', unlockAudioOnFirstGesture);

    return () => {
      mountedRef.current = false;
      clearQuestionWindow();
      window.removeEventListener('pointerdown', unlockAudioOnFirstGesture);
      window.removeEventListener('keydown', unlockAudioOnFirstGesture);

      cameraActiveRef.current = false;
      stopCameraTracks();
      listener?.destroy();
      stopSpeaking();
    };
    // Mount once so the single microphone listener and camera stream are never recreated on re-render
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const riyaBadgeClass =
    riyaMode === 'Speaking'
      ? 'speaking'
      : riyaMode === 'Processing' ||
        riyaMode === 'Listening to your question' ||
        riyaMode === 'Wake word detected'
      ? 'processing'
      : 'listening';
  const cameraBadgeClass =
    cameraStatus === 'Active' ? 'camera-on' : cameraStatus === 'Error' ? 'error' : 'paused';
  const micBadgeClass =
    micStatus === 'Listening' ? 'camera-on' : micStatus === 'Error' ? 'error' : 'paused';
  const objectDetectionActive = cameraActive && detectionActive;
  const activityRecognitionActive = cameraActive && detectionActive;

  return (
    <div className="riya-page">
      <header className="riya-header">
        <div className="riya-brand">
          <div className="riya-logo" aria-hidden="true">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          </div>
          <div>
            <h1 className="riya-title">RIYA</h1>
            <p className="riya-subtitle">Smart AI Vision &amp; Activity Assistant</p>
          </div>
        </div>

        <div className="state-strip" role="status" aria-live="polite">
          <span className={`state-badge ${cameraBadgeClass}`}>
            <span className="dot" aria-hidden="true" />
            Camera: {cameraStatus}
          </span>

          <span className={`state-badge ${micBadgeClass}`}>
            <span className="dot" aria-hidden="true" />
            Microphone: {micStatus}
          </span>

          <span className={`state-badge ${riyaBadgeClass}`}>
            <span className="dot" aria-hidden="true" />
            Riya: {riyaMode}
          </span>

          <span className={`state-badge ${objectDetectionActive ? 'camera-on' : 'paused'}`}>
            <span className="dot" aria-hidden="true" />
            Object Detection: {objectDetectionActive ? 'Active' : 'Inactive'}
          </span>

          <span className={`state-badge ${activityRecognitionActive ? 'camera-on' : 'paused'}`}>
            <span className="dot" aria-hidden="true" />
            Activity Recognition: {activityRecognitionActive ? 'Active' : 'Inactive'}
          </span>
        </div>
      </header>

      <main className="riya-grid">
        <section className="panel-card" aria-label="Live camera preview">
          <div className="camera-stage">
            <video
              ref={videoRef}
              className={`camera-video ${cameraActive ? '' : 'hidden'}`}
              playsInline
              muted
              aria-label="Live camera stream"
            />
            <canvas
              ref={overlayCanvasRef}
              className="camera-overlay"
              aria-hidden="true"
            />
            {!cameraActive && (
              <div className="camera-off-box">
                <p>
                  {cameraStatus === 'Error'
                    ? errorDetail || 'Camera could not start. Check browser permission and click Start Watching.'
                    : 'Camera is off. Say "Riya, turn on the camera" or "Riya, start watching".'}
                </p>
              </div>
            )}
          </div>

          <div className="controls-row">
            <button
              type="button"
              className="ctrl-btn btn-cam-on"
              onClick={() => startWatching()}
              aria-label="Start Watching"
            >
              Start Watching
            </button>
            <button
              type="button"
              className="ctrl-btn btn-cam-off"
              onClick={() => stopWatching()}
              aria-label="Stop Watching"
            >
              Stop Watching
            </button>
            <button
              type="button"
              className="ctrl-btn btn-mic"
              onClick={async () => {
                handleUserBargeIn();
                pendingGreetingRef.current = false;
                if (micStatus === 'Listening') {
                  listenerRef.current?.start();
                  openQuestionWindow();
                  setRiyaModeSynced('Listening to your question');
                  playCue('listen');
                  return;
                }
                const perm = await ensureMicrophonePermission();
                if (perm.granted) {
                  setMicStatus('Listening');
                  listenerRef.current?.start();
                  openQuestionWindow();
                  setRiyaModeSynced('Listening to your question');
                  playCue('listen');
                } else {
                  setMicStatus('Error');
                  if (perm.error) setErrorDetail(perm.error);
                }
              }}
              aria-label="Wake Riya and ask a question"
            >
              {userHearing
                ? 'Hearing Voice...'
                : riyaMode === 'Listening to your question'
                ? 'Listening for Question...'
                : 'Ask Riya'}
            </button>
          </div>
        </section>

        <section className="panel-card assistant-panel" aria-label="Riya conversation">
          <div className="orb-card">
            <div
              className={`voice-orb ${riyaBadgeClass} ${userHearing ? 'hearing' : ''}`}
              aria-hidden="true"
            >
              <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" y1="19" x2="12" y2="22" />
              </svg>
            </div>
            <div>
              <h2 className="orb-state-title">{riyaMode}</h2>
              <p className="orb-state-sub">
                {errorDetail || STATE_DESCRIPTIONS[riyaMode]}
              </p>
            </div>
          </div>

          <div className="dialogue-box" aria-live="polite">
            <p className="box-label">Conversation</p>
            {lastUserSpeech && (
              <p className="dialogue-line">
                <strong>You:</strong> {lastUserSpeech}
              </p>
            )}
            <p className="dialogue-line">
              <strong>Riya:</strong> {lastRiyaReply}
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
