/**
 * Listening-first two-way voice utilities for RIYA:
 * - Natural female voice selection via SpeechSynthesis API
 * - Safe continuous SpeechRecognition with strict self-echo filtering
 *   (blocks 1-word and multi-word speaker bleed so Riya never loops on her own voice)
 * - Instant user interruption (barge-in) + silence-buffered complete question capture
 */

const PREFERRED_FEMALE_VOICE_PATTERNS = [
  /microsoft\s+aria/i,
  /microsoft\s+jenny/i,
  /microsoft\s+neerja/i,
  /microsoft\s+sonia/i,
  /microsoft\s+libby/i,
  /microsoft\s+zira/i,
  /microsoft\s+hazel/i,
  /microsoft\s+heera/i,
  /google\s+uk\s+english\s+female/i,
  /google\s+us\s+english/i,
  /samantha/i,
  /victoria/i,
  /karen/i,
  /moira/i,
  /tessa/i,
  /veena/i,
  /raveena/i,
  /female/i,
];

const MALE_EXCLUDE_PATTERNS = [
  /\bdavid\b/i,
  /\bmark\b/i,
  /\bgeorge\b/i,
  /\bryan\b/i,
  /\bguy\b/i,
  /\bprabhat\b/i,
  /\bmale\b/i,
  /\bdaniel\b/i,
  /\balex\b/i,
  /\bfred\b/i,
];

const INTERRUPT_STOP_WORDS = new Set([
  'stop',
  'wait',
  'quiet',
  'silence',
  'cancel',
  'pause',
  'hold',
]);

let cachedAudioCtx = null;
let currentSpeechId = 0;

function getAudioContext() {
  if (typeof window === 'undefined') return null;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!cachedAudioCtx) {
    cachedAudioCtx = new AudioCtx();
  }
  if (cachedAudioCtx.state === 'suspended') {
    cachedAudioCtx.resume().catch(() => {});
  }
  return cachedAudioCtx;
}

export function playCue(type = 'camera-on') {
  try {
    const ctx = getAudioContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sine';
    if (type === 'camera-on') {
      osc.frequency.setValueAtTime(440, now);
      osc.frequency.exponentialRampToValueAtTime(660, now + 0.12);
    } else if (type === 'camera-off') {
      osc.frequency.setValueAtTime(480, now);
      osc.frequency.exponentialRampToValueAtTime(340, now + 0.12);
    } else {
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(700, now + 0.09);
    }

    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.05, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.15);
  } catch {
    // Ignore audio context restrictions gracefully
  }
}

export function isSpeechSynthesisSupported() {
  return typeof window !== 'undefined' && 'speechSynthesis' in window;
}

export function isSpeechRecognitionSupported() {
  return (
    typeof window !== 'undefined' &&
    Boolean(window.SpeechRecognition || window.webkitSpeechRecognition)
  );
}

export function selectFemaleVoice() {
  if (!isSpeechSynthesisSupported()) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  if (!voices.length) return null;

  const englishVoices = voices.filter((v) => /^en(-|_|$)/i.test(v.lang));
  const pool = englishVoices.length > 0 ? englishVoices : voices;

  for (const pattern of PREFERRED_FEMALE_VOICE_PATTERNS) {
    const match = pool.find(
      (v) => pattern.test(v.name) && !MALE_EXCLUDE_PATTERNS.some((m) => m.test(v.name))
    );
    if (match) return match;
  }

  const nonMale = pool.find((v) => !MALE_EXCLUDE_PATTERNS.some((m) => m.test(v.name)));
  return nonMale || pool[0] || null;
}

export function stopSpeaking() {
  currentSpeechId += 1;
  if (!isSpeechSynthesisSupported()) return;
  window.speechSynthesis.cancel();
}

export const WAKE_WORD_EXTRACT_PATTERN =
  /\b(?:(?:hey|hi|hello|ok|okay)\s+)?(?:riya|ria|reya|rya|rhea|riyah|reeya|riah|riha|rihaa|riyaa|liya)(?:'s|s)?\b[,.:!?\s]*/i;

const WAKE_GREETING_ALIAS_PATTERN =
  /\b(?:hey|hi|hello|ok|okay)\s+(?:lia|leah|diya|priya|mia|tia|nia)(?:'s|s)?\b[,.:!?\s]*/i;

export function stripWakeWord(text) {
  let out = (text || '').trim();
  const extractRe = new RegExp(WAKE_WORD_EXTRACT_PATTERN.source, 'gi');
  const aliasRe = new RegExp(WAKE_GREETING_ALIAS_PATTERN.source, 'gi');
  out = out.replace(extractRe, ' ').replace(aliasRe, ' ');
  return out.replace(/\s+/g, ' ').trim().replace(/^[,.:!?\s]+/, '');
}

export function isWakePhrase(text) {
  const cleaned = (text || '').trim();
  if (!cleaned) return false;
  return (
    /\b(?:(?:hey|hi|hello|ok|okay)\s+)?(?:riya|ria|reya|rya|rhea|riyah|reeya|riah|riha|rihaa|riyaa|liya)(?:'s|s)?\b/i.test(
      cleaned
    ) || WAKE_GREETING_ALIAS_PATTERN.test(cleaned)
  );
}

export function isStandaloneWakePhrase(text) {
  if (!isWakePhrase(text)) return false;
  return stripWakeWord(text).length === 0;
}

/**
 * Request microphone permission separately from camera access so SpeechRecognition
 * can start cleanly even if the camera stream hasn't opened yet or is turned off.
 */
export async function ensureMicrophonePermission() {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    return { granted: isSpeechRecognitionSupported(), error: '' };
  }
  try {
    const audioStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    audioStream.getTracks().forEach((t) => t.stop());
    return { granted: true, error: '' };
  } catch (err) {
    const name = err?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return {
        granted: false,
        error:
          'Microphone permission is blocked. Click the lock/camera icon in your browser address bar, set Microphone to Allow, and reload.',
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return {
        granted: false,
        error: 'No microphone was found on this device. Please connect a microphone.',
      };
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const mics = devices.filter((d) => d.kind === 'audioinput' && d.deviceId);
        for (const mic of mics) {
          try {
            const s = await navigator.mediaDevices.getUserMedia({
              audio: { deviceId: { exact: mic.deviceId } },
              video: false,
            });
            s.getTracks().forEach((t) => t.stop());
            return { granted: true, error: '' };
          } catch {
            // try next mic device
          }
        }
      } catch {
        // ignore enumerateDevices failure
      }
      return {
        granted: false,
        error: 'Microphone is busy in another application. Close other audio apps and click Ask Riya.',
      };
    }
    return { granted: isSpeechRecognitionSupported(), error: '' };
  }
}

export function speakText(text, { onStart, onEnd, onBlocked, interrupt = true } = {}) {
  return new Promise((resolve) => {
    if (!text || !isSpeechSynthesisSupported()) {
      onEnd?.(false);
      resolve(false);
      return;
    }

    if (interrupt) {
      currentSpeechId += 1;
    }

    const hadActiveSpeech =
      interrupt && (window.speechSynthesis.speaking || window.speechSynthesis.pending);
    if (interrupt) {
      window.speechSynthesis.cancel();
    }

    const mySpeechId = currentSpeechId;
    const utterance = new SpeechSynthesisUtterance(text);
    const voice = selectFemaleVoice();
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang || 'en-US';
    } else {
      utterance.lang = 'en-US';
    }

    utterance.rate = 1.06;
    utterance.pitch = 1.05;
    utterance.volume = 1.0;

    let started = false;
    let settled = false;
    let maxDurationTimer = null;
    let speakDelayTimer = null;

    const finish = (didStart, cancelledByBargeIn = false) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(autoplayGuard);
      if (speakDelayTimer) window.clearTimeout(speakDelayTimer);
      if (maxDurationTimer) window.clearTimeout(maxDurationTimer);
      onEnd?.(cancelledByBargeIn);
      resolve(didStart);
    };

    const autoplayGuard = window.setTimeout(() => {
      if (!started && !window.speechSynthesis.speaking) {
        onBlocked?.();
        finish(false, false);
      }
    }, 1800);

    utterance.onstart = () => {
      if (settled) {
        try {
          window.speechSynthesis.cancel();
        } catch {
          // ignore
        }
        return;
      }
      if (mySpeechId !== currentSpeechId) {
        window.speechSynthesis.cancel();
        finish(false, true);
        return;
      }
      started = true;
      window.clearTimeout(autoplayGuard);
      onStart?.();
      const maxMs = Math.max(5000, text.length * 105);
      maxDurationTimer = window.setTimeout(() => {
        try {
          window.speechSynthesis.cancel();
        } catch {
          // ignore
        }
        finish(true, false);
      }, maxMs);
    };

    utterance.onend = () => {
      finish(started, mySpeechId !== currentSpeechId);
    };

    utterance.onerror = (event) => {
      const err = event?.error;
      if (!started && err === 'not-allowed') {
        onBlocked?.();
      }
      finish(false, err === 'canceled' || err === 'interrupted');
    };

    const startSpeak = () => {
      if (settled || mySpeechId !== currentSpeechId) {
        finish(false, true);
        return;
      }
      try {
        if (window.speechSynthesis.paused) {
          window.speechSynthesis.resume();
        }
        window.speechSynthesis.speak(utterance);
      } catch {
        finish(false, false);
      }
    };

    if (hadActiveSpeech) {
      speakDelayTimer = window.setTimeout(startSpeak, 45);
    } else {
      startSpeak();
    }
  });
}

function normalizeWords(str) {
  return (str || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

const ECHO_STOPWORDS = new Set([
  'a', 'an', 'the', 'is', 'are', 'am', 'i', 'you', 'your', 'my', 'me',
  'in', 'on', 'at', 'of', 'to', 'and', 'it', 'this', 'that', 'there',
  'front', 'right', 'now', 'here', 'yes', 'no', 'can', 'see', 'what',
]);

/**
 * Reject speaker echo from Riya's own voice without falsely blocking
 * wake-word calls or genuine user questions that share common words.
 */
export function isLikelySelfEcho(heardText, spokenText, spokenActiveOrRecent) {
  if (!spokenActiveOrRecent || !spokenText || !heardText) return false;

  const heardWords = normalizeWords(heardText);
  const spokenWords = normalizeWords(spokenText);
  if (!heardWords.length || !spokenWords.length) return false;

  const heardJoined = heardWords.join(' ');
  const spokenJoined = spokenWords.join(' ');

  // Explicit interrupt commands ("Stop", "Wait") are never echo
  if (heardWords.length <= 2 && heardWords.some((w) => INTERRUPT_STOP_WORDS.has(w))) {
    return false;
  }

  // User calls containing wake word are real user speech unless they are verbatim greeting echo
  if (isWakePhrase(heardText)) {
    const isGreetingEcho =
      heardJoined.includes('vision assistant') ||
      heardJoined.includes('im riya') ||
      heardJoined.includes('say hey riya') ||
      (heardWords.length >= 4 && spokenJoined.includes(heardJoined));
    return isGreetingEcho;
  }

  // Literal multi-word substring of Riya's own spoken sentence is speaker echo
  if (heardWords.length >= 2 && spokenJoined.includes(heardJoined)) {
    return true;
  }

  const spokenSet = new Set(spokenWords);
  // Single-word bleed from Riya's spoken sentence
  if (heardWords.length === 1 && spokenSet.has(heardWords[0])) {
    return true;
  }

  // Compare content words (ignoring stopwords) so "What is in front of me?" isn't blocked by "There is a laptop in front of you."
  const heardContent = heardWords.filter((w) => !ECHO_STOPWORDS.has(w));
  if (!heardContent.length) {
    return false;
  }
  const contentOverlap = heardContent.filter((w) => spokenSet.has(w)).length;
  return contentOverlap / heardContent.length >= 0.75;
}

export function isStopCommand(text) {
  const words = normalizeWords(text);
  return words.length <= 3 && words.some((w) => INTERRUPT_STOP_WORDS.has(w));
}

/**
 * Continuous listening controller with single-instance management, duplicate-utterance
 * prevention, watchdog auto-recovery, and user barge-in.
 */
export function createContinuousListener({
  onFinalTranscript,
  onWakeDetectedHint,
  onUserBargeIn,
  onSpeechActivity,
  onPermissionDenied,
  onMicStateChange,
  getSpokenContext,
}) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) return null;

  let recognition = null;
  let running = false;
  let starting = false;
  let stopped = false;
  let restartTimer = null;
  let watchdogTimer = null;

  let finalBuffer = '';
  let latestInterim = '';
  let flushTimer = null;
  let maxResultIdxSeen = -1;
  let suppressedFinalIdx = -1;
  let lastEmittedNorm = '';
  let lastEmittedAt = 0;
  let wakeHintFired = false;

  const clearFlushTimer = () => {
    if (flushTimer) {
      window.clearTimeout(flushTimer);
      flushTimer = null;
    }
  };

  const flushUtterance = (fromFinal = false) => {
    clearFlushTimer();
    const combined = [finalBuffer, latestInterim].filter(Boolean).join(' ').trim();
    const wasInterimOnly = !finalBuffer && Boolean(latestInterim);
    finalBuffer = '';
    latestInterim = '';
    wakeHintFired = false;
    onSpeechActivity?.(false);

    if (!combined) return;

    const norm = normalizeWords(combined).join(' ');
    if (!norm) return;

    // Prevent double-firing when interim fallback and subsequent isFinal describe the same speech
    if (
      norm === lastEmittedNorm &&
      Date.now() - lastEmittedAt < 2500
    ) {
      return;
    }

    const ctx = getSpokenContext?.() || {};
    if (isLikelySelfEcho(combined, ctx.spokenText, ctx.isSpeakingOrRecent)) {
      return;
    }

    if (wasInterimOnly && !fromFinal && maxResultIdxSeen >= 0) {
      suppressedFinalIdx = maxResultIdxSeen;
    }
    lastEmittedNorm = norm;
    lastEmittedAt = Date.now();
    onFinalTranscript?.(combined);
  };

  const scheduleRestart = (delayMs = 250) => {
    if (stopped || running || starting) return;
    if (restartTimer) window.clearTimeout(restartTimer);
    restartTimer = window.setTimeout(() => {
      if (!stopped && !running && !starting) {
        startInstance();
      }
    }, delayMs);
  };

  const ensureWatchdog = () => {
    if (watchdogTimer) return;
    watchdogTimer = window.setInterval(() => {
      if (!stopped && !running && !starting) {
        startInstance();
      }
    }, 3500);
  };

  const startInstance = () => {
    if (stopped || running || starting) return;
    starting = true;
    try {
      if (recognition) {
        recognition.onstart = null;
        recognition.onresult = null;
        recognition.onerror = null;
        recognition.onend = null;
      }

      const rec = new SpeechRecognition();
      rec.lang = 'en-US';
      rec.continuous = true;
      rec.interimResults = true;
      rec.maxAlternatives = 5;

      rec.onstart = () => {
        starting = false;
        running = true;
        maxResultIdxSeen = -1;
        suppressedFinalIdx = -1;
        if (restartTimer) {
          window.clearTimeout(restartTimer);
          restartTimer = null;
        }
        onMicStateChange?.('Listening', '');
      };

      rec.onresult = (event) => {
        let interimPiece = '';
        let gotFinal = false;

        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const res = event.results[i];
          maxResultIdxSeen = Math.max(maxResultIdxSeen, i);

          let text = (res[0]?.transcript || '').trim();
          if (res.length > 1 && !isWakePhrase(text)) {
            for (let a = 1; a < res.length; a += 1) {
              const altText = (res[a]?.transcript || '').trim();
              if (isWakePhrase(altText)) {
                text = altText;
                break;
              }
            }
          }
          if (!text) continue;

          if (res.isFinal) {
            if (i <= suppressedFinalIdx) {
              const norm = normalizeWords(text).join(' ');
              if (norm === lastEmittedNorm || lastEmittedNorm.startsWith(norm)) {
                continue;
              }
            }
            finalBuffer = `${finalBuffer} ${text}`.trim();
            gotFinal = true;
          } else {
            interimPiece = `${interimPiece} ${text}`.trim();
          }
        }

        const previewText = [finalBuffer, interimPiece].filter(Boolean).join(' ').trim();
        if (!previewText) {
          latestInterim = '';
          return;
        }

        const ctx = getSpokenContext?.() || {};
        if (isLikelySelfEcho(previewText, ctx.spokenText, ctx.isSpeakingOrRecent)) {
          if (gotFinal) {
            finalBuffer = '';
          }
          latestInterim = '';
          return;
        }

        const wakeHeard = isWakePhrase(previewText);
        if (wakeHeard && !wakeHintFired) {
          wakeHintFired = true;
          onWakeDetectedHint?.(previewText);
        }

        if (ctx.isSpeaking && (wakeHeard || isStopCommand(previewText) || ctx.inQuestionMode)) {
          onUserBargeIn?.();
        }

        onSpeechActivity?.(true);

        latestInterim = interimPiece;

        const standaloneWake = isStandaloneWakePhrase(previewText);
        clearFlushTimer();
        if (gotFinal && !interimPiece) {
          flushTimer = window.setTimeout(
            () => flushUtterance(true),
            standaloneWake ? 180 : 240
          );
        } else {
          flushTimer = window.setTimeout(
            () => flushUtterance(false),
            standaloneWake ? 480 : 950
          );
        }
      };

      rec.onerror = (event) => {
        starting = false;
        const err = event?.error;
        if (err === 'not-allowed' || err === 'service-not-allowed') {
          stopped = true;
          running = false;
          clearFlushTimer();
          onSpeechActivity?.(false);
          onMicStateChange?.(
            'Error',
            'Microphone permission denied. Allow microphone access in browser site settings and reload.'
          );
          onPermissionDenied?.();
        } else if (err === 'audio-capture') {
          running = false;
          onMicStateChange?.('Error', 'Microphone is unavailable or in use by another app.');
          scheduleRestart(1500);
        } else if (err === 'network') {
          running = false;
          onMicStateChange?.('Error', 'Speech recognition network error. Retrying...');
          scheduleRestart(1200);
        } else if (err === 'no-speech' || err === 'aborted') {
          running = false;
          scheduleRestart(200);
        }
      };

      rec.onend = () => {
        starting = false;
        running = false;
        wakeHintFired = false;
        if ((finalBuffer || latestInterim).trim()) {
          flushUtterance(Boolean(finalBuffer));
        } else {
          onSpeechActivity?.(false);
        }
        if (!stopped) {
          scheduleRestart(200);
        } else {
          onMicStateChange?.('Off', '');
        }
      };

      recognition = rec;
      rec.start();
    } catch {
      starting = false;
      running = false;
      scheduleRestart(600);
    }
  };

  return {
    start() {
      stopped = false;
      ensureWatchdog();
      startInstance();
    },
    destroy() {
      stopped = true;
      starting = false;
      clearFlushTimer();
      if (restartTimer) window.clearTimeout(restartTimer);
      if (watchdogTimer) {
        window.clearInterval(watchdogTimer);
        watchdogTimer = null;
      }
      if (recognition) {
        try {
          recognition.abort();
        } catch {
          // ignore
        }
      }
      running = false;
      onMicStateChange?.('Off', '');
    },
  };
}
