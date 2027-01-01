import type { MotionFrame } from '../core/motionBallTracker';
import type { MotionTrackRequest, MotionTrackResponse } from '../workers/motion.worker';
import { measureCheckpointFlight } from '../core/checkpointFlight';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  SMARTSCOUT_PITCH_TYPES,
  SmartScoutPitchRecord,
  buildTaperedRibbonPolygon,
  computeRealPitchFromDetections,
  getPitchTypeColor,
  sampleQuadraticRibbon,
} from '../data/smartScoutDefaultSessions';
import {
  DEFAULT_TUNNEL_CONFIGS,
  MAX_PITCH_SAMPLE_GAP_MS,
  bracketGloveContact,
  clipAtGloveEntry,
  hasEndpointGap,
} from '../core/smartScoutEngine';
import { BallDetection, PitchActionPhase, Point2D, TunnelBoxConfig } from '../types';
import { isDistantPitcherPose, isNearCatcherGlove, isNearPitcherRelease, isOutsideForegroundPlayer, matchesDistantPitcherRelease, PitcherPoseGate } from '../core/pitcherPoseGate';
import {
  SteadyActivityProfiler,
  persistentBackgroundBins,
  analyzeUploadedPitchWindows,
} from '../core/uploadedVideoAnalyzer';
import { equivalentBallDiameter, isFlightCorridorBall, spatialCellBin } from '../core/ballFilter';
import { FpsTelemetry, LiveFpsMonitor } from '../core/liveFpsMonitor';
import {
  IDLE_ROTATION_INTERVAL_MS,
  LiveRecordingController,
  LiveRecordingState,
} from '../core/liveRecordingController';
import { savePitchVideoClip } from '../utils/pitchVideoStore';
import { VideoFlightReview } from './VideoFlightReview';

interface VideoFrameMetadata {
  presentationTime: number;
  expectedDisplayTime: number;
  width: number;
  height: number;
  mediaTime: number;
  presentedFrames: number;
}

type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: DOMHighResTimeStamp, metadata: VideoFrameMetadata) => void
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

export const PITCH_DISTANCE_PRESETS = [
  { label: '少棒', meters: 14, display: '14.0' },
  { label: '青少棒', meters: 16.5, display: '16.5' },
  { label: '成棒', meters: 18.44, display: '18.44' },
] as const;
const LIVE_WINDOW_MS = 1500;
const STAGE_W = 590;
const STAGE_H = 1050;
const MAX_LIVE_MOTION_FRAMES = 180;
const MAX_LIVE_MOTION_BYTES = 96 * 1024 * 1024;
const CHECKPOINTS_KEY = 'pitch-speed-checkpoints';
const MIN_CHECKPOINT_DISTANCE = 0.08;

function readCheckpoints(cameraAngle: 'behind_pitcher' | 'behind_catcher'): TunnelBoxConfig {
  const defaults = DEFAULT_TUNNEL_CONFIGS[cameraAngle];
  try {
    const saved = JSON.parse(localStorage.getItem(`${CHECKPOINTS_KEY}:${cameraAngle}`) ?? 'null');
    if (Array.isArray(saved) && saved.length === 4 && saved.every(
      (value) => typeof value === 'number' && value >= 0 && value <= 1,
    ) && Math.hypot(saved[0] - saved[2], saved[1] - saved[3]) >= MIN_CHECKPOINT_DISTANCE) {
      return {
        releaseBox: { ...defaults.releaseBox, cx: saved[0], cy: saved[1] },
        strikeZoneBox: { ...defaults.strikeZoneBox, cx: saved[2], cy: saved[3] },
      };
    }
  } catch {
    // Fall back to the camera guides.
  }
  return defaults;
}

interface SmartScoutLiveCameraProps {
  currentPitch: SmartScoutPitchRecord | null;
  cameraAngle: 'behind_pitcher' | 'behind_catcher';
  discipline: 'pitching' | 'hitting';
  distanceMeters: number;
  onDistanceChange: (meters: number) => void;
  isWorkerReady: boolean;
  isPoseReady?: boolean;
  workerError?: string;
  isBusyRef: React.MutableRefObject<boolean>;
  latestBall: BallDetection | null;
  /** Top-K 候選球點，供前端濾除燈光／球褲後依速度預測挑選真實棒球 */
  latestCandidates?: BallDetection[];
  /** 投手骨架出手閘門：只有投手真正出手後的球點才會被拿去測速 */
  poseGate?: PitcherPoseGate;
  actionPhase?: PitchActionPhase;
  actionConfidence?: number;
  onBackToSession: () => void;
  onDeletePitch: (pitchId: string) => void;
  onFrame: (
    bitmap: ImageBitmap,
    timestampMs: number,
    width: number,
    height: number,
    predictedRoi?: { x: number; y: number; radius: number }
  ) => void;
  onPoseFrame?: (
    bitmap: ImageBitmap,
    timestampMs: number,
    width: number,
    height: number
  ) => void;
  canSamplePose: () => boolean;
  onScanFrame: (
    bitmap: ImageBitmap,
    timestampMs: number,
    width: number,
    height: number
  ) => Promise<BallDetection[]>;
  onScanPoseFrame?: (
    bitmap: ImageBitmap,
    timestampMs: number,
    width: number,
    height: number
  ) => Promise<Array<[number, number, number]> | null>;
  onNewMeasuredPitch: (
    pitch: Omit<SmartScoutPitchRecord, 'id' | 'pitchNumber' | 'timestamp'>
  ) => string;
  onLiveClip: (id: string, clip: { videoUrl?: string; videoClipId?: string }) => void;
  onChangePitchType: (pitchId: string, newType: string) => void;
}

export const SmartScoutLiveCamera: React.FC<SmartScoutLiveCameraProps> = ({
  currentPitch,
  cameraAngle,
  discipline,
  distanceMeters,
  onDistanceChange,
  isWorkerReady,
  isPoseReady = false,
  workerError,
  isBusyRef,
  latestBall,
  latestCandidates = [],
  poseGate,
  actionPhase = 'idle',
  actionConfidence = 0,
  onBackToSession,
  onDeletePitch,
  onFrame,
  onPoseFrame,
  canSamplePose,
  onScanFrame,
  onScanPoseFrame,
  onNewMeasuredPitch,
  onChangePitchType,
  onLiveClip,
}) => {
  const videoRef = useRef<VideoWithRVFC | null>(null);
  const liveStreamRef = useRef<MediaStream | null>(null);
  const liveRecorderRef = useRef<MediaRecorder | null>(null);
  const clipStartTsRef = useRef<number>(0);
  const clipChunksRef = useRef<Blob[]>([]);
  const clipMimeRef = useRef<string>('video/webm');
  const actionStartStreakRef = useRef<number>(0);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const lastSentTimestampMsRef = useRef<number>(0);
  const ownedObjectUrlRef = useRef<string | null>(null);
  const fpsMonitorRef = useRef(new LiveFpsMonitor(60, 30));
  const lastFpsUiSyncRef = useRef<number>(0);
  const recordingControllerRef = useRef(new LiveRecordingController());
  const [cameraRequested, setCameraRequested] = useState(false);
  const [hasLiveCamera, setHasLiveCamera] = useState<boolean>(false);
  const readyRef = useRef(isWorkerReady);
  readyRef.current = isWorkerReady;
  const [fpsTelemetry, setFpsTelemetry] = useState<FpsTelemetry>({
    targetFps: 60,
    measuredFps: 0,
    isBelowTarget: false,
  });
  const [recordingState, setRecordingState] = useState<LiveRecordingState>('IDLE_READY');
  const [pendingRecordOnReady, setPendingRecordOnReady] = useState<boolean>(false);
  const [recordingElapsedSec, setRecordingElapsedSec] = useState<number>(0);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [selectedPitchType, setSelectedPitchType] = useState('未標記');
  const [captureMessage, setCaptureMessage] = useState('');
  const [fileEnded, setFileEnded] = useState(false);
  const [filePlaying, setFilePlaying] = useState(false);
  const [reviewingFlight, setReviewingFlight] = useState(false);
  const [region, setRegion] = useState<{ x: number; y: number; width: number; height: number } | null>(null);
  const [choosingRegion, setChoosingRegion] = useState(false);
  const [corner, setCorner] = useState<Point2D | null>(null);
  const [frameSize, setFrameSize] = useState({ width: 1280, height: 720 });
  const [showRibbon, setShowRibbon] = useState<boolean>(true);
  const [showStatsCard, setShowStatsCard] = useState<boolean>(true);
  // 一打開相機預設不顯示上次留存的舊球紅點／軌跡，只顯示當次新測到的球
  const [dismissedPitchId, setDismissedPitchId] = useState<string | null>(
    () => currentPitch?.id ?? null
  );
  const [playbackSpeed, setPlaybackSpeed] = useState<1 | 0.5 | 0.25>(1);
  const [progress, setProgress] = useState<number>(1);
  const [isAnimatingRibbon, setIsAnimatingRibbon] = useState<boolean>(false);
  const [liveTrackDots, setLiveTrackDots] = useState<BallDetection[]>([]);
  const [uploadedPitches, setUploadedPitches] = useState<
    { pitch: SmartScoutPitchRecord; releaseSec: number; catchSec: number }[]
  >([]);
  const [uploadedPitchIndex, setUploadedPitchIndex] = useState(0);
  const shownPitch = uploadedVideoUrl ? uploadedPitches[uploadedPitchIndex]?.pitch ?? currentPitch : currentPitch;
  const displayPitch = shownPitch && shownPitch.id !== dismissedPitchId ? shownPitch : null;

  /** 程式主動定位影片時間點（保護窗內不觸發 seeking 重置，避免清空已測出球路） */
  const suppressSeekUntilRef = useRef<number>(0);
  const seekVideoSilently = useCallback((video: HTMLVideoElement | null, targetSec: number) => {
    if (!video || !Number.isFinite(targetSec)) return false;
    const maxSec = Number.isFinite(video.duration) && video.duration > 0 ? Math.max(0, video.duration - 0.02) : targetSec;
    const clamped = Math.max(0, Math.min(maxSec, targetSec));
    if (Math.abs(video.currentTime - clamped) <= 0.008) return false;
    suppressSeekUntilRef.current = performance.now() + 600;
    video.currentTime = clamped;
    return true;
  }, []);

  /** 當前顯示投球的有球片段時間區間（秒），供自動跳回與進度滑桿逐幀聯動 */
  const activeUploadedWindow = useMemo(() => {
    if (!uploadedVideoUrl || !displayPitch) return null;
    const entry = uploadedPitches[uploadedPitchIndex];
    if (entry && entry.pitch.id === displayPitch.id) {
      return { releaseSec: entry.releaseSec, catchSec: entry.catchSec };
    }
    const m = displayPitch.measurement;
    if (
      m &&
      typeof m.catchTimestampMs === 'number' &&
      typeof m.releaseTimestampMs === 'number' &&
      Number.isFinite(m.catchTimestampMs) &&
      Number.isFinite(m.releaseTimestampMs)
    ) {
      const catchSec = Math.max(0, m.catchTimestampMs / 1000);
      const releaseSec = Math.max(0, Math.min(catchSec, m.releaseTimestampMs / 1000));
      return { releaseSec, catchSec };
    }
    return null;
  }, [displayPitch, uploadedPitchIndex, uploadedPitches, uploadedVideoUrl]);

  const selectUploadedPitch = (index: number) => {
    const video = videoRef.current;
    const candidate = uploadedPitches[index];
    if (!video || !candidate) return;
    video.pause();
    setUploadedPitchIndex(index);
    setDismissedPitchId(null);
    setIsAnimatingRibbon(false);
    setProgress(1);
    seekVideoSilently(video, candidate.catchSec);
  };

  const replayActiveBallSegment = useCallback(() => {
    const video = videoRef.current;
    if (!activeUploadedWindow) {
      if (progress >= 0.99) setProgress(0.05);
      setIsAnimatingRibbon((v) => !v);
      return;
    }
    if (video) {
      video.pause();
      seekVideoSilently(video, activeUploadedWindow.releaseSec);
    }
    setProgress(0.05);
    setIsAnimatingRibbon(true);
  }, [activeUploadedWindow, progress, seekVideoSilently]);

  const jumpToBallMoment = useCallback(() => {
    const video = videoRef.current;
    if (!video || !activeUploadedWindow) return;
    video.pause();
    setIsAnimatingRibbon(false);
    setProgress(1);
    seekVideoSilently(video, activeUploadedWindow.catchSec);
  }, [activeUploadedWindow, seekVideoSilently]);

  const lastLiveCatchMsRef = useRef(-Infinity);
  const lastPoseScanMsRef = useRef(-Infinity);
  const liveBallEvidenceRef = useRef<BallDetection[][]>([]);
  const provisionalLiveReleaseRef = useRef<number | undefined>(undefined);
  const liveMotionRef = useRef({ frames: [] as MotionFrame[], width: 0, height: 0 });
  const motionWorkerRef = useRef<Worker | null>(null);
  const motionRequestId = useRef(0);
  const motionRequests = useRef(new Map<number, (tracks: BallDetection[][]) => void>());
  const rafRef = useRef<number | null>(null);
  const detectedInFileRef = useRef(0);
  const measuredInFileRef = useRef(0);
  const endpointSamplesRef = useRef<BallDetection[]>([]);
  const activeTrackRef = useRef<BallDetection[]>([]);
  const flushTimerRef = useRef<number | null>(null);
  const sentTimestampsRef = useRef(new Set<number>());
  // 用近期球點的位置和尺寸變化識別固定背景亮點。
  const recentBallFramesRef = useRef<BallDetection[][]>([]);
  // 極輕量 120px 穩態動作偵測器 + YOLO 種子時間（供 1.0x 原速播完後 1–2 秒精準零掉幀鎖定球路）
  const activityProfilerRef = useRef(new SteadyActivityProfiler());
  const yoloSeedTimesRef = useRef<number[]>([]);
  const smartScanTokenRef = useRef<number>(0);
  const timestampOffsetRef = useRef<number | null>(null);
  const lastMeasuredCatchSecRef = useRef<number | null>(null);
  const [cameraCheckpoints, setCameraCheckpoints] = useState(() => ({
    behind_pitcher: readCheckpoints('behind_pitcher'),
    behind_catcher: readCheckpoints('behind_catcher'),
  }));
  const [fileCheckpoints, setFileCheckpoints] = useState<TunnelBoxConfig | null>(null);
  const [calibrationTime, setCalibrationTime] = useState(0);
  const [calibration, setCalibration] = useState<{ release?: Point2D } | null>(null);
  const [calibratedDistanceInput, setCalibratedDistanceInput] = useState('');
  const calibratedDistance = Number(calibratedDistanceInput);
  const calibratedFlightDistance = calibratedDistance > 0 && Number.isFinite(calibratedDistance)
    ? calibratedDistance : distanceMeters - 1.75;
  const calibrating = calibration !== null;
  const checkpoints = uploadedVideoUrl
    ? fileCheckpoints ?? DEFAULT_TUNNEL_CONFIGS[cameraAngle]
    : cameraCheckpoints[cameraAngle];
  const manualCheckpoints = checkpoints === DEFAULT_TUNNEL_CONFIGS[cameraAngle] ? undefined : checkpoints;

  const resetTrack = useCallback(() => {
    if (flushTimerRef.current !== null) window.clearTimeout(flushTimerRef.current);
    flushTimerRef.current = null;
    activeTrackRef.current = [];
    endpointSamplesRef.current = [];
    setLiveTrackDots([]);
  }, []);

  /** 同步純狀態機快照至元件顯示狀態 */
  const syncRecordingState = useCallback(() => {
    const snap = recordingControllerRef.current.getSnapshot();
    setRecordingState(snap.state);
    setPendingRecordOnReady(snap.pendingStartOnReady);
  }, []);

  /** 釋放先前由本元件產生的暫存 Blob URL，避免記憶體洩漏 */
  const revokeOwnedObjectUrl = useCallback(() => {
    if (ownedObjectUrlRef.current) {
      URL.revokeObjectURL(ownedObjectUrlRef.current);
      ownedObjectUrlRef.current = null;
    }
  }, []);

  /** 更換上傳影片來源並自動回收舊的 Blob URL */
  const replaceUploadedVideoUrl = useCallback(
    (nextUrl: string | null) => {
      revokeOwnedObjectUrl();
      if (nextUrl && nextUrl.startsWith('blob:')) {
        ownedObjectUrlRef.current = nextUrl;
      }
      setUploadedVideoUrl(nextUrl);
    },
    [revokeOwnedObjectUrl]
  );

  useEffect(() => () => {
    revokeOwnedObjectUrl();
    isBusyRef.current = false;
    recordingControllerRef.current.reset();
    fpsMonitorRef.current.reset();
  }, [isBusyRef, revokeOwnedObjectUrl]);

  const startFreshLiveRecorder = useCallback((stream: MediaStream) => {
    if (typeof MediaRecorder === 'undefined') return;
    try {
      const preferredTypes = [
        'video/mp4',
        'video/webm;codecs=vp8',
        'video/webm',
      ];
      const mimeType =
        preferredTypes.find((t) => MediaRecorder.isTypeSupported?.(t)) ?? '';
      clipMimeRef.current = mimeType || 'video/webm';
      clipChunksRef.current = [];
      clipStartTsRef.current = Date.now();
      const rec = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          clipChunksRef.current.push(ev.data);
        }
      };
      rec.start(500);
      liveRecorderRef.current = rec;
      recordingControllerRef.current.markSegmentRotated(Date.now());
    } catch {
      liveRecorderRef.current = null;
    }
  }, []);

  /** 切入全新的 MediaRecorder 錄影段（嚴格保留 chunk 0 檔頭，絕不中斷 getUserMedia） */
  const switchToFreshLiveRecorder = useCallback(
    (stream: MediaStream) => {
      const oldRec = liveRecorderRef.current;
      if (!oldRec || oldRec.state === 'inactive') {
        clipChunksRef.current = [];
        startFreshLiveRecorder(stream);
        return;
      }
      liveRecorderRef.current = null;
      let started = false;
      const startNext = () => {
        if (started) return;
        started = true;
        clipChunksRef.current = [];
        if (liveStreamRef.current === stream) {
          startFreshLiveRecorder(stream);
        }
      };
      const timer = window.setTimeout(startNext, 160);
      oldRec.ondataavailable = null;
      oldRec.onstop = () => {
        window.clearTimeout(timer);
        startNext();
      };
      try {
        oldRec.stop();
      } catch {
        window.clearTimeout(timer);
        startNext();
      }
    },
    [startFreshLiveRecorder]
  );

  const finalizeAndSaveLiveClip = useCallback((): Promise<{
    videoUrl?: string;
    videoClipId?: string;
  }> => {
    if (uploadedVideoUrl) return Promise.resolve({});
    const stream = liveStreamRef.current;
    const rec = liveRecorderRef.current;
    const mime = clipMimeRef.current || 'video/webm';

    const persistBlob = (chunks: Blob[]) => {
      if (chunks.length === 0) return {};
      try {
        const clipBlob = new Blob(chunks, { type: mime });
        if (clipBlob.size <= 0) return {};
        const clipId = `clip-${Date.now()}`;
        const url = URL.createObjectURL(clipBlob);
        void savePitchVideoClip(clipId, clipBlob);
        return { videoUrl: url, videoClipId: clipId };
      } catch {
        return {};
      }
    };

    if (!rec || rec.state === 'inactive') {
      const saved = persistBlob([...clipChunksRef.current]);
      clipChunksRef.current = [];
      if (stream) startFreshLiveRecorder(stream);
      return Promise.resolve(saved);
    }

    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        const saved = persistBlob([...clipChunksRef.current]);
        clipChunksRef.current = [];
        if (liveStreamRef.current) {
          startFreshLiveRecorder(liveStreamRef.current);
        }
        resolve(saved);
      };
      const timer = window.setTimeout(done, 350);
      rec.onstop = () => {
        window.clearTimeout(timer);
        done();
      };
      try {
        liveRecorderRef.current = null;
        rec.stop();
      } catch {
        window.clearTimeout(timer);
        done();
      }
    });
  }, [startFreshLiveRecorder, uploadedVideoUrl]);

  /** 將當前畫面以等比縮放（object-contain）擷取為 JPEG 縮圖，避免橫向畫面被拉扁 */
  const captureVideoSnapshot = useCallback((): string | undefined => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return undefined;
    try {
      const c = document.createElement('canvas');
      c.width = STAGE_W;
      c.height = STAGE_H;
      const ctx = c.getContext('2d');
      if (!ctx) return undefined;
      ctx.fillStyle = '#020617';
      ctx.fillRect(0, 0, STAGE_W, STAGE_H);
      const scale = Math.min(STAGE_W / video.videoWidth, STAGE_H / video.videoHeight);
      const drawW = video.videoWidth * scale;
      const drawH = video.videoHeight * scale;
      const drawX = (STAGE_W - drawW) * 0.5;
      const drawY = (STAGE_H - drawH) * 0.5;
      ctx.drawImage(video, drawX, drawY, drawW, drawH);
      return c.toDataURL('image/jpeg', 0.82);
    } catch {
      return undefined;
    }
  }, []);

  /**
   * 雙軌（YOLO / Motion）共用發佈出口：
   * 嚴格通過 LiveRecordingController 進行 ±1050ms 去重、未就緒安全校驗與唯一 Clip 擁有權裁決。
   */
  const publishMeasuredLivePitch = useCallback(
    (
      record: Omit<SmartScoutPitchRecord, 'id' | 'pitchNumber' | 'timestamp'>,
      track: readonly BallDetection[],
      source: 'yolo' | 'motion',
      hitGloveStop: boolean,
      videoWidth: number,
      videoHeight: number,
      clipOverride?: { videoUrl?: string; videoClipId?: string },
      allowDuringFinalizing = false
    ): boolean => {
      const catchMs = record.measurement?.catchTimestampMs;
      const releaseMs = record.measurement?.releaseTimestampMs;
      if (catchMs === undefined || releaseMs === undefined) return false;
      const poseAvailable = Boolean(isPoseReady && poseGate && poseGate.isPoseAvailable(catchMs));
      const decision = recordingControllerRef.current.tryAcquirePublish({
        catchMs,
        releaseMs,
        source,
        poseAvailable,
        track,
        videoWidth,
        videoHeight,
        hitGloveStop,
        allowDuringFinalizing,
      });
      if (!decision.allowed) return false;

      lastLiveCatchMsRef.current = Math.max(lastLiveCatchMsRef.current, catchMs);
      provisionalLiveReleaseRef.current = undefined;
      resetTrack();
      setDismissedPitchId(null);
      setProgress(1);
      setCaptureMessage('');

      const snapshotUrl = captureVideoSnapshot();
      const pitchId = onNewMeasuredPitch({ ...record, snapshotUrl });
      if (clipOverride && (clipOverride.videoUrl || clipOverride.videoClipId)) {
        onLiveClip(pitchId, clipOverride);
      } else if (decision.shouldFinalizeClip) {
        void finalizeAndSaveLiveClip().then((clip) => {
          if (clip.videoUrl || clip.videoClipId) {
            onLiveClip(pitchId, clip);
          }
        });
      }
      return true;
    },
    [
      captureVideoSnapshot,
      finalizeAndSaveLiveClip,
      isPoseReady,
      onLiveClip,
      onNewMeasuredPitch,
      poseGate,
      resetTrack,
    ]
  );

  // 1. 一進入即啟動相機 (getUserMedia 優先請求 60fps 1280x720，低於 60fps 時誠實回報實測 FPS)
  useEffect(() => {
    const video = videoRef.current;
    if (!video || uploadedVideoUrl || !cameraRequested) return;

    let activeStream: MediaStream | null = null;
    let rotateTimer: number | null = null;
    let cancelled = false;

    const stopStream = () => {
      if (rotateTimer !== null) {
        window.clearInterval(rotateTimer);
        rotateTimer = null;
      }
      const rec = liveRecorderRef.current;
      liveRecorderRef.current = null;
      if (rec && rec.state !== 'inactive') {
        try {
          rec.onstop = null;
          rec.stop();
        } catch {
          // ignore
        }
      }
      clipChunksRef.current = [];
      liveStreamRef.current = null;
      if (activeStream) {
        activeStream.getTracks().forEach((t) => t.stop());
        if (video.srcObject === activeStream) video.srcObject = null;
        activeStream = null;
      }
    };

    const startCamera = async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setHasLiveCamera(false);
        setCaptureMessage('無法使用鏡頭。請確認相機權限，或選擇影片。');
        return;
      }

      try {
        activeStream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 60, min: 30 },
          },
          audio: false,
        });
      } catch {
        // 部分舊裝置或不支援 min: 30 限制時退回 ideal: 60 繼續開啟相機
        try {
          activeStream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: 'environment' },
              width: { ideal: 1280 },
              height: { ideal: 720 },
              frameRate: { ideal: 60 },
            },
            audio: false,
          });
        } catch {
          if (!cancelled) {
            setHasLiveCamera(false);
            setCaptureMessage('無法使用鏡頭，請確認相機權限後重試。');
          }
          return;
        }
      }

      if (cancelled) {
        stopStream();
        return;
      }

      if (!activeStream) {
        setHasLiveCamera(false);
        setCaptureMessage('無法使用鏡頭。請確認相機權限，或選擇影片。');
        return;
      }

      liveStreamRef.current = activeStream;
      const vTrack = activeStream.getVideoTracks()[0];
      const reportedFps = Math.round(vTrack?.getSettings()?.frameRate ?? 60);
      const targetFps = reportedFps >= 100 ? 120 : 60;
      fpsMonitorRef.current.reset();
      fpsMonitorRef.current.setTargetFps(targetFps);
      lastFpsUiSyncRef.current = 0;
      setFpsTelemetry(fpsMonitorRef.current.getTelemetry());

      video.srcObject = activeStream;
      try {
        await video.play();
        if (!cancelled) {
          // 啟動 6 秒完整片段自動錄影（閒置時自動無縫換段，永不裁切 chunk 0 檔頭，每球進手套自動存進 IndexedDB）
          startFreshLiveRecorder(activeStream);
          rotateTimer = window.setInterval(() => {
            if (cancelled || !liveStreamRef.current) return;
            const nowMs = Date.now();
            if (activeTrackRef.current.length > 0) return;
            // 錄影中暫停 6 秒短輪替，僅達 45 秒安全上限且避開動作窗口才允許輪替
            if (recordingControllerRef.current.shouldSuppressIdleRotation(nowMs)) return;
            if (nowMs - clipStartTsRef.current < IDLE_ROTATION_INTERVAL_MS) return;
            const oldRec = liveRecorderRef.current;
            if (!oldRec || oldRec.state === 'inactive') {
              startFreshLiveRecorder(liveStreamRef.current);
              return;
            }
            liveRecorderRef.current = null;
            oldRec.onstop = () => {
              if (!cancelled && liveStreamRef.current) {
                startFreshLiveRecorder(liveStreamRef.current);
              }
            };
            try {
              oldRec.stop();
            } catch {
              startFreshLiveRecorder(liveStreamRef.current);
            }
          }, 2000);
          setHasLiveCamera(true);
          setCaptureMessage('');
        }
      } catch {
        if (!cancelled) {
          stopStream();
          setHasLiveCamera(false);
          setCaptureMessage('無法播放鏡頭畫面。');
        }
      }
    };

    startCamera();

    return () => {
      cancelled = true;
      stopStream();
    };
  }, [cameraRequested, startFreshLiveRecorder, uploadedVideoUrl]);

  useEffect(() => {
    const pending = motionRequests.current;
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/motion.worker.ts', import.meta.url), { type: 'module' });
    } catch {
      return;
    }
    motionWorkerRef.current = worker;
    worker.onmessage = ({ data }: MessageEvent<MotionTrackResponse>) => {
      pending.get(data.id)?.([data.detections, ...data.alternatives]);
    };
    const dispose = () => {
      worker.terminate();
      motionWorkerRef.current = null;
      for (const finish of pending.values()) finish([]);
    };
    worker.onerror = dispose;
    return dispose;
  }, []);

  const scanLiveMotion = useCallback((includeAlternatives: boolean, ...args: MotionTrackRequest['args']): Promise<BallDetection[][]> => {
    const worker = motionWorkerRef.current;
    if (!worker) return Promise.resolve([]);
    const id = ++motionRequestId.current;
    return new Promise((resolve) => {
      const finish = (tracks: BallDetection[][]) => {
        window.clearTimeout(timeout);
        motionRequests.current.delete(id);
        resolve(tracks);
      };
      const timeout = window.setTimeout(() => finish([]), 5000);
      motionRequests.current.set(id, finish);
      try {
        worker.postMessage({ id, args, includeAlternatives } satisfies MotionTrackRequest);
      } catch {
        finish([]);
      }
    });
  }, []);

  // 2. 以 requestVideoFrameCallback 擷取 ImageBitmap 送入 Web Worker 即時偵測
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    let stopped = false;
    let rvfcId: number | null = null;
    let rafId: number | null = null;
    let lastMediaTime = -1;
    let timestampOffset: number | null = null;
    let lastLivePoseMediaTime = -Infinity;
    let lastEvidenceScanTime = -Infinity;
    let lastPoseHintMs = -Infinity;
    let lastUnseededScanTime = -Infinity;
    const verifyingLiveAnchors = new Set<number>();
    let creatingLivePoseBitmap = false;
    let cameraReader: ReadableStreamDefaultReader<VideoFrame> | null = null;
    let cameraBranch: MediaStreamTrack | null = null;
    let trackFramesUnavailable = false;
    const sentTimestamps = sentTimestampsRef.current;
    const fallbackCanvas = document.createElement('canvas');
    const liveCanvas = document.createElement('canvas');
    const liveContext = liveCanvas.getContext('2d', { willReadFrequently: true });
    const resetSource = () => {
      if (performance.now() <= suppressSeekUntilRef.current) {
        return;
      }
      smartScanTokenRef.current += 1;
      timestampOffset = null;
      lastLivePoseMediaTime = -Infinity;
      lastEvidenceScanTime = -Infinity;
      lastPoseHintMs = -Infinity;
      lastUnseededScanTime = -Infinity;
      timestampOffsetRef.current = null;
      lastMediaTime = -1;
      sentTimestamps.clear();
      recentBallFramesRef.current = [];
      activityProfilerRef.current.reset();
      yoloSeedTimesRef.current = [];
      lastMeasuredCatchSecRef.current = null;
      liveMotionRef.current = { frames: [], width: 0, height: 0 };
      lastLiveCatchMsRef.current = -Infinity;
      lastPoseScanMsRef.current = -Infinity;
      liveBallEvidenceRef.current = [];
      provisionalLiveReleaseRef.current = undefined;
      poseGate?.reset();
      resetTrack();
    };
    resetSource();
    video.addEventListener('seeking', resetSource);

    // 極輕量 120px 穩態動作取樣（每幀 < 0.15ms，完全不拖慢 1.0x 原速流暢播放）
    const sampleActivity = (mediaTimeSec: number) => {
      if (
        !uploadedVideoUrl ||
        choosingRegion || reviewingFlight || calibrating ||
        discipline !== 'pitching' ||
        video.readyState < 2 || video.paused || video.ended || video.seeking
      ) {
        return;
      }
      activityProfilerRef.current.sample(video, mediaTimeSec);
    };

    const captureLiveMotion = (mediaTime: number, source: HTMLVideoElement | VideoFrame = video) => {
      if (uploadedVideoUrl || !liveStreamRef.current || choosingRegion || calibrating ||
          video.paused || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
      const timestampMs = mediaTime * 1000;
      // 透過 LiveFpsMonitor 如實計算實測 FPS（即便切為非投球模式或高幀率寫入節流，仍誠實記錄硬體幀率）
      const telemetry = fpsMonitorRef.current.recordFrame(timestampMs);
      const nowPerf = performance.now();
      if (
        nowPerf - lastFpsUiSyncRef.current >= 400 ||
        (telemetry.measuredFps > 0 && lastFpsUiSyncRef.current === 0)
      ) {
        lastFpsUiSyncRef.current = nowPerf;
        setFpsTelemetry(telemetry);
      }

      if (!liveContext || discipline !== 'pitching') return;
      const scale = Math.min(1, 540 / Math.min(video.videoWidth, video.videoHeight));
      const width = Math.round(video.videoWidth * scale);
      const height = Math.round(video.videoHeight * scale);
      if (liveCanvas.width !== width || liveCanvas.height !== height) {
        liveCanvas.width = width;
        liveCanvas.height = height;
        liveMotionRef.current = { frames: [], width, height };
      }
      const { frames } = liveMotionRef.current;
      // 保留原生 60fps 幀（不截斷為 ~33fps）；75-95fps 採 10ms 步進保底 >=60Hz，>95fps（如 120fps）節流至 ~75Hz 防 OOM
      const minWriteStepMs = telemetry.measuredFps > 95 ? 13 : telemetry.measuredFps > 75 ? 10 : 1;
      if (frames.length && timestampMs - frames[frames.length - 1].timestampMs < minWriteStepMs) return;
      liveContext.drawImage(source, 0, 0, width, height);
      const rgba = liveContext.getImageData(0, 0, width, height).data;
      const gray = new Uint8Array(width * height);
      for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
        gray[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
      }
      frames.push({
        timestampMs,
        gray,
        exclusion: cameraAngle === 'behind_pitcher' && timestampOffset !== null
          ? poseGate?.getLatestExclusion(timestampMs + timestampOffset)
          : null,
      });
      const frameBytes = Math.max(1, width * height);
      while (frames.length && timestampMs - frames[0].timestampMs > 2 * LIVE_WINDOW_MS) frames.shift();
      while (
        frames.length > MAX_LIVE_MOTION_FRAMES ||
        frames.length * frameBytes > MAX_LIVE_MOTION_BYTES
      ) {
        frames.shift();
      }
      timestampOffset ??= lastSentTimestampMsRef.current + 1 - timestampMs;
      timestampOffsetRef.current = timestampOffset;
      if (!readyRef.current) return;
      const offset = timestampOffset;
      const behindCatcher = cameraAngle === 'behind_catcher';
      if (!behindCatcher && onPoseFrame && !creatingLivePoseBitmap && canSamplePose() &&
          timestampMs - lastLivePoseMediaTime >= 50) {
        const w = video.videoWidth, h = video.videoHeight;
        creatingLivePoseBitmap = true;
        lastLivePoseMediaTime = timestampMs;
        void createImageBitmap(liveCanvas).then((bitmap) => {
          if (stopped || offset !== timestampOffset) bitmap.close();
          else onPoseFrame(bitmap, timestampMs + offset, w, h);
        }).catch(() => {}).finally(() => { creatingLivePoseBitmap = false; });
      }
      if (!behindCatcher && timestampMs + offset - lastLiveCatchMsRef.current < 1150) return;
      const release = behindCatcher ? undefined : poseGate?.getDominantReleases().find((event) =>
        event.releaseMs > lastPoseScanMsRef.current &&
        timestampMs + offset - event.releaseMs >= LIVE_WINDOW_MS &&
        timestampMs + offset - event.releaseMs <= LIVE_WINDOW_MS + 250);
      const provisional = provisionalLiveReleaseRef.current;
      const provisionalAge = provisional === undefined ? Infinity : timestampMs + offset - provisional;
      const provisionalSeed = provisionalAge >= LIVE_WINDOW_MS && provisionalAge <= LIVE_WINDOW_MS + 250
        ? provisional : undefined;
      if (provisionalAge > LIVE_WINDOW_MS + 250) provisionalLiveReleaseRef.current = undefined;
      const hintTime = !behindCatcher && !release && provisionalSeed === undefined && !manualCheckpoints && verifyingLiveAnchors.size === 0
        ? poseGate?.findBufferedReleaseHint(
            Math.max(lastPoseHintMs + 800, timestampMs + offset - LIVE_WINDOW_MS - 300),
            timestampMs + offset - LIVE_WINDOW_MS,
          )
        : undefined;
      const w = video.videoWidth, h = video.videoHeight;
      const shortSide = Math.min(w, h);
      let evidence: [BallDetection, BallDetection] | undefined;
      if (!release && provisionalSeed === undefined && hintTime === undefined) {
        const clock = timestampMs + offset;
        const observed = liveBallEvidenceRef.current.flat();
        for (const first of observed) {
          const age = clock - first.timestampMs;
          if (first.timestampMs <= lastEvidenceScanTime || age < 1450 || age > 1650) continue;
          const second = observed.find((sample) => {
            const gap = sample.timestampMs - first.timestampMs;
            const travel = Math.hypot(sample.x - first.x, sample.y - first.y);
            return gap >= 60 && gap <= 410 && travel >= shortSide * 0.035 && travel <= shortSide * 0.38;
          });
          if (second) {
            evidence = [first, second];
            break;
          }
        }
        if (!evidence && (timestampMs - lastUnseededScanTime < (behindCatcher ? 1050 : 550) ||
            timestampMs - frames[0].timestampMs < (behindCatcher ? 2900 : 850))) return;
      }
      const seedTime = release?.releaseMs ?? provisionalSeed ?? hintTime ?? evidence?.[0].timestampMs;
      const anchor = seedTime === undefined ? timestampMs - LIVE_WINDOW_MS
        : seedTime - offset - (evidence ? 150 : 0);
      if (lastLiveCatchMsRef.current >= anchor + offset + 150 &&
          lastLiveCatchMsRef.current <= anchor + offset + 1200) return;
      if (verifyingLiveAnchors.size >= 2 ||
          [...verifyingLiveAnchors].some((pending) => Math.abs(pending - anchor) < 800)) return;
      if (provisionalSeed !== undefined) provisionalLiveReleaseRef.current = undefined;
      if (seedTime === undefined) lastUnseededScanTime = timestampMs;
      else if (release) lastPoseScanMsRef.current = seedTime;
      else if (hintTime !== undefined) lastPoseHintMs = hintTime;
      else if (evidence) lastEvidenceScanTime = seedTime + 450;
      const quickScan = seedTime === undefined && !behindCatcher;
      const windowFrames = frames.filter((frame) => quickScan
        ? frame.timestampMs >= timestampMs - 1350
        : Math.abs(frame.timestampMs - anchor) <= LIVE_WINDOW_MS);
      const releaseEvents = release ? [{ ...release, releaseMs: anchor }] : undefined;
      let scanRegion = region;
      if (manualCheckpoints && !scanRegion) {
        const { releaseBox, strikeZoneBox } = manualCheckpoints;
        const x = Math.max(0, Math.min(releaseBox.cx - releaseBox.width / 2, strikeZoneBox.cx - strikeZoneBox.width / 2) - 0.04);
        const y = Math.max(0, Math.min(releaseBox.cy - releaseBox.height / 2, strikeZoneBox.cy - strikeZoneBox.height / 2) - 0.04);
        const right = Math.min(1, Math.max(releaseBox.cx + releaseBox.width / 2, strikeZoneBox.cx + strikeZoneBox.width / 2) + 0.04);
        const bottom = Math.min(1, Math.max(releaseBox.cy + releaseBox.height / 2, strikeZoneBox.cy + strikeZoneBox.height / 2) + 0.04);
        scanRegion = { x, y, width: right - x, height: bottom - y };
      }
      verifyingLiveAnchors.add(anchor);
      void (async () => {
          if (stopped || offset !== timestampOffset ||
              (lastLiveCatchMsRef.current >= anchor + offset + 150 &&
               lastLiveCatchMsRef.current <= anchor + offset + 1200)) return;
          const poseBitmap = (frame: MotionFrame, x0: number, y0: number, bitmapWidth: number, bitmapHeight: number) => {
            const image = new ImageData(bitmapWidth, bitmapHeight);
            for (let row = 0; row < bitmapHeight; row++) {
              for (let col = 0; col < bitmapWidth; col++) {
                const value = frame.gray[(y0 + row) * width + x0 + col];
                const index = (row * bitmapWidth + col) * 4;
                image.data[index] = image.data[index + 1] = image.data[index + 2] = value;
                image.data[index + 3] = 255;
              }
            }
            return createImageBitmap(image);
          };
          const fullPoses = new Map<number, ReturnType<NonNullable<typeof onScanPoseFrame>>>();
          const scanFullPose = (frame: MotionFrame) => {
            if (!onScanPoseFrame || !isPoseReady) return Promise.resolve(null);
            const cached = fullPoses.get(frame.timestampMs);
            if (cached) return cached;
            const result = poseBitmap(frame, 0, 0, width, height)
              .then((bitmap) => onScanPoseFrame(bitmap, frame.timestampMs, width, height))
              .catch(() => null);
            fullPoses.set(frame.timestampMs, result);
            return result;
          };
          const catcherGate = new PitcherPoseGate();
          let scanFrames = windowFrames;
          let scanReleases = releaseEvents;
          if (behindCatcher && !manualCheckpoints && onScanPoseFrame && isPoseReady) {
            const mapped: MotionFrame[] = [];
            const columns = [0.37, 0.57, 0.17];
            let column = columns[0];
            let catcherPose: MotionFrame['catcherPose'] = null;
            let lastPoseMs = -Infinity;
            const cropWidth = Math.round(width * 0.268);
            const cropHeight = Math.round(height * 0.43);
            const top = Math.round(height * 0.12);
            for (const frame of windowFrames) {
              if (stopped || offset !== timestampOffset) return;
              if (frame.timestampMs - lastPoseMs >= 49 && frame.timestampMs >= anchor - 850) {
                lastPoseMs = frame.timestampMs;
                catcherPose = await scanFullPose(frame);
                if (frame.timestampMs <= anchor + 550) {
                  let pitcher = null;
                  for (const left of [column, ...columns.filter((x) => x !== column)]) {
                    const x = Math.round(width * left);
                    const bitmap = await poseBitmap(frame, x, top, cropWidth, cropHeight);
                    const pose = await onScanPoseFrame(bitmap, frame.timestampMs, cropWidth, cropHeight);
                    const candidate = pose?.map(([px, py, confidence]) => [px + x, py + top, confidence] as const) ?? null;
                    if (isDistantPitcherPose(candidate, catcherPose, height)) {
                      pitcher = candidate;
                      column = left;
                      break;
                    }
                  }
                  catcherGate.ingest(pitcher?.map(([x, y, confidence]) =>
                    [x * w / width, y * h / height, confidence] as const) ?? null, frame.timestampMs);
                }
              }
              mapped.push({
                ...frame,
                exclusion: catcherGate.getLatestExclusion(frame.timestampMs),
                catcherPose: catcherPose?.map(([x, y, confidence]) =>
                  [x * w / width, y * h / height, confidence] as const) ?? null,
              });
            }
            scanReleases = catcherGate.getDominantReleases();
            if (!mapped.length || stopped || offset !== timestampOffset) return;
            scanFrames = mapped;
          }
          const tracks = await scanLiveMotion(true, scanFrames, width, height, w, h, scanRegion, scanReleases?.length ? scanReleases : undefined, cameraAngle);
          if (stopped || offset !== timestampOffset) return;
          const orderByRelease = (candidates: BallDetection[][]) => {
            const usable = candidates.filter((track) => track.length >= 6);
            if (quickScan && !manualCheckpoints) {
              const shrinkage = (track: BallDetection[]) => {
                const start = track[0], end = track[track.length - 1];
                return Math.min(
                  4,
                  equivalentBallDiameter(start.width, start.height) /
                    Math.max(1, equivalentBallDiameter(end.width, end.height)),
                );
              };
              usable.sort((a, b) => shrinkage(b) - shrinkage(a));
            } else if (release) {
              usable.sort((a, b) => Math.abs(a[0].timestampMs - anchor) - Math.abs(b[0].timestampMs - anchor));
            }
            return usable;
          };
          async function* candidateTracks() {
            yield* orderByRelease(tracks);
            // A false pose peak can still produce a long foreground track.
            // Retry the buffered frames when all guided tracks fail endpoint checks.
            if (!behindCatcher && releaseEvents?.length && tracks.some((track) => track.length >= 6) &&
                !stopped && offset === timestampOffset) {
              yield* orderByRelease(await scanLiveMotion(true, windowFrames, width, height, w, h, scanRegion, undefined, cameraAngle));
            }
          }
          if (manualCheckpoints) {
            for await (const track of candidateTracks()) {
              if (stopped || offset !== timestampOffset) return;
              if (track.length < 8) continue;
              const result = measureCheckpointFlight(track, manualCheckpoints, w, h, calibratedFlightDistance);
              if (!result || result.arrivalTimestampMs + offset <= lastLiveCatchMsRef.current + 1050) continue;
              lastLiveCatchMsRef.current = result.arrivalTimestampMs + offset;
              setCaptureMessage(`平均球速約 ${result.averageKmh.toFixed(1)} km/h（影格範圍 ${result.minKmh.toFixed(1)}–${result.maxKmh.toFixed(1)} km/h）`);
              resetTrack();
              break;
            }
            return;
          }
          const frameTimesMs = windowFrames.map((frame) => frame.timestampMs);
          for await (const detections of candidateTracks()) {
            if (evidence && !evidence.every((sample) => detections.some((point) =>
              Math.abs(point.timestampMs + offset - sample.timestampMs) <= 55 &&
              Math.hypot(point.x - sample.x, point.y - sample.y) <= shortSide * 0.045,
            ))) continue;
            const params = {
              detections, videoWidth: w, videoHeight: h, cameraAngle, discipline, distanceMeters,
              preferredPitchType: selectedPitchType, isFinalized: true, adjustForSparseDetections: false,
            };
            let record = computeRealPitchFromDetections(params);
            if (!record || !record.measurement || record.measurement.detectionCount < 6) continue;
            let rawCatchMs = record.measurement.catchTimestampMs ?? timestampMs;
            if (quickScan && timestampMs - rawCatchMs > 700) continue;
            if (quickScan && !manualCheckpoints) {
              const first = detections[0];
              const last = detections[detections.length - 1];
              if (
                equivalentBallDiameter(first.width, first.height) <
                equivalentBallDiameter(last.width, last.height) * 1.25
              ) {
                continue;
              }
            }
            if (rawCatchMs + offset <= lastLiveCatchMsRef.current + 1050 || timestampMs - rawCatchMs < 199) continue;

            // 若能偵測到捕手手套則精修接球端點；若投向球網、無前景人物（如單人投網／桌面鏡頭）或 pose 未就緒時安全放行
            const nearArrival = windowFrames.filter((frame) =>
              frame.timestampMs >= rawCatchMs - 145 && frame.timestampMs <= rawCatchMs + 30,
            ).sort((a, b) => Math.abs(a.timestampMs - (rawCatchMs - 35)) - Math.abs(b.timestampMs - (rawCatchMs - 35)))
              .slice(0, quickScan ? 3 : 6);
            const x = record.ribbonPath.endX * width;
            const y = record.ribbonPath.endY * height;
            const side = Math.round(Math.min(width, height) * 0.24);
            const left = Math.max(0, Math.min(width - side, Math.round(x - side / 2)));
            const top = Math.max(0, Math.min(height - side, Math.round(y - side / 2)));
            let outsidePitcher = behindCatcher || !onScanPoseFrame || !isPoseReady;
            let fgPoseSeen = false;
            if (!outsidePitcher || (onScanPoseFrame && isPoseReady)) {
              for (const frame of nearArrival) {
                if (stopped || offset !== timestampOffset) return;
                try {
                  if (!behindCatcher) {
                    const fgPose = await scanFullPose(frame);
                    const visiblePts = fgPose?.filter((p) => p[2] >= 0.25).length ?? 0;
                    if (visiblePts >= 4) {
                      fgPoseSeen = true;
                      if (!isOutsideForegroundPlayer(fgPose, x, y)) continue;
                      outsidePitcher = true;
                    }
                  }
                  const glovePose = behindCatcher
                    ? await scanFullPose(frame)
                    : await poseBitmap(frame, left, top, side, side)
                        .then((crop) => onScanPoseFrame!(crop, frame.timestampMs, side, side));
                  const gloveLeft = behindCatcher ? 0 : left;
                  const gloveTop = behindCatcher ? 0 : top;
                  const gloveScale = behindCatcher ? height : side;
                  if (!isNearCatcherGlove(glovePose, x - gloveLeft, y - gloveTop, gloveScale)) continue;

                  // A moving glove can extend the apparent track after reception.
                  // Locate its first close contact followed by another sample in the glove area.
                  const nearWrist = (point: BallDetection, radius: number) => isNearCatcherGlove(
                    glovePose, point.x * width / w - gloveLeft, point.y * height / h - gloveTop, gloveScale, radius,
                  );
                  const contactTrack = behindCatcher ? null : bracketGloveContact(detections, rawCatchMs, nearWrist) ??
                    clipAtGloveEntry(detections, rawCatchMs, frameTimesMs, nearWrist);
                  if (contactTrack) {
                    const contact = computeRealPitchFromDetections({ ...params, detections: contactTrack });
                    if (contact?.measurement && contact.measurement.detectionCount >= 6) {
                      record = contact;
                      rawCatchMs = contact.measurement.catchTimestampMs ?? contactTrack[contactTrack.length - 1].timestampMs;
                    }
                  }
                  break;
                } catch {
                  // A neighboring frame can show the glove when the arrival frame is blurred.
                }
              }
            }
            if (!fgPoseSeen && !poseGate?.isPoseAvailable(rawCatchMs + offset)) {
              outsidePitcher = true;
            }
            if (!outsidePitcher) continue;
            const rawReleaseMs = record.measurement?.releaseTimestampMs;
            if (rawReleaseMs === undefined || !record.measurement) continue;
            record.measurement.endpointGap = hasEndpointGap(frameTimesMs, rawReleaseMs, rawCatchMs);
            const startX = record.ribbonPath.startX * width;
            const startY = record.ribbonPath.startY * height;
            if (behindCatcher && scanReleases?.length && !matchesDistantPitcherRelease(
              scanReleases, rawReleaseMs, startX * w / width, startY * h / height, shortSide,
            ) && detections.length < 9) continue;
            // 若 PitcherPoseGate 已鎖定出手窗口、YOLO 已有球點證據、或環境無可用骨架（需符合單向飛行走廊），皆可通過校驗
            let releaseVerified = Boolean(
              (scanReleases && scanReleases.length > 0) ||
              (evidence && evidence.length >= 2) ||
              (behindCatcher && detections.length >= 8) ||
              (!fgPoseSeen && (!onScanPoseFrame || !isPoseReady || !poseGate?.isPoseAvailable(rawReleaseMs + offset))),
            );
            if (!releaseVerified && onScanPoseFrame && isPoseReady) {
              const releaseFrames = windowFrames.filter((frame) =>
                frame.timestampMs >= rawReleaseMs - 100 && frame.timestampMs <= rawReleaseMs + 40,
              ).sort((a, b) => Math.abs(a.timestampMs - rawReleaseMs) - Math.abs(b.timestampMs - rawReleaseMs)).slice(0, 6);
              for (const frame of releaseFrames) {
                if (stopped || offset !== timestampOffset) return;
                try {
                  const pitcher = await scanFullPose(frame);
                  if (!behindCatcher && isNearPitcherRelease(pitcher, startX, startY, height)) {
                    releaseVerified = true;
                    break;
                  }
                  const pitchWidth = Math.round(Math.min(width, height) * (behindCatcher ? 0.24 : 0.64));
                  const pitchHeight = Math.round(Math.min(width, height) * (behindCatcher ? 0.30 : 0.85));
                  const pitchLeft = Math.max(0, Math.min(width - pitchWidth, Math.round(startX - pitchWidth / 2)));
                  const pitchTop = Math.max(0, Math.min(height - pitchHeight, Math.round(startY - pitchHeight * 0.44)));
                  const crop = await poseBitmap(frame, pitchLeft, pitchTop, pitchWidth, pitchHeight);
                  const arm = await onScanPoseFrame(crop, frame.timestampMs, pitchWidth, pitchHeight);
                  if ((!behindCatcher || isDistantPitcherPose(arm, pitcher, height)) &&
                      isNearPitcherRelease(arm, startX - pitchLeft, startY - pitchTop, height)) {
                    releaseVerified = true;
                    break;
                  }
                } catch {
                  // Try the other buffered release frame if pose inference failed.
                }
              }
            }
            if (!releaseVerified) continue;
            const normCatchMs = rawCatchMs + offset;
            const normReleaseMs = rawReleaseMs + offset;
            if (stopped || offset !== timestampOffset ||
                normCatchMs <= lastLiveCatchMsRef.current + 1050 ||
                (lastLiveCatchMsRef.current >= anchor + offset + 150 &&
                 lastLiveCatchMsRef.current <= anchor + offset + 1200)) return;
            const normalizedRecord = {
              ...record,
              measurement: {
                ...record.measurement,
                catchTimestampMs: normCatchMs,
                releaseTimestampMs: normReleaseMs,
              },
            };
            if (publishMeasuredLivePitch(normalizedRecord, detections, 'motion', true, w, h)) {
              break;
            }
          }
      })().catch(() => {
        if (!stopped && offset === timestampOffset) setCaptureMessage('暫時無法確認球路，請再投一球。');
      }).finally(() => verifyingLiveAnchors.delete(anchor));
    };

    const captureBitmap = async (source: HTMLVideoElement | VideoFrame) => {
      if (region) {
        const cropWidth = Math.max(1, Math.round(region.width * video.videoWidth));
        const cropHeight = Math.max(1, Math.round(region.height * video.videoHeight));
        if (fallbackCanvas.width !== cropWidth) fallbackCanvas.width = cropWidth;
        if (fallbackCanvas.height !== cropHeight) fallbackCanvas.height = cropHeight;
        const ctx = fallbackCanvas.getContext('2d');
        if (!ctx) throw new Error('Cannot crop video frame');
        ctx.drawImage(source, region.x * video.videoWidth, region.y * video.videoHeight,
          region.width * video.videoWidth, region.height * video.videoHeight,
          0, 0, fallbackCanvas.width, fallbackCanvas.height);
        return createImageBitmap(fallbackCanvas);
      }
      try {
        return await createImageBitmap(source);
      } catch {
        fallbackCanvas.width = video.videoWidth;
        fallbackCanvas.height = video.videoHeight;
        const context = fallbackCanvas.getContext('2d');
        if (!context) throw new Error('Cannot capture video frame');
        context.drawImage(source, 0, 0);
        return createImageBitmap(fallbackCanvas);
      }
    };

    const sendFrame = (mediaTime: number, capturedFrame?: VideoFrame) => {
      if (
        !readyRef.current ||
        choosingRegion || reviewingFlight ||
        calibrating ||
        discipline !== 'pitching' ||
        isBusyRef.current ||
        video.readyState < 2 ||
        video.paused ||
        video.ended ||
        video.seeking ||
        video.videoWidth === 0
      ) {
        return;
      }
      isBusyRef.current = true;
      const w = video.videoWidth;
      const h = video.videoHeight;
      const mediaTimeMs = mediaTime * 1000;
      timestampOffset ??= lastSentTimestampMsRef.current + 1 - mediaTimeMs;
      timestampOffsetRef.current = timestampOffset;
      const offset = timestampOffset;
      const timestampMs = mediaTimeMs + offset;
      lastSentTimestampMsRef.current = timestampMs;
      const ownedFrame = capturedFrame?.clone();
      captureBitmap(ownedFrame ?? video).finally(() => ownedFrame?.close()).then((bitmap) => {
        if (stopped || offset !== timestampOffset) {
          bitmap.close();
          isBusyRef.current = false;
          return;
        }
        // Only accept worker responses from this capture source.
        if (sentTimestamps.size >= 32) {
          sentTimestamps.delete(sentTimestamps.values().next().value!);
        }
        sentTimestamps.add(timestampMs);
        try {
          // 球體飛行中（已有 >= 2 幀）推算下一幀預測位置，供 Worker 在遠端小球縮小漏抓時自動 2.8x 局部放大補抓
          let predictedRoi: { x: number; y: number; radius: number } | undefined;
          const trk = activeTrackRef.current;
          if (!region && trk.length >= 2) {
            const p1 = trk[trk.length - 2];
            const p2 = trk[trk.length - 1];
            const dtNow = timestampMs - p2.timestampMs;
            const dtPrev = Math.max(1, p2.timestampMs - p1.timestampMs);
            if (dtNow > 0 && dtNow <= 220) {
              predictedRoi = {
                x: p2.x + ((p2.x - p1.x) / dtPrev) * dtNow,
                y: p2.y + ((p2.y - p1.y) / dtPrev) * dtNow,
                radius: Math.max(54, w * 0.14),
              };
            }
          }
          onFrame(bitmap, timestampMs, region ? bitmap.width : w, region ? bitmap.height : h, predictedRoi);
        } catch (error) {
          bitmap.close();
          throw error;
        }
      }).catch(() => {
        isBusyRef.current = false;
        if (!stopped) setCaptureMessage('無法擷取影片畫面。');
      });
    };

    const stopTrackFrames = () => {
      const reader = cameraReader;
      cameraReader = null;
      if (reader) void reader.cancel().catch(() => {});
      cameraBranch?.stop();
      cameraBranch = null;
    };

    const startTrackFrames = (mediaTime: number): boolean => {
      if (cameraReader) return true;
      if (uploadedVideoUrl || trackFramesUnavailable) return false;
      const liveTrack = liveStreamRef.current?.getVideoTracks()[0];
      const Processor = (globalThis as typeof globalThis & {
        MediaStreamTrackProcessor?: new (options: {
          track: MediaStreamTrack; maxBufferSize: number;
        }) => { readable: ReadableStream<VideoFrame> };
      }).MediaStreamTrackProcessor;
      if (!liveTrack || !Processor) return false;

      let reader: ReadableStreamDefaultReader<VideoFrame>;
      try {
        cameraBranch = liveTrack.clone();
        reader = new Processor({ track: cameraBranch, maxBufferSize: 8 }).readable.getReader();
        cameraReader = reader;
      } catch {
        trackFramesUnavailable = true;
        stopTrackFrames();
        return false;
      }
      let firstCaptureUs: number | undefined;
      void (async () => {
        try {
          while (!stopped && cameraReader === reader) {
            const { done, value: frame } = await reader.read();
            if (done) break;
            try {
              if (stopped || cameraReader !== reader) break;
              if (frame.displayWidth !== video.videoWidth || frame.displayHeight !== video.videoHeight) {
                throw new Error('Camera frame orientation differs from preview');
              }
              firstCaptureUs ??= frame.timestamp;
              const capturedTime = mediaTime + (frame.timestamp - firstCaptureUs) / 1_000_000;
              captureLiveMotion(capturedTime, frame);
              sendFrame(capturedTime, frame);
            } finally {
              frame.close();
            }
          }
        } catch {
          // Continue through the preview on browsers or camera drivers with an unusable track reader.
        } finally {
          if (cameraReader === reader) {
            trackFramesUnavailable = true;
            stopTrackFrames();
            if (!stopped) resetSource();
          }
        }
      })();
      return true;
    };

    const processPreviewFrame = (mediaTime: number) => {
      sampleActivity(mediaTime);
      if (startTrackFrames(mediaTime)) return;
      captureLiveMotion(mediaTime);
      sendFrame(mediaTime);
    };

    if (typeof video.requestVideoFrameCallback === 'function') {
      const onVideoFrame = (_now: DOMHighResTimeStamp, meta: VideoFrameMetadata) => {
        if (stopped) return;
        // 1.0x 播放期間持續紀錄真實 mediaTime，供停片後推算原生 FPS
        if (uploadedVideoUrl && !video.paused && !video.seeking) {
          activityProfilerRef.current.recordMediaTime(meta.mediaTime);
        }
        if (meta.mediaTime !== lastMediaTime) {
          lastMediaTime = meta.mediaTime;
          processPreviewFrame(meta.mediaTime);
        }
        rvfcId = video.requestVideoFrameCallback!(onVideoFrame);
      };
      rvfcId = video.requestVideoFrameCallback(onVideoFrame);
    } else {
      const onRaf = () => {
        if (stopped) return;
        if (video.currentTime !== lastMediaTime) {
          lastMediaTime = video.currentTime;
          processPreviewFrame(lastMediaTime);
        }
        rafId = requestAnimationFrame(onRaf);
      };
      rafId = requestAnimationFrame(onRaf);
    }

    return () => {
      stopped = true;
      stopTrackFrames();
      sentTimestamps.clear();
      video.removeEventListener('seeking', resetSource);
      if (rvfcId !== null && video.cancelVideoFrameCallback) {
        video.cancelVideoFrameCallback(rvfcId);
      }
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
      }
    };
  }, [region, choosingRegion, calibrating, cameraAngle, discipline, isBusyRef, isPoseReady, onFrame, onPoseFrame, canSamplePose, poseGate, resetTrack, reviewingFlight, uploadedVideoUrl, manualCheckpoints, calibratedFlightDistance,
    distanceMeters, selectedPitchType, publishMeasuredLivePitch, onScanPoseFrame, scanLiveMotion]);

  // 上傳影片維持 1.0x 原速流暢播放，播完後交由 analyzeUploadedPitchWindows 執行零掉幀視窗分析
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !uploadedVideoUrl || !isWorkerReady || discipline !== 'pitching') return;

    video.playbackRate = 1.0;
    setCaptureMessage('');
    void video.play().catch((error: DOMException) => {
      if (error.name !== 'AbortError') {
        setCaptureMessage('無法自動播放。請按「播放並分析」。');
      }
    });
  }, [discipline, isWorkerReady, uploadedVideoUrl]);

  /** 切換至錄影追蹤狀態後的共同啟動作業（絕不中斷 getUserMedia 串流） */
  const startRecordingTrackingUI = useCallback(() => {
    const stream = liveStreamRef.current;
    if (stream) {
      switchToFreshLiveRecorder(stream);
    }
    resetTrack();
    provisionalLiveReleaseRef.current = undefined;
    liveBallEvidenceRef.current = [];
    setRecordingElapsedSec(0);
    syncRecordingState();
    setCaptureMessage('錄影追蹤中，請投球（每球進手套自動測速存片）');
  }, [resetTrack, switchToFreshLiveRecorder, syncRecordingState]);

  /** 當使用者先前於模型載入中按過「錄影」，模型就緒瞬間自動轉入 RECORDING_TRACKING */
  useEffect(() => {
    if (!isWorkerReady || !hasLiveCamera || uploadedVideoUrl) return;
    if (recordingControllerRef.current.onWorkerReady(Date.now())) {
      startRecordingTrackingUI();
    }
  }, [hasLiveCamera, isWorkerReady, startRecordingTrackingUI, uploadedVideoUrl]);

  /** 錄影追蹤計時器（每 250ms 更新畫面紅色計時顯示） */
  useEffect(() => {
    if (recordingState !== 'RECORDING_TRACKING') {
      setRecordingElapsedSec(0);
      return;
    }
    const timer = window.setInterval(() => {
      const startedAt = recordingControllerRef.current.getSnapshot().recordingStartedAtMs;
      if (startedAt !== null) {
        setRecordingElapsedSec(Math.max(0, (Date.now() - startedAt) / 1000));
      }
    }, 250);
    return () => window.clearInterval(timer);
  }, [recordingState]);

  /** 按下「錄影」：經由 LiveRecordingController 立即啟動錄影段與雙軌追蹤 */
  const handlePressRecord = useCallback(() => {
    if (!liveStreamRef.current || uploadedVideoUrl) return;
    if (recordingControllerRef.current.isPendingStartOnReady()) {
      recordingControllerRef.current.cancelPendingStart();
      syncRecordingState();
      setCaptureMessage('');
      return;
    }
    const snap = recordingControllerRef.current.pressRecord(isWorkerReady, Date.now());
    syncRecordingState();
    if (snap.pendingStartOnReady) {
      setCaptureMessage('模型載入中，就緒後自動開始追蹤');
      return;
    }
    if (snap.state === 'RECORDING_TRACKING') {
      startRecordingTrackingUI();
    }
  }, [isWorkerReady, startRecordingTrackingUI, syncRecordingState, uploadedVideoUrl]);

  /**
   * 按下「停止錄影」：
   * 1) 立即封存錄影片段進 IndexedDB（絕不切斷 getUserMedia 串流）
   * 2) 若最後 <= 3.0s liveMotionFrames 仍有未發佈之有效飛行軌跡，直接在記憶體執行 3 幀差分彈道補算
   * 3) 完成後透過 completeFinalization() 回到 IDLE_READY 連續測速待命模式
   */
  const handleStopRecording = useCallback(async () => {
    if (recordingControllerRef.current.getState() !== 'RECORDING_TRACKING') return;
    const streamAtStop = liveStreamRef.current;
    recordingControllerRef.current.requestStopRecording();
    syncRecordingState();
    setCaptureMessage('正在封存錄影並結算球路...');

    try {
      const w = videoRef.current?.videoWidth || frameSize.width;
      const h = videoRef.current?.videoHeight || frameSize.height;
      const clip = await finalizeAndSaveLiveClip();
      // 若封存期間使用者已切換影片或關閉相機，釋放未用 URL 並安全終止尾段補算
      if (liveStreamRef.current !== streamAtStop || !streamAtStop) {
        if (clip.videoUrl) URL.revokeObjectURL(clip.videoUrl);
        return;
      }
      let publishedTail = false;

      // 先檢查即時 YOLO 緩衝軌跡是否有尚未結算的投球
      const rawActive = [...activeTrackRef.current];
      const filteredActive =
        poseGate && cameraAngle === 'behind_pitcher' ? poseGate.filter(rawActive) : rawActive;
      if (filteredActive.length >= 4 && w > 0 && h > 0) {
        const activeRec = computeRealPitchFromDetections({
          detections: filteredActive,
          videoWidth: w,
          videoHeight: h,
          cameraAngle,
          discipline,
          distanceMeters,
          checkpoints: manualCheckpoints,
          preferredPitchType: selectedPitchType,
          isFinalized: true,
        });
        if (activeRec) {
          publishedTail = publishMeasuredLivePitch(
            activeRec,
            filteredActive,
            'yolo',
            true,
            w,
            h,
            clip,
            true
          );
        }
      }

      // 若無已命中之 YOLO 軌跡，對最後 <= 3.0s 記憶體內 liveMotionFrames 直接做 3 幀差分彈道補算（不依賴 <video>.duration）
      if (
        !publishedTail &&
        liveMotionRef.current.frames.length >= 6 &&
        liveMotionRef.current.width > 0 &&
        w > 0 &&
        h > 0
      ) {
        const allFrames = liveMotionRef.current.frames;
        const newestTs = allFrames[allFrames.length - 1].timestampMs;
        const tailFrames = allFrames.filter((f) => newestTs - f.timestampMs <= 3000);
        if (tailFrames.length >= 6) {
          let scanRegion = region;
          if (manualCheckpoints && !scanRegion) {
            const { releaseBox, strikeZoneBox } = manualCheckpoints;
            const rx = Math.max(
              0,
              Math.min(
                releaseBox.cx - releaseBox.width / 2,
                strikeZoneBox.cx - strikeZoneBox.width / 2
              ) - 0.04
            );
            const ry = Math.max(
              0,
              Math.min(
                releaseBox.cy - releaseBox.height / 2,
                strikeZoneBox.cy - strikeZoneBox.height / 2
              ) - 0.04
            );
            const right = Math.min(
              1,
              Math.max(
                releaseBox.cx + releaseBox.width / 2,
                strikeZoneBox.cx + strikeZoneBox.width / 2
              ) + 0.04
            );
            const bottom = Math.min(
              1,
              Math.max(
                releaseBox.cy + releaseBox.height / 2,
                strikeZoneBox.cy + strikeZoneBox.height / 2
              ) + 0.04
            );
            scanRegion = { x: rx, y: ry, width: right - rx, height: bottom - ry };
          }
          const tracks = await scanLiveMotion(
            true,
            tailFrames,
            liveMotionRef.current.width,
            liveMotionRef.current.height,
            w,
            h,
            scanRegion,
            undefined,
            cameraAngle
          );
          if (liveStreamRef.current !== streamAtStop) {
            if (clip.videoUrl) URL.revokeObjectURL(clip.videoUrl);
            return;
          }
          const offset = timestampOffsetRef.current ?? 0;
          for (const track of tracks) {
            if (track.length < 6) continue;
            const record = computeRealPitchFromDetections({
              detections: track,
              videoWidth: w,
              videoHeight: h,
              cameraAngle,
              discipline,
              distanceMeters,
              checkpoints: manualCheckpoints,
              preferredPitchType: selectedPitchType,
              isFinalized: true,
              adjustForSparseDetections: false,
            });
            if (!record || !record.measurement) continue;
            const catchMs =
              (record.measurement.catchTimestampMs ?? track[track.length - 1].timestampMs) +
              offset;
            const releaseMs =
              (record.measurement.releaseTimestampMs ?? track[0].timestampMs) + offset;
            const alignedRecord = {
              ...record,
              measurement: {
                ...record.measurement,
                catchTimestampMs: catchMs,
                releaseTimestampMs: releaseMs,
              },
            };
            if (publishMeasuredLivePitch(alignedRecord, track, 'motion', true, w, h, clip, true)) {
              publishedTail = true;
              break;
            }
          }
        }
      }

      if (!publishedTail && clip.videoUrl) {
        URL.revokeObjectURL(clip.videoUrl);
      }
      setCaptureMessage(
        publishedTail
          ? ''
          : clip.videoClipId
            ? '已停止錄影並封存片段至本機儲存。'
            : '已停止錄影，回到連續測速待命模式。'
      );
    } finally {
      recordingControllerRef.current.completeFinalization();
      syncRecordingState();
    }
  }, [
    cameraAngle,
    discipline,
    distanceMeters,
    finalizeAndSaveLiveClip,
    frameSize.height,
    frameSize.width,
    manualCheckpoints,
    poseGate,
    publishMeasuredLivePitch,
    region,
    scanLiveMotion,
    selectedPitchType,
    syncRecordingState,
  ]);

  // 隨時感知投球動作：一開始投球立刻清除上一球軌跡，但「絕不中斷相機串流」，保持像測速槍一樣連續不斷測速＋背景自動存片
  useEffect(() => {
    if (!hasLiveCamera || uploadedVideoUrl || !isWorkerReady) return;
    if (actionPhase === 'pitching_start' && actionConfidence >= 0.55) {
      actionStartStreakRef.current += 1;
      if (actionStartStreakRef.current === 2 && currentPitch) {
        setDismissedPitchId(currentPitch.id);
      }
    } else {
      actionStartStreakRef.current = 0;
    }
  }, [actionConfidence, actionPhase, currentPitch, hasLiveCamera, isWorkerReady, uploadedVideoUrl]);

  useEffect(() => {
    const rawCands = latestCandidates.length > 0 ? latestCandidates : latestBall ? [latestBall] : [];
    const primaryTs = rawCands[0]?.timestampMs;
    if (primaryTs === undefined || !sentTimestampsRef.current.delete(primaryTs)) return;
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;

    const fullFrame = region ? rawCands.map((sample) => {
      const width = region.width * video.videoWidth;
      const height = region.height * video.videoHeight;
      const sx = width / Math.max(1, Math.round(width));
      const sy = height / Math.max(1, Math.round(height));
      return { ...sample, x: region.x * video.videoWidth + sample.x * sx,
        y: region.y * video.videoHeight + sample.y * sy, width: sample.width * sx, height: sample.height * sy };
    }) : rawCands;
    const corridorCandidates = fullFrame.filter((candidate) =>
      isFlightCorridorBall(candidate, video.videoWidth, video.videoHeight, Boolean(region)));
    const previousFrames = recentBallFramesRef.current;
    previousFrames.push(corridorCandidates);
    if (previousFrames.length > 90) previousFrames.shift();
    const staticBins = persistentBackgroundBins(previousFrames);
    const dynamicCands: BallDetection[] = [];
    for (const c of corridorCandidates) {
      const bin = spatialCellBin(c);
      if (staticBins.has(bin)) continue;
      if (!isFlightCorridorBall(c, video.videoWidth, video.videoHeight, Boolean(region), { staticBins })) {
        continue;
      }
      // 2. 前景投手球褲骨架屏蔽（球褲／膝蓋／白鞋反光絕不啟動假軌跡）
      const detSize = Math.max(c.width, c.height);
      if (
        !region &&
        poseGate?.isInsidePitcherPants(c.x, c.y, c.timestampMs, detSize, activeTrackRef.current.length)
      ) {
        continue;
      }
      // 2b. 手還沒真的把球投出去之前（球緊貼慢速手腕）絕不開始計時或畫線
      if (
        !region &&
        activeTrackRef.current.length < 2 &&
        poseGate?.isBallStillInHand(c.x, c.y, c.timestampMs)
      ) {
        continue;
      }
      dynamicCands.push(c);
    }
    if (!uploadedVideoUrl) {
      const evidence = liveBallEvidenceRef.current
        .filter((frame) => primaryTs - frame[0].timestampMs <= 2600);
      const trusted = dynamicCands.filter((sample) => sample.confidence >= 0.48);
      if (trusted.length) evidence.push(trusted);
      liveBallEvidenceRef.current = evidence;
    }
    if (dynamicCands.length === 0) return;

    // 3. 飛行中嚴格鎖定「速度錐＋單向飛行走廊」（防止球突然跳去奇怪的地方或接球後回傳倒拉）
    const curTrack = activeTrackRef.current;
    let chosenBall = dynamicCands[0];
    let hitGloveStop = false;
    if (curTrack.length >= 2) {
      const p1 = curTrack[curTrack.length - 2];
      const p2 = curTrack[curTrack.length - 1];
      const dtNow = primaryTs - p2.timestampMs;
      const dtPrev = Math.max(1, p2.timestampMs - p1.timestampMs);
      if (dtNow > 0 && dtNow <= 260) {
        const vx = (p2.x - p1.x) / dtPrev;
        const vy = (p2.y - p1.y) / dtPrev;
        const speedPxPerMs = Math.hypot(vx, vy);
        const predX = p2.x + vx * dtNow;
        const predY = p2.y + vy * dtNow;
        // 緊縮速度錐半徑：跟得上高速球，絕不亂跳去遠處雜訊
        const radius = Math.max(36, Math.min(video.videoWidth * 0.095, speedPxPerMs * dtNow * 1.7 + 26));
        const dirX = p2.x - curTrack[0].x;
        const dirY = p2.y - curTrack[0].y;
        const dirLen = Math.hypot(dirX, dirY);

        const near = dynamicCands.filter((c) => {
          if (Math.hypot(c.x - predX, c.y - predY) > radius) return false;
          // 已有 >= 3 幀時禁止往反方向折返或大幅偏離主球路走廊
          if (curTrack.length >= 3 && dirLen >= 18) {
            const sx = c.x - p2.x;
            const sy = c.y - p2.y;
            const sLen = Math.hypot(sx, sy);
            if (sLen > 6 && (sx * dirX + sy * dirY) / (sLen * dirLen) < -0.15) return false;
            const perpDist = Math.abs((c.x - curTrack[0].x) * dirY - (c.y - curTrack[0].y) * dirX) / dirLen;
            if (perpDist > Math.max(38, video.videoWidth * 0.065)) return false;
          }
          return true;
        });

        if (near.length > 0) {
          chosenBall = near.reduce((best, c) =>
            Math.hypot(c.x - predX, c.y - predY) < Math.hypot(best.x - predX, best.y - predY) ? c : best,
          );
          // 進手套即停偵測：飛行已 >= 320ms 且最後一步明顯驟停在手套內 -> 立刻結算，不收進手套後的回傳雜點
          const prevStep = Math.hypot(p2.x - p1.x, p2.y - p1.y);
          const curStep = Math.hypot(chosenBall.x - p2.x, chosenBall.y - p2.y);
          const elapsedFlight = chosenBall.timestampMs - curTrack[0].timestampMs;
          if (curTrack.length >= 4 && elapsedFlight >= 320 && prevStep >= 8 && curStep <= Math.max(4, prevStep * 0.25)) {
            hitGloveStop = true;
          }
        } else if (curTrack.length >= 4) {
          // 已在穩定飛行中但候選都在速度錐外 -> 雜訊點，不破壞現有軌跡
          return;
        }
      }
    }

    const track = activeTrackRef.current;
    const betweenSamples = track.length
      ? chosenBall.timestampMs - track[track.length - 1].timestampMs
      : 0;
    // 允許 WASM 偶發掉 1–2 幀（最高 260ms 間隔不斷軌），避免 5–9 幀真實飛行球被中途清空
    const trackGapLimitMs = Math.max(MAX_PITCH_SAMPLE_GAP_MS, 260);
    if (track.length && (betweenSamples <= 0 || (!manualCheckpoints && betweenSamples > trackGapLimitMs) ||
      chosenBall.timestampMs - track[0].timestampMs > 1600)) {
      resetTrack();
    }

    const activeTrack = activeTrackRef.current;
    activeTrack.push(chosenBall);
    if (uploadedVideoUrl) {
      detectedInFileRef.current += 1;
      const offset = timestampOffsetRef.current ?? 0;
      const seedSec = Math.max(0, (chosenBall.timestampMs - offset) / 1000);
      if (Number.isFinite(seedSec)) yoloSeedTimesRef.current.push(seedSec);
    }
    // 至少確認 2 幀連續飛行才畫出軌跡線，避免單幀零星點亂閃
    if (activeTrack.length >= 2) {
      setLiveTrackDots([...activeTrack]);
    }
    if (manualCheckpoints) {
      // Fixed-camera measurements are finalized from the buffered camera frames.
      if (!uploadedVideoUrl) return;
      const sample = activeTrack[activeTrack.length - 1];
      const samples = endpointSamplesRef.current.filter(
        previous => sample.timestampMs - previous.timestampMs <= 1600,
      );
      samples.push(sample);
      endpointSamplesRef.current = samples;
      const result = measureCheckpointFlight(
        samples, manualCheckpoints, video.videoWidth, video.videoHeight, calibratedFlightDistance,
      );
      if (result) {
        if (uploadedVideoUrl) measuredInFileRef.current += 1;
        setCaptureMessage(`平均球速約 ${result.averageKmh.toFixed(1)} km/h（依影格估計 ${result.minKmh.toFixed(1)}–${result.maxKmh.toFixed(1)} km/h，距離 ${calibratedFlightDistance.toFixed(2)} 公尺）`);
        resetTrack();
      }
      return;
    }
    // 上傳影片統一交由播完後的零掉幀決定性分析結算，避免 1.0x 即時播放因 CPU 掉幀導致每次測速漂移
    if (uploadedVideoUrl) return;
    const filteredActive =
      poseGate && cameraAngle === 'behind_pitcher' ? poseGate.filter(activeTrack) : activeTrack;
    const record = computeRealPitchFromDetections({
      detections: filteredActive,
      videoWidth: video.videoWidth,
      videoHeight: video.videoHeight,
      cameraAngle,
      discipline,
      distanceMeters,
      checkpoints: manualCheckpoints,
      preferredPitchType: selectedPitchType,
      videoUrl: uploadedVideoUrl ?? undefined,
      isFinalized: hitGloveStop,
    });

    if (record) {
      // YOLO 快路徑命中後直接經由雙軌仲裁發佈（±1050ms 去重 + 唯一 Clip 擁有權），不再靜默只設 provisional 而吞球
      const published = publishMeasuredLivePitch(
        record,
        filteredActive,
        'yolo',
        hitGloveStop,
        video.videoWidth,
        video.videoHeight
      );
      if (published) return;
      if (hitGloveStop) {
        resetTrack();
        return;
      }
    }

    if (flushTimerRef.current !== null) window.clearTimeout(flushTimerRef.current);
    flushTimerRef.current = window.setTimeout(() => {
      const rawBuffered = [...activeTrackRef.current];
      const buffered = poseGate && cameraAngle === 'behind_pitcher' ? poseGate.filter(rawBuffered) : rawBuffered;
      if (buffered.length >= 4 && video.videoWidth > 0 && video.videoHeight > 0) {
        const autoRec =
          computeRealPitchFromDetections({
            detections: buffered,
            videoWidth: video.videoWidth,
            videoHeight: video.videoHeight,
            cameraAngle,
            discipline,
            distanceMeters,
            checkpoints: manualCheckpoints,
            preferredPitchType: selectedPitchType,
            videoUrl: uploadedVideoUrl ?? undefined,
            isFinalized: true,
          });
        if (autoRec) {
          const published = publishMeasuredLivePitch(
            autoRec,
            buffered,
            'yolo',
            true,
            video.videoWidth,
            video.videoHeight
          );
          if (published) return;
        }
      }
      if (buffered.length >= 3) {
        setCaptureMessage('有偵測到球，但還無法確認出手與接球。可調整測速框後再試。');
      }
      resetTrack();
    }, 200);
  }, [
    cameraAngle,
    manualCheckpoints,
    calibratedFlightDistance,
    discipline,
    distanceMeters,
    latestBall,
    latestCandidates,
    poseGate,
    publishMeasuredLivePitch,
    region,
    resetTrack,
    selectedPitchType,
    uploadedVideoUrl,
  ]);

  useEffect(() => () => {
    if (flushTimerRef.current !== null) window.clearTimeout(flushTimerRef.current);
  }, []);

  useEffect(() => {
    if (!isAnimatingRibbon) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      return;
    }

    let lastTime = performance.now();
    let lastVideoSyncPerf = 0;
    const durationMs = 1000 / playbackSpeed;

    const tick = (now: number) => {
      const dt = now - lastTime;
      lastTime = now;
      setProgress((prev) => {
        const next = prev + dt / durationMs;
        const clamped = next >= 1 ? 1 : next;
        // 同步將上傳影片畫面逐幀推進至有球區間 [releaseSec .. catchSec]，避免畫面停在片尾移鏡廢幀
        if (activeUploadedWindow && videoRef.current && (now - lastVideoSyncPerf >= 32 || clamped >= 1)) {
          lastVideoSyncPerf = now;
          const targetSec =
            activeUploadedWindow.releaseSec +
            (activeUploadedWindow.catchSec - activeUploadedWindow.releaseSec) * clamped;
          seekVideoSilently(videoRef.current, targetSec);
        }
        if (next >= 1) {
          setIsAnimatingRibbon(false);
          return 1;
        }
        return next;
      });
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [activeUploadedWindow, isAnimatingRibbon, playbackSpeed, seekVideoSilently]);

  const stageW = STAGE_W;
  const stageH = STAGE_H;

  const ribbonSamples = useMemo(
    () =>
      displayPitch
        ? sampleQuadraticRibbon(displayPitch.ribbonPath, stageW, stageH, progress)
        : [],
    [displayPitch, progress]
  );

  const polygonPoints = useMemo(
    () => buildTaperedRibbonPolygon(ribbonSamples),
    [ribbonSamples]
  );

  const firstSample = ribbonSamples[0];
  const lastSample = ribbonSamples[ribbonSamples.length - 1];

  const handleVideoFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.currentTarget.value = '';
    setUploadedPitches([]);
    setUploadedPitchIndex(0);
    const video = videoRef.current;
    if (video?.srcObject instanceof MediaStream) {
      video.srcObject.getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    }
    recordingControllerRef.current.reset();
    syncRecordingState();
    fpsMonitorRef.current.reset();
    setFpsTelemetry(fpsMonitorRef.current.getTelemetry());
    smartScanTokenRef.current += 1;
    activityProfilerRef.current.reset();
    yoloSeedTimesRef.current = [];
    lastMeasuredCatchSecRef.current = null;
    setCaptureMessage('');
    setHasLiveCamera(false);
    setFileEnded(false);
    setFilePlaying(false);
    measuredInFileRef.current = 0;
    detectedInFileRef.current = 0;
    setCalibration(null);
    setFileCheckpoints(null);
    setDismissedPitchId(currentPitch?.id ?? null);
    resetTrack();
    setRegion(null); setChoosingRegion(false); setCorner(null);
    replaceUploadedVideoUrl(URL.createObjectURL(file));
  };

  const restartAnalysis = () => {
    const video = videoRef.current;
    if (!video || !isWorkerReady) return;
    setUploadedPitches([]);
    setUploadedPitchIndex(0);
    setDismissedPitchId(currentPitch?.id ?? null);
    resetTrack();
    setFileEnded(false);
    measuredInFileRef.current = 0;
    detectedInFileRef.current = 0;
    setCaptureMessage('');
    if (video.readyState >= 1) video.currentTime = 0;
    smartScanTokenRef.current += 1;
    activityProfilerRef.current.reset();
    yoloSeedTimesRef.current = [];
    lastMeasuredCatchSecRef.current = null;
    poseGate?.reset();
    video.playbackRate = 1.0;
    void video.play().catch(() => setCaptureMessage(
      '無法播放這部影片。請試用 H.264 編碼的 MP4。'
    ));
  };

  const applyCalibration = (event: React.MouseEvent<SVGRectElement>) => {
    if (!calibration) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const point = {
      x: (event.clientX - bounds.left) / bounds.width,
      y: (event.clientY - bounds.top) / bounds.height,
    };
    const { release } = calibration;
    if (!release) {
      setCalibration({ release: point });
      return;
    }
    if (Math.hypot(release.x - point.x, release.y - point.y) < MIN_CHECKPOINT_DISTANCE) {
      setCaptureMessage('兩個測速點太近，請重新點選本壘位置。');
      return;
    }

    const corrected = {
      releaseBox: { ...checkpoints.releaseBox, cx: release.x, cy: release.y },
      strikeZoneBox: { ...checkpoints.strikeZoneBox, cx: point.x, cy: point.y },
    };
    if (uploadedVideoUrl) {
      setFileCheckpoints(corrected);
      restartAnalysis();
    } else {
      setCameraCheckpoints((previous) => ({ ...previous, [cameraAngle]: corrected }));
      try {
        localStorage.setItem(
          `${CHECKPOINTS_KEY}:${cameraAngle}`,
          JSON.stringify([release.x, release.y, point.x, point.y]),
        );
      } catch {
        // Keep the new checkpoints for this session.
      }
    }
    resetTrack();
    setCaptureMessage('');
    setCalibration(null);
  };

  const handleDownloadSnapshot = () => {
    // 始終讀取當前顯示的 displayPitch（非 currentPitch），並採用 object-contain 等比繪製避免橫向影片變形
    if (!displayPitch) return;
    const canvas = document.createElement('canvas');
    canvas.width = stageW;
    canvas.height = stageH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let drawX = 0;
    let drawY = 0;
    let drawW = stageW;
    let drawH = stageH;

    if (videoRef.current && videoRef.current.videoWidth > 0 && videoRef.current.videoHeight > 0) {
      const vwVideo = videoRef.current.videoWidth;
      const vhVideo = videoRef.current.videoHeight;
      ctx.fillStyle = '#020617';
      ctx.fillRect(0, 0, stageW, stageH);
      const scale = Math.min(stageW / vwVideo, stageH / vhVideo);
      drawW = vwVideo * scale;
      drawH = vhVideo * scale;
      drawX = (stageW - drawW) * 0.5;
      drawY = (stageH - drawH) * 0.5;
      ctx.drawImage(videoRef.current, drawX, drawY, drawW, drawH);
    } else {
      const grad = ctx.createLinearGradient(0, 0, 0, stageH);
      grad.addColorStop(0, '#0f172a');
      grad.addColorStop(1, '#1e293b');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, stageW, stageH);
    }

    // 嚴格映射至 object-contain 實際影像區 (drawX, drawY, drawW, drawH)，避免橫向影片匯出軌跡錯位
    if (showRibbon) {
      const snapSamples = sampleQuadraticRibbon(displayPitch.ribbonPath, drawW, drawH, progress);
      if (snapSamples.length >= 2) {
        const snapFirst = snapSamples[0];
        const snapLast = snapSamples[snapSamples.length - 1];
        const rGrad = ctx.createLinearGradient(
          drawX + snapFirst.x,
          drawY + snapFirst.y,
          drawX + snapLast.x,
          drawY + snapLast.y
        );
        rGrad.addColorStop(0, 'rgba(127, 16, 34, 0.92)');
        rGrad.addColorStop(1, 'rgba(239, 35, 60, 0.92)');
        ctx.fillStyle = rGrad;
        for (const s of snapSamples) {
          ctx.beginPath();
          ctx.arc(drawX + s.x, drawY + s.y, s.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    if (showStatsCard) {
      ctx.fillStyle = 'rgba(24, 16, 14, 0.88)';
      ctx.beginPath();
      ctx.roundRect(22, stageH - 320, stageW - 44, 245, 22);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '900 52px sans-serif';
      ctx.fillText(`${displayPitch.speedKmh.toFixed(1)} km/h`, 46, stageH - 230);
      ctx.font = 'bold 20px sans-serif';
      ctx.fillText(
        displayPitch.measurement
          ? `${Math.round(displayPitch.measurement.flightTimeMs)} ms | ${displayPitch.measurement.detectionCount} 幀`
          : displayPitch.pitchType,
        46,
        stageH - 150
      );
    }

    const link = document.createElement('a');
    link.download = `smartscout-pitch-${displayPitch.pitchNumber}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  const { width: vw, height: vh } = frameSize;
  const choosingSource = !cameraRequested && !uploadedVideoUrl;

  return (
    <div className="relative mx-auto flex h-[calc(100dvh-64px)] max-h-[920px] w-full max-w-[460px] flex-col overflow-hidden rounded-none sm:rounded-3xl bg-slate-950 shadow-xl select-none">
      <input ref={fileInputRef} type="file" accept="video/*" onChange={handleVideoFileUpload} hidden />
      {choosingSource && (
        <section className="absolute inset-0 z-35 flex flex-col overflow-y-auto bg-[#101c18] text-[#f3f7f1]">
          <header className="flex items-center justify-between border-b border-white/10 px-6 py-4">
            <span className="text-lg font-extrabold tracking-tight">SmartScout</span>
            <span role="status" className="flex items-center gap-2 text-xs text-[#c5d2c8]">
              <span className={`h-2 w-2 rounded-full ${isWorkerReady ? 'bg-[#c6fc78]' : 'bg-amber-300'}`} />
              {workerError ? '模型載入失敗' : isWorkerReady ? '模型就緒' : '模型載入中'}
            </span>
          </header>
          <div className="relative flex flex-1 flex-col justify-center overflow-hidden px-6 py-6 sm:px-9">
            <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-64 bg-[radial-gradient(ellipse_at_top_right,rgba(128,190,88,.22),transparent_70%)]" />
            <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-8 h-60 w-60 rotate-45 rounded-[28px] border border-[#c6fc78]/25">
              <div className="absolute inset-8 rounded-[18px] border border-[#c6fc78]/25" />
              <div className="absolute inset-[4.5rem] rounded-xl border border-[#c6fc78]/25" />
            </div>
            <div className="relative">
              <h1 className="text-5xl font-extrabold tracking-tight sm:text-6xl">投球測速</h1>
              <p className="mt-3 max-w-[19rem] text-sm leading-6 text-[#c5d2c8]">使用相機即時追蹤，或匯入投球影片分析球路。</p>
              <dl className="my-6 grid grid-cols-2 divide-x divide-white/10 rounded-2xl border border-white/10 bg-[#182821]">
                <div className="px-4 py-3">
                  <dt className="text-xs text-[#b0c4b5]">拍攝視角</dt>
                  <dd className="mt-1 text-sm font-bold">{cameraAngle === 'behind_pitcher' ? '投手後方' : '捕手後方'}</dd>
                </div>
                <div className="px-4 py-3">
                  <dt className="text-xs text-[#b0c4b5]">設定距離</dt>
                  <dd className="mt-1 text-sm font-bold tabular-nums">{distanceMeters} 公尺</dd>
                </div>
              </dl>
              <div role="group" aria-label="投球距離快選" className="mb-5 grid grid-cols-3 gap-1.5">
                {PITCH_DISTANCE_PRESETS.map(({ label, meters, display }) => (
                  <button key={meters} type="button" aria-pressed={distanceMeters === meters}
                    onClick={() => onDistanceChange(meters)}
                    className="min-h-11 rounded-lg border border-white/15 px-1 py-2 text-xs font-bold aria-pressed:border-[#c6fc78] aria-pressed:bg-[#c6fc78] aria-pressed:text-[#132013]">
                    {label} {display}m
                  </button>
                ))}
              </div>
              <div className="grid gap-3">
                <button type="button" onClick={() => { setCameraRequested(true); setCaptureMessage('正在開啟相機…'); }}
                  className="min-h-12 rounded-xl bg-[#c6fc78] px-5 py-3 text-left font-bold text-[#132013] transition hover:bg-[#dbffa4] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#c6fc78]">
                  開啟相機
                </button>
                <button type="button" onClick={() => fileInputRef.current?.click()}
                  className="min-h-12 rounded-xl border border-white/20 bg-white/5 px-5 py-3 text-left font-bold transition hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#c6fc78]">
                  匯入影片
                </button>
              </div>
            </div>
          </div>
          <footer className="border-t border-white/10 px-6 py-4 text-xs leading-5 text-[#b0c4b5]">
            請固定手機，讓投手、球路和捕手都入鏡。
          </footer>
        </section>
      )}
      {/* 真實相機串流或載入影片 */}
      <video
        ref={videoRef}
        src={uploadedVideoUrl ?? undefined}
        playsInline
        muted
        preload="metadata"
        autoPlay={!uploadedVideoUrl}
        onPlaying={() => setFilePlaying(true)}
        onPause={() => setFilePlaying(false)}
        onEnded={(event) => {
          const video = event.currentTarget;
          setFilePlaying(false);
          setFileEnded(true);

          // 1) 若 1.0x 原速播放中 YOLO 掉幀或未知戶外球場漏抓，立即對精準動作視窗（~1.8 秒）執行零掉幀 YOLO + Pose 彈道補救
          if (measuredInFileRef.current === 0 && uploadedVideoUrl && video.duration > 0) {
            const windows = activityProfilerRef.current.pickCandidateWindows(
              video.duration,
              yoloSeedTimesRef.current,
            );
            if (video.duration > 0.4) {
              const myToken = ++smartScanTokenRef.current;
              setCaptureMessage('AI 精準鎖定球路中…');
              void analyzeUploadedPitchWindows({
                videoUrl: uploadedVideoUrl,
                durationSec: video.duration,
                collectAll: video.duration > 12 || cameraAngle === 'behind_catcher',
                windows,
                yoloSeedTimesSec: [...yoloSeedTimesRef.current],
                cameraAngle,
                discipline,
                distanceMeters,
                checkpoints: manualCheckpoints,
                preferredPitchType: selectedPitchType,
                region,
                observedPlaybackFps: activityProfilerRef.current.getObservedFps(),
                onScanFrame,
                onScanPoseFrame,
                isCancelled: () => smartScanTokenRef.current !== myToken,
                onProgress: (msg) => {
                  if (smartScanTokenRef.current === myToken) setCaptureMessage(msg);
                },
              }).then((results) => {
                if (smartScanTokenRef.current !== myToken) return;
                const result = results[0];
                if (results.length > 1) {
                  measuredInFileRef.current += results.length;
                  const timestamp = new Date().toISOString();
                  const mapped = results.map(({ record, releaseSec, catchSec }, index) => ({
                    pitch: { ...record, id: onNewMeasuredPitch(record), pitchNumber: index + 1, timestamp },
                    releaseSec: Math.max(0, Math.min(video.duration || Infinity, releaseSec)),
                    catchSec: Math.max(0, Math.min(video.duration || Infinity, catchSec)),
                  }));
                  setUploadedPitches(mapped);
                  setUploadedPitchIndex(0);
                  setDismissedPitchId(null);
                  setProgress(1);
                  setCaptureMessage('');
                  resetTrack();
                  if (mapped[0]) {
                    lastMeasuredCatchSecRef.current = mapped[0].catchSec;
                    video.pause();
                    seekVideoSilently(video, mapped[0].catchSec);
                    window.setTimeout(() => {
                      if (smartScanTokenRef.current === myToken) {
                        seekVideoSilently(video, mapped[0].catchSec);
                      }
                    }, 160);
                  }
                  return;
                }
                if (result) {
                  measuredInFileRef.current += 1;
                  const catchSec = Math.max(0, Math.min(video.duration || Infinity, result.catchSec));
                  const releaseSec = Math.max(0, Math.min(catchSec, result.releaseSec));
                  lastMeasuredCatchSecRef.current = catchSec;
                  setDismissedPitchId(null);
                  setCaptureMessage('');
                  resetTrack();

                  // 強制離開片尾移鏡廢畫面，將畫面精準跳回球進手套的真實瞬間並存檔縮圖，同步寫入 uploadedPitches 供「重播有球片段」使用
                  video.pause();
                  let committed = false;
                  const commitWithSnapshot = () => {
                    if (committed || smartScanTokenRef.current !== myToken) return;
                    committed = true;
                    const pitchId = onNewMeasuredPitch({
                      ...result.record,
                      snapshotUrl: captureVideoSnapshot(),
                    });
                    setUploadedPitches([
                      {
                        pitch: {
                          ...result.record,
                          id: pitchId,
                          pitchNumber: 1,
                          timestamp: new Date().toISOString(),
                        },
                        releaseSec,
                        catchSec,
                      },
                    ]);
                    setUploadedPitchIndex(0);
                    setProgress(0.06);
                    setIsAnimatingRibbon(true);
                  };
                  if (Number.isFinite(catchSec) && seekVideoSilently(video, catchSec)) {
                    video.addEventListener('seeked', commitWithSnapshot, { once: true });
                    window.setTimeout(() => {
                      if (smartScanTokenRef.current !== myToken) return;
                      if (!committed) commitWithSnapshot();
                      if (Math.abs(video.currentTime - catchSec) > 0.12) {
                        seekVideoSilently(video, catchSec);
                      }
                    }, 220);
                  } else {
                    commitWithSnapshot();
                  }
                  return;
                }
                const area = region ? '所選範圍內' : '全畫面';
                const detected = detectedInFileRef.current;
                setCaptureMessage(
                  detected
                    ? `${area}在 ${detected} 幀找到疑似球的位置，但無法確認完整球路。可按「手動標記出手與接球時間」計算。`
                    : `${area}沒有偵測到球。可按「手動標記出手與接球時間」計算。`,
                );
              });
              return;
            }
          }

          // 2) 若 YOLO 已測到球但影片片尾轉鏡或人物離開，自動定格回進手套那幀顯示 3D 軌跡
          if (
            measuredInFileRef.current > 0 &&
            lastMeasuredCatchSecRef.current !== null &&
            Number.isFinite(lastMeasuredCatchSecRef.current) &&
            Math.abs(video.currentTime - lastMeasuredCatchSecRef.current) > 0.3
          ) {
            video.pause();
            seekVideoSilently(video, Math.min(video.duration || Infinity, lastMeasuredCatchSecRef.current));
          }

          if (measuredInFileRef.current === 0) {
            const area = region ? '所選範圍內' : '全畫面';
            const detected = detectedInFileRef.current;
            setCaptureMessage(detected
              ? `${area}在 ${detected} 幀找到疑似球的位置，但無法確認完整球路。可按「手動標記出手與接球時間」計算。`
              : `${area}沒有偵測到球。可按「手動標記出手與接球時間」計算。`);
          }
        }}
        onLoadedMetadata={(event) => {
          const video = event.currentTarget;
          setFrameSize({ width: video.videoWidth, height: video.videoHeight });
          video.playbackRate = 1.0;
        }}
        onResize={(event) => {
          const video = event.currentTarget;
          if (video.videoWidth && video.videoHeight) {
            setFrameSize({ width: video.videoWidth, height: video.videoHeight });
          }
        }}
        onError={() => {
          setFilePlaying(false);
          setCaptureMessage('無法讀取影片。若檔案在雲端，請先下載到手機；也可試用 H.264 編碼的 MP4。');
        }}
        className="absolute inset-0 h-full w-full object-contain bg-slate-950"
      />

      {(region || choosingRegion) && <svg viewBox={`0 0 ${vw} ${vh}`}
        className={`absolute inset-0 h-full w-full ${choosingRegion ? 'z-30' : 'pointer-events-none z-10'}`}>
        {region && <rect x={region.x * vw} y={region.y * vh} width={region.width * vw} height={region.height * vh}
          fill="none" stroke="#34d399" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        {corner && <circle cx={corner.x * vw} cy={corner.y * vh} r={vw / 100} fill="#34d399" />}
        {choosingRegion && <rect width={vw} height={vh} fill="transparent" onClick={event => {
          const bounds = event.currentTarget.getBoundingClientRect();
          const x = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width));
          const y = Math.min(1, Math.max(0, (event.clientY - bounds.top) / bounds.height));
          if (!corner) { setCorner({ x, y }); return; }
          const width = Math.abs(x - corner.x), height = Math.abs(y - corner.y);
          if (width * vw < 4 || height * vh < 4) { setCaptureMessage('範圍太小，請重新點選對角。'); return; }
          setRegion({ x: Math.min(x, corner.x), y: Math.min(y, corner.y), width, height });
          setCorner(null); setChoosingRegion(false); setCaptureMessage('已套用球路範圍。');
        }} />}
      </svg>}
      {/* 無實體相機時顯示清爽的縱深投球通道對準格線 */}
      {!hasLiveCamera && !uploadedVideoUrl && (
        <div
          className="pointer-events-none absolute inset-0 opacity-45"
          style={{
            backgroundImage:
              'radial-gradient(circle at 50% 45%, rgba(11, 114, 185, 0.28), transparent 70%), linear-gradient(to right, rgba(148, 163, 184, 0.12) 1px, transparent 1px), linear-gradient(to bottom, rgba(148, 163, 184, 0.12) 1px, transparent 1px)',
            backgroundSize: '100% 100%, 44px 44px, 44px 44px',
          }}
        />
      )}

      {/* 頂部導覽與操作列（430×900 窄屏可換行緊湊膠囊佈局，確保實測 FPS 徽章與右側按鈕零溢出重疊） */}
      <div
        hidden={choosingSource}
        className="relative z-20 flex flex-wrap items-center justify-between gap-2 px-3 pt-3 pb-2 text-white bg-gradient-to-b from-black/75 via-black/45 to-transparent"
      >
        <div className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={onBackToSession}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-black/35 hover:bg-black/55 transition"
            aria-label="返回場次列表"
          >
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="15 18 9 12 15 6" />
            </svg>
          </button>

          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className={`h-2.5 w-2.5 shrink-0 rounded-full ${
                isWorkerReady ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            <h2 className="truncate text-sm sm:text-base font-bold tracking-wide drop-shadow">
              {workerError ? '模型無法啟動' : isWorkerReady ? '投球追蹤' : '載入模型'}
            </h2>
          </div>

          {hasLiveCamera && !uploadedVideoUrl && (
            <span
              data-testid="live-fps-badge"
              title={
                fpsTelemetry.isBelowTarget
                  ? `硬體實測 ${Math.round(fpsTelemetry.measuredFps)} FPS（低於目標 ${fpsTelemetry.targetFps} FPS，持續以最佳可用幀率追蹤）`
                  : '即時相機實測幀率'
              }
              className={`shrink-0 whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] font-bold tabular-nums ${
                fpsTelemetry.measuredFps <= 0
                  ? 'border-white/20 bg-black/45 text-neutral-200'
                  : fpsTelemetry.isBelowTarget
                    ? 'border-amber-400/50 bg-amber-500/20 text-amber-200'
                    : 'border-emerald-400/45 bg-emerald-500/20 text-emerald-200'
              }`}
            >
              {fpsTelemetry.measuredFps <= 0
                ? '測速採集中'
                : fpsTelemetry.isBelowTarget
                  ? `實測 ${Math.round(fpsTelemetry.measuredFps)} FPS`
                  : `${Math.round(fpsTelemetry.measuredFps)} FPS`}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-1.5 ml-auto">
          {hasLiveCamera && !uploadedVideoUrl && (
            recordingState === 'RECORDING_TRACKING' ? (
              <button
                type="button"
                onClick={() => void handleStopRecording()}
                className="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full bg-red-600 hover:bg-red-500 px-3 py-1.5 text-xs font-extrabold text-white shadow-md transition"
              >
                <span className="h-2 w-2 rounded-full bg-white animate-ping" />
                <span className="tabular-nums">
                  停止錄影 · {recordingElapsedSec.toFixed(1)}s
                </span>
              </button>
            ) : recordingState === 'FINALIZING_CLIP' ? (
              <button
                type="button"
                disabled
                className="shrink-0 whitespace-nowrap rounded-full bg-amber-600/90 px-3 py-1.5 text-xs font-bold text-white opacity-85"
              >
                封存中...
              </button>
            ) : (
              <button
                type="button"
                onClick={handlePressRecord}
                className={`flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1.5 text-xs font-extrabold shadow-md transition ${
                  pendingRecordOnReady
                    ? 'bg-amber-500 text-slate-950 animate-pulse'
                    : 'bg-rose-600 hover:bg-rose-500 text-white'
                }`}
              >
                <span className="h-2 w-2 rounded-full bg-white" />
                <span>{pendingRecordOnReady ? '等待就緒...' : '錄影'}</span>
              </button>
            )
          )}
          {displayPitch && (
            <button
              type="button"
              onClick={() => setDismissedPitchId(displayPitch.id)}
              className="shrink-0 whitespace-nowrap rounded-full bg-black/50 border border-white/25 px-2.5 py-1 text-[11px] font-bold text-white hover:bg-black/70 transition"
            >
              ✕ 清除軌跡
            </button>
          )}
          {uploadedVideoUrl && (
            <button
              type="button"
              onClick={() => {
                setDismissedPitchId(currentPitch?.id ?? null);
                resetTrack();
                setCalibration(null);
                setCaptureMessage('');
                setRegion(null); setChoosingRegion(false); setCorner(null);
                recordingControllerRef.current.reset();
                syncRecordingState();
                setCameraRequested(true);
                replaceUploadedVideoUrl(null);
              }}
              className="shrink-0 whitespace-nowrap rounded-full bg-white/15 hover:bg-white/25 px-2.5 py-1.5 text-xs font-bold text-white transition"
            >
              開啟鏡頭
            </button>
          )}

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="shrink-0 whitespace-nowrap rounded-full border border-white/20 bg-black/50 px-2.5 py-1.5 text-[11px] font-bold text-white transition hover:bg-black/70"
          >
            匯入影片
          </button>

          {displayPitch && (
            <button
              type="button"
              onClick={() => {
                onDeletePitch(displayPitch.id);
                setUploadedPitches((pitches) => pitches.filter(({ pitch }) => pitch.id !== displayPitch.id));
                setUploadedPitchIndex(0);
                setDismissedPitchId(displayPitch.id);
              }}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-black/40 hover:bg-rose-600/80 transition"
              aria-label="刪除"
            >
              🗑
            </button>
          )}
        </div>
      </div>

      <div hidden={choosingSource} className="relative z-40 mx-auto max-w-[92%] rounded-xl border border-white/15 bg-[#101c18]/90 px-3 py-2 text-center text-xs leading-5 text-white">
        <p role="status">
          {workerError || captureMessage || (discipline === 'hitting'
            ? '目前支援投球測速。請在設定中切換為投球。'
            : calibration
              ? calibration.release ? '點選球通過本壘前緣或抵達球網的位置' : '點選投手放球的位置'
              : manualCheckpoints
                ? '依出手點與本壘或球網間的球路，估算平均球速。'
                : '自動辨識出手和接球。請固定鏡頭，讓投手、球路與捕手都入鏡。')}
        </p>
        {cameraRequested && !uploadedVideoUrl && !hasLiveCamera && captureMessage.startsWith('無法') && (
          <button type="button" className="mt-2 rounded-lg bg-white/15 px-3 py-2" onClick={() => setCameraRequested(false)}>返回重試</button>
        )}
        {(uploadedVideoUrl || hasLiveCamera) && !calibrating && discipline === 'pitching' && <>
          <button type="button" className="mt-2 rounded-lg border border-white/20 px-3 py-2 font-semibold text-white hover:bg-white/10"
            onClick={() => {
              if (uploadedVideoUrl) videoRef.current?.pause();
              resetTrack(); setCorner(null); setChoosingRegion(!choosingRegion); setCaptureMessage('');
            }}>{choosingRegion ? '取消框選' : region ? '重選球路範圍' : '選取球路範圍'}</button>
          {region && !choosingRegion && <button type="button" className="px-2 text-sky-200 underline"
            onClick={() => { setRegion(null); resetTrack(); }}>使用全畫面</button>}
          {choosingRegion && <p>{corner ? '再點對角，完成選取' : '點選球路範圍的一角，讓出手到接球都在框內'}</p>}
        </>}
        {!choosingRegion && uploadedVideoUrl && !filePlaying && !calibrating && !workerError && (
          <button
            type="button"
            onClick={restartAnalysis}
            disabled={!isWorkerReady}
            className="mt-2 rounded-lg bg-[#c6fc78] px-3 py-2 font-bold text-[#132013] disabled:opacity-60"
          >
            {!isWorkerReady ? '等待模型載入' : fileEnded ? '重新分析' : '播放並分析'}
          </button>
        )}
        {!choosingRegion && !workerError && discipline === 'pitching' && (hasLiveCamera || uploadedVideoUrl) && (
          <button
            type="button"
            onClick={() => {
              resetTrack();
              setCaptureMessage('');
              if (!calibrating && uploadedVideoUrl && videoRef.current) {
                videoRef.current.pause();
                setCalibrationTime(videoRef.current.currentTime);
              }
              setCalibration(calibrating ? null : {});
            }}
            className="mt-1 rounded px-2 py-1 font-semibold text-sky-200 underline"
          >
            {calibrating ? '取消調整' : '調整測速框'}
          </button>
        )}
        {calibrating && uploadedVideoUrl && Number.isFinite(videoRef.current?.duration) && (
          <label className="block">
            拖曳到出手或球通過標記點的畫面（{calibrationTime.toFixed(2)} 秒）
            <input className="block w-full" type="range" min={0} max={videoRef.current?.duration}
              step={0.001} value={calibrationTime} onChange={event => {
                const time = Number(event.currentTarget.value);
                if (videoRef.current) videoRef.current.currentTime = time;
                setCalibrationTime(time);
              }} />
          </label>
        )}
        {manualCheckpoints && !calibrating && (
          <label className="mt-2 flex items-center justify-center gap-2">
            球飛行距離（公尺）
            <input className="w-20 rounded border border-white/25 bg-black/40 px-2 py-1 text-white"
              type="number" min={0.01} step={0.01} value={calibratedDistanceInput}
              placeholder={calibratedFlightDistance.toFixed(2)}
              onChange={(event) => setCalibratedDistanceInput(event.target.value)} />
          </label>
        )}
        {manualCheckpoints && !calibrating && (
          <button
            type="button"
            className="mt-1 rounded px-2 py-1 font-semibold text-sky-200 underline"
            onClick={() => {
              if (uploadedVideoUrl) {
                setFileCheckpoints(null);
              } else {
                setCameraCheckpoints((saved) => ({
                  ...saved, [cameraAngle]: DEFAULT_TUNNEL_CONFIGS[cameraAngle],
                }));
                try {
                  localStorage.removeItem(`${CHECKPOINTS_KEY}:${cameraAngle}`);
                } catch {
                  // Still switch back to automatic mode for the current session.
                }
              }
              setCaptureMessage('');
              resetTrack();
            }}
          >
            改回自動辨識
          </button>
        )}
        {uploadedVideoUrl && activeUploadedWindow && !calibrating && !choosingRegion && (
          <div className="mt-2 flex flex-wrap items-center justify-center gap-1.5">
            <span className="rounded-full bg-emerald-500/20 border border-emerald-400/40 px-2.5 py-0.5 text-[11px] font-bold text-emerald-200 tabular-nums">
              有球 {activeUploadedWindow.releaseSec.toFixed(2)}s–{activeUploadedWindow.catchSec.toFixed(2)}s
            </span>
            <button
              type="button"
              onClick={replayActiveBallSegment}
              className="rounded-full bg-white/15 hover:bg-white/25 px-2.5 py-1 text-[11px] font-bold text-white transition"
            >
              ▶ 重播有球段落
            </button>
            <button
              type="button"
              onClick={jumpToBallMoment}
              className="rounded-full bg-white/10 hover:bg-white/20 px-2.5 py-1 text-[11px] font-semibold text-sky-200 transition"
            >
              定格進手套
            </button>
          </div>
        )}
        {uploadedVideoUrl && uploadedPitches.length > 1 && (
          <label className="mt-2 flex items-center justify-center gap-2">
            投球列表
            <select className="rounded-lg bg-slate-900 px-2 py-1 text-white" value={uploadedPitchIndex}
              onChange={(event) => selectUploadedPitch(Number(event.currentTarget.value))}>
              {uploadedPitches.map(({ pitch, releaseSec, catchSec }, index) => (
                <option key={pitch.id} value={index}>
                  第 {index + 1} 球 · {releaseSec.toFixed(1)}–{catchSec.toFixed(1)} 秒 · {pitch.speedKmh} km/h
                </option>
              ))}
            </select>
          </label>
        )}
        {uploadedVideoUrl && !calibrating && !choosingRegion && (
          <button type="button" className="mt-1 rounded px-2 py-1 font-semibold text-sky-200 underline"
            onClick={() => { videoRef.current?.pause(); resetTrack(); setReviewingFlight(true); }}>
            手動標記出手與接球時間
          </button>
        )}
      </div>
      {reviewingFlight && uploadedVideoUrl && (
        <VideoFlightReview url={uploadedVideoUrl} onClose={() => setReviewingFlight(false)} />
      )}

      {/* 3D 漸變紅色彗星彩帶軌跡 (#7f1022 -> #ef233c) + 末端立體小白球(含縫線與陰影) */}
      <svg
        viewBox={`0 0 ${vw} ${vh}`}
        className={`absolute inset-0 h-full w-full ${calibrating ? 'z-30' : 'z-10 pointer-events-none'}`}
      >
        <defs>
          <linearGradient id="liveRibbonGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#7f1022" stopOpacity="0.92" />
            <stop offset="55%" stopColor="#d9182e" stopOpacity="0.90" />
            <stop offset="100%" stopColor="#ef233c" stopOpacity="0.96" />
          </linearGradient>
          <filter id="liveRibbonShadow" x="-15%" y="-15%" width="130%" height="130%">
            <feDropShadow dx="0" dy="4" stdDeviation="5" floodColor="#4c0519" floodOpacity="0.55" />
          </filter>
        </defs>

        <g transform={`scale(${vw / stageW} ${vh / stageH})`}>
        {calibrating && (
          <rect width={stageW} height={stageH} fill="transparent" onClick={applyCalibration} />
        )}
        {discipline === 'pitching' && (manualCheckpoints || calibrating) && [checkpoints.releaseBox, checkpoints.strikeZoneBox].map((box, i) => (
          <rect
            key={i}
            x={(box.cx - box.width / 2) * stageW}
            y={(box.cy - box.height / 2) * stageH}
            width={box.width * stageW}
            height={box.height * stageH}
            fill="none"
            stroke="white"
            strokeDasharray="6 6"
            strokeWidth="2"
            opacity="0.75"
            pointerEvents="none"
          />
        ))}
        {calibration?.release && (
          <circle
            cx={calibration.release.x * stageW}
            cy={calibration.release.y * stageH}
            r={8}
            fill="#38bdf8"
            pointerEvents="none"
          />
        )}
        {!calibrating && displayPitch?.measurement?.automaticEndpoints && [
          { x: displayPitch.ribbonPath.startX, y: displayPitch.ribbonPath.startY, label: '推估出手' },
          { x: displayPitch.ribbonPath.endX, y: displayPitch.ribbonPath.endY, label: '推估接球' },
        ].map(({ x, y, label }) => (
          <g key={label} transform={`translate(${x * stageW}, ${y * stageH})`}>
            <circle r={6} fill="#38bdf8" stroke="white" strokeWidth={2} />
            <text x={10} y={-5} fontSize={14} fill="white" stroke="#0f172a" strokeWidth={3}
              paintOrder="stroke">{label}</text>
          </g>
        ))}
        {!calibrating && showRibbon && displayPitch && ribbonSamples.length >= 2 && (
          <g filter="url(#liveRibbonShadow)">
            <polygon points={polygonPoints} fill="url(#liveRibbonGrad)" />
            {ribbonSamples.map((s, idx) => (
              <circle
                key={idx}
                cx={s.x}
                cy={s.y}
                r={s.r}
                fill={idx < ribbonSamples.length * 0.35 ? '#9f1229' : '#ef233c'}
                fillOpacity={idx === 0 ? 0.65 : 0.85}
              />
            ))}
            {firstSample && lastSample && (
              <circle
                cx={firstSample.r >= lastSample.r ? firstSample.x : lastSample.x}
                cy={firstSample.r >= lastSample.r ? firstSample.y : lastSample.y}
                r={Math.max(firstSample.r, lastSample.r)}
                fill="#be123c"
                fillOpacity="0.62"
                stroke="rgba(255, 160, 170, 0.5)"
                strokeWidth="1.5"
              />
            )}
            {/* 末端立體小白球 (含棒球紅色縫線與陰影) */}
            {lastSample && (
              <g>
                <circle
                  cx={lastSample.x}
                  cy={lastSample.y}
                  r={Math.max(7, lastSample.r * 0.95)}
                  fill="#ffffff"
                  stroke="#e2e8f0"
                  strokeWidth="1.5"
                />
                <path
                  d={`M ${lastSample.x - lastSample.r * 0.45} ${lastSample.y - lastSample.r * 0.55} Q ${lastSample.x} ${lastSample.y} ${lastSample.x - lastSample.r * 0.45} ${lastSample.y + lastSample.r * 0.55}`}
                  fill="none"
                  stroke="#dc2626"
                  strokeWidth="1.6"
                  strokeDasharray="2.5 2"
                />
                <path
                  d={`M ${lastSample.x + lastSample.r * 0.45} ${lastSample.y - lastSample.r * 0.55} Q ${lastSample.x} ${lastSample.y} ${lastSample.x + lastSample.r * 0.45} ${lastSample.y + lastSample.r * 0.55}`}
                  fill="none"
                  stroke="#dc2626"
                  strokeWidth="1.6"
                  strokeDasharray="2.5 2"
                />
              </g>
            )}
          </g>
        )}

        {!displayPitch && showRibbon && liveTrackDots.length >= 2 && (
          <g filter="url(#liveRibbonShadow)">
            <polyline
              fill="none"
              stroke="url(#liveRibbonGrad)"
              strokeWidth="12"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={liveTrackDots
                .map((d) => `${((d.x / vw) * stageW).toFixed(1)},${((d.y / vh) * stageH).toFixed(1)}`)
                .join(' ')}
            />
            <polyline
              fill="none"
              stroke="#ffffff"
              strokeOpacity="0.65"
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={liveTrackDots
                .map((d) => `${((d.x / vw) * stageW).toFixed(1)},${((d.y / vh) * stageH).toFixed(1)}`)
                .join(' ')}
            />
          </g>
        )}
        {!displayPitch && showRibbon && liveTrackDots.map((d, i) => (
          <circle
            key={i}
            cx={(d.x / vw) * stageW}
            cy={(d.y / vh) * stageH}
            r={i === liveTrackDots.length - 1 ? 10 : 6}
            fill={i === liveTrackDots.length - 1 ? '#ffffff' : '#ef233c'}
            stroke={i === liveTrackDots.length - 1 ? '#ef233c' : '#ffffff'}
            strokeWidth={i === liveTrackDots.length - 1 ? 3 : 2}
          />
        ))}
        </g>
      </svg>

      {/* 右側 4 顆懸浮圓形控制鈕 */}
      <div className="absolute right-4 top-[36%] z-20 flex flex-col items-center gap-5">
        <button
          type="button"
          onClick={() => setShowRibbon((v) => !v)}
          title="紅圈軌跡顯示開關"
          className="flex h-11 w-11 items-center justify-center rounded-full transition active:scale-90"
        >
          <span
            className={`flex h-9 w-9 items-center justify-center rounded-full border-[2.5px] border-white shadow-lg ${
              showRibbon ? 'bg-[#ef233c]' : 'bg-black/40'
            }`}
          />
        </button>

        <button
          type="button"
          onClick={() => {
            const nextSpeed: 1 | 0.5 | 0.25 =
              playbackSpeed === 1 ? 0.5 : playbackSpeed === 0.5 ? 0.25 : 1;
            setPlaybackSpeed(nextSpeed);
            if (currentPitch) {
              setProgress(0.06);
              setIsAnimatingRibbon(true);
            }
          }}
          title="慢動作播放倍率切換"
          className="relative flex h-11 w-11 items-center justify-center rounded-full text-white drop-shadow-[0_2px_6px_rgba(0,0,0,0.8)] hover:scale-105 active:scale-95 transition"
        >
          <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 15l3.5-3.5" />
            <path d="M20.3 18A9 9 0 1 0 3.7 18Z" />
          </svg>
          {playbackSpeed !== 1 && (
            <span className="absolute -bottom-2 rounded bg-black/80 px-1 text-[10px] font-bold text-amber-300">
              {playbackSpeed}x
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={handleDownloadSnapshot}
          title="下載 PNG 分享圖卡"
          className="flex h-11 w-11 items-center justify-center rounded-full text-white drop-shadow-[0_2px_6px_rgba(0,0,0,0.8)] hover:scale-105 active:scale-95 transition"
        >
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="7 10 12 15 17 10" />
            <line x1="12" y1="15" x2="12" y2="3" />
          </svg>
        </button>

        <button
          type="button"
          hidden={Boolean(manualCheckpoints && !uploadedVideoUrl)}
          onClick={() => setShowStatsCard((v) => !v)}
          title="底部數據卡展開/收合"
          className={`flex h-11 w-11 items-center justify-center rounded-full drop-shadow-[0_2px_6px_rgba(0,0,0,0.8)] hover:scale-105 active:scale-95 transition ${
            showStatsCard ? 'text-white' : 'text-white/45'
          }`}
        >
          <svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor">
            <rect x="4" y="10" width="4" height="10" rx="1" />
            <rect x="10" y="5" width="4" height="15" rx="1" />
            <rect x="16" y="13" width="4" height="7" rx="1" />
          </svg>
        </button>
      </div>

      {/* 底部深色半透明 2x4 八大數據面板 + 時間軸滑桿 */}
      <div className="relative z-20 mt-auto px-3.5 pb-3.5 space-y-2.5">
        {showStatsCard && (!manualCheckpoints || uploadedVideoUrl) && (
          <div className="rounded-2xl bg-[#18110e]/88 backdrop-blur-md px-4 py-3 text-white shadow-2xl border border-white/10">
            {/* 頂部：初速 km/h + 球種下拉選單 */}
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-medium text-neutral-300">
                  預估初速 · 距離 {distanceMeters}m
                  {displayPitch?.measurement?.endpointGap && (
                    <div className="text-amber-300">端點缺幀，球速可能偏高</div>
                  )}
                </div>
                <div className="flex items-baseline gap-1.5">
                  <span className="text-[42px] font-bold leading-tight tracking-tight tabular-nums">
                    {displayPitch ? displayPitch.speedKmh.toFixed(1) : '--.-'}
                  </span>
                  <span className="text-base font-medium text-neutral-300">km/h</span>
                </div>
              </div>

              <div>
                <select
                  value={displayPitch ? displayPitch.pitchType : selectedPitchType}
                  onChange={(e) => {
                    setSelectedPitchType(e.target.value);
                    if (displayPitch) {
                      const pitchType = e.target.value;
                      onChangePitchType(displayPitch.id, pitchType);
                      setUploadedPitches((pitches) => pitches.map((entry) => entry.pitch.id === displayPitch.id
                        ? { ...entry, pitch: { ...entry.pitch, pitchType, pitchColor: getPitchTypeColor(pitchType) } }
                        : entry));
                    }
                  }}
                  style={{
                    backgroundColor: getPitchTypeColor(
                      displayPitch ? displayPitch.pitchType : selectedPitchType
                    ),
                  }}
                  className="rounded-lg px-3.5 py-1.5 text-xs font-bold text-white shadow-md focus:outline-none cursor-pointer"
                >
                  {SMARTSCOUT_PITCH_TYPES.map((pt) => (
                    <option key={pt.name} value={pt.name} className="bg-neutral-900 text-white">
                      {pt.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {displayPitch && (
              <div className="mt-2.5 grid grid-cols-4 gap-x-2 gap-y-2 border-t border-white/10 pt-2.5 text-left">
                <div>
                  <div className="text-[10px] text-neutral-400">垂直變化量</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.verticalBreakCm !== undefined ? `${displayPitch.verticalBreakCm.toFixed(1)}` : '--'}
                    <span className="ml-0.5 text-[10px] font-normal text-neutral-300">cm</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">水平變化量</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.horizontalBreakCm !== undefined ? `${displayPitch.horizontalBreakCm.toFixed(1)}` : '--'}
                    <span className="ml-0.5 text-[10px] font-normal text-neutral-300">cm</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">轉速</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.totalSpinRpm ?? '--'}
                    <span className="ml-0.5 text-[10px] font-normal text-neutral-300">rpm</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">有效轉速</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.activeSpinRpm ?? '--'}
                    <span className="ml-0.5 text-[10px] font-normal text-neutral-300">rpm</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">效率</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.efficiencyPct ?? '--'}
                    <span className="ml-0.5 text-[10px] font-normal text-neutral-300">%</span>
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">旋轉方向</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.spinDirection ?? '--:--'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">陀螺角度</div>
                  <div className="text-sm font-bold tabular-nums">
                    {displayPitch.gyroDegree !== undefined ? `${displayPitch.gyroDegree}°` : '--'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-neutral-400">飛行 / 幀數</div>
                  <div className="text-xs font-semibold text-neutral-200 tabular-nums">
                    {displayPitch.measurement ? `${Math.round(displayPitch.measurement.flightTimeMs)}ms · ${displayPitch.measurement.detectionCount}幀` : '--'}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 最下方：播放/暫停鈕與白色逐幀時間軸滑桿（上傳影片時與有球段落畫面逐幀聯動） */}
        <div className="flex items-center gap-2.5 px-1">
          <button
            type="button"
            disabled={!displayPitch}
            onClick={() => {
              if (isAnimatingRibbon) {
                setIsAnimatingRibbon(false);
                return;
              }
              if (activeUploadedWindow && videoRef.current) {
                videoRef.current.pause();
                const startP = progress >= 0.99 ? 0.05 : progress;
                setProgress(startP);
                seekVideoSilently(
                  videoRef.current,
                  activeUploadedWindow.releaseSec +
                    (activeUploadedWindow.catchSec - activeUploadedWindow.releaseSec) * startP
                );
              } else if (progress >= 0.99) {
                setProgress(0.05);
              }
              setIsAnimatingRibbon(true);
            }}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-white text-neutral-950 font-bold text-xs shadow disabled:opacity-40"
          >
            {isAnimatingRibbon ? '❚❚' : '▶'}
          </button>
          <input
            type="range"
            min={0.05}
            max={1}
            step={0.01}
            value={progress}
            disabled={!displayPitch}
            onChange={(e) => {
              const nextP = Number(e.target.value);
              setIsAnimatingRibbon(false);
              setProgress(nextP);
              if (activeUploadedWindow && videoRef.current) {
                videoRef.current.pause();
                seekVideoSilently(
                  videoRef.current,
                  activeUploadedWindow.releaseSec +
                    (activeUploadedWindow.catchSec - activeUploadedWindow.releaseSec) * nextP
                );
              }
            }}
            className="h-2 w-full cursor-pointer appearance-none rounded-full bg-white/40 accent-white disabled:opacity-40"
          />
        </div>
      </div>
    </div>
  );
};
