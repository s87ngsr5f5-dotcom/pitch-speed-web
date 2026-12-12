import { extractFlyingBallTrackFromFrames } from '../core/motionBallTracker';
import type { BallDetection } from '../types';

export interface MotionTrackRequest {
  id: number;
  args: [
    frames: Parameters<typeof extractFlyingBallTrackFromFrames>[0],
    width: number, height: number, originalWidth: number, originalHeight: number,
    region?: Parameters<typeof extractFlyingBallTrackFromFrames>[5],
    releaseEvents?: Parameters<typeof extractFlyingBallTrackFromFrames>[6],
    angle?: Parameters<typeof extractFlyingBallTrackFromFrames>[7],
    liveSamples?: BallDetection[], intervalMs?: number,
  ];
  includeAlternatives: boolean;
}

export interface MotionTrackResponse {
  id: number;
  detections: BallDetection[];
  alternatives: BallDetection[][];
}

const scope = self as unknown as {
  onmessage: (event: MessageEvent<MotionTrackRequest>) => void;
  postMessage: (result: MotionTrackResponse) => void;
};

scope.onmessage = ({ data }) => {
  let detections: BallDetection[] = [];
  let alternatives: BallDetection[][] = [];
  try {
    const [frames, width, height, originalWidth, originalHeight, region, releases, angle, samples, interval] = data.args;
    const scan = (releaseEvents: typeof releases) => extractFlyingBallTrackFromFrames(
      frames, width, height, originalWidth, originalHeight, region, releaseEvents, angle, samples, interval,
      data.includeAlternatives ? (tracks) => { alternatives.push(...tracks); } : undefined,
    );
    detections = scan(releases);
    // A sparse live pose estimate may put the real release outside the guided window.
    // Preserve body exclusion and require a glove match before this fallback can publish.
    if (data.includeAlternatives && !samples?.length && releases?.length &&
        ![detections, ...alternatives].some((track) => track.length >= 8)) {
      const unguided = scan(undefined);
      if (unguided.length > detections.length) {
        if (detections.length > 0) alternatives.unshift(detections);
        detections = unguided;
      } else if (unguided.length > 0) {
        alternatives.push(unguided);
      }
    }
  } catch {
    // Keep processing further requests if a camera frame is unreadable.
  }
  scope.postMessage({ id: data.id, detections, alternatives: alternatives.filter((track) => track.length >= 6).slice(0, 6) });
};
