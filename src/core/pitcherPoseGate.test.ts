import { isDistantPitcherPose, isForegroundPitcherEndpoint, isNearCatcherGlove, isNearPitcherRelease, isOutsideForegroundPlayer, matchesDistantPitcherRelease, parsePitcherPose } from './pitcherPoseGate';
import { describe, expect, it } from 'vitest';
import { PitcherPoseGate, PoseKeypoints } from './pitcherPoseGate';

/** 產生一個 RHP 骨架：肩 y=400、髖 y=600（軀幹 200px），可調整右手腕位置與抬腿 */
function pose(rWrist: [number, number], kneeY = 800): PoseKeypoints {
  const kp: [number, number, number][] = Array.from({ length: 17 }, () => [0, 0, 0]);
  kp[5] = [460, 400, 0.9]; // L shoulder
  kp[6] = [540, 400, 0.9]; // R shoulder
  kp[9] = [450, 560, 0.9]; // L wrist（手套手，不動）
  kp[10] = [rWrist[0], rWrist[1], 0.9];
  kp[11] = [470, 600, 0.9];
  kp[12] = [530, 600, 0.9];
  kp[13] = [470, kneeY, 0.9];
  kp[14] = [530, 800, 0.9];
  return kp;
}

const DT = 33;

function feedIdle(gate: PitcherPoseGate, startMs: number, frames: number) {
  let t = startMs;
  for (let i = 0; i < frames; i++, t += DT) gate.ingest(pose([540, 560]), t);
  return t;
}

/** 完整投球：抬腿 + 拉臂（~0.8s）→ 高位快速甩臂 → 隨球 */
function feedPitch(gate: PitcherPoseGate, startMs: number) {
  let t = startMs;
  // 抬腿期：膝蓋抬到髖附近，手臂慢慢往後上方拉
  for (let i = 0; i < 24; i++, t += DT) {
    gate.ingest(pose([540 + i * 4, 560 - i * 8], 620), t);
  }
  // 出手：手腕在肩膀上方快速往前甩
  const whip: [number, number][] = [[600, 330], [520, 300], [400, 320], [300, 420]];
  let releaseApprox = t;
  for (const p of whip) {
    gate.ingest(pose(p), t);
    releaseApprox = t;
    t += DT;
  }
  // 隨球
  for (let i = 0; i < 20; i++, t += DT) gate.ingest(pose([300, 560]), t);
  return { t, releaseApprox };
}

describe('PitcherPoseGate', () => {
  it('suggests a buffered scan from sparse motion without declaring a release', () => {
    const gate = new PitcherPoseGate();
    gate.ingest(pose([560, 500]), 100);
    gate.ingest(pose([600, 350], 620), 600);
    gate.ingest(pose([380, 320]), 1100);
    gate.ingest(pose([375, 550]), 1600);
    gate.ingest(pose([375, 550]), 2100);
    expect(gate.releases).toHaveLength(0);
    expect(gate.findBufferedReleaseHint(900, 1200)).toBe(1100);
    expect(gate.findBufferedReleaseHint(1100, 2200)).toBeUndefined();
  });

  it('blocks pre-release windup frames once a release is detected, and does not wipe out tracks if no release fired', () => {
    const gate = new PitcherPoseGate();
    const t0 = feedIdle(gate, 0, 30);
    expect(gate.releases).toHaveLength(0);
    // 未偵測到出手事件時不誤殺（交由物理軌跡過濾）
    expect(gate.isMeasurementAllowed(t0 - DT)).toBe(true);

    const { releaseApprox } = feedPitch(gate, t0);
    expect(gate.releases).toHaveLength(1);
    const rel = gate.releases[0];
    expect(rel.throwingHand).toBe('R');
    expect(Math.abs(rel.releaseMs - releaseApprox)).toBeLessThanOrEqual(4 * DT);
    // 偵測到出手後：出手前（抬腿期）不測速，出手後窗口內測速
    expect(gate.isMeasurementAllowed(t0 + 5 * DT)).toBe(false);
    expect(gate.isMeasurementAllowed(rel.releaseMs + 300)).toBe(true);
    expect(gate.isMeasurementAllowed(rel.releaseMs + 2000)).toBe(false);
  });

  it('rejects a whip-like spike with no preceding windup (false release)', () => {
    const gate = new PitcherPoseGate();
    // 一開始就快速揮手（例如畫面一開始的雜訊），前面沒有任何準備動作
    const spike: [number, number][] = [[540, 560], [600, 330], [420, 300], [300, 420], [300, 560]];
    let t = 0;
    for (const p of spike) {
      gate.ingest(pose(p), t);
      t += DT;
    }
    feedIdle(gate, t, 10);
    expect(gate.releases).toHaveLength(0);
  });

  it('filters ball samples to the release window and passes through when pitcher is not visible', () => {
    const gate = new PitcherPoseGate();
    const t0 = feedIdle(gate, 0, 30);
    feedPitch(gate, t0);
    const rel = gate.releases[0].releaseMs;
    const balls = [rel - 500, rel - 200, rel, rel + 100, rel + 400, rel + 700].map((timestampMs) => ({ timestampMs }));
    const kept = gate.filter(balls).map((b) => b.timestampMs);
    expect(kept).toEqual([rel, rel + 100, rel + 400, rel + 700]);

    const blind = new PitcherPoseGate();
    for (let t = 0; t < 1000; t += DT) blind.ingest(null, t);
    expect(blind.filter(balls)).toHaveLength(balls.length);
  });

  it('blocks false detections on pitcher white pants (hips to ankles) while allowing high release points', () => {
    const gate = new PitcherPoseGate();
    gate.ingest(pose([540, 320]), 1000);
    // 落在投手白球褲區（x=500, y=700，髖600～膝800之間）：尚未成軌應直接封殺
    expect(gate.isInsidePitcherPants(500, 700, 1050, 18, 0)).toBe(true);
    // 出手點在肩膀上方（x=540, y=320）：放行
    expect(gate.isInsidePitcherPants(540, 320, 1050, 18, 0)).toBe(false);
    // 已進入飛行軌跡且為遠端小球（boxSize=12 < torso*0.14=28）：不誤殺進壘尾段
    expect(gate.isInsidePitcherPants(500, 700, 1050, 12, 5)).toBe(false);
  });

  it('holds off starting measurement while ball is still in throwing hand, and opens once ball leaves hand', () => {
    const gate = new PitcherPoseGate();
    gate.ingest(pose([540, 560]), 1000);
    gate.ingest(pose([542, 558]), 1033);
    // 球還緊貼在靜止／慢速的投球手腕上 -> 擋下不開計
    expect(gate.isBallStillInHand(545, 555, 1050)).toBe(true);
    // 球已脫手飛離手腕 -> 放行開計
    expect(gate.isBallStillInHand(460, 480, 1050)).toBe(false);
  });
});


it('rejects a catch at a foreground ankle without filling the entire pose box', () => {
  const pose: [number, number, number][] = Array.from({ length: 17 }, () => [0, 0, 0]);
  pose[0] = [260, 165, 0.95];
  pose[5] = [245, 210, 0.95];
  pose[6] = [275, 210, 0.95];
  pose[11] = [250, 310, 0.95];
  pose[12] = [270, 310, 0.95];
  pose[13] = [215, 350, 0.95];
  pose[15] = [172, 390, 0.95];
  expect(isForegroundPitcherEndpoint(pose, 174, 390, 720)).toBe(true);
  expect(isForegroundPitcherEndpoint(pose, 260, 166, 720)).toBe(true);
  expect(isForegroundPitcherEndpoint(pose, 175, 220, 720)).toBe(false);
});

it('requires a catch behind home plate to reach a visible foreground wrist', () => {
  const catcher = pose([540, 430]);
  expect(isNearCatcherGlove(catcher, 545, 420, 1080)).toBe(true);
  expect(isNearCatcherGlove(catcher, 740, 395, 1080)).toBe(false);
  expect(isNearCatcherGlove(null, 545, 420, 1080)).toBe(false);
});

it('verifies a release beyond the throwing wrist without accepting a later point in the flight', () => {
  const player: [number, number, number][] = Array.from({ length: 17 }, () => [0, 0, 0]);
  player[8] = [260, 528, 0.99];
  player[10] = [294, 486, 0.97];
  expect(isNearPitcherRelease(player, 312, 443, 1172)).toBe(true);
  expect(isNearPitcherRelease(player, 365, 461, 1172)).toBe(false);
  expect(isNearPitcherRelease(player, 285, 541, 1172)).toBe(false);
  player[8][2] = 0.2;
  expect(isNearPitcherRelease(player, 312, 443, 1172)).toBe(false);
});

it('guards the catch against a foreground player folded into the follow-through', () => {
  const player: [number, number, number][] = Array.from({ length: 17 }, () => [0, 0, 0]);
  player[5] = [197, 572, 0.91];
  player[6] = [243, 568, 0.91];
  player[9] = [185, 638, 0.73];
  player[10] = [271, 632, 0.71];
  player[11] = [223, 592, 0.98];
  expect(isOutsideForegroundPlayer(player, 275, 647)).toBe(false);
  expect(isOutsideForegroundPlayer(player, 441, 492)).toBe(true);
  expect(isOutsideForegroundPlayer(null, 441, 492)).toBe(false);
});

it('selects the smaller pitcher away from the foreground catcher', () => {
  const people = [
    { x: 530, y: 450, width: 200, height: 330 },
    { x: 470, y: 265, width: 50, height: 105 },
    { x: 930, y: 230, width: 90, height: 150 },
  ];
  const data = new Float32Array(56 * people.length);
  people.forEach(({ x, y, width, height }, index) => {
    [x, y, width, height, 0.95, x, y, 0.95].forEach((value, field) => {
      data[field * people.length + index] = value;
    });
  });
  const map = { padX: 0, padY: 0, scale: 1, origW: 1000, origH: 600 };
  expect(parsePitcherPose(data, people.length, map)?.[0][0]).toBe(530);
  expect(parsePitcherPose(data, people.length, map, 0.3, true)?.[0][0]).toBe(470);
  expect(parsePitcherPose(new Float32Array([530, 450, 200, 330, 0.95]), 1, map, 0.3, true)).toBeNull();
});

it('requires both release timing and proximity to the distant throwing hand', () => {
  const events = [{ releaseMs: 600, throwingHand: 'R' as const, score: 12, wristX: 450, wristY: 250 }];
  expect(matchesDistantPitcherRelease(events, 620, 460, 260, 600)).toBe(true);
  expect(matchesDistantPitcherRelease(events, 345, 460, 260, 600)).toBe(false);
  expect(matchesDistantPitcherRelease(events, 620, 550, 480, 600)).toBe(false);
});

it('distinguishes the distant pitcher from a foreground catcher in the mound crop', () => {
  const foreground = pose([540, 420]);
  const pitcher = foreground.map(([x, y, confidence]) => [x * 0.4, y * 0.4, confidence] as const);
  expect(isDistantPitcherPose(pitcher, foreground, 1080)).toBe(true);
  expect(isDistantPitcherPose(foreground, foreground, 1080)).toBe(false);
  expect(isDistantPitcherPose(null, foreground, 1080)).toBe(false);
});
