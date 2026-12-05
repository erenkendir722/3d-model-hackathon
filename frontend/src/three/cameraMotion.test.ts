import { describe, expect, it } from 'vitest';
import { TOOL_IDS } from '../config/tools';
import { VIEW_DISTANCE_M, VIEW_IDS, VIEW_PRESETS, cameraPosition, type Vec3 } from './cameraPresets';
import {
  easeInOutCubic,
  interpolatePose,
  poseFromPosition,
  posePosition,
  referenceView,
  viewPose,
  type OrbitPose,
} from './cameraMotion';

const NOSE: Vec3 = [0, 0.005, 0.098];

function distanceTo(point: readonly number[], target: Vec3): number {
  return Math.hypot(point[0] - target[0], point[1] - target[1], point[2] - target[2]);
}

describe('görünüm pozu', () => {
  it('cameraPosition ile aynı noktayı verir ve konumdan geri çözülür', () => {
    for (const id of VIEW_IDS) {
      const pose = viewPose(id, NOSE);
      const position = posePosition(pose);
      expect(position).toEqual(cameraPosition(VIEW_PRESETS[id], VIEW_DISTANCE_M, NOSE));
      const back = poseFromPosition(position, NOSE);
      expect(back.azimuthDeg).toBeCloseTo(VIEW_PRESETS[id].azimuthDeg, 9);
      expect(back.elevationDeg).toBeCloseTo(VIEW_PRESETS[id].elevationDeg, 9);
      expect(back.distance).toBeCloseTo(VIEW_DISTANCE_M, 9);
    }
  });

  it('kamera hedefin tam üstündeyse çökmez', () => {
    const pose = poseFromPosition(NOSE, NOSE);
    expect(pose.distance).toBe(0);
    expect(Number.isFinite(pose.azimuthDeg) && Number.isFinite(pose.elevationDeg)).toBe(true);
  });
});

describe('görünüm geçişi', () => {
  it('sağ profilden sol profile yüzün önünden geçer, burna uzaklık hep sabit kalır', () => {
    const from = viewPose('right90', NOSE);
    const to = viewPose('left90', NOSE);
    expect(interpolatePose(from, to, 0.5).azimuthDeg).toBeCloseTo(0, 9);
    for (let i = 0; i <= 20; i++) {
      const position = posePosition(interpolatePose(from, to, i / 20));
      expect(distanceTo(position, NOSE)).toBeCloseTo(VIEW_DISTANCE_M, 9);
    }
  });

  it('arkadan en kısa yoldan döner (kafanın arkasından)', () => {
    const behind: OrbitPose = { target: NOSE, azimuthDeg: 170, elevationDeg: 0, distance: VIEW_DISTANCE_M };
    const to = viewPose('left90', NOSE);
    const middle = posePosition(interpolatePose(behind, to, 0.5));
    expect(middle[2]).toBeLessThan(NOSE[2]); // hâlâ kafanın arkasında: 260° değil 100° döner
  });

  it('başta başlangıç pozunu, sonda tam görünüm pozunu verir', () => {
    const panned: OrbitPose = { target: [0.05, 0, 0.1], azimuthDeg: 30, elevationDeg: 20, distance: 0.3 };
    const to = viewPose('bottom', NOSE);
    expect(posePosition(interpolatePose(panned, to, 0))).toEqual(posePosition(panned));
    const end = interpolatePose(panned, to, 1);
    expect(end.target).toEqual(NOSE);
    expect(end.distance).toBe(VIEW_DISTANCE_M); // yakınlaştırma sıfırlanır: görünümler sabit mesafede
    const [x, y, z] = posePosition(end);
    const [ex, ey, ez] = posePosition(to);
    expect(x).toBeCloseTo(ex, 12);
    expect(y).toBeCloseTo(ey, 12);
    expect(z).toBeCloseTo(ez, 12);
  });

  it('kaydırılmış hedef yumuşakça burna geri döner', () => {
    const panned: OrbitPose = { target: [0.05, 0, 0.098], azimuthDeg: 0, elevationDeg: 0, distance: 0.6 };
    const [x] = interpolatePose(panned, viewPose('front', NOSE), 0.5).target;
    expect(x).toBeCloseTo(0.025, 12);
  });

  it('yumuşatma eğrisi 0\'dan 1\'e monoton gider, ortası 0,5', () => {
    expect(easeInOutCubic(0)).toBe(0);
    expect(easeInOutCubic(1)).toBe(1);
    expect(easeInOutCubic(0.5)).toBeCloseTo(0.5, 12);
    expect(easeInOutCubic(-1)).toBe(0);
    expect(easeInOutCubic(2)).toBe(1);
    let previous = 0;
    for (let i = 1; i <= 100; i++) {
      const value = easeInOutCubic(i / 100);
      expect(value).toBeGreaterThanOrEqual(previous);
      previous = value;
    }
  });
});

describe('araca göre referans görünüm (F7)', () => {
  it('her araç geçerli bir standart görünüme gider', () => {
    for (const id of TOOL_IDS) expect(VIEW_IDS).toContain(referenceView(id));
  });

  it('PLAN tablosuyla aynı: profil araçları sağ profile, ön araçları öne, alt araçları alta', () => {
    expect(referenceView('dorsal_hump')).toBe('right90');
    expect(referenceView('tip_rotation')).toBe('right90');
    expect(referenceView('tip_width')).toBe('front');
    expect(referenceView('deviation')).toBe('front');
    expect(referenceView('alar_flare')).toBe('bottom');
  });
});
