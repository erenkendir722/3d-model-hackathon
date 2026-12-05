import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';

/**
 * Görüntüleyici iskeleti (sahip: Anıl). Birim metre; kamera ön ayarları cameraPresets.ts'de.
 * Örnek GLB / FLAME şablonu gelince yer tutucu küre kaldırılacak.
 */
export function HeadViewer() {
  return (
    <Canvas camera={{ position: [0, 0, 0.6], fov: 30, near: 0.01, far: 10 }}>
      <ambientLight intensity={0.6} />
      <directionalLight position={[0.5, 1, 1]} intensity={1.2} />
      <mesh>
        <sphereGeometry args={[0.09, 48, 32]} />
        <meshStandardMaterial color="#d9a88a" roughness={0.8} />
      </mesh>
      <OrbitControls makeDefault enableDamping />
    </Canvas>
  );
}
