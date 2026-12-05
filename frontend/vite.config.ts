import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

// Ortam değişkenleri repo kökündeki .env'den okunur (VITE_API_BASE; bkz. .env.example).
export default defineConfig({
  plugins: [react()],
  envDir: '..',
  server: {
    port: 5173,
    proxy: { '/api': 'http://localhost:8000' },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
