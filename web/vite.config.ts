import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: path.resolve(__dirname, '../src/axle_counter/static'),
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/image': 'http://127.0.0.1:8765',
      '/video': 'http://127.0.0.1:8765',
      '/frame': 'http://127.0.0.1:8765',
    },
  },
});
