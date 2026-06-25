import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react-oxc'

// React app bundled with Rolldown (via rolldown-vite, see package.json override).
// In dev, calls to /api are proxied to the Fastify API (once it exists) on :3000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:3000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
