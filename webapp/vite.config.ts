import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    include: ['tsne-js', 'events'],
  },
  resolve: {
    alias: {
      events: 'events',
    },
  },
  server: {
    proxy: {
      '/api/cumida': {
        target: 'https://sbcb.inf.ufrgs.br',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/cumida/, '/data/cumida'),
      }
    }
  }
})
