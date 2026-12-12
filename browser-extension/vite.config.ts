import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('../vue-frontend/src', import.meta.url)) },
    dedupe: ['vue'],
  },
  build: { target: 'chrome120' },
})
