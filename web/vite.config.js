import { defineConfig } from 'vite';
import { resolve } from 'path';
import { readdirSync } from 'fs';
// Every top-level .html is a page (index + the five demos). Relative base so the build works from any folder or host.
const pages = Object.fromEntries(readdirSync(__dirname).filter(f => f.endsWith('.html') && !f.includes('.src.')).map(f => [f.replace('.html', ''), resolve(__dirname, f)]));
export default defineConfig({ base: './', build: { target: 'esnext', rollupOptions: { input: pages } }, server: { host: '127.0.0.1', port: 4390, strictPort: true } });
