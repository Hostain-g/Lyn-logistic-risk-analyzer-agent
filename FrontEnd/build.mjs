import { cp, mkdir } from 'node:fs/promises';

await mkdir('dist', { recursive: true });
await Promise.all([
  cp('index.html', 'dist/index.html'),
  cp('css', 'dist/css', { recursive: true }),
  cp('js', 'dist/js', { recursive: true }),
]);
