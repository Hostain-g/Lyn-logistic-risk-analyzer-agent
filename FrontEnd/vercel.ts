import { deploymentEnv, routes, type VercelConfig } from '@vercel/config/v1';

const backend = process.env.RENDER_API_ORIGIN?.replace(/\/$/, '');
if (!backend || !/^https:\/\/[a-z0-9-]+\.onrender\.com$/.test(backend)) {
  throw new Error('Set RENDER_API_ORIGIN to the Render backend HTTPS URL.');
}

const options = {
  requestHeaders: {
    'x-lean-proxy-token': deploymentEnv('LEAN_PROXY_TOKEN'),
  },
};

export const config: VercelConfig = {
  framework: null,
  buildCommand: 'npm run build',
  outputDirectory: 'dist',
  routes: [
    routes.rewrite('/api/:path*', backend + '/api/:path*', options),
    routes.rewrite('/reports/:path*', backend + '/reports/:path*', options),
    routes.rewrite('/sources/:path*', backend + '/sources/:path*', options),
    { handle: 'filesystem' },
  ],
};
