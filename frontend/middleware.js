import { rewrite } from '@vercel/functions'

export const config = {
  matcher: ['/api/:path*', '/tiles/:path*', '/phone-pack/:path*'],
}

export default function middleware(request) {
  const raw = (process.env.BACKEND_URL || '').trim().replace(/\/+$/, '')
  if (!raw) {
    return new Response(
      JSON.stringify({ error: 'BACKEND_URL environment variable is not configured.' }),
      { status: 503, headers: { 'Content-Type': 'application/json' } },
    )
  }

  let base
  try {
    base = new URL(raw)
  } catch {
    return new Response(
      JSON.stringify({ error: 'BACKEND_URL environment variable is invalid.' }),
      { status: 503, headers: { 'Content-Type': 'application/json' } },
    )
  }

  const incoming = new URL(request.url)
  const target = new URL(incoming.pathname + incoming.search, base.origin)
  return rewrite(target)
}
