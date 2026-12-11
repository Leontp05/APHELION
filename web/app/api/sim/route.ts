import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

/**
 * Server-side proxy to the internal `app` service (Python, api/index.py).
 *
 * APP_URL is injected by Vercel from the service binding declared in vercel.json
 * (services.web.bindings) — do not set it yourself. Bindings resolve at request
 * time only, which is why this route is force-dynamic and must not be
 * prerendered at build time.
 *
 * Plain `next dev` does not inject bindings; use `vercel dev`, which runs all
 * services together. This route currently proxies /health — extend it here when
 * live-flight endpoints land on the app service.
 */
export async function GET() {
  const base = process.env.APP_URL;
  if (!base) {
    return NextResponse.json(
      {
        error:
          "APP_URL is not set. This route calls the internal 'app' service via the " +
          "Vercel binding declared in vercel.json — run `vercel dev` (or the deployed " +
          "project) where Vercel injects it.",
      },
      { status: 503 },
    );
  }
  try {
    const upstream = await fetch(new URL("health", base), { cache: "no-store" });
    const payload = await upstream.text();
    return new NextResponse(payload, {
      status: upstream.status,
      headers: { "content-type": "application/json" },
    });
  } catch (err) {
    return NextResponse.json(
      { error: `app service unreachable: ${String(err)}` },
      { status: 502 },
    );
  }
}
