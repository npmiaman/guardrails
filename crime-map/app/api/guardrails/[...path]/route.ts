import { allowed, fromOwnPage, isUpload } from "@/lib/engine";

/** The demo's own port, so that a Guardrails server on real cameras (port 8000) is never reachable from here. */
const ENGINE = "http://127.0.0.1:8010";

async function forward(request: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  if (!fromOwnPage(request.method, request.headers.get("host"), request.headers.get("origin"))) {
    return Response.json({ error: "Only available on this computer." }, { status: 403 });
  }
  if (!allowed(request.method, path)) return Response.json({ error: "Not found" }, { status: 404 });
  const upload = isUpload(path);
  // A video is passed on as it arrives, never held in memory. The engine checks its size and kind.
  const body = upload ? request.body : request.method === "POST" ? await request.text() : undefined;
  if (typeof body === "string" && body.length > 10_000) return Response.json({ error: "Too long" }, { status: 413 });
  try {
    const answer = await fetch(`${ENGINE}/${path.map(encodeURIComponent).join("/")}${new URL(request.url).search}`, {
      method: request.method,
      cache: "no-store",
      ...(body ? { body, duplex: "half", headers: { "Content-Type": upload ? "application/octet-stream" : "application/json" } } : {}),
      // uploads are shrunk with ffmpeg before the answer; a new film takes a while to load
      signal: AbortSignal.timeout(upload ? 20 * 60_000 : path[0] === "witness" ? 70_000 : path[0] === "film" ? 90_000 : 20_000),
    } as RequestInit);
    return new Response(answer.body, {
      status: answer.status,
      headers: { "Content-Type": answer.headers.get("content-type") ?? "application/octet-stream", "Cache-Control": "no-store" },
    });
  } catch {
    return Response.json({ error: "The camera engine is not running." }, { status: 503 });
  }
}

export { forward as GET, forward as POST };
