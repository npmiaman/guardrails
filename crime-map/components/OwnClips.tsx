"use client";

import { ArrowDown, ArrowUp, Film, Play, Upload, X } from "lucide-react";
import { useEffect, useRef, useState, type DragEvent } from "react";
import { backToBack, CLIP_KINDS, clipLength, kindOf, MAX_CLIPS } from "@/lib/engine";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

const API = "/api/guardrails";

type Clip = {
  id: number; file: File; url: string; name: string; start: string;
  /** Seconds, once the browser has read it. null: not known, or a kind it cannot show (HEVC on most Windows). */
  seconds: number | null; preview: boolean;
  /** Pixels on the short side, once the browser has read it. */
  short: number | null;
  /** 0 to 1 while it is being sent. */
  sent: number | null;
};

/** Sends one file as the request body, with progress. fetch cannot report how much of an upload has gone. */
function send(url: string, file: File, onProgress: (share: number) => void): Promise<{ ok: boolean; status: number; detail: string; seconds: number }> {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let detail = "", seconds = 0;
      try { ({ detail = "", seconds = 0 } = JSON.parse(xhr.responseText)); } catch { /* not JSON */ }
      resolve({ ok: xhr.status < 300, status: xhr.status, detail: typeof detail === "string" ? detail : "", seconds });
    };
    xhr.onerror = () => resolve({ ok: false, status: 0, detail: "", seconds: 0 });
    xhr.send(file);
  });
}

/** Below this many pixels on the short side, people a few metres off are under the 64 px Guardrails can recognise again. */
const LOW = 720;
const megabytes = (bytes: number) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`);
const plainName = (fileName: string) => fileName.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").slice(0, 40);

/** Clips from a phone, dropped here, each played as one camera. */
export function ClipPicker({ onDone, onCancel }: { onDone: () => void; onCancel?: () => void }) {
  const [clips, setClips] = useState<Clip[]>([]);
  const [together, setTogether] = useState(false);       // several phones at once, or one carried from spot to spot
  const [over, setOver] = useState(false);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const nextId = useRef(1);

  // Previews hold the file in memory until let go.
  const live = useRef(clips);
  useEffect(() => { live.current = clips; }, [clips]);
  useEffect(() => () => live.current.forEach((c) => URL.revokeObjectURL(c.url)), []);

  const add = (files: FileList | File[]) => {
    const all = [...files];
    const videos = all.filter((f) => CLIP_KINDS.includes(kindOf(f.name)));
    const room = MAX_CLIPS - clips.length;
    const taken = videos.slice(0, Math.max(0, room)).map((file): Clip => ({
      id: nextId.current++, file, url: URL.createObjectURL(file), name: plainName(file.name), start: "0", seconds: null, preview: true, short: null, sent: null,
    }));
    setClips((c) => [...c, ...taken]);
    const notes = [
      all.length > videos.length && `${all.length - videos.length} ${all.length - videos.length === 1 ? "file is" : "files are"} not a video (${CLIP_KINDS.join(", ")}).`,
      videos.length > room && `At most ${MAX_CLIPS} cameras, so ${videos.length - Math.max(0, room)} left out.`,
    ].filter(Boolean);
    setStatus(notes.join(" "));
  };
  const edit = (id: number, change: Partial<Clip>) => setClips((c) => c.map((x) => (x.id === id ? { ...x, ...change } : x)));
  const remove = (id: number) => setClips((c) => {
    const gone = c.find((x) => x.id === id);
    if (gone) URL.revokeObjectURL(gone.url);
    return c.filter((x) => x.id !== id);
  });
  const move = (i: number, by: number) => setClips((c) => {
    const next = [...c];
    [next[i], next[i + by]] = [next[i + by], next[i]];
    return next;
  });

  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!busy) add(e.dataTransfer.files);
  };
  const dragging = (e: DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = busy || clips.length >= MAX_CLIPS ? "none" : "copy";
    setOver(true);
  };

  const starts = clips.map((c) => Number(c.start));
  const ready = clips.length > 0 && (!together || starts.every((s) => s >= 0 && s <= 3600));

  const go = async () => {
    setBusy(true);
    try {
      const seconds: number[] = [];
      for (const [i, c] of clips.entries()) {
        const label = `Camera ${i + 1}`;
        setStatus(`${label}: sending`);
        edit(c.id, { sent: 0 });
        const answer = await send(`${API}/clips/${i + 1}?kind=${kindOf(c.file.name)}`, c.file, (share) => {
          edit(c.id, { sent: share });
          setStatus(share < 1 ? `${label}: sending` : `${label}: getting it ready for the models`);
        });
        if (!answer.ok) {
          edit(c.id, { sent: null });
          setStatus(answer.status === 503 ? "The camera engine is not running." : `${label}: ${answer.detail || "it could not be sent."}`);
          return;
        }
        edit(c.id, { sent: 1, seconds: answer.seconds });
        seconds.push(answer.seconds);
      }
      const begin = together ? starts : backToBack(seconds);
      setStatus("Loading the cameras");
      const answer = await fetch(`${API}/film/use`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cameras: clips.map((c, i) => ({ slot: i + 1, name: c.name.slice(0, 40), start: Math.min(begin[i], 3600) })) }),
      });
      if (!answer.ok) {
        // A list of field errors means the engine expects a different request: it is older or newer than this page.
        const detail = await answer.json().then((b) => (typeof b.detail === "string" ? b.detail : Array.isArray(b.detail) ? "version" : ""), () => "");
        setStatus(detail === "version" ? "The camera engine is a different version from this page. Stop it, run npm run demo again, and wait for Ready."
          : detail || "The clips could not be played.");
        return;
      }
      onDone();
    } catch {
      setStatus("The camera engine is not running.");
    } finally {
      setBusy(false);
      setClips((c) => c.map((x) => ({ ...x, sent: null })));
    }
  };

  return (
    <div className="clip-picker">
      <div
        className={cn("clip-drop", over && "over", clips.length > 0 && "small")}
        onDragOver={dragging} onDragEnter={dragging} onDragLeave={() => setOver(false)} onDrop={drop}
      >
        <Upload className="size-7 text-muted-foreground" aria-hidden />
        <p className="text-base font-semibold">{clips.length ? "Drop more clips here" : "Drop your clips here"}</p>
        <p className="muted">One clip per camera, up to {MAX_CLIPS}. Straight from a phone is fine.</p>
        <Button variant="outline" size="sm" className="mt-2" disabled={busy || clips.length >= MAX_CLIPS} onClick={() => picker.current?.click()}>Choose files</Button>
        <input ref={picker} type="file" multiple hidden accept={["video/*", ...CLIP_KINDS.map((k) => `.${k}`)].join(",")}
          onChange={(e) => { if (e.target.files) add(e.target.files); e.target.value = ""; }} />
      </div>

      {clips.length > 0 && <>
        <ol className="clip-list" aria-label="Cameras, in the order people walk past">
          {clips.map((c, i) => (
            <li key={c.id} className="clip-card">
              <div className="clip-thumb">
                {c.preview
                  ? <video src={`${c.url}#t=0.5`} muted playsInline preload="metadata" aria-hidden
                      onLoadedMetadata={(e) => edit(c.id, { seconds: e.currentTarget.duration, short: Math.min(e.currentTarget.videoWidth, e.currentTarget.videoHeight) || null })} onError={() => edit(c.id, { preview: false })} />
                  : <Film className="size-6 text-white/60" aria-hidden />}
                <span className="clip-number">{i + 1}</span>
              </div>
              <div className="min-w-0 flex-1">
                <label className="sr-only" htmlFor={`clip-name-${c.id}`}>Name of camera {i + 1}</label>
                <Input id={`clip-name-${c.id}`} value={c.name} maxLength={40} disabled={busy} placeholder={`Camera ${i + 1}`} className="h-8"
                  onChange={(e) => edit(c.id, { name: e.target.value })} />
                <p className="muted mt-1 truncate" title={c.file.name}>{[clipLength(c.seconds), megabytes(c.file.size), c.file.name].filter(Boolean).join(" · ")}</p>
                {c.short !== null && c.short < LOW && (
                  <p className="mt-1 text-xs text-amber-700">Low quality ({c.short}p), as when a video is sent through WhatsApp. People more than a few metres away will be too small to follow. Use the original file from the phone.</p>
                )}
                {together && (
                  <label className="muted mt-1 flex items-center gap-2">Starts at second
                    <Input type="number" min={0} max={3600} step={0.5} value={c.start} disabled={busy} className="h-7 w-20" onChange={(e) => edit(c.id, { start: e.target.value })} />
                  </label>
                )}
                {c.sent !== null && <div className="clip-progress" role="progressbar" aria-label={`Camera ${i + 1} sent`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(c.sent * 100)}><span style={{ width: `${c.sent * 100}%` }} /></div>}
              </div>
              <div className="flex flex-col gap-1">
                <Button variant="ghost" size="icon-xs" disabled={busy || i === 0} onClick={() => move(i, -1)} aria-label={`Move camera ${i + 1} up`}><ArrowUp /></Button>
                <Button variant="ghost" size="icon-xs" disabled={busy || i === clips.length - 1} onClick={() => move(i, 1)} aria-label={`Move camera ${i + 1} down`}><ArrowDown /></Button>
                <Button variant="ghost" size="icon-xs" disabled={busy} onClick={() => remove(c.id)} aria-label={`Remove camera ${i + 1}`}><X /></Button>
              </div>
            </li>
          ))}
        </ol>

        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="How the clips were filmed">
          <span className="mr-1 text-sm font-medium">Filmed</span>
          <Button size="sm" variant={together ? "outline" : "default"} disabled={busy} aria-pressed={!together} onClick={() => setTogether(false)}>One after another</Button>
          <Button size="sm" variant={together ? "default" : "outline"} disabled={busy} aria-pressed={together} onClick={() => setTogether(true)}>At the same time</Button>
        </div>
        <p className="muted">{together
          ? "Several phones recording at once: give each clip the second it starts at, so the same moment lines up. Cameras that see the same spot at the same moment are not linked."
          : "One phone carried from spot to spot: put the clips in the order the person walked, and each plays after the one before it."}</p>
      </>}

      <div className="flex items-center gap-3">
        <span role="status" className="muted mr-auto">{status}</span>
        {onCancel && <Button variant="ghost" disabled={busy} onClick={onCancel}>Cancel</Button>}
        <Button disabled={!ready || busy} onClick={go}><Play /> {busy ? "Working" : clips.length ? `Start with ${clips.length} ${clips.length === 1 ? "camera" : "cameras"}` : "Start"}</Button>
      </div>
    </div>
  );
}
