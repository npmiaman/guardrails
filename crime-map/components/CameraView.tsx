"use client";

import { Pause, Play, VideoOff } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { Camera } from "@/lib/cameras";
import { Film } from "./Film";
import { useFootage } from "./RealFilm";
import { planFor, type Want } from "@/lib/real-footage";
import { Button } from "./ui/button";
import { Slider } from "./ui/slider";

/** Seconds that can be gone back. */
const KEPT = 15 * 60;
const seconds = () => Date.now() / 1000;
const ago = (s: number) => (s < 60 ? `${Math.round(s)} s ago` : `${Math.floor(s / 60)} min${Math.round(s % 60) ? ` ${Math.floor(s % 60)} s` : ""} ago`);

/** What a camera shows now, or showed up to a quarter of an hour ago. Give it the camera's id as key. */
export function CameraView({ camera }: { camera: Camera }) {
  const [now, setNow] = useState(seconds);
  /** How far behind it is running, in seconds. */
  const [behind, setBehind] = useState(0);
  /** The moment it is stopped at. */
  const [held, setHeld] = useState<number | null>(null);
  useEffect(() => { const t = setInterval(() => setNow(seconds()), 500); return () => clearInterval(t); }, []);
  const want = useMemo((): Want => ({ key: `camera:${camera.id}`, offence: null, part: { camera: camera.id } }), [camera.id]);
  const secondNow = useMemo(() => () => held ?? seconds() - behind, [held, behind]);
  const footage = useFootage();
  const real = Boolean(footage && planFor(want, footage));

  if (camera.online === false || camera.indoor) {
    return (
      <div className="mt-4 flex aspect-video flex-col items-center justify-center gap-2 rounded-xl bg-[#1b2330] text-sm text-white/70">
        <VideoOff className="size-5" />{camera.online === false ? "This camera is offline" : "Indoor camera, no street view"}
      </div>
    );
  }
  const back = Math.min(KEPT, Math.max(0, held === null ? behind : now - held));
  const live = held === null && behind === 0;
  const go = (to: number) => { const next = Math.min(KEPT, Math.max(0, to)); if (held === null) setBehind(next); else setHeld(seconds() - next); };
  const toggle = () => { if (held === null) setHeld(seconds() - behind); else { setBehind(back); setHeld(null); } };
  return (
    <div className="mt-4">
      <Film want={want} label={`Camera ${camera.id}, ${live ? "now" : ago(back)}`} paused={held !== null} moment={held ?? undefined} secondNow={secondNow} className="rounded-xl" />
      <div className="mt-3 flex items-center gap-3">
        <Slider aria-label="Time, up to 15 minutes back" min={-KEPT} max={0} step={1} value={[-back]} onValueChange={([v]) => go(-v)} />
        <output className="num flex-none text-sm font-medium">{live ? "Now" : ago(back)}</output>
      </div>
      <div className="mt-3 flex items-center gap-2">
        <Button size="icon-sm" className="rounded-full" aria-label={held === null ? "Pause" : "Play"} onClick={toggle}>{held === null ? <Pause /> : <Play />}</Button>
        <Button variant="outline" size="sm" className="rounded-full" disabled={back >= KEPT} onClick={() => go(back + 300)}>−5 min</Button>
        <Button variant="outline" size="sm" className="rounded-full" disabled={back >= KEPT} onClick={() => go(back + 60)}>−1 min</Button>
        <Button variant={live ? "secondary" : "outline"} size="sm" className="ml-auto rounded-full" aria-pressed={live} onClick={() => { setHeld(null); setBehind(0); }}><b className="live-dot" /> Live</Button>
      </div>
      <p className="muted mt-2">{real ? "No real camera is connected. This is real street footage from elsewhere, with people and vehicles blurred." : "No real camera is connected, and no footage has been made for this view."}</p>
    </div>
  );
}
