"use client";

import { useEffect, useRef, useState } from "react";
import { clipSecond, onPicture, type Clip, type Footage, type Plan } from "@/lib/real-footage";
import { cn } from "@/lib/utils";

let loading: Promise<Footage | null> | null = null;
/** The cut videos, once. Null when the scripts in scripts/ have not been run here; then there is no footage. */
export function loadFootage(): Promise<Footage | null> {
  loading ??= fetch("/footage/footage.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  return loading;
}

export function useFootage(): Footage | null | undefined {
  const [footage, setFootage] = useState<Footage | null | undefined>(undefined);
  useEffect(() => { let wanted = true; loadFootage().then((f) => { if (wanted) setFootage(f); }); return () => { wanted = false; }; }, []);
  return footage;
}

type Props = { plan: Plan; clip: Clip; label: string; paused?: boolean; secondNow?: () => number | null; moment?: number; className?: string };

/** A real video, kept at the second a replay or camera asks for. */
export function RealFilm({ plan, clip, label, paused = false, secondNow, moment, className }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const [ready, setReady] = useState(false);
  const latest = useRef({ paused, secondNow });
  useEffect(() => { latest.current = { paused, secondNow }; }, [paused, secondNow, moment]);

  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let frame = 0, played = 0, before = performance.now();
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const { paused, secondNow } = latest.current;
      const still = paused || (calm && !secondNow);
      if (!still) played += Math.min(now - before, 100) / 1000;
      before = now;
      if (v.readyState < 2) return;
      // A step on its own plays its part over and over; in a replay or a camera view the page sets the time.
      const length = Math.max(0.5, plan.to - plan.from);
      const target = clipSecond(plan, secondNow?.() ?? (plan.loop ? played : played % length));
      if (still) { if (!v.paused) v.pause(); } else if (v.paused) v.play().catch(() => {});
      if (Math.abs(v.currentTime - target) > (v.paused ? 0.05 : 0.5)) v.currentTime = target;
    };
    frame = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(frame); v.pause(); };
  }, [plan]);

  return (
    <span className={cn("relative block aspect-video overflow-hidden bg-black", className)}>
      <video ref={video} src={`/footage/${plan.clip}.mp4`} muted playsInline preload="auto" aria-label={`${onPicture(clip).join(" ")} ${label}`}
        onLoadedData={() => setReady(true)} className="absolute inset-0 size-full object-contain" />
      <span className="pointer-events-none absolute inset-x-0 bottom-0 bg-black/60 px-2 py-1 text-[10px] leading-tight text-white/85">
        {onPicture(clip).map((line) => <span key={line} className="block">{line}</span>)}
      </span>
      {!ready && <span className="absolute inset-0 flex items-center justify-center text-xs text-white/60" role="status">Loading footage</span>}
    </span>
  );
}
