"use client";

import { ChevronLeft, ChevronRight, ImageOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { clockAt, longDate, toDay } from "@/lib/dates";
import { planFor, posterOf, type Part, type Want } from "@/lib/real-footage";
import type { Track } from "@/lib/track";
import type { Incident } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Film } from "./Film";
import { useFootage } from "./RealFilm";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "./ui/dialog";

/** The picture for one step: the address of a record's own image, or which real video to play. */
export type Shot = { step: number; title: string; detail: string; street: string; clock: string; from: string; source: string | Want };

/** Steps that happen where the crime does, before the suspect leaves. */
const AWAY = new Set(["move", "call", "changed", "detained"]);

export function shotsOf(incident: Incident, track: Track): Shot[] {
  const leaves = track.events.findIndex((e) => e.camera || (e.still && AWAY.has(e.still.shot)));
  const scene = leaves < 0 ? track.events.length : leaves;
  return track.events.flatMap((e, step): Shot[] => {
    const clock = clockAt(incident.time, e.minute);
    const about = { step, title: e.title, detail: e.detail, street: e.street, clock, from: e.camera ?? e.still?.source ?? "Camera" };
    if (e.image) return [{ ...about, source: e.image }];
    if (!e.still) return [];
    const part: Part = e.still.shot === "detained" ? { detained: true } : step < scene ? { scene: step, of: scene } : { after: step - scene };
    return [{ ...about, source: { key: incident.id, offence: incident.offence, part } }];
  });
}

/** Address of a step's thumbnail: the record's own image, or a saved frame of its real video. */
function useImage(source: string | Want): { url: string | null; failed: boolean } {
  const footage = useFootage();
  if (typeof source === "string") return { url: source, failed: false };
  if (footage === undefined) return { url: null, failed: false };
  const plan = planFor(source, footage);
  return plan ? { url: posterOf(plan), failed: false } : { url: null, failed: true };
}

const describe = (shot: Shot) => `${typeof shot.source === "string" ? "Camera image" : "Video"}, ${shot.clock}: ${shot.title}. ${shot.from}, ${shot.street}.`;

function Picture({ shot, className }: { shot: Shot; className?: string }) {
  const { url, failed } = useImage(shot.source);
  const [broken, setBroken] = useState<string | null>(null);
  return (
    <span className={cn("block aspect-video overflow-hidden bg-[#1b2330]", className)}>
      {/* eslint-disable-next-line @next/next/no-img-element -- small saved frames, nothing for the server to optimise */}
      {url && url !== broken ? <img src={url} alt={describe(shot)} onError={() => setBroken(url)} className="size-full object-contain" /> : (
        <span className="flex size-full items-center justify-center gap-2 text-xs text-white/60" role="status">
          {failed || url ? <><ImageOff className="size-4" /> No footage</> : "Loading"}
        </span>
      )}
    </span>
  );
}

/** The real video of a step, or the image of a recorded one. */
export function Moving({ shot, paused, secondNow, className }: { shot: Shot; paused?: boolean; secondNow?: () => number | null; className?: string }) {
  if (typeof shot.source === "string") return <Picture shot={shot} className={className} />;
  return <Film want={shot.source} label={describe(shot)} paused={paused} secondNow={secondNow} className={className} />;
}

type ViewerProps = { shots: Shot[]; index: number; incident: Incident; onIndex: (index: number) => void; onClose: () => void };

/** All of a case's footage, one at a time, with the arrow keys or the strip below. */
export function StillViewer({ shots, index, incident, onIndex, onClose }: ViewerProps) {
  const shot = shots[index];
  const strip = useRef<HTMLOListElement>(null);
  useEffect(() => { strip.current?.children[index]?.scrollIntoView({ block: "nearest", inline: "center" }); }, [index]);
  const go = (by: number) => { const next = index + by; if (next >= 0 && next < shots.length) onIndex(next); };
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent
        className="max-h-[calc(100dvh-2rem)] grid-cols-[minmax(0,1fr)] gap-3 overflow-y-auto sm:max-w-[min(960px,calc(100vw-4rem))]"
        onKeyDown={(e) => { if (e.key === "ArrowLeft") go(-1); if (e.key === "ArrowRight") go(1); }}
      >
        <div className="pr-10">
          <DialogTitle className="text-base">{shot.title}</DialogTitle>
          <DialogDescription>{shot.detail}</DialogDescription>
        </div>
        <Moving shot={shot} className="rounded-md" />
        <div className="flex items-center gap-3">
          <p className="min-w-0 flex-1">
            <strong className="num font-semibold">{shot.clock}</strong>, {longDate(toDay(incident.date))}
            <span className="block truncate text-xs text-muted-foreground">{shot.from}, {shot.street}</span>
          </p>
          <span className="num text-xs text-muted-foreground">{index + 1} of {shots.length}</span>
          <Button variant="outline" size="icon" aria-label="Previous" disabled={index === 0} onClick={() => go(-1)}><ChevronLeft /></Button>
          <Button variant="outline" size="icon" aria-label="Next" disabled={index === shots.length - 1} onClick={() => go(1)}><ChevronRight /></Button>
        </div>
        <ol ref={strip} className="flex gap-2 overflow-x-auto p-1 [scrollbar-width:thin]">
          {shots.map((s, i) => (
            <li key={s.step} className="w-28 flex-none">
              <button type="button" aria-label={`${s.clock}, ${s.title}`} aria-current={i === index || undefined} onClick={() => onIndex(i)} className="block w-full rounded-sm outline-none focus-visible:ring-[3px] focus-visible:ring-ring aria-[current]:ring-2 aria-[current]:ring-(--alert)">
                <Picture shot={s} className="rounded-sm" />
              </button>
            </li>
          ))}
        </ol>
      </DialogContent>
    </Dialog>
  );
}
