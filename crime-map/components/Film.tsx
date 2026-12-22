"use client";

import { VideoOff } from "lucide-react";
import { useMemo } from "react";
import { planFor, type Want } from "@/lib/real-footage";
import { cn } from "@/lib/utils";
import { RealFilm, useFootage } from "./RealFilm";

type Props = {
  want: Want;
  /** What is happening, for people who cannot see it. */
  label: string;
  /** Holds the picture still. */
  paused?: boolean;
  /** Second of the step to show, asked for each frame (seconds since 1970 for a camera). Without it the step plays over and over. */
  secondNow?: () => number | null;
  /** Changing it shows a paused video again. */
  moment?: number;
  className?: string;
};

/** Real video for a step or a camera. Where there is none, it says so: nothing is drawn in its place. */
export function Film({ want, label, className, ...rest }: Props) {
  const footage = useFootage();
  const plan = useMemo(() => planFor(want, footage ?? null), [want, footage]);
  if (footage === undefined) return <span className={cn("relative block aspect-video bg-[#1b2330]", className)} role="status" aria-label="Loading footage" />;
  if (plan && footage) return <RealFilm plan={plan} clip={footage.clips[plan.clip]} label={label} className={className} {...rest} />;
  return (
    <span className={cn("flex aspect-video flex-col items-center justify-center gap-1 bg-[#1b2330] text-xs text-white/60", className)} role="img" aria-label={`No footage: ${label}`}>
      <VideoOff className="size-4" /> No footage
    </span>
  );
}
