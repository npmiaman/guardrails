/*
 * Real video for the map, and nothing drawn. Two research datasets, cut and blurred by the scripts in scripts/:
 * - UCF-Crime: real CCTV of real crimes. A case plays one video of its kind of crime: the steps at the scene show the
 *   crime as annotated, and later steps what the same camera recorded afterwards. Heads are blurred.
 * - MEVA: real street footage with every person and vehicle blurred, for the camera views.
 * Neither was filmed in Vidyavihar, and neither shows the sample case it is played for. Each picture says so on it.
 */

export type Clip = {
  source: "ucf" | "meva";
  /** UCF-Crime's name for the crime, or "street". */
  kind: string;
  seconds: number;
  /** Where the crime is in the cut, in seconds, as UCF-Crime annotated it. */
  crime?: [number, number];
};
export type Footage = { credits: Record<string, string>; clips: Record<string, Clip> };

/** UCF-Crime's kinds that show each offence. None for killings: those videos are left out. */
export const KINDS: Record<string, string[]> = {
  Theft: ["Stealing", "Shoplifting"],
  "Motor vehicle theft": ["Stealing"],
  "House-breaking": ["Burglary"],
  Robbery: ["Robbery"],
  Dacoity: ["Robbery"],
  Snatching: ["Robbery"],
  "Chain snatching": ["Robbery"],
  Rioting: ["Vandalism", "Fighting"],
  "Attempt to murder": ["Fighting"],
};

/** Which part of a case a picture is for. */
export type Part = { scene: number; of: number } | { after: number } | { detained: true } | { camera: string };
/** What to show: the case (or camera) it belongs to, its offence and the part. */
export type Want = { key: string; offence: string | null; part: Part };
export type Plan = { clip: string; from: number; to: number; loop: boolean };

/** Seconds a replay gives each step. The same as CLIP in lib/track.ts. */
const STEP = 5;

function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

const pick = (footage: Footage, kinds: string[], key: string) => {
  const names = Object.keys(footage.clips).filter((n) => kinds.includes(footage.clips[n].kind)).sort();
  return names.length ? names[hash(key) % names.length] : null;
};

/** The real video for a part, or null when there is none: no drawn film stands in. The same want always gives the same plan. */
export function planFor(want: Want, footage: Footage | null): Plan | null {
  if (!footage) return null;
  const { part } = want;
  if ("camera" in part) {
    const clip = pick(footage, ["street"], part.camera);
    return clip ? { clip, from: 0, to: footage.clips[clip].seconds, loop: true } : null;
  }
  if ("detained" in part) {
    const clip = pick(footage, ["Arrest"], want.key);
    if (!clip) return null;
    const [from, to] = footage.clips[clip].crime ?? [0, footage.clips[clip].seconds];
    return { clip, from, to, loop: false };
  }
  const clip = pick(footage, KINDS[want.offence ?? ""] ?? [], want.key);
  if (!clip) return null;
  const { seconds, crime = [0, seconds] } = footage.clips[clip];
  if ("scene" in part) {
    // The crime, shared out over the steps at the scene in order.
    const share = (crime[1] - crime[0]) / Math.max(1, part.of);
    const from = crime[0] + share * part.scene;
    return { clip, from, to: Math.max(from + Math.min(STEP, seconds - from), from + share), loop: false };
  }
  // Afterwards: what the camera recorded once the crime was over, five seconds a step.
  const room = Math.max(STEP, seconds - crime[1]);
  const from = Math.min(seconds - STEP, crime[1] + ((STEP * part.after) % room));
  return { clip, from: Math.max(0, from), to: Math.min(seconds, Math.max(0, from) + STEP), loop: false };
}

/** The second of the clip to show. `t` is seconds into the step, or seconds since 1970 for a camera view. */
export const clipSecond = (plan: Plan, t: number) =>
  plan.loop ? ((t % plan.to) + plan.to) % plan.to : Math.min(plan.to, plan.from + Math.max(0, t));

/** Address of the frame saved closest before the start of a plan, for thumbnails. */
export const posterOf = (plan: Plan) => `/footage/${plan.clip}-${String(Math.floor(plan.from / 5) * 5).padStart(2, "0")}.jpg`;

const NOUNS: Record<string, string> = { Stealing: "a theft", Shoplifting: "shoplifting", Burglary: "a burglary", Robbery: "a robbery", Vandalism: "vandalism", Fighting: "a fight", Arrest: "an arrest" };

/** Said on the picture itself, so a screenshot keeps it. */
export function onPicture(clip: Clip): string[] {
  return clip.source === "meva"
    ? ["Real street footage, MEVA research dataset, USA. People and vehicles blurred.", "Not this camera or place."]
    : [`Real CCTV of ${NOUNS[clip.kind] ?? clip.kind.toLowerCase()}, UCF-Crime research dataset. Heads blurred.`, "Not this incident or place."];
}
