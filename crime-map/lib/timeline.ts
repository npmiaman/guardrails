import { clockAt } from "./dates.ts";
import { distance, type LngLat } from "./geo.ts";
import type { Track } from "./track.ts";
import type { Incident } from "./types.ts";

/* What happened in a case, minute by minute, in words. Made by code, so the chat only has to retell it. */

export const CASE = /\b[A-Z]+-\d{4}\b/gi;
export const CAMERA = /\b(?:CAM|OSM)-\d{3}\b/gi;
/** Most cases and cameras one answer can be given. */
export const MOST = 12;

const found = (text: string, kind: RegExp) => [...new Set((text.match(kind) ?? []).map((s) => s.toUpperCase()))];
/** Case numbers and camera ids in a text, each once. */
export const namesIn = (text: string) => [...found(text, CASE), ...found(text, CAMERA)];

export function timelineOf(incident: Incident & LngLat, track: Track): string {
  const { look } = track;
  const head = `${incident.caseNumber}: ${incident.offence} on ${incident.date}, ${incident.street || "street unknown"}, ${incident.area}. ${incident.detected === null ? "Status unknown" : incident.detected ? "Detected" : "Undetected"}.${incident.steps?.length ? ` Stage: ${incident.steps.map((s) => `${s.stage} ${s.date}`).join(", then ")}.` : ""}`;
  const seen = look && `Suspect wore a ${look.shirt} shirt and ${look.trousers} trousers${look.vehicle && `, with a ${look.vehicle} ${look.vehicleKind}`}.${look.changes ? ` Later a ${look.changed} shirt.` : ""}`;
  const steps = track.events.map((e) => {
    const away = distance(incident, e.at);
    return `- ${clockAt(incident.time, e.minute)} ${e.title}. ${e.detail} ${e.street}${away < 5 ? ", at the scene" : `, ${Math.round(away)} m from the scene`}.${e.camera ? ` Seen by ${e.camera}.` : ""}`;
  });
  return [head, seen, ...steps, track.live.length > 0 && "- Still at large. The map shows the live position."].filter(Boolean).join("\n");
}

/** Every case in which one camera saw the suspect. */
export function sightingsOf(id: string, cases: { incident: Incident & LngLat; track: Track }[]): string {
  const rows = cases.flatMap(({ incident, track }) => track.events.filter((e) => e.camera === id).map((e) => `- ${incident.date} ${clockAt(incident.time, e.minute)} ${incident.caseNumber}, ${incident.offence}: ${e.title}. ${e.detail}`)).sort().reverse();
  return `${id}: ${rows.length} sightings of suspects.\n${rows.slice(0, 40).join("\n")}`;
}

const REQUEST = "TIMELINE:";

/**
 * Lets the model ask once for timelines before it answers. Its request is not passed on.
 * `ask` starts an answer from the timelines it has so far.
 */
export async function* withTimelines(ask: (timelines: string) => AsyncIterable<string>, given: string[], textOf: (name: string) => string | null): AsyncGenerator<string> {
  const texts = (names: string[]) => names.slice(0, MOST).map((name) => textOf(name) ?? `${name}: there is no such case or camera.`).join("\n\n");
  let held = "", passing = false;
  for await (const text of ask(texts(given))) {
    if (passing) { yield text; continue; }
    held += text;
    const start = held.trimStart();
    if (!REQUEST.startsWith(start.slice(0, REQUEST.length))) { passing = true; yield start; }
  }
  if (passing) return;
  if (!held.trim().startsWith(REQUEST)) { yield held.trim(); return; }
  const wanted = namesIn(held);
  if (!wanted.length) throw new Error("Claude could not tell which cases to look up. Name a case, or ask again.");
  let answer = "";
  let first = true;
  for await (const text of ask(texts([...new Set([...given, ...wanted])]))) {
    if (!first) { yield text; continue; }
    answer += text;
    const start = answer.trimStart();
    if (start.length < REQUEST.length && REQUEST.startsWith(start)) continue;
    if (start.startsWith(REQUEST)) throw new Error("That needs more cases than fit in one answer. Ask about fewer.");
    first = false;
    yield start;
  }
  if (first && answer.trim()) yield answer.trim();
}
