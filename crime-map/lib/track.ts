import type { Camera } from "./cameras.ts";
import type { LngLat, Locator, Station } from "./geo.ts";
import { distance, nearestStations } from "./geo.ts";
import type { Incident } from "./types.ts";

/** What happens in a step. lib/real-footage.ts picks the part of a real video for it. */
export type StillShot =
  | "wait" | "take" | "demand" | "approach" | "alarm" | "parked" | "start" | "watch" | "window" | "rucksack" | "riders" | "snatch"
  | "group" | "shop" | "meet" | "envelope" | "crowd" | "stones" | "scatter" | "argument" | "flees" | "helped" | "officers"
  | "move" | "call" | "changed" | "detained" | "street";
type Leaves = "on foot" | "by motorcycle" | "by car";

/** What a simulated camera image of a step shows. */
export type Still = {
  shot: StillShot;
  /** Camera it comes from, as shown on the image. */
  source: string;
  /** Position of a street camera. Other cameras stand close by. */
  camera?: LngLat;
  /** Direction of travel, in degrees from north. */
  heading: number;
  leaves: Leaves;
  /** Two people on the motorcycle. */
  pillion: boolean;
  /** Whether the suspect has changed clothes by then. */
  changed: boolean;
};

/** A made-up suspect's clothes and vehicle. The same in every image of a case. */
export type Look = { shirt: string; trousers: string; changed: string; changes: boolean; vehicle: string; vehicleKind: string };

export type TrackEvent = {
  minute: number; title: string; detail: string; at: LngLat; street: string; camera?: string;
  /** Address of a real image of this moment, when the source has one. */
  image?: string;
  still?: Still;
};

/** Where a suspect went. Minutes count from the moment of the crime. */
export type Track = {
  /** Path from the scene: longitude, latitude, minute. A repeated position is a stop. */
  points: [lng: number, lat: number, minute: number][];
  events: TrackEvent[];
  /** Road a suspect still at large is moving along now. Empty once they are detained. */
  live: LngLat[];
  look?: Look;
};

/** A small seeded generator, so the same incident always replays the same way. */
function seeded(text: string) {
  let h = 2166136261;
  for (const c of text) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => {
    h = (h + 0x6d2b79f5) | 0;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CELL = 1e-4; // about 11 m
/** Street ends this close are treated as joined, since the map leaves small breaks. */
const GAP = 30;

/** Streets and lanes as a network that can be walked. Each line is a flat longitude, latitude list. */
export class StreetNetwork {
  private nodes: LngLat[] = [];
  private links: [to: number, metres: number][][] = [];
  private cells = new Map<string, number[]>();
  /** Nodes on the largest connected part. Routes start there, not on a lane that leads nowhere. */
  private main = new Set<number>();

  constructor(lines: number[][]) {
    const ends: number[] = [];
    for (const flat of lines) {
      let last = -1;
      for (let i = 0; i < flat.length; i += 2) {
        const node = this.nodeAt({ lng: flat[i], lat: flat[i + 1] });
        if (last >= 0 && last !== node) this.link(last, node);
        if (i === 0 || i === flat.length - 2) ends.push(node);
        last = node;
      }
    }
    for (const end of ends) {
      if (this.links[end].length > 1) continue;
      const known = new Set(this.links[end].map(([to]) => to));
      const near = this.around(this.nodes[end], 4)
        .map((node) => ({ node, metres: distance(this.nodes[end], this.nodes[node]) }))
        .filter(({ node, metres }) => node !== end && !known.has(node) && metres <= GAP)
        .sort((a, b) => a.metres - b.metres)
        .slice(0, 2);
      for (const { node } of near) this.link(end, node);
    }
    const seen = new Set<number>();
    for (let i = 0; i < this.nodes.length; i++) {
      if (seen.has(i)) continue;
      const part = new Set([i]);
      for (const node of part) for (const [to] of this.links[node]) part.add(to);
      for (const node of part) seen.add(node);
      if (part.size > this.main.size) this.main = part;
    }
  }

  private link(a: number, b: number) {
    const metres = distance(this.nodes[a], this.nodes[b]);
    this.links[a].push([b, metres]);
    this.links[b].push([a, metres]);
  }

  private around(at: LngLat, reach: number): number[] {
    const x = Math.round(at.lng / CELL), y = Math.round(at.lat / CELL);
    const found: number[] = [];
    for (let i = -reach; i <= reach; i++) for (let j = -reach; j <= reach; j++) found.push(...(this.cells.get(`${x + i},${y + j}`) ?? []));
    return found;
  }

  private nodeAt(at: LngLat): number {
    for (const node of this.around(at, 1)) if (distance(at, this.nodes[node]) < 9) return node;
    const key = `${Math.round(at.lng / CELL)},${Math.round(at.lat / CELL)}`;
    const node = this.nodes.push(at) - 1;
    this.links.push([]);
    const cell = this.cells.get(key);
    if (cell) cell.push(node); else this.cells.set(key, [node]);
    return node;
  }

  /** Points where three or more ways meet, with the bearing of one of them in degrees. */
  junctions(): (LngLat & { bearing: number })[] {
    return this.nodes.flatMap((at, i) => {
      if (this.links[i].length < 3) return [];
      const to = this.nodes[this.links[i][0][0]];
      const bearing = (Math.atan2((to.lng - at.lng) * Math.cos((at.lat * Math.PI) / 180), to.lat - at.lat) * 180) / Math.PI;
      return [{ ...at, bearing: Math.round((bearing + 360) % 360) }];
    });
  }

  /** Shortest way along the streets to somewhere about `metres` away, heading away from `avoid`. */
  route(from: LngLat, metres: number, random: () => number, avoid: LngLat = from): LngLat[] {
    let start = -1;
    for (let reach = 2, best = Infinity; reach <= 32 && start < 0; reach *= 2) {
      for (const node of this.around(from, reach)) {
        if (!this.main.has(node)) continue;
        const d = distance(from, this.nodes[node]);
        if (d < best) { best = d; start = node; }
      }
    }
    if (start < 0) return [from];

    const cost = new Map([[start, 0]]);
    const back = new Map<number, number>();
    const done = new Set<number>();
    // Buckets of 20 m stand in for a priority queue. Close enough for a path that only has to look right.
    const buckets: number[][] = [[start]];
    for (let b = 0; b < buckets.length; b++) {
      for (const node of buckets[b] ?? []) {
        if (done.has(node)) continue;
        done.add(node);
        const here = cost.get(node)!;
        if (here > metres * 1.15) continue;
        for (const [to, step] of this.links[node]) {
          const next = here + step;
          if (next >= (cost.get(to) ?? Infinity)) continue;
          cost.set(to, next);
          back.set(to, node);
          const slot = Math.max(b, Math.floor(next / 20));
          (buckets[slot] ??= []).push(to);
        }
      }
    }
    const reached = [...done];
    const far = reached.filter((node) => cost.get(node)! >= metres * 0.85);
    const pool = far.length ? far : [reached.reduce((a, b) => (cost.get(b)! > cost.get(a)! ? b : a))];
    const goal = Array.from({ length: 6 }, () => pool[Math.floor(random() * pool.length)])
      .reduce((a, b) => (distance(avoid, this.nodes[b]) > distance(avoid, this.nodes[a]) ? b : a));
    const path: LngLat[] = [];
    for (let node: number | undefined = goal; node !== undefined; node = back.get(node)) path.push(this.nodes[node]);
    path.push(from);
    return path.reverse();
  }
}

/** What happens at the scene, by offence. Plain and non-graphic, because victims' cases may be shown in a briefing. */
const SCENES: Record<string, { steps: [title: string, detail: string, shot: StillShot][]; leaves: Leaves }> = {
  Theft: { steps: [["Suspect waits in the crowd", "Stands close to the victim for about two minutes.", "wait"], ["Bag taken", "Lifts the bag and walks off. The victim has not noticed.", "take"], ["Victim raises the alarm", "Calls the control room.", "alarm"]], leaves: "on foot" },
  "Motor vehicle theft": { steps: [["Suspect checks parked vehicles", "Tries the handles of several motorcycles.", "parked"], ["Motorcycle started without a key", "Pushes it clear of the kerb, then starts it.", "start"]], leaves: "by motorcycle" },
  "House-breaking": { steps: [["Suspect watches the building", "Waits until the lights go out.", "watch"], ["Forces a rear window", "Goes in through the ground floor.", "window"], ["Leaves with a rucksack", "Uses the side lane.", "rucksack"]], leaves: "on foot" },
  Robbery: { steps: [["Suspect stops the victim", "Asks for directions, then blocks the way.", "approach"], ["Phone and cash taken under threat", "The victim is not hurt.", "demand"], ["Victim calls 112", "Gives a description of the suspect.", "alarm"]], leaves: "by motorcycle" },
  Snatching: { steps: [["Two riders slow down", "They follow the victim along the kerb.", "riders"], ["Phone snatched", "The rider at the back takes it.", "snatch"]], leaves: "by motorcycle" },
  "Chain snatching": { steps: [["Two riders slow down", "They pass the victim once and turn back.", "riders"], ["Gold chain snatched", "The rider at the back takes it.", "snatch"], ["Victim raises the alarm", "A shopkeeper notes part of the number plate.", "alarm"]], leaves: "by motorcycle" },
  Dacoity: { steps: [["Group of five arrives", "One stays with the car.", "group"], ["Shop held up", "Staff are made to open the till.", "shop"], ["Group leaves", "Four get into the car.", "group"]], leaves: "by car" },
  Extortion: { steps: [["Suspect meets the victim", "Arranged by phone the day before.", "meet"], ["Payment demanded", "Leaves with an envelope.", "envelope"]], leaves: "by car" },
  Rioting: { steps: [["Crowd gathers", "Two groups start to argue.", "crowd"], ["Vehicles damaged", "The suspect is seen throwing stones.", "stones"], ["Police arrive", "The crowd scatters.", "scatter"]], leaves: "on foot" },
  Murder: { steps: [["Argument reported", "A neighbour hears shouting.", "argument"], ["Victim attacked", "The suspect leaves straight away.", "flees"], ["Control room called", "Officers and an ambulance are sent.", "officers"]], leaves: "on foot" },
  "Attempt to murder": { steps: [["Argument reported", "A passer-by sees two people fighting.", "argument"], ["Victim injured", "Taken to hospital by a bystander.", "helped"], ["Control room called", "Officers are sent to the scene.", "officers"]], leaves: "on foot" },
};
const FALLBACK: (typeof SCENES)[string] = { steps: [["Incident reported", "A caller alerts the control room.", "officers"]], leaves: "on foot" };

/** Metres a minute, and how far the suspect gets. */
const PACE = { "on foot": [85, 1200], "by motorcycle": [250, 2300], "by car": [230, 2500] } as const;
const COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];

const SHIRTS = ["blue", "white", "maroon", "yellow", "green", "grey", "orange"];
const TROUSERS = ["black", "dark blue", "khaki"];

const degrees = (from: LngLat, to: LngLat) => (Math.round((Math.atan2((to.lng - from.lng) * Math.cos((from.lat * Math.PI) / 180), to.lat - from.lat) * 180) / Math.PI) + 360) % 360;
function heading(from: LngLat, to: LngLat): string {
  return COMPASS[Math.round(degrees(from, to) / 45) % 8];
}

/** Named place such as a school or temple: name, kind, longitude, latitude. */
export type Landmark = [name: string, kind: string, lng: number, lat: number];

/** The closest landmark within 200 m, for wording a position. */
export function landmarkNear(at: LngLat, landmarks: Landmark[]): { name: string; metres: number } | null {
  let best: { name: string; metres: number } | null = null;
  for (const [name, , lng, lat] of landmarks) {
    const metres = distance(at, { lng, lat });
    if (metres < (best?.metres ?? 200)) best = { name, metres };
  }
  return best;
}

/** Street at a position, or the closest thing with a name. */
export function placeName(at: LngLat, { locator, landmarks }: Pick<Surroundings, "locator" | "landmarks">): string {
  const { street, area } = locator.locate(at);
  const landmark = street ? null : landmarkNear(at, landmarks);
  return street || (landmark ? `Near ${landmark.name}` : area && `Near ${area}`);
}

export type Surroundings = { network: StreetNetwork; locator: Locator; stations: Station[]; cameras: Camera[]; landmarks: Landmark[] };

/** Closest a camera gets to a piece of road, in metres. */
function metresFrom(camera: LngLat, a: LngLat, b: LngLat): number {
  const kx = Math.cos((camera.lat * Math.PI) / 180);
  const dx = (b.lng - a.lng) * kx, dy = b.lat - a.lat;
  const length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((camera.lng - a.lng) * kx * dx + (camera.lat - a.lat) * dy) / length)) : 0;
  return distance(camera, { lng: a.lng + (b.lng - a.lng) * t, lat: a.lat + (b.lat - a.lat) * t });
}

/** Made-up movements for a sample incident, along real streets. Says nothing about any real person. */
export function simulateTrack(incident: Incident & LngLat, around: Surroundings): Track {
  const { network, stations, cameras } = around;
  const random = seeded(incident.id);
  const scene: LngLat = { lng: incident.lng, lat: incident.lat };
  const { steps, leaves } = SCENES[incident.offence] ?? FALLBACK;
  const [pace, reach] = PACE[leaves];
  const path = network.route(scene, reach * (0.8 + random() * 0.4), random);
  const place = (at: LngLat) => placeName(at, around) || incident.street;

  // From a generator of its own, so adding images did not change any route.
  const pick = seeded(`look ${incident.id}`);
  const from = <T,>(list: T[]) => list[Math.floor(pick() * list.length)];
  const shirt = from(SHIRTS);
  const look: Look = {
    shirt, trousers: from(TROUSERS), changed: from(SHIRTS.filter((s) => s !== shirt)), changes: false,
    vehicle: leaves === "on foot" ? "" : from(leaves === "by car" ? ["white", "silver", "black"] : ["black", "red", "blue"]),
    vehicleKind: leaves === "by car" ? "car" : leaves === "by motorcycle" ? "motorcycle" : "",
  };
  const facing = (i: number) => degrees(path[Math.max(0, Math.min(i, path.length - 2))], path[Math.min(i + 1, path.length - 1)]);
  const still = (shot: StillShot, i: number, source = "Shop camera", camera?: LngLat): Still => ({ shot, source, camera, heading: facing(i), leaves, pillion: /snatching/i.test(incident.offence), changed: look.changes });

  const points: Track["points"] = [];
  const events: TrackEvent[] = steps.map(([title, detail, shot], i) => ({ minute: i * 2, title, detail, at: scene, street: incident.street || place(scene), still: still(shot, 0) }));
  let minute = events[events.length - 1].minute + 1;
  points.push([scene.lng, scene.lat, 0], [scene.lng, scene.lat, minute]);

  const lengths = path.map((_, i) => (i ? distance(path[i - 1], path[i]) : 0));
  const total = lengths.reduce((a, b) => a + b, 0);
  const stops: { share: number; wait: number; event: (at: LngLat, next: LngLat) => [title: string, detail: string, shot: StillShot] }[] = [
    { share: 0.08, wait: 0, event: (at, next) => [`Leaves ${leaves}`, `Heads ${heading(at, next)}.`, "move"] },
    random() < 0.5
      ? { share: 0.66, wait: 3, event: () => ["Stops for three minutes", "Makes a phone call at the roadside.", "call"] }
      : { share: 0.66, wait: 2, event: () => ["Changes clothes", "Comes out of a side lane in a different shirt.", "changed"] },
  ];
  let walked = 0;
  let lastSeen = -Infinity;
  const seenBy = new Set<string>();
  for (let i = 1; i < path.length; i++) {
    walked += lengths[i];
    minute += lengths[i] / pace;
    const at = path[i];
    points.push([at.lng, at.lat, minute]);
    // Sightings only start once the suspect has been shown leaving.
    const camera = stops.length < 2 && walked - lastSeen > 250 && seenBy.size < 4 && i < path.length - 1
      ? cameras.find((c) => c.online !== false && !c.indoor && !seenBy.has(c.id) && metresFrom(c, path[i - 1], at) < 25)
      : undefined;
    if (camera) {
      seenBy.add(camera.id);
      lastSeen = walked;
      events.push({ minute, title: `Seen on ${camera.id}`, detail: `Still moving ${leaves}, heading ${heading(at, path[Math.min(i + 4, path.length - 1)])}.`, at, street: place(at), camera: camera.id, still: still("move", i, camera.id, { lng: camera.lng, lat: camera.lat }) });
    }
    while (stops.length && total && walked / total >= stops[0].share && i < path.length - 1) {
      const { wait, event } = stops.shift()!;
      const [title, detail, shot] = event(at, path[Math.min(i + 4, path.length - 1)]);
      if (shot === "changed") look.changes = true;
      events.push({ minute, title, detail, at, street: place(at), still: still(shot, i) });
      if (wait) { minute += wait; points.push([at.lng, at.lat, minute]); }
    }
  }
  const end = path[path.length - 1];
  if (incident.detected) {
    const [{ station }] = nearestStations(end, stations, 1);
    events.push({ minute, title: "Suspect detained", detail: `Stopped by officers from ${station.name} police station.`, at: end, street: place(end), still: still("detained", path.length - 2, "Body camera") });
  } else {
    events.push({ minute, title: "Last confirmed sighting", detail: "Seen by a beat officer. Tracking continues.", at: end, street: place(end), still: still("move", path.length - 2, "Body camera") });
  }
  return { points, events, look, live: incident.detected ? [] : network.route(end, 2500, random, scene) };
}

export const trackEnd = (track: Track) => track.points[track.points.length - 1][2];
/** The last event that has happened by a minute. */
export const stepAt = (track: Track, minute: number) => Math.max(0, track.events.findLastIndex((e) => e.minute <= minute + 1e-6));

/** Seconds a replay spends on each step, so that there is time to watch it happen. */
export const CLIP = 5;

/** Second of a step's clip that shows a minute. */
export function secondOf(track: Track, minute: number): number {
  const i = stepAt(track, minute);
  const from = track.events[i].minute, to = track.events[i + 1]?.minute ?? trackEnd(track);
  return to > from ? Math.min(1, (minute - from) / (to - from)) * CLIP : CLIP;
}

/** The minute a replay has reached `seconds` after it was at `minute`. Each step takes as long as the others, however far apart they were. */
export function minuteAfter(track: Track, minute: number, seconds: number): number {
  const { events } = track;
  const end = trackEnd(track);
  while (seconds > 0 && minute < end) {
    const i = stepAt(track, minute);
    const from = events[i].minute, to = events[i + 1]?.minute ?? end;
    if (to <= from) return end;
    const rate = (to - from) / CLIP;
    const left = (to - minute) / rate;
    if (seconds < left) return minute + seconds * rate;
    seconds -= left;
    minute = to;
  }
  return Math.min(minute, end);
}

/** Position at a minute, and the path walked to get there. */
export function trackAt(track: Track, minute: number): { at: LngLat; done: [number, number][]; ahead: [number, number][] } {
  const { points } = track;
  let i = points.findIndex(([, , m]) => m > minute);
  if (i < 0) i = points.length;
  const before = points[Math.max(0, i - 1)];
  const after = points[Math.min(i, points.length - 1)];
  const span = after[2] - before[2];
  const t = span > 0 ? Math.min(1, Math.max(0, (minute - before[2]) / span)) : 0;
  const at = { lng: before[0] + (after[0] - before[0]) * t, lat: before[1] + (after[1] - before[1]) * t };
  const pair = ([lng, lat]: Track["points"][number]): [number, number] => [lng, lat];
  return { at, done: [...points.slice(0, i).map(pair), [at.lng, at.lat]], ahead: [[at.lng, at.lat], ...points.slice(i).map(pair)] };
}

const LIVE_SPEED = 6; // metres a second

/** Where a suspect still at large is after `seconds`, going up and down the live road. */
export function liveAt(track: Track, seconds: number): { at: LngLat; done: [number, number][] } | null {
  const { live } = track;
  if (!live.length) return null;
  const lengths = live.map((_, i) => (i ? distance(live[i - 1], live[i]) : 0));
  const total = lengths.reduce((a, b) => a + b, 0);
  const travelled = seconds * LIVE_SPEED;
  const lap = total ? travelled % (2 * total) : 0;
  const place = (metres: number): { at: LngLat; index: number } => {
    let left = metres;
    for (let i = 1; i < live.length; i++) {
      if (left <= lengths[i]) {
        const t = lengths[i] ? left / lengths[i] : 0;
        return { index: i, at: { lng: live[i - 1].lng + (live[i].lng - live[i - 1].lng) * t, lat: live[i - 1].lat + (live[i].lat - live[i - 1].lat) * t } };
      }
      left -= lengths[i];
    }
    return { index: live.length, at: live[live.length - 1] };
  };
  const { at } = place(lap <= total ? lap : 2 * total - lap);
  const furthest = place(Math.min(travelled, total));
  return { at, done: [...live.slice(0, furthest.index).map((p): [number, number] => [p.lng, p.lat]), [furthest.at.lng, furthest.at.lat]] };
}
