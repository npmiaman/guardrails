import { MAP_BOUNDS } from "./config.ts";
import { fromDay, toDay } from "./dates.ts";
import { nearestStations, type Station, type StreetData } from "./geo.ts";
import { groupFor } from "./groups.ts";
import { stepsFor } from "./stages.ts";
import type { Dataset, Report } from "./types.ts";

/*
 * Made-up incidents on Vidyavihar's real streets. No public source gives
 * individual crimes with locations for Mumbai, so this stands in until real
 * records are connected. Every count, location, date and time is invented.
 */

const THROUGH = "2026-12-20";
const DAYS = 90;
/** Somaiya Vidyavihar University, from the landmarks in public/geo/vidyavihar.json. */
const CAMPUS = [72.89992, 19.0744];
/** Around two police stations, so their areas can be compared: three near Ghatkopar police station and two near Pant Nagar's. */
const NEAR_STATIONS = [
  [72.9001, 19.0905], // north of Ghatkopar police station
  [72.904, 19.087], // east of it
  [72.8968, 19.0843], // south-west of it
  [72.9128, 19.0857], // west of Pant Nagar police station
  [72.9125, 19.0895], // north-west of it, inside the map
];

/** What the six newest become, where they are not a daytime theft or house-breaking already. */
const NEWEST = ["Theft", "House-breaking", "Theft", "House-breaking", "Theft", "Theft"];

/** [offence, incidents, share detected]. Sexual offences are left out, because a mapped point can identify a victim. */
const OFFENCES: [string, number, number][] = [
  ["Theft", 118, 0.45],
  ["Motor vehicle theft", 46, 0.5],
  ["House-breaking", 28, 0.6],
  ["Robbery", 22, 0.7],
  ["Chain snatching", 20, 0.65],
  ["Snatching", 18, 0.65],
  ["Extortion", 12, 0.75],
  ["Rioting", 8, 0.9],
  ["Attempt to murder", 6, 0.85],
  ["Dacoity", 3, 0.7],
  ["Murder", 2, 0.5],
];

/** Chance of each hour, midnight first: a plain evening-heavy curve. */
const HOURS = [3, 2, 2, 1, 1, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 6, 7, 8, 9, 9, 8, 6, 4];

/** Small seeded generator, so every load gives the same sample. */
function random(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function picker(weights: number[], next: () => number) {
  let sum = 0;
  const totals = weights.map((w) => (sum += w));
  return () => {
    const target = next() * sum;
    let low = 0;
    let high = totals.length - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (totals[mid] <= target) low = mid + 1;
      else high = mid;
    }
    return low;
  };
}

export function sampleDataset(streets: StreetData, stations: Station[]): Dataset {
  const next = random(20261220);
  const end = toDay(THROUGH);
  const pickHour = picker(HOURS, next);
  const [west, south, east, north] = MAP_BOUNDS;
  const local = streets.stretches.filter(([, , , [lng, lat]]) => lng >= west && lng <= east && lat >= south && lat <= north);
  const pickStretch = picker(local.map(() => (next() < 0.08 ? 9 : 1)), next);

  const incidents = OFFENCES.flatMap(([offence, count, detectedShare]) =>
    Array.from({ length: count }, (): Omit<Report, "id" | "caseNumber"> => {
      const line = local[pickStretch()][3];
      const i = Math.floor(next() * (line.length / 2 - 1)) * 2;
      const t = next();
      // Up to about 8 m either side of the centre line, where buildings and kerbs are.
      const lng = line[i] + (line[i + 2] - line[i]) * t + (next() - 0.5) * 0.00015;
      const lat = line[i + 1] + (line[i + 3] - line[i + 1]) * t + (next() - 0.5) * 0.00015;
      return {
        offence,
        detail: "",
        group: groupFor(offence),
        date: fromDay(end - Math.floor(next() * DAYS)),
        time: `${String(pickHour()).padStart(2, "0")}:${String(Math.floor(next() * 60)).padStart(2, "0")}`,
        lat,
        lng,
        address: "",
        place: "",
        station: nearestStations({ lng, lat }, stations, 1)[0].station.name,
        detected: next() < detectedShare,
      };
    }),
  );

  incidents.sort((a, b) => `${b.date}${b.time}`.localeCompare(`${a.date}${a.time}`));
  // The six newest are daytime thefts and house-breakings, as real CCTV of those kinds of crime
  // plays for them (lib/real-footage.ts). Each takes the offence, time and outcome of an older daytime one of that kind, which takes
  // theirs, so every count, hour and detected share stays as it was.
  const swapped = new Set<(typeof incidents)[number]>();
  const daytime = (i: (typeof incidents)[number]) => (i.time ?? "") >= "08:00" && (i.time ?? "") < "15:30";
  const newestFirst = () => incidents.sort((a, b) => `${b.date}${b.time}`.localeCompare(`${a.date}${a.time}`));
  // An earlier time can let others of the same day overtake, so it goes round until the six newest fit.
  const fits = (i: (typeof incidents)[number]) => NEWEST.includes(i.offence) && daytime(i);
  for (let round = 0; round < 20 && !incidents.slice(0, NEWEST.length).every(fits); round++) {
    NEWEST.forEach((offence, k) => {
      const newest = incidents[k];
      if (fits(newest)) return;
      const other = incidents.find((i, at) => at >= NEWEST.length && !swapped.has(i) && i.offence === offence && daytime(i) && i.date !== newest.date);
      if (!other) return;
      swapped.add(other);
      const { offence: o, group: g, time: t, detected: d } = newest;
      Object.assign(newest, { offence: other.offence, group: other.group, time: other.time, detected: other.detected });
      Object.assign(other, { offence: o, group: g, time: t, detected: d });
    });
    newestFirst();
  }
  // They are spread out so the first screen reads easily: the newest theft on the road beside Somaiya campus,
  // and the five after it around two Ghatkopar police stations.
  const near = (p: number[], to: number[]) => Math.hypot((p[0] - to[0]) * Math.cos((to[1] * Math.PI) / 180), p[1] - to[1]);
  // Every street, as Pant Nagar police station is just east of the area the rest are drawn from; the spots stay inside it.
  const points = streets.stretches.flatMap(([, , , line]) => Array.from({ length: line.length / 2 }, (_, k) => [line[2 * k], line[2 * k + 1]]));
  const move = (incident: (typeof incidents)[number], to: number[]) => {
    const [lng, lat] = points.reduce((best, p) => (near(p, to) < near(best, to) ? p : best));
    Object.assign(incident, { lng, lat, station: nearestStations({ lng, lat }, stations, 1)[0].station.name });
  };
  const [first, ...rest] = incidents.slice(0, NEWEST.length);
  move(first, CAMPUS);
  rest.forEach((incident, k) => move(incident, NEAR_STATIONS[k]));

  // Stages come from a generator of their own, once the list is final, so that adding them moved nothing above.
  const nextStage = random(20261222);
  return {
    incidents: incidents.map((incident, i) => {
      const number = `SAMPLE-${String(incidents.length - i).padStart(4, "0")}`;
      return { ...incident, id: number, caseNumber: number, steps: stepsFor(incident.date, incident.detected === true, THROUGH, nextStage) };
    }),
    through: THROUGH,
    days: DAYS,
    sourceName: "simulated sample",
    simulated: true,
  };
}
