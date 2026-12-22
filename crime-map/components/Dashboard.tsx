"use client";

import type { Map as MapInstance } from "maplibre-gl";
import { Box, Cctv, ExternalLink, Funnel, Layers, LocateFixed, MapPin, Maximize2, Minimize2, Scan, Shield, Table2, Undo2, X } from "lucide-react";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from "react";
import { answer, crimeText, type Facts } from "@/lib/answer";
import { readQuestion, type Found, type Show } from "@/lib/ask";
import type { Camera } from "@/lib/cameras";
import { CITY, CITY_BOUNDS, GROUPS, HEAT_RAMP, MAP_BOUNDS, PLACE, RADII, STREET_RAMP } from "@/lib/config";
import { clockAt, longDate, shortDate, toDay } from "@/lib/dates";
import { FIELDS, FIRST, START, newest, onStreet, passes, type Field, type FilterState } from "@/lib/filters";
import { Locator, distance, formatDistance, type LngLat, type Station, type StreetData } from "@/lib/geo";
import { datasetFromCsv } from "@/lib/import-csv";
import { byDay, byHour, rank } from "@/lib/stats";
import { STAGES, stageOf } from "@/lib/stages";
import { CAMERA } from "@/lib/timeline";
import { StreetNetwork, placeName, simulateTrack, type Landmark, type Surroundings, type Track } from "@/lib/track";
import type { Dataset, Incident, Place } from "@/lib/types";
import { send } from "@/lib/chats";
import { AnswerPanel } from "./AnswerPanel";
import { AskBox } from "./AskBox";
import { CameraView } from "./CameraView";
import { CaseReplay } from "./CaseReplay";
import type { Bounds, MapMode, Pin } from "./CrimeMap";
import { DailyChart, HourGrid, Ranks } from "./charts";
import { FilterBar } from "./FilterBar";
import { CaseSteps, Coordinates, DetailHead, IncidentFacts, IncidentRows, IncidentTable, Detected, NearestStations, StationCases, hasPoint, placeText, when } from "./IncidentViews";
import { ReportDialog, type ReportDraft } from "./ReportDialog";
import { Segmented } from "./Segmented";
import { MenuButton, Shell, closeDrawer } from "./Shell";
import type { Playback, Suspect } from "./TrackPlayer";
import { Button } from "./ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from "./ui/empty";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "./ui/popover";
import { Spinner } from "./ui/spinner";
import { Switch } from "./ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "./ui/tooltip";

const CrimeMap = dynamic(() => import("./CrimeMap"), { ssr: false });
const TrackPlayer = dynamic(() => import("./TrackPlayer").then((m) => m.TrackPlayer), { ssr: false });
const LiveSuspects = dynamic(() => import("./TrackPlayer").then((m) => m.LiveSuspects), { ssr: false });

const NONE: Incident[] = [];
const NO_POINTS: LngLat[] = [];
const NO_STATIONS: Station[] = [];
const NO_CAMERAS: Camera[] = [];
const NO_IDS: string[] = [];
/** Suspects shown moving on the main map. */
const TRACKED = 4;
const NOWHERE: Place = { street: "", stretch: null, area: "", ward: "" };
const n = (v: number) => v.toLocaleString("en");
const metres = (v: number) => formatDistance(v).replace(".0", "");
const inside = (i: LngLat, b: Bounds) => i.lat >= b.south && i.lat <= b.north && i.lng >= b.west && i.lng <= b.east;
const toBounds = ([west, south, east, north]: typeof MAP_BOUNDS): Bounds => ({ west, south, east, north });
const HOME = toBounds(MAP_BOUNDS);
const CITY_BOX = toBounds(CITY_BOUNDS);
/** Questions to be told about in words, not shown as a count on the map. */
const TOLD = /\b(what happened|how did|how was|how were|why|timeline|step by step|explain|describe|tell me|summar(y|ise|ize))\b/i;
/** All that is typed around a case number when somebody only wants to open it. */
const OPENING = /\b(open|show|find|see|watch|play|go|to|me|the|what|is|on|from|case|number|camera|live|footage|feed|view|now|right|please)\b|[^a-z0-9]/gi;
const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const VIEWS = [
  { value: "incidents", label: "Points" },
  { value: "heatmap", label: "Heat" },
  { value: "streets", label: "Streets" },
  { value: "table", label: "Table" },
];
const RANKINGS: { field: Field; title: string; noun: string }[] = [
  { field: "street", title: "Streets", noun: "Street" },
  { field: "area", title: "Areas", noun: "Area" },
  { field: "offence", title: "Offences", noun: "Offence" },
  { field: "station", title: "Stations", noun: "Police station" },
];
/** The figure that backs up each kind of answer. It comes first under the map. */
const EVIDENCE: Record<Show, "day" | "rank" | "hours" | "latest"> = { count: "day", trend: "day", status: "day", stage: "day", where: "rank", what: "rank", when: "hours", suspects: "latest", list: "latest" };

type Geo = Surroundings;
type View = MapMode | "table";
/** A pin, and what to call the place it stands on. */
type Spot = Pin & { name: string };
type Scope = { filters: FilterState; pin: Spot | null; onlyInView: boolean };
/** A question that was asked, and what the page was set to in reply. */
type Turn = Scope & { id: number; question: string; show: Show; by: Field; view: View; note: string };
type Selection =
  | { kind: "incidents"; key: string; title: string; items: Incident[]; open: Incident | null; back?: Selection }
  | { kind: "station"; station: Station; back?: Selection }
  | { kind: "camera"; camera: Camera; back?: Selection };
/** Where the replay of one incident stands. */
type Replay = { id: string; playback: Playback };

const boxOf = (points: LngLat[]): Bounds => points.reduce<Bounds>(
  (b, p) => ({ west: Math.min(b.west, p.lng), east: Math.max(b.east, p.lng), south: Math.min(b.south, p.lat), north: Math.max(b.north, p.lat) }),
  { west: Infinity, east: -Infinity, south: Infinity, north: -Infinity },
);
/** The box around every incident of an imported file, or the neighbourhood. */
function homeOf(dataset: Dataset | null): Bounds {
  const points = dataset?.incidents.flatMap((i) => (i.lat !== null && i.lng !== null ? [{ lng: i.lng, lat: i.lat }] : [])) ?? [];
  return points.length ? boxOf(points) : { ...HOME };
}

/** The square around a pin that holds its whole circle. */
function pinBox({ lng, lat, radius }: Pin): Bounds {
  const up = radius / 111_320;
  const across = up / Math.cos((lat * Math.PI) / 180);
  return { west: lng - across, east: lng + across, south: lat - up, north: lat + up };
}

/** Recorded movements, or made-up ones for a sample incident. Worked out once for each incident. */
function tracker(geo: Geo | null, simulated: boolean) {
  const known = new Map<string, Track | null>();
  return (i: Incident): Track | null => {
    let track = known.get(i.id);
    if (track === undefined) {
      track = i.track ?? (geo && simulated && hasPoint(i) ? simulateTrack(i, geo) : null);
      known.set(i.id, track);
    }
    return track;
  };
}

async function getJson<T>(url: string, signal: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return res.json();
}

/** What the marks on the map mean. */
function MapKey() {
  return (
    <ul className="key" aria-label="Key">
      <li><svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true"><path d="M2 2l8 8M10 2l-8 8" stroke="#d3141c" strokeWidth="2.6" strokeLinecap="round" /></svg>Crime</li>
      <li><b className="live-dot" />Suspect at large</li>
      <li><b className="cam real" />Real camera</li>
      <li><b className="cam" />Placeholder camera, close up</li>
    </ul>
  );
}

const capital = (s: string) => s[0].toUpperCase() + s.slice(1);

function Tool({ label, icon, active, onClick }: { label: string; icon: ReactElement; active?: boolean; onClick: () => void }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant={active ? "secondary" : "ghost"} size="icon" className="rounded-full" aria-label={label} aria-pressed={active} onClick={onClick}>{icon}</Button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6}>{label}</TooltipContent>
    </Tooltip>
  );
}

export default function Dashboard() {
  const [geo, setGeo] = useState<Geo | null>(null);
  const [feed, setFeed] = useState<Dataset | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [imported, setImported] = useState<Dataset | null>(null);
  const [notice, setNotice] = useState<{ text: string; bad: boolean } | null>(null);
  const [filters, setFilters] = useState(FIRST);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [at, setAt] = useState<number | null>(null);
  const [view, setView] = useState<View>("incidents");
  const [ranking, setRanking] = useState<Field>("street");
  const [bounds, setBounds] = useState<Bounds | null>(null);
  const [onlyInView, setOnlyInView] = useState(false);
  const [asTable, setAsTable] = useState(false);
  const [wide, setWide] = useState(false);
  const [showStations, setShowStations] = useState(true);
  const [showCameras, setShowCameras] = useState(true);
  const [tilted, setTilted] = useState(false);
  const [map, setMap] = useState<MapInstance | null>(null);
  const [replay, setReplay] = useState<Replay | null>(null);
  const [reached, setReached] = useState<{ id: string; step: number } | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [pin, setPin] = useState<Spot | null>(null);
  const [placing, setPlacing] = useState(false);
  const [focus, setFocus] = useState<Bounds | null>(null);
  const [draft, setDraft] = useState<ReportDraft | null>(null);
  /** The chat whose answer is shown over the question box. */
  const [talk, setTalk] = useState<string | null>(null);
  const second = useRef(0);
  const file = useRef<HTMLInputElement>(null);
  const page = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const details = useRef<HTMLElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    Promise.all([
      getJson<StreetData>("/geo/streets.json", signal),
      getJson<Station[]>("/geo/stations.json", signal),
      getJson<Dataset>("/api/incidents", signal),
      getJson<Camera[]>("/geo/cameras.json", signal),
      getJson<{ roads: number[][]; landmarks: Landmark[] }>("/geo/vidyavihar.json", signal),
    ]).then(
      ([streets, stations, dataset, cameras, { roads, landmarks }]) => {
        const locator = new Locator(streets);
        setGeo({ locator, stations, cameras, landmarks, network: new StreetNetwork(roads) });
        setFeed(dataset);
        // A link from a chat names a case or a camera.
        const link = new URLSearchParams(window.location.search);
        const camera = cameras.find((c) => c.id === link.get("camera"));
        const found = dataset.incidents.find((i) => i.caseNumber === link.get("case"));
        if (camera) { setSelection({ kind: "camera", camera }); setFocus(boxOf([camera])); }
        if (found) {
          const incident: Incident = { ...found, ...(found.lat !== null && found.lng !== null ? locator.locate({ lng: found.lng, lat: found.lat }) : NOWHERE) };
          setSelection({ kind: "incidents", key: incident.id, title: incident.offence, items: [incident], open: incident });
        }
        if (camera || found) window.history.replaceState(null, "", window.location.pathname);
      },
      (e) => { if (!signal.aborted) { console.error(e); setError(true); } },
    );
    return () => controller.abort();
  }, [attempt]);

  // A pick may come from a list under the map or in the side panel, so bring the map and the details back into sight.
  const picked = selection?.kind === "station" ? selection.station.name : selection?.kind === "camera" ? selection.camera.id : selection ? selection.key + (selection.open?.id ?? "") : pin ? `${pin.lng},${pin.lat}` : "";
  useEffect(() => {
    const pane = page.current, box = stage.current;
    if (!picked || !pane || !box) return;
    details.current?.scrollTo({ top: 0 });
    const top = box.getBoundingClientRect().top - pane.getBoundingClientRect().top;
    if (top < 0 || window.matchMedia("(max-width: 900px)").matches) pane.scrollTo({ top: pane.scrollTop + top - 8, behavior: calm() ? "auto" : "smooth" });
  }, [picked]);

  const data = imported ?? feed;
  const incidents = useMemo<Incident[]>(
    () => (geo && data ? data.incidents.map((r) => ({ ...r, ...(r.lat !== null && r.lng !== null ? geo.locator.locate({ lng: r.lng, lat: r.lat }) : NOWHERE) })) : NONE),
    [geo, data],
  );

  const trackOf = useMemo(() => tracker(geo, data?.simulated ?? false), [geo, data]);

  const change = (part: Partial<FilterState>) => { setFilters((f) => ({ ...f, ...part })); setSelection(null); };

  const slice = useMemo(() => {
    if (!data) return null;
    const to = toDay(data.through);
    const days = Math.min(filters.days || data.days, data.days);
    const from = to - days + 1;
    const base = incidents.filter((i) => toDay(i.date) >= from);
    const passing = base.filter((i) => passes(i, filters));
    return { from, to, days, base, shown: filters.latest ? newest(passing, filters.latest) : passing };
  }, [data, incidents, filters]);

  const shown = slice?.shown ?? NONE;

  const stats = useMemo(() => {
    if (!slice || !data) return null;
    const inScope = (i: Incident) => {
      if (pin) return hasPoint(i) && distance(i, pin) <= pin.radius;
      return !onlyInView || !bounds || (hasPoint(i) && inside(i, bounds));
    };
    const counted = slice.shown.filter(inScope);
    // Each breakdown ignores its own filter, so the alternatives stay on offer.
    const facet = (skip: Field | "groups") => slice.base.filter((i) => passes(i, filters, skip) && inScope(i));
    const groups = slice.base.filter((i) => passes(i, { ...filters, offence: "" }, "groups") && inScope(i));
    const known = counted.filter((i) => i.detected !== null);
    // The period against the one before it, or the last week against the week before when the records end there.
    const span = filters.latest ? 0 : slice.days * 2 <= data.days ? slice.days : slice.days >= 14 ? 7 : 0;
    const during = (from: number, to: number) => incidents.filter((i) => { const day = toDay(i.date); return day >= from && day <= to && passes(i, filters) && inScope(i); }).length;
    return {
      counted,
      change: span ? { days: span, now: during(slice.to - span + 1, slice.to), before: during(slice.to - 2 * span + 1, slice.to - span) } : null,
      unmapped: counted.filter((i) => !hasPoint(i)).length,
      detected: known.length ? known.filter((i) => i.detected).length / known.length : null,
      groupCounts: GROUPS.map((g) => groups.filter((i) => i.group === g.id).length),
      stages: (() => {
        const staged = slice.base.filter((i) => passes(i, filters, "stage") && inScope(i));
        return STAGES.map((name) => ({ name, count: staged.filter((i) => stageOf(i) === name).length })).filter((r) => r.count > 0);
      })(),
      ranked: Object.fromEntries(FIELDS.map((f) => [f, rank(facet(f), f)])) as Record<Field, ReturnType<typeof rank>>,
      days: byDay(counted, slice.from, slice.to),
      hours: byHour(counted),
    };
  }, [slice, data, incidents, filters, onlyInView, bounds, pin]);

  const names = useMemo(() => {
    const list = (key: "offence" | "station") => rank(incidents, key).map((r) => r.name).sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
    return { offences: list("offence"), stations: list("station"), cases: [...new Set(incidents.map((i) => i.caseNumber).filter(Boolean))], staged: incidents.some((i) => i.steps?.length) };
  }, [incidents]);

  const places = useMemo<Found[]>(() => {
    if (!geo) return [];
    const { streets, areas, stretches } = geo.locator.data;
    // The sample only covers the neighbourhood, so only its streets are worth finding.
    const near = imported ? stretches : stretches.filter(([, , , [lng, lat]]) => inside({ lng, lat }, HOME));
    const named = (kind: Found["kind"], list: string[]) => [...new Set(list)].map((name): Found => ({ kind, name }));
    return [
      ...named("Landmark", geo.landmarks.map(([name]) => name)),
      ...named("Police station", geo.stations.map((s) => s.name)),
      ...named("Neighbourhood", near.flatMap(([, area]) => areas[area]?.[0] ?? [])),
      ...named("Street", near.map(([street]) => streets[street])),
    ];
  }, [geo, imported]);

  const stretchCounts = useMemo(() => {
    const counts = new Map<number, number>();
    for (const i of shown) if (i.stretch !== null) counts.set(i.stretch, (counts.get(i.stretch) ?? 0) + 1);
    return counts;
  }, [shown]);

  const byId = useMemo(() => new Map(shown.map((i) => [i.id, i])), [shown]);
  const showIncidents = useCallback((items: Incident[], title?: string) => {
    setSelection(items.length ? { kind: "incidents", key: items[0].id + items.length, title: title ?? `${items.length} incidents here`, items, open: items.length === 1 ? items[0] : null } : null);
  }, []);
  /** Opens one case on the map, from wherever it was listed. */
  const openCase = (i: Incident) => {
    setReplay(null);
    setReached(null);
    showIncidents([i]);
    setPlacing(false);
    // The replay frames its own trail. A case without one has to be brought into sight here.
    if (hasPoint(i) && !trackOf(i)) setFocus(boxOf([i]));
       if (view === "table") setView("incidents");
    closeDrawer();
  };
  const showStation = useCallback((name: string) => {
    const station = geo?.stations.find((s) => s.name === name);
    if (station) setSelection((old) => ({ kind: "station", station, back: old?.kind === "incidents" ? old : undefined }));
  }, [geo]);
  const stationNames = useMemo(() => new Set(geo?.stations.map((s) => s.name)), [geo]);
  /** Opens one of a station's incidents, keeping the way back to the station. */
  const openFromStation = (i: Incident, back: Selection) => {
    setReplay(null);
    setReached(null);
    setSelection({ kind: "incidents", key: `station${i.id}`, title: i.offence, items: [i], open: i, back });
    if (view !== "table" && hasPoint(i) && !trackOf(i)) setFocus(boxOf([i]));
  };
  const showCamera = useCallback((id: string) => {
    const camera = geo?.cameras.find((c) => c.id === id);
    if (camera) setSelection((old) => ({ kind: "camera", camera, back: old?.kind === "incidents" ? old : undefined }));
  }, [geo]);

  /** Lines and points of a street or neighbourhood, for moving the map to it. */
  function boundsOf(field: "street" | "area", name: string): Bounds | null {
    if (!geo) return null;
    const { streets, areas, stretches } = geo.locator.data;
    const points = stretches
      .filter(([street, area]) => (field === "street" ? street >= 0 && onStreet(streets[street], name) : areas[area]?.[0] === name))
      .flatMap(([, , , line]) => Array.from({ length: line.length / 2 }, (_, i) => ({ lng: line[i * 2], lat: line[i * 2 + 1] })))
      // Some road names are found all over the city. In the sample only the part near the incidents matters.
      .filter((p) => imported || inside(p, HOME));
    if (points.length) return boxOf(points);
    const area = field === "area" && areas.find(([a]) => a === name);
    return area ? boxOf([{ lng: area[1], lat: area[2] }]) : null;
  }

  function choose(field: "street" | "area", name: string) {
    change({ street: "", area: "", [field]: name });
    setPin(null);
    setFocus(name ? boundsOf(field, name) : homeOf(imported));
  }

  const spotAt = (point: LngLat, name = ""): Spot => ({ lng: point.lng, lat: point.lat, radius: pin?.radius ?? 250, name });
  const landmark = (name: string) => { const [, , lng, lat] = geo!.landmarks.find(([own]) => own === name)!; return spotAt({ lng, lat }, name); };

  function find({ kind, name }: Found) {
    if (kind === "Landmark") { placePin(landmark(name), true, name); return; }
    if (kind !== "Police station") { choose(kind === "Street" ? "street" : "area", name); return; }
    const station = geo!.stations.find((s) => s.name === name)!;
    if (view === "table") setView("incidents");
    setSelection({ kind: "station", station });
    setFocus(boxOf([station]));
  }

  function placePin(point: LngLat, move = false, name = "") {
    setPlacing(false);
    if (!inside(point, CITY_BOX)) {
      setNotice({ text: `That position is outside ${CITY}, so there is no nearby station to show. Drop a pin inside the city.`, bad: true });
      return;
    }
    setNotice((old) => (old?.bad ? null : old));
    const next = spotAt(point, name);
    setPin(next);
    setFilters((f) => ({ ...f, street: "", area: "" }));
    setSelection(null);
    if (view === "table") setView("incidents");
    if (move) setFocus(pinBox(next));
  }

  function locateMe() {
    if (!navigator.geolocation) { setNotice({ text: "This browser cannot share a location. Drop a pin instead.", bad: true }); return; }
    navigator.geolocation.getCurrentPosition(
      ({ coords }) => { placePin({ lng: coords.longitude, lat: coords.latitude }, true, "your location"); },
      () => setNotice({ text: "Your location is not available. Allow location access for this site, or drop a pin instead.", bad: true }),
      { enableHighAccuracy: true, timeout: 10_000 },
    );
  }

  const start: FilterState = imported ? { ...START, days: 0 } : START;
  const turn = turns.find((t) => t.id === at) ?? null;

  /** Sets the filters, the pin and the map to what a question asked for. */
  function apply(scope: Scope & { asked?: boolean }, nextView: View) {
    setFilters(scope.filters);
    setPin(scope.pin);
    setOnlyInView(scope.onlyInView);
    setView(nextView);
    setSelection(null);
    setPlacing(false);
    setNotice(null);
    const { street, area } = scope.filters;
    const target = scope.pin ? pinBox(scope.pin) : street ? boundsOf("street", street) : area ? boundsOf("area", area) : null;
    // Leaves the map where it is, unless the question named a place or let go of one.
    const from = data ? toDay(data.through) - (scope.filters.days || data.days) + 1 : 0;
    const found = target || !scope.asked ? [] : incidents.filter((i) => toDay(i.date) >= from && passes(i, scope.filters)).filter(hasPoint);
    if (target) setFocus(target);
    else if (found.length && found.length <= 12) setFocus(boxOf(found));
    else if (!scope.onlyInView && (pin || filters.street || filters.area || selection)) setFocus(homeOf(imported));
    page.current?.scrollTo({ top: 0 });
  }

  const showRanking = (show: Show, by: Field) => { if (show === "what") setRanking("offence"); else if (show === "where") setRanking(by); };

  function ask(question: string): boolean {
    if (!data || !geo) return false;
    const r = readQuestion(question, { places, offences: names.offences, cases: names.cases, stages: names.staged });
    const found = r.caseNumber && incidents.find((i) => i.caseNumber === r.caseNumber);
    if (found) {
      setNotice(null);
      openCase(found);
      if (imported || !question.replace(new RegExp(found.caseNumber, "i"), "").replace(OPENING, "")) return true;
    }
    const id = question.match(CAMERA)?.[0].toUpperCase();
    if (id && geo.cameras.some((c) => c.id === id)) {
      setNotice(null);
      openName(id);
      if (!question.replace(new RegExp(id, "i"), "").replace(OPENING, "")) { setTalk(null); return true; }
    }
    // The word rules answer what they understand completely, on the map. Claude answers the rest.
    const partly = !r.understood || r.cannot !== null || r.others.length > 0 || r.unused.length > 0;
    if (found || id || partly || TOLD.test(question) || (r.refine && talk)) {
      if (imported) {
        // An imported file may hold real records, and those are never sent anywhere.
        if (r.understood && !r.cannot) return askMap(question, r);
        if (r.cannot) { setNotice({ text: `${r.cannot} An imported file stays on this computer, so Claude cannot answer it either.`, bad: true }); return false; }
        setNotice({ text: "Only simple questions work with an imported file, because its records are never sent to Claude. Name a crime, a place, a time or a case number.", bad: true });
        return false;
      }
      setNotice(null);
      setTalk(send(talk, question, (found || (selection?.kind === "incidents" ? selection.open : null))?.caseNumber));
      return true;
    }
    return askMap(question, r);
  }

  /** Answers with the filters, the map and a count. */
  function askMap(question: string, r: ReturnType<typeof readQuestion>): boolean {
    if (!data || !geo) return false;
    setTalk(null);
    const station = r.place?.kind === "Police station" ? r.place.name : "";
    if (r.place && station && !r.show && !r.refine && !r.unused.length && !Object.keys(r.part).length) { setNotice(null); find(r.place); return true; }

    const old: Scope = r.refine ? { filters, pin, onlyInView } : { filters: start, pin: null, onlyInView: false };
    const next: FilterState = { ...old.filters, ...r.part };
    // An offence and a group say the same kind of thing, so the one just named replaces the other.
    if (r.part.offence) next.groups = START.groups; else if (r.part.groups) next.offence = "";
    const moved = r.place !== null && !station;
    if (moved) { next.street = r.place!.kind === "Street" ? r.place!.name : ""; next.area = r.place!.kind === "Neighbourhood" ? r.place!.name : ""; }
    if (station) next.station = station;
    const short = next.days > data.days;
    if (short) next.days = data.days;
    const scope: Scope = { filters: next, pin: r.place?.kind === "Landmark" ? landmark(r.place.name) : moved ? null : old.pin, onlyInView: !moved && old.onlyInView };
    let show = r.show ?? (r.refine && turn ? turn.show : "count");
    // The share that is detected says nothing once only one of the two is left.
    if (r.show === "status") next.detected = "";
    else if (show === "status" && r.part.detected) show = "count";
    // Likewise the split by stage, once one stage is chosen.
    if (r.show === "stage") next.stage = "";
    else if (show === "stage" && r.part.stage) show = "count";
    const twins = r.place?.kind === "Landmark" ? geo.landmarks.filter(([own]) => own === r.place!.name).length : 1;
    const by = r.show ? r.by : turn?.by ?? "street";
    const nextView = r.view ?? (r.refine && view !== "table" ? view : "incidents");
    const lost = r.unused.filter((w) => !r.others.includes(w));
    const note = [
      r.others.length > 0 && `One crime at a time: this covers only ${next.offence.toLowerCase()}.`,
      lost.length > 0 && `Left out of this answer: ${lost.map((w) => `“${w}”`).join(", ")}.`,
      twins > 1 && `There are ${twins} places called ${r.place!.name}. This is one of them.`,
      short && `The records only go back ${data.days} days.`,
    ].filter(Boolean).join(" ");
    const id = (turns.at(-1)?.id ?? 0) + 1;
    setTurns([...turns, { ...scope, id, question: question[0].toUpperCase() + question.slice(1), show, by, view: nextView, note }]);
    setAt(id);
    setWide(false);
    showRanking(show, by);
    apply({ ...scope, asked: true }, nextView);
    return true;
  }

  /** Opens a case or camera that an answer names. */
  const openName = (name: string) => {
    const incident = incidents.find((i) => i.caseNumber === name);
    const own = geo?.cameras.find((c) => c.id === name);
    if (incident) openCase(incident);
    else if (own) { if (view === "table") setView("incidents"); setSelection({ kind: "camera", camera: own }); setFocus(boxOf([own])); }
    else setNotice({ text: `${name} is not in the records.`, bad: true });
  };

  const goTo = (t: Turn) => { setAt(t.id); setWide(false); showRanking(t.show, t.by); apply({ ...t, asked: true }, t.view); closeDrawer(); };
  const startAgain = () => { setAt(null); setWide(false); apply({ filters: imported ? start : FIRST, pin: null, onlyInView: false }, "incidents"); setFocus(homeOf(imported)); };

  function showDataset(dataset: Dataset | null, first: FilterState) {
    setImported(dataset);
    setTalk(null);
    setFilters(first);
    setTurns([]);
    setAt(null);
    setSelection(null);
    setPin(null);
    setOnlyInView(false);
    setFocus(homeOf(dataset));
    page.current?.scrollTo({ top: 0 });
  }

  async function importFile(f: File) {
    try {
      const { dataset, notes } = datasetFromCsv(await f.text(), f.name);
      showDataset(dataset, { ...START, days: 0 });
      setNotice({ text: [`${n(dataset.incidents.length)} ${dataset.incidents.length === 1 ? "incident" : "incidents"} imported. The file stays in this browser.`, ...notes].join(" "), bad: false });
    } catch (e) {
      setNotice({ text: e instanceof Error ? e.message : "The file could not be read.", bad: true });
    }
  }

  const simulated = data?.simulated ?? false;
  const reportIncident = (i: Incident & LngLat, station?: string) => setDraft({ at: i, place: i, incident: i, station, simulated });
  const pinPlace = useMemo(() => (pin && geo ? geo.locator.locate(pin) : NOWHERE), [pin, geo]);
  const open = selection?.kind === "incidents" ? selection.open : null;
  const track = open ? trackOf(open) : null;
  const suspect = open && hasPoint(open) && track ? { incident: open, track } : null;
  const tracking = Boolean(suspect) && view !== "table";
  // A case opens by playing what happened from the start.
  const atRest = useMemo<Playback>(() => ({ mode: track && calm() ? "paused" : "playing", from: 0 }), [track]);
  const playback = open && replay?.id === open.id ? replay.playback : atRest;
  const step = open && reached?.id === open.id ? reached.step : 0;
  const seenBy = useMemo(() => track?.events.flatMap((e) => e.camera ?? []) ?? NO_IDS, [track]);
  const running = playback.mode === "playing";
  /** How far into the clip of its step the replay is. A step that is only being looked at plays over and over. */
  const secondNow = useCallback(() => (running ? second.current : null), [running]);
  const setPlayback = (next: Playback) => {
    if (!open) return;
    setReplay({ id: open.id, playback: next });
    if (view === "table") setView("incidents");
  };

  const suspects = useMemo(() => {
    const found: Suspect[] = [];
    for (const incident of shown) {
      if (found.length === TRACKED) break;
      if (incident.detected !== false || !hasPoint(incident)) continue;
      const own = trackOf(incident);
      if (own?.live.length) found.push({ incident, track: own });
    }
    return found;
  }, [shown, trackOf]);

  const ringed = useMemo<LngLat[]>(() => {
    if (!selection) return NO_POINTS;
    if (selection.kind === "station") return [selection.station];
    if (selection.kind === "camera") return [selection.camera];
    if (selection.open) return tracking ? NO_POINTS : [selection.open].filter(hasPoint);
    return selection.items.filter(hasPoint);
  }, [selection, tracking]);

  const camera = selection?.kind === "camera" ? selection.camera : null;
  const sightings = useMemo(() => (camera ? shown.flatMap((incident) => {
    const event = trackOf(incident)?.events.find((e) => e.camera === camera.id);
    return event ? [{ incident, event }] : [];
  }) : []), [camera, shown, trackOf]);

  const loading = !data && !error;
  const busiest = Math.max(0, ...stretchCounts.values());
  const where = [
    pin ? `within ${metres(pin.radius)} of ${pin.name || "the pin"}` : filters.street ? `on ${filters.street}` : filters.area && `in ${filters.area}`,
    !pin && onlyInView && "in the area on the map",
  ].filter(Boolean).join(" ") || (imported ? "in the imported file" : `in ${PLACE}`);
  const facts: Facts | null = stats && slice && { counted: stats.counted, filters, where, days: slice.days, change: stats.change, followed: suspects.filter((s) => stats.counted.includes(s.incident)).length };
  const reply = facts && answer(turn?.show ?? "count", turn?.by ?? "street", facts);
  const drifted = turn !== null && JSON.stringify([turn.filters, turn.pin, turn.onlyInView]) !== JSON.stringify([filters, pin, onlyInView]);
  const ramp = (colours: string[]) => ({ background: `linear-gradient(90deg, ${colours.join(", ")})` });

  /** Questions to offer: broad ones at first, then ones that narrow the last answer. */
  function ideasNow(): string[] {
    if (!data || !names.offences.length || open) return [];
    if (turn) {
      return [
        !filters.hours && "Only at night",
        turn.show !== "where" && "And where?",
        turn.show !== "when" && "And at what time?",
        !filters.detected && "Only undetected",
        filters.days !== 30 && data.days >= 30 && "Only the last 30 days",
      ].filter((v): v is string => Boolean(v)).slice(0, 3);
    }
    const offence = (pattern: RegExp, other: string) => (names.offences.find((o) => pattern.test(o)) ?? other).toLowerCase();
    return [`Where does ${offence(/^robbery/i, names.offences[0])} happen?`, `When is ${offence(/^theft/i, names.offences.at(-1)!)} most common?`, "What happened in the latest robbery?"];
  }

  // The one that backs up the answer comes first, then the one of about the same height, so that the pairs line up.
  const order = { day: ["day", "hours", "rank", "latest"], hours: ["hours", "day", "rank", "latest"], rank: ["rank", "latest", "day", "hours"], latest: ["latest", "rank", "day", "hours"] }[EVIDENCE[turn?.show ?? "count"]];
  const hasDetails = Boolean(selection || pin);
  const figures: Record<string, ReactNode> = stats ? {
    day: (
      <section key="day">
        <div className="section-head">
          <h2>By day</h2>
          <span className="legend">{GROUPS.map((g) => <span key={g.id}><i style={{ background: g.color }} />{g.label}</span>)}</span>
        </div>
        <DailyChart days={stats.days} asTable={asTable} />
      </section>
    ),
    rank: (
      <section key="rank">
        <Tabs value={ranking} onValueChange={(id) => setRanking(id as Field)}>
          <TabsList variant="line" className="-ml-1.5">{RANKINGS.map(({ field, title }) => <TabsTrigger key={field} value={field}>{title}</TabsTrigger>)}</TabsList>
          {RANKINGS.map(({ field, noun }) => (
            <TabsContent key={field} value={field}>
              <Ranks
                noun={noun}
                items={stats.ranked[field]}
                selected={filters[field]}
                onSelect={(name) => { if (field === "street" || field === "area") choose(field, name); else change({ [field]: name }); }}
                asTable={asTable}
              />
            </TabsContent>
          ))}
        </Tabs>
      </section>
    ),
    hours: (
      <section key="hours">
        <div className="section-head"><h2>By hour</h2></div>
        <HourGrid grid={stats.hours} asTable={asTable} />
      </section>
    ),
    latest: (
      <div key="latest">
        {stats.counted.length > 0 && <IncidentRows title="Latest" first={5} incidents={stats.counted} onOpen={openCase} />}
      </div>
    ),
  } : {};

  return (
    <Shell
      page="map"
      onAgain={startAgain}
      lists={<>
        {turns.length > 0 && (
          <section>
            <h2>Asked on the map</h2>
            <ul>
              {[...turns].reverse().map((t) => (
                <li key={t.id}><button type="button" className="side-item" title={t.question} aria-current={t.id === at || undefined} onClick={() => goTo(t)}><span className="truncate">{t.question}</span></button></li>
              ))}
            </ul>
          </section>
        )}
      </>}
    >
      <main ref={page} className={wide ? "page wide" : "page"} aria-busy={loading}>
        <input
          ref={file}
          type="file"
          accept=".csv,text/csv"
          hidden
          aria-label="Crime CSV file"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) { closeDrawer(); void importFile(f); }
            e.target.value = "";
          }}
        />
        <div className="page-in">
          <header className="page-head">
            <MenuButton />
            <h1 className="map-title">{turn ? turn.question : facts ? capital(`${facts.counted.length ? n(facts.counted.length) : "no"} ${crimeText(filters, facts.counted.length)}`) : PLACE}</h1>
          </header>

          <div className="reply" aria-live="polite">
            {!turn && filters.latest && !imported ? <p>The {filters.latest} newest crimes in the records. Pick a longer period above to see more.</p> : reply ? <p key={at ?? 0}>{turn && <strong>{reply.lead}</strong>} {reply.rest}{imported && ` Up to ${longDate(toDay(imported.through))}.`}</p> : loading ? <p><Spinner className="inline" /> Loading</p> : null}
            {turn?.note && <p className="muted">{turn.note}</p>}
            {!turn && !imported && !selection && !replay && (
              <ol className="how">
                <li>Click a crime on the map to replay it and follow the suspect from camera to camera.</li>
                <li>Click a camera to watch it live or up to 15 minutes back.</li>
                <li>Ask anything in the box below.</li>
              </ol>
            )}
            {drifted && <p className="muted">Filters changed. <button type="button" className="text-button" onClick={() => apply(turn, view)}><Undo2 /> Undo</button></p>}
          </div>

          <FilterBar
            filters={filters}
            ranked={stats?.ranked ?? null}
            stages={stats?.stages ?? null}
            counted={stats?.counted.length ?? 0}
            groupCounts={stats?.groupCounts ?? null}
            imported={Boolean(imported)}
            through={data ? longDate(toDay(data.through)) : ""}
            onlyInView={onlyInView}
            pinned={pin ? `${metres(pin.radius)} around ${pin.name || "pin"}` : ""}
            onChange={change}
            onPlace={choose}
            onOnlyInView={setOnlyInView}
            onUnpin={() => setPin(null)}
            onClear={() => apply({ filters: { ...start, days: filters.days, latest: filters.latest }, pin: null, onlyInView: false }, view)}
          />

          <div ref={stage} className={hasDetails ? "stage with-details" : "stage"}>
            <div className="map-card">
              <div className="map-layer" inert={view === "table"}>
                {geo && (
                  <CrimeMap
                    incidents={shown}
                    streets={geo.locator.data}
                    stretchCounts={stretchCounts}
                    stations={showStations ? geo.stations : NO_STATIONS}
                    cameras={showCameras ? geo.cameras : NO_CAMERAS}
                    seenBy={seenBy}
                    tracking={tracking}
                    tilted={tilted}
                    mode={view === "table" ? "incidents" : view}
                    selected={ringed}
                    pin={pin}
                    placing={placing}
                    wide={wide}
                    focus={focus}
                    onIncidents={(ids) => showIncidents(ids.flatMap((id) => byId.get(id) ?? []))}
                    onStretch={(index) => showIncidents(shown.filter((i) => i.stretch === index), geo.locator.data.streets[geo.locator.data.stretches[index][0]])}
                    onStation={showStation}
                    onCamera={showCamera}
                    onMap={setMap}
                    onPin={(point) => placePin(point)}
                    onBounds={setBounds}
                  />
                )}
                {map && !tracking && view === "incidents" && suspects.length > 0 && <LiveSuspects map={map} suspects={suspects} onOpen={(i) => showIncidents([i])} />}
              </div>
              {view === "table" && stats && (
                <IncidentTable key={JSON.stringify([filters, pin, imported?.sourceName])} incidents={stats.counted} openId={open?.id ?? null} onOpen={(i) => showIncidents([i])} onStation={{ known: stationNames, open: showStation }} />
              )}

              <div className="map-bar">
                <Segmented label="Show as" className="float-bar bg-background" options={VIEWS} value={view} onChange={(v) => { setView(v as View); setPlacing(false); }} />
                <div className="float-bar">
                  {view !== "table" && <>
                    <Tool label="Drop a pin" icon={<MapPin />} active={placing} onClick={() => setPlacing(!placing)} />
                    <Popover>
                      <PopoverTrigger asChild><Button variant="ghost" size="icon" className="rounded-full" aria-label="Layers and key" title="Layers and key"><Layers /></Button></PopoverTrigger>
                      <PopoverContent align="end">
                        <label className="choice"><Shield /><span>Police stations</span><Switch size="sm" checked={showStations} onCheckedChange={setShowStations} /></label>
                        <label className="choice"><Cctv /><span>Cameras</span><Switch size="sm" checked={showCameras} onCheckedChange={setShowCameras} /></label>
                        <label className="choice"><Box /><span>3D buildings</span><Switch size="sm" checked={tilted} onCheckedChange={setTilted} /></label>
                        <hr className="my-1.5" />
                        <PopoverClose asChild><button type="button" className="choice" onClick={() => setFocus(homeOf(imported))}><Scan /><span>{imported ? "Show every incident" : `Show all of ${PLACE}`}</span></button></PopoverClose>
                        <PopoverClose asChild><button type="button" className="choice" onClick={locateMe}><LocateFixed /><span>Go to my location</span></button></PopoverClose>
                        <hr className="my-1.5" />
                        <MapKey />
                      </PopoverContent>
                    </Popover>
                  </>}
                  <Tool label={wide ? "Back to the page" : "Larger map"} icon={wide ? <Minimize2 /> : <Maximize2 />} active={wide} onClick={() => setWide(!wide)} />
                </div>
              </div>

              {placing && <p className="map-hint" role="status">Click the map to place the pin</p>}
              {!tracking && shown.length > 0 && (view === "heatmap" || (view === "streets" && busiest > 0)) && (
                <p className="map-key num">
                  {view === "heatmap" && <span>Fewer<i style={ramp(HEAT_RAMP)} />More</span>}
                  {view === "streets" && <span>{busiest > 1 && 1}<i style={busiest > 1 ? ramp(STREET_RAMP) : { background: STREET_RAMP[2] }} />{busiest} per 200 m</span>}
                </p>
              )}
              {error && (
                <div className="map-message" role="alert">
                  <Empty>
                    <EmptyHeader><EmptyTitle>Incidents did not load</EmptyTitle><EmptyDescription>Check the connection and try again.</EmptyDescription></EmptyHeader>
                    <EmptyContent><Button onClick={() => { setError(false); setAttempt((a) => a + 1); }}>Try again</Button></EmptyContent>
                  </Empty>
                </div>
              )}
              {map && geo && suspect && tracking && (
                <TrackPlayer
                  key={suspect.incident.id}
                  map={map}
                  incident={suspect.incident}
                  track={suspect.track}
                  playback={playback}
                  step={step}
                  streetAt={(point) => placeName(point, geo)}
                  onPlayback={setPlayback}
                  onSecond={(s) => { second.current = s; }}
                  onStep={(index) => setReached({ id: suspect.incident.id, step: index })}
                />
              )}
            </div>

            {hasDetails && (
              <aside
                ref={details}
                className="details"
                aria-label="Details"
                onKeyDown={(e) => { if (e.key === "Escape") { if (selection) setSelection(null); else setPin(null); } }}
              >
                {selection?.kind === "incidents" && (
                  <div key={selection.key}>
                    <DetailHead
                      title={open ? open.offence : selection.title}
                      back={open && selection.items.length > 1 ? () => setSelection({ ...selection, open: null }) : selection.back && (() => setSelection(selection.back!))}
                      onClose={() => setSelection(null)}
                    >
                      {open && <>
                        <p className="mt-1 flex flex-wrap items-center gap-2">{when(open)} <Detected value={open.detected} />{stageOf(open) && <span className="text-muted-foreground">{stageOf(open)}</span>}</p>
                        {open.station && (
                          <p>
                            Assigned to{" "}
                            {stationNames.has(open.station)
                              ? <Button variant="link" className="h-auto p-0 font-medium text-foreground underline" onClick={() => showStation(open.station)}>{open.station} police station</Button>
                              : <b className="font-medium">{open.station}</b>}
                          </p>
                        )}
                        <p className="text-muted-foreground">{hasPoint(open) ? placeText(open) : "No coordinates recorded"}</p>
                        {view === "table" && hasPoint(open) && <div className="actions"><Button variant="outline" size="sm" className="rounded-full" onClick={() => { setView("incidents"); setFocus(boxOf([open])); }}><MapPin /> Show on map</Button></div>}
                      </>}
                    </DetailHead>
                    {open ? (
                      <>
                        {suspect && geo
                          ? <CaseReplay key={suspect.incident.id} incident={suspect.incident} track={suspect.track} cameras={geo.cameras} simulated={simulated} step={step} playback={playback} started={running || replay?.id === suspect.incident.id} onPlayback={setPlayback} secondNow={secondNow} />
                          : <section><p className="muted">No movement record for this incident.</p></section>}
                        <CaseSteps incident={open} />
                        {hasPoint(open) && geo && <NearestStations at={open} stations={geo.stations} onReport={(s) => reportIncident(open, s)} />}
                        <IncidentFacts incident={open} />
                      </>
                    ) : (
                      <IncidentRows incidents={selection.items} onOpen={(i) => setSelection({ ...selection, open: i })} />
                    )}
                  </div>
                )}
                {selection?.kind === "station" && (
                  <DetailHead title={`${selection.station.name} police station`} back={selection.back && (() => setSelection(selection.back!))} onClose={() => setSelection(null)}>
                    <dl className="facts mt-3">
                      {selection.station.phone && <><dt>Phone</dt><dd><a href={`tel:${selection.station.phone.replace(/\s/g, "")}`}>{selection.station.phone}</a></dd></>}
                      {selection.station.mobile && <><dt>Mobile</dt><dd><a href={`tel:${selection.station.mobile}`}>{selection.station.mobile}</a></dd></>}
                      <dt>Email</dt><dd>{selection.station.email ? <a href={`mailto:${selection.station.email}`}>{selection.station.email}</a> : "None that works in the official directory"}</dd>
                    </dl>
                    {selection.station.unverified && <p className="muted mt-2.5">This map position is not confirmed.</p>}
                    {names.stations.includes(selection.station.name) && (
                      <div className="actions"><Button variant="outline" size="sm" className="rounded-full" onClick={() => change({ station: selection.station.name })}><Funnel /> Show only its incidents</Button></div>
                    )}
                  </DetailHead>
                )}
                {selection?.kind === "station" && slice && (
                  <StationCases
                    key={selection.station.name}
                    incidents={slice.base.filter((i) => i.station === selection.station.name)}
                    period={filters.days ? `last ${slice.days} days` : "all dates"}
                    onOpen={(i) => openFromStation(i, selection)}
                  />
                )}
                {selection?.kind === "camera" && camera && geo && (
                  <div>
                    <DetailHead title={`Camera ${camera.id}`} back={selection.back && (() => setSelection(selection.back!))} onClose={() => setSelection(null)}>
                      <p className="mt-1">{placeName(camera, geo) || CITY}</p>
                      {simulated ? <CameraView key={camera.id} camera={camera} /> : <p className="muted mt-3">No video feed is connected.</p>}
                      <dl className="facts mt-3">
                        <dt>Source</dt>
                        <dd>{camera.osm ? <a className="link" href={`https://www.openstreetmap.org/${camera.osm}`} target="_blank" rel="noreferrer">Real, mapped on OpenStreetMap <ExternalLink className="inline size-3" /></a> : "Placeholder for this demo"}</dd>
                        {camera.type && <><dt>Type</dt><dd className="first-letter:uppercase">{camera.type}{camera.mount && `, on a ${camera.mount}`}{camera.indoor && ", indoors"}</dd></>}
                        {camera.operator && <><dt>Operator</dt><dd>{camera.operator}</dd></>}
                        {camera.bearing !== undefined && <><dt>Faces</dt><dd className="num">{camera.bearing}° from north</dd></>}
                        {camera.online !== undefined && <><dt>Status</dt><dd>{camera.online ? "Online" : "Offline"}</dd></>}
                        <dt>Coordinates</dt><dd><Coordinates at={camera} /></dd>
                      </dl>
                    </DetailHead>
                    <section>
                      <div className="section-head"><h3>Suspects seen on it</h3><span className="muted num">{sightings.length}{simulated && sightings.length > 0 && ", simulated"}</span></div>
                      {sightings.length ? (
                        <ol className="rows">
                          {sightings.slice(0, 20).map(({ incident, event }) => (
                            <li key={incident.id}>
                              <button type="button" onClick={() => { openCase(incident); setReplay({ id: incident.id, playback: { mode: "paused", from: event.minute } }); }}>
                                <span className="col-span-2">{incident.offence}<small>{shortDate(toDay(incident.date))}, {incident.street}</small></span>
                                <span className="num">{clockAt(incident.time, event.minute)}</span>
                              </button>
                            </li>
                          ))}
                        </ol>
                      ) : <p className="muted">None in the incidents shown.</p>}
                    </section>
                  </div>
                )}
                {!selection && pin && geo && stats && (
                  <div>
                    <DetailHead title={pin.name ? pin.name[0].toUpperCase() + pin.name.slice(1) : placeName(pin, geo) || "Dropped pin"} onClose={() => setPin(null)}>
                      <p className="mt-1">{pinPlace.ward && `Ward ${pinPlace.ward}, `}<Coordinates at={pin} /></p>
                      <div className="radius">
                        <span className="muted">Within</span>
                        <Segmented
                          label="Distance from the pin"
                          value={String(pin.radius)}
                          options={RADII.map((r) => ({ value: String(r), label: metres(r) }))}
                          onChange={(v) => { const next = { ...pin, radius: +v }; setPin(next); setFocus(pinBox(next)); }}
                        />
                      </div>
                    </DetailHead>
                    <NearestStations at={pin} stations={geo.stations} onReport={(station) => setDraft({ at: pin, place: pinPlace, incident: null, station, simulated: false })} />
                    {stats.counted.length > 0
                      ? <IncidentRows key={`${pin.lng},${pin.radius}`} title={`${n(stats.counted.length)} ${stats.counted.length === 1 ? "incident" : "incidents"} here`} first={8} incidents={stats.counted} onOpen={(i) => setSelection({ kind: "incidents", key: `pin${i.id}`, title: `Within ${metres(pin.radius)}`, items: stats.counted, open: i })} />
                      : <section><p className="muted">No incidents within {metres(pin.radius)}.</p></section>}
                  </div>
                )}
              </aside>
            )}
          </div>

          {stats && !wide && (
            <div className="evidence">
              <div className="figures-line">
                <Tool label="Figures as tables" icon={<Table2 />} active={asTable} onClick={() => setAsTable(!asTable)} />
              </div>
              {stats.unmapped > 0 && <p className="muted">{n(stats.unmapped)} without coordinates: counted here, but not on the map.</p>}
              <div className="evidence-grid">
                {order.map((id) => figures[id])}
              </div>
            </div>
          )}
        </div>

        <div className="dock">
          {notice && (
            <div className={notice.bad ? "notice bad" : "notice"} role={notice.bad ? "alert" : "status"}>
              <span>{notice.text}</span>
              <Button variant="ghost" size="icon-sm" aria-label="Dismiss" onClick={() => setNotice(null)}><X /></Button>
            </div>
          )}
          {talk && !notice && <AnswerPanel id={talk} onOpen={openName} onClose={() => setTalk(null)} />}
          <AskBox places={places} cases={names.cases} ideas={notice || talk ? [] : ideasNow()} disabled={!data} onAsk={ask} onPlace={find} onCase={(number) => { const i = incidents.find((x) => x.caseNumber === number); if (i) { setNotice(null); openCase(i); } }} onImport={() => file.current?.click()} />
          <p className="dock-note">
            {imported && <span className="dock-file">{imported.sourceName} <button type="button" className="text-button" onClick={() => { showDataset(null, FIRST); setNotice(null); }}>Back to sample data</button></span>}
            <span>Built by Team Rocket</span>
          </p>
        </div>
      </main>

      {draft && geo && <ReportDialog draft={draft} stations={geo.stations} onClose={() => setDraft(null)} />}
    </Shell>
  );
}
