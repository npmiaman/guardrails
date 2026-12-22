import type { Group } from "./types";

type Box = [west: number, south: number, east: number, north: number];

/** The neighbourhood this dashboard covers, and the area shown at first. */
export const PLACE = "Vidyavihar";
export const MAP_BOUNDS: Box = [72.8845, 19.0655, 72.9105, 19.0925];
/** Pins outside this are refused, because every police station on file is inside it. */
export const CITY = "Mumbai";
export const CITY_BOUNDS: Box = [72.775, 18.89, 72.985, 19.272];

/**
 * Open-source base map: OpenStreetMap data served by OpenFreeMap. `lib/basemap.ts` turns it black and white.
 * For operational use, host the tiles yourself and change this URL, so that no
 * outside server sees which areas are being viewed.
 */
export const MAP_STYLE =
  process.env.NEXT_PUBLIC_MAP_STYLE ?? "https://tiles.openfreemap.org/styles/positron";


export const RANGES = [7, 14, 30, 90] as const;
export const RADII = [100, 250, 500, 1000] as const;

export const GROUPS: { id: Group; label: string; color: string }[] = [
  { id: "people", label: "Against people", color: "#f47230" },
  { id: "property", label: "Property", color: "#257de0" },
  { id: "other", label: "Other", color: "#00b894" },
];

export const GROUP_COLOR = Object.fromEntries(GROUPS.map((g) => [g.id, g.color])) as Record<Group, string>;

/** Crime scenes, suspects and their trails. */
export const ALERT = "#d3141c";

/** Heatmap, few to many. Red alone, light to dark, because the base map has no colour. */
export const HEAT_RAMP = ["#ffc9c2", "#fb9287", "#ee4f48", "#c3161c", "#7c0a10"];

/** Street counts, few to many. */
export const STREET_RAMP = ["#f7a59c", "#ef7168", "#dc3a37", "#b0141a", "#6f080d"];
