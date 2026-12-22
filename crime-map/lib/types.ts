import type { Step } from "./stages";
import type { Track } from "./track";

export type Group = "people" | "property" | "other";

/** One incident as a data source gives it. Every source is converted to this shape. */
export type Report = {
  id: string;
  caseNumber: string;
  offence: string;
  detail: string;
  group: Group;
  /** Local date, YYYY-MM-DD. */
  date: string;
  /** Local time, HH:MM. Null when the source gives no time. */
  time: string | null;
  lat: number | null;
  lng: number | null;
  /** Address as the source words it. Empty when it gives none. */
  address: string;
  /** Kind of premises, for example "Street" or "Apartment". */
  place: string;
  /** Police station that recorded it. */
  station: string;
  /** Whether the case is detected (solved). Null when the source does not say. */
  detected: boolean | null;
  /** How the case has moved along, oldest first. Only the sample has these for now. */
  steps?: Step[];
  /** Where the suspect went, when the source knows. */
  track?: Track;
};

/** Where a point falls, worked out from the street map. */
export type Place = {
  /** Street within its neighbourhood, for example "Hill Road, Bandra West". Empty when none is close. */
  street: string;
  /** Index of the roughly 200 m stretch of that street. */
  stretch: number | null;
  area: string;
  ward: string;
};

export type Incident = Report & Place;

export type Dataset = {
  incidents: Report[];
  /** Last complete day in the data, YYYY-MM-DD. */
  through: string;
  /** Days covered, counting back from `through`. */
  days: number;
  sourceName: string;
  /** True when the incidents are made up. The app then says so on screen and never emails them. */
  simulated: boolean;
};
