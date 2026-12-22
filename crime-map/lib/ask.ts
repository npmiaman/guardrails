import { PLACE } from "./config.ts";
import { TIMES, WEEKEND, WORKDAYS, plain, type Field, type FilterState } from "./filters.ts";
import { solved, type Stage } from "./stages.ts";
import type { Group } from "./types.ts";

/*
 * Reads a plain question into filters, a place and the kind of answer wanted.
 * These are word rules, not a language model: they run in the browser, always
 * read the same words the same way, and report the words they could not use.
 */

export type Found = { kind: "Street" | "Neighbourhood" | "Police station" | "Landmark"; name: string };
export type Show = "count" | "where" | "when" | "trend" | "what" | "status" | "stage" | "suspects" | "list";
/** `stages` is false when the records have no investigation stages. */
export type Vocabulary = { places: Found[]; offences: string[]; cases: string[]; stages?: boolean };
export type Reading = {
  /** Only the filters the question names. */
  part: Partial<FilterState>;
  place: Found | null;
  /** Null when the question only names what to count. */
  show: Show | null;
  /** What "where" ranks. */
  by: Field;
  view: "incidents" | "heatmap" | "streets" | "table" | null;
  caseNumber: string | null;
  /** Narrows the question before it instead of starting again. */
  refine: boolean;
  unused: string[];
  /** Offences named after the first. Only one can be counted at a time. */
  others: string[];
  /** Why it will not answer, when part of the question would change the numbers and the filters cannot do it. */
  cannot: string | null;
  understood: boolean;
};

const STOP = new Set(`a an the of in on at by to for from with and or is are was were be been do does did done has have had it its this that these those them they there here
 i me my we us our you your can could would should will show give tell find get see look please what which who whose how many much number total any all every each some
 happen happens happened happening occur occurred take takes place taken place crime crimes incident incidents case cases record records report reports reported recorded
 near nearby around close next beside inside within between during after before recent recently over about into through up down out only just also but now same
 most more less than common often usually still today's police station stations area areas street streets road roads neighbourhood neighbourhoods map mapped view
 time times hour hours week weeks month months happening currently if so vs versus against people person fir firs registered lodged accused complaint complaints ${plain(PLACE)} mumbai`.split(/\s+/));

/** Too common in place names to point at one place. */
const GENERIC = new Set("hospital school bank park garden temple mandir market college church clinic lane marg nagar colony ground home court centre center mosque masjid shop shops highway east west north south link campus university library nursing medical store stores bus train truck metro office post state health care railway flyover children child table open general central new old big city".split(" "));
/** What people call a street, and what the map calls it. */
const SHORT: [RegExp, string][] = [
  [/\bm ?g road\b/, "mahatma gandhi road"], [/\blbs( marg| road)?\b/, "lal bahadur shastri marg"], [/\bsclr\b/, "santa cruz chembur link road"],
  [/\bvidya ?vihar (east|west)\b/, "vidya vihar $1"], [/\bvidya vihar\b(?! (east|west)\b)/, "vidyavihar"], [/\beeh\b/, "eastern express highway"], [/\bltt\b/, "lokmanya tilak terminus"],
];

/** Everyday words for an offence, matched to whatever the records call it. */
const OFFENCES: [RegExp, RegExp][] = [
  [/\btwo ?wheeler (thefts?|stealing)\b|\bstolen two ?wheelers?\b/, /vehicle theft/i],
  [/\battempt(s|ed)?( to| at)? murders?\b/, /attempt.*murder/i],
  [/\b(motor )?(vehicle|car|bike|motorcycle|motorbike|scooter|auto)s? (theft|stealing)s?\b|\bstolen (motor )?(vehicle|car|bike|motorcycle|motorbike|scooter)s?\b|\b(vehicle|car|bike|motorcycle|motorbike|scooter)s?( (was|were|got))? stolen\b|\b(theft|thefts|stealing) of (a |the )?(vehicle|car|bike|motorcycle|motorbike|scooter)s?\b/, /vehicle theft/i],
  [/\bchain ?snatch(ing|ings|ed)?\b/, /chain/i],
  [/\b(house ?break(ing|ings|in|ins)?|house break ins?|break ins?|burglar(y|ies)|hbts?)\b/, /house.?break|burglar/i],
  [/\bsnatch(ing|ings|ed|es)?\b/, /^snatch/i],
  [/\b(dacoit(y|ies)|gang robber(y|ies))\b/, /dacoit/i],
  [/\b(robber(y|ies)|robbed|mugg(ing|ings|ed))\b/, /robber/i],
  [/\bextort(ion|ions|ed)?\b/, /extort/i],
  [/\briot(s|ing|ed)?\b/, /riot/i],
  [/\b(murder(s|ed)?|homicides?|killings?|killed)\b/, /^(murder|homicide)/i],
  [/\b(thefts?|stolen|stealing|steal)\b/, /^theft/i],
];
const GROUP_WORDS: [RegExp, Group][] = [[/\b(violent|violence|against people|against persons?)\b/, "people"], [/\bproperty\b/, "property"]];
/** Words for where a case stands. Plain "FIRs registered" means every case, so only "just registered" picks that stage. */
const STAGE_WORDS: [RegExp, Stage][] = [
  [/\b(firs? (is |was |were |has |have |had )?(been )?not (yet )?(registered|filed|lodged)|no firs?( (yet|registered|filed|lodged))?|without (an? )?firs?|(not |un)registered|preliminary enquir(y|ies)|(awaiting|pending) (an? )?firs?)\b/, "FIR not registered"],
  [/\b(closed (as )?undetected|undetected (and )?closed|a summary (cases?|reports?|filed)|closed without (an? )?arrests?)\b/, "Closed, undetected"],
  [/\b((awaiting|pending|waiting for|before)( an?| the)? charge ?sheets?|(at|in) the arrest stage)\b/, "Accused arrested"],
  [/\b(charge ?sheets?( ((is|are|was|were|has been|have been) )?(filed|submitted))?|charge ?sheeted)\b/, "Charge-sheet filed"],
  [/\b((in|at|before|reached|gone to|went to) (the )?courts?|(on|under|undergoing|facing|in|at) trials?|trials?( in court)?|court cases?|sub judice)\b/, "Trial in court"],
  [/\b(suspects? ((is|are|was|were|has been|have been) )?(identified|named|known|traced|found)|(identified|named|known) suspects?|with (a |the |known )?suspects?( (identified|named|known|traced|found))?)\b/, "Suspect identified"],
  [/\b((under|being|in|pending) investigation|being investigated|investigation (pending|on ?going|in progress|underway|under way))\b/, "Under investigation"],
  [/\b((just|only|newly|freshly) registered|(at|in) the fir stage)\b/, "FIR registered"],
];
const DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
const SHOWS: [RegExp, Show, Field?][] = [
  [/\b(where|when|what) (was|is) (the )?(last|latest|newest|most recent)\b|^ (the )?last $/, "list"],
  [/\b(suspects?|at large|on the run|who is wanted|most wanted|wanted (men|man|people|persons?))\b/, "suspects"],
  [/\b((what|which) stages?|stages?|by stage|stage ?wise|how far along|progress|investigation status|status of (the )?(investigations?|cases?))\b/, "stage"],
  [/\b(detection rate|(share|percentage|percent|proportion|how many|how much)( (?!not\b|never\b|\w+nt\b)\w+){0,6} (solved|detected|cleared|arrested)|(share|percentage|percent|proportion)( \w+){0,6} (unsolved|undetected|uncleared))\b/, "status"],
  [/\b(which|what|worst|busiest|most common) (police )?stations?\b/, "where", "station"],
  [/\b(which|what|worst|busiest|most common) (areas?|neighbourhoods?|neighborhoods?|parts?)\b/, "where", "area"],
  [/\b(where|hot ?spots?|(which|what|worst|busiest|most common) (streets?|roads?|lanes?))\b/, "where", "street"],
  [/\b(when|what times?|(which|what|worst|busiest|most common) (hours?|days?|times?)|time of day)\b/, "when"],
  [/\b(trends?|trending|compare[ds]?|comparison|rising|falling|increas(e|es|ed|ing)|decreas(e|es|ed|ing)|going up|going down|changed?|more or less|per day|by day)\b/, "trend"],
  [/\b((which|what) (kinds?|types?|offences?|crimes?)( of)?|most common)\b/, "what"],
  [/\b(latest|newest|most recent|list)\b/, "list"],
  [/\b(how many|number of|count|total|incidents?|crimes?|cases?)\b/, "count"],
];

/** Whether two words differ by one letter: missing, extra, wrong, or swapped with the next. */
function nearly(a: string, b: string): boolean {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  const [x, y] = [a.slice(i), b.slice(i)];
  return x.slice(1) === y.slice(1) || x.slice(1) === y || x === y.slice(1) || (x[0] === y[1] && x[1] === y[0] && x.slice(2) === y.slice(2));
}
const SPELLING = "theft thefts robbery robberies burglary burglaries murder murders snatching snatchings extortion rioting dacoity dacoities stolen".split(" ");

/** Crimes people ask about that these records may not hold. */
const OTHER_CRIMES = /\b(rapes?|kidnap\w*|abduct\w*|assaults?|frauds?|scams?|cheating|forgery|cyber ?crimes?|drugs?|narcotics|dowry|molest\w*|harass\w*|eve teasing|arson|stabbings?|shootings?|pick ?pocket\w*|vandalism|trespass\w*|accidents?|suicides?|gambling)\b/;
const MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december";
/** Parts of a question that change the answer, but that no filter can hold. */
const CANNOT: [RegExp, string][] = [
  [new RegExp(`\\b(yesterday|today|last night|(last|this|next|previous|past) (weekend|${"monday|tuesday|wednesday|thursday|friday|saturday|sunday"})|\\w+ ago|(in|since|during|until|till|before|after|of|from|\\d+(st|nd|rd|th)?) (${MONTHS})|(${MONTHS}) \\d+|(19|20)\\d\\d|since \\w+)\\b`), "Single dates are not possible yet. Ask for a period, such as the last 7 days."],
  [/\bhow many( \w+){0,2} (police|stations?|cameras?|officers?|streets?|roads?|areas?|neighbou?rhoods?)( are there| exist)?\b(?! (station|police))/, "Only incidents can be counted here."],
  [/\b(safest|safer|safe|least|fewest|lowest|quietest|rarest|less common)\b/, "It can only look for where or when there is most. Ask it that way round."],
  [/\b(not|never|non|except|excluding|without|outside|other than|apart from|neither|arent|isnt|wasnt|werent|dont|didnt)\b/, "Leaving something out is not possible yet. Ask for what you want to see instead."],
];
const NUMBERS: Record<string, string> = { one: "1", two: "2", three: "3", four: "4", five: "5", six: "6", seven: "7", eight: "8", nine: "9", ten: "10", twelve: "12", "couple of": "2" };

const clock = (hour: string, half?: string) => { const h = +hour; return half ? (h % 12) + (half === "pm" ? 12 : 0) : h; };

export function readQuestion(question: string, vocabulary: Vocabulary): Reading {
  const { places, offences, cases } = vocabulary;
  const part: Partial<FilterState> = {};
  const unused: string[] = [];
  const typed = question.trim().toLowerCase();
  const caseNumber = cases.find((c) => c.length > 3 && ` ${plain(typed)} `.includes(` ${plain(c)} `)) ?? null;

  let text = ` ${typed.replace(/(\d)\s*(a|p)\.?m\b\.?/g, "$1 $2m")} `;
  /** Uses up a phrase, so that what is left at the end was not understood. */
  const take = (pattern: RegExp) => { const m = text.match(pattern); if (m) text = text.replace(pattern, " "); return m; };

  // Clock times come first, while the colons are still there.
  text = text.replace(/\b(after|before|and|to|until|till|between|from) midnight\b/g, "$1 12 am").replace(/\b(after|before|and|to|until|till|between|from|at|around) noon\b/g, "$1 12 pm")
    .replace(/\b(\d{1,2}) (at night|in the evening|in the afternoon)\b/g, (_, h, part) => `${h} ${part === "at night" && +h < 6 ? "am" : "pm"}`).replace(/\b(\d{1,2}) in the morning\b/g, "$1 am");
  const T = "(\\d{1,2})(?::(\\d{2}))? ?(am|pm)?";
  const span = text.match(new RegExp(`\\b(?:between |from )?${T} ?(?:and|to|until|till|-) ?${T}\\b`));
  const edge = text.match(new RegExp(`\\b(after|before|at|around) ${T}\\b`));
  if (span && /:|am|pm/.test(span[0])) {
    const [said, h1, m1, half1, h2, m2, half2] = span;
    let from = clock(h1, half1 ?? half2), to = clock(h2, half2 ?? half1);
    // "Between 10 and 2 am": the half that was not said is the one that makes the range run forwards.
    if (from >= to && half1 && !half2) to = (to + 12) % 24;
    else if (from >= to && half2 && !half1) from = (from + 12) % 24;
    // Only whole hours can be kept, so a part of an hour is widened to all of it, and reported.
    if (+(m2 ?? 0)) to += 1;
    if (from < 24 && to <= 24 && from !== to) {
      part.hours = [from, to % 24];
      if (+(m1 ?? 0)) unused.push(`${h1}:${m1}`);
      if (+(m2 ?? 0)) unused.push(`${h2}:${m2}`);
    } else unused.push(said.trim());
    text = text.replace(said, " ");
  } else if (edge && /:|am|pm/.test(edge[0])) {
    const [said, side, h, m, half] = edge;
    const hour = clock(h, half);
    // "After 9 pm" means that night, so it runs on until the morning.
    if (hour < 24 && (hour || side !== "before")) part.hours = side === "before" ? [0, hour] : side !== "after" ? [hour, hour + 1] : [hour, hour >= 17 || !hour ? 5 : 24];
    if (!part.hours || +(m ?? 0)) unused.push(said.trim());
    text = text.replace(said, " ");
  }

  text = ` ${plain(text)} `.replace(/\bon (mon|tues?|wed|thu|thurs?|fri|sat|sun)\b/g, (_, d) => `on ${DAYS.find((day) => day.startsWith(d))}`);
  for (const [short, long] of SHORT) text = text.replace(short, long);
  const whole = text;
  const follows = /^ (and|only|just|also|now|but|same|what about|how about)\b/.test(text) || /\b(of|in) (those|these|them)\b|\bthere $/.test(text);
  const short = text.trim().split(" ").length <= 3 && !/\b(crimes?|incidents?|cases?)\b/.test(text);

  text = text.replace(new RegExp(`\\b(${Object.keys(NUMBERS).join("|")})(?= (hour|day|week|month)s?\\b)`, "g"), (w) => NUMBERS[w]);
  const LAST = "(?:(?:last|past|previous|recent) )?";
  const period = text.includes(" ago ") ? null : take(new RegExp(`\\b${LAST}(\\d+) (hour|day|week|month)s?\\b`));
  if (period && +period[1]) part.days = Math.ceil(+period[1] * { hour: 1 / 24, day: 1, week: 7, month: 30 }[period[2]]!);
  else if (take(/\b(last|past|this|previous) week\b/)) part.days = 7;
  else if (take(/\b((last|past|this|previous) )?fortnight\b/)) part.days = 14;
  else if (take(/\b(last|past|this|previous) month\b/)) part.days = 30;
  else if (take(/\b(last|past|this|previous) (year|quarter)\b|\ball time\b/)) part.days = 365;

  // Before anything else is used up, because these depend on the words around them.
  if (take(/\bday and night\b/)) part.hours = null;
  else if (take(/\b(during the day|day ?time|by day)\b/)) part.hours = [5, 21];
  const NAMES = DAYS.join("|");
  const run = take(new RegExp(`\\b(${NAMES})s? (?:to|through|till|until) (${NAMES})s?\\b|\\b(?:between|from) (${NAMES})s? and (${NAMES})s?\\b`));
  if (run) {
    const [from, to] = [DAYS.indexOf(run[1] ?? run[3]), DAYS.indexOf(run[2] ?? run[4])];
    part.weekdays = Array.from({ length: ((to - from + 7) % 7) + 1 }, (_, i) => (from + i) % 7).sort((a, b) => a - b);
  }

  // The longest name wins, so "Ghatkopar West" is not read as "Ghatkopar".
  let place: Found | null = null;
  const known = [...places, ...places.filter((p) => p.kind === "Street").map((p): Found => ({ kind: "Street", name: p.name.split(", ")[0] }))]
    .map((p) => ({ place: p, key: plain(p.name) }))
    .filter(({ key }) => key.length > 3 && key !== plain(PLACE))
    .sort((a, b) => b.key.length - a.key.length);
  const said = known.filter(({ key }) => text.includes(` ${key} `));
  // The neighbourhood's own name says nothing, but its railway station is one spot in it.
  const railway = places.find((p) => p.kind === "Landmark" && plain(p.name) === plain(PLACE));
  if (railway && take(new RegExp(`\\b${plain(PLACE)} (railway |train )?station\\b`))) place = railway;
  else if (said.length) {
    const { key } = said[0];
    const same = said.filter((s) => s.key === key).map((s) => s.place);
    const force = new RegExp(` ${key} (police )?station `).test(text);
    // "In Ghatkopar" is a part of town. Without a neighbourhood of that name, its police station comes closest, not one spot in it.
    const within = new RegExp(` in (the )?${key} `).test(text);
    const order: Found["kind"][] = force ? ["Police station", "Landmark", "Neighbourhood", "Street"] : within ? ["Neighbourhood", "Street", "Police station", "Landmark"] : ["Neighbourhood", "Street", "Landmark", "Police station"];
    place = same.sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind))[0];
    text = text.replace(` ${key} `, " ");
  }

  // Places are out of the way by now, so a word this close to a crime is that crime, misspelt.
  text = text.replace(/[a-z]{5,}/g, (w) => (SPELLING.includes(w) || STOP.has(w) ? w : SPELLING.find((s) => nearly(w, s)) ?? w));
  const others: string[] = [];
  for (const [words, name] of OFFENCES) {
    const offence = offences.find((o) => name.test(o));
    if (!offence) continue;
    const m = take(words);
    if (!m) continue;
    if (part.offence) { unused.push(m[0].trim()); others.push(m[0].trim()); } else part.offence = offence;
  }
  for (const offence of offences) {
    if (!text.includes(` ${plain(offence)} `)) continue;
    text = text.replace(` ${plain(offence)} `, " ");
    if (part.offence) { unused.push(offence.toLowerCase()); others.push(offence.toLowerCase()); } else part.offence = offence;
  }
  for (const [words, group] of GROUP_WORDS) if (take(words)) part.groups = [...(part.groups ?? []), group];

  // An offence belongs to one group already, so a group on top of it cannot narrow it.
  if (part.offence && part.groups) { unused.push(part.groups.includes("people") ? "violent" : "property"); delete part.groups; }

  text = text.replace(/ +/g, " ");
  // Stages first, as several of them hold words that mean something else alone, such as "not", "suspect" or "undetected".
  for (const [words, stage] of STAGE_WORDS) {
    const m = take(words);
    if (!m) continue;
    if (part.stage) unused.push(m[0].trim()); else part.stage = stage;
  }
  // The status is read before "cases" is used up. A question about the share of solved cases is not a filter.
  if (!SHOWS.some(([words, kind]) => kind === "status" && words.test(text))) {
    if (take(/\b((not|never|arent|isnt|wasnt|werent)( yet| been| still)* (solved|detected|cleared)|undetected|unsolved|uncleared|pending|open (cases?|crimes?|incidents?)|(cases?|crimes?|incidents?)( are| is)?( still)? open|still open|(not|never)( yet| been)* (arrested|caught)|no ?(one|body) (was |has been )?(arrested|caught)|no arrests?|without (an? )?arrests?)\b/)) part.detected = "no";
    else if (take(/\b(detected|solved|cleared|closed (cases?|crimes?|incidents?)|((accused|suspects?|culprits?|thie(f|ves)) )?((was|were|been|got|has been|have been) )?(arrested|caught|nabbed)|arrests?( made)?)\b/)) part.detected = "yes";
  }
  const cannot = CANNOT.find(([words]) => words.test(text))?.[1] ?? null;
  let show: Show | null = null;
  let by: Field = "street";
  for (const [words, kind, field] of SHOWS) {
    const m = text.match(words);
    if (!m) continue;
    // The first kind of answer named is the one given; a second one is left alone and reported below.
    if (show === null) { show = kind; by = field ?? by; text = text.replace(words, " "); } else if (kind === "count") text = text.replace(words, " ");
  }
  if (show === "suspects") part.detected = "no";
  // A stage says whether the case is solved, so a status that says otherwise gives way to it.
  if (part.stage && part.detected && solved(part.stage) !== (part.detected === "yes")) delete part.detected;

  const parts = TIMES.map(({ label }) => Boolean(take(new RegExp(`\\b(${label.toLowerCase()}(s|time)?${label === "Night" ? "|tonight|midnight" : ""})\\b`))));
  const first = parts.findIndex((said, i) => said && !parts.at(i - 1));
  if (part.hours === undefined && first >= 0) {
    // Neighbouring parts of the day join up. One further away cannot be added.
    let last = first;
    while (parts[(last + 1) % 4] && (last + 1) % 4 !== first) last++;
    part.hours = [TIMES[first].hours[0], TIMES[last % 4].hours[1]];
    parts.forEach((said, i) => { if (said && (i - first + 4) % 4 > last - first) unused.push(TIMES[i].label.toLowerCase()); });
  }
  const named = DAYS.flatMap((d, i) => (take(new RegExp(`\\b${d}s?\\b`)) ? [i] : []));
  if (take(/\bweekends?\b/)) named.push(...WEEKEND);
  if (take(/\b(weekdays?|working days?)\b/)) named.push(...WORKDAYS);
  if (named.length) part.weekdays = [...new Set([...(part.weekdays ?? []), ...named])].sort((a, b) => a - b);

  const view = take(/\bheat ?maps?\b/) ? "heatmap" as const : take(/\btables?\b/) ? "table" as const : show === "where" && by === "street" ? "streets" as const : null;

  let left = text.split(" ").filter((w) => w && !STOP.has(w));
  // Part of a name will do, but only where a place belongs, "around Somaiya", or when nothing else was typed.
  const only = !show && !Object.keys(part).length && left.join(" ") === text.trim();
  const placed = left.length > 0 && new RegExp(`\\b(near|nearby|at|in|on|around|beside|by|to) (the )?${left[0]}\\b`).test(whole);
  if (!place && (only || placed) && left.some((w) => w.length > 3 && !GENERIC.has(w))) {
    const near = known.filter(({ key }) => left.every((w) => ` ${key} `.includes(` ${w} `))).sort((a, b) => a.key.length - b.key.length)[0];
    if (near) { place = near.place; left = []; }
  }
  unused.push(...left);

  // A crime the records do not hold must not come back as a count of everything.
  const missing = part.offence ? null : left.length > 0 && (text.match(OTHER_CRIMES) ?? OFFENCES.map(([words]) => text.match(words)).find(Boolean));
  const why = cannot
    ?? ((part.stage || show === "stage") && vocabulary.stages === false ? "These records have no investigation stages. Ask whether cases are detected instead." : null)
    ?? (missing ? `These records have nothing called “${missing[0].trim()}”.` : null);
  // "At night?" or "in Tilak Nagar" on its own adds to the question before it.
  const refine = follows || (short && !part.offence && !part.groups && (!place || /^ (in|on|near|at|around) /.test(whole)));
  // "Good morning" names a time of day and nothing to count.
  const greeting = !show && !place && !follows && unused.length > 0 && Object.keys(part).every((k) => k === "hours" || k === "weekdays");
  const understood = !greeting && Boolean(caseNumber || place || show || view || Object.keys(part).length);
  return { part, place, show, by, view, caseNumber, refine, unused: understood ? unused : [], others, cannot: why, understood };
}
