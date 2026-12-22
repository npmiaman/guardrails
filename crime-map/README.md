# Vidyavihar crime map

A police dashboard for Vidyavihar, Mumbai. It shows where crimes happened, where each suspect went, which
cameras are nearby, and which police station is closest.

**The incidents, suspects, movements, camera images and live positions are simulated.** No public source of street-level
crime records, suspect tracking or police camera feeds was found for Mumbai. The streets, police stations and
the [mapped cameras](#cameras) are real. Do not draw conclusions from the incidents.

```bash
npm install
npm run dev        # http://localhost:3000
npm test
npm run build
npm run cameras    # refresh the real cameras from OpenStreetMap
npm run demo       # start the engine for the camera demo
```

## What it does

- **Side panel:** on the left of every page, with links to the Crime map, Camera demo and Next camera. On the Crime map it also lists
  the latest suspects at large and your past questions, which are not saved. On a narrow screen, the button at the top opens it.
- **Chat:** "New chat" in the side panel. Ask in your own words and ask follow-ups. Past chats are listed in the side panel of every page,
  where they can be opened, renamed, deleted and, once there are eight, searched. See [Chat](#chat).
- **Question box:** at the bottom of the Crime map. Ask anything. There are two ways it answers:
  - Simple questions, such as "Where did robberies happen at night in the last 30 days?", set the filters, and the answer above the map is
    counted from the records. That is done by fixed word rules in the browser (`lib/ask.ts`, `lib/answer.ts`). The same goes for streets,
    neighbourhoods, landmarks, police stations, case numbers and camera ids. Stages are read too: "robberies under investigation",
    "thefts where the FIR is not registered", "cases in court", and "what stage are thefts at?" splits the count by stage. Plain "FIRs
    registered" still means every case, and "arrested" means detected, since every detected case had an arrest.
  - Everything else goes to Claude, and the answer appears above the box. It is saved with your chats. See [Chat](#chat).
    That includes questions the word rules would count wrongly, such as single dates ("yesterday"), "not" or "except",
    "safest" or "fewest", and two crimes or two places at once. With an imported file nothing goes to Claude, so those are
    refused with the reason.
- **Filters:** period, crime type, time, day, status, stage, neighbourhood and police station each have a menu above the map. "All filters"
  holds those together with offence, street and map area. The map and the figures below it follow them. Stage only shows for data that
  records stages, and a status that contradicts the chosen stage clears it.
- **Zoom:** pinch on the map, or use + and -. Two-finger scrolling moves the page until you click the map, and then zooms it.
- **Map tools:** icons on the map drop a pin, open the layers menu and make the map larger. The key to the marks is in the layers menu.
- **Incidents:** a red X marks each crime. Red dots are the latest suspects still at large, four at most, with a line from the X. Point at a crime to see what it is.
- **Replay:** open an incident and it plays from the start: the footage of each step at the side, and the suspect's way on the map. Drag the
  slider or click a step to see one again.
- **Footage:** each step of a case plays real CCTV of the same kind of crime, from a research dataset, see [Footage](#footage). A record
  with its own image shows that.
- **Map views:** each incident, where they gather, the count on each 200 m of street, or the same incidents as a table.
- **Cameras:** click one, or type its id in the question box, to see its view now or up to 15 minutes back, and the suspects seen on it.
  No real camera is connected: the view is real street footage from elsewhere, blurred.
- **Pin:** counts incidents around a point and lists the nearest police stations.

## Chat

The answers come from Claude, through the `claude` program on this computer. It must be installed and logged in, and it uses your Claude plan.
If it is installed somewhere unusual, set `CLAUDE_PATH` to the program.

- **What is sent to Anthropic:** the chat, the question box's questions that the word rules cannot answer, the incident records, counts of them and timelines. Because of that, chat refuses to work once
  `loadDataset` returns real records (`simulated: false`). Imported CSV files are never sent, so chat does not know about them, and the question box then answers simple questions only.
- **It can be wrong.** Totals are counted by code and handed to it, but it counts unusual combinations itself.
- **What happened, and how:** ask about a case or a camera. The code writes the timeline from the same movements the map draws
  (`lib/timeline.ts`), and Claude retells it. Case numbers and camera ids in an answer open on the map.
- **General questions** are answered from what the model knows, not from the records.
- **It can only write.** It has no tools, and cannot see the footage, change the map or contact anybody.
- **Past chats** are kept in this browser only, not encrypted. Clearing the browser's data deletes them.
- **Model:** `sonnet`. Set `CHAT_MODEL` to change it.

## Camera demo

Press **Camera demo** in the side panel, then drop 1 to 4 video clips on it, straight from a phone. Each clip is one
camera. [Guardrails](https://github.com/npmiaman/guardrails) finds the people and vehicles in them and follows somebody
from one camera to the next while you watch. Run `npm run demo` in a second terminal first, and wait for "Ready".

1. Drop the clips, or press **Choose files**. Put them in the order people walk past; the arrows change it. Name each camera.
2. **Filmed: one after another** is for one phone carried from spot to spot: each clip plays after the one before it.
   **At the same time** is for several phones recording at once: give each clip the second it starts at.
3. Press **Start**, click somebody inside a green box, then press **Play**. When another camera sees them, it follows them,
   or asks whether it is the same person.

- **No walking time to enter.** Where the clips were filmed is not known, so the engine does not expect any particular
  time between cameras (Guardrails' rule for cameras without a map distance). The match rests on how the person looks.
  Cameras that see the same spot at the same moment are not linked: somebody is followed when they leave one and later
  turn up at another.
- **Clips:** mp4, mov, m4v, avi, mkv or webm, up to 4 GB each. With ffmpeg installed they are turned upright and shrunk
  to at most 1920 pixels and 30 pictures a second, so 4K phone video plays at normal speed. They are kept in the
  temporary folder `guardrails-demo-clips` until the next clips or the next start.
- **It makes mistakes.** People are matched by their clothes, never by their face. Two people dressed alike can be
  mixed up, so check each match. Film only people who agreed to it, and do not present them as suspects.
- **Models:** YOLO11s finds people and vehicles, OSNet-AIN and a SigLIP2 vehicle model compare them. All three are published models.
  The tracking and the matching between cameras are Guardrails' own. Our own trained person model, 95.7% on the Market-1501
  benchmark, is not used: it has not been tested on video.
- **This computer only.** The engine has no login. The dashboard passes on only what this page and Next camera need (`lib/engine.ts`), and
  only for this computer. `npm run dev` itself can be reached from your network, so stop the engine after a demo.
- **Needs** the Guardrails folder and its Python, on a computer with an NVIDIA card. `scripts/demo.mjs` has the
  paths. Set `GUARDRAILS_DIR` or `GUARDRAILS_PYTHON` to change them.

## Next camera

Says which cameras to watch after somebody was lost, and when. It also needs `npm run demo`. Click the camera that saw them last.

- **Learning:** "This trip was real, learn from it" keeps the cameras, the seconds, the direction and the way of travelling in
  `demo/trips.json`. No names, dates or pictures. Press it for real trips only. Delete the file and restart the engine to forget them.
- **Witness words:** "Fill in with Claude" sends the typed sentence to Anthropic through the `claude` program on this computer, which
  must be logged in. Nothing else is sent. Check what it filled in. It uses your Claude plan.
- **How good:** on real journeys in Beijing, with earlier trips to learn from, the watch list held the right camera in 93% of cases
  on foot (usually 5 cameras long), 88% by bicycle (16) and 94% by car (11). On the first day, without trips, the lists are longer.
  With few cameras in an area it is less sure: 86% on foot, 58% by bicycle, 94% by car.

## Using real records

**Try a file first.** Press the paperclip in the question box and choose a CSV file.
The file is read in the browser and is never uploaded. It needs a header row with `date`, `type`, `latitude`
and `longitude`. It can also have `time`, `description`, `address`, `place`, `police station`, `detected` and `FIR no`. Each incident is matched to its nearest
street from its coordinates, so precise coordinates give precise streets.

**Connect a live system.** Rewrite `loadDataset` in `lib/source.ts` to return your records with
`simulated: false`. That allows reports on those incidents to be emailed.

**Real movements.** Give an incident a `track` (see `lib/track.ts`) with its positions, events and minutes.
Without one, the app says there is no movement record. The live position is a demonstration that moves along a
real road; connect a tracking feed in `components/TrackPlayer.tsx` to replace it.

**Real images.** Give a track event an `image` address and it is shown with that step.

`lib/groups.ts` decides which offences count as against people, property or other. `lib/config.ts` holds the
neighbourhood, colours and base map address. `lib/basemap.ts` turns the base map black and white.
`public/geo/vidyavihar.json` holds the roads and landmarks used for routes, the question box and Next camera.

## Cameras

`public/geo/cameras.json` holds two kinds:

- **Mapped cameras** are real, and drawn black on the Crime map. Volunteers recorded them on OpenStreetMap: 213 across Mumbai, 20 of them in the
  Vidyavihar area. Each links to its record.
  Most of those 20 are around Lokmanya Tilak Terminus and three are at the Ghatkopar end; central Vidyavihar has none
  mapped. The list is incomplete, and does not say whether a camera works. No official police list is public.
- **Placeholder cameras** are invented, one every few streets, only in Vidyavihar. The Crime map
  draws them white, and shows most of them only when you zoom in. The Next camera map does not tell the two kinds apart.
  Their directions and online status are invented too. Replace them with the police list, using the same fields.

## Footage

**All of it is real video, and none of it is of the case or the place it is shown for.** Nothing is drawn or animated. The incidents
themselves are still made up (see [Using real records](#using-real-records)), because no public source gives Mumbai's crimes one by one.

- **Cases** play real CCTV from the UCF-Crime research dataset, picked by the kind of crime: a theft plays a real theft or shoplifting,
  a house-breaking a real burglary, a robbery or snatching a real robbery, rioting real vandalism or a fight. The steps at the scene show
  the crime where the dataset marks it, later steps what the same camera recorded next, and "Suspect detained" a real arrest. Heads are
  blurred. Killings, shootings, explosions and abuse are left out, so murder and extortion cases have no footage.
- **Camera views** loop real street footage from the MEVA research dataset (a car park, a bus station and a hospital entrance in the
  United States), with every person and vehicle blurred.
- **Each video says on it** where it comes from and that it is not this incident or place. Where nothing fits, the page says "No footage".

The videos are not stored in this project. Make them once with Guardrails' Python (its `.venv` has OpenCV and Ultralytics), after its
`eval/get_meva.py` has fetched MEVA and with its UCF-Crime lists in `data/crime/ucf_meta`:

```
<guardrails>/.venv/Scripts/python scripts/make_footage.py <guardrails>/data/meva
<guardrails>/.venv/Scripts/python scripts/make_crime_footage.py <guardrails>
```

The first blurs the four MEVA clips, using the MEVA annotations and the Guardrails detector (`weights/yolo11s.pt`). The second downloads
29 of UCF-Crime's test videos (about 480 MB, into `.footage-src/`), cuts each to the crime and up to 25 seconds after it, and blurs heads.
Both write to `public/footage/`, which git ignores. Without it every step says "No footage".

Credits: MEVA, Kitware Inc. and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). UCF-Crime, W. Sultani, C. Chen and
M. Shah, "Real-world Anomaly Detection in Surveillance Videos", CVPR 2018, for research use.

The six newest sample incidents are daytime thefts and house-breakings, so the first screen opens on cases with footage. Each took the
offence, time and outcome of an older one of that kind, so every count stays the same.

Each sample case also has invented investigation stages (`lib/stages.ts`): FIR not registered, FIR registered, under investigation,
suspect identified, accused arrested, charge-sheet filed, trial in court, or closed as undetected. They follow the outcome: a detected
case had its suspect identified and arrested the same day, as its replay shows; only an undetected one can still wait for its FIR.
Click a station to see its incidents counted by stage. Imported CSVs have no stages, so they show detected or undetected only.

## Sending a report

Click an incident, or drop a pin, and press Report beside a station. The app prepares the text and opens it
in your email program, or copies it. **It never sends anything itself.** Email is switched off for simulated
incidents so that a false report cannot reach a real station.

- Stations are ranked by straight-line distance. The nearest one may not have jurisdiction.
- Park Site station is missing because no reliable position was found.
- These positions are not confirmed, and the app says so: Aarey, Agripada, Bhandup, Chembur, Deonar,
  Ghatkopar, Goregaon, Kurla, M.R.A. Marg, Matunga, Navghar, Vile Parle, Wadala.
- M.I.D.C. and R.A.K. Marg have no working email address in the official directory, so they are phone only.
- Check the contacts in `public/geo/stations.json` before relying on them.

## Before operational use

- **There is no sign-in.** Anyone who can reach the site can see everything, including `/api/incidents`.
  Put it behind your department's sign-in before connecting real records.
- **Host the map tiles yourself.** The public tile server can see which areas are being viewed. Set
  `NEXT_PUBLIC_MAP_STYLE` to your own style URL.
- **Sexual offences are left out of the sample** because a point on a map can identify a victim. Decide how
  to handle them before importing real records.
- **Read the map as reports, not as risk.** Areas with more patrols or more reporting show more incidents.

## Sources

- Map, streets, buildings, landmarks and mapped cameras: © OpenStreetMap contributors (ODbL), through [OpenFreeMap](https://openfreemap.org),
  drawn with [MapLibre GL JS](https://github.com/maplibre/maplibre-gl-js).
- Ward boundaries: [DataMeet](https://github.com/datameet/Municipal_Spatial_Data), CC BY-SA 2.5 India, simplified.
- Station contacts: [Mumbai Police](https://mumbaipolice.gov.in), retrieved 21 December 2026.
- Interface: [shadcn/ui](https://ui.shadcn.com), [Recharts](https://recharts.org) and [Lucide](https://lucide.dev).
  shadcn studio's timeline component 05, from [21st.dev](https://21st.dev), is still in the project
  (`components/ui/shadcn-studio-timeline-component-05.tsx`) but is no longer used.
- Video: MEVA, Kitware Inc. and IARPA, CC BY 4.0. UCF-Crime, Sultani, Chen and Shah, CVPR 2018, for research use. See [Footage](#footage).

This project is not affiliated with Mumbai Police or the Brihanmumbai Municipal Corporation.
