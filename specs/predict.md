# Where will they show up again?

When somebody leaves the cameras' view, `guardrails/predict.py` names the cameras to watch next, each with a chance and a time
window, and the streets where they may be now. It asks the same question again after every new sighting.

It only tells the operator where to look. It follows nobody, and it does not change how the system links people: that would need
film with streets to test on.

## How it works
1. **Streets.** The map is a graph of street points. `Roads(lines, sizes)` takes OpenStreetMap ways. Without sizes, everybody
   may use every street.
2. **Routes.** From the last camera every street is followed by the shortest way (drivers: the quickest, never on footpaths). Each
   spot that can be reached is a possible destination, and so gives one route. Near ones are likelier than far ones. It looks
   3 usual trip lengths far (bicycle 2.4 km). Where cameras are few (the 60th nearest is more than 2.2 km away) it looks up to
   twice as far, or the next camera is often beyond the end of every route.
3. **Direction.** Routes that start in the direction they left in count more. It comes from a witness, or from the last two cameras.
4. **First camera on the route.** That is where they show up next. A camera misses 15% of the people who pass, so the ones
   behind it get a share too. A camera that is offline is passed over.
5. **Time.** Walking 1.4 m/s, bicycle 4, vehicle 8, each with a wide spread. With two sightings the average speed between them
   counts for half. A speed that does not fit is not used.
6. **Nothing seen yet.** A camera that should have shown them by now loses weight. The ones further on gain, and so does the
   chance that they stopped, went indoors or slipped past.

7. **Where others went.** `Past` holds trips a human confirmed: from, to, seconds, direction and the camera before. Give it to
   `expect`. Never teach it automatic links: mistakes would then confirm themselves. It also works without any.
8. **The order.** 20 signals for every camera that could be next, such as the map's answer, the trips there, in the same direction,
   from the same camera before, the way back, distance and turn. `next_camera.json` says how much each counts, for each way of
   travelling. `eval/train_next.py` learned that from half of the people.
9. **The watch list.** `watch` says how many cameras from the top to watch: as many as it took to hold the right one in 92% of the
   tuning cases. A few people move in their own way, so that is worked out again on 200 random draws of the tuning people and a
   high answer (the 80th of 100) is kept. It is short when others all went one way, long when little is known.

Somebody who gets on a motorcycle: choose `vehicle` and go on from that camera. The system never switches by itself.

## Does it work?
Tested on real GPS journeys (Microsoft GeoLife, Beijing) over the real streets, with pretend cameras at random street points. Each
time somebody left one camera and reached another within 30 minutes, it had to name that other one. Everything was learned and
chosen on one half of the people. This is the other half. Earlier trips are always those of other people.

| About 450 cameras, 10 per km² like Vidyavihar (after the wider search) | Losses | Nearest cameras, first 3 | First 3 | First 10 | On the watch list | Its usual length |
|---|---|---|---|---|---|---|
| On foot, with earlier trips | 401, 13 people | 62% | 80% | 94% | **94%** | 8 |
| first day, none yet | | | 78% | 94% | 94% | 9 |
| Bicycle, with earlier trips | 450, 10 people | 44% | 69% | 85% | **94%** | 39 |
| first day | | | 63% | 80% | 94% | 48 |
| Car or taxi, with earlier trips | 450, 11 people | 38% | 84% | 95% | **95%** | 12 |
| first day | | | 73% | 91% | 96% | 21 |
| Bus, with earlier trips | 450, 11 people | 44% | 82% | 94% | **97%** | 14 |
| first day | | | 77% | 93% | 98% | 20 |

- **The lists got longer to reach 90% for everybody.** Before the random draws, the list held it in 93% on foot (5 cameras), 88% by
  bicycle (16), 94% by car (11) and 97% by bus (15). Bicycles now need about twice as many cameras watched.
- **With 3 cameras per km² bicycles are still not good enough.** The routes ended at 2.4 km, and at 3 per km² the next camera was
  often further: on the tuning people the right one was among the cameras looked at in 89% of bicycle losses. Now it looks up to
  twice as far where cameras are few, and the weights are learned at 10 and at 3 per km² together. Watch list holds the right camera,
  held out with earlier trips, tuning first day and with trips together (usual length in brackets):

  | 3 per km² | Tuning people, left out in turn: before | after | Held out: before | after |
  |---|---|---|---|---|
  | On foot | 91% (4) | 93% (5) | 86% | **91%** (5) |
  | Bicycle | 77% (8) | 89% (19) | 60% | **66%** (31; first day 70%) |
  | Car or taxi | 89% (9) | 96% (18) | 95% | **96%** (11) |
  | Bus | 88% (7) | 94% (14) | 89% | **93%** (13) |

  On the tuning people, looking further alone gave 84% for bicycles, and learning at 3 per km² too 81%. For the held-out
  bicycles the right camera is among the ones looked at in only 70% of losses even now (on foot, car, bus 99%), so the list cannot
  do better than that: 8 people; why their next camera is still not reached was not measured. The first 15 did not change (65%), so
  the gain is cameras that were not looked at before, at the price of longer lists.
- **At 10 per km² it held the right camera as often as before** (the table above, signals collected again with the wider search),
  but bicycle lists got longer: usually 39 cameras with earlier trips (was 29), 48 on the first day (was 42). On foot 8 (was 6);
  car 12 (13) and bus 14 (18) got shorter. Before: 94%, 93%, 95%, 98% with earlier trips.
- The weights were learned on tuning signals at 10 per km² collected before the wider search; there it changes only where the 60th
  nearest camera is beyond 2.2 km, about 1 camera in 10. The tuning columns above come from weights learned without each fifth of the
  people, but with the earlier watch-list shares. The 3 per km² rule was shaped on few distinct tuning trips: the misses were
  nearly all 3.1 to 3.5 km along the streets.
- One list in ten is much longer at 10 per km²: 14 on foot, 37 to 69 otherwise.
- This half of the people had been used three times before to test earlier versions, so it is no longer quite unseen. The random
  draws were added after it showed 88% for bicycles; they look only at the tuning people. The versions before
  had 72%, 52%, 44% and 57% in the first three (map and direction), then 71%, 58%, 73% and 67% (with trips simply counted).
- The first three alone do not reach 90%. People choose where they go, and near a crossing several cameras are equally likely.
- Tried and left out, because they gave 2 points or less or made it worse: trusting the direction more or less, preferring to go
  straight on, several ways to each place, popular streets, and one-way streets. Boosted trees did 1 to 3 points better than these
  weights for some, but need another package.

`python -I eval/get_journeys.py`, then `python eval/train_next.py collect tune`, `collect tune 3`, `fit`, `collect heldout` and `test heldout`.
`eval/next_camera.py` compares the simpler methods.

## Fresh test
The held-out half had been used five times, so the code and weights above were run once on people nobody had used.
- **Who.** No unused labelled journeys were left: `get_journeys.py` takes every GeoLife person with `labels.txt` (no dates or
  people left out), and they all fall in one half by their number. What it drops is outside the 7 by 7 km box (no streets there),
  train, subway and plane, or shorter than 20 points. So these are the 113 GeoLife people who never wrote down how they travelled;
  91 of them came into the box. Same box, streets, cameras (seeds 0 to 2), 15 s cut and 30 minute limit.
- **How they travelled** was guessed by a rule written down before any result was seen (`eval/fresh_journeys.py`): median speed
  over 31 points under 2 m/s on foot, 2 to 6 bicycle, above 8 vehicle, 6 to 8 dropped; cut where the guess changes; a run is kept
  with 20 points or more and a 95th percentile speed under 3 m/s on foot, under 8 by bicycle. Car and bus cannot be told apart.
  On the labelled people's labelled journeys (`fresh_journeys.py geolife.zip check`, run after the test) the points guessed on
  foot were 69% on foot, 16% bicycle, 15% car or bus; guessed bicycle 77% bicycle, 12% on foot, 11% car or bus; guessed vehicle
  91% car or bus. Of the points kept, only 55% of car and 41% of bus came out as vehicle: the rest, slow traffic and stops, was called on
  foot or bicycle. So the "on foot" and "bicycle" rows hold some slow vehicles, and the vehicle row holds only fast stretches.
- Earlier trips are those of other fresh people with the same guess. There are more of them than in the held-out half (about 40
  people a mode, not 10), so "with earlier trips" had more to go on; the first day is the fairer comparison.

| Fresh people, 10 per km² | Losses | First 3 | First 10 | On the watch list | Its usual length | Held out had |
|---|---|---|---|---|---|---|
| On foot, with earlier trips | 450, 52 people | 85% | 95% | **93%** | 8 | 94% (8) |
| first day | | 83% | 95% | 96% | 10 | 94% (9) |
| Bicycle, with earlier trips | 450, 38 people | 76% | 91% | **96%** | 25 | 94% (39) |
| first day | | 70% | 88% | 98% | 44 | 94% (48) |
| Vehicle, with earlier trips | 450, 41 people | 94% | 98% | **97%** | 3 | car 95% (12), bus 97% (14) |
| first day | | 82% | 95% | 97% | 22 | car 96% (21), bus 98% (20) |

| 3 per km² | Losses | First 3 | First 10 | On the watch list | Its usual length | Held out had |
|---|---|---|---|---|---|---|
| On foot, with earlier trips | 313, 39 people | 93% | 99% | **98%** | 4 | 91% (5) |
| first day | | 93% | 99% | 98% | 6 | 91% (6) |
| Bicycle, with earlier trips | 450, 35 people | 73% | 89% | **97%** | 22 | 66% (31) |
| first day | | 70% | 90% | 99% | 30 | 70% (33) |
| Vehicle, with earlier trips | 450, 42 people | 93% | 97% | **97%** | 2 | car 96% (11), bus 93% (13) |
| first day | | 82% | 92% | 95% | 12 | car 98% (16), bus 94% (14) |

- **This set looks easier than the held-out half**: the first 3 already hold it more often (at 10 per km² 85%, 76%, 94% against
  80%, 69%, 84% for car and 82% for bus; at 3 per km² bicycles 73% against 37%). Why was not measured. It shows no fall on unseen
  people, not that anything got better.
- **The watch list held the right camera in 93 to 99%**, as on the held-out half, and bicycles at 3 per km² did much better
  (97%, not 66%). Do not read that as fixed: the bicycles here are guessed from speed, so they are steady 2 to 6 m/s runs, cut
  wherever the speed changes, while the held-out ones are whole labelled rides. Why the held-out cyclists do worse is still not known.
- Vehicle runs also end at every long stop, and the vehicle lists with earlier trips are very short (2 or 3 cameras): the trips
  of others nearly always named the next camera, probably because fast stretches keep to a few main roads (not measured).
- Whether any unlabelled person is also one of the labelled ones under another number is not known.

`python -I eval/fresh_journeys.py geolife.zip`, then `python eval/fresh_test.py collect`, `collect 3`, `test` and `test 3`.

## What a witness said
`guardrails/witness.py` turns words into the way of travelling, the direction and how long ago. **Off unless something calls it.** It
runs the `claude` program on this computer, logged in by you, with no tools, no connectors and no saved conversation. The words go to
Anthropic; pictures, cases, camera names and positions do not. "Towards the station" becomes a direction here, from the places given.
The answer only fills in fields, and the operator checks them. Tried on 7 invented sentences, one of them in Hindi and English mixed:
all fields that were said came out right. A sentence that told it what to fill in was obeyed, which is why the operator checks. That is a try, not a test. When others use the system too, it needs an API key of its own.

**What this does not show.** Beijing is not Mumbai. The journeys are ordinary ones, not of people who are running away or avoid
cameras. GPS stands in for the camera, so "seen" here means "came within 25 m". Journeys that no camera saw again within 30
minutes are not counted, so the chance of "gone" was not tested. A few dozen people made all the journeys, and they repeat their own ways.
