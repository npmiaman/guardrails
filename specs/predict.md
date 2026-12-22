# Where will they show up again?

When somebody leaves the cameras' view, `guardrails/predict.py` names the cameras to watch next, each with a chance and a time
window, and the streets where they may be now. It asks the same question again after every new sighting.

It only tells the operator where to look. It follows nobody, and it does not change how the system links people: that would need
film with streets to test on.

## How it works
1. **Streets.** The map is a graph of street points. `Roads(lines, sizes)` takes OpenStreetMap ways. Without sizes, everybody
   may use every street.
2. **Routes.** From the last camera every street is followed by the shortest way (drivers: the quickest, never on footpaths). Each
   spot that can be reached is a possible destination, and so gives one route. Near ones are likelier than far ones.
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

| About 450 cameras, 10 per km² like Vidyavihar | Losses | Nearest cameras, first 3 | First 3 | First 10 | On the watch list | Its usual length |
|---|---|---|---|---|---|---|
| On foot, with earlier trips | 401, 13 people | 62% | 80% | 95% | **94%** | 6 |
| first day, none yet | | | 79% | 95% | 93% | 7 |
| Bicycle, with earlier trips | 450, 10 people | 44% | 69% | 84% | **93%** | 29 |
| first day | | | 63% | 81% | 92% | 42 |
| Car or taxi, with earlier trips | 450, 11 people | 38% | 85% | 95% | **95%** | 13 |
| first day | | | 76% | 91% | 96% | 30 |
| Bus, with earlier trips | 450, 11 people | 44% | 83% | 94% | **98%** | 18 |
| first day | | | 78% | 93% | 98% | 30 |

- **The lists got longer to reach 90% for everybody.** Before the random draws, the list held it in 93% on foot (5 cameras), 88% by
  bicycle (16), 94% by car (11) and 97% by bus (15). Bicycles now need about twice as many cameras watched.
- **With 3 cameras per km² it is not good enough**: the list held the right one in 86% of cases on foot (70 losses), 60% by bicycle,
  95% by car and 89% by bus. A longer list does not help there: for bicycles the right camera is often not among the ones looked at.
  It was fitted at 10 per km².
- One list in ten is much longer: 12 on foot, 42 to 54 otherwise.
- This half of the people had been used three times before to test earlier versions, so it is no longer quite unseen. The random
  draws were added after it showed 88% for bicycles; they look only at the tuning people. The versions before
  had 72%, 52%, 44% and 57% in the first three (map and direction), then 71%, 58%, 73% and 67% (with trips simply counted).
- The first three alone do not reach 90%. People choose where they go, and near a crossing several cameras are equally likely.
- Tried and left out, because they gave 2 points or less or made it worse: trusting the direction more or less, preferring to go
  straight on, several ways to each place, popular streets, and one-way streets. Boosted trees did 1 to 3 points better than these
  weights for some, but need another package.

`python -I eval/get_journeys.py`, then `python eval/train_next.py collect tune`, `fit`, `collect heldout` and `test heldout`.
`eval/next_camera.py` compares the simpler methods.

## What a witness said
`guardrails/witness.py` turns words into the way of travelling, the direction and how long ago. **Off unless something calls it.** It
runs the `claude` program on this computer, logged in by you, with no tools, no connectors and no saved conversation. The words go to
Anthropic; pictures, cases, camera names and positions do not. "Towards the station" becomes a direction here, from the places given.
The answer only fills in fields, and the operator checks them. Tried on 7 invented sentences, one of them in Hindi and English mixed:
all fields that were said came out right. A sentence that told it what to fill in was obeyed, which is why the operator checks. That is a try, not a test. When others use the system too, it needs an API key of its own.

**What this does not show.** Beijing is not Mumbai. The journeys are ordinary ones, not of people who are running away or avoid
cameras. GPS stands in for the camera, so "seen" here means "came within 25 m". Journeys that no camera saw again within 30
minutes are not counted, so the chance of "gone" was not tested. A few dozen people made all the journeys, and they repeat their own ways.
