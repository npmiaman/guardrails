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

Somebody who gets on a motorcycle: choose `vehicle` and go on from that camera. The system never switches by itself.

## Does it work?
Tested on real GPS journeys (Microsoft GeoLife, Beijing) over the real streets, with pretend cameras at random street points. Each
time somebody left one camera and reached another within 30 minutes, it had to name that other one. The settings were chosen on
one half of the people. This is the other half, run once:

| 10 cameras per km², like Vidyavihar | Losses | Right one first | In the first three | Time window right |
|---|---|---|---|---|
| **On foot**: nearest cameras | 401, 13 people | 39% | 62% | |
| today's watch list | | 18% | 57% | 52% |
| new, from one sighting | | 23% | 65% | 61% |
| new, direction known | | 38% | **72%** | 61% |
| **Bicycle**: nearest cameras | 450, 10 people | 29% | 44% | |
| today's watch list | | 11% | 42% | 71% |
| new, from one sighting | | 12% | 37% | 86% |
| new, direction known | | 24% | **52%** | 87% |
| **Vehicle**: nearest cameras | 450, 13 people | 17% | 41% | |
| today's watch list | | 11% | 38% | 76% |
| new, from one sighting | | 29% | 44% | 86% |
| new, direction known | | 38% | **49%** | 87% |

- **The direction they left in matters most.** Without it, cyclists were better predicted by simply taking the nearest cameras.
- With 3 cameras per km² the first three held the right one in 71% on foot (nearest: 41%), 35% by bicycle (31%) and 51% by
  vehicle (46%).
- The gain was larger on the tuning half (on foot 79% against 42%), so expect it to vary from group to group.
- **The chances are too confident**: "87%" was right in 76% of cases, and in 46% with few cameras. Use the order, not the number.

`python -I eval/get_journeys.py`, then `python eval/next_camera.py heldout 10`.

**What this does not show.** Beijing is not Mumbai. The journeys are ordinary ones, not of people who are running away or avoid
cameras. GPS stands in for the camera, so "seen" here means "came within 25 m". Journeys that no camera saw again within 30
minutes are not counted, so the chance of "gone" was not tested. A few dozen people made all the journeys, and they repeat their own ways.
