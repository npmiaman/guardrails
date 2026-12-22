# Mesh: following a case between cameras

Code: `guardrails/mesh.py`. Tests: `tests/test_mesh.py`, `tests/test_site.py`.

## When it is used
Calibrated cameras already share track numbers, so a case continues there without a decision. The mesh
decides when the person comes back under a new number, or appears in a camera that is uncalibrated or
elsewhere.

## Deciding
Cameras are linked to their nearest neighbours by location. Each new track in reach gets a weight:

- **Look:** how much likelier this similarity is for the same person than for a stranger. Half comes from the original mark,
  which is fixed once the marked track is 5 s old (a first glimpse is a poor likeness), and half from the latest sighting. So a case cannot drift onto someone else unnoticed.
  The numbers that turn similarity into evidence are in `guardrails/calibration.json`, the only copy.
- **Place or time:** with calibrated cameras, whether they are where the target could have walked to.
  Otherwise, whether the travel time fits, against how often strangers appear at that camera.

Weights compete with each other and with "not seen again yet". A share of `auto` (0.9) or more is
followed. Smaller ones go on a shortlist for the operator. A case with no sighting for 600 s is lost.

Travel times start from a walking or driving speed and are updated only by sightings a human
confirmed. Cameras that are offline are not expected to show anyone.

## Rules the code must keep
1. One track belongs to at most one open case. Marking someone already followed returns that case.
2. "Wrong" removes that sighting and all later ones, and is remembered. For a shared track it applies
   to every calibrated camera.
3. Closed and lost cases never reopen, and free their tracks.
4. The first sighting is the operator's mark and cannot be rejected; close the case instead.

## Known limits
- Between separate cameras, look alone is weak, so most reappearances need the operator. See the
  Market-1501 row in [evaluation.md](evaluation.md).
- Vehicle look calibration is a guess until it is measured.
- The stated probability is not reliable on video: see "Is 90% really 90%?" in [evaluation.md](evaluation.md).
