"""
Landmark tracks
===============
What a hypothesis remembers about each mapped landmark besides where it is: how
often it was seen, whether it has been missing, which others are certainly not
the same landmark. Map managers decide from this what to merge and what to drop.
"""
# src/slamkit/estimation/tracks.py

from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace

from slamkit.core.ids import LandmarkId

__all__ = [
    "LandmarkTrack",
    "LandmarkTracks",
]


@dataclass(frozen=True, slots=True)
class LandmarkTrack:
    """The sighting history of one landmark. Times are update counts."""

    added: int
    last_seen: int
    seen_in: int = 0
    """The updates it was seen in: bit ``n`` is set for update ``n``. A count would
    not do, because two landmarks that are merged may share updates. One integer
    takes a kilobyte for 8000 updates, and is quick to copy and to unite."""
    misses: int = 0
    """How often it should have been seen, but was not, since it last was."""
    confirmed: bool = True
    rivals: frozenset[LandmarkId] = frozenset()
    """Landmarks that one sensor saw at the same time as this one. A sensor sees
    each landmark once, so none of them is this landmark under another id."""

    @property
    def sightings(self) -> int:
        """In how many updates it was seen (once per update, however many sensors saw it)."""
        return self.seen_in.bit_count()


class LandmarkTracks:
    """The tracks of a map, and the clock they are measured by.

    Tracks are immutable, so copying the collection for a forked hypothesis is a
    shallow dictionary copy.
    """

    def __init__(self, provisional: bool = False) -> None:
        self._provisional = provisional
        self._now = 0
        self._tracks: dict[LandmarkId, LandmarkTrack] = {}

    @property
    def now(self) -> int:
        """The number of updates so far."""
        return self._now

    def __getitem__(self, landmark_id: LandmarkId) -> LandmarkTrack:
        return self._tracks[landmark_id]

    @property
    def provisional(self) -> frozenset[LandmarkId]:
        """The landmarks that are not confirmed."""
        return frozenset(
            lid for lid, track in self._tracks.items() if not track.confirmed
        )

    def copy(self) -> LandmarkTracks:
        twin = LandmarkTracks(self._provisional)
        twin._now = self._now
        twin._tracks = dict(self._tracks)
        return twin

    def start(self, landmark_id: LandmarkId) -> None:
        """Follow a landmark that a sighting has just put into the map. It counts as
        added in the update under way, which ``advance`` is about to complete."""
        update = self._now + 1
        self._tracks[landmark_id] = LandmarkTrack(
            update, update, confirmed=not self._provisional
        )

    def start_known(self, landmark_id: LandmarkId) -> None:
        """Follow a landmark that was in the map from the outset."""
        self._tracks[landmark_id] = LandmarkTrack(self._now, self._now)

    def advance(self, scans: Iterable[Collection[LandmarkId]]) -> None:
        """Count one update, in which each sensor saw the landmarks of one scan."""
        self._now += 1
        seen: dict[LandmarkId, frozenset[LandmarkId]] = {}
        for scan in scans:
            together = frozenset(scan)
            for landmark_id in together:
                seen[landmark_id] = seen.get(landmark_id, frozenset()) | together
        for landmark_id, together in seen.items():
            track = self._tracks[landmark_id]
            self._tracks[landmark_id] = replace(
                track,
                last_seen=self._now,
                seen_in=track.seen_in | 1 << self._now,
                misses=0,
                rivals=track.rivals | (together - {landmark_id}),
            )

    def miss(self, landmark_id: LandmarkId) -> None:
        track = self._tracks[landmark_id]
        self._tracks[landmark_id] = replace(track, misses=track.misses + 1)

    def confirm(self, landmark_id: LandmarkId) -> None:
        self._tracks[landmark_id] = replace(self._tracks[landmark_id], confirmed=True)

    def forget(self, landmark_id: LandmarkId) -> None:
        del self._tracks[landmark_id]
        self._replace_rival(landmark_id, frozenset())

    def merge(self, kept: LandmarkId, absorbed: LandmarkId) -> None:
        """Join two histories. Whatever was not one of them is not their union."""
        a, b = self._tracks[kept], self._tracks.pop(absorbed)
        self._tracks[kept] = LandmarkTrack(
            added=min(a.added, b.added),
            last_seen=max(a.last_seen, b.last_seen),
            seen_in=a.seen_in | b.seen_in,
            misses=min(a.misses, b.misses),
            confirmed=a.confirmed or b.confirmed,
            rivals=(a.rivals | b.rivals) - {kept, absorbed},
        )
        self._replace_rival(absorbed, frozenset({kept}))

    def _replace_rival(
        self, landmark_id: LandmarkId, substitute: frozenset[LandmarkId]
    ) -> None:
        for lid, track in self._tracks.items():
            if landmark_id in track.rivals:
                self._tracks[lid] = replace(
                    track, rivals=track.rivals - {landmark_id} | substitute
                )
