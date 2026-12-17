"""View readiness by the protocol's own rule, with the inputs of the chunk-delivery metrics.

The view is the disc of the latest NetworkChunkPublisherUpdate. A position in it is delivered when its chunk has
arrived, or, under client-side generation, as soon as an update covers it unless an update listed it as server-built.
Updates list server-built positions incrementally, so a position once listed stays listed. A position enters the view
with the first update that covers it, and a chunk held leaves with the view: the client is taken to have dropped it.
"""

from dataclasses import dataclass, field

CHUNK_BLOCKS = 16
INNER_RING_CHUNKS = 4

type ChunkPos = tuple[int, int]


def disc(centre: ChunkPos, radius: int) -> set[ChunkPos]:
    cx, cz = centre
    return {
        (cx + dx, cz + dz)
        for dx in range(-radius, radius + 1)
        for dz in range(-radius, radius + 1)
        if dx * dx + dz * dz <= radius * radius
    }


@dataclass
class View:
    """One player's view; every method takes the time of the event it records."""

    csg: bool
    since: float
    area: set[ChunkPos] = field(default_factory=set)
    inner: set[ChunkPos] = field(default_factory=set)
    listed: set[ChunkPos] = field(default_factory=set)
    entered: dict[ChunkPos, float] = field(default_factory=dict)
    waiting: set[ChunkPos] = field(default_factory=set)
    held: set[ChunkPos] = field(default_factory=set)
    seen: set[ChunkPos] = field(default_factory=set)
    chunks: int = 0
    unique: int = 0
    fill_seconds: float = 0.0
    inner_fill_seconds: float = 0.0
    latencies: list[float] = field(default_factory=list)
    expired: int = 0
    unlisted: int = 0

    @property
    def fill(self) -> float:
        return 1 - len(self.waiting) / len(self.area) if self.area else 0.0

    @property
    def inner_fill(self) -> float:
        return 1 - len(self.waiting & self.inner) / len(self.inner) if self.inner else 0.0

    @property
    def ready(self) -> bool:
        return bool(self.area) and not self.waiting

    def advance(self, now: float) -> None:
        elapsed = now - self.since
        self.fill_seconds += elapsed * self.fill
        self.inner_fill_seconds += elapsed * self.inner_fill
        self.since = now

    def update(self, now: float, position: tuple[int, int], radius: int, listed: set[ChunkPos]) -> None:
        """A publisher update at block (x, z) `position` with `radius` in blocks."""
        self.advance(now)
        centre = (position[0] // CHUNK_BLOCKS, position[1] // CHUNK_BLOCKS)
        area = disc(centre, radius // CHUNK_BLOCKS)
        self.listed |= listed
        left = self.area - area
        self.expired += len(self.waiting & left)
        if self.csg:
            self.unlisted += len((left & self.held) - self.listed)
        self.held -= left
        self.entered = {p: self.entered.get(p, now) for p in area}
        self.waiting = {p for p in area if p not in self.held and (not self.csg or p in self.listed)}
        self.area = area
        self.inner = disc(centre, INNER_RING_CHUNKS)

    def chunk(self, pos: ChunkPos) -> None:
        """A LevelChunk for `pos` arrived, complete or not."""
        self.chunks += 1
        if pos not in self.seen:
            self.seen.add(pos)
            self.unique += 1

    def deliver(self, now: float, pos: ChunkPos) -> None:
        """The chunk at `pos` is complete: its LevelChunk and every sub-chunk it asked for arrived."""
        self.advance(now)
        self.held.add(pos)
        if pos in self.waiting:
            self.waiting.remove(pos)
            self.latencies.append(now - self.entered[pos])

    def take(self, now: float) -> dict[str, object]:
        """The interval since the last take: fill integrals, latencies and counts; then start the next."""
        self.advance(now)
        interval = {
            "fill_s": self.fill_seconds,
            "inner_fill_s": self.inner_fill_seconds,
            "latencies": self.latencies,
            "expired": self.expired,
            "unlisted": self.unlisted,
            "unique": self.unique,
            "chunks": self.chunks,
        }
        self.fill_seconds = self.inner_fill_seconds = 0.0
        self.latencies = []
        self.expired = self.unlisted = self.unique = self.chunks = 0
        return interval
