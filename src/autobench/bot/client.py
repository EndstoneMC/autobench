"""One flying bot: joins over NetherNet, flies its path at 20 Hz and accounts for its view."""

import asyncio
import math
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from types import ModuleType
from typing import Any

import bedrock_protocol as bp
import nethernet

from autobench.bot.flight import Flight, look, yaw
from autobench.bot.framer import Framer
from autobench.bot.login import Login
from autobench.bot.view import CHUNK_BLOCKS, View
from autobench.model import Scenario

TICK_SECONDS = 0.05
EYE_HEIGHT = 1.62
OVERWORLD_SUB_CHUNKS = range(-4, 20)
# BDS holds a teleported player for the input that acknowledges the teleport and the next one.
TELEPORT_HOLD_TICKS = 2
PLACE_XZ = CHUNK_BLOCKS // 2
# MoveActorAbsoluteData's header bit for an actor on the ground.
ON_GROUND = 1


class Refused(Exception):
    """The server refused the login by its play status."""


class Violation(Exception):
    """The server rejected a packet the bot sent."""


class Stage(StrEnum):
    START = "start"
    CONNECT = "connect"
    LOGIN = "login"
    SPAWN = "spawn"
    PLACE = "place"
    HOVER = "hover"
    FLY = "fly"


type Emit = Callable[..., None]


async def every(seconds: float, action: Callable[[], Awaitable[None]], lags: list[float]) -> None:
    """Run `action` every `seconds`; record how late the loop wakes for each run in `lags`."""
    loop = asyncio.get_running_loop()
    due = loop.time()
    while True:
        due += seconds
        await asyncio.sleep(due - loop.time())
        lags.append(loop.time() - due)
        await action()


@dataclass(frozen=True)
class Setup:
    """What every bot of a fleet shares: the server, its codec, the world, the fixture and where events go."""

    target: str
    codec: ModuleType
    version: str
    seed: int
    view_distance: int
    scenario: Scenario
    mobs: int
    emit: Emit
    lags: list[float]
    placed: set[int]
    landed: set[int]
    strays: set[int]


class Bot:
    def __init__(self, index: int, setup: Setup, flight: Flight | None) -> None:
        self.index = index
        self.setup = setup
        self.packets = {packet.__name__: packet for packet in setup.codec.packets.values()}
        self.input_data = self.packets["PlayerAuthInputPacket"].InputData
        self.handlers: dict[int, tuple[type, Callable[[Any], None]]] = {
            packet.ID: (packet, handler)
            for name, packet in self.packets.items()
            if (handler := getattr(self, f"on_{name}", None))
        }
        self.login = Login(
            f"b{index}", uuid.uuid5(uuid.NAMESPACE_OID, f"{setup.seed}.{index}"), setup.target, setup.version
        )
        self.flight = flight
        self.framer = Framer()
        self.outbox: list[tuple[int, bytes]] = []
        self.stages: dict[Stage, float] = {}
        self.stage = Stage.START
        self.live = False
        self.connection: nethernet.Connection | None = None
        self.tasks: asyncio.TaskGroup | None = None
        self.deadline: asyncio.Timeout | None = None
        self.settled = asyncio.Event()
        self.view: View | None = None
        self.since = 0.0
        self.runtime_id = 0
        self.pos = bp.Vec3()
        self.rot = bp.Vec2()
        self.centre = bp.Vec3()
        self.path: list[float] = []
        self.placed_tick = 0
        self.flying_tick: int | None = None
        self.tick = 0
        self.flags: set[int] = set()
        self.last_input = b""
        self.requested: dict[tuple[int, int], int] = {}
        self.disconnect: Any = None
        self.counts: Counter[str] = Counter()

    def reach(self, stage: Stage) -> None:
        self.stage = stage
        self.stages[stage] = time.time()

    def lose(self, cause: str, error: nethernet.SessionError | None = None, detail: str = "") -> None:
        self.setup.emit(
            "lost",
            bot=self.index,
            stage=self.stage,
            cause=cause,
            error=error and error.name,
            detail=detail,
            stages=self.stages,
        )

    async def run(self) -> None:
        """Join and get placed, then fly until the fleet sets the deadline; one join attempt, a loss ends the bot."""
        self.live = True
        self.reach(Stage.START)
        try:
            async with asyncio.timeout(self.setup.scenario.join.timeout) as self.deadline:
                self.connection = await nethernet.connect(
                    f"http://{self.setup.target}", identity_signer=self.login.signer()
                )
                self.reach(Stage.CONNECT)
                self.send(self.packets["RequestNetworkSettingsPacket"](client_network_version=self.setup.codec.VERSION))
                await self.flush()
                async with asyncio.TaskGroup() as self.tasks:
                    self.tasks.create_task(self.receive())
                self.closed(None)
        except* TimeoutError:
            if not (self.stage in (Stage.HOVER, Stage.FLY) and self.deadline.expired()):
                self.lose("timeout")
        except* nethernet.ConnectionFailed as failed:
            self.lose("connect", failed.exceptions[0].error)
        except* Refused as refused:
            self.lose("refused", detail=str(refused.exceptions[0]))
        except* Violation as violation:
            self.lose("violation", detail=str(violation.exceptions[0]))
        except* nethernet.ConnectionClosed as closed:
            self.closed(closed.exceptions[0].error)
        finally:
            if self.view is not None:
                self.setup.emit("stats", **self.stats())
            self.live = False
            self.settled.set()
            if self.connection is not None:
                await self.connection.close()

    def closed(self, error: nethernet.SessionError | None) -> None:
        if self.disconnect is None:
            self.lose("closed", error)
        else:
            self.lose("disconnect", error, f"{self.disconnect.reason!r} {self.disconnect.messages!r}")

    async def receive(self) -> None:
        async for data in self.connection:
            for packet_id, body in self.framer.decode(data):
                if handler := self.handlers.get(packet_id):
                    packet, handle = handler
                    handle(self.setup.codec.decode(packet, body))
            await self.flush()

    async def tick_once(self) -> None:
        if self.stage is Stage.PLACE and self.view.ready and self.tick >= self.placed_tick + TELEPORT_HOLD_TICKS:
            self.settle()
        self.send_input()
        await self.flush()

    def send(self, packet: Any) -> bytes:
        body = self.setup.codec.encode(packet)
        self.outbox.append((type(packet).ID, body))
        return body

    async def flush(self) -> None:
        if self.outbox:
            batch, self.outbox = self.outbox, []
            await self.connection.send(self.framer.encode(batch))

    def planned(self, tick: int) -> bp.Vec3:
        """Where the bot is at `tick` by its path, once flying; until then, where it is."""
        if self.flying_tick is None:
            return self.pos
        dx, dz = self.flight.offset(max(0, tick - self.flying_tick) * TICK_SECONDS)
        return bp.Vec3(x=self.centre.x + dx, y=self.centre.y, z=self.centre.z + dz)

    def send_input(self) -> None:
        """One tick's input: the next position by the path, facing and pressing forward along the step."""
        pos = self.planned(self.tick + 1)
        dx, dz = pos.x - self.pos.x, pos.z - self.pos.z
        self.pos = pos
        moving = bool(dx or dz)
        if moving:
            self.rot = bp.Vec2(x=0.0, y=yaw(dx, dz))
            self.flags.add(self.input_data.UP)
        move = bp.Vec2(x=0.0, y=float(moving))
        x, y, z = look(self.rot.x, self.rot.y)
        self.last_input = self.send(
            self.packets["PlayerAuthInputPacket"](
                pos=pos,
                rot=self.rot,
                y_head_rot=self.rot.y,
                pos_delta=bp.Vec3(x=dx, y=0.0, z=dz),
                move=move,
                raw_move_vector=move,
                analog_move_vector=move,
                input_data=list(self.flags),
                input_mode=bp.InputMode.GAME_PAD,
                play_mode=bp.ClientPlayMode.NORMAL,
                new_interaction_model=bp.NewInteractionModel.CLASSIC,
                interact_rotation=self.rot,
                camera_orientation=bp.Vec3(x=x, y=y, z=z),
                client_tick=self.tick,
            )
        )
        self.flags = set()
        self.tick += 1

    def request_flight(self) -> None:
        """Ask to fly; the server lands a player it moves, so every teleport asks again."""
        ability = self.packets["RequestAbilityPacket"]
        self.send(ability(ability=bp.AbilitiesIndex.FLYING, value_type=ability.Type.BOOL, bool_=True))
        self.flags.add(self.input_data.START_FLYING)

    def stats(self) -> dict[str, Any]:
        """The interval since the last stats: counts, then the view's metrics; then start the next."""
        now = time.time()
        since, self.since = self.since, now
        counts, self.counts = self.counts, Counter()
        path, self.path = self.path, []
        return {"bot": self.index, "since": since, **counts, "path": path, **self.view.take(now)}

    def command(self, command: str) -> None:
        """Run a command as this player, an operator."""
        origin = bp.CommandOriginData(type=bp.CommandOriginType.PLAYER, uuid=self.login.player_id)
        self.send(
            self.packets["CommandRequestPacket"](command=command, origin=origin, version=bp.CurrentCmdVersion.LATEST)
        )

    def place(self) -> None:
        """Teleport to the placing height above the centre of chunk (0, 0)."""
        self.command(f"/tp @s {PLACE_XZ} {self.setup.scenario.join.y} {PLACE_XZ}")

    def placed(self) -> None:
        self.reach(Stage.PLACE)
        self.placed_tick = self.tick
        self.centre = self.pos
        self.report_ready(False)

    def settle(self) -> None:
        """Summon the bot's mobs at its height to fall to the ground, then fly its path or hover where it was placed."""
        if self.setup.scenario.mob:
            for dx, dz in self.flight.around(self.setup.mobs):
                at = f"{self.pos.x + dx:.3f} {self.setup.scenario.join.y:.3f} {self.pos.z + dz:.3f}"
                self.command(f"/summon {self.setup.scenario.mob} {at}")
        self.deadline.reschedule(None)
        self.settled.set()
        self.reach(Stage.HOVER if self.flight is None else Stage.FLY)
        self.setup.emit("stages", bot=self.index, stages=self.stages)
        if self.flight is None:
            return
        self.flying_tick = self.tick
        centre = [self.pos.x, self.pos.y, self.pos.z]
        self.setup.emit("flight", bot=self.index, tick=self.flying_tick, centre=centre)

    def on_NetworkSettingsPacket(self, packet: Any) -> None:
        self.framer.compress(packet.compression_algorithm, packet.compression_threshold)
        login = self.packets["LoginPacket"]
        self.send(
            login(client_network_version=self.setup.codec.VERSION, connection_request=self.login.connection_request())
        )

    def on_ServerToClientHandshakePacket(self, packet: Any) -> None:
        self.send(self.packets["ClientToServerHandshakePacket"]())

    def on_PlayStatusPacket(self, packet: Any) -> None:
        if packet.status == bp.PlayStatus.LOGIN_SUCCESS:
            self.reach(Stage.LOGIN)
            self.send(self.packets["ClientCacheStatusPacket"](enabled=False))
        elif packet.status == bp.PlayStatus.PLAYER_SPAWN:
            self.reach(Stage.SPAWN)
            self.deadline.reschedule(asyncio.get_running_loop().time() + self.setup.scenario.loading.timeout)
            loading = bp.ServerboundLoadingScreenPacketType.END_LOADING_SCREEN
            self.send(self.packets["ServerboundLoadingScreenPacket"](serverbound_loading_screen_packet_type=loading))
            self.send(self.packets["SetLocalPlayerAsInitializedPacket"](player_id=self.runtime_id))
            if self.index == 0:
                for rule, value in self.setup.scenario.gamerules.items():
                    self.command(f"/gamerule {rule} {str(value).lower()}")
            self.request_flight()
            self.place()
            self.tasks.create_task(every(TICK_SECONDS, self.tick_once, self.setup.lags))
        else:
            raise Refused(repr(packet.status))

    def on_ResourcePacksInfoPacket(self, packet: Any) -> None:
        response = self.packets["ResourcePackClientResponsePacket"]
        self.send(response(response=response.DownloadingFinished()))

    def on_ResourcePackStackPacket(self, packet: Any) -> None:
        response = self.packets["ResourcePackClientResponsePacket"]
        self.send(response(response=response.ResourcePackStackFinished()))

    def on_StartGamePacket(self, packet: Any) -> None:
        self.runtime_id = packet.runtime_id
        self.pos = packet.pos
        self.rot = packet.rot
        self.since = time.time()
        self.view = View(packet.server_enabled_client_side_generation, self.since)
        loading = bp.ServerboundLoadingScreenPacketType.START_LOADING_SCREEN
        self.send(self.packets["ServerboundLoadingScreenPacket"](serverbound_loading_screen_packet_type=loading))
        radius = self.setup.view_distance
        self.send(self.packets["RequestChunkRadiusPacket"](chunk_radius=radius, max_chunk_radius=radius))

    def on_RespawnPacket(self, packet: Any) -> None:
        if packet.state == bp.PlayerRespawnState.READY_TO_SPAWN:
            self.pos = packet.pos

    def on_NetworkChunkPublisherUpdatePacket(self, packet: Any) -> None:
        listed = {(p.x, p.z) for p in packet.server_built_chunks}
        ready = self.view.ready
        published = (packet.position.x, packet.position.z)
        self.view.update(time.time(), published, packet.radius, listed)
        if self.stage is Stage.FLY:
            planned = self.planned(self.tick)
            self.path.append(math.dist(published, (planned.x, planned.z)))
        self.report_ready(ready)

    def on_LevelChunkPacket(self, packet: Any) -> None:
        if packet.is_client_biome_update:
            return
        pos = (packet.pos.x, packet.pos.z)
        self.view.chunk(pos)
        limit = packet.client_request_sub_chunk_limit
        if limit is None:
            self.deliver(pos)
            return
        ys = OVERWORLD_SUB_CHUNKS if limit < 0 else OVERWORLD_SUB_CHUNKS[:limit]
        self.requested[pos] = len(ys)
        offset = self.packets["SubChunkPacket"].SubChunkPosOffset
        self.send(
            self.packets["SubChunkRequestPacket"](
                dimension_type=packet.dimension_id,
                sub_chunk_pos_offsets=[offset(x=0, y=y, z=0) for y in ys],
                center_pos=bp.SubChunkPos(x=pos[0], y=0, z=pos[1]),
            )
        )

    def on_SubChunkPacket(self, packet: Any) -> None:
        results = self.packets["SubChunkPacket"].SubChunkRequestResult
        centre = packet.center_pos
        for entry in packet.sub_chunk_data:
            pos = (centre.x + entry.sub_chunk_pos_offset.x, centre.z + entry.sub_chunk_pos_offset.z)
            if pos not in self.requested:
                continue
            if entry.result not in (results.SUCCESS, results.SUCCESS_ALL_AIR):
                self.counts["sub_chunk_failures"] += 1
                del self.requested[pos]
            elif (left := self.requested[pos] - 1) > 0:
                self.requested[pos] = left
            else:
                del self.requested[pos]
                self.deliver(pos)

    def deliver(self, pos: tuple[int, int]) -> None:
        ready = self.view.ready
        self.view.deliver(time.time(), pos)
        self.report_ready(ready)

    def report_ready(self, was_ready: bool) -> None:
        """Once placed, report each time the view becomes ready."""
        if self.stage in (Stage.PLACE, Stage.HOVER, Stage.FLY) and self.view.ready and not was_ready:
            self.setup.emit("stats", **self.stats())
            self.setup.emit("view", bot=self.index, area=len(self.view.area))

    def on_MovePlayerPacket(self, packet: Any) -> None:
        """After spawn, a teleport to the path's height places the bot; any other teleport or respawn resets it."""
        mode = bp.PlayerPositionModeComponent.PositionMode
        if packet.player_id != self.runtime_id or packet.reset_position not in (mode.TELEPORT, mode.RESPAWN):
            return
        placing = (
            self.stage is Stage.SPAWN
            and packet.reset_position == mode.TELEPORT
            and round(packet.pos.y - EYE_HEIGHT) == self.setup.scenario.join.y
        )
        if not placing:
            deviation = self.deviation(packet, self.tick)
            self.setup.emit("correction", bot=self.index, kind="reset", tick=self.tick, deviation=deviation)
        self.flags.add(self.input_data.HANDLED_TELEPORT)
        self.request_flight()
        self.pos = packet.pos
        if placing:
            self.placed()

    def on_AddActorPacket(self, packet: Any) -> None:
        """A mob of the fixture's type at the summoning height is one a bot placed; any other type is a stray."""
        if packet.actor_type != self.setup.scenario.mob:
            self.setup.strays.add(packet.runtime_id)
        elif round(packet.pos.y) == self.setup.scenario.join.y:
            self.setup.placed.add(packet.runtime_id)

    def on_MoveActorDeltaPacket(self, packet: Any) -> None:
        if packet.move_data.is_on_ground:
            self.setup.landed.add(packet.move_data.runtime_id)

    def on_MoveActorAbsolutePacket(self, packet: Any) -> None:
        if packet.move_data.header & ON_GROUND:
            self.setup.landed.add(packet.move_data.runtime_id)

    def on_CorrectPlayerMovePredictionPacket(self, packet: Any) -> None:
        deviation = self.deviation(packet, packet.tick)
        self.setup.emit("correction", bot=self.index, kind="prediction", tick=packet.tick, deviation=deviation)

    def deviation(self, packet: Any, tick: int) -> list[float]:
        """The server's position minus the one the path gives for `tick`."""
        planned = self.planned(tick)
        return [packet.pos.x - planned.x, packet.pos.y - planned.y, packet.pos.z - planned.z]

    def on_PacketViolationWarningPacket(self, packet: Any) -> None:
        raise Violation(
            f"{packet.violation_type!r} on {packet.violating_packet_id!r}: {packet.violation_context};"
            f" last input {self.last_input.hex()}"
        )

    def on_DisconnectPacket(self, packet: Any) -> None:
        self.disconnect = packet
        self.tasks.create_task(self.connection.close())
