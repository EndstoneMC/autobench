"""One flying bot: joins over NetherNet, flies its path at 20 Hz and accounts for its view."""

import asyncio
import contextlib
import json
import sys
import time
import uuid
from collections.abc import Callable
from enum import StrEnum
from types import ModuleType
from typing import Any

import bedrock_protocol as bp
import nethernet

from autobench.bot.flight import Flight, yaw
from autobench.bot.framer import Framer
from autobench.bot.login import Login
from autobench.bot.view import View

JOIN_TIMEOUT = 60
TICK_SECONDS = 0.05
FORWARD = bp.Vec2(x=0.0, y=1.0)
STILL = bp.Vec2(x=0.0, y=0.0)
# Sub-chunk y indices of each dimension's column: overworld, nether, the end.
DIMENSION_SUB_CHUNKS = {0: range(-4, 20), 1: range(0, 8), 2: range(0, 16)}


class Refused(Exception):
    """The server refused the login by its play status."""


class Stage(StrEnum):
    START = "start"
    CONNECT = "connect"
    LOGIN = "login"
    SPAWN = "spawn"
    PLAY = "play"


def emit(event: str, **fields: Any) -> None:
    """One JSON event line on stdout."""
    sys.stdout.write(json.dumps({"event": event, "t": time.time(), **fields}) + "\n")


class Bot:
    def __init__(
        self,
        index: int,
        target: str,
        codec: ModuleType,
        version: str,
        seed: int,
        view_distance: int,
        flight: Flight,
    ) -> None:
        self.index = index
        self.target = target
        self.codec = codec
        self.packets = {packet.__name__: packet for packet in codec.packets.values()}
        self.handlers: dict[int, tuple[type, Callable[[Any], None]]] = {
            packet.ID: (packet, handler)
            for name, packet in self.packets.items()
            if (handler := getattr(self, f"on_{name}", None))
        }
        self.login = Login(f"b{index}", uuid.uuid5(uuid.NAMESPACE_OID, f"{seed}.{index}"), target, version)
        self.view_distance = view_distance
        self.flight = flight
        self.framer = Framer()
        self.outbox: list[tuple[int, bytes]] = []
        self.stages: dict[Stage, float] = {}
        self.stage = Stage.START
        self.live = False
        self.connection: nethernet.Connection | None = None
        self.tasks: asyncio.TaskGroup | None = None
        self.deadline: asyncio.Timeout | None = None
        self.end = 0.0
        self.view: View | None = None
        self.runtime_id = 0
        self.pos = bp.Vec3()
        self.rot = bp.Vec2()
        self.centre = bp.Vec3()
        self.flown_from = 0.0
        self.tick = 0
        self.flags: list[int] = []
        self.requested: dict[tuple[int, int], int] = {}
        self.disconnect: Any = None
        self.counts = {"biome": 0, "corrections": 0, "teleports": 0, "sub_chunk_failures": 0}

    def reach(self, stage: Stage) -> None:
        self.stage = stage
        self.stages[stage] = time.time()

    def lose(self, cause: str, detail: str = "") -> None:
        emit("lost", bot=self.index, stage=self.stage, cause=cause, detail=detail, stages=self.stages)

    async def run(self, end: float, gate: contextlib.AbstractAsyncContextManager[Any]) -> None:
        """Join, then fly until loop time `end`; one join attempt, a loss ends the bot."""
        self.end = end
        self.live = True
        self.reach(Stage.START)
        try:
            async with asyncio.timeout(JOIN_TIMEOUT) as self.deadline:
                async with gate:
                    self.connection = await nethernet.connect(self.target, identity_signer=self.login.signer())
                self.reach(Stage.CONNECT)
                self.send(self.packets["RequestNetworkSettingsPacket"](client_network_version=self.codec.VERSION))
                await self.flush()
                async with asyncio.TaskGroup() as self.tasks:
                    self.tasks.create_task(self.receive())
                self.closed("")
        except* TimeoutError:
            if self.stage is not Stage.PLAY:
                self.lose("timeout")
        except* nethernet.ConnectionFailed as failed:
            self.lose("connect", str(failed.exceptions[0]))
        except* Refused as refused:
            self.lose("refused", str(refused.exceptions[0]))
        except* nethernet.ConnectionClosed as closed:
            self.closed(str(closed.exceptions[0]))
        finally:
            self.live = False
            if self.connection is not None:
                await self.connection.close()

    def closed(self, error: str) -> None:
        if self.disconnect is None:
            self.lose("closed", error)
        else:
            self.lose("disconnect", f"{self.disconnect.reason!r} {self.disconnect.messages!r}")

    async def receive(self) -> None:
        async for data in self.connection:
            for packet_id, body in self.framer.decode(data):
                if handler := self.handlers.get(packet_id):
                    packet, handle = handler
                    handle(self.codec.decode(packet, body))
            await self.flush()

    async def fly(self) -> None:
        deadline = asyncio.get_running_loop().time()
        while True:
            self.send_input()
            await self.flush()
            deadline += TICK_SECONDS
            await asyncio.sleep(deadline - asyncio.get_running_loop().time())

    def send(self, packet: Any) -> None:
        self.outbox.append((type(packet).ID, self.codec.encode(packet)))

    async def flush(self) -> None:
        if self.outbox:
            batch, self.outbox = self.outbox, []
            await self.connection.send(self.framer.encode(batch))

    def send_input(self) -> None:
        inputs = self.packets["PlayerAuthInputPacket"].InputData
        dx, dz = self.flight.offset(time.time() - self.flown_from)
        pos = bp.Vec3(x=self.centre.x + dx, y=self.centre.y, z=self.centre.z + dz)
        delta = bp.Vec3(x=pos.x - self.pos.x, y=0.0, z=pos.z - self.pos.z)
        move = STILL
        if delta.x or delta.z:
            move = FORWARD
            self.flags.append(inputs.UP)
            self.rot = bp.Vec2(x=0.0, y=yaw(delta.x, delta.z))
        self.pos = pos
        self.send(
            self.packets["PlayerAuthInputPacket"](
                pos=pos,
                rot=self.rot,
                y_head_rot=self.rot.y,
                pos_delta=delta,
                move=move,
                raw_move_vector=move,
                input_data=self.flags,
                input_mode=bp.InputMode.MOUSE,
                play_mode=bp.ClientPlayMode.NORMAL,
                new_interaction_model=bp.NewInteractionModel.CLASSIC,
                client_tick=self.tick,
            )
        )
        self.flags = []
        self.tick += 1

    def start_flight(self, pos: bp.Vec3) -> None:
        """Fly the path from `pos`; the server lands a player it moves, so every start asks to fly."""
        ability = self.packets["RequestAbilityPacket"]
        self.send(ability(ability=bp.AbilitiesIndex.FLYING, value_type=ability.Type.BOOL, bool_=True))
        self.flags.append(self.packets["PlayerAuthInputPacket"].InputData.START_FLYING)
        self.centre = self.pos = pos
        self.flown_from = time.time()

    def stats(self) -> dict[str, Any]:
        pos = [self.pos.x, self.pos.y, self.pos.z]
        return {"bot": self.index, "stage": self.stage, "pos": pos, **self.counts, **self.view.take(time.time())}

    def on_NetworkSettingsPacket(self, packet: Any) -> None:
        self.framer.compress(packet.compression_algorithm, packet.compression_threshold)
        login = self.packets["LoginPacket"]
        self.send(login(client_network_version=self.codec.VERSION, connection_request=self.login.connection_request()))

    def on_ServerToClientHandshakePacket(self, packet: Any) -> None:
        self.send(self.packets["ClientToServerHandshakePacket"]())

    def on_PlayStatusPacket(self, packet: Any) -> None:
        if packet.status == bp.PlayStatus.LOGIN_SUCCESS:
            self.reach(Stage.LOGIN)
            self.send(self.packets["ClientCacheStatusPacket"](enabled=False))
        elif packet.status == bp.PlayStatus.PLAYER_SPAWN:
            self.reach(Stage.SPAWN)
            loading = bp.ServerboundLoadingScreenPacketType.END_LOADING_SCREEN
            self.send(self.packets["ServerboundLoadingScreenPacket"](serverbound_loading_screen_packet_type=loading))
            self.send(self.packets["SetLocalPlayerAsInitializedPacket"](player_id=self.runtime_id))
            self.start_flight(self.pos)
            self.tasks.create_task(self.fly())
            self.reach(Stage.PLAY)
            self.deadline.reschedule(self.end)
            emit("joined", bot=self.index, stages=self.stages, csg=self.view.csg)
            self.report_ready(False)
        else:
            raise Refused(repr(packet.status))

    def on_ResourcePacksInfoPacket(self, packet: Any) -> None:
        if packet.resource_packs:
            raise RuntimeError("the server requires resource packs, which the bot does not download")
        response = self.packets["ResourcePackClientResponsePacket"]
        self.send(response(response=response.DownloadingFinished()))

    def on_ResourcePackStackPacket(self, packet: Any) -> None:
        response = self.packets["ResourcePackClientResponsePacket"]
        self.send(response(response=response.ResourcePackStackFinished()))

    def on_StartGamePacket(self, packet: Any) -> None:
        self.runtime_id = packet.runtime_id
        self.pos = packet.pos
        self.rot = packet.rot
        self.view = View(packet.server_enabled_client_side_generation, time.time())
        loading = bp.ServerboundLoadingScreenPacketType.START_LOADING_SCREEN
        self.send(self.packets["ServerboundLoadingScreenPacket"](serverbound_loading_screen_packet_type=loading))
        radius = self.view_distance
        self.send(self.packets["RequestChunkRadiusPacket"](chunk_radius=radius, max_chunk_radius=radius))

    def on_NetworkChunkPublisherUpdatePacket(self, packet: Any) -> None:
        listed = {(p.x, p.z) for p in packet.server_built_chunks}
        ready = self.view.ready
        self.view.update(time.time(), (packet.position.x, packet.position.z), packet.radius, listed)
        self.report_ready(ready)

    def on_LevelChunkPacket(self, packet: Any) -> None:
        if packet.is_client_biome_update:
            self.counts["biome"] += 1
            return
        pos = (packet.pos.x, packet.pos.z)
        self.view.chunk(pos)
        limit = packet.client_request_sub_chunk_limit
        if limit is None:
            self.deliver(pos)
            return
        column = DIMENSION_SUB_CHUNKS[packet.dimension_id]
        ys = column if limit < 0 else column[:limit]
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
        if self.stage is Stage.PLAY and self.view.ready and not was_ready:
            emit("view", bot=self.index, area=len(self.view.area))

    def on_MovePlayerPacket(self, packet: Any) -> None:
        if packet.player_id != self.runtime_id:
            return
        mode = bp.PlayerPositionModeComponent.PositionMode
        if packet.reset_position in (mode.TELEPORT, mode.RESPAWN):
            self.counts["teleports" if packet.reset_position == mode.TELEPORT else "corrections"] += 1
            self.flags.append(self.packets["PlayerAuthInputPacket"].InputData.HANDLED_TELEPORT)
            self.start_flight(packet.pos)

    def on_CorrectPlayerMovePredictionPacket(self, packet: Any) -> None:
        self.counts["corrections"] += 1

    def on_PacketViolationWarningPacket(self, packet: Any) -> None:
        raise RuntimeError(f"packet violation: {packet.violation_type!r} on packet {packet.violating_packet_id}")

    def on_DisconnectPacket(self, packet: Any) -> None:
        self.disconnect = packet
        self.tasks.create_task(self.connection.close())
