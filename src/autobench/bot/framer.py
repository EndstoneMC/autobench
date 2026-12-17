"""Game packet batches: varint length and id framing, raw-deflate compression after NetworkSettings."""

import math
import zlib
from collections.abc import Iterable

from bedrock_protocol import PacketCompressionAlgorithm

NO_COMPRESSION = 0xFF
PACKET_ID_MASK = 0x3FF
RAW_DEFLATE = -15


def write_varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def read_varint(buffer: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = buffer[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7


class Framer:
    def __init__(self) -> None:
        self.compressed = False
        self.threshold: float = 0

    def compress(self, algorithm: int, threshold: int) -> None:
        """Frame batches with a compression header from now on, as NetworkSettings says; zlib or none."""
        if algorithm not in (PacketCompressionAlgorithm.ZLIB, PacketCompressionAlgorithm.NONE):
            raise ValueError(f"unsupported compression algorithm {algorithm}")
        self.compressed = True
        self.threshold = threshold if algorithm == PacketCompressionAlgorithm.ZLIB else math.inf

    def encode(self, packets: Iterable[tuple[int, bytes]]) -> bytes:
        frames = []
        for packet_id, body in packets:
            packet = write_varint(packet_id) + body
            frames.append(write_varint(len(packet)) + packet)
        batch = b"".join(frames)
        if not self.compressed:
            return batch
        if len(batch) > self.threshold:
            deflate = zlib.compressobj(wbits=RAW_DEFLATE)
            return bytes([PacketCompressionAlgorithm.ZLIB]) + deflate.compress(batch) + deflate.flush()
        return bytes([NO_COMPRESSION]) + batch

    def decode(self, data: bytes) -> list[tuple[int, bytes]]:
        if self.compressed:
            data = data[1:] if data[0] == NO_COMPRESSION else zlib.decompress(data[1:], wbits=RAW_DEFLATE)
        packets = []
        offset = 0
        while offset < len(data):
            length, offset = read_varint(data, offset)
            header, body = read_varint(data, offset)
            packets.append((header & PACKET_ID_MASK, data[body : offset + length]))
            offset += length
        return packets
