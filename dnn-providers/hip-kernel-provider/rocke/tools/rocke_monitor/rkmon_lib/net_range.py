# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The address range of a deployment's network (host.network.subnet) against what else on the host takes addresses:
Docker's networks and the host's routes. Docker gives the compose project's default network the range the compose
override names (rkmon_lib/deploy_plan.py); left to itself, it picks one that can overlap a company's internal
addresses.
rkmon makes that network itself, with the range, before docker compose would (`make`), and without compose's
CONFIG_HASH label: compose then takes it as it is, whatever range a compose file names, and never makes it again with
one Docker picks.

- KEY: the deploy key of the range.
- COMPOSE_NETWORK, CONFIG_HASH: docker compose's labels on a network it makes: the network's key in the compose file,
  which compose checks on a network it finds, and the hash of the network's settings, which makes compose remove a
  network it finds and make it again when its settings differ.
- `default_network(project) -> str`: the name of the compose project PROJECT's default network, PROJECT_default.
- `make(project, subnet) -> (str, ...)`: the docker arguments that make the compose project PROJECT's default network
  with the range SUBNET, labelled as compose labels its own (identity.PROJECT, COMPOSE_NETWORK), CONFIG_HASH aside.
- `absent(answer) -> bool`: whether `docker network inspect`'s error answer says the network is not there.
- `parse(text) -> IPv4Network | None`: TEXT as an IPv4 range in CIDR form, its host bits cleared; None for anything
  else. `start(text) -> str`: the range TEXT names, written from its first address ("192.168.240.0/24" for
  "192.168.240.7/24"), which is how Docker takes it; "" when TEXT is no range.
- `Network(name, project, subnets, device, hashed)`: one Docker network: its name; the compose project its label
  names (identity.PROJECT; "" for none); its IPv4 ranges, in Docker's order; the host's bridge device it uses (a bridge
  network's com.docker.network.bridge.name option, else "br-" and the first 12 characters of its ID; "" for a network
  of another driver); and whether it has compose's CONFIG_HASH label (False by default).
  `networks(answer) -> [Network]`: `docker network inspect`'s answer read (identity.rows); a row that is no mapping is
  passed over. ValueError for an answer that holds no JSON (identity.UNREADABLE).
- `wanted(config) -> IPv4Network | None`: the range of the default network in CONFIG, `docker compose config`'s
  answer as a mapping: the first subnet of networks.default.ipam.config; None while it names none.
- `Route(destination, device)`: one route of the host's: the range it leads to and the device it goes out on.
  `routes(text) -> [Route]`: the kernel's IPv4 routing table, as /proc/net/route gives it (hexadecimal addresses in
  the host's byte order, little-endian), each route that is up (its flags' RTF_UP); the default route, to 0.0.0.0/0,
  is left out, as every range overlaps it.
- `overlapping(subnet, networks, project) -> [Network]`: those of NETWORKS a range of which overlaps SUBNET, but the
  compose project PROJECT's own.
- `routed(subnet, routes, networks) -> [Route]`: those of ROUTES whose range overlaps SUBNET, but a route out on a
  bridge device of NETWORKS: Docker's own routes, one for each of its networks.
- `shown(subnets) -> str`: ranges as a row says them, joined by commas; "no range" for none.

Standard library only, on the host's Python (deployment.HOST_PYTHON): rkmon runs it on the host.
"""

from __future__ import annotations

import ipaddress
import socket
import struct
from typing import NamedTuple

from . import identity

KEY = "host.network.subnet"
COMPOSE_NETWORK = "com.docker.compose.network"
CONFIG_HASH = "com.docker.compose.config-hash"
# A route's flag that says it is up (linux/route.h)
RTF_UP = 0x1


class Network(NamedTuple):
    """One Docker network: see the module's docstring."""

    name: str
    project: str
    subnets: tuple
    device: str
    hashed: bool = False


class Route(NamedTuple):
    """One route of the host's: see the module's docstring."""

    destination: ipaddress.IPv4Network
    device: str


def parse(text) -> ipaddress.IPv4Network | None:
    """TEXT as an IPv4 range in CIDR form, its host bits cleared; None for anything else."""
    if not isinstance(text, str) or "/" not in text:
        return None
    try:
        return ipaddress.IPv4Network(text.strip(), strict=False)
    except ValueError:
        return None


def start(text) -> str:
    """The range TEXT names, written from its first address; "" when TEXT is no range."""
    net = parse(text)
    return str(net) if net is not None else ""


def _device(row: dict) -> str:
    if row.get("Driver") != "bridge":
        return ""
    options = row.get("Options") if isinstance(row.get("Options"), dict) else {}
    named = options.get("com.docker.network.bridge.name")
    if isinstance(named, str) and named:
        return named
    ident = row.get("Id")
    return f"br-{ident[:12]}" if isinstance(ident, str) and ident else ""


def networks(answer: str) -> list:
    """`docker network inspect`'s answer read: a Network for each network in it."""
    out = []
    for row in identity.rows(answer):
        if not isinstance(row, dict):
            continue
        labels = row.get("Labels") if isinstance(row.get("Labels"), dict) else {}
        ipam = row.get("IPAM") if isinstance(row.get("IPAM"), dict) else {}
        subnets = tuple(
            net
            for c in ipam.get("Config") or ()
            if isinstance(c, dict)
            for net in (parse(c.get("Subnet")),)
            if net is not None
        )
        out.append(
            Network(
                str(row.get("Name") or ""),
                str(labels.get(identity.PROJECT) or ""),
                subnets,
                _device(row),
                bool(labels.get(CONFIG_HASH)),
            )
        )
    return out


def default_network(project: str) -> str:
    """The name of the compose project PROJECT's default network."""
    return f"{project}_default"


def make(project: str, subnet: ipaddress.IPv4Network) -> tuple:
    """The docker arguments that make PROJECT's default network with the range SUBNET, as compose labels its own but
    for CONFIG_HASH."""
    return (
        "network",
        "create",
        "--subnet",
        str(subnet),
        "--label",
        f"{identity.PROJECT}={project}",
        "--label",
        f"{COMPOSE_NETWORK}=default",
        default_network(project),
    )


def absent(answer: str) -> bool:
    """Whether `docker network inspect`'s error ANSWER says the network is not there."""
    return "no such network" in answer.lower() or " not found" in answer


def wanted(config) -> ipaddress.IPv4Network | None:
    """The range of the default network in CONFIG, `docker compose config`'s answer; None while it names none."""
    try:
        first = config["networks"]["default"]["ipam"]["config"][0]["subnet"]
    except (KeyError, IndexError, TypeError):
        return None
    return parse(first)


def _address(hex_text: str) -> str:
    return socket.inet_ntoa(struct.pack("<I", int(hex_text, 16)))


def routes(text: str) -> list:
    """The routes that are up in /proc/net/route's TEXT, the default route left out."""
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 8:
            continue
        device, dest, _gateway, flags, *_rest = parts
        try:
            if not int(flags, 16) & RTF_UP:
                continue
            net = ipaddress.IPv4Network(
                f"{_address(dest)}/{_address(parts[7])}", strict=False
            )
        except (ValueError, struct.error):
            continue
        if net.prefixlen:
            out.append(Route(net, device))
    return out


def overlapping(subnet: ipaddress.IPv4Network, found: list, project: str) -> list:
    """The networks of FOUND a range of which overlaps SUBNET, but the compose project PROJECT's own."""
    return [
        n
        for n in found
        if n.project != project and any(subnet.overlaps(s) for s in n.subnets)
    ]


def routed(subnet: ipaddress.IPv4Network, found: list, nets: list) -> list:
    """The routes of FOUND whose range overlaps SUBNET, but those out on a bridge device of the networks NETS."""
    bridges = {n.device for n in nets if n.device}
    return [
        r for r in found if r.device not in bridges and subnet.overlaps(r.destination)
    ]


def shown(subnets) -> str:
    """Ranges as a row says them, joined by commas; "no range" for none."""
    return ", ".join(str(s) for s in subnets) or "no range"
