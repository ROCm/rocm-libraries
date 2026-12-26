# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/net_range.py: the range of a deployment's network read and judged against Docker's networks and the
host's routes, on example answers and route tables."""

import ipaddress
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rkmon_lib import identity, net_range  # noqa: E402

net = ipaddress.IPv4Network


def route_table(*rows) -> str:
    """A /proc/net/route text: its header, then a line for each (device, destination hex, flags hex, mask hex)."""
    head = "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT"
    lines = [
        f"{dev}\t{dest}\t00000000\t{flags}\t0\t0\t0\t{mask}\t0\t0\t0"
        for dev, dest, flags, mask in rows
    ]
    return "\n".join([head, *lines]) + "\n"


class TestParse(unittest.TestCase):
    def test_a_range(self):
        self.assertEqual(net_range.parse("192.168.240.0/24"), net("192.168.240.0/24"))

    def test_host_bits_cleared(self):
        self.assertEqual(net_range.parse("192.168.240.9/24"), net("192.168.240.0/24"))
        self.assertEqual(net_range.start("192.168.240.9/24"), "192.168.240.0/24")

    def test_no_range(self):
        for text in (None, "", "<subnet>", "192.168.240.0", "192.168.240.0/40", 24):
            with self.subTest(text=text):
                self.assertIsNone(net_range.parse(text))
                self.assertEqual(net_range.start(text), "")


class TestNetworks(unittest.TestCase):
    def answer(self, *rows) -> str:
        return json.dumps(list(rows))

    def test_read(self):
        found = net_range.networks(
            self.answer(
                {
                    "Name": "l2test_default",
                    "Id": "0123456789abcdef0123",
                    "Driver": "bridge",
                    "Labels": {
                        identity.PROJECT: "l2test",
                        net_range.CONFIG_HASH: "0a1b2c",
                    },
                    "IPAM": {
                        "Config": [
                            {"Subnet": "192.168.240.0/24"},
                            {"Subnet": "2001:db8::/64"},
                        ]
                    },
                    "Options": {},
                },
                {
                    "Name": "bridge",
                    "Id": "fedcba9876543210",
                    "Driver": "bridge",
                    "Labels": {},
                    "IPAM": {"Config": [{"Subnet": "198.51.100.0/24"}]},
                    "Options": {"com.docker.network.bridge.name": "docker0"},
                },
                {"Name": "host", "Id": "aa", "Driver": "host", "IPAM": {"Config": []}},
                "not a mapping",
            )
        )
        self.assertEqual(
            found,
            [
                net_range.Network(
                    "l2test_default",
                    "l2test",
                    (net("192.168.240.0/24"),),
                    "br-0123456789ab",
                    True,
                ),
                net_range.Network("bridge", "", (net("198.51.100.0/24"),), "docker0"),
                net_range.Network("host", "", (), ""),
            ],
        )

    def test_no_json(self):
        with self.assertRaises(ValueError):
            net_range.networks("not json")


class TestMake(unittest.TestCase):
    def test_the_project_s_default_network_labelled_as_compose_labels_it_but_for_the_hash(
        self,
    ):
        self.assertEqual(net_range.default_network("l2test"), "l2test_default")
        args = net_range.make("l2test", net("192.168.240.0/24"))
        self.assertEqual(
            args,
            (
                "network",
                "create",
                "--subnet",
                "192.168.240.0/24",
                "--label",
                "com.docker.compose.project=l2test",
                "--label",
                "com.docker.compose.network=default",
                "l2test_default",
            ),
        )
        self.assertFalse([a for a in args if net_range.CONFIG_HASH in a])

    def test_absent(self):
        self.assertTrue(net_range.absent("Error: No such network: l2test_default"))
        self.assertTrue(
            net_range.absent(
                "Error response from daemon: network l2test_default not found"
            )
        )
        self.assertFalse(net_range.absent("Cannot connect to the Docker daemon"))
        self.assertFalse(net_range.absent(""))


class TestWanted(unittest.TestCase):
    def test_the_default_network_s_first_range(self):
        config = {
            "networks": {
                "default": {
                    "ipam": {
                        "config": [
                            {"subnet": "192.168.240.0/24"},
                            {"subnet": "192.168.241.0/24"},
                        ]
                    }
                }
            }
        }
        self.assertEqual(net_range.wanted(config), net("192.168.240.0/24"))

    def test_none(self):
        for config in (
            {},
            {"networks": {"default": {"name": "x"}}},
            {"networks": {"default": {"ipam": {"config": []}}}},
            {"networks": {"default": None}},
            None,
        ):
            with self.subTest(config=config):
                self.assertIsNone(net_range.wanted(config))


class TestRoutes(unittest.TestCase):
    def test_read(self):
        text = route_table(
            ("eth0", "00000000", "0003", "00000000"),  # the default route
            ("eth0", "0064A8C0", "0001", "00FFFFFF"),  # 192.168.100.0/24
            ("docker0", "006433C6", "0001", "00FFFFFF"),  # 198.51.100.0/24
            ("eth1", "007100CB", "0000", "00FFFFFF"),  # 203.0.113.0/24, down
            ("eth2", "zz", "0001", "00FFFFFF"),  # unreadable
        )
        self.assertEqual(
            net_range.routes(text),
            [
                net_range.Route(net("192.168.100.0/24"), "eth0"),
                net_range.Route(net("198.51.100.0/24"), "docker0"),
            ],
        )

    def test_header_only(self):
        self.assertEqual(net_range.routes(route_table()), [])


class TestJudged(unittest.TestCase):
    SUBNET = net("192.168.240.0/24")
    OURS = net_range.Network(
        "l2test_default", "l2test", (net("192.168.240.0/24"),), "br-aaaaaaaaaaaa"
    )
    OTHER = net_range.Network(
        "l2test-other_default", "l2test-other", (net("192.168.240.128/25"),), "br-b"
    )
    APART = net_range.Network("bridge", "", (net("198.51.100.0/24"),), "docker0")

    def test_overlapping_leaves_out_its_own_project(self):
        self.assertEqual(
            net_range.overlapping(
                self.SUBNET, [self.OURS, self.OTHER, self.APART], "l2test"
            ),
            [self.OTHER],
        )

    def test_routed_leaves_out_docker_s_bridges(self):
        routes = [
            net_range.Route(net("192.168.240.0/24"), "br-aaaaaaaaaaaa"),
            net_range.Route(net("192.168.0.0/16"), "eth0"),
            net_range.Route(net("198.51.100.0/24"), "eth1"),
        ]
        self.assertEqual(
            net_range.routed(self.SUBNET, routes, [self.OURS, self.APART]),
            [routes[1]],
        )

    def test_shown(self):
        self.assertEqual(
            net_range.shown((net("192.168.240.0/24"), net("192.168.241.0/24"))),
            "192.168.240.0/24, 192.168.241.0/24",
        )
        self.assertEqual(net_range.shown(()), "no range")


if __name__ == "__main__":
    unittest.main()
