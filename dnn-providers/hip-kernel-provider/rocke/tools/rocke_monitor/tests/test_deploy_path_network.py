# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The range of the container's network (host.network.subnet) on the deploy path, end to end: docker/rkmon run on a
copy of the package against the stand-in docker, as tests/deploy_path_fixture.py sets it up. The check and the
confirm refuse a range another Docker network on this host overlaps, naming it, and warn of one a route of this
host's overlaps; rkmon makes the compose project's network itself, with the range, before any docker compose
command that makes a container (a login's one-off before the first start, the start), and refuses one when no range
is known; the start, and apply's and rollback's restart, make the network again when its range is not the one it
must have, or docker compose made it (its config-hash label), through the stop and the start they already run, a
rollback to settings that name no range keeping it on the confirmed one; the doctor names the network's range, and
fails one that is not the settings'.
"""

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import re
import sys
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import deploy_folder  # noqa: E402
from deploy_path_fixture import GOOD, STARTED, DeployPathCase  # noqa: E402
from rendered import one_line  # noqa: E402
from rkmon_lib import identity, net_range  # noqa: E402

NAME = deploy_folder.NAME
NETWORK = f"{NAME}_default"
SUBNET = deploy_folder.SUBNET  # the range the tests' settings files name
DOCKERS = "192.168.250.0/24"  # a range Docker picked itself
ROUTES = (
    "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
)


# rkmon's command that makes the compose project's network with the settings' range
MAKE = " ".join(net_range.make(NAME, net_range.parse(SUBNET)))
# the stand-in docker's answer that the compose project's network is not there
ABSENT = [
    [
        rf"^network inspect --format \{{\{{\.Name\}}\}} {NETWORK}$",
        f"Error: No such network: {NETWORK}",
        1,
    ]
]
# a docker compose command that makes a container, and the project's network with it when it is not there
CREATES = re.compile(r"^compose (?:.* )?(?:run|up|create) ")


def network(name, project, subnet, ident="0123456789abcdef", hashed=False) -> dict:
    """One network as `docker network inspect` gives it; HASHED: with docker compose's config-hash label, as
    compose makes it."""
    labels = {identity.PROJECT: project} if project else {}
    if hashed:
        labels[net_range.CONFIG_HASH] = "0a1b2c3d"
    return {
        "Name": name,
        "Id": ident,
        "Driver": "bridge",
        "Labels": labels,
        "IPAM": {"Config": [{"Subnet": subnet}]},
        "Options": {},
    }


def host_networks(*networks) -> list:
    """The stand-in docker's answers that docker and compose answer, and that this host has NETWORKS: their ids
    listed, then each inspected."""
    return [
        [r"^version", "29.0.0", 0],
        [r"^compose version", "2.40.0", 0],
        [r"^network ls --quiet --no-trunc$", "\n".join(n["Id"] for n in networks), 0],
        [r"^network inspect [0-9a-f ]+$", json.dumps(list(networks)), 0],
    ]


def project_network(subnet, hashed=False) -> list:
    """The stand-in docker's answers that the compose project's network exists, of the range SUBNET (HASHED: made
    by docker compose)."""
    return [
        [rf"^network inspect --format .* {NETWORK}$", NAME, 0],
        [
            rf"^network inspect {NETWORK}$",
            json.dumps([network(NETWORK, NAME, subnet, hashed=hashed)]),
            0,
        ],
    ]


CONFIG = [
    [
        r"^compose config --format json$",
        json.dumps(
            {"networks": {"default": {"ipam": {"config": [{"subnet": SUBNET}]}}}}
        ),
        0,
    ]
]
# docker compose config's answer for compose files that name no range: before the first start, or after a rollback
# to an override from before the range
NO_RANGE = [[r"^compose config --format json$", json.dumps({"networks": {}}), 0]]


class TestNetworkRange(DeployPathCase):
    def setUp(self):
        super().setUp()
        self.routes = pathlib.Path(self.tmp.name) / "route"
        self.routes.write_text(ROUTES, encoding="utf-8")
        self.env["RKMON_HOST_ROUTES"] = str(self.routes)

    def check(self):
        return self.rkmon("check", "--settings", str(self.settings))

    def test_the_check_passes_a_free_range(self):
        self.answer(host_networks(network("bridge", "", "198.51.100.0/24")))
        rc, out, err = self.check()
        self.assertIn(
            f"PASS network: {SUBNET}: no other Docker network or route on this host overlaps it",
            one_line(out),
        )

    def test_the_check_and_the_confirm_refuse_a_range_another_docker_network_overlaps(
        self,
    ):
        other = network("l2test-other_default", "l2test-other", "192.168.240.0/23")
        self.answer(host_networks(other))
        rc, out, err = self.check()
        self.assertNotEqual(rc, 0, out + err)
        line = one_line(out)
        self.assertIn(
            f"FAIL network: {SUBNET} overlaps the Docker network l2test-other_default (192.168.240.0/23), which is "
            "not this deployment's: Docker would refuse to make the container's network",
            line,
        )
        self.assertIn("host.network.subnet", line)
        self.answer([[r"image inspect", "", 1], *host_networks(other)])
        rc, out, err = self.rkmon("confirm", "--settings", str(self.settings), "--yes")
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("overlaps the Docker network l2test-other_default", one_line(out))
        self.assertIsNone(self.confirm_record())

    def test_its_own_project_s_network_is_no_overlap(self):
        self.answer(host_networks(network(NETWORK, NAME, SUBNET)))
        rc, out, err = self.check()
        self.assertIn(f"PASS network: {SUBNET}: no other", one_line(out))

    def test_the_check_warns_of_a_host_route_that_overlaps_the_range(self):
        self.routes.write_text(
            ROUTES + "eth0\t0000A8C0\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n",
            encoding="utf-8",
        )
        self.answer(host_networks())
        rc, out, err = self.check()
        self.assertIn(
            f"WARN network: {SUBNET} overlaps this host's route to 192.168.0.0/16 on eth0: the container could not "
            "reach the addresses there",
            one_line(out),
        )

    def started_env(self):
        stopped = self.d / "stopped"
        stopped.touch()
        return {
            "FAKE_DOCKER_RUNNING": "1",
            "FAKE_DOCKER_STOPPED": str(stopped),
            "FAKE_DOCKER_PROJECT": NAME,
            "FAKE_DOCKER_WORKDIR": os.path.realpath(self.pkg / "docker"),
        }

    def start_answers(self, subnet) -> list:
        return [
            *self.delivered(),
            [r"image inspect", GOOD, 0],
            [r"compose ps -a -q rkmon$", "0123456789ab", 0],
            [r"rk stopped$", "", 1],
            *CONFIG,
            *project_network(subnet),
        ]

    def test_the_start_makes_a_network_of_another_range_again(self):
        """A start whose compose project's network has a range Docker picked, not the one the delivered settings name,
        says so in one line, stops the container, removes that network, the one this project's label names, then
        starts as it does, the container made again."""
        self.confirmed()
        self.answer(self.start_answers(DOCKERS))
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertEqual(rc, 0, out + err)
        self.assertIn(
            f"network: {NETWORK} has {DOCKERS}, not {SUBNET} (host.network.subnet): the container is removed, and the "
            "network is made again with that range",
            one_line(out),
        )
        calls = self.docker_calls()
        order = [
            calls.index("compose rm --force --stop rkmon"),
            calls.index(f"network rm {NETWORK}"),
            calls.index(MAKE),
            next(i for i, c in enumerate(calls) if c.endswith(" rk provision")),
            calls.index("compose up -d --force-recreate"),
        ]
        self.assertEqual(order, sorted(order), calls)
        self.assertFalse(
            [c for c in calls if c.startswith("network rm") and NETWORK not in c]
        )

    def left_on(self, old="1" * 64, now="2" * 64) -> list:
        """The stand-in docker's answers that the container (compose ps -a: 0123456789ab) is joined to the network of
        the ID OLD under the project network's name, while docker has NOW under that name.
        """
        return [
            [
                r"^inspect --format \{\{json \.NetworkSettings\.Networks\}\} 0123456789ab$",
                json.dumps({NETWORK: {"NetworkID": old}}),
                0,
            ],
            [rf"^network inspect --format \{{\{{\.Id\}}\}} {NETWORK}$", now, 0],
        ]

    def test_a_renewal_that_stops_part_way_leaves_no_container_a_start_cannot_start(
        self,
    ):
        """A start that renews the network and then fails (rk provision fails) has removed the container, not only
        stopped it, before the network went; the next start, whose container is joined to the network that went, makes
        it again (--force-recreate), and says so; the doctor's network row fails while it is so.
        """
        self.confirmed()
        self.answer([[r" rk provision$", "", 1], *self.start_answers(DOCKERS)])
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertNotEqual(rc, 0, out + err)
        calls = self.docker_calls()
        self.assertNotIn("compose stop", calls)
        order = [
            calls.index("compose rm --force --stop rkmon"),
            calls.index(f"network rm {NETWORK}"),
            calls.index(MAKE),
        ]
        self.assertEqual(order, sorted(order), calls)
        start = len(calls)
        self.answer([*self.left_on(), *self.start_answers(SUBNET)])
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertEqual(rc, 0, out + err)
        self.assertIn(
            "the container is joined to an earlier network of its name, which is gone: it is made again",
            one_line(out),
        )
        self.assertIn("compose up -d --force-recreate", self.docker_calls()[start:])
        self.answer([*self.left_on(), *self.doctor_answers(SUBNET)])
        rc, out, err = self.rkmon("doctor", **self.running())
        line = one_line(out)
        self.assertIn(
            f"FAIL network: the container is joined to an earlier {NETWORK}, which is gone: docker compose up fails "
            "until it is made again",
            line,
        )
        self.assertIn(f"{self.w} start makes the container again", line)
        self.answer([*self.left_on(now="1" * 64), *self.start_answers(SUBNET)])
        start = len(self.docker_calls())
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertEqual(rc, 0, out + err)
        self.assertIn("compose up -d", self.docker_calls()[start:])
        self.assertNotIn("joined to an earlier network", out)

    def test_the_start_leaves_a_network_of_the_settings_range(self):
        self.confirmed()
        self.answer(self.start_answers(SUBNET))
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertEqual(rc, 0, out + err)
        self.assertNotIn("network:", out)
        calls = self.docker_calls()
        self.assertFalse([c for c in calls if c.startswith("network rm")], calls)
        self.assertIn("compose up -d", calls)

    def test_a_network_that_cannot_go_stops_the_start(self):
        self.confirmed()
        self.answer([[rf"^network rm {NETWORK}$", "", 1], *self.start_answers(DOCKERS)])
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertNotEqual(rc, 0, out + err)
        line = one_line(out)
        self.assertIn(
            f"ERROR: the container's network is not made again (docker network rm {NETWORK} exited 1: another "
            "container may use it), so the monitor did not start",
            line,
        )
        self.assertIn(f"docker network inspect {NETWORK}", line)
        self.assertFalse([c for c in self.docker_calls() if c.startswith("compose up")])

    def test_apply_s_restart_makes_a_network_of_another_range_again(self):
        """apply's restart, as the start, makes the compose project's network again when its range is not the one the
        delivered settings name: one line, the container stopped, that network removed, then the restart as it runs.
        """
        rows, made, was = self.change_waits()
        tick = [r"rk tick-due", "last tick 2026-11-15T08:55:00Z, 8 min ago", 0]
        self.answer([*STARTED, tick, *CONFIG, *project_network(DOCKERS), *rows])
        rc, out, err = self.rkmon("apply", **self.running())
        self.assertEqual(rc, 0, out + err)
        self.assertIn(
            f"network: {NETWORK} has {DOCKERS}, not {SUBNET} (host.network.subnet)",
            one_line(out),
        )
        calls = self.docker_calls()
        order = [
            calls.index("compose rm --force --stop rkmon"),
            calls.index(f"network rm {NETWORK}"),
            calls.index("compose up -d --force-recreate"),
        ]
        self.assertEqual(order, sorted(order), calls)

    def assert_made_first(self, calls):
        """rkmon made the compose project's network, with the settings' range, before the first docker compose
        command that makes a container: none made it with a range Docker picks."""
        made = calls.index(MAKE)
        creates = [i for i, c in enumerate(calls) if CREATES.match(c)]
        self.assertTrue(creates, calls)
        self.assertLess(made, creates[0], calls)
        self.assertEqual(
            [c for c in calls if c.startswith("network create")], [MAKE], calls
        )

    def test_a_login_before_the_first_start_runs_on_the_network_rkmon_made(self):
        """Step 5's one-off containers, before the first start delivers the compose override: rkmon makes the
        compose project's network with the confirmed range before the first of them, once.
        """
        self.confirmed()
        logins = [r"rk logins --json", json.dumps(self.login_rows()), 0]
        self.answer([*ABSENT, *NO_RANGE, [r"image inspect", GOOD, 0], logins])
        rc, out, err = self.rkmon("login", "--no-input")
        self.assertEqual(rc, 0, out + err)
        self.assert_made_first(self.docker_calls())
        self.assertIn(f"docker {MAKE}", err)

    def test_the_start_runs_on_the_network_rkmon_made(self):
        self.confirmed()
        self.answer([*ABSENT, *self.start_answers(SUBNET)])
        rc, out, err = self.rkmon("start", **self.started_env())
        self.assertEqual(rc, 0, out + err)
        calls = self.docker_calls()
        self.assert_made_first(calls)
        self.assertFalse([c for c in calls if c.startswith("network rm")], calls)

    def test_no_range_known_refuses_a_command_that_makes_a_container(self):
        """While the network is not there and neither the compose files nor confirmed settings that read name its
        range (Wrapper.own_network, in this process): a docker compose command that makes a container is not run, a
        FAIL row says why with its fix (or, asked quietly, the question's answer does), and no network is made.
        """
        loader = importlib.machinery.SourceFileLoader("rkmon_wrapper", self.w)
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("rkmon_wrapper", loader)
        )
        loader.exec_module(mod)
        w = mod.Wrapper(self.w)
        absent = (1, f"Error: No such network: {NETWORK}")
        why = (
            f"{NETWORK}, the container's network, is not there, and neither the delivered settings nor your "
            "confirmed settings name a range (host.network.subnet): Docker would pick one"
        )
        with mock.patch.object(w, "project", return_value=NAME), mock.patch.object(
            w, "only_ours"
        ), mock.patch.object(w, "wanted_range", return_value=None), mock.patch.object(
            w, "ask_docker", return_value=absent
        ), mock.patch.object(
            w, "run", return_value=0
        ) as run, mock.patch.object(
            w, "make_network"
        ) as make, mock.patch.object(
            w, "confirmed", return_value=None
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(
                io.StringIO()
            ):
                self.assertEqual(w.compose("run", "--rm", "rkmon", "rk", "logins"), 1)
                self.assertEqual(w.compose("stop"), 0)
            shown = one_line(out.getvalue())
            self.assertIn(f"FAIL network: {why}", shown)
            self.assertIn("host.network.subnet", shown.split("fix:", 1)[1])
            self.assertEqual(
                [c.args[0][1:3] for c in run.call_args_list], [["compose", "stop"]]
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(w.own_network(("run",), quiet=True)[0], why)
            self.assertEqual(out.getvalue(), "")
            make.assert_not_called()
        # the confirmed file changed after the confirm: that is why no range is known
        with mock.patch.object(w, "project", return_value=NAME), mock.patch.object(
            w, "wanted_range", return_value=None
        ), mock.patch.object(w, "ask_docker", return_value=absent), mock.patch.object(
            w, "confirmed", return_value=mock.Mock(settings_file="rkmon-deploy.yaml")
        ), mock.patch.object(
            w, "confirmed_document", return_value=None
        ), mock.patch.object(
            w, "make_network"
        ) as make:
            self.assertEqual(
                w.own_network(("run",), quiet=True)[0],
                f"{NETWORK}, the container's network, is not there, and the delivered settings name no range, and "
                "your confirmed settings file changed after the confirm, or cannot be read (host.network.subnet): "
                "Docker would pick one",
            )
            make.assert_not_called()

    def wrapper(self):
        """docker/rkmon's Wrapper, loaded in this process."""
        loader = importlib.machinery.SourceFileLoader("rkmon_wrapper", self.w)
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("rkmon_wrapper", loader)
        )
        loader.exec_module(mod)
        return mod, mod.Wrapper(self.w)

    def test_no_answer_on_the_network_refuses_a_command_that_makes_a_container(self):
        """While docker answers `network inspect` with an error that does not say the network is not there, as when it
        times out (Wrapper.own_network, in this process): a docker compose command that makes a container is not run,
        a FAIL row says what docker said with its fix, and no network is made; asked again later in the run.
        """
        mod, w = self.wrapper()
        timed_out = (124, "timed out after 30 seconds")
        with mock.patch.object(w, "project", return_value=NAME), mock.patch.object(
            w, "only_ours"
        ), mock.patch.object(
            w, "wanted_range", return_value=net_range.parse(SUBNET)
        ), mock.patch.object(
            w, "ask_docker", return_value=timed_out
        ) as asked, mock.patch.object(
            w, "run", return_value=0
        ) as run, mock.patch.object(
            mod.subprocess, "run"
        ) as made:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(
                io.StringIO()
            ):
                self.assertEqual(w.compose("up", "-d"), 1)
                self.assertEqual(w.compose("up", "-d"), 1)
            shown = one_line(out.getvalue())
        self.assertIn(
            f"FAIL network: docker network inspect {NETWORK} exited 124: timed out after 30 seconds",
            shown,
        )
        self.assertIn(f"network inspect {NETWORK} says why", shown)
        run.assert_not_called()
        made.assert_not_called()
        self.assertEqual(asked.call_count, 2)
        self.assertFalse(w.network_ready)

    def test_a_dry_run_makes_no_network(self):
        """Under --dry-run (Wrapper.own_network, in this process): a docker compose command that makes a container
        shows the network's command, as it shows its own, and runs neither; a one-off asked quietly, which runs under
        --dry-run too, is refused, as the network it needs is not made."""
        mod, w = self.wrapper()
        w.dry = 1
        absent = (1, f"Error: No such network: {NETWORK}")
        with mock.patch.object(w, "project", return_value=NAME), mock.patch.object(
            w, "only_ours"
        ), mock.patch.object(
            w, "wanted_range", return_value=net_range.parse(SUBNET)
        ), mock.patch.object(
            w, "ask_docker", return_value=absent
        ), mock.patch.object(
            mod.subprocess, "run"
        ) as ran:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                what, _fix = w.own_network(("run",), quiet=True)
                self.assertFalse(w.network_ready)
                self.assertEqual(w.compose("up", "-d"), 0)
        self.assertEqual(
            what,
            f"{NETWORK}, the container's network, is not there, and --dry-run makes none",
        )
        self.assertIn(MAKE, one_line(out.getvalue()))
        ran.assert_not_called()

    def test_a_network_removed_and_not_made_again_is_asked_for_again(self):
        """A renewal whose network create fails after its network rm (Wrapper.renew_network, in this process), the
        network asked for earlier in the run: the next docker compose command that makes a container, as apply's
        put-back's restart, asks again whether the network is there and makes it (own_network), never leaving it to
        docker compose."""
        loader = importlib.machinery.SourceFileLoader("rkmon_wrapper", self.w)
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("rkmon_wrapper", loader)
        )
        loader.exec_module(mod)
        w = mod.Wrapper(self.w)
        w.network_ready = True
        wanted = net_range.parse(SUBNET)
        found = net_range.Network(NETWORK, NAME, (net_range.parse(DOCKERS),), "")
        made = []

        def make(project, subnet):
            made.append((project, subnet))
            return (1, "Pool overlaps") if len(made) == 1 else (0, "")

        with mock.patch.object(w, "project", return_value=NAME), mock.patch.object(
            w, "only_ours"
        ), mock.patch.object(w, "wanted_range", return_value=wanted), mock.patch.object(
            w, "deployment_network", return_value=NETWORK
        ), mock.patch.object(
            w, "network_found", return_value=found
        ), mock.patch.object(
            w, "ask_docker", return_value=(1, f"Error: No such network: {NETWORK}")
        ), mock.patch.object(
            w, "run", return_value=0
        ) as run, mock.patch.object(
            w, "make_network", side_effect=make
        ), contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(
            io.StringIO()
        ):
            self.assertIsNotNone(w.renew_network()[1])
            self.assertFalse(w.network_ready)
            self.assertEqual(w.compose("up", "-d", "--force-recreate"), 0)
        self.assertEqual(made, [(NAME, wanted), (NAME, wanted)])
        self.assertTrue(w.network_ready)
        self.assertEqual(
            [c.args[0][1:] for c in run.call_args_list][-1],
            ["compose", "up", "-d", "--force-recreate"],
        )

    def rolled_back(self, hashed):
        """An apply, then a rollback to settings whose compose override names no range (NO_RANGE), the compose
        project's network on the confirmed range (HASHED: made by docker compose): rollback's output and errors, and
        the docker calls it made."""
        rows, made, was = self.change_waits()
        tick = [r"rk tick-due", "last tick 2026-11-15T08:55:00Z, 8 min ago", 0]
        self.answer([*STARTED, tick, *CONFIG, *project_network(SUBNET), *rows])
        rc, out, err = self.rkmon("apply", **self.running())
        self.assertEqual(rc, 0, out + err)
        start = len(self.calls())
        self.answer(
            [*STARTED, tick, *NO_RANGE, *project_network(SUBNET, hashed), *rows]
        )
        rc, out, err = self.rkmon("rollback", **self.running())
        self.assertEqual(rc, 0, out + err)
        return out, self.docker_calls()[start:]

    def test_a_rollback_to_settings_that_name_no_range_keeps_the_network(self):
        """rollback puts back an override from before the range: the network rkmon made, on the confirmed range,
        stays as it is, and docker compose, which finds it without its config-hash label, takes it as it is.
        """
        out, calls = self.rolled_back(hashed=False)
        self.assertNotIn("network:", out)
        self.assertFalse(
            [c for c in calls if c.startswith(("network rm", "network create"))], calls
        )
        self.assertIn("compose up -d --force-recreate", calls)

    def test_a_rollback_makes_a_network_compose_made_again_first(self):
        """A network docker compose made, its config-hash label on it, which compose would make again with a range
        Docker picks once the override put back names none: rollback's restart stops the container, removes it and
        makes it with the confirmed range before the container is made again."""
        out, calls = self.rolled_back(hashed=True)
        self.assertIn(
            f"network: docker compose made {NETWORK}, and makes it again whenever the compose files change, with a "
            f"range Docker picks while they name none: the container is removed, and the network is made again with "
            f"{SUBNET} (host.network.subnet)",
            one_line(out),
        )
        order = [
            calls.index("compose rm --force --stop rkmon"),
            calls.index(f"network rm {NETWORK}"),
            calls.index(MAKE),
            calls.index("compose up -d --force-recreate"),
        ]
        self.assertEqual(order, sorted(order), calls)

    def doctor_answers(self, subnet, config=CONFIG) -> list:
        return [
            *self.delivered(),
            [r"rk stopped$", "", 1],
            [r"compose ps -a -q rkmon$", "0123456789ab", 0],
            [r"compose ps -q rkmon$", "0123456789ab", 0],
            [r"inspect --format \{\{\.State\.StartedAt\}\}", "2026-11-15T09:00:00Z", 0],
            [r"rk tick-due", "last tick never", 1],
            [r"rk doctor", "", 0],
            *config,
            *project_network(subnet),
        ]

    def test_the_doctor_names_the_network_s_range(self):
        """The doctor's network row: a PASS that names the range of the compose project's network while it is the
        settings'; a FAIL while it is another, whose fix is a stop and a start; a FAIL while the delivered settings
        name none, whose fix sets it, then confirm and apply."""
        self.confirmed()
        running = {**self.running()}
        self.answer(self.doctor_answers(SUBNET))
        rc, out, err = self.rkmon("doctor", **running)
        self.assertIn(
            f"PASS network: {NETWORK} has {SUBNET} (host.network.subnet)", one_line(out)
        )
        self.answer(self.doctor_answers(DOCKERS))
        rc, out, err = self.rkmon("doctor", **running)
        self.assertNotEqual(rc, 0, out + err)
        line = one_line(out)
        self.assertIn(
            f"FAIL network: {NETWORK} has {DOCKERS}, not {SUBNET}, the range it must have (host.network.subnet)",
            line,
        )
        self.assertIn(f"{self.w} stop", line)
        self.assertIn(f"{self.w} start makes it again with that range", line)
        self.answer(self.doctor_answers(DOCKERS, config=NO_RANGE))
        rc, out, err = self.rkmon("doctor", **running)
        self.assertIn(
            f"FAIL network: {NETWORK} has {DOCKERS}, not {SUBNET}, the range it must have",
            one_line(out),
        )
        self.write_settings(memory_gib=13)  # the file changed after the confirm
        rc, out, err = self.rkmon("doctor", **running)
        line = one_line(out)
        self.assertIn(
            f"FAIL network: {NETWORK} has {DOCKERS}, a range Docker picked: the delivered settings name no range, "
            "and your confirmed settings file changed after the confirm, or cannot be read (host.network.subnet)",
            line,
        )
        self.assertIn(f"{self.w} confirm", line)


if __name__ == "__main__":
    unittest.main()
