#!/usr/bin/env python3
"""[sandbox].containers — nested rootless podman inside the bwrap sandbox.

Rootless podman maps /etc/subuid ranges through the setuid newuidmap, which
fails under bwrap (no_new_privs + single-uid user namespace). The opt-in hides
the sub-id ranges so podman uses its single-uid mapping, generates a podman
config, persists images per agent and turns the Landlock fence off (Landlock
forbids the mounts a container runtime needs).

Run with:
    python3 -m pytest scripts/tests/test_containers.py
"""

import importlib.machinery
import importlib.util
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class ContainersTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module("sandbox/agent-sandbox", "agent_sandbox_containers_test")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.containers_dir = self.root / "containers"
        patcher = mock.patch.object(self.mod, "CONTAINERS_DIR", self.containers_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._release_locks)

    def _release_locks(self):
        while self.mod._CONTAINER_STORE_LOCKS:
            os.close(self.mod._CONTAINER_STORE_LOCKS.pop())


class TestContainerStore(ContainersTestBase):
    def test_disabled_by_default(self):
        self.assertFalse(self.mod.containers_enabled({}))
        self.assertFalse(self.mod.containers_enabled({"sandbox": {}}))
        self.assertTrue(self.mod.containers_enabled({"sandbox": {"containers": True}}))

    def test_store_is_per_key_and_sanitized(self):
        store = self.mod.acquire_container_store("agent/3")
        self.assertEqual(store, self.containers_dir / "agent_3")
        self.assertTrue((store / "storage").is_dir())

    def test_busy_store_is_not_shared(self):
        first = self.mod.acquire_container_store("claude")
        second = self.mod.acquire_container_store("claude")
        self.assertEqual(first.name, "claude")
        self.assertEqual(second.name, "claude-2")

    def test_store_reused_once_released(self):
        self.mod.acquire_container_store("claude")
        self._release_locks()
        self.assertEqual(self.mod.acquire_container_store("claude").name, "claude")


class TestContainerConfigs(ContainersTestBase):
    def test_generated_configs_parse_and_carry_single_uid_settings(self):
        store = self.mod.acquire_container_store("claude")
        storage_conf, containers_conf = self.mod.write_container_configs(
            store, "overlay", "/run/user/1000", host_network=False)
        storage = tomllib.loads(storage_conf.read_text())
        self.assertEqual(storage["storage"]["driver"], "overlay")
        self.assertEqual(storage["storage"]["graphroot"], str(store / "storage"))
        self.assertEqual(storage["storage"]["runroot"], "/run/user/1000/containers")
        self.assertEqual(storage["storage"]["options"]["overlay"]["ignore_chown_errors"], "true")
        conf = tomllib.loads(containers_conf.read_text())
        self.assertEqual(conf["containers"]["cgroups"], "disabled")
        self.assertNotIn("netns", conf["containers"])
        self.assertEqual(conf["engine"]["cgroup_manager"], "cgroupfs")
        self.assertEqual(conf["engine"]["events_logger"], "file")

    def test_host_network_without_tun(self):
        store = self.mod.acquire_container_store("claude")
        _, containers_conf = self.mod.write_container_configs(
            store, "vfs", "/run/user/1000", host_network=True)
        self.assertEqual(tomllib.loads(containers_conf.read_text())["containers"]["netns"], "host")

    def test_unknown_driver_rejected(self):
        store = self.mod.acquire_container_store("claude")
        with self.assertRaises(ValueError):
            self.mod.write_container_configs(store, "btrfs", "/run/user/1000", host_network=False)


class TestContainerBwrapArgs(ContainersTestBase):
    def _args(self, existing: set[str]):
        store = self.mod.acquire_container_store("claude")
        with mock.patch.object(self.mod.os.path, "exists", side_effect=lambda p: str(p) in existing):
            mounts, env = self.mod.container_bwrap_args({}, store)
        return store, mounts, env

    def test_hides_subids_binds_store_and_devices(self):
        store, mounts, env = self._args({"/etc/subuid", "/etc/subgid", "/dev/net/tun"})
        empty = str(self.containers_dir / "empty-subid")
        self.assertEqual(mounts[:6], ["--ro-bind", empty, "/etc/subuid", "--ro-bind", empty, "/etc/subgid"])
        self.assertEqual((self.containers_dir / "empty-subid").read_text(), "")
        self.assertIn(["--bind", str(store), str(store)], [mounts[i:i + 3] for i in range(len(mounts))])
        self.assertIn("/dev/fuse", mounts)
        self.assertIn("/dev/net/tun", mounts)
        self.assertEqual(env[:6], ["--setenv", "CONTAINERS_STORAGE_CONF", str(store / "storage.conf"),
                                   "--setenv", "CONTAINERS_CONF_OVERRIDE", str(store / "containers.conf")])

    def test_missing_subid_files_and_tun_are_skipped(self):
        _, mounts, _ = self._args(set())
        self.assertNotIn("/etc/subuid", mounts)
        self.assertNotIn("/dev/net/tun", mounts)


class TestLandlockAndBuilder(ContainersTestBase):
    def test_containers_turn_landlock_off(self):
        config = {"sandbox": {"containers": True}}
        with mock.patch.object(self.mod.sys, "platform", "linux"):
            self.assertIsNone(self.mod.landlock_plan(config, "normal", False, None))
            self.assertIsNotNone(self.mod.landlock_plan({}, "normal", False, None))

    def test_builder_wires_mounts_and_env_after_clearenv(self):
        config = {
            "sandbox": {"auto_expose_path": False, "persist_toolchains": False,
                        "expose_gpu": False, "expose_x11": False, "containers": True},
            "security": {"block_git_push": False},
        }
        agent = {"command": "true", "home_ro_dirs": [], "home_rw_dirs": []}
        with mock.patch.object(self.mod, "SANDBOX_DIR", self.root):
            cmd = self.mod.build_bwrap_cmd(config, self.root, [], agent_config=agent,
                                           agent_id="agent-7")
        store = str(self.containers_dir / "agent-7")
        self.assertIn(store, cmd)
        self.assertLess(cmd.index("--clearenv"), cmd.index("CONTAINERS_STORAGE_CONF"))
        self.assertLess(cmd.index("CONTAINERS_STORAGE_CONF"), cmd.index("--"))

    def test_builder_untouched_when_disabled(self):
        config = {
            "sandbox": {"auto_expose_path": False, "persist_toolchains": False,
                        "expose_gpu": False, "expose_x11": False},
            "security": {"block_git_push": False},
        }
        agent = {"command": "true", "home_ro_dirs": [], "home_rw_dirs": []}
        with mock.patch.object(self.mod, "SANDBOX_DIR", self.root):
            cmd = self.mod.build_bwrap_cmd(config, self.root, [], agent_config=agent)
        self.assertNotIn("CONTAINERS_STORAGE_CONF", cmd)
        self.assertFalse(self.containers_dir.exists())


if __name__ == "__main__":
    unittest.main()
