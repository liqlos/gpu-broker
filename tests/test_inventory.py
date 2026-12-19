import unittest

import inventory

NVME = {"blockdevices": [{"name": "vg-data", "rota": False, "tran": None, "children": [{"name": "nvme0n1p1", "rota": False, "tran": "nvme", "children": [{"name": "nvme0n1", "rota": False, "tran": "nvme"}]}]}]}
MIXED = {"blockdevices": [{"name": "md0", "rota": False, "children": [{"name": "nvme0n1", "rota": False, "tran": "nvme"}, {"name": "sda", "rota": True, "tran": "sata"}]}]}
USB = {"blockdevices": [{"name": "sdb1", "rota": False, "tran": None, "children": [{"name": "sdb", "rota": False, "tran": "usb"}]}]}


def machine(*memories, ram=64.0, threads=16, disks=()):
    return {"gpus": [{"index": index, "name": f"GPU{memory}", "memory_mb": memory} for index, memory in enumerate(memories)], "ram": {"total_gb": ram, "available_gb": ram / 2}, "cpu": {"threads": threads}, "disks": list(disks)}


class ProbeParsingTests(unittest.TestCase):
    def test_nvidia_rows(self):
        gpus = inventory.parse_nvidia("0, GPU-a, NVIDIA RTX 3090, 24576, 00000000:04:00.0, 8.6\n1, GPU-b, NVIDIA RTX 6000, 49140, 00000000:06:00.0, 8.9\n")
        self.assertEqual([(gpu["index"], gpu["memory_mb"]) for gpu in gpus], [(0, 24576), (1, 49140)])

    def test_meminfo(self):
        self.assertEqual(inventory.parse_meminfo("MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n"), {"total_gb": 64.0, "available_gb": 32.0})

    def test_disk_kinds(self):
        self.assertEqual(inventory.classify("ext4", NVME), "nvme")
        self.assertEqual(inventory.classify("ext4", MIXED), "hdd")
        self.assertEqual(inventory.classify("exfat", USB), "usb")
        self.assertEqual(inventory.classify("cifs", None), "network")
        self.assertEqual(inventory.classify("tmpfs", None), "ram")
        self.assertEqual(inventory.classify("ext4", None), "unknown")

    def test_summary_groups_identical_cards(self):
        self.assertEqual(inventory.summary_text(machine(24576, 24576, 49152)), "2x GPU24576 24 GB (GPU 0, 1); 1x GPU49152 48 GB (GPU 2); 64.0 GB RAM")
        self.assertEqual(inventory.summary_text({"gpus": [], "ram": {}}), "no GPUs")


class RequirementTests(unittest.TestCase):
    def test_fits(self):
        self.assertEqual(inventory.check("m", {"gpus": 2, "min_vram_mb_per_gpu": 20000, "min_ram_gb": 32}, machine(24576, 24576), [0, 1]), [])

    def test_too_few_and_too_small_gpus(self):
        problems = inventory.check("m", {"gpus": 2, "min_vram_mb_per_gpu": 20000}, machine(12288))
        self.assertTrue(any("needs 2 GPU" in line for line in problems))
        self.assertTrue(any("12288 MB" in line for line in problems))

    def test_mixed_cards_checked_on_the_model_cards_only(self):
        mixed = machine(12288, 49152)
        self.assertEqual(inventory.check("m", {"min_vram_mb_per_gpu": 40000}, mixed, [1]), [])
        self.assertTrue(inventory.check("m", {"min_vram_mb_per_gpu": 40000}, mixed, [0]))
        self.assertTrue(inventory.check("m", {"min_vram_mb_total": 70000}, mixed, [0, 1]))

    def test_missing_index(self):
        self.assertIn("not present", inventory.check("m", {}, machine(24576), [0, 1])[0])

    def test_host_needs(self):
        disk = {"path": "/models", "kind": "hdd", "free_bytes": 5 * 1073741824}
        problems = inventory.check("m", {"min_ram_gb": 128, "min_cpu_threads": 32, "disk": "nvme", "min_free_disk_gb": 50}, machine(24576, disks=[disk]), [0], ["/models"])
        self.assertEqual(len(problems), 4)
        nvme = {"path": "/models", "kind": "nvme", "free_bytes": 500 * 1073741824}
        self.assertEqual(inventory.check("m", {"disk": "ssd", "min_free_disk_gb": 50}, machine(24576, disks=[nvme]), [0], ["/models"]), [])

    def test_card_memory(self):
        self.assertEqual(inventory.card_memory(machine(12288, 49152), 1), 49152)
        self.assertEqual(inventory.card_memory(machine(), 3, 24576), 24576)


if __name__ == "__main__":
    unittest.main()


def test_btrfs_subvolume_source_is_classified_by_its_device(monkeypatch):
    import inventory
    calls = []
    def fake_run(argv):
        calls.append(argv)
        if argv[0] == "findmnt":
            return "/dev/nvme0n1p2[/@home] btrfs /home"
        if argv[0] == "lsblk":
            assert argv[-1] == "/dev/nvme0n1p2"
            return '{"blockdevices": [{"name": "nvme0n1p2", "rota": false, "tran": null, "type": "part", "children": [{"name": "nvme0n1", "rota": false, "tran": "nvme", "type": "disk"}]}]}'
        return None
    monkeypatch.setattr(inventory, "run", fake_run)
    assert inventory.probe_path("/home")["kind"] == "nvme"
