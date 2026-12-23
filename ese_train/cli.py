"""CLI entry point for ESE-Train (`ese-train probe` / `ese-train profile`)."""

from __future__ import annotations

import argparse

from .hardware import DEFAULT_PROFILE_CACHE, check_storage_tier, probe_rig


def main() -> None:
    parser = argparse.ArgumentParser(prog="ese-train", description="ESE-Train Multi-GPU Streaming MoE Trainer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name, help_txt in [
        ("probe", "Live-probe GPUs for VRAM, PCIe H2D/D2H bandwidth, and FP16/BF16 TFLOPS"),
        ("profile", "Calibrate and cache this machine's hardware profile (~/.cache/ese-train/rig_profile.json)"),
    ]:
        p = sub.add_parser(cmd_name, help=help_txt)
        p.add_argument("--probe-mib", type=int, default=128)
        p.add_argument("--refresh", action="store_true", help="Force fresh hardware measurement")
        p.add_argument("--check-path", default=None, help="Check whether a GGUF/model path sits on NVMe/SSD or HDD")

    args = parser.parse_args()
    use_cache = args.cmd == "profile" and not args.refresh
    rig = probe_rig(
        probe_mib=args.probe_mib,
        use_cache=use_cache,
        refresh_cache=(args.cmd == "profile" and args.refresh) or (args.cmd == "profile"),
    )
    print(rig.summary_table(include_provenance=True))
    if args.cmd == "profile":
        print(f"\nSaved profile cache: {DEFAULT_PROFILE_CACHE}")
    if args.check_path:
        st = check_storage_tier(args.check_path)
        tier = "HDD (ROTA=1)" if st["rotational"] else ("SSD/NVMe (ROTA=0)" if st["rotational"] is False else "unknown")
        print(f"Storage check [{st['block_dev']}]: {tier} -> {st['path']}")
        if st["warning"]:
            print(f"WARNING: {st['warning']}")


if __name__ == "__main__":
    main()
