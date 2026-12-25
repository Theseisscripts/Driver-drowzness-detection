from __future__ import annotations

import argparse
import logging
import sys

from src.application_controller import ApplicationController
from src.configuration_manager import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="DriverGuard real-time drowsiness and distraction prototype")
    parser.add_argument("--config", default="config.json", help="Path to JSON configuration")
    parser.add_argument("--video", default=None, help="Video file instead of a live webcam (repeatable test input)")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        logging.basicConfig(level=getattr(logging, config.logging_level.upper()),
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        app = ApplicationController(config, args.video)
        app.run()
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
        logging.exception("DriverGuard could not start or stopped unexpectedly: %s", exc)
        print(f"DriverGuard error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
