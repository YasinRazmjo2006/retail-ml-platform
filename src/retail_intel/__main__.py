"""Entry point for `python -m retail_intel`."""

from retail_intel import __version__


def main() -> None:
    print(f"Retail Intelligence v{__version__}")
    print("Use one of the pipelines, e.g.:")
    print("  python -m retail_intel.pipelines.download_data")


if __name__ == "__main__":
    main()
