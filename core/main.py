from core import PROJECT_NAME, VERSION


def get_status() -> dict[str, str]:
    """Return the current GAIOS application status."""
    return {
        "name": PROJECT_NAME,
        "version": VERSION,
        "status": "initialized",
    }


def main() -> None:
    status = get_status()

    print(f"{status['name']} v{status['version']}")
    print(f"System status: {status['status']}")


if __name__ == "__main__":
    main()
