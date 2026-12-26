"""Convert panda RUABench recordings to per-task LeRobot v2.1 repositories."""

if __package__:
    from .convert import PANDA
    from .convert import main
else:
    from convert import PANDA
    from convert import main

if __name__ == "__main__":
    main(PANDA)
