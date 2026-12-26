"""Convert arx5 RUABench recordings to per-task LeRobot v2.1 repositories."""

if __package__:
    from .convert import ARX5
    from .convert import main
else:
    from convert import ARX5
    from convert import main

if __name__ == "__main__":
    main(ARX5)
