"""Compatibility CLI for the original Panda converter."""

if __package__:
    from scripts.rbench.convert import main
else:
    from rbench.convert import main

if __name__ == "__main__":
    main()
