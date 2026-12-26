"""Compatibility CLI for the original Panda converter."""

if __package__:
    from scripts.ruabench.convert import main
else:
    from ruabench.convert import main

if __name__ == "__main__":
    main()
